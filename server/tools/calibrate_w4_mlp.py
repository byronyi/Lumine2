#!/usr/bin/env python3
"""Layer-by-layer BF16 streaming SmoothQuant + MSE calibrator for SASH W4_MLP.

Peak VRAM < 1.5 GB (streams 1 transformer layer at a time in exact BF16), so it
runs in ~15-50s on any 8 GB+ NVIDIA GPU. Produces a ~4 MB `.pt` calibration file
whose scales are absorbed into `post_attention_layernorm` and `up_proj` group
scales at load time with zero runtime overhead.

Usage:
    python server/tools/calibrate_w4_mlp.py \
        --model-path /path/to/Lumine2 \
        --output /path/to/Lumine2/w4_calib.pt \
        --images frame1.jpg frame2.jpg frame3.jpg
"""
from __future__ import annotations

import argparse
import base64
import copy
import io
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision.transforms.functional import InterpolationMode, resize as tv_resize


def _make_synthetic_frames(count: int = 3, width: int = 1280, height: int = 720) -> list[Image.Image]:
    """Deterministic multi-scale synthetic 720p frames when no real screenshots are passed."""
    frames: list[Image.Image] = []
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    for idx in range(count):
        rng = np.random.default_rng(100 + idx)
        r = 128.0 + 70.0 * np.sin(xx / (29.0 + 7 * idx) + idx) + 35.0 * np.cos(yy / 41.0)
        g = 110.0 + 60.0 * np.cos(xx / 53.0 - yy / (37.0 + 5 * idx))
        b = 120.0 + 65.0 * np.sin((xx + yy) / (47.0 + 11 * idx))
        noise = rng.normal(0.0, 18.0, size=(height, width, 3))
        arr = np.clip(np.stack([r, g, b], axis=-1) + noise, 0, 255).astype(np.uint8)
        frames.append(Image.fromarray(arr, mode="RGB"))
    return frames


def _preprocess_pil_image(img: Image.Image, processor, device: str, dtype: torch.dtype):
    """Exact Qwen3.5 / Qwen2VL vision preprocessing compatible with transformers 4.x and 5.x."""
    ip = processor.image_processor
    ps = int(ip.patch_size)
    ms = int(ip.merge_size)
    tps = int(ip.temporal_patch_size)
    w, h = img.size
    factor = ps * ms
    # Match smart_resize target pixel budget
    min_px = int(getattr(ip, "min_pixels", 56 * 56) or 56 * 56)
    max_px = int(getattr(ip, "max_pixels", 1280 * 720) or 1280 * 720)
    rh = max(factor, round(h / factor) * factor)
    rw = max(factor, round(w / factor) * factor)
    if rh * rw > max_px:
        beta = ((h * w) / max_px) ** 0.5
        rh = max(factor, int(h // beta // factor) * factor)
        rw = max(factor, int(w // beta // factor) * factor)
    elif rh * rw < min_px:
        beta = (min_px / max(1, h * w)) ** 0.5
        rh = max(factor, int(-(-h * beta // factor)) * factor)
        rw = max(factor, int(-(-w * beta // factor)) * factor)

    arr = np.array(img.convert("RGB"), copy=True)
    t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=torch.float32)
    t = tv_resize(t, [rh, rw], interpolation=InterpolationMode.BICUBIC, antialias=True)
    if getattr(ip, "do_rescale", True):
        t = t * float(getattr(ip, "rescale_factor", 1.0 / 255.0))
    if getattr(ip, "do_normalize", True):
        mean = torch.tensor(ip.image_mean, dtype=torch.float32, device=device).view(1, 3, 1, 1)
        std = torch.tensor(ip.image_std, dtype=torch.float32, device=device).view(1, 3, 1, 1)
        t = (t - mean) / std

    bs, ch = t.shape[:2]
    nH, nW = rh // ps, rw // ps
    p = (
        t.reshape(bs, ch, nH // ms, ms, ps, nW // ms, ms, ps)
        .permute(0, 2, 5, 3, 6, 1, 4, 7)
    )
    pv = (
        p.unsqueeze(6)
        .expand(-1, -1, -1, -1, -1, -1, tps, -1, -1)
        .reshape(bs, nH * nW, ch * tps * ps * ps)[0]
        .to(dtype=dtype)
    )
    thw_cpu = torch.tensor([[1, nH, nW]], dtype=torch.long)
    thw = thw_cpu.to(device)
    thw._cpu_grid = thw_cpu.tolist()
    n_img = (nH * nW) // (ms ** 2)
    return pv, thw, n_img


def _load_vit_only(eng, sd, model_path: str, device: str):
    w = eng.W()
    vp = "model.visual."
    with open(Path(model_path) / "config.json", encoding="utf-8") as f:
        vcfg = json.load(f).get("vision_config", {})
    w.hidden = vcfg["hidden_size"]
    w.heads = vcfg["num_heads"]
    w.depth = vcfg["depth"]
    w.merge = vcfg["spatial_merge_size"]
    w.tp_sharded = False
    w.local_heads = w.heads
    t = lambda k: sd[k].to(eng.DTYPE).to(device)
    qt = eng.fp8_quant_w_tensor
    w.patch_w = sd[vp + "patch_embed.proj.weight"].to(eng.DTYPE).to(device).flatten(1)
    w.patch_b = t(vp + "patch_embed.proj.bias")
    w.pos_emb = t(vp + "pos_embed.weight")
    w.blocks = []
    for i in range(w.depth):
        bp = vp + f"blocks.{i}."
        vb = eng.W()
        vb.n1w = t(bp + "norm1.weight"); vb.n1b = t(bp + "norm1.bias")
        vb.n2w = t(bp + "norm2.weight"); vb.n2b = t(bp + "norm2.bias")
        vb.qkv_fp8, vb.qkv_s = qt(sd[bp + "attn.qkv.weight"].to(device)); vb.qkv_b = t(bp + "attn.qkv.bias")
        vb.proj_fp8, vb.proj_s = qt(sd[bp + "attn.proj.weight"].to(device)); vb.proj_b = t(bp + "attn.proj.bias")
        vb.fc1_fp8, vb.fc1_s = qt(sd[bp + "mlp.linear_fc1.weight"].to(device)); vb.fc1_b = t(bp + "mlp.linear_fc1.bias")
        vb.fc2_fp8, vb.fc2_s = qt(sd[bp + "mlp.linear_fc2.weight"].to(device)); vb.fc2_b = t(bp + "mlp.linear_fc2.bias")
        pad_k = ((vb.fc2_fp8.shape[1] + 127) // 128) * 128
        if pad_k > vb.fc2_fp8.shape[1]:
            vb.fc2_fp8 = F.pad(vb.fc2_fp8, (0, pad_k - vb.fc2_fp8.shape[1])).contiguous()
        w.blocks.append(vb)
    mp2 = vp + "merger."
    w.mn_w = t(mp2 + "norm.weight"); w.mn_b = t(mp2 + "norm.bias")
    w.mfc1_fp8, w.mfc1_s = qt(sd[mp2 + "linear_fc1.weight"].to(device)); w.mfc1_b = t(mp2 + "linear_fc1.bias")
    w.mfc2_fp8, w.mfc2_s = qt(sd[mp2 + "linear_fc2.weight"].to(device)); w.mfc2_b = t(mp2 + "linear_fc2.bias")
    return w


def _decode_b64_image(b64_str: str) -> Image.Image:
    if "," in b64_str[:64] and b64_str.startswith("data:"):
        b64_str = b64_str.split(",", 1)[1]
    return Image.open(io.BytesIO(base64.b64decode(b64_str))).convert("RGB")


def _extract_system_prompt(rec: dict, default_prompt: str) -> str:
    sm = rec.get("system_message")
    if isinstance(sm, dict) and sm.get("content"):
        return str(sm["content"])
    if isinstance(sm, str) and sm.strip():
        return sm
    instr = rec.get("instruction")
    if isinstance(instr, str) and instr.strip():
        if "<instruction>" in default_prompt:
            return default_prompt.replace("<instruction>", instr.strip())
        return f"{default_prompt}\n当前任务：{instr.strip()}"
    return default_prompt


def _load_jsonl_windows(
    jsonl_paths: list[str],
    max_turns: int = 24,
    window_turns: int = 4,
    max_scan_per_file: int = 10000,
    thought_ratio: float = 0.75,
) -> list[list[dict]]:
    """Select balanced multi-turn windows covering both reasoning and action turns."""
    per_file_records: list[list[dict]] = []
    for path in jsonl_paths:
        recs: list[dict] = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not r.get("processed_frame") or not r.get("raw_output"):
                    continue
                recs.append(r)
                if len(recs) >= max_scan_per_file:
                    break
        if recs:
            per_file_records.append(recs)

    if not per_file_records:
        raise RuntimeError(f"No valid (processed_frame, raw_output) records found in {jsonl_paths}")

    w = max(1, int(window_turns))
    n_files = len(per_file_records)
    budget_per_file = [max(w, max_turns // n_files) for _ in range(n_files)]
    budget_per_file[0] += max(0, max_turns - sum(budget_per_file))

    windows: list[list[dict]] = []
    total_turns = 0
    for recs, budget in zip(per_file_records, budget_per_file):
        n = len(recs)
        used = [False] * n
        thought_idxs = [idx for idx, r in enumerate(recs) if "<|thought_start|>" in r["raw_output"]]
        file_windows: list[list[dict]] = []
        file_turns = 0

        # Prioritize windows anchored around reasoning turns so calibration sees
        # multi-turn gameplay context -> spontaneous <|thought_start|> -> Chinese prose -> action.
        n_win_budget = max(1, budget // w)
        max_thought_windows = max(1, int(round(n_win_budget * max(0.0, min(1.0, thought_ratio)))))
        if thought_idxs:
            if len(thought_idxs) > max_thought_windows:
                pick = np.linspace(0, len(thought_idxs) - 1, max_thought_windows, dtype=int).tolist()
                chosen_thoughts = [thought_idxs[k] for k in pick]
            else:
                chosen_thoughts = thought_idxs
            for ti in chosen_thoughts:
                if file_turns >= budget:
                    break
                start = max(0, min(ti - max(0, w - 2), n - w))
                end = min(n, start + w)
                if any(used[start:end]):
                    continue
                for k in range(start, end):
                    used[k] = True
                file_windows.append(recs[start:end])
                file_turns += end - start

        # Fill remaining turn budget with evenly spaced windows across the trajectory.
        rem_slots = max(0, (budget - file_turns) // w)
        if rem_slots > 0 and n >= w:
            candidates = [s for s in range(0, n - w + 1, w) if not any(used[s : s + w])]
            if candidates:
                if len(candidates) > rem_slots:
                    pick = np.linspace(0, len(candidates) - 1, rem_slots, dtype=int).tolist()
                    chosen_starts = [candidates[k] for k in pick]
                else:
                    chosen_starts = candidates
                for s in chosen_starts:
                    for k in range(s, s + w):
                        used[k] = True
                    file_windows.append(recs[s : s + w])
                    file_turns += w

        windows.extend(file_windows)
        total_turns += file_turns
        if total_turns >= max_turns:
            break

    return windows


def _build_token_weights(
    token_ids: list[int],
    image_pad_id: int,
    thought_start_id: int | None,
    thought_end_id: int | None,
    action_start_id: int | None,
    text_weight: float,
    thought_weight: float,
    device: str,
    im_end_id: int | None = None,
    sys_weight: float = 1.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Balance Hessian token weights across vision, static system prompt, action, and reasoning tokens."""
    n = len(token_ids)
    w = [1.0] * n
    # Identify the initial system prompt span (up to the first <|im_end|>) so repeated
    # copies of the static ~1.4K-token system prompt don't dominate 65%+ of the Hessian.
    sys_end = -1
    if im_end_id is not None:
        for j, tid in enumerate(token_ids):
            if tid == im_end_id:
                sys_end = j
                break
    in_thought = False
    mass = {"sys": 0.0, "vis": 0.0, "thought": 0.0, "action": 0.0}
    for j, tid in enumerate(token_ids):
        if j <= sys_end:
            w[j] = sys_weight
            mass["sys"] += sys_weight
            continue
        if tid == image_pad_id:
            w[j] = 1.0
            mass["vis"] += 1.0
            continue
        if thought_start_id is not None and tid == thought_start_id:
            in_thought = True
            w[j] = thought_weight
            mass["thought"] += thought_weight
            if j > sys_end + 1 and token_ids[j - 1] != image_pad_id:
                old = w[j - 1]
                w[j - 1] = thought_weight
                mass["action"] -= old
                mass["thought"] += thought_weight
            continue
        if in_thought:
            w[j] = thought_weight
            mass["thought"] += thought_weight
            if thought_end_id is not None and tid == thought_end_id:
                in_thought = False
            continue
        if action_start_id is not None and tid == action_start_id:
            w[j] = thought_weight
            mass["action"] += thought_weight
            if j > sys_end + 1 and token_ids[j - 1] != image_pad_id:
                old = w[j - 1]
                w[j - 1] = thought_weight
                mass["action"] += thought_weight - old
            continue
        w[j] = text_weight
        mass["action"] += text_weight
    return torch.tensor(w, dtype=torch.float32, device=device), mass


@torch.inference_mode()
def main() -> int:
    parser = argparse.ArgumentParser(description="Stream-calibrate SmoothQuant + MSE stats for W4_MLP.")
    parser.add_argument("--model-path", required=True, help="Local Lumine2 checkpoint directory.")
    parser.add_argument("--output", required=True, help="Destination .pt calibration file.")
    parser.add_argument("--images", nargs="*", default=[], help="Optional list of 2-8 gameplay screenshots (JPEG/PNG).")
    parser.add_argument(
        "--calib-jsonl",
        nargs="*",
        default=[],
        help="Optional held-out gameplay trajectory JSONL(s) with mixed action + reasoning turns.",
    )
    parser.add_argument("--max-turns", type=int, default=24, help="Max total turns to sample from --calib-jsonl (default: 24).")
    parser.add_argument("--window-turns", type=int, default=4, help="Consecutive turns per multi-turn calibration window (default: 4).")
    parser.add_argument("--alpha", type=float, default=0.35, help="Default channel-migration strength (default: 0.35).")
    parser.add_argument("--alpha-gateup", type=float, default=None, help="Migration alpha for gate/up (defaults to --alpha).")
    parser.add_argument("--alpha-down", type=float, default=None, help="Migration alpha for down_proj (defaults to --alpha).")
    parser.add_argument(
        "--scale-mode",
        choices=("awq", "smoothquant"),
        default="awq",
        help="Channel scaling formula: 'awq' (x_rms^alpha, best for W4+GPTQ) or 'smoothquant' (x_max^a / w_max^(1-a)).",
    )
    parser.add_argument(
        "--gptq",
        action="store_true",
        help="Run offline SmoothQuant/AWQ + block-128 GPTQ (actorder=False) and save pre-packed W4-g128 weights.",
    )
    parser.add_argument("--damp", type=float, default=0.05, help="Relative Hessian diagonal damping for gate/up GPTQ (default: 0.05).")
    parser.add_argument("--damp-down", type=float, default=None, help="Relative Hessian diagonal damping for down_proj GPTQ (defaults to --damp).")
    parser.add_argument("--text-weight", type=float, default=12.0, help="Hessian weight multiplier for non-image action/chat tokens (default: 12.0).")
    parser.add_argument("--thought-weight", type=float, default=32.0, help="Hessian weight multiplier for reasoning & trigger tokens (default: 32.0).")
    parser.add_argument("--sys-weight", type=float, default=1.0, help="Hessian weight multiplier for initial static system prompt tokens (default: 1.0).")
    parser.add_argument(
        "--no-prop",
        action="store_true",
        help="Propagate exact BF16 MLP outputs between layers during --gptq instead of quantized outputs.",
    )
    parser.add_argument(
        "--no-block-actorder",
        action="store_true",
        help="Disable zero-overhead block-preserving actorder in gptq_quant_w4_g128.",
    )
    parser.add_argument(
        "--thought-ratio",
        type=float,
        default=0.85,
        help="Fraction of multi-turn calibration windows anchored on reasoning turns (default: 0.85).",
    )
    parser.add_argument(
        "--default-system-prompt",
        type=str,
        default="",
        help="Optional fallback system prompt text file for JSONLs lacking system_message.",
    )
    args = parser.parse_args()

    alpha_gateup = float(args.alpha if args.alpha_gateup is None else args.alpha_gateup)
    alpha_down = float(args.alpha if args.alpha_down is None else args.alpha_down)
    damp_down = float(args.damp if args.damp_down is None else args.damp_down)

    model_path = str(Path(args.model_path).resolve())
    out_path = Path(args.output).resolve()
    os.environ["MODEL_PATH"] = model_path

    server_dir = Path(__file__).resolve().parents[1]
    if str(server_dir) not in sys.path:
        sys.path.insert(0, str(server_dir))

    from transformers import AutoProcessor
    import sash.engine as eng
    from sash.kernels.kernels import fused_qk_norm_rope_prefill, gdn_prefill_preprocess
    from sash.kernels.w4_mlp import (
        compute_awq_scale, compute_smooth_scale, gptq_quant_w4_g128, unpack_w4_g128,
    )

    t0 = time.time()
    dev = "cuda"
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.90)
    processor = AutoProcessor.from_pretrained(model_path)
    if args.default_system_prompt and Path(args.default_system_prompt).exists():
        sys_prompt = Path(args.default_system_prompt).read_text(encoding="utf-8").strip()
    else:
        sys_prompt = "You are a real-time gameplay agent observing game frames and outputting precise keyboard/mouse actions."
    sd = eng._Checkpoint(model_path)

    embed_cpu = sd["model.language_model.embed_tokens.weight"].to(eng.DTYPE)
    vit = _load_vit_only(eng, sd, model_path, dev)

    xs: list[torch.Tensor] = []
    ropes: list[tuple[torch.Tensor, torch.Tensor]] = []
    tok_weights: list[torch.Tensor] = []
    tok_is_txt: list[torch.Tensor] = []
    thought_start_id = processor.tokenizer.convert_tokens_to_ids("<|thought_start|>")
    thought_end_id = processor.tokenizer.convert_tokens_to_ids("<|thought_end|>")
    action_start_id = processor.tokenizer.convert_tokens_to_ids("<|action_start|>")
    im_end_id = processor.tokenizer.convert_tokens_to_ids("<|im_end|>")
    mass_totals = {"sys": 0.0, "vis": 0.0, "thought": 0.0, "action": 0.0}
    if args.calib_jsonl:
        windows = _load_jsonl_windows(
            args.calib_jsonl,
            max_turns=args.max_turns,
            window_turns=args.window_turns,
            thought_ratio=args.thought_ratio,
        )
        n_turns = sum(len(w) for w in windows)
        n_thought = sum(1 for w in windows for r in w if "<|thought_start|>" in r["raw_output"])
        print(
            f"[calib] loaded {len(windows)} multi-turn windows ({n_turns} turns, {n_thought} reasoning) "
            f"from {len(args.calib_jsonl)} JSONL(s)",
            flush=True,
        )
        for idx, win in enumerate(windows):
            msgs = [{"role": "system", "content": _extract_system_prompt(win[0], sys_prompt)}]
            vis_list: list[torch.Tensor] = []
            thw_cpu_list: list[torch.Tensor] = []
            n_img_list: list[int] = []
            for rec in win:
                msgs.append({"role": "user", "content": [{"type": "image_url", "image_url": {"url": "placeholder"}}]})
                msgs.append({"role": "assistant", "content": rec["raw_output"]})
                img = _decode_b64_image(rec["processed_frame"])
                pv, thw, n_img = _preprocess_pil_image(img, processor, dev, eng.DTYPE)
                vis_list.append(eng.vit_forward(pv, thw, vit))
                thw_cpu_list.append(thw.cpu())
                n_img_list.append(n_img)

            text = processor.apply_chat_template(copy.deepcopy(msgs), tokenize=False, add_generation_prompt=False)
            raw_ids = processor.tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids
            pad_positions = (raw_ids[0] == eng.st.IMAGE_PAD_ID).nonzero(as_tuple=True)[0].tolist()
            assert len(pad_positions) == len(n_img_list), (
                f"Expected {len(n_img_list)} image placeholders, got {len(pad_positions)}"
            )
            pieces = []
            prev = 0
            for pos, n_img in zip(pad_positions, n_img_list):
                pieces.append(raw_ids[:, prev:pos])
                pieces.append(raw_ids.new_full((1, n_img), eng.st.IMAGE_PAD_ID))
                prev = pos + 1
            pieces.append(raw_ids[:, prev:])
            ids = torch.cat(pieces, dim=1)

            vis_all = torch.cat(vis_list, dim=0)
            thw_cpu = torch.cat(thw_cpu_list, dim=0)
            thw_all = thw_cpu.to(dev)
            thw_all._cpu_grid = thw_cpu.tolist()

            gpu_ids = ids.to(dev)
            cpu_toks = ids[0].tolist()
            gpu_ids._cpu_token_ids = cpu_toks
            gpu_ids._n_image_tok = sum(n_img_list)

            x = F.embedding(ids, embed_cpu).to(dev)
            eng.insert_vision(x, gpu_ids, vis_all, eng.st.IMAGE_PAD_ID)
            pos_ids = eng.compute_prefill_position_ids(gpu_ids, thw_all, 0)
            rc, rs = eng.build_rope_mrope(pos_ids)
            xs.append(x)
            ropes.append((rc, rs))
            tw, m_w = _build_token_weights(
                cpu_toks, eng.st.IMAGE_PAD_ID, thought_start_id, thought_end_id, action_start_id,
                args.text_weight, args.thought_weight, dev, im_end_id=im_end_id, sys_weight=args.sys_weight,
            )
            for k in mass_totals:
                mass_totals[k] += m_w[k]
            tok_weights.append(tw)
            tok_is_txt.append(torch.tensor([tid != eng.st.IMAGE_PAD_ID for tid in cpu_toks], dtype=torch.bool, device=dev))
            w_thought = sum(1 for r in win if "<|thought_start|>" in r["raw_output"])
            print(f"  window {idx}: turns={len(win)} (thought={w_thought}), tokens={x.shape[1]}, vis={vis_all.shape[0]}", flush=True)
    else:
        if args.images:
            pil_frames = [Image.open(p).convert("RGB") for p in args.images]
            print(f"[calib] loaded {len(pil_frames)} gameplay images from CLI", flush=True)
        else:
            pil_frames = _make_synthetic_frames(3)
            print("[calib] no --images passed; using 3 synthetic 720p calibration frames", flush=True)

        for idx, img in enumerate(pil_frames):
            msgs = [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "placeholder"}}]},
            ]
            text = processor.apply_chat_template(copy.deepcopy(msgs), tokenize=False, add_generation_prompt=False) + "<|im_start|>assistant\n"
            ids = processor.tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids
            pv, thw, n_img = _preprocess_pil_image(img, processor, dev, eng.DTYPE)
            pad_pos = (ids[0] == eng.st.IMAGE_PAD_ID).nonzero(as_tuple=True)[0]
            p = int(pad_pos[0].item())
            ids = torch.cat([ids[:, :p], ids.new_full((1, n_img), eng.st.IMAGE_PAD_ID), ids[:, p + 1:]], dim=1)
            gpu_ids = ids.to(dev)
            cpu_toks = ids[0].tolist()
            gpu_ids._cpu_token_ids = cpu_toks
            gpu_ids._n_image_tok = n_img

            x = F.embedding(ids, embed_cpu).to(dev)
            vis = eng.vit_forward(pv, thw, vit)
            eng.insert_vision(x, gpu_ids, vis, eng.st.IMAGE_PAD_ID)
            pos_ids = eng.compute_prefill_position_ids(gpu_ids, thw, 0)
            rc, rs = eng.build_rope_mrope(pos_ids)
            xs.append(x)
            ropes.append((rc, rs))
            tw, m_w = _build_token_weights(
                cpu_toks, eng.st.IMAGE_PAD_ID, thought_start_id, thought_end_id, action_start_id,
                args.text_weight, args.thought_weight, dev, im_end_id=im_end_id, sys_weight=args.sys_weight,
            )
            for k in mass_totals:
                mass_totals[k] += m_w[k]
            tok_weights.append(tw)
            tok_is_txt.append(torch.tensor([tid != eng.st.IMAGE_PAD_ID for tid in cpu_toks], dtype=torch.bool, device=dev))
            print(f"  frame {idx}: tokens={x.shape[1]}, vis={vis.shape[0]}", flush=True)

    tot_w = sum(float(tw.sum().item()) for tw in tok_weights)
    print(
        f"[calib] total tokens across {len(xs)} sequence(s): {sum(x.shape[1] for x in xs)} "
        f"(weighted mass: thought={100.0 * mass_totals['thought'] / max(tot_w, 1e-6):.1f}%, "
        f"action={100.0 * mass_totals['action'] / max(tot_w, 1e-6):.1f}%, "
        f"sys={100.0 * mass_totals['sys'] / max(tot_w, 1e-6):.1f}%, "
        f"vis={100.0 * mass_totals['vis'] / max(tot_w, 1e-6):.1f}%)",
        flush=True,
    )

    del vit, embed_cpu
    torch.cuda.empty_cache()

    calib: dict[int, dict] = {}
    ROT_HALF = eng.ROT_DIMS // 2
    qk_inner = eng.DN_KEY_HEADS * eng.DN_DIM
    v_inner = eng.DN_VAL_HEADS * eng.DN_DIM
    ratio = eng.DN_VAL_HEADS // eng.DN_KEY_HEADS

    for i in range(eng.N_LAYERS):
        lp = f"model.language_model.layers.{i}."
        t = lambda k: sd[k].to(eng.DTYPE).to(dev)
        norm1 = t(lp + "input_layernorm.weight")
        norm2 = t(lp + "post_attention_layernorm.weight")

        if i in eng.ATTN_LAYERS:
            ap = lp + "self_attn."
            qkv_w = torch.cat([t(ap + "q_proj.weight"), t(ap + "k_proj.weight"), t(ap + "v_proj.weight")], dim=0)
            o_w = t(ap + "o_proj.weight")
            qn = t(ap + "q_norm.weight")
            kn = t(ap + "k_norm.weight")
        else:
            dp = lp + "linear_attn."
            conv_w = sd[dp + "conv1d.weight"].squeeze(1).to(eng.DTYPE).to(dev)
            A_log = t(dp + "A_log")
            dt_bias = t(dp + "dt_bias")
            normw = t(dp + "norm.weight")
            in_w = torch.cat([
                t(dp + "in_proj_qkv.weight"),
                t(dp + "in_proj_z.weight"),
                t(dp + "in_proj_b.weight"),
                t(dp + "in_proj_a.weight"),
            ], dim=0)
            in_split = (2 * qk_inner + v_inner, v_inner, eng.DN_VAL_HEADS, eng.DN_VAL_HEADS)
            out_w = t(dp + "out_proj.weight")

        gate_w = t(lp + "mlp.gate_proj.weight")
        up_w = t(lp + "mlp.up_proj.weight")
        down_w = t(lp + "mlp.down_proj.weight")

        x_absmax = torch.zeros(eng.HIDDEN, dtype=torch.float32, device=dev)
        x_sq_sum = torch.zeros(eng.HIDDEN, dtype=torch.float32, device=dev)
        h_absmax = torch.zeros(eng.INTER, dtype=torch.float32, device=dev)
        h_sq_sum = torch.zeros(eng.INTER, dtype=torch.float32, device=dev)
        tot_tok = 0

        if not args.gptq:
            for idx in range(len(xs)):
                x = xs[idx]
                B, T, D = x.shape
                h1 = eng.gemma_norm(x, norm1)

                if i in eng.ATTN_LAYERS:
                    rc, rs = ropes[idx]
                    qkv = F.linear(h1, qkv_w)
                    v = qkv[..., (eng.Q_HEADS * 2 + eng.KV_HEADS) * eng.HEAD_DIM:].view(B, T, eng.KV_HEADS, eng.HEAD_DIM)
                    q, k, gate_a = fused_qk_norm_rope_prefill(
                        qkv, qn, kn, rc[:, :ROT_HALF], rs[:, :ROT_HALF],
                        Q_HEADS=eng.Q_HEADS, KV_HEADS=eng.KV_HEADS, HEAD_DIM=eng.HEAD_DIM, ROT_HALF=ROT_HALF,
                    )
                    q4 = q.view(B, T, eng.Q_HEADS, eng.HEAD_DIM).transpose(1, 2)
                    k4 = k.view(B, T, eng.KV_HEADS, eng.HEAD_DIM).transpose(1, 2)
                    v4 = v.transpose(1, 2)
                    ao = F.scaled_dot_product_attention(q4, k4, v4, is_causal=True, enable_gqa=True)
                    ao = ao.transpose(1, 2).reshape(B, T, -1) * torch.sigmoid(gate_a.view(B, T, -1))
                    h_res = F.linear(ao.to(eng.DTYPE), o_w)
                else:
                    out_in = F.linear(h1, in_w)
                    qkv_g, z, b_g, a_g = out_in.split(list(in_split), dim=-1)
                    qkv_conv = eng.causal_conv1d_fn(
                        qkv_g.transpose(1, 2), conv_w, bias=None, activation="silu"
                    ).transpose(1, 2)
                    q_r, k_r, v_r = qkv_conv.split([qk_inner, qk_inner, v_inner], dim=-1)
                    q_g, k_g, g_g, beta_g = gdn_prefill_preprocess(
                        q_r.reshape(B, T, eng.DN_KEY_HEADS, eng.DN_DIM),
                        k_r.reshape(B, T, eng.DN_KEY_HEADS, eng.DN_DIM),
                        b_g, a_g, A_log, dt_bias, ratio=ratio,
                    )
                    o_g, _ = eng.chunk_gated_delta_rule(
                        q_g, k_g, v_r.view(B, T, eng.DN_VAL_HEADS, eng.DN_DIM),
                        g=g_g, beta=beta_g, use_qk_l2norm_in_kernel=False, output_final_state=False,
                    )
                    o_f = o_g.float()
                    rms_inv = torch.rsqrt(o_f.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
                    normed = (o_f * rms_inv).to(eng.DTYPE) * normw.view(1, 1, 1, -1)
                    gated = (normed * F.silu(z.view(B, T, eng.DN_VAL_HEADS, eng.DN_DIM))).reshape(B, T, v_inner)
                    h_res = F.linear(gated, out_w)

                x = x + h_res
                h2 = eng.gemma_norm(x, norm2)
                h2_2d = h2.reshape(-1, D).float()
                x_absmax = torch.maximum(x_absmax, h2_2d.abs().amax(dim=0))
                x_sq_sum += h2_2d.pow(2).sum(dim=0)

                gate = F.linear(h2, gate_w)
                up = F.linear(h2, up_w)
                act = (F.silu(gate.float()) * up.float()).to(eng.DTYPE)
                act_2d = act.reshape(-1, eng.INTER).float()
                h_absmax = torch.maximum(h_absmax, act_2d.abs().amax(dim=0))
                h_sq_sum += act_2d.pow(2).sum(dim=0)
                tot_tok += h2_2d.shape[0]

                xs[idx] = x + F.linear(act, down_w)

            calib[i] = {
                "alpha": float(alpha_gateup),
                "alpha_gateup": float(alpha_gateup),
                "alpha_down": float(alpha_down),
                "x_absmax": x_absmax.cpu(),
                "x_sq_mean": (x_sq_sum / max(1, tot_tok)).cpu(),
                "h_absmax": h_absmax.cpu(),
                "h_sq_mean": (h_sq_sum / max(1, tot_tok)).cpu(),
            }
        else:
            # Stage 2: Offline SmoothQuant + Block-128 GPTQ (actorder=False)
            x_post_attn: list[torch.Tensor] = []
            for idx in range(len(xs)):
                x = xs[idx]
                B, T, D = x.shape
                h1 = eng.gemma_norm(x, norm1)

                if i in eng.ATTN_LAYERS:
                    rc, rs = ropes[idx]
                    qkv = F.linear(h1, qkv_w)
                    v = qkv[..., (eng.Q_HEADS * 2 + eng.KV_HEADS) * eng.HEAD_DIM:].view(B, T, eng.KV_HEADS, eng.HEAD_DIM)
                    q, k, gate_a = fused_qk_norm_rope_prefill(
                        qkv, qn, kn, rc[:, :ROT_HALF], rs[:, :ROT_HALF],
                        Q_HEADS=eng.Q_HEADS, KV_HEADS=eng.KV_HEADS, HEAD_DIM=eng.HEAD_DIM, ROT_HALF=ROT_HALF,
                    )
                    q4 = q.view(B, T, eng.Q_HEADS, eng.HEAD_DIM).transpose(1, 2)
                    k4 = k.view(B, T, eng.KV_HEADS, eng.HEAD_DIM).transpose(1, 2)
                    v4 = v.transpose(1, 2)
                    ao = F.scaled_dot_product_attention(q4, k4, v4, is_causal=True, enable_gqa=True)
                    ao = ao.transpose(1, 2).reshape(B, T, -1) * torch.sigmoid(gate_a.view(B, T, -1))
                    h_res = F.linear(ao.to(eng.DTYPE), o_w)
                else:
                    out_in = F.linear(h1, in_w)
                    qkv_g, z, b_g, a_g = out_in.split(list(in_split), dim=-1)
                    qkv_conv = eng.causal_conv1d_fn(
                        qkv_g.transpose(1, 2), conv_w, bias=None, activation="silu"
                    ).transpose(1, 2)
                    q_r, k_r, v_r = qkv_conv.split([qk_inner, qk_inner, v_inner], dim=-1)
                    q_g, k_g, g_g, beta_g = gdn_prefill_preprocess(
                        q_r.reshape(B, T, eng.DN_KEY_HEADS, eng.DN_DIM),
                        k_r.reshape(B, T, eng.DN_KEY_HEADS, eng.DN_DIM),
                        b_g, a_g, A_log, dt_bias, ratio=ratio,
                    )
                    o_g, _ = eng.chunk_gated_delta_rule(
                        q_g, k_g, v_r.view(B, T, eng.DN_VAL_HEADS, eng.DN_DIM),
                        g=g_g, beta=beta_g, use_qk_l2norm_in_kernel=False, output_final_state=False,
                    )
                    o_f = o_g.float()
                    rms_inv = torch.rsqrt(o_f.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
                    normed = (o_f * rms_inv).to(eng.DTYPE) * normw.view(1, 1, 1, -1)
                    gated = (normed * F.silu(z.view(B, T, eng.DN_VAL_HEADS, eng.DN_DIM))).reshape(B, T, v_inner)
                    h_res = F.linear(gated, out_w)

                x_pa = x + h_res
                x_post_attn.append(x_pa)
                h2_orig = eng.gemma_norm(x_pa, norm2).reshape(-1, D).float()
                x_absmax = torch.maximum(x_absmax, h2_orig.abs().amax(dim=0))
                x_sq_sum += (h2_orig.pow(2) * tok_weights[idx][:, None]).sum(dim=0)
                tot_tok += h2_orig.shape[0]

            # 1) Channel scaling s1 -> absorb 1/s1 into norm2 -> H1 on exact post-absorption activations
            use_block_act = not args.no_block_actorder
            if args.scale_mode == "awq":
                x_rms = (x_sq_sum / max(tot_w, 1e-6)).sqrt()
                s1 = compute_awq_scale(x_rms, alpha=alpha_gateup)
            else:
                w1_max = torch.maximum(gate_w.float().abs().amax(dim=0), up_w.float().abs().amax(dim=0))
                s1 = compute_smooth_scale(x_absmax, w1_max, alpha=alpha_gateup)
            norm2_s = ((1.0 + norm2.float()) / s1 - 1.0).to(eng.DTYPE)

            H1 = torch.zeros((eng.HIDDEN, eng.HIDDEN), dtype=torch.float64, device=dev)
            h2_s_list: list[torch.Tensor] = []
            for idx_w, x_pa in enumerate(x_post_attn):
                h2_s = eng.gemma_norm(x_pa, norm2_s)
                h2_s_list.append(h2_s)
                sw = tok_weights[idx_w].sqrt().double()[:, None]
                h2_f64 = h2_s.reshape(-1, eng.HIDDEN).double() * sw
                H1.addmm_(h2_f64.T, h2_f64)
            H1 /= max(tot_w, 1e-6)

            gu_w_s = torch.cat([gate_w.float() * s1[None, :], up_w.float() * s1[None, :]], dim=0)
            gateup_w4, gateup_sg = gptq_quant_w4_g128(
                gu_w_s, H1, damp_perc=args.damp, block_actorder=use_block_act,
            )
            del H1, gu_w_s

            # 2) Compute down_proj input using ALREADY-QUANTIZED gate/up, then s2 absorption into up_sg
            gate_w4, up_w4 = gateup_w4.chunk(2, dim=0)
            gate_sg, up_sg = gateup_sg.chunk(2, dim=0)
            gate_wq = unpack_w4_g128(gate_w4, gate_sg, dtype=eng.DTYPE)
            up_wq = unpack_w4_g128(up_w4, up_sg, dtype=eng.DTYPE)

            for idx_w, h2_s in enumerate(h2_s_list):
                gate_q = F.linear(h2_s, gate_wq)
                up_q = F.linear(h2_s, up_wq)
                act_q = (F.silu(gate_q.float()) * up_q.float()).reshape(-1, eng.INTER)
                h_absmax = torch.maximum(h_absmax, act_q.abs().amax(dim=0))
                h_sq_sum += (act_q.pow(2) * tok_weights[idx_w][:, None]).sum(dim=0)
            del up_wq

            if args.scale_mode == "awq":
                h_rms = (h_sq_sum / max(tot_w, 1e-6)).sqrt()
                s2 = compute_awq_scale(h_rms, alpha=alpha_down)
            else:
                w2_max = down_w.float().abs().amax(dim=0)
                s2 = compute_smooth_scale(h_absmax, w2_max, alpha=alpha_down)
            up_sg_s = (up_sg.float() / s2[:, None]).to(eng.DTYPE)
            gateup_sg = torch.cat([gate_sg, up_sg_s], dim=0).contiguous()
            up_wq_s = unpack_w4_g128(up_w4, up_sg_s, dtype=eng.DTYPE)

            prev_tf32 = torch.backends.cuda.matmul.allow_tf32
            torch.backends.cuda.matmul.allow_tf32 = False
            H2 = torch.zeros((eng.INTER, eng.INTER), dtype=torch.float32, device=dev)
            for idx_w, h2_s in enumerate(h2_s_list):
                gate_q = F.linear(h2_s, gate_wq)
                up_q_s = F.linear(h2_s, up_wq_s)
                sw = tok_weights[idx_w].sqrt()[:, None]
                act_s = (F.silu(gate_q.float()) * up_q_s.float()).to(eng.DTYPE).reshape(-1, eng.INTER).float() * sw
                H2.addmm_(act_s.T, act_s)
            H2 /= max(tot_w, 1e-6)
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32

            down_w4, down_sg = gptq_quant_w4_g128(
                down_w.float() * s2[None, :], H2, damp_perc=damp_down, block_actorder=use_block_act,
            )
            del H2

            # 3) Propagate quantized MLP output forward + measure vision & text cosine similarity
            down_wq = unpack_w4_g128(down_w4, down_sg, dtype=eng.DTYPE)
            cos_sum = 0.0
            cos_txt = 0.0
            for idx, (x_pa, h2_s) in enumerate(zip(x_post_attn, h2_s_list)):
                gate_q = F.linear(h2_s, gate_wq)
                up_q_s = F.linear(h2_s, up_wq_s)
                act_s = (F.silu(gate_q.float()) * up_q_s.float()).to(eng.DTYPE)
                y_q = F.linear(act_s, down_wq)
                if idx == 0 or args.no_prop:
                    h2_fp = eng.gemma_norm(x_pa, norm2)
                    act_fp = (F.silu(F.linear(h2_fp, gate_w).float()) * F.linear(h2_fp, up_w).float()).to(eng.DTYPE)
                    y_fp = F.linear(act_fp, down_w)
                    if idx == 0:
                        cos_sum = float(F.cosine_similarity(y_fp.float().flatten(), y_q.float().flatten(), dim=0).item())
                        m_txt = tok_is_txt[idx]
                        if m_txt.any():
                            cos_txt = float(F.cosine_similarity(y_fp[0, m_txt].float().flatten(), y_q[0, m_txt].float().flatten(), dim=0).item())
                xs[idx] = x_pa + (y_fp if args.no_prop else y_q)

            calib[i] = {
                "norm2": norm2_s.cpu(),
                "gateup_w4": gateup_w4.cpu(),
                "gateup_sg": gateup_sg.cpu(),
                "down_w4": down_w4.cpu(),
                "down_sg": down_sg.cpu(),
            }
            del x_post_attn, h2_s_list, gate_wq, up_wq_s, down_wq, gateup_w4, gateup_sg, down_w4, down_sg, norm2_s

        del norm1, norm2, gate_w, up_w, down_w
        if i in eng.ATTN_LAYERS:
            del qkv_w, o_w, qn, kn
        else:
            del conv_w, A_log, dt_bias, normw, in_w, out_w
        if (i + 1) % 8 == 0 or i == 0:
            extra = f" | cos_all={cos_sum:.5f} cos_txt={cos_txt:.5f}" if args.gptq else ""
            print(f"  layer {i+1:2d}/{eng.N_LAYERS}{extra} | peak VRAM={torch.cuda.max_memory_allocated()/1e9:.2f} GB | {time.time()-t0:.1f}s", flush=True)

    sd.close()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if args.gptq:
        payload = {
            "format": "w4_g128_prepacked_v1",
            "alpha_gateup": float(alpha_gateup),
            "alpha_down": float(alpha_down),
            "damp": float(args.damp),
            "group_size": 128,
            "layers": calib,
        }
        torch.save(payload, out_path)
    else:
        torch.save(calib, out_path)
    print(f"[calib] saved {out_path} ({out_path.stat().st_size / 1e6:.2f} MB) in {time.time()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

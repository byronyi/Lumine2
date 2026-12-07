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
import copy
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


@torch.inference_mode()
def main() -> int:
    parser = argparse.ArgumentParser(description="Stream-calibrate 3-frame SmoothQuant + MSE stats for W4_MLP.")
    parser.add_argument("--model-path", required=True, help="Local Lumine2 checkpoint directory.")
    parser.add_argument("--output", required=True, help="Destination .pt calibration file.")
    parser.add_argument("--images", nargs="*", default=[], help="Optional list of 2-8 gameplay screenshots (JPEG/PNG).")
    parser.add_argument("--alpha", type=float, default=0.35, help="SmoothQuant migration strength (default: 0.35).")
    args = parser.parse_args()

    model_path = str(Path(args.model_path).resolve())
    out_path = Path(args.output).resolve()
    os.environ["MODEL_PATH"] = model_path

    server_dir = Path(__file__).resolve().parents[1]
    if str(server_dir) not in sys.path:
        sys.path.insert(0, str(server_dir))

    from transformers import AutoProcessor
    import sash.engine as eng
    from sash.kernels.kernels import fused_qk_norm_rope_prefill, gdn_prefill_preprocess

    t0 = time.time()
    dev = "cuda"
    if args.images:
        pil_frames = [Image.open(p).convert("RGB") for p in args.images]
        print(f"[calib] loaded {len(pil_frames)} gameplay images from CLI", flush=True)
    else:
        pil_frames = _make_synthetic_frames(3)
        print("[calib] no --images passed; using 3 synthetic 720p calibration frames", flush=True)

    processor = AutoProcessor.from_pretrained(model_path)
    sys_prompt = "You are a real-time gameplay agent observing game frames and outputting precise keyboard/mouse actions."
    sd = eng._Checkpoint(model_path)

    embed_cpu = sd["model.language_model.embed_tokens.weight"].to(eng.DTYPE)
    vit = _load_vit_only(eng, sd, model_path, dev)

    xs: list[torch.Tensor] = []
    ropes: list[tuple[torch.Tensor, torch.Tensor]] = []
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
        gpu_ids._cpu_token_ids = ids[0].tolist()
        gpu_ids._n_image_tok = n_img

        x = F.embedding(ids, embed_cpu).to(dev)
        vis = eng.vit_forward(pv, thw, vit)
        eng.insert_vision(x, gpu_ids, vis, eng.st.IMAGE_PAD_ID)
        pos_ids = eng.compute_prefill_position_ids(gpu_ids, thw, 0)
        rc, rs = eng.build_rope_mrope(pos_ids)
        xs.append(x)
        ropes.append((rc, rs))
        print(f"  frame {idx}: tokens={x.shape[1]}, vis={vis.shape[0]}", flush=True)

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
            "alpha": float(args.alpha),
            "x_absmax": x_absmax.cpu(),
            "x_sq_mean": (x_sq_sum / max(1, tot_tok)).cpu(),
            "h_absmax": h_absmax.cpu(),
            "h_sq_mean": (h_sq_sum / max(1, tot_tok)).cpu(),
        }
        del norm1, norm2, gate_w, up_w, down_w
        if i in eng.ATTN_LAYERS:
            del qkv_w, o_w, qn, kn
        else:
            del conv_w, A_log, dt_bias, normw, in_w, out_w
        if (i + 1) % 8 == 0 or i == 0:
            print(f"  layer {i+1:2d}/{eng.N_LAYERS} | peak VRAM={torch.cuda.max_memory_allocated()/1e9:.2f} GB | {time.time()-t0:.1f}s", flush=True)

    sd.close()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(calib, out_path)
    print(f"[calib] saved {out_path} ({out_path.stat().st_size / 1e6:.2f} MB) in {time.time()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

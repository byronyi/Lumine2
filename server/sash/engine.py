from sash import config
from sash import special_tokens as st
from sash.protocol.action_only import FORBIDDEN_IDS, mask_reasoning_logits
config.apply_defaults()
from sash.kernels import triton_jit_guard as _triton_jit_guard
_triton_jit_guard.install_hooks()

import json
import sys, gc
import torch
from sash.diagnostics import spec_diag
import torch.nn.functional as F
from sash.kernels.phase_temperature import temperature_from_env, top_p_from_env, phase_after_token
from sash.kernels.speculative_rng import begin_request as begin_sampling_request
from sash.kernels.mtp_temperature import temperatures_from_env as mtp_temperatures_from_env, scale_proposal
from pathlib import Path
from safetensors import safe_open
from fla.ops.gated_delta_rule import chunk_gated_delta_rule
try:
    from causal_conv1d import causal_conv1d_fn
except ImportError:  # no causal-conv1d build for this platform: use fused Triton fallback
    from sash.kernels.causal_conv1d_triton import causal_conv1d_fn
from sash.kernels.arch_profile import get_arch_profile
from sash.kernels.attention_backend import (
    ATTENTION_BACKEND,  # reported by the server's /health
    flash_attn_func,
    flash_attn_with_kvcache,
)
from sash.kernels.gdn_t4 import (causal_conv1d_t4, gdn_t4,
                                      fused_rms_norm_gated_t4 as gdn_norm4_contiguous)
from sash.kernels.kernels import (gemma_rms_norm, fused_add_gemma_rms_norm,
                             fused_rms_norm_fp8, fused_add_rms_norm_fp8,
                             fp8_epilogue_scale, fused_add_rms_norm_fp8_scaled,
                             fused_silu_mul_fp8, fused_silu_mul_bf16, fused_silu_mul_fp8_scaled,
                             fused_sigmoid_mul_fp8, fused_sigmoid_mul_bf16,
                             fused_rms_norm_gated_fp8,
                             fused_qk_norm_rope, fused_qk_norm_rope_prefill,
                             fp8_quant_tensor, fused_vit_qkv_bias_rope,
                             fused_layer_norm_fp8_tensor, gdn_prefill_preprocess,
                             fused_bias_gelu_fp8q, fused_add_bias_)

from sash.cpu_layout import insert_vision, install as _install_cpu_layout
from sash.kernels.decode_gemm_bk import (
    fp8a_decode_gemm,
    fp8a_decode_gemm_part,
    fp8w_bf16a_gemm,
    gdn_norm4_fp8_row,
    gemma_rms_norm_fp8_row,
    is_fused_fp8_decode_enabled,
    sigmoid_mul_fp8_row,
    silu_mul_fp8_row,
    splitk_add_gemma_rms_norm_bf16,
    splitk_add_rms_norm_fp8,
)
from sash.kernels.kv_backend import make_kv_backend
from sash.kernels.pinned_embed import PinnedBF16Embedding, embed_lookup_pinned_bf16
from sash.kernels.tp2_p2p import (
    get_tp_ctx,
    get_tp_rank,
    get_tp_size,
    shard_gdn_qkv,
    shard_vit_qkv,
    vit_fc1_slice,
)
from sash.kernels.vit_fp8 import vit_blocks_forward_fp8
from sash.kernels.w4_mlp import (
    compute_smooth_scale,
    fused_add_gemma_rms_norm_int8,
    fused_silu_mul_int8,
    pack_w4_g128,
    w4a16_decode_gemm,
    w4a8_fp8_gemm,
    w4a8_qqq_gemm_prequant,
)

MODEL_PATH = config.get_str("MODEL_PATH") or ""
if not MODEL_PATH:
    raise RuntimeError(
        "MODEL_PATH environment variable must be set to a local model directory containing config.json"
    )
TP_SIZE = get_tp_size()
TP_RANK = get_tp_rank()
DEVICE = f"cuda:{TP_RANK}" if TP_SIZE > 1 else "cuda"
if TP_SIZE > 1 and torch.cuda.is_available():
    torch.cuda.set_device(TP_RANK)
DTYPE  = torch.bfloat16

# ── geometry (derived from model config) ──────────────────────────────────────
def _load_geometry(model_path):
    import json
    with open(Path(model_path) / "config.json", encoding="utf-8") as _f:
        cfg = json.load(_f)
    lm   = cfg.get("text_config", cfg)
    rope = lm.get("rope_parameters", {})

    layer_types  = lm["layer_types"]
    attn_layers  = frozenset(i for i, t in enumerate(layer_types) if t == "full_attention")
    partial_rot  = rope.get("partial_rotary_factor", 0.25)

    return dict(
        HIDDEN       = lm["hidden_size"],
        INTER        = lm["intermediate_size"],
        VOCAB        = lm["vocab_size"],
        N_LAYERS     = lm["num_hidden_layers"],
        ATTN_LAYERS  = attn_layers,
        Q_HEADS      = lm["num_attention_heads"],
        KV_HEADS     = lm["num_key_value_heads"],
        HEAD_DIM     = lm["head_dim"],
        ROT_DIMS     = int(lm["head_dim"] * partial_rot),
        DN_KEY_HEADS = lm["linear_num_key_heads"],
        DN_VAL_HEADS = lm["linear_num_value_heads"],
        DN_DIM       = lm["linear_key_head_dim"],
        DN_CONV      = lm["linear_conv_kernel_dim"],
        ROPE_THETA   = rope.get("rope_theta", 10_000_000.0),
        MODEL_MAX_POS = lm.get("max_position_embeddings", 32768),
    )

_geo = _load_geometry(MODEL_PATH)
HIDDEN       = _geo["HIDDEN"]
INTER        = _geo["INTER"]
VOCAB        = _geo["VOCAB"]
N_LAYERS     = _geo["N_LAYERS"]
ATTN_LAYERS  = _geo["ATTN_LAYERS"]
Q_HEADS      = _geo["Q_HEADS"];  KV_HEADS = _geo["KV_HEADS"]
HEAD_DIM     = _geo["HEAD_DIM"]; ROT_DIMS = _geo["ROT_DIMS"]
DN_KEY_HEADS = _geo["DN_KEY_HEADS"]; DN_VAL_HEADS = _geo["DN_VAL_HEADS"]
DN_DIM       = _geo["DN_DIM"];   DN_CONV  = _geo["DN_CONV"]
LOCAL_Q_HEADS      = Q_HEADS // TP_SIZE
LOCAL_KV_HEADS     = KV_HEADS // TP_SIZE
LOCAL_DN_KEY_HEADS = DN_KEY_HEADS // TP_SIZE
LOCAL_DN_VAL_HEADS = DN_VAL_HEADS // TP_SIZE
ROPE_THETA   = _geo["ROPE_THETA"]
MODEL_MAX_POS = _geo["MODEL_MAX_POS"]  # base-model pretrain ceiling (262144 for Qwen3.5)
# Length this checkpoint was actually fine-tuned at, which is what RoPE is
# in-distribution for.  NOT max_position_embeddings: that is the base model's
# pretrain ceiling and is not narrowed by fine-tuning.
TRAIN_LEN    = config.get_int("TRAIN_LEN")
MAX_LEN      = config.get_int("MAX_LEN")
PREFILL_CHUNK = max(256, config.get_int("PREFILL_CHUNK"))  # chunk long prefills to cap VRAM; streaming turns are typically << this

# MTP KV is *speculative-step* granular, not token granular: one entry per mtp_graph
# replay, i.e. ~3 per decode step plus one primer per started reply. Sizing
# it at MAX_LEN wastes VRAM (0.47 GiB at 131072) and pushes flash-attn's num_splits
# heuristic, which reads k_cache.shape[1] and not cache_seqlens, into a regime tuned
# for a cache two orders of magnitude longer than the real fill.  16384 slots covers
# ~630 turns between resets; reset() and evict_oldest_turn() both zero mtp_seq, and
# _mtp_attn clamps rather than wrapping if a run ever exceeds it.  Raise for very long
# sessions without resets.
MTP_KV_LEN   = config.get_int("MTP_KV_LEN")

# Split count for the fused T=4 decode attention, baked into the CUDA graph at capture.
# A fixed value, not a tuned one: nsplit changes the accumulator reduction order and
# therefore the rounding, so a tuner that picks differently across restarts of the same
# binary makes a deployed configuration numerically non-reproducible, which is not
# acceptable for eval work.  16/32/64 measured within noise of each other.
FUSED_DECODE_NSPLIT = config.get_int("FUSED_DECODE_NSPLIT")

# Shortlist vocabulary for the MTP draft head.  A decode step replays the MTP
# graph three times (d1, d2, and the next step's d0), each ending in an lm_head
# over the full 248320-row vocabulary -- 1017 MB apiece, 3.05 GB of the step's
# 11.72 GB.  The draft head only has to *propose*; the main model's lm_head stays
# full-vocab and does the verifying, so a token missing from the shortlist costs
# a missed acceleration, never a wrong output.
#
# K is the N dimension of that GEMM, so keep it a power of two: 4096 divides every
# BLOCK_N the fp8w_bf16a autotuner considers (16..256) and makes the gathered
# weight a square [4096, 4096], a shape the decode path already runs for attn o
# and gdn out.  Measured on this agent: 1038 distinct ids over 48k replies, so
# 4096 is ~4x headroom for 16.8 MB against 1017 MB.
#
# fp8_quant_w uses a per-tensor scale, so gathering rows out of lm_fp8 is exact --
# the shortlisted head produces bit-identical logits to the full head on the
# tokens it keeps.  Set DRAFT_VOCAB=0 to fall back to the full-vocab draft head.
DRAFT_VOCAB_PATH = config.get_str("DRAFT_VOCAB")
REASONING_DRAFT_VOCAB_PATH = config.get_str("REASONING_DRAFT_VOCAB")
PHASE_ADAPTIVE_DRAFT = config.get_bool("PHASE_ADAPTIVE_DRAFT")
MTP_REASONING_TEMPERATURE, MTP_ACTION_TEMPERATURE = mtp_temperatures_from_env()
# Full-vocab/fixed-shortlist proposals also need per-prefix phase tracking when
# their temperatures differ. Equal temperatures need no extra phase kernels.
MTP_PHASE_AWARE = (PHASE_ADAPTIVE_DRAFT or
                   MTP_REASONING_TEMPERATURE != MTP_ACTION_TEMPERATURE)

# Stand-in for -inf in the dense q buffer handed to spec_sample_t4: exp() of it
# underflows to 0, giving q(x)=0 off the shortlist without any inf arithmetic.
_Q_NEG = -1.0e30

# Roll mtp_seq back over the MTP entries that were conditioned on rejected drafts,
# mirroring the main model's `kv_seq -= (3 - k)`.
MTP_ROLLBACK = config.get_bool("MTP_ROLLBACK")
# Bounded local-window MTP prefill: write the final <= MTP_LOCAL_MAX_CHUNK prompt/visual
# tokens into mtp_kc/mtp_vc during prefill so Hop 1+ have immediate screen/prompt context
# without paying full-128K MTP draft attention cost.
MTP_LOCAL_PREFILL = config.get_bool("MTP_LOCAL_PREFILL")
MTP_LOCAL_MAX_CHUNK = config.get_int("MTP_LOCAL_MAX_CHUNK")

VIT_THETA        = 10000.0  # vision RoPE theta (same across model sizes)

# ── FP8 quant ─────────────────────────────────────────────────────────────────
_FP8MAX = float(torch.finfo(torch.float8_e4m3fn).max)  # 448.0
_FP8_QUANT_CHUNK_THRESHOLD = 64_000_000
_FP8_QUANT_CHUNK_ELEMS = 32_000_000

def fp8_quant_w(w):
    from sash.kernels.decode_dequant import require_finite_weights
    if w.ndim >= 2 and w.numel() > _FP8_QUANT_CHUNK_THRESHOLD:
        # Chunk huge weights (e.g. lm_head [248320, 4096] = 1B elems / 4 GB fp32)
        # to cap peak VRAM and avoid ROCm reduction hangs on >2 GB tensors.
        rows = w.shape[0]
        row_elems = max(1, w.numel() // rows)
        chunk = max(1, _FP8_QUANT_CHUNK_ELEMS // row_elems)
        amax = torch.zeros((), dtype=torch.float32, device=w.device)
        for i in range(0, rows, chunk):
            c = w[i : i + chunk]
            require_finite_weights(c)
            amax = torch.maximum(amax, c.float().abs().max())
        amax = amax.clamp(min=1e-12)
        scale_w = _FP8MAX / amax
        w_fp8 = torch.empty(w.shape, dtype=torch.float8_e4m3fn, device=w.device)
        for i in range(0, rows, chunk):
            w_fp8[i : i + chunk] = (
                (w[i : i + chunk].float() * scale_w)
                .clamp(-_FP8MAX, _FP8MAX)
                .to(torch.float8_e4m3fn)
            )
        scale_s = (1.0 / scale_w).to(torch.float32).view(1, 1).expand(1, rows).contiguous()
        return w_fp8, scale_s
    require_finite_weights(w)
    amax    = w.float().abs().max().clamp(min=1e-12)
    scale_w = _FP8MAX / amax
    w_fp8   = (w.float() * scale_w).clamp(-_FP8MAX, _FP8MAX).to(torch.float8_e4m3fn)
    scale_s = (1.0 / scale_w).to(torch.float32).view(1, 1).expand(1, w.shape[0]).contiguous()
    return w_fp8, scale_s

def fp8_quant_act(x):
    x2d    = x.reshape(-1, x.shape[-1])
    amax   = x2d.detach().abs().max(dim=-1, keepdim=True).values.clamp(min=1e-12)
    x_fp8  = (x2d.float() * (_FP8MAX / amax)).clamp(-_FP8MAX, _FP8MAX).to(torch.float8_e4m3fn)
    return x_fp8.reshape(x.shape), (amax / _FP8MAX).to(torch.float32)

def fp8_quant_w_tensor(w):
    """Per-tensor weight quant — scalar scale for tensor-wise _scaled_mm."""
    amax    = w.float().abs().max().clamp(min=1e-12)
    w_fp8   = (w.float() * (_FP8MAX / amax)).clamp(-_FP8MAX, _FP8MAX).to(torch.float8_e4m3fn)
    scale_s = (amax / _FP8MAX).to(torch.float32).view(1)
    return w_fp8, scale_s

_ARCH_PROFILE = get_arch_profile(DEVICE)
_USE_FAST_ACCUM = _ARCH_PROFILE.use_fast_accum
_SUPPORTS_FP8_MM = _ARCH_PROFILE.supports_fp8_mm


def fp8_linear_tensor(x_fp8, scale_a, w_fp8, scale_s):
    """Tensor-wise scaled_mm — uses cuBLAS FP8 path (2× faster than row-wise on Ada/Hopper/Blackwell),
    or BF16 W8A16 matmul fallback on GPUs without hardware FP8 MMA (e.g. AMD RDNA3)."""
    shape = x_fp8.shape
    x2d   = x_fp8.reshape(-1, shape[-1])
    if _SUPPORTS_FP8_MM:
        out = torch._scaled_mm(
            x2d, w_fp8.t(), scale_a=scale_a, scale_b=scale_s,
            out_dtype=DTYPE, use_fast_accum=_USE_FAST_ACCUM,
        )
    else:
        out = F.linear(x2d.to(DTYPE) * (scale_a * scale_s).to(DTYPE), w_fp8.to(DTYPE))
    return out.reshape(*shape[:-1], w_fp8.shape[0])

_UNIT_SCALE = torch.ones(1, dtype=torch.float32, device=DEVICE)


def _rowwise_fp8_supported() -> bool:
    """cuBLASLt's row-wise FP8 recipe needs Hopper or newer; Ada (SM89) reports otherwise."""
    if not _SUPPORTS_FP8_MM:
        return False
    try:
        probe = torch.zeros(16, 16, device=DEVICE).to(torch.float8_e4m3fn)
        torch._scaled_mm(
            probe[:4], probe.t(),
            scale_a=torch.ones(4, 1, device=DEVICE),
            scale_b=torch.ones(1, 16, device=DEVICE),
            out_dtype=DTYPE,
        )
        return True
    except RuntimeError:
        return False


_ROWWISE_FP8 = _rowwise_fp8_supported() if torch.cuda.is_available() else False


def _use_tens_f32_fp8(M: int, K: int, N: int) -> bool:
    if not _SUPPORTS_FP8_MM:
        return False
    if not _ROWWISE_FP8:
        return True
    return M >= 64 and not (K == 4096 and N == 10304)

def _fp8_mm_raw(x2d, w_fp8):
    return torch._scaled_mm(
        x2d, w_fp8.t(), scale_a=_UNIT_SCALE, scale_b=_UNIT_SCALE,
        out_dtype=torch.float32, use_fast_accum=_USE_FAST_ACCUM,
    )

def _fp8_linear_or_raw(x_fp8, scale_a, w_fp8, scale_s, raw_ok: bool = False):
    shape = x_fp8.shape
    x2d   = x_fp8.reshape(-1, shape[-1])
    M, K  = x2d.shape
    N     = w_fp8.shape[0]
    if _use_tens_f32_fp8(M, K, N) and scale_a.numel() == M and scale_s.numel() == N:
        raw = _fp8_mm_raw(x2d, w_fp8)
        if raw_ok:
            return raw, scale_a, scale_s
        return fp8_epilogue_scale(raw, scale_a, scale_s, out_dtype=DTYPE).reshape(*shape[:-1], N)
    if _SUPPORTS_FP8_MM:
        return torch._scaled_mm(x2d, w_fp8.t(), scale_a=scale_a, scale_b=scale_s, out_dtype=DTYPE).reshape(*shape[:-1], N)
    x_bf16 = x2d.to(DTYPE) * scale_a.to(DTYPE)
    if M <= 4:
        return fp8w_bf16a_gemm(x_bf16, w_fp8, scale_s).reshape(*shape[:-1], N)
    out = F.linear(x_bf16, w_fp8.to(DTYPE))
    out.mul_(scale_s.to(DTYPE))
    return out.reshape(*shape[:-1], N)

def fp8_linear(x_fp8, scale_a, w_fp8, scale_s):
    return _fp8_linear_or_raw(x_fp8, scale_a, w_fp8, scale_s, raw_ok=False)

# ── helpers ───────────────────────────────────────────────────────────────────
MROPE_SECTION = [11, 11, 10]   # splits ROT_DIMS//2=32 freqs for t/h/w

def _ntk_theta(max_pos: int) -> float:
    """Scale RoPE theta via NTK-aware extrapolation when max_pos exceeds training length.

    Only activates when MAX_LEN > TRAIN_LEN, i.e. the KV window is larger than the
    model's trained context. Within the training range spin-back keeps positions
    in-distribution; beyond it NTK scaling prevents attention score collapse.
    """
    if max_pos <= TRAIN_LEN:
        return ROPE_THETA
    scale = max_pos / TRAIN_LEN
    return ROPE_THETA * (scale ** (ROT_DIMS / (ROT_DIMS - 2)))


# Resolved once at import from the window ceiling, NOT per-call from the current
# position.  Dynamic (position-dependent) theta is incompatible with a persistent
# KV cache: cached K keeps the theta it was encoded with while fresh Q would use a
# larger one, and the spin-back rotation R(-d) is only a true inverse when it uses
# the encoding-time theta.  Eviction bounds every position by MAX_LEN, so sizing
# NTK to MAX_LEN is both sufficient and self-consistent.
RUNTIME_THETA = _ntk_theta(MAX_LEN)


def build_rope(T, offset=0):
    half     = ROT_DIMS // 2
    inv_freq = 1.0 / (RUNTIME_THETA ** (torch.arange(0, half, device=DEVICE).float() / half))
    t        = torch.arange(offset, offset + T, device=DEVICE).float()
    freqs    = torch.cat([torch.outer(t, inv_freq)] * 2, dim=-1)
    return freqs.cos().to(DTYPE), freqs.sin().to(DTYPE)


def build_rope_mrope(position_ids):
    half     = ROT_DIMS // 2
    inv_freq = 1.0 / (RUNTIME_THETA ** (torch.arange(0, half, device=DEVICE).float() / half))
    # freqs: [3, T, half]  each dim uses its own position
    freqs = position_ids.float().unsqueeze(-1) * inv_freq.unsqueeze(0).unsqueeze(0)
    # interleave: slots 0,3,6,... → T; 1,4,7,... → H; 2,5,8,... → W
    # freqs_t starts as T-dim frequencies, then overwrite interleaved H and W slots
    freqs_t = freqs[0].clone()
    for dim, offset in zip([1, 2], [1, 2]):
        length = MROPE_SECTION[dim] * 3
        idx = list(range(offset, length, 3))
        freqs_t[:, idx] = freqs[dim][:, idx]
    full = torch.cat([freqs_t, freqs_t], dim=-1)   # [T, ROT_DIMS]
    return full.cos().to(DTYPE), full.sin().to(DTYPE)

def compute_prefill_position_ids(input_ids, grid_thw, start_pos, spatial_merge_size=2):
    ids = input_ids[0]    # [T]
    T   = ids.shape[0]
    pos = torch.zeros(3, T, dtype=torch.long, device=DEVICE)
    img_iter = iter(grid_thw.tolist()) if grid_thw is not None else iter([])
    i, cur = 0, start_pos
    while i < T:
        if ids[i].item() == st.VISION_START_ID:
            pos[:, i] = cur; cur += 1; i += 1
            thw = next(img_iter)
            t_t, t_h, t_w = thw[0], thw[1] // spatial_merge_size, thw[2] // spatial_merge_size
            n_vis = t_t * t_h * t_w
            t_pos = torch.full((n_vis,), cur, dtype=torch.long, device=DEVICE)
            h_pos = torch.arange(t_h, device=DEVICE).repeat_interleave(t_w).repeat(t_t) + cur
            w_pos = torch.arange(t_w, device=DEVICE).repeat(t_h * t_t) + cur
            pos[0, i:i+n_vis] = t_pos
            pos[1, i:i+n_vis] = h_pos
            pos[2, i:i+n_vis] = w_pos
            i += n_vis
            cur += max(t_h, t_w)
        else:
            pos[:, i] = cur; cur += 1; i += 1
    return pos

_install_cpu_layout(sys.modules[__name__])

def apply_rope(q, k, cos, sin):
    def _rot(x):
        h = ROT_DIMS // 2
        xr = x[..., :ROT_DIMS]
        xr_rot = torch.cat([-xr[..., h:], xr[..., :h]], dim=-1)
        c = cos.unsqueeze(0).unsqueeze(2)
        s = sin.unsqueeze(0).unsqueeze(2)
        return torch.cat([xr * c + xr_rot * s, x[..., ROT_DIMS:]], dim=-1)
    return _rot(q), _rot(k)

def _gumbel_argmax(logits):
    """Sample from categorical(logits) using Gumbel-max trick. Works inside CUDA graphs."""
    g = -torch.empty_like(logits).exponential_().log()
    return (logits + g).argmax(-1)

def gemma_norm(x, w):
    return (x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6)).to(DTYPE) * (1 + w)

# ── weights ───────────────────────────────────────────────────────────────────
class W: pass   # plain namespace

def _load_draft_head(w, lm_fp8_full=None, lm_s_full=None, tp_rank: int = 0, tp_size: int = 1):
    """Gather the MTP draft head's shortlist rows out of the full lm_head.

    Sets w.draft_ids [K] int64, w.draft_lm_fp8 [K, HIDDEN], w.draft_lm_s [1, K].
    Leaves draft_ids None (full-vocab draft head, the old behaviour) when the
    shortlist file is absent or disabled, so a checkout without one still runs.
    """
    w.draft_ids = None
    w.reason_draft_ids = None
    w.reason_draft_lm_fp8 = None
    w.reason_draft_lm_s = None
    w.peer_reason_draft_ids = None
    src_fp8 = w.lm_fp8 if lm_fp8_full is None else lm_fp8_full
    src_s = w.lm_s if lm_s_full is None else lm_s_full
    if config.is_disabled(DRAFT_VOCAB_PATH):
        return
    p = Path(DRAFT_VOCAB_PATH)
    if not p.is_absolute():
        p = config.ROOT / p
    if not p.exists():
        print(f"[draft head] {p} not found — using the full {VOCAB}-row lm_head")
        return
    with open(p, encoding="utf-8") as _f:
        meta = json.load(_f)
    ids  = meta["ids"]
    if meta.get("vocab") not in (None, VOCAB):
        print(f"[draft head] {p} built for vocab {meta['vocab']} != {VOCAB} — ignoring")
        return
    if (not ids or len(ids) != meta.get("k", len(ids)) or len(set(ids)) != len(ids)
            or max(ids) >= VOCAB or min(ids) < 0):
        print(f"[draft head] {p} malformed — ignoring")
        return
    idx = torch.tensor(ids, dtype=torch.long, device=DEVICE)
    w.draft_ids    = idx
    w.draft_lm_fp8 = src_fp8[idx].contiguous()
    w.draft_lm_s   = src_s[:, idx].contiguous()
    if tp_rank == 0:
        print(f"[draft head] shortlist K={len(ids)} "
              f"({w.draft_lm_fp8.numel()/1e6:.1f} MB vs {src_fp8.numel()/1e6:.0f} MB full), "
              f"corpus coverage {meta.get('coverage', float('nan'))*100:.4f}%")
    _load_reasoning_draft_head(w, src_fp8, src_s, tp_rank=tp_rank, tp_size=tp_size)


def _load_reasoning_draft_head(w, src_fp8, src_s, tp_rank: int = 0, tp_size: int = 1):
    """Optionally gather a high-coverage reasoning draft shortlist out of lm_head.

    Target verification always retains the full VOCAB head, so any rare token
    missing from the reasoning shortlist is resampled cleanly from the exact
    target distribution. Set REASONING_DRAFT_VOCAB=0 to use the full head.
    """
    w.reason_draft_ids = None
    w.reason_draft_lm_fp8 = None
    w.reason_draft_lm_s = None
    w.peer_reason_draft_ids = None
    if config.is_disabled(REASONING_DRAFT_VOCAB_PATH):
        return
    p = Path(REASONING_DRAFT_VOCAB_PATH)
    if not p.is_absolute():
        p = config.ROOT / p
    if not p.exists():
        return
    with open(p, encoding="utf-8") as _f:
        meta = json.load(_f)
    ids = meta["ids"]
    if meta.get("vocab") not in (None, VOCAB):
        print(f"[reasoning draft head] {p} built for vocab {meta['vocab']} != {VOCAB} — ignoring")
        return
    if (not ids or len(ids) != meta.get("k", len(ids)) or len(set(ids)) != len(ids)
            or max(ids) >= VOCAB or min(ids) < 0):
        print(f"[reasoning draft head] {p} malformed — ignoring")
        return
    if tp_size == 2:
        half = len(ids) // 2
        local_ids = ids[:half] if tp_rank == 0 else ids[half:]
        idx = torch.tensor(local_ids, dtype=torch.long, device=DEVICE)
        w.reason_draft_ids = idx
        w.reason_draft_lm_fp8 = src_fp8[idx].contiguous()
        w.reason_draft_lm_s = src_s[:, idx].contiguous()
        if tp_rank == 0:
            w.peer_reason_draft_ids = torch.tensor(ids[half:], dtype=torch.long, device=DEVICE)
            print(f"[reasoning draft head] TP2 sharded K={len(local_ids)}/rank "
                  f"({w.reason_draft_lm_fp8.numel()/1e6:.1f} MB/rank vs {src_fp8.numel()/1e6:.0f} MB full)")
        return
    idx = torch.tensor(ids, dtype=torch.long, device=DEVICE)
    w.reason_draft_ids = idx
    w.reason_draft_lm_fp8 = src_fp8[idx].contiguous()
    w.reason_draft_lm_s = src_s[:, idx].contiguous()
    print(f"[reasoning draft head] shortlist K={len(ids)} "
          f"({w.reason_draft_lm_fp8.numel()/1e6:.1f} MB vs {src_fp8.numel()/1e6:.0f} MB full)")

class _Checkpoint:
    """Lazy view of a safetensors checkpoint.

    Reads tensors on demand from memory-mapped shards instead of loading all
    BF16 weights into host RAM simultaneously.
    """

    def __init__(self, path):
        self.shards, self.owner = {}, {}
        for shard in sorted(Path(path).glob("*.safetensors")):
            handle = safe_open(shard, framework="pt", device="cpu")
            self.shards[shard.name] = handle
            for key in handle.keys():
                self.owner[key] = shard.name
        if not self.shards:
            raise FileNotFoundError(f"No .safetensors shards in {path}")

    def __iter__(self):
        return iter(self.owner)

    def __contains__(self, key):
        return key in self.owner

    def __getitem__(self, key):
        return self.shards[self.owner[key]].get_tensor(key)

    def close(self):
        self.shards.clear()


def _embed(w, ids):
    if isinstance(w.embed, PinnedBF16Embedding):
        return embed_lookup_pinned_bf16(ids, w.embed)
    return F.embedding(ids, w.embed)


def load_weights(path, tp_rank: int | None = None, tp_size: int | None = None):
    tp_size = TP_SIZE if tp_size is None else int(tp_size)
    tp_rank = TP_RANK if tp_rank is None else int(tp_rank)
    sd = _Checkpoint(path)
    def t(key): return sd[key].to(DTYPE).to(DEVICE)
    def q(key): return fp8_quant_w(sd[key].to(DTYPE).to(DEVICE))
    def slice0(x):
        if tp_size == 1:
            return x
        n = x.shape[0] // tp_size
        return x[tp_rank * n : (tp_rank + 1) * n].contiguous()
    def slice1(x):
        if tp_size == 1:
            return x
        n = x.shape[1] // tp_size
        return x[:, tp_rank * n : (tp_rank + 1) * n].contiguous()
    def q_row_shard(key):
        return fp8_quant_w(slice0(sd[key]).to(DTYPE).to(DEVICE))
    def q_col_shard(key):
        return fp8_quant_w(slice1(sd[key]).to(DTYPE).to(DEVICE))

    w        = W()
    w.tp_rank = tp_rank
    w.tp_size = tp_size
    if config.get_bool("PINNED_EMBED_OFFLOAD"):
        try:
            w.embed = PinnedBF16Embedding(sd["model.language_model.embed_tokens.weight"])
            print(f"[sash] embed_tokens offloaded to zero-copy pinned host RAM "
                  f"({w.embed.nbytes / 1e6:.1f} MB VRAM saved)", flush=True)
        except Exception as exc:
            print(f"[sash] pinned embed_tokens unavailable ({exc}); keeping on GPU", flush=True)
            w.embed = t("model.language_model.embed_tokens.weight")
    else:
        w.embed = t("model.language_model.embed_tokens.weight")
    w.norm   = t("model.language_model.norm.weight")
    lm_key   = "lm_head.weight" if "lm_head.weight" in sd else "model.language_model.embed_tokens.weight"
    w4_mlp_mode = (config.get_str("W4_MLP") or "off").strip().lower()
    w4_lm_head = config.get_bool("W4_LM_HEAD")
    w4_calib_path = config.get_str("W4_CALIB_PATH") or ""
    w4_skip_layers = config.parse_w4_skip_layers()
    w4_calib = None
    w4_prepacked_layers = None
    if w4_mlp_mode != "off" and w4_calib_path and Path(w4_calib_path).exists():
        raw_calib = torch.load(w4_calib_path, map_location="cpu", weights_only=False)
        if isinstance(raw_calib, dict) and raw_calib.get("format") == "w4_g128_prepacked_v1":
            w4_prepacked_layers = raw_calib["layers"]
            print(
                f"[sash] loaded pre-packed W4_MLP weights from {w4_calib_path} "
                f"(mode={w4_mlp_mode}, layers={len(w4_prepacked_layers)}, skip={sorted(w4_skip_layers)})",
                flush=True,
            )
        else:
            w4_calib = raw_calib
            print(
                f"[sash] loaded W4_MLP calibration from {w4_calib_path} "
                f"(mode={w4_mlp_mode}, skip={sorted(w4_skip_layers)})",
                flush=True,
            )
    elif w4_mlp_mode != "off":
        print(f"[sash] W4_MLP={w4_mlp_mode} (uncalibrated RTN, skip={sorted(w4_skip_layers)})", flush=True)

    w.lm_w4 = None
    w.lm_sg = None
    if w4_lm_head and tp_size == 1:
        lm_cpu = sd[lm_key]
        w.lm_w4, w.lm_sg = pack_w4_g128(lm_cpu, device=DEVICE)
        w.lm_fp8 = None
        w.lm_s = None
        w.draft_ids = None
        w.reason_draft_ids = None
        w.reason_draft_lm_fp8 = None
        w.reason_draft_lm_s = None
        w.peer_reason_draft_ids = None
        if not config.is_disabled(DRAFT_VOCAB_PATH):
            p = Path(DRAFT_VOCAB_PATH)
            if not p.is_absolute():
                p = config.ROOT / p
            if p.exists():
                import json as _json
                with open(p, encoding="utf-8") as _f:
                    meta = _json.load(_f)
                ids = meta["ids"]
                idx_cpu = torch.tensor(ids, dtype=torch.long)
                w.draft_ids = idx_cpu.to(DEVICE)
                w.draft_lm_fp8, w.draft_lm_s = fp8_quant_w(lm_cpu[idx_cpu].to(DTYPE).to(DEVICE))
        del lm_cpu
        print(f"[sash] lm_head quantized to W4-g128 ({(w.lm_w4.nbytes + w.lm_sg.nbytes)/1e6:.1f} MB)", flush=True)
    else:
        lm_fp8_full, lm_s_full = fp8_quant_w(sd[lm_key].to(DTYPE).to(DEVICE))
        if tp_size == 2:
            v_half = VOCAB // 2
            w.lm_fp8 = lm_fp8_full[tp_rank * v_half : (tp_rank + 1) * v_half].contiguous()
            w.lm_s   = lm_s_full[:, tp_rank * v_half : (tp_rank + 1) * v_half].contiguous()
            if config.get_bool("ACTION_GRAMMAR") and config.get_bool("GRAMMAR_SPARSE_HEAD"):
                w._lm_fp8_cpu = lm_fp8_full.cpu()
                w._lm_s_cpu = lm_s_full.cpu()
        else:
            w.lm_fp8, w.lm_s = lm_fp8_full, lm_s_full
        _load_draft_head(w, lm_fp8_full, lm_s_full, tp_rank=tp_rank, tp_size=tp_size)
        del lm_fp8_full, lm_s_full

    w.layers = []
    for i in range(N_LAYERS):
        lp = f"model.language_model.layers.{i}."
        lw = W()
        lw.norm1 = t(lp + "input_layernorm.weight")
        lw.norm2 = t(lp + "post_attention_layernorm.weight")
        lw.w4_mlp_mode = w4_mlp_mode
        lw.gateup_w4 = None
        lw.gateup_sg = None
        lw.down_w4 = None
        lw.down_sg = None
        if w4_mlp_mode != "off" and i not in w4_skip_layers:
            pre_layer = w4_prepacked_layers.get(i) if isinstance(w4_prepacked_layers, dict) else None
            if pre_layer is not None:
                lw.norm2 = pre_layer["norm2"].to(device=DEVICE, dtype=DTYPE)
                gu_w4 = pre_layer["gateup_w4"]
                gu_sg = pre_layer["gateup_sg"]
                dn_w4 = pre_layer["down_w4"]
                dn_sg = pre_layer["down_sg"]
                if tp_size == 2:
                    g_w4, u_w4 = gu_w4.chunk(2, dim=0)
                    g_sg, u_sg = gu_sg.chunk(2, dim=0)
                    lw.gateup_w4 = torch.cat([slice0(g_w4), slice0(u_w4)], dim=0).to(DEVICE).contiguous()
                    lw.gateup_sg = torch.cat([slice0(g_sg), slice0(u_sg)], dim=0).to(device=DEVICE, dtype=DTYPE).contiguous()
                    lw.down_w4 = slice1(dn_w4).to(DEVICE).contiguous()
                    lw.down_sg = slice1(dn_sg).to(device=DEVICE, dtype=DTYPE).contiguous()
                else:
                    lw.gateup_w4 = gu_w4.to(DEVICE).contiguous()
                    lw.gateup_sg = gu_sg.to(device=DEVICE, dtype=DTYPE).contiguous()
                    lw.down_w4 = dn_w4.to(DEVICE).contiguous()
                    lw.down_sg = dn_sg.to(device=DEVICE, dtype=DTYPE).contiguous()
                lw.gateup_fp8 = lw.gateup_s = lw.down_fp8 = lw.down_s = None
            else:
                gate_w = slice0(sd[lp + "mlp.gate_proj.weight"]).to(DTYPE).to(DEVICE)
                up_w   = slice0(sd[lp + "mlp.up_proj.weight"]).to(DTYPE).to(DEVICE)
                down_w = slice1(sd[lp + "mlp.down_proj.weight"]).to(DTYPE).to(DEVICE)
                layer_cal = w4_calib.get(i) if isinstance(w4_calib, dict) else None
                if layer_cal is not None:
                    alpha_gu = float(layer_cal.get("alpha_gateup", layer_cal.get("alpha", 0.35)))
                    alpha_dn = float(layer_cal.get("alpha_down", layer_cal.get("alpha", 0.35)))
                    x_max = layer_cal["x_absmax"].to(DEVICE)
                    w1_max = torch.maximum(gate_w.float().abs().amax(dim=0), up_w.float().abs().amax(dim=0))
                    s1 = compute_smooth_scale(x_max, w1_max, alpha=alpha_gu)
                    # Absorb 1/s1 into post_attention_layernorm (zero runtime overhead)
                    lw.norm2 = ((1.0 + lw.norm2.float()) / s1 - 1.0).to(DTYPE)
                    gate_w = (gate_w.float() * s1[None, :]).to(DTYPE)
                    up_w   = (up_w.float() * s1[None, :]).to(DTYPE)
                    act_sq1 = layer_cal["x_sq_mean"].to(DEVICE).float() / (s1 * s1).clamp(min=1e-12)

                    gate_w4, gate_sg = pack_w4_g128(gate_w, act_sq=act_sq1)
                    up_w4,   up_sg   = pack_w4_g128(up_w,   act_sq=act_sq1)

                    h_max = slice0(layer_cal["h_absmax"]).to(DEVICE)
                    w2_max = down_w.float().abs().amax(dim=0)
                    s2 = compute_smooth_scale(h_max, w2_max, alpha=alpha_dn)
                    # Absorb 1/s2 into up_proj per-row group scales (zero runtime overhead & zero quant loss)
                    up_sg = (up_sg.float() / s2[:, None]).to(DTYPE)
                    down_w = (down_w.float() * s2[None, :]).to(DTYPE)
                    act_sq2 = slice0(layer_cal["h_sq_mean"]).to(DEVICE).float() / (s2 * s2).clamp(min=1e-12)
                    lw.down_w4, lw.down_sg = pack_w4_g128(down_w, act_sq=act_sq2)
                else:
                    gate_w4, gate_sg = pack_w4_g128(gate_w)
                    up_w4,   up_sg   = pack_w4_g128(up_w)
                    lw.down_w4, lw.down_sg = pack_w4_g128(down_w)
                lw.gateup_w4 = torch.cat([gate_w4, up_w4], dim=0).contiguous()
                lw.gateup_sg = torch.cat([gate_sg, up_sg], dim=0).contiguous()
                lw.gateup_fp8 = lw.gateup_s = lw.down_fp8 = lw.down_s = None
                del gate_w, up_w, down_w, gate_w4, gate_sg, up_w4, up_sg
        else:
            gate_fp8, gate_s = q_row_shard(lp + "mlp.gate_proj.weight")
            up_fp8,   up_s   = q_row_shard(lp + "mlp.up_proj.weight")
            lw.gateup_fp8 = torch.cat([gate_fp8, up_fp8], dim=0)
            lw.gateup_s   = torch.cat([gate_s,   up_s  ], dim=1)
            lw.down_fp8, lw.down_s = q_col_shard(lp + "mlp.down_proj.weight")
        if i in ATTN_LAYERS:
            ap = lp + "self_attn."
            q_fp8, q_s = q_row_shard(ap + "q_proj.weight")
            k_fp8, k_s = q_row_shard(ap + "k_proj.weight")
            v_fp8, v_s = q_row_shard(ap + "v_proj.weight")
            # Merge Q/K/V into one matmul; per-column scale_b preserves individual scales.
            lw.qkv_fp8 = torch.cat([q_fp8, k_fp8, v_fp8], dim=0)
            lw.qkv_s   = torch.cat([q_s,   k_s,   v_s  ], dim=1)
            lw.o_fp8, lw.o_s = q_col_shard(ap + "o_proj.weight")
            lw.qn = t(ap + "q_norm.weight")
            lw.kn = t(ap + "k_norm.weight")
        else:
            dp = lp + "linear_attn."
            lw.conv_w   = shard_gdn_qkv(
                sd[dp + "conv1d.weight"].squeeze(1), DN_KEY_HEADS, DN_VAL_HEADS, DN_DIM, tp_rank, tp_size
            ).to(DTYPE).to(DEVICE)
            lw.A_log    = slice0(sd[dp + "A_log"]).to(DTYPE).to(DEVICE)
            lw.dt       = slice0(sd[dp + "dt_bias"]).to(DTYPE).to(DEVICE)
            lw.normw    = t(dp + "norm.weight")
            qkv_sharded = shard_gdn_qkv(
                sd[dp + "in_proj_qkv.weight"], DN_KEY_HEADS, DN_VAL_HEADS, DN_DIM, tp_rank, tp_size
            )
            qkv_fp8, qkv_s = fp8_quant_w(qkv_sharded.to(DTYPE).to(DEVICE))
            z_fp8,   z_s   = q_row_shard(dp + "in_proj_z.weight")
            b_fp8,   b_s   = q_row_shard(dp + "in_proj_b.weight")
            a_fp8,   a_s   = q_row_shard(dp + "in_proj_a.weight")
            lw.in_fp8 = torch.cat([qkv_fp8, z_fp8, b_fp8, a_fp8], dim=0)
            lw.in_s   = torch.cat([qkv_s,   z_s,   b_s,   a_s  ], dim=1)
            lw.in_split = (qkv_fp8.shape[0], z_fp8.shape[0], b_fp8.shape[0])
            lw.out_fp8, lw.out_s  = q_col_shard(dp + "out_proj.weight")
        w.layers.append(lw)

    # MTP head (FP8 projections, BF16 norms; attn & MLP sharded identically to trunk)
    mp = "mtp."
    ap = mp + "layers.0.self_attn."
    w.mtp = W()
    w.mtp.pre_fc_norm_h      = t(mp + "pre_fc_norm_hidden.weight")
    w.mtp.pre_fc_norm_e      = t(mp + "pre_fc_norm_embedding.weight")
    w.mtp.fc_fp8, w.mtp.fc_s = q(mp + "fc.weight")
    w.mtp.norm1              = t(mp + "layers.0.input_layernorm.weight")
    w.mtp.norm2              = t(mp + "layers.0.post_attention_layernorm.weight")
    mq_fp8, mq_s = q_row_shard(ap + "q_proj.weight")
    mk_fp8, mk_s = q_row_shard(ap + "k_proj.weight")
    mv_fp8, mv_s = q_row_shard(ap + "v_proj.weight")
    w.mtp.qkv_fp8 = torch.cat([mq_fp8, mk_fp8, mv_fp8], dim=0)
    w.mtp.qkv_s   = torch.cat([mq_s,   mk_s,   mv_s  ], dim=1)
    w.mtp.o_fp8, w.mtp.o_s  = q_col_shard(ap + "o_proj.weight")
    w.mtp.qn                 = t(ap + "q_norm.weight")
    w.mtp.kn                 = t(ap + "k_norm.weight")
    if w4_mlp_mode != "off":
        mgate_bf16 = slice0(sd[mp + "layers.0.mlp.gate_proj.weight"]).to(DTYPE).to(DEVICE)
        mup_bf16   = slice0(sd[mp + "layers.0.mlp.up_proj.weight"]).to(DTYPE).to(DEVICE)
        w.mtp.gateup_w4, w.mtp.gateup_sg = pack_w4_g128(torch.cat([mgate_bf16, mup_bf16], dim=0), device=DEVICE)
        del mgate_bf16, mup_bf16
        mdown_bf16 = slice1(sd[mp + "layers.0.mlp.down_proj.weight"]).to(DTYPE).to(DEVICE)
        w.mtp.down_w4, w.mtp.down_sg = pack_w4_g128(mdown_bf16, device=DEVICE)
        del mdown_bf16
        w.mtp.gateup_fp8 = w.mtp.gateup_s = None
        w.mtp.down_fp8 = w.mtp.down_s = None
    else:
        mgate_fp8, mgate_s = q_row_shard(mp + "layers.0.mlp.gate_proj.weight")
        mup_fp8,   mup_s   = q_row_shard(mp + "layers.0.mlp.up_proj.weight")
        w.mtp.gateup_fp8 = torch.cat([mgate_fp8, mup_fp8], dim=0)
        w.mtp.gateup_s   = torch.cat([mgate_s,   mup_s  ], dim=1)
        w.mtp.down_fp8, w.mtp.down_s = q_col_shard(mp + "layers.0.mlp.down_proj.weight")
        w.mtp.gateup_w4 = w.mtp.gateup_sg = None
        w.mtp.down_w4 = w.mtp.down_sg = None
    w.mtp.norm               = t(mp + "norm.weight")

    # ── ViT weights (present when model has a vision encoder) ────────────────
    vp = "model.visual."
    if any(k.startswith(vp) for k in sd):
        import json
        with open(Path(path) / "config.json", encoding="utf-8") as _f:
            vcfg = json.load(_f).get("vision_config", {})
        w.vit        = W()
        w.vit.hidden = vcfg["hidden_size"]        # 768 (0.8B) or 1152 (9B)
        w.vit.heads  = vcfg["num_heads"]          # 12 or 16
        w.vit.depth  = vcfg["depth"]              # 12 or 27
        w.vit.merge  = vcfg["spatial_merge_size"] # 2
        shard_vit = (
            tp_size == 2
            and config.get_bool("TP2_SHARD_VIT")
            and (w.vit.heads % tp_size == 0)
            and ((w.vit.hidden // tp_size) % 16 == 0)
        )
        w.vit.tp_sharded = shard_vit
        w.vit.local_heads = w.vit.heads // tp_size if shard_vit else w.vit.heads
        vit_hd = w.vit.hidden // w.vit.heads
        w.vit.patch_w = sd[vp+"patch_embed.proj.weight"].to(DTYPE).to(DEVICE).flatten(1)  # [hidden, 3*T*P*P]
        w.vit.patch_b = sd[vp+"patch_embed.proj.bias"].to(DTYPE).to(DEVICE)
        w.vit.pos_emb = sd[vp+"pos_embed.weight"].to(DTYPE).to(DEVICE)   # [2304, hidden]
        w.vit.blocks  = []
        qt = fp8_quant_w_tensor
        for i in range(w.vit.depth):
            bp = vp + f"blocks.{i}."; vb = W()
            vb.n1w = t(bp+"norm1.weight"); vb.n1b = t(bp+"norm1.bias")
            vb.n2w = t(bp+"norm2.weight"); vb.n2b = t(bp+"norm2.bias")
            if shard_vit:
                qkv_w = shard_vit_qkv(sd[bp+"attn.qkv.weight"], w.vit.heads, vit_hd, tp_rank, tp_size)
                qkv_b = shard_vit_qkv(sd[bp+"attn.qkv.bias"], w.vit.heads, vit_hd, tp_rank, tp_size)
                proj_w = slice1(sd[bp+"attn.proj.weight"])
                fc1_full = sd[bp+"mlp.linear_fc1.weight"]
                fc1_b_full = sd[bp+"mlp.linear_fc1.bias"]
                fc2_full = sd[bp+"mlp.linear_fc2.weight"]
                s0, s1 = vit_fc1_slice(fc1_full.shape[0], tp_rank, tp_size)
                fc1_w = fc1_full[s0:s1].contiguous()
                fc1_b = fc1_b_full[s0:s1].contiguous()
                fc2_w = fc2_full[:, s0:s1].contiguous()
                vb.qkv_fp8, vb.qkv_s = qt(qkv_w.to(DEVICE)); vb.qkv_b = qkv_b.to(DTYPE).to(DEVICE)
                vb.proj_fp8, vb.proj_s = qt(proj_w.to(DEVICE)); vb.proj_b = t(bp+"attn.proj.bias")
                vb.fc1_fp8, vb.fc1_s = qt(fc1_w.to(DEVICE)); vb.fc1_b = fc1_b.to(DTYPE).to(DEVICE)
                vb.fc2_fp8, vb.fc2_s = qt(fc2_w.to(DEVICE)); vb.fc2_b = t(bp+"mlp.linear_fc2.bias")
            else:
                vb.qkv_fp8, vb.qkv_s = qt(sd[bp+"attn.qkv.weight"].to(DEVICE)); vb.qkv_b = t(bp+"attn.qkv.bias")
                vb.proj_fp8, vb.proj_s = qt(sd[bp+"attn.proj.weight"].to(DEVICE)); vb.proj_b = t(bp+"attn.proj.bias")
                vb.fc1_fp8, vb.fc1_s = qt(sd[bp+"mlp.linear_fc1.weight"].to(DEVICE)); vb.fc1_b = t(bp+"mlp.linear_fc1.bias")
                vb.fc2_fp8, vb.fc2_s = qt(sd[bp+"mlp.linear_fc2.weight"].to(DEVICE)); vb.fc2_b = t(bp+"mlp.linear_fc2.bias")
            pad_k = ((vb.fc2_fp8.shape[1] + 127) // 128) * 128
            if pad_k > vb.fc2_fp8.shape[1]:
                vb.fc2_fp8 = F.pad(vb.fc2_fp8, (0, pad_k - vb.fc2_fp8.shape[1])).contiguous()
            w.vit.blocks.append(vb)
        mp2 = vp + "merger."
        w.vit.mn_w   = t(mp2+"norm.weight");           w.vit.mn_b   = t(mp2+"norm.bias")
        w.vit.mfc1_fp8, w.vit.mfc1_s = qt(sd[mp2+"linear_fc1.weight"].to(DEVICE)); w.vit.mfc1_b = t(mp2+"linear_fc1.bias")
        w.vit.mfc2_fp8, w.vit.mfc2_s = qt(sd[mp2+"linear_fc2.weight"].to(DEVICE)); w.vit.mfc2_b = t(mp2+"linear_fc2.bias")
    else:
        w.vit = None

    sd.close(); gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return w

# ── per-request state ─────────────────────────────────────────────────────────
class Req:
    """Two cursors, because M-RoPE decouples them.

    `pos` counts KV slots: one per token, it is where the next token's K/V is written
    and what the capacity check bounds.

    `rope_pos` is the M-RoPE position the next token is *encoded* at.  An image
    advances it by max(grid_h, grid_w) — 40 for the 880-token frames here — not by its
    token count, so the two diverge by 840 per image.  Keeping one counter for both is
    the bug this splits apart: prefill compressed correctly (matching HF's
    get_rope_index) while decode read `pos`, so every generated token sat 840
    positions past the prompt it was continuing.
    """
    def __init__(self):
        self.pos      = 0
        self.rope_pos = 0

# ── prefill helpers ───────────────────────────────────────────────────────────
def attn_prefill(h_fp8, sa, lw, ex, i, rope_cos, rope_sin, kv_start, return_scaled: bool = False):
    """kv_start: host-side cache offset for this chunk (== req.pos, prefill is eager)."""
    B, T, _ = h_fp8.shape
    qkv = fp8_linear(h_fp8, sa, lw.qkv_fp8, lw.qkv_s)
    v   = qkv[..., (LOCAL_Q_HEADS * 2 + LOCAL_KV_HEADS) * HEAD_DIM:].view(B, T, LOCAL_KV_HEADS, HEAD_DIM)
    ROT_HALF = ROT_DIMS // 2
    q, k, gate = fused_qk_norm_rope_prefill(
        qkv, lw.qn, lw.kn,
        rope_cos[:, :ROT_HALF], rope_sin[:, :ROT_HALF],
        Q_HEADS=LOCAL_Q_HEADS, KV_HEADS=LOCAL_KV_HEADS, HEAD_DIM=HEAD_DIM, ROT_HALF=ROT_HALF,
    )
    q4 = q.view(B, T, LOCAL_Q_HEADS, HEAD_DIM)
    k4 = k.view(B, T, LOCAL_KV_HEADS, HEAD_DIM)
    out = ex.kv_backend.prefill_attn(ex, i, q4, k4, v, kv_start)
    out_fp8, sa2 = fused_sigmoid_mul_fp8(out.reshape(B, T, -1), gate.view(B, T, -1))
    return _fp8_linear_or_raw(out_fp8, sa2, lw.o_fp8, lw.o_s, raw_ok=return_scaled)

def dn_prefill(h_fp8, sa, lw, ex, i, return_scaled: bool = False):
    B, T, _ = h_fp8.shape
    qk_inner = LOCAL_DN_KEY_HEADS * DN_DIM
    v_inner  = LOCAL_DN_VAL_HEADS * DN_DIM
    out = fp8_linear(h_fp8, sa, lw.in_fp8, lw.in_s)
    iqkv, iz, ib = lw.in_split
    qkv, z, b, a = out.split([iqkv, iz, ib, ib], dim=-1)
    conv, rec_in, *_ = ex.dn[i]
    qkv_t    = qkv.transpose(1, 2)
    qkv_conv = causal_conv1d_fn(qkv_t, lw.conv_w, bias=None, activation="silu",
                                initial_states=conv).transpose(1, 2)
    keep = DN_CONV - 1
    if T >= keep:
        conv.copy_(qkv_t[:, :, -keep:])
    else:
        conv.copy_(torch.cat([conv[:, :, T:], qkv_t], dim=-1))
    q_raw, k_raw, v_raw = qkv_conv.split([qk_inner, qk_inner, v_inner], dim=-1)
    v = v_raw.view(B, T, LOCAL_DN_VAL_HEADS, DN_DIM)
    ratio = LOCAL_DN_VAL_HEADS // LOCAL_DN_KEY_HEADS
    preprocess = gdn_prefill_preprocess
    if config.get_bool("GDN_PREFILL_GVA"):
        # FLA natively maps HV value heads onto H key heads; keep Q/K compact
        # and preserve this path's existing BF16 normalization/gate rounding.
        from sash.kernels.gdn_prefill_gva import gdn_prefill_preprocess_gva
        preprocess = gdn_prefill_preprocess_gva
    q, k, g, beta = preprocess(
        q_raw.reshape(B, T, LOCAL_DN_KEY_HEADS, DN_DIM),
        k_raw.reshape(B, T, LOCAL_DN_KEY_HEADS, DN_DIM),
        b, a, lw.A_log, lw.dt, ratio=ratio)
    out, state = chunk_gated_delta_rule(q, k, v, g=g, beta=beta,
                                        use_qk_l2norm_in_kernel=False,
                                        output_final_state=True, initial_state=rec_in)
    rec_in.copy_(state)
    z4d   = z.view(B, T, LOCAL_DN_VAL_HEADS, DN_DIM)
    gated_fp8, sa2 = fused_rms_norm_gated_fp8(out.reshape(B * T, LOCAL_DN_VAL_HEADS, DN_DIM),
                                               z4d.reshape(B * T, LOCAL_DN_VAL_HEADS, DN_DIM), lw.normw)
    return _fp8_linear_or_raw(gated_fp8.view(B, T, v_inner), sa2, lw.out_fp8, lw.out_s, raw_ok=return_scaled)

def _layer_prefill_step(x, prev_down, prev_sa, prev_sb, lw, ex, i, rope_cos, rope_sin, kv_start, defer_down: bool):
    B, T, D = x.shape
    M = B * T
    tp_ctx = getattr(ex, "tp_ctx", None)
    if prev_down is None:
        h_fp8, sa = fused_rms_norm_fp8(x, lw.norm1)
    elif prev_sa is not None:
        if tp_ctx is not None:
            h_fp8, sa = tp_ctx.scaled_allreduce_add_rms_norm_fp8(prev_down, prev_sa, prev_sb, x, lw.norm1)
        else:
            h_fp8, sa = fused_add_rms_norm_fp8_scaled(x, prev_down, prev_sa, prev_sb, lw.norm1)
    else:
        h_fp8, sa = fused_add_rms_norm_fp8(x, prev_down, lw.norm1)

    use_w4_qqq = (getattr(lw, "gateup_w4", None) is not None and lw.w4_mlp_mode == "qqq")
    h_res = (attn_prefill(h_fp8, sa, lw, ex, i, rope_cos, rope_sin, kv_start, return_scaled=not use_w4_qqq)
             if i in ATTN_LAYERS else dn_prefill(h_fp8, sa, lw, ex, i, return_scaled=not use_w4_qqq))

    if use_w4_qqq:
        if tp_ctx is not None:
            tp_ctx.allreduce_bf16_(h_res)
        if M <= 4:
            h2 = fused_add_gemma_rms_norm(x, h_res, lw.norm2)
            gate, up = w4a16_decode_gemm(h2, lw.gateup_w4, lw.gateup_sg).chunk(2, dim=-1)
            act = fused_silu_mul_bf16(gate, up)
            down = w4a16_decode_gemm(act, lw.down_w4, lw.down_sg)
        else:
            x_i8, sa_i8 = fused_add_gemma_rms_norm_int8(x, h_res, lw.norm2)
            gate, up = w4a8_qqq_gemm_prequant(
                x_i8, sa_i8, lw.gateup_w4, lw.gateup_sg, orig_prefix_shape=(B, T)
            ).chunk(2, dim=-1)
            act_i8, sa2_i8 = fused_silu_mul_int8(gate, up)
            down = w4a8_qqq_gemm_prequant(
                act_i8, sa2_i8, lw.down_w4, lw.down_sg, orig_prefix_shape=(B, T)
            )
        if tp_ctx is not None:
            tp_ctx.allreduce_bf16_(down)
        return (down, None, None) if defer_down else (x + down)

    if isinstance(h_res, tuple):
        if tp_ctx is not None:
            h_fp8, sa = tp_ctx.scaled_allreduce_add_rms_norm_fp8(*h_res, x, lw.norm2)
        else:
            h_fp8, sa = fused_add_rms_norm_fp8_scaled(x, *h_res, lw.norm2)
    else:
        if tp_ctx is not None:
            tp_ctx.allreduce_bf16_(h_res)
        h_fp8, sa = fused_add_rms_norm_fp8(x, h_res, lw.norm2)

    if getattr(lw, "gateup_w4", None) is not None:
        use_f16 = (lw.w4_mlp_mode == "fp8_f16")
        gate, up = w4a8_fp8_gemm(h_fp8, sa, lw.gateup_w4, lw.gateup_sg, use_fp16_acc=use_f16).chunk(2, dim=-1)
        act_fp8, sa2 = fused_silu_mul_fp8(gate, up)
        down = w4a8_fp8_gemm(act_fp8, sa2, lw.down_w4, lw.down_sg, use_fp16_acc=use_f16)
        if tp_ctx is not None:
            tp_ctx.allreduce_bf16_(down)
        return (down, None, None) if defer_down else (x + down)

    if _use_tens_f32_fp8(M, D, lw.gateup_fp8.shape[0]) and sa.numel() == M:
        gu_raw = _fp8_mm_raw(h_fp8.reshape(M, D), lw.gateup_fp8)
        act_fp8, sa2 = fused_silu_mul_fp8_scaled(gu_raw, sa, lw.gateup_s)
        if defer_down:
            if tp_ctx is None or i + 1 < N_LAYERS:
                return _fp8_mm_raw(act_fp8, lw.down_fp8), sa2, lw.down_s
            down = fp8_linear(act_fp8, sa2, lw.down_fp8, lw.down_s).reshape(B, T, D)
            tp_ctx.allreduce_bf16_(down)
            return down, None, None
        down = fp8_linear(act_fp8, sa2, lw.down_fp8, lw.down_s).reshape(B, T, D)
        if tp_ctx is not None:
            tp_ctx.allreduce_bf16_(down)
        return x + down
    gate, up = fp8_linear(h_fp8, sa, lw.gateup_fp8, lw.gateup_s).chunk(2, dim=-1)
    act_fp8, sa2 = fused_silu_mul_fp8(gate, up)
    down = fp8_linear(act_fp8, sa2, lw.down_fp8, lw.down_s)
    if tp_ctx is not None:
        tp_ctx.allreduce_bf16_(down)
    return (down, None, None) if defer_down else (x + down)

def _prefill_layers(x, ex, rope_cos, rope_sin, kv_start, keep_tail: int = 1):
    B, T, D = x.shape
    prev_down = prev_sa = prev_sb = None
    for i, lw in enumerate(ex.w.layers):
        prev_down, prev_sa, prev_sb = _layer_prefill_step(
            x, prev_down, prev_sa, prev_sb, lw, ex, i, rope_cos, rope_sin, kv_start, defer_down=True,
        )
    if prev_sa is not None:
        k = max(1, min(T, int(keep_tail)))
        last_raw = prev_down.reshape(B, T, D)[:, -k:, :].reshape(B * k, D)
        last_sa  = prev_sa.reshape(B, T, 1)[:, -k:, :].reshape(B * k, 1)
        x[:, -k:, :].add_(fp8_epilogue_scale(last_raw, last_sa, prev_sb, out_dtype=DTYPE).reshape(B, k, D))
    elif prev_down is not None:
        k = max(1, min(T, int(keep_tail)))
        x[:, -k:, :].add_(prev_down[:, -k:, :])
    return x

def _populate_mtp_prefill_chunk(ex, e_tail, x_tail, rc_tail, rs_tail, max_tokens: int):
    L = int(x_tail.shape[1])
    M = min(max(L - 1, 0), max(0, int(max_tokens)))
    if M <= 0 or getattr(ex, "mtp_kc", None) is None:
        return 0
    cur = int(getattr(ex, "_mtp_seq_cpu", ex.mtp_seq.item()))
    avail = ex.mtp_max_len - cur
    if avail <= 0:
        return 0
    if M > avail:
        M = avail
    w = ex.w
    mtp = w.mtp
    start = L - 1 - M
    e_in = e_tail[:, start + 1 : L]
    h_in = gemma_norm(x_tail[:, start : L - 1], w.norm)
    c_in = rc_tail[start : L - 1]
    s_in = rs_tail[start : L - 1]
    cat = torch.cat(
        [gemma_rms_norm(e_in, mtp.pre_fc_norm_e), gemma_rms_norm(h_in, mtp.pre_fc_norm_h)],
        dim=-1,
    )
    cat_fp8, sa0 = fp8_quant_act(cat)
    h_fc = fp8_linear(cat_fp8, sa0, mtp.fc_fp8, mtp.fc_s)
    h_n1_fp8, sa1 = fused_rms_norm_fp8(h_fc, mtp.norm1)
    qkv = fp8_linear(h_n1_fp8, sa1, mtp.qkv_fp8, mtp.qkv_s)
    v = qkv[..., (LOCAL_Q_HEADS * 2 + LOCAL_KV_HEADS) * HEAD_DIM :].view(1, M, LOCAL_KV_HEADS, HEAD_DIM)
    _, k = fused_qk_norm_rope(qkv, mtp.qn, mtp.kn, c_in, s_in, Q_HEADS=LOCAL_Q_HEADS, KV_HEADS=LOCAL_KV_HEADS)
    ex.mtp_kc[:, cur : cur + M].copy_(k.view(1, M, LOCAL_KV_HEADS, HEAD_DIM))
    ex.mtp_vc[:, cur : cur + M].copy_(v)
    ex.mtp_seq += M
    if hasattr(ex, "_mtp_seq_cpu"):
        ex._mtp_seq_cpu += M
    return M

def _prefill(input_ids, ex, req, pixel_values=None, grid_thw=None):
    T = input_ids.shape[1]
    x = _embed(ex.w, input_ids)
    vis_override = getattr(ex, "_next_prefill_vision_embeds", None)
    skip_lm_head = bool(getattr(ex, "_next_prefill_skip_lm_head", False))
    p2p_vis_rows = int(getattr(ex, "_next_prefill_p2p_vis_rows", 0))
    ex._next_prefill_vision_embeds = None
    ex._next_prefill_skip_lm_head = False
    ex._next_prefill_p2p_vis_rows = 0
    tp_ctx = getattr(ex, "tp_ctx", None)
    if p2p_vis_rows > 0 and tp_ctx is not None and tp_ctx.rank == 1:
        vis = torch.empty((p2p_vis_rows, HIDDEN), dtype=DTYPE, device=DEVICE)
        tp_ctx.bcast_bf16_(vis)
        insert_vision(x, input_ids, vis, st.IMAGE_PAD_ID)
        pos_ids = compute_prefill_position_ids(input_ids, grid_thw, req.rope_pos)
        use_mrope = True
    elif vis_override is not None:
        if p2p_vis_rows > 0 and tp_ctx is not None and tp_ctx.rank == 0:
            tp_ctx.bcast_bf16_(vis_override)
        insert_vision(x, input_ids, vis_override, st.IMAGE_PAD_ID)
        pos_ids = compute_prefill_position_ids(input_ids, grid_thw, req.rope_pos)
        use_mrope = True
    elif pixel_values is not None and ex.w.vit is not None:
        vis = vit_forward(pixel_values, grid_thw, ex.w.vit)   # [N_vis, HIDDEN]
        if p2p_vis_rows > 0 and tp_ctx is not None and tp_ctx.rank == 0:
            tp_ctx.bcast_bf16_(vis)
        cpu_grid = getattr(grid_thw, "_cpu_grid", None)
        if cpu_grid is None:
            cpu_grid = grid_thw.tolist()
        t_l, h_l, w_l = cpu_grid[-1]
        n_vis_last = (int(t_l) * int(h_l) * int(w_l)) // (ex.w.vit.merge ** 2)
        ex._last_turn_vision = (
            (vis[-n_vis_last:].clone(), (int(t_l), int(h_l), int(w_l)))
            if vis.shape[0] >= n_vis_last > 0 else None
        )
        insert_vision(x, input_ids, vis, st.IMAGE_PAD_ID)
        # M-RoPE: per-token 3D position ids for image+text, starting from the M-RoPE
        # cursor rather than the token count — see Req.
        pos_ids = compute_prefill_position_ids(input_ids, grid_thw, req.rope_pos)
        use_mrope = True
    else:
        ex._last_turn_vision = None
        use_mrope = False

    mtp_cap = getattr(ex, "_next_prefill_mtp_cap", None)
    mtp_limit = (0 if not MTP_LOCAL_PREFILL
                 else MTP_LOCAL_MAX_CHUNK if mtp_cap is None
                 else max(0, int(mtp_cap)))

    if T <= PREFILL_CHUNK:
        rope_cos, rope_sin = (build_rope_mrope(pos_ids) if use_mrope
                              else build_rope(T, offset=req.rope_pos))
        m_keep = min(T, mtp_limit + 1) if mtp_limit > 0 and T > 1 else 1
        e_tail = x[:, -m_keep:].clone() if mtp_limit > 0 and T > 1 else None
        x_last = _prefill_layers(x, ex, rope_cos, rope_sin, req.pos, keep_tail=m_keep)
        rc_last, rs_last = rope_cos, rope_sin
        ex.kv_seq += T
        req.pos   += T
    else:
        start_pos = req.rope_pos
        x_last = e_tail = rc_last = rs_last = None
        m_keep = 1
        for c0 in range(0, T, PREFILL_CHUNK):
            c1   = min(c0 + PREFILL_CHUNK, T)
            x_c  = x[:, c0:c1].contiguous()
            rope_cos, rope_sin = (build_rope_mrope(pos_ids[:, c0:c1]) if use_mrope
                                  else build_rope(c1 - c0, offset=start_pos + c0))
            if c1 == T and mtp_limit > 0 and (c1 - c0) > 1:
                m_keep = min(c1 - c0, mtp_limit + 1)
                e_tail = x_c[:, -m_keep:].clone()
            else:
                m_keep = 1
            # req.pos is advanced at the end of each chunk, so it is start_pos + c0 here.
            x_last = _prefill_layers(x_c, ex, rope_cos, rope_sin, req.pos, keep_tail=m_keep)
            rc_last, rs_last = rope_cos, rope_sin
            ex.kv_seq += (c1 - c0)
            req.pos   += (c1 - c0)

    # Continue decoding from where the encoded positions actually ended.  For the text
    # path that is start + T; with an image it is far short of it.
    if use_mrope:
        next_rope = getattr(pos_ids, "_next_rope", None)
        req.rope_pos = next_rope if next_rope is not None else (int(pos_ids.max().item()) + 1)
    else:
        req.rope_pos += T

    if e_tail is not None:
        _populate_mtp_prefill_chunk(
            ex, e_tail, x_last[:, -m_keep:, :], rc_last[-m_keep:], rs_last[-m_keep:], mtp_limit,
        )

    hidden_last = gemma_norm(x_last[:, -1:, :], ex.w.norm)   # [B, 1, HIDDEN]
    if skip_lm_head:
        return hidden_last, None
    # Only compute lm_head for the last token — avoids [T, VOCAB] tensor at long context.
    tp_ctx = getattr(ex, "tp_ctx", None)
    if tp_ctx is not None:
        v_half = ex.w.lm_fp8.shape[0]
        half = fp8w_bf16a_gemm(hidden_last, ex.w.lm_fp8, ex.w.lm_s)
        if tp_ctx.rank == 0:
            full = torch.empty((1, 1, VOCAB), dtype=DTYPE, device=hidden_last.device)
            full[..., :v_half].copy_(half)
            tp_ctx.gather_vocab_half_bf16(full, 1, v_half)
            return hidden_last, full
        tp_ctx.gather_vocab_half_bf16(half, 1, v_half)
        return hidden_last, None
    if getattr(ex.w, "lm_w4", None) is not None:
        return hidden_last, w4a16_decode_gemm(hidden_last, ex.w.lm_w4, ex.w.lm_sg)
    return hidden_last, fp8w_bf16a_gemm(hidden_last, ex.w.lm_fp8, ex.w.lm_s)  # [B, 1, VOCAB]

# ── decode helpers ────────────────────────────────────────────────────────────
def attn_decode(h, lw, ex, i, cos, sin):
    B, T, _ = h.shape
    qkv  = fp8w_bf16a_gemm(h, lw.qkv_fp8, lw.qkv_s)
    gate = qkv[..., :LOCAL_Q_HEADS*2*HEAD_DIM].view(B*T, LOCAL_Q_HEADS, 2*HEAD_DIM)[..., HEAD_DIM:].reshape(B, T, -1)
    v    = qkv[..., (LOCAL_Q_HEADS*2 + LOCAL_KV_HEADS)*HEAD_DIM:].view(B, T, LOCAL_KV_HEADS, HEAD_DIM)
    q, k = fused_qk_norm_rope(qkv, lw.qn, lw.kn, cos, sin,
                               Q_HEADS=LOCAL_Q_HEADS, KV_HEADS=LOCAL_KV_HEADS)
    q4 = q.view(B, T, LOCAL_Q_HEADS, HEAD_DIM)
    k4 = k.view(B, T, LOCAL_KV_HEADS, HEAD_DIM)
    out = ex.kv_backend.decode_attn(ex, i, q4, k4, v, ex.kv_seq)
    gate_out = fused_sigmoid_mul_bf16(out.reshape(B, T, -1), gate)
    res = fp8w_bf16a_gemm(gate_out, lw.o_fp8, lw.o_s)
    if getattr(ex, "tp_ctx", None) is not None:
        ex.tp_ctx.allreduce_bf16_(res, channel="decode")
    return res


def dn_decode_spec_t4(h, lw, ex, i):
    """T4 conv/recurrence fusion; preserve all three speculative rollback states."""
    B = h.shape[0]
    assert B == 1, "GDN T4 kernel supports the single-session executor only"
    qk_inner = LOCAL_DN_KEY_HEADS * DN_DIM
    v_inner = LOCAL_DN_VAL_HEADS * DN_DIM
    conv, rec_in, rec0, rec1, rec2, _, mid0, mid1, mid2 = ex.dn[i]
    out = fp8w_bf16a_gemm(h, lw.in_fp8, lw.in_s)
    iqkv, iz, ib = lw.in_split
    qkv, z, b, a = out.split([iqkv, iz, ib, ib], dim=-1)
    qkv_all = causal_conv1d_t4(qkv, conv, mid0, mid1, mid2, lw.conv_w)
    q = qkv_all[..., :qk_inner].view(B, 4, LOCAL_DN_KEY_HEADS, DN_DIM)
    k = qkv_all[..., qk_inner:2*qk_inner].view(B, 4, LOCAL_DN_KEY_HEADS, DN_DIM)
    v = qkv_all[..., 2*qk_inner:].view(B, 4, LOCAL_DN_VAL_HEADS, DN_DIM)
    out4, rec0, rec1, rec2 = gdn_t4(lw.A_log, a, b, lw.dt, q, k, v,
                                  rec_in, scale=DN_DIM ** -0.5,
                                  rec0=rec0, rec1=rec1, rec2=rec2)
    if ex.capturing or getattr(ex, "_record_dn_snaps", False):
        ex.dn[i][2] = rec0
        ex.dn[i][3] = rec1
        ex.dn[i][4] = rec2
    gated = gdn_norm4_contiguous(out4, z, lw.normw)
    res = fp8w_bf16a_gemm(gated.view(B, 4, v_inner), lw.out_fp8, lw.out_s)
    if getattr(ex, "tp_ctx", None) is not None:
        ex.tp_ctx.allreduce_bf16_(res, channel="decode")
    return res


def layer_decode(x, prev_down, lw, ex, i, cos, sin):
    # prev_down: down_proj output from previous layer (None only for layer 0).
    if prev_down is None:
        h = gemma_rms_norm(x, lw.norm1)
    else:
        h = fused_add_gemma_rms_norm(x, prev_down, lw.norm1)
    if i in ATTN_LAYERS:
        h = attn_decode(h, lw, ex, i, cos, sin)
    else:
        h = dn_decode_spec_t4(h, lw, ex, i)
    h2 = fused_add_gemma_rms_norm(x, h, lw.norm2)
    if getattr(lw, "gateup_w4", None) is not None:
        gate, up = w4a16_decode_gemm(h2, lw.gateup_w4, lw.gateup_sg).chunk(2, dim=-1)
        act = fused_silu_mul_bf16(gate, up)
        down = w4a16_decode_gemm(act, lw.down_w4, lw.down_sg)
    else:
        gate, up = fp8w_bf16a_gemm(h2, lw.gateup_fp8, lw.gateup_s).chunk(2, dim=-1)
        act = fused_silu_mul_bf16(gate, up)
        down = fp8w_bf16a_gemm(act, lw.down_fp8, lw.down_s)
    if getattr(ex, "tp_ctx", None) is not None:
        ex.tp_ctx.allreduce_bf16_(down, channel="decode")
    return x, down  # return down un-added


def decode_trunk_forward(x, w, ex, cos, sin):
    """Run all 32 decode layers + final RMSNorm -> BF16 hidden [B, T, HIDDEN].

    When `ArchProfile.fused_fp8_decode` is enabled (default on Hopper SM90;
    opt-in via `FUSED_FP8_DECODE=1` on SM120), uses native FP8xFP8 decode GEMMs
    with SPLIT_K=1 expanding projections and single-pass fused Split-K reduce +
    (optional NV12 P2P AllReduce when TP_SIZE=2) + residual add + RMSNorm +
    row-wise FP8 quantization epilogues.
    """
    B, T, _ = x.shape
    has_w4_mlp = any(getattr(lw, "gateup_w4", None) is not None for lw in w.layers)
    if has_w4_mlp or not (B == 1 and T == 4 and is_fused_fp8_decode_enabled(x.device)):
        down = None
        for i, lw in enumerate(w.layers):
            x, down = layer_decode(x, down, lw, ex, i, cos, sin)
        return fused_add_gemma_rms_norm(x, down, w.norm)

    tp_ctx = getattr(ex, "tp_ctx", None)
    qk_inner = LOCAL_DN_KEY_HEADS * DN_DIM
    record_snaps = ex.capturing or getattr(ex, "_record_dn_snaps", False)
    h_fp8, h_sc = gemma_rms_norm_fp8_row(x, w.layers[0].norm1)
    for i, lw in enumerate(w.layers):
        if i in ATTN_LAYERS:
            qkv = fp8a_decode_gemm(h_fp8, h_sc, lw.qkv_fp8, lw.qkv_s).view(B, T, -1)
            gate = qkv[..., :LOCAL_Q_HEADS*2*HEAD_DIM].view(B*T, LOCAL_Q_HEADS, 2*HEAD_DIM)[..., HEAD_DIM:].reshape(B, T, -1)
            v    = qkv[..., (LOCAL_Q_HEADS*2 + LOCAL_KV_HEADS)*HEAD_DIM:].view(B, T, LOCAL_KV_HEADS, HEAD_DIM)
            q, k = fused_qk_norm_rope(qkv, lw.qn, lw.kn, cos, sin,
                                      Q_HEADS=LOCAL_Q_HEADS, KV_HEADS=LOCAL_KV_HEADS)
            q4 = q.view(B, T, LOCAL_Q_HEADS, HEAD_DIM)
            k4 = k.view(B, T, LOCAL_KV_HEADS, HEAD_DIM)
            out = ex.kv_backend.decode_attn(ex, i, q4, k4, v, ex.kv_seq)
            go_fp8, go_sc = sigmoid_mul_fp8_row(out.reshape(B, T, -1), gate)
            o_part, o_sk = fp8a_decode_gemm_part(go_fp8, go_sc, lw.o_fp8, lw.o_s)
            h2_fp8, h2_sc = splitk_add_rms_norm_fp8(o_part, lw.o_s, x, lw.norm2, o_sk, tp_ctx=tp_ctx)
        else:
            conv, rec_in, rec0, rec1, rec2, _, mid0, mid1, mid2 = ex.dn[i]
            in_out = fp8a_decode_gemm(h_fp8, h_sc, lw.in_fp8, lw.in_s).view(B, T, -1)
            iqkv, iz, ib = lw.in_split
            qkv, z, b, a = in_out.split([iqkv, iz, ib, ib], dim=-1)
            qkv_all = causal_conv1d_t4(qkv, conv, mid0, mid1, mid2, lw.conv_w)
            q = qkv_all[..., :qk_inner].view(B, 4, LOCAL_DN_KEY_HEADS, DN_DIM)
            k = qkv_all[..., qk_inner:2*qk_inner].view(B, 4, LOCAL_DN_KEY_HEADS, DN_DIM)
            v = qkv_all[..., 2*qk_inner:].view(B, 4, LOCAL_DN_VAL_HEADS, DN_DIM)
            out4, rec0, rec1, rec2 = gdn_t4(lw.A_log, a, b, lw.dt, q, k, v,
                                            rec_in, scale=DN_DIM ** -0.5,
                                            rec0=rec0, rec1=rec1, rec2=rec2)
            if record_snaps:
                ex.dn[i][2] = rec0
                ex.dn[i][3] = rec1
                ex.dn[i][4] = rec2
            g_fp8, g_sc = gdn_norm4_fp8_row(out4, z, lw.normw)
            o_part, o_sk = fp8a_decode_gemm_part(g_fp8, g_sc, lw.out_fp8, lw.out_s)
            h2_fp8, h2_sc = splitk_add_rms_norm_fp8(o_part, lw.out_s, x, lw.norm2, o_sk, tp_ctx=tp_ctx)

        gu = fp8a_decode_gemm(h2_fp8, h2_sc, lw.gateup_fp8, lw.gateup_s)
        act_fp8, act_sc = silu_mul_fp8_row(gu)
        d_part, d_sk = fp8a_decode_gemm_part(act_fp8, act_sc, lw.down_fp8, lw.down_s)
        if i + 1 < N_LAYERS:
            h_fp8, h_sc = splitk_add_rms_norm_fp8(
                d_part, lw.down_s, x, w.layers[i + 1].norm1, d_sk, tp_ctx=tp_ctx)
        else:
            return splitk_add_gemma_rms_norm_bf16(d_part, lw.down_s, x, w.norm, d_sk, tp_ctx=tp_ctx)

# ── MTP helpers ───────────────────────────────────────────────────────────────
def _mtp_attn(h, ex, cos, sin):
    B, T, _ = h.shape
    w    = ex.w
    qkv  = fp8w_bf16a_gemm(h, w.mtp.qkv_fp8, w.mtp.qkv_s)
    gate = qkv[..., :LOCAL_Q_HEADS*2*HEAD_DIM].view(B*T, LOCAL_Q_HEADS, 2*HEAD_DIM)[..., HEAD_DIM:].reshape(B, T, -1)
    v    = qkv[..., (LOCAL_Q_HEADS*2 + LOCAL_KV_HEADS)*HEAD_DIM:].view(B, T, LOCAL_KV_HEADS, HEAD_DIM)
    q, k = fused_qk_norm_rope(qkv, w.mtp.qn, w.mtp.kn, cos, sin,
                               Q_HEADS=LOCAL_Q_HEADS, KV_HEADS=LOCAL_KV_HEADS)
    ex.mtp_seq.clamp_(max=ex.mtp_max_len - T)   # guard BEFORE write: saturate rather than run off the buffer
    out = flash_attn_with_kvcache(q.view(B, T, LOCAL_Q_HEADS, HEAD_DIM), ex.mtp_kc, ex.mtp_vc,
                                  k=k.view(B, T, LOCAL_KV_HEADS, HEAD_DIM), v=v,
                                  cache_seqlens=ex.mtp_seq, causal=True)
    ex.mtp_seq += T
    gate_out = fused_sigmoid_mul_bf16(out.reshape(B, T, -1), gate)
    res = fp8w_bf16a_gemm(gate_out, w.mtp.o_fp8, w.mtp.o_s)
    if getattr(ex, "tp_ctx", None) is not None:
        ex.tp_ctx.allreduce_bf16_(res, channel="mtp")
    return res

def _mtp_body(h, ex, cos, sin):
    w = ex.w
    tp_ctx = getattr(ex, "tp_ctx", None)
    h_n = gemma_rms_norm(h, w.mtp.norm1)
    attn_out = _mtp_attn(h_n, ex, cos, sin)
    h_n2 = fused_add_gemma_rms_norm(h, attn_out, w.mtp.norm2)
    if getattr(w.mtp, "gateup_w4", None) is not None:
        gate, up = w4a16_decode_gemm(h_n2, w.mtp.gateup_w4, w.mtp.gateup_sg).chunk(2, dim=-1)
        mtp_down = w4a16_decode_gemm(fused_silu_mul_bf16(gate, up), w.mtp.down_w4, w.mtp.down_sg)
    else:
        gate, up = fp8w_bf16a_gemm(h_n2, w.mtp.gateup_fp8, w.mtp.gateup_s).chunk(2, dim=-1)
        mtp_down = fp8w_bf16a_gemm(fused_silu_mul_bf16(gate, up), w.mtp.down_fp8, w.mtp.down_s)
    if tp_ctx is not None:
        tp_ctx.allreduce_bf16_(mtp_down, channel="mtp")
    act = fused_add_gemma_rms_norm(h, mtp_down, w.mtp.norm)
    if PHASE_ADAPTIVE_DRAFT:
        from sash.kernels.phase_draft_head import phase_adaptive_draft_head
        if tp_ctx is not None:
            r_ids = getattr(w, "reason_draft_ids", None)
            if r_ids is not None:
                if tp_ctx.rank == 0:
                    logits = phase_adaptive_draft_head(
                        act, w.lm_fp8, w.lm_s, w.draft_lm_fp8, w.draft_lm_s,
                        w.draft_ids, ex.mtp_phase_out,
                        reason_w=w.reason_draft_lm_fp8,
                        reason_scale=w.reason_draft_lm_s,
                        reason_ids=r_ids,
                        reason_temp=MTP_REASONING_TEMPERATURE,
                        action_temp=MTP_ACTION_TEMPERATURE,
                        vocab_size=VOCAB)
                    tp_ctx.gather_draft_f32(
                        logits.view(-1), w.peer_reason_draft_ids.numel(),
                        peer_ids=w.peer_reason_draft_ids, pred_flag=ex.mtp_phase_out)
                    return act, logits
                compact = phase_adaptive_draft_head(
                    act, w.lm_fp8, w.lm_s, w.draft_lm_fp8, w.draft_lm_s,
                    w.draft_ids, ex.mtp_phase_out,
                    reason_w=w.reason_draft_lm_fp8,
                    reason_scale=w.reason_draft_lm_s,
                    reason_ids=r_ids,
                    reason_temp=MTP_REASONING_TEMPERATURE,
                    action_temp=MTP_ACTION_TEMPERATURE,
                    vocab_size=VOCAB, compact_reason_out=True)
                tp_ctx.gather_draft_f32(compact.view(-1), compact.numel(), pred_flag=ex.mtp_phase_out)
                return act, compact
            # Full-vocab sharded reasoning draft fallback (REASONING_DRAFT_VOCAB=0)
            v_half = w.lm_fp8.shape[0]
            if tp_ctx.rank == 0:
                logits = phase_adaptive_draft_head(
                    act, w.lm_fp8, w.lm_s, w.draft_lm_fp8, w.draft_lm_s,
                    w.draft_ids, ex.mtp_phase_out,
                    reason_temp=MTP_REASONING_TEMPERATURE,
                    action_temp=MTP_ACTION_TEMPERATURE,
                    vocab_size=VOCAB)
                logits_bf16 = logits.bfloat16()
                tp_ctx.gather_vocab_half_bf16(logits_bf16, 1, v_half, pred_flag=ex.mtp_phase_out)
                return act, logits_bf16.float()
            compact = phase_adaptive_draft_head(
                act, w.lm_fp8, w.lm_s, w.draft_lm_fp8, w.draft_lm_s,
                w.draft_ids, ex.mtp_phase_out,
                reason_temp=MTP_REASONING_TEMPERATURE,
                action_temp=MTP_ACTION_TEMPERATURE,
                vocab_size=VOCAB, compact_reason_out=True).bfloat16()
            tp_ctx.gather_vocab_half_bf16(compact, 1, v_half, pred_flag=ex.mtp_phase_out)
            return act, compact.float()
        return act, phase_adaptive_draft_head(
            act, w.lm_fp8, w.lm_s, w.draft_lm_fp8, w.draft_lm_s,
            w.draft_ids, ex.mtp_phase_out,
            reason_w=getattr(w, "reason_draft_lm_fp8", None),
            reason_scale=getattr(w, "reason_draft_lm_s", None),
            reason_ids=getattr(w, "reason_draft_ids", None),
            reason_temp=MTP_REASONING_TEMPERATURE,
            action_temp=MTP_ACTION_TEMPERATURE)
    # Fixed shortlist (or full-vocab) proposals when adaptive mode is disabled.
    if w.draft_ids is not None:
        return act, fp8w_bf16a_gemm(act, w.draft_lm_fp8, w.draft_lm_s)
    if tp_ctx is not None:
        v_half = w.lm_fp8.shape[0]
        half = fp8w_bf16a_gemm(act, w.lm_fp8, w.lm_s)
        if tp_ctx.rank == 0:
            full = torch.empty((*act.shape[:-1], VOCAB), dtype=DTYPE, device=act.device)
            full[..., :v_half].copy_(half)
            tp_ctx.gather_vocab_half_bf16(full, act.shape[0] * act.shape[1], v_half)
            return act, full
        tp_ctx.gather_vocab_half_bf16(half, act.shape[0] * act.shape[1], v_half)
        return act, half
    if getattr(w, "lm_w4", None) is not None:
        return act, w4a16_decode_gemm(act, w.lm_w4, w.lm_sg)
    return act, fp8w_bf16a_gemm(act, w.lm_fp8, w.lm_s)

def _draft_sample(draft_logits, w):
    """Gumbel-sample the draft head and return a real vocabulary id as [1, 1].

    Fixed shortlist logits are [K] and need an ID mapping. Adaptive logits always
    use real [VOCAB] coordinates, including when their support is a shortlist.
    """
    idx = _gumbel_argmax(draft_logits)
    if w.draft_ids is not None and not PHASE_ADAPTIVE_DRAFT:
        idx = w.draft_ids.gather(0, idx.reshape(-1)).reshape(idx.shape)
    return idx.view(1, 1)

def _mtp_fc(hidden, cur_id, ex):
    w = ex.w
    embed = _embed(w, cur_id)
    cat = torch.cat([gemma_rms_norm(embed,  w.mtp.pre_fc_norm_e),
                     gemma_rms_norm(hidden, w.mtp.pre_fc_norm_h)], dim=-1)
    return fp8w_bf16a_gemm(cat, w.mtp.fc_fp8, w.mtp.fc_s)

def _mtp_prefill(hidden, first_id, ex, last_pos: int):
    """Seed one draft from the actual first reply token and its prompt hidden.

    The caller has already sampled or forced first_id. A single graph replay
    produces both q0 and the hidden that d1/d2 must continue from, and appends
    exactly one MTP entry. Never sample another candidate first token here.
    """
    ex.mtp_hidden_in.copy_(hidden[:, -1:, :])
    ex.mtp_tok_in.copy_(first_id)
    if MTP_PHASE_AWARE:
        ex.mtp_phase_in.copy_(ex.temperature_phase)
    if getattr(ex, 'mtp_action_grammar', False):
        ex.mtp_grammar_in.copy_(ex.action_grammar.state)
    cos, sin = ex._rope_at(last_pos, 1)
    ex.mtp_cos.copy_(cos)
    ex.mtp_sin.copy_(sin)
    ex.mtp_graph.replay()
    if hasattr(ex, "_mtp_seq_cpu"):
        ex._mtp_seq_cpu = min(ex._mtp_seq_cpu, ex.mtp_max_len - 1) + 1
    # mtp_graph writes ex.spec_q0 and ex.draft_id in-graph; no eager clone/sample needed.
    return ex.draft_id, ex.spec_q0

def _mtp_forward(hidden, cur_id, ex, cos, sin):
    if MTP_PHASE_AWARE:
        ex.mtp_phase_out.copy_(phase_after_token(ex.mtp_phase_in, cur_id.reshape(())))
    hidden, logits = _mtp_body(_mtp_fc(hidden, cur_id, ex), ex, cos, sin)
    tp_ctx = getattr(ex, "tp_ctx", None)
    if tp_ctx is not None and tp_ctx.rank == 1:
        return hidden, logits
    # When PHASE_ADAPTIVE_DRAFT is enabled, phase_adaptive_draft_head already
    # fuses exact per-phase proposal temperature scaling in-register (0 extra ops).
    # This scaled tensor becomes both the sampled proposal and the q retained
    # for exact verification; do not apply temperature only inside the draw.
    if not PHASE_ADAPTIVE_DRAFT:
        logits = scale_proposal(logits, ex.mtp_phase_out,
                                MTP_REASONING_TEMPERATURE, MTP_ACTION_TEMPERATURE,
                                preserve_zero_mass=False)
    if getattr(ex, 'mtp_action_grammar', False):
        logits = ex.action_grammar.constrain_proposal(
            logits, cur_id, ex.mtp_grammar_in, ex.mtp_grammar_out)
    return hidden, logits

# ── ViT forward (called only during prefill with images) ─────────────────────

# Vision position tables are pure functions of the patch grid, and every eval turn
# feeds the same resolution — cache them instead of rebuilding per request.  Bounded
# because _smart_resize maps arbitrary aspect ratios to many distinct grids and the
# pos_emb entry alone is ~8 MiB at 720p; the eval only ever populates one.
_VIT_CACHE_MAX = 4
_vit_rope_cache: dict = {}
_vit_pos_cache:  dict = {}


def _vit_cache_put(cache: dict, key, value):
    if len(cache) >= _VIT_CACHE_MAX:
        cache.clear()
    cache[key] = value
    return value


def _vit_rope(H, W, vit_w):
    hit = _vit_rope_cache.get((H, W))
    if hit is not None:
        return hit
    return _vit_cache_put(_vit_rope_cache, (H, W), _vit_rope_uncached(H, W, vit_w))


def _vit_pos_embed(H, W, vit_w):
    """Interpolated + merge-interleaved position embedding for an H x W patch grid."""
    hit = _vit_pos_cache.get((H, W))
    if hit is not None:
        return hit
    M       = vit_w.merge
    # bilinear-interpolate pos_emb (align_corners=True matches linspace(0, grid_sz-1, H))
    grid_sz = int(vit_w.pos_emb.shape[0] ** 0.5)
    pos = vit_w.pos_emb.reshape(1, grid_sz, grid_sz, vit_w.hidden).permute(0, 3, 1, 2)
    pos = F.interpolate(pos.float(), size=(H, W), mode='bilinear', align_corners=True).to(DTYPE)
    pos = pos.permute(0, 2, 3, 1).reshape(H * W, vit_w.hidden)
    # apply merge-size interleaving to pos_emb (matching fast_pos_embed_interpolate)
    pos = pos.reshape(H // M, M, W // M, M, vit_w.hidden).permute(0, 2, 1, 3, 4).reshape(H * W, vit_w.hidden)
    return _vit_cache_put(_vit_pos_cache, (H, W), pos)


def _vit_rope_uncached(H, W, vit_w):
    hdim  = vit_w.hidden // vit_w.heads
    M     = vit_w.merge
    # inv_freq: arange(0, hdim//2, 2) / (hdim//2) — matches VisionRotaryEmbedding
    half  = hdim // 2
    inv   = 1.0 / (VIT_THETA ** (torch.arange(0, half, 2, device=DEVICE).float() / half))

    # h pos_ids with spatial_merge_size interleaving
    hpos = torch.arange(H, device=DEVICE).unsqueeze(1).expand(H, W)
    hpos = hpos.reshape(H // M, M, W // M, M).permute(0, 2, 1, 3).flatten()
    wpos = torch.arange(W, device=DEVICE).unsqueeze(0).expand(H, W)
    wpos = wpos.reshape(H // M, M, W // M, M).permute(0, 2, 1, 3).flatten()

    # lookup: [N, len(inv)] each axis, cat → [N, 2*len(inv)], then duplicate → [N, hdim]
    fh    = torch.outer(hpos.float(), inv)               # [H*W, half//2]
    fw    = torch.outer(wpos.float(), inv)               # [H*W, half//2]
    freqs = torch.cat([fh, fw], dim=-1)                  # [H*W, half]  (=hdim//2)
    freqs = torch.cat([freqs, freqs], dim=-1)            # [H*W, hdim]  (duplicated)
    return freqs.cos().to(DTYPE), freqs.sin().to(DTYPE)

def _vit_block(x, vb, cos, sin, vit_w):
    N    = x.shape[0]
    tp_sharded = bool(getattr(vit_w, "tp_sharded", False))
    tp_ctx = get_tp_ctx() if tp_sharded else None
    heads = int(getattr(vit_w, "local_heads", vit_w.heads)) if tp_sharded else vit_w.heads
    h_fp8, sa = fused_layer_norm_fp8_tensor(x, vb.n1w, vb.n1b)
    qkv_raw   = fp8_linear_tensor(h_fp8, sa, vb.qkv_fp8, vb.qkv_s)
    q, k, v   = fused_vit_qkv_bias_rope(qkv_raw, vb.qkv_b, cos, sin, heads)
    attn      = flash_attn_func(q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0))  # [1,N,H,D]
    attn_fp8, sa2 = fp8_quant_tensor(attn.reshape(N, -1))
    proj_out  = fp8_linear_tensor(attn_fp8, sa2, vb.proj_fp8, vb.proj_s)
    if tp_ctx is not None:
        tp_ctx.allreduce_bf16_(proj_out)
    fused_add_bias_(x, proj_out, vb.proj_b)
    h_fp8, sa = fused_layer_norm_fp8_tensor(x, vb.n2w, vb.n2b)
    fc1_fp8, sa2 = fused_bias_gelu_fp8q(
        fp8_linear_tensor(h_fp8, sa, vb.fc1_fp8, vb.fc1_s),
        vb.fc1_b, pad_to=vb.fc2_fp8.shape[1],
    )
    fc2_out   = fp8_linear_tensor(fc1_fp8, sa2, vb.fc2_fp8, vb.fc2_s)
    if tp_ctx is not None:
        tp_ctx.allreduce_bf16_(fc2_out)
    fused_add_bias_(x, fc2_out, vb.fc2_b)
    return x

def _vit_forward_eager(pixel_values, grid_thw, vit_w):
    M = vit_w.merge   # spatial_merge_size

    # patch embedding: pixel_values already flattened [N_patches, 3*T*P*P], weight pre-reshaped at load
    x = F.linear(pixel_values, vit_w.patch_w, vit_w.patch_b)  # [N_patches, hidden]

    outputs = []
    offset  = 0
    cpu_grid = getattr(grid_thw, "_cpu_grid", None)
    for (T, H, W) in (cpu_grid if cpu_grid is not None else grid_thw.tolist()):
        n  = T * H * W
        xi = x[offset:offset + n]

        pos = _vit_pos_embed(H, W, vit_w)
        xi  = xi.reshape(T, H * W, vit_w.hidden) + pos.unsqueeze(0)
        xi  = xi.reshape(n, vit_w.hidden)

        cos, sin = _vit_rope(H, W, vit_w)
        cos = cos.repeat(T, 1); sin = sin.repeat(T, 1)
        if (
            get_arch_profile(xi.device).vit_fp8_opt
            and vit_w.hidden <= 2048
            and (vit_w.hidden // vit_w.heads) == 72
        ):
            xi = vit_blocks_forward_fp8(xi, vit_w, cos, sin, tp_ctx=get_tp_ctx())
        else:
            for vb in vit_w.blocks:
                xi = _vit_block(xi, vb, cos, sin, vit_w)

        # spatial merge: patches already block-interleaved, so view(-1, M²·hidden) is correct
        xi = F.layer_norm(xi, [vit_w.hidden], vit_w.mn_w, vit_w.mn_b)
        xi = xi.view(T * (H // M) * (W // M), M * M * vit_w.hidden)
        xi_fp8, sa = fp8_quant_tensor(xi)
        xi = F.gelu(fp8_linear_tensor(xi_fp8, sa, vit_w.mfc1_fp8, vit_w.mfc1_s) + vit_w.mfc1_b, approximate='tanh')
        xi_fp8, sa = fp8_quant_tensor(xi)
        xi = fp8_linear_tensor(xi_fp8, sa, vit_w.mfc2_fp8, vit_w.mfc2_s) + vit_w.mfc2_b

        outputs.append(xi)
        offset += n

    return torch.cat(outputs, dim=0)


VIT_GRAPH_MAX_SHAPES = 2


def vit_forward(pixel_values, grid_thw, vit_w):
    """Single-image graph cache for the serialized inference executor.

    Each replay copies fresh pixels and recomputes all visual layers. Multi-image
    inputs and shapes beyond the bounded cache use eager. The returned graph
    output is borrowed until the next call (prefill immediately copies it into
    its embedding tensor). Weights must remain immutable while graphs exist.
    """
    if torch.is_grad_enabled() or grid_thw.shape[0] != 1:
        return _vit_forward_eager(pixel_values, grid_thw, vit_w)
    cpu_grid = getattr(grid_thw, "_cpu_grid", None)
    grid = tuple(tuple(row) for row in (cpu_grid if cpu_grid is not None else grid_thw.tolist()))
    key = (grid, tuple(pixel_values.shape), pixel_values.dtype, pixel_values.device,
           id(flash_attn_func))
    cache = getattr(vit_w, "_cuda_graph_cache", None)
    if cache is None:
        cache = vit_w._cuda_graph_cache = {}
    entry = cache.get(key)
    if entry is None:
        if len(cache) >= VIT_GRAPH_MAX_SHAPES:
            return _vit_forward_eager(pixel_values, grid_thw, vit_w)
        static_pixels = torch.empty_like(pixel_values)
        static_pixels.copy_(pixel_values)
        cpu_grid = torch.tensor(grid, dtype=torch.long)
        stream = torch.cuda.Stream(device=pixel_values.device)
        stream.wait_stream(torch.cuda.current_stream(pixel_values.device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                warm_out = _vit_forward_eager(static_pixels, cpu_grid, vit_w)
        stream.synchronize()
        # Allocate output outside the shared graph pool so mutually-exclusive
        # ViT shapes and decode graphs can reuse one CUDA graph memory pool.
        output = torch.empty_like(warm_out)
        del warm_out
        vit_pool = getattr(vit_w, "_cuda_graph_pool", None)
        if vit_pool is None:
            vit_pool = vit_w._cuda_graph_pool = torch.cuda.graph_pool_handle()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=vit_pool, stream=stream):
            output.copy_(_vit_forward_eager(static_pixels, cpu_grid, vit_w))
        entry = (graph, static_pixels, output)
        cache[key] = entry
        print(f"[ViT graph] captured grid={grid}, cached_shapes={len(cache)}", flush=True)
    graph, static_pixels, output = entry
    static_pixels.copy_(pixel_values)
    graph.replay()
    return output



def _target_head(hidden, ex):
    tp_ctx = getattr(ex, "tp_ctx", None)
    if ex.action_grammar is not None and ex.action_grammar.sparse_head:
        return ex.action_grammar.project(hidden, ex.tok, ex.w, tp_ctx=tp_ctx)
    if tp_ctx is not None:
        v_half = ex.w.lm_fp8.shape[0]
        half = fp8w_bf16a_gemm(hidden, ex.w.lm_fp8, ex.w.lm_s)
        rows = hidden.shape[0] * hidden.shape[1]
        if tp_ctx.rank == 0:
            full = torch.empty((*hidden.shape[:-1], VOCAB), dtype=DTYPE, device=hidden.device)
            full[..., :v_half].copy_(half)
            tp_ctx.gather_vocab_half_bf16(full, rows, v_half)
            return full
        tp_ctx.gather_vocab_half_bf16(half, rows, v_half)
        return half
    if getattr(ex.w, "lm_w4", None) is not None:
        return w4a16_decode_gemm(hidden, ex.w.lm_w4, ex.w.lm_sg)
    return fp8w_bf16a_gemm(hidden, ex.w.lm_fp8, ex.w.lm_s)


# ── executor ──────────────────────────────────────────────────────────────────
class GraphExecutor:
    """Single-slot MTP inference engine. Owns weights, CUDA buffers, and the captured graph."""

    def __init__(self, w, max_len=MAX_LEN, tp_ctx=None, run_setup_graph: bool = True):
        self.max_len = max_len
        self.w = w
        self._tp2_coord = None
        if tp_ctx is not None:
            self.tp_ctx = tp_ctx
        elif TP_SIZE == 2 and TP_RANK == 0:
            from sash.kernels.tp2_runtime import TP2Coordinator
            self._tp2_coord = TP2Coordinator(MODEL_PATH, max_len)
            self.tp_ctx = self._tp2_coord.tp_ctx
        else:
            self.tp_ctx = None
        self.tp_size = TP_SIZE
        self.tp_rank = self.tp_ctx.rank if self.tp_ctx is not None else 0
        self.mtp_action_grammar = config.get_bool("MTP_ACTION_GRAMMAR")
        if self.mtp_action_grammar:
            from sash.kernels.action_grammar_gpu import validate_mtp_action_grammar
            validate_mtp_action_grammar(True, config.get_bool("ACTION_GRAMMAR"),
                                        PHASE_ADAPTIVE_DRAFT)
        if PHASE_ADAPTIVE_DRAFT and w.draft_ids is None:
            raise ValueError("PHASE_ADAPTIVE_DRAFT=1 requires a valid DRAFT_VOCAB shortlist")
        self.reasoning_temperature = temperature_from_env("REASONING_TEMPERATURE")
        self.action_temperature = temperature_from_env("ACTION_TEMPERATURE")
        self.reasoning_top_p = top_p_from_env("REASONING_TOP_P")
        self.action_top_p = top_p_from_env("ACTION_TOP_P")
        mtp_hops = config.get_int("MTP_REASONING_HOPS")
        if mtp_hops not in (2, 3):
            raise ValueError(f"MTP_REASONING_HOPS must be 2 or 3, got {mtp_hops}")
        self.mtp_reasoning_hops = mtp_hops
        self.temperature_phase = torch.zeros((), dtype=torch.bool, device=DEVICE)
        self.action_only_enabled = torch.zeros((), dtype=torch.bool, device=DEVICE)
        self.action_only_forbidden_ids = torch.tensor(FORBIDDEN_IDS, dtype=torch.long, device=DEVICE)
        self._phase_cpu = False
        self._last_step_chain_entries = 2
        self._last_step_drafts = 3
        self._last_step_use_r2 = False
        self.last_finish_reason = "stop"
        self.action_grammar = None
        if config.get_bool("ACTION_GRAMMAR"):
            from sash.kernels.action_grammar_gpu import make_grammar
            self.action_grammar = make_grammar(MODEL_PATH, VOCAB, w)
        self.spec_seed = torch.zeros((), dtype=torch.int64, device=DEVICE)
        self.spec_counter = torch.zeros((), dtype=torch.int64, device=DEVICE)
        begin_sampling_request(self.spec_seed, self.spec_counter)
        self.arch = get_arch_profile(DEVICE, kv_heads=LOCAL_KV_HEADS)
        self.kv_backend = make_kv_backend(self.arch, LOCAL_Q_HEADS, LOCAL_KV_HEADS, HEAD_DIM, DTYPE,
                                          config.get_str("KV_CACHE_DTYPE"))
        self._sm_count = self.arch.sm_count
        self._use_sm120_prefill = self.kv_backend.uses_sm120_prefill
        self._use_sm90_fa3_kv = self.kv_backend.is_sm90_contig_fp8
        self._use_sm90_fp8_kv = self.kv_backend.is_sm90_contig_fp8
        self._sm90_kv_dtype = self.kv_backend.kv_dtype_name
        self._sm90_fp8_nsplit = self.kv_backend.nsplit
        self.kv_seq      = torch.zeros(1, dtype=torch.int32, device=DEVICE)  # shared across all attn layers
        self.kv, self.dn = {}, {}
        for i in range(N_LAYERS):
            if i in ATTN_LAYERS:
                self.kv[i] = self.kv_backend.alloc(max_len, DEVICE)
            else:
                qkv_inner = (LOCAL_DN_KEY_HEADS * 2 + LOCAL_DN_VAL_HEADS) * DN_DIM
                conv      = torch.zeros(1, DN_CONV - 1, qkv_inner, dtype=DTYPE, device=DEVICE).permute(0, 2, 1)
                rec_in    = torch.zeros(1, LOCAL_DN_VAL_HEADS, DN_DIM, DN_DIM, dtype=torch.float32, device=DEVICE)
                rec0      = torch.empty_like(rec_in)
                rec1      = torch.empty_like(rec_in)
                rec2      = torch.empty_like(rec_in)
                conv_mid0 = torch.zeros_like(conv)
                conv_mid1 = torch.zeros_like(conv)
                conv_mid2 = torch.zeros_like(conv)
                # [0]=conv [1]=rec_in [2]=rec0 [3]=rec1 [4]=rec2 [5]=rec3 (shared across decode graphs)
                # [6]=conv_mid0  [7]=conv_mid1  [8]=conv_mid2
                self.dn[i] = [conv, rec_in, rec0, rec1, rec2, None, conv_mid0, conv_mid1, conv_mid2]
        _al = sorted(ATTN_LAYERS)
        self.kv_first_attn = _al[0] if _al else -1
        self.kv_seqlens = torch.zeros(1, dtype=torch.int32, device=DEVICE)
        self.kv_backend.init_executor_state(self, max_len, DEVICE)
        rope_cos, rope_sin = build_rope(max_len)
        self.rope_cos  = rope_cos   # ring buffer: slot = pos % max_len
        self.rope_sin  = rope_sin
        self.mtp_max_len = min(max_len, MTP_KV_LEN)   # step-granular, not token-granular
        self.mtp_kc   = torch.zeros(1, self.mtp_max_len, LOCAL_KV_HEADS, HEAD_DIM, dtype=DTYPE, device=DEVICE)
        self.mtp_vc   = torch.zeros(1, self.mtp_max_len, LOCAL_KV_HEADS, HEAD_DIM, dtype=DTYPE, device=DEVICE)
        self.mtp_seq  = torch.zeros(1, dtype=torch.int32, device=DEVICE)
        self._mtp_seq_cpu = 0
        self._last_step_accept_count = None
        self._last_decode_steps = 0
        self._last_emitted_tokens = 0
        self._next_prefill_mtp_cap = None
        self._last_turn_vision = None
        self._next_prefill_vision_embeds = None
        self._next_prefill_skip_lm_head = False
        self.tok           = torch.zeros(1, 4, dtype=torch.long, device=DEVICE)
        self.cos           = torch.zeros(4, ROT_DIMS, dtype=DTYPE, device=DEVICE)
        self.sin           = torch.zeros(4, ROT_DIMS, dtype=DTYPE, device=DEVICE)
        self.mtp_cos       = torch.zeros(1, ROT_DIMS, dtype=DTYPE, device=DEVICE)
        self.mtp_sin       = torch.zeros(1, ROT_DIMS, dtype=DTYPE, device=DEVICE)
        self.mtp_hidden_in = torch.zeros(1, 1, HIDDEN, dtype=DTYPE, device=DEVICE)
        self.mtp_tok_in    = torch.zeros(1, 1, dtype=torch.long, device=DEVICE)
        # Proposal phases are speculative and never commit the target's phase.
        self.mtp_phase_in = torch.zeros((), dtype=torch.bool, device=DEVICE)
        self.mtp_phase_out = torch.zeros((), dtype=torch.bool, device=DEVICE)
        if self.mtp_action_grammar:
            self.mtp_grammar_in = self.action_grammar.state.clone()
            self.mtp_grammar_out = self.action_grammar.state.clone()
        # A prefill cannot draft until the caller selects the actual reply token.
        # Keep a private copy: CUDA prefill graphs borrow/reuse their hidden output.
        self._prefill_hidden = torch.empty_like(self.mtp_hidden_in)
        self._mtp_prefill_pending = False
        self._mtp_prefill_pos = 0
        self._mtp_prefill_rope_pos = 0
        self.graph       = None
        self.capturing   = False
        self._close_ids  = None                  # lazily built by close_turn_ids()
        self._step_kv_rows  = 0                  # KV rows the last decode step kept
        self.tail_unbacked  = False              # last reply's final token lacks a row
        self._tok_arange = torch.arange(4, device=DEVICE)   # KV append offsets, graph-safe
        self.stream_copy = torch.cuda.Stream()   # side stream: async dn/kv copies between g1→g2
        # Dense view of the shortlisted draft distribution for spec_sample_t4.  Only
        # the shortlist columns are ever written after this; the rest stay _Q_NEG for
        # the process's life, which is what makes q(x)=0 off the shortlist free.
        self.q_dense = (torch.full((3, VOCAB), _Q_NEG, dtype=torch.float32, device=DEVICE)
                        if w.draft_ids is not None and not PHASE_ADAPTIVE_DRAFT else None)
        if run_setup_graph:
            if self._tp2_coord is not None:
                self._tp2_coord.dispatch_setup_graph()
                self.setup_graph()
                self._tp2_coord.wait_setup_graph()
            else:
                self.setup_graph()
        from sash.diagnostics.phase_decode_timing import make_event_pool
        self._phase_timing_pool = make_event_pool()

    def set_action_only(self, enabled):
        if type(enabled) is not bool:
            raise ValueError("action_only must be boolean")
        if getattr(self, "action_only_enabled", None) is not None:
            self.action_only_enabled.fill_(enabled)

    def mask_action_only_logits(self, logits):
        return mask_reasoning_logits(logits, self.action_only_enabled, self.action_only_forbidden_ids)

    def reset(self, _sync_tp2: bool = True):
        """Clear cache state without rewinding the sampling RNG stream."""
        self._decode_start_checkpoint = None
        self._reasoning_checkpoint = None
        if getattr(self, "action_only_enabled", None) is not None:
            self.action_only_enabled.zero_()
        self._last_turn_vision = None
        self._next_prefill_vision_embeds = None
        self._next_prefill_skip_lm_head = False
        self.stream_copy.synchronize()           # drain any pending async copies first
        self.kv_seq.zero_()
        for conv, rec_in, *_ in self.dn.values():
            conv.zero_()
            rec_in.zero_()
        self.mtp_seq.zero_()
        self._mtp_seq_cpu = 0
        self._last_step_accept_count = None
        self._last_step_chain_entries = 2
        self._last_step_drafts = 3
        self._last_step_use_r2 = False
        self._phase_cpu = False
        self._mtp_prefill_pending = False
        if _sync_tp2 and getattr(self, "_tp2_coord", None) is not None:
            self._tp2_coord.reset()

    def _reset_local(self):
        """Clear local cache state without sending TP2 control commands."""
        self.reset(_sync_tp2=False)

    def _gdn_state_tensors(self):
        convs = getattr(self, "_conv_list", None)
        rec_ins = getattr(self, "_rec_in_list", None)
        if convs is None or rec_ins is None:
            convs = [d[0] for d in self.dn.values()]
            rec_ins = [d[1] for d in self.dn.values()]
        return convs, rec_ins

    @torch.inference_mode()
    def snapshot_reasoning_state(self, req):
        """Capture unpolluted GDN states and KV/MTP/RoPE cursors at a reasoning boundary."""
        if getattr(self, "stream_copy", None) is not None:
            self.stream_copy.synchronize()
        convs, rec_ins = self._gdn_state_tensors()
        mtp_seq_val = int(self.mtp_seq.item())
        self._mtp_seq_cpu = mtp_seq_val
        checkpoint = {
            "pos": int(req.pos),
            "rope_pos": int(req.rope_pos),
            "kv_seq": int(self.kv_seq.item()),
            "mtp_seq": mtp_seq_val,
            "mtp_seq_cpu": mtp_seq_val,
            "conv": [c.detach().clone() for c in convs],
            "rec_in": [r.detach().clone() for r in rec_ins],
        }
        self._reasoning_checkpoint = checkpoint
        if getattr(self, "_tp2_coord", None) is not None:
            self._tp2_coord.snapshot_reasoning(req.pos, req.rope_pos)
        return checkpoint

    @torch.inference_mode()
    def restore_reasoning_state(self, req, checkpoint=None):
        """Restore GDN states and KV/MTP/RoPE cursors back to the reasoning boundary."""
        if checkpoint is None:
            checkpoint = getattr(self, "_reasoning_checkpoint", None)
        if checkpoint is None:
            raise RuntimeError("No reasoning state checkpoint available to restore")
        if getattr(self, "stream_copy", None) is not None:
            self.stream_copy.synchronize()
        self.kv_seq.fill_(checkpoint["kv_seq"])
        self.mtp_seq.fill_(checkpoint["mtp_seq"])
        self._mtp_seq_cpu = checkpoint["mtp_seq_cpu"]
        req.pos = checkpoint["pos"]
        req.rope_pos = checkpoint["rope_pos"]
        convs, rec_ins = self._gdn_state_tensors()
        if convs:
            torch._foreach_copy_(convs, checkpoint["conv"])
        if rec_ins:
            torch._foreach_copy_(rec_ins, checkpoint["rec_in"])
        self._mtp_prefill_pending = False
        self._prev_mtp_logits = None
        self._step_kv_rows = 0
        self._last_step_accept_count = None
        self._last_step_chain_entries = 2
        self._last_step_drafts = 3
        self.tail_unbacked = False
        self._phase_cpu = False
        if getattr(self, "temperature_phase", None) is not None:
            self.temperature_phase.zero_()
        if getattr(self, "action_grammar", None) is not None:
            self.action_grammar.reset()
            if getattr(self, "mtp_action_grammar", False):
                self.mtp_grammar_in.copy_(self.action_grammar.state)
                self.mtp_grammar_out.copy_(self.action_grammar.state)
        if getattr(self, "_tp2_coord", None) is not None:
            self._tp2_coord.restore_reasoning()
        return checkpoint

    def _apply_rope_shift(self, rope_count: int, offset: int, new_seq: int):
        """Apply inverse RoPE rotation of rope_count positions to K entries [offset, new_seq).

        After shifting the KV buffer left, each retained K entry was encoded at absolute
        position p but should represent position p - δ.  Since R(p-δ) = R(-δ)·R(p), a
        single position-independent rotation R(-δ) corrects all entries — same rotation
        for every token, applied once per eviction.

        δ is the evicted region's span in *M-RoPE positions*, not tokens: an image
        occupies 880 KV slots but only max(grid_h, grid_w) positions, so rotating by the
        token count would over-rotate every retained key by 840 per evicted image.  All
        three M-RoPE sections shift by the same δ, so one scalar rotation still covers
        the interleaved layout.

        Inverse rotation uses cos(δ·freq) unchanged and negates sin(δ·freq).
        V vectors carry no positional encoding and are left untouched.
        """
        if new_seq - offset <= 0:
            return
        self.kv_backend.slide_and_rotate(self, offset, new_seq, 0, rope_count)

    @staticmethod
    def _spinback_factors(rope_count: int):
        """cos/sin of the inverse rotation by rope_count M-RoPE positions."""
        half     = ROT_DIMS // 2
        inv_freq = 1.0 / (RUNTIME_THETA ** (torch.arange(0, half, device=DEVICE).float() / half))
        # Match build_rope: compute the angle and trig in FP32. BF16 rounding
        # before trig turns a shift of 257 into 256 radians at frequency 1.
        angle    = rope_count * inv_freq
        return angle.cos().to(DTYPE).repeat(2), angle.sin().to(DTYPE).repeat(2)

    @staticmethod
    def _spin_back(kc, offset: int, new_seq: int, cos_c, sin_c):
        """Rotate K entries [offset, new_seq) of one cache in place."""
        half  = ROT_DIMS // 2
        k     = kc[0, offset:new_seq, :, :ROT_DIMS]             # [n, KV_HEADS, ROT_DIMS]
        work_dtype = cos_c.dtype
        if k.dtype != work_dtype:
            k = k.to(work_dtype)
        k_rot = torch.cat([-k[..., half:], k[..., :half]], dim=-1)
        out = k * cos_c - k_rot * sin_c
        kc[0, offset:new_seq, :, :ROT_DIMS] = out if out.dtype == kc.dtype else out.to(kc.dtype)

    def evict_mtp_span(self, offset: int, mtp_count: int, rope_count: int,
                       _sync_tp2: bool = True) -> bool:
        """Remove one MTP span and spin the surviving suffix back in place."""
        seq = getattr(self, "_mtp_seq_cpu", None)
        if seq is None:
            seq = self.mtp_seq.item()
        if (offset < 0 or mtp_count < 0 or offset + mtp_count > seq
                or rope_count < 0):
            return False
        new_seq = seq - mtp_count
        if new_seq > offset:
            if mtp_count:
                # The source and destination may overlap.
                self.mtp_kc[0, offset:new_seq].copy_(
                    self.mtp_kc[0, offset + mtp_count:seq].clone())
                self.mtp_vc[0, offset:new_seq].copy_(
                    self.mtp_vc[0, offset + mtp_count:seq].clone())
            if rope_count:
                cos_c, sin_c = self._spinback_factors(rope_count)
                self._spin_back(self.mtp_kc, offset, new_seq, cos_c, sin_c)
        self.mtp_seq -= mtp_count
        if hasattr(self, "_mtp_seq_cpu"):
            self._mtp_seq_cpu -= mtp_count
        if _sync_tp2 and getattr(self, "_tp2_coord", None) is not None:
            self._tp2_coord.evict_mtp_span(offset, mtp_count, rope_count, mtp_seq_sync=seq)
        return True

    def evict_oldest_mtp(self, mtp_count: int, rope_count: int) -> None:
        """Drop the oldest mtp_count entries from the MTP draft cache.

        The speculative cache used to be zeroed outright on every eviction, on the
        grounds that its entries are decode-step granular and a token-unit
        evict_count means nothing to them.  That is true, but the *turn* boundary
        is still well defined — the server books the mtp_seq delta each turn takes
        the same way it books KV rows — and zeroing costs far more than it looked:
        under a sliding window eviction fires every turn, so the draft head never
        held more than the turn it was in, and acceptance sat at 0.41 against the
        0.57 the same build reaches warm.

        So evict them the way the GQA caches are evicted: shift the survivors down
        and spin their keys back by the same M-RoPE span.  MTP keys carry RoPE at
        absolute positions too (_mtp_attn -> fused_qk_norm_rope), so without the
        rotation every retained entry would sit rope_count positions too far away.

        There is no system prefix to preserve here: the MTP cache summarises draft
        steps, not the prompt, so eviction starts at 0.
        """
        if mtp_count < 0:
            return
        seq = getattr(self, "_mtp_seq_cpu", None)
        if seq is None:
            seq = self.mtp_seq.item()
        self.evict_mtp_span(0, min(mtp_count, seq), rope_count)

    def evict_turn_span(self, req, evict_count: int, offset: int,
                        rope_count: int | None = None, mtp_count: int | None = None,
                        mtp_offset: int = 0) -> bool:
        """Remove a contiguous turn span without replaying retained history.

        KV rows before offset are preserved.  Rows after the removed span move
        left by evict_count and their K entries rotate back by rope_count M-RoPE
        positions.  This handles both an oldest turn after the system prefix and
        ordinary turns between a reasoning prefix and a newly decoded turn.

        MTP spans use their own decode-step offset/count.  Omit mtp_count only
        when that bookkeeping is unavailable, in which case its cache is cleared.
        Zero-sized spans are supported, including a turn with no MTP entries but
        a nonzero positional span.  Invalid bounds return False before any cache
        or cursor changes.  GDN recurrent/conv state is preserved, as in sliding.
        """
        seq = req.pos
        if rope_count is None:
            rope_count = evict_count
        invalid = (offset < 0 or evict_count < 0 or offset + evict_count > seq
                   or rope_count < 0 or req.pos < evict_count
                   or req.rope_pos < rope_count)
        if mtp_count is not None:
            mtp_seq = getattr(self, "_mtp_seq_cpu", None)
            if mtp_seq is None:
                mtp_seq = self.mtp_seq.item()
            invalid = invalid or (mtp_offset < 0 or mtp_count < 0
                                  or mtp_offset + mtp_count > mtp_seq)
        if invalid:
            print(f"[evict] skip: seq={seq} offset={offset} evict_count={evict_count}", flush=True)
            return False

        # Validate both spans before mutating either cache.  Draft entries are
        # step-granular, so neither their offset nor their count can be inferred
        # from the main attention cache's token-granular span.
        orig_pos, orig_rope_pos = req.pos, req.rope_pos
        if mtp_count is None:
            self.mtp_seq.zero_()
            if hasattr(self, "_mtp_seq_cpu"):
                self._mtp_seq_cpu = 0
        else:
            self.evict_mtp_span(mtp_offset, mtp_count, rope_count, _sync_tp2=False)

        new_seq = seq - evict_count
        if not evict_count:
            if rope_count:
                self._apply_rope_shift(rope_count, offset, new_seq)
        else:
            # Every backend accepts arbitrary offsets; only the suffix after the
            # removed span is shifted.
            self.kv_backend.slide_and_rotate(self, offset, seq, evict_count, rope_count)
        self.kv_seq  -= evict_count
        req.pos      -= evict_count
        req.rope_pos -= rope_count
        if getattr(self, "_tp2_coord", None) is not None:
            mtp_sync = mtp_seq if mtp_count is not None else None
            self._tp2_coord.evict_turn_span(
                orig_pos, orig_rope_pos, evict_count, offset, rope_count, mtp_count, mtp_offset,
                mtp_seq_sync=mtp_sync,
            )
        return True

    def evict_oldest_turn(self, req, evict_count: int, system_prefix_len: int,
                          rope_count: int | None = None, mtp_count: int | None = None):
        """Evict evict_count tokens from GQA KV caches, starting at system_prefix_len.

        The sliding window drops the oldest (user + assistant) turn by shifting
        the KV buffer contents left, then corrects RoPE encodings via an inverse
        rotation so that req.pos stays bounded by max_len.

        rope_count is that turn's span in M-RoPE positions, which is smaller than
        evict_count whenever the turn carried an image.  Defaults to evict_count for
        callers evicting pure text.

        mtp_count is that turn's span in MTP cache entries.  Omit it and the draft
        cache is dropped wholesale, which is what this did unconditionally before.

        GDN layers (self.dn) hold a fixed-size recurrent state that implicitly
        retains a compressed summary of all past tokens — they are not evictable
        and are left untouched.
        """
        if evict_count <= 0:
            print(f"[evict] skip: seq={req.pos} offset={system_prefix_len} "
                  f"evict_count={evict_count}", flush=True)
            return
        return self.evict_turn_span(req, evict_count, system_prefix_len,
                                    rope_count=rope_count, mtp_count=mtp_count)


    def setup_graph(self):
        """Warmup 3x on zeroed state then capture T=4 speculative decode CUDA graphs."""
        T   = 4
        pos = 0
        w   = self.w
        is_rank1 = getattr(self, "tp_ctx", None) is not None and self.tp_ctx.rank == 1
        for _ in range(3):
            self.cos.copy_(self.rope_cos[pos:pos+T])
            self.sin.copy_(self.rope_sin[pos:pos+T])
            x = _embed(w, self.tok)
            hidden = decode_trunk_forward(x, w, self, self.cos, self.sin)
            self.kv_seq += T   # external increment — not captured in graph
            _warm_out = _target_head(hidden, self)
            self.mtp_hidden_in.copy_(hidden[:, 0:1, :])
            self.mtp_cos.copy_(self.rope_cos[pos:pos+1])
            self.mtp_sin.copy_(self.rope_sin[pos:pos+1])
            _mtp_warm_h, _mtp_warm_logits = _mtp_forward(self.mtp_hidden_in, self.mtp_tok_in, self, self.mtp_cos, self.mtp_sin)
            if not is_rank1:
                _draft_sample(_mtp_warm_logits[0, 0].float(), w)
            pos += T
        torch.cuda.synchronize()
        self.reset(_sync_tp2=False)
        self.draft_id = torch.zeros(1, 1, dtype=torch.long, device=DEVICE)
        self.spec_q0 = torch.zeros_like(_mtp_warm_logits)
        # Pre-allocate persistent graph outputs outside the shared CUDA graph pool
        # so g1, g2, speculative preambles, and ViT graphs reuse one private pool
        # (~400-500 MiB VRAM saved; these graphs never execute concurrently).
        self.hidden         = torch.empty_like(hidden)
        self.out_logits     = torch.empty_like(_warm_out)
        self.mtp_h_out_     = torch.empty_like(_mtp_warm_h)
        self.mtp_logits_out = torch.empty_like(_mtp_warm_logits)
        del hidden, _warm_out, _mtp_warm_h, _mtp_warm_logits
        self._graph_pool = torch.cuda.graph_pool_handle()
        if getattr(w, "vit", None) is not None and getattr(w.vit, "_cuda_graph_pool", None) is None:
            w.vit._cuda_graph_pool = self._graph_pool
        # Graph 1: T=4 main model decode
        g1 = torch.cuda.CUDAGraph()
        self.capturing = True
        with torch.cuda.graph(g1, pool=self._graph_pool):
            x = _embed(w, self.tok)
            _g1_hidden = decode_trunk_forward(x, w, self, self.cos, self.sin)
            _g1_out = _target_head(_g1_hidden, self)   # [1, T, VOCAB] (or half shard on rank 1)
            self.hidden.copy_(_g1_hidden)
            self.out_logits.copy_(_g1_out)
        self.capturing = False
        # Graph 2: MTP T=1 decode — exposes output hidden, spec_q0, and sampled next d0 in-graph
        g2 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g2, pool=self._graph_pool):
            _g2_h, _g2_logits = _mtp_forward(
                self.mtp_hidden_in, self.mtp_tok_in, self, self.mtp_cos, self.mtp_sin)
            self.mtp_h_out_.copy_(_g2_h)
            self.mtp_logits_out.copy_(_g2_logits)
            if not is_rank1:
                self.spec_q0.copy_(_g2_logits)
                self.draft_id.copy_(_draft_sample(_g2_logits[0, 0].float(), w))
            if getattr(self, "tp_ctx", None) is not None:
                self.tp_ctx.bcast_i64(self.draft_id)
        self.graph          = g1
        self.mtp_graph      = g2
        dn_vals = list(self.dn.values())
        self._rec_in_list    = [d[1] for d in dn_vals]
        self._rec0_list      = [d[2] for d in dn_vals]
        self._rec1_list      = [d[3] for d in dn_vals]
        self._rec2_list      = [d[4] for d in dn_vals]
        self._conv_list      = [d[0] for d in dn_vals]
        self._conv_mid0_list = [d[6] for d in dn_vals]
        self._conv_mid1_list = [d[7] for d in dn_vals]
        self._conv_mid2_list = [d[8] for d in dn_vals]
        # Snapshot sources indexed by slot: entry i is the GDN state after i+1 slots.
        self._rec_srcs  = [self._rec0_list, self._rec1_list, self._rec2_list]
        self._conv_srcs = [self._conv_mid0_list, self._conv_mid1_list, self._conv_mid2_list]
        from sash.kernels.decode_preamble_graph import install
        install(self)

    def _restore_slot(self, i: int, rec_srcs=None) -> None:
        """Roll the GDN conv and recurrent state back to the snapshot after slot i+1.

        Both are `_foreach_copy_`, not a Python loop: this runs on almost every decode
        step (any step that rejects a draft), and 24 individual `conv.copy_()` launches
        cost 0.19 ms of host time against 0.01 ms for the grouped call.  The conv
        tensors are permuted views, but `_foreach_copy_` handles non-contiguous
        operands correctly — dst and src share strides, since `conv_mid*` come from
        `zeros_like(conv)`.
        """
        srcs = self._rec_srcs if rec_srcs is None else rec_srcs
        torch._foreach_copy_(self._rec_in_list, srcs[i])
        torch._foreach_copy_(self._conv_list,   self._conv_srcs[i])

    def _advance_phase_cpu(self, token_id: int) -> None:
        """Mirror phase_after_token() on host without device synchronization."""
        if token_id == st.THOUGHT_START_ID:
            self._phase_cpu = True
        elif token_id in st.PHASE_CLOSE_IDS:
            self._phase_cpu = False

    @torch.inference_mode()
    def snapshot_decode_start(self, req):
        """Save a fresh-prefill boundary for repeated decoding of the same prompt.

        Main KV is append-only during decode, so only its cursor needs saving.
        GDN recurrence and convolution are updated in place and must be copied.
        Keep reusable buffers: ordinary successful turns pay one grouped device
        copy, without allocating or copying the attention cache.

        MTP normally appends too, but saturation followed by speculative rollback
        can overwrite an existing prefix. Its rollback is at most two entries;
        after saturation the cursor cannot fall below mtp_max_len - 2. Saving
        the final two K/V rows therefore also covers every such overwritten row,
        without reading the device cursor or copying the full MTP prefix.

        The returned checkpoint can be restored repeatedly until another
        snapshot, prefill, or reset. No sampling RNG state is saved.
        """
        if (not self._mtp_prefill_pending
                or req.pos != self._mtp_prefill_pos
                or req.rope_pos != self._mtp_prefill_rope_pos):
            raise RuntimeError("Decode checkpoint requires a fresh prefill boundary")
        live = [self.kv_seq, self.mtp_seq,
                *self._conv_list, *self._rec_in_list,
                self.mtp_kc[:, -2:], self.mtp_vc[:, -2:]]
        buffers = getattr(self, "_decode_start_buffers", None)
        if buffers is None:
            buffers = [torch.empty_like(tensor) for tensor in live]
            self._decode_start_buffers = buffers
        torch._foreach_copy_(buffers, live)
        checkpoint = {
            "buffers": buffers,
            "pos": req.pos,
            "rope_pos": req.rope_pos,
            "mtp_seq_cpu": getattr(self, "_mtp_seq_cpu", None),
            "mtp_prefill_pending": self._mtp_prefill_pending,
            "mtp_prefill_pos": self._mtp_prefill_pos,
            "mtp_prefill_rope_pos": self._mtp_prefill_rope_pos,
            "step_kv_rows": self._step_kv_rows,
            "tail_unbacked": self.tail_unbacked,
        }
        self._decode_start_checkpoint = checkpoint
        if getattr(self, "_tp2_coord", None) is not None:
            self._tp2_coord.snapshot_decode_start(req.pos, req.rope_pos)
        return checkpoint

    @torch.inference_mode()
    def restore_decode_start(self, req, checkpoint):
        """Discard one decode attempt while retaining its prefilled prompt.

        run()/run_streaming() reset target phase, grammar and output bookkeeping.
        Re-arming deferred MTP prefill rebuilds draft hidden/logits/phase/grammar
        from the unchanged private _prefill_hidden before the first next step.
        RNG continues forward so a rejected attempt is sampled afresh.
        """
        if checkpoint is not getattr(self, "_decode_start_checkpoint", None):
            raise RuntimeError("Decode checkpoint is stale or belongs to another executor")
        live = [self.kv_seq, self.mtp_seq,
                *self._conv_list, *self._rec_in_list,
                self.mtp_kc[:, -2:], self.mtp_vc[:, -2:]]
        torch._foreach_copy_(live, checkpoint["buffers"])
        req.pos = checkpoint["pos"]
        req.rope_pos = checkpoint["rope_pos"]
        if checkpoint.get("mtp_seq_cpu") is not None:
            self._mtp_seq_cpu = checkpoint["mtp_seq_cpu"]
        self._mtp_prefill_pending = checkpoint["mtp_prefill_pending"]
        self._mtp_prefill_pos = checkpoint["mtp_prefill_pos"]
        self._mtp_prefill_rope_pos = checkpoint["mtp_prefill_rope_pos"]
        self._step_kv_rows = checkpoint["step_kv_rows"]
        self.tail_unbacked = checkpoint["tail_unbacked"]
        if getattr(self, "_tp2_coord", None) is not None:
            self._tp2_coord.restore_decode_start()

    def _rope_at(self, pos, T):
        """Fetch T rows from the ring buffer starting at pos."""
        N   = self.rope_cos.shape[0]
        idx = pos % N
        if idx + T <= N:
            return self.rope_cos[idx:idx+T], self.rope_sin[idx:idx+T]
        # straddles ring boundary — rare (once per max_len steps), just cat
        tail = N - idx
        return (torch.cat([self.rope_cos[idx:], self.rope_cos[:T - tail]]),
                torch.cat([self.rope_sin[idx:], self.rope_sin[:T - tail]]))

    def truncate_step(self, req, keep: int) -> None:
        """Roll the step that just ran back to its first `keep` tokens.

        decode_step_spec4 commits every token it emits, but the caller only finds out
        that a stop token was among them afterwards, so the tokens sampled past it are
        already in the cache.  Dropping the KV rows is not enough: the GDN conv and
        recurrent state advanced through those slots too, and unlike a speculative
        rejection there is no later step to overwrite it.  The per-slot snapshots the
        rejection path uses cover this as well — index i holds the state after i+1
        slots — so roll both back together.
        """
        if keep < 1 or keep > self._step_kv_rows:
            return
        orig_pos, orig_rope = req.pos, req.rope_pos
        orig_step_kv_rows = self._step_kv_rows
        orig_last_acc = getattr(self, "_last_step_accept_count", None)
        orig_chain = getattr(self, "_last_step_chain_entries", 2)
        orig_mtp_seq_cpu = getattr(self, "_mtp_seq_cpu", None)
        orig_use_r2 = bool(getattr(self, "_last_step_use_r2", False))
        drop = self._step_kv_rows - keep
        if drop > 0:
            self.kv_seq  -= drop
            req.pos      -= drop
            req.rope_pos -= drop
            if keep < 4:
                rec_srcs = getattr(self, "_last_step_rec_srcs", None)
                if rec_srcs is None and orig_use_r2:
                    rec_srcs = getattr(self, "_rec_srcs_r2", None)
                if rec_srcs is not None and rec_srcs is not getattr(self, "_rec_srcs", None):
                    self._restore_slot(keep - 1, rec_srcs=rec_srcs)
                else:
                    self._restore_slot(keep - 1)
        if MTP_ROLLBACK and getattr(self, "_last_step_accept_count", None) is not None:
            idx = max(keep - 2, 0)
            chain_entries = getattr(self, "_last_step_chain_entries", 2)
            acc_kept = min(self._last_step_accept_count, chain_entries)
            drop_mtp = max(0, acc_kept - idx - 1) + 1
            if drop_mtp > 0:
                self.mtp_seq -= drop_mtp
                if hasattr(self, "_mtp_seq_cpu"):
                    self._mtp_seq_cpu -= drop_mtp
            self._last_step_accept_count = None
        self._step_kv_rows = keep
        if getattr(self, "_tp2_coord", None) is not None:
            self._tp2_coord.truncate_step(
                orig_pos, orig_rope, orig_step_kv_rows, orig_last_acc, orig_chain, keep,
                mtp_seq_sync=orig_mtp_seq_cpu,
                use_r2=orig_use_r2,
            )

    @torch.inference_mode()
    def warmup(self) -> None:
        """Exercise orthogonal Triton specialization classes across ViT, prefill, slide, decode, and samplers."""
        if not torch.cuda.is_available():
            return
        cpu_rng = torch.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state()
        seed_saved = self.spec_seed.clone()
        counter_saved = self.spec_counter.clone()

        tp2_coord = getattr(self, "_tp2_coord", None)
        if tp2_coord is not None and hasattr(tp2_coord, "begin_warmup"):
            tp2_coord.begin_warmup()

        try:
            # 1) ViT target grid (1280x720 -> 44x80 patches, % 16 == 0) + unaligned eager grid (% 16 != 0).
            if self.w.vit is not None and not getattr(self.w.vit, "tp_sharded", False):
                patch_dim = int(self.w.vit.patch_w.shape[1])
                pv_720 = torch.zeros((44 * 80, patch_dim), dtype=DTYPE, device=DEVICE)
                thw_720 = torch.tensor([[1, 44, 80]], dtype=torch.long)
                thw_720._cpu_grid = [[1, 44, 80]]
                vit_forward(pv_720, thw_720, self.w.vit)

                pv_odd = torch.zeros((14 * 26, patch_dim), dtype=DTYPE, device=DEVICE)
                thw_odd = torch.tensor([[1, 14, 26]], dtype=torch.long)
                thw_odd._cpu_grid = [[1, 14, 26]]
                _vit_forward_eager(pv_odd, thw_odd, self.w.vit)

            # 2) Prefill orthogonal divisibility & chunk-tail matrix.
            req = Req()

            def _warm_pf(kv_pos: int, t_len: int, *, skip_lm: bool = False, mtp_cap: int | None = None):
                if kv_pos + t_len > self.max_len:
                    return None
                self.kv_seq.fill_(kv_pos)
                req.pos = kv_pos
                req.rope_pos = kv_pos
                self._next_prefill_mtp_cap = mtp_cap
                self._next_prefill_skip_lm_head = skip_lm
                try:
                    ids = torch.randint(100, 2000, (1, t_len), dtype=torch.long, device=DEVICE)
                    logits, _ = self.prefill(req, ids)
                    return logits
                finally:
                    self._next_prefill_mtp_cap = None
                    self._next_prefill_skip_lm_head = False

            # kv_start == 0 (unaligned + aligned, lm_head + skip_lm_head)
            _warm_pf(0, 893, skip_lm=False)
            _warm_pf(0, 896, skip_lm=True)

            # Reasoning-compaction / capped-MTP prefill epilogue tail slices: cover all (SA_ptr:16 vs :4) x (M=1, M%16!=0, M%16==0).
            _warm_pf(0, 65, skip_lm=True, mtp_cap=0)
            _warm_pf(0, 64, skip_lm=True, mtp_cap=0)
            _warm_pf(64, 320, skip_lm=True, mtp_cap=256)
            _warm_pf(64, 319, skip_lm=True, mtp_cap=255)

            # M-RoPE vis_override prefill at kv_start == 0 and kv_start > 0 (reasoning compaction)
            if self.max_len >= 2048 and self.w.vit is not None:
                n_vis = 880
                vis_thw = torch.tensor([[1, 44, 80]], dtype=torch.long)
                vis_thw._cpu_grid = [[1, 44, 80]]
                vis_zero = torch.zeros((n_vis, HIDDEN), dtype=DTYPE, device=DEVICE)
                for kv_pos, t_vis_pref, mtp_cap in (
                    (0, n_vis + 13, None),
                    (1024, n_vis + 16, 0),
                    (1027, n_vis + 13, 0),
                ):
                    vis_ids = torch.full((1, t_vis_pref), 128, dtype=torch.long, device=DEVICE)
                    vis_ids[0, 5] = st.VISION_START_ID
                    vis_ids[0, 6 : 6 + n_vis] = st.IMAGE_PAD_ID
                    self.kv_seq.fill_(kv_pos)
                    req.pos = kv_pos
                    req.rope_pos = kv_pos
                    self._next_prefill_vision_embeds = vis_zero
                    self._next_prefill_skip_lm_head = True
                    self._next_prefill_mtp_cap = mtp_cap
                    try:
                        self.prefill(req, vis_ids, grid_thw=vis_thw)
                    finally:
                        self._next_prefill_vision_embeds = None
                        self._next_prefill_skip_lm_head = False
                        self._next_prefill_mtp_cap = None

            # kv_start > 0 across 2x2 (% 16 == 0 vs != 0) divisibility product + exact %16 MTP tail + 16K split-KV
            for kv_pos, t_len in (
                (1024, 896),
                (1024, 893),
                (1027, 896),
                (1027, 893),
                (2048, 897),
                (16384, 893),
                (16384, 896),
                (3072, 32),
                (3104, 19),
                (3123, 17),
                (3140, 2),
                (3142, 1),
            ):
                _warm_pf(kv_pos, t_len, skip_lm=(t_len != 893 or kv_pos != 1027))

            # Multi-chunk prefill (T > PREFILL_CHUNK)
            if self.max_len >= 6144:
                _warm_pf(1024, PREFILL_CHUNK + 317, skip_lm=True)
                _warm_pf(1027, PREFILL_CHUNK + 320, skip_lm=False)

            # 3) KV split-KV merge, orthogonal KV slide & M-RoPE spin-back, and MTP span eviction
            self.kv_backend.warmup_attn_splits(self)
            self.kv_backend.warmup_slide(self)
            if tp2_coord is not None:
                tp2_coord.warmup_backend()
            if self.max_len >= 2048:
                self.kv_seq.fill_(2048)
                req.pos = 2048
                req.rope_pos = 2048
                mtp_fill = min(256, self.mtp_max_len)
                self.mtp_seq.fill_(mtp_fill)
                self._mtp_seq_cpu = mtp_fill
                self.evict_turn_span(req, 144, 64, rope_count=40, mtp_count=min(16, mtp_fill), mtp_offset=0)
                self.evict_turn_span(req, 131, 67, rope_count=37, mtp_count=min(17, self._mtp_seq_cpu), mtp_offset=min(3, max(self._mtp_seq_cpu - 17, 0)))
                self.evict_mtp_span(0, 0, 17)

            # 4) Dual-phase decode + samplers + grammar mask + forced acc<3 rollback + <|thought_end|> transition
            logits_w = _warm_pf(0, min(128, self.max_len - 32), skip_lm=False)
            if logits_w is not None:
                if self.action_grammar is not None:
                    self.action_grammar.reset()
                    self.action_grammar.mask(logits_w[0, -1].float(), self.action_grammar.initial)

                # Action decode step (also exercises truncate_step when clipped by max_new_tokens)
                self.run(req, torch.tensor([[st.ACTION_START_ID]], dtype=torch.long, device=DEVICE), None, max_new_tokens=6)
                if self._step_kv_rows >= 2:
                    self.truncate_step(req, 1)

                # Reasoning phase + forced acc < 3 rollback + <|thought_end|> transition
                _warm_pf(0, min(128, self.max_len - 64), skip_lm=False)
                self.temperature_phase.zero_()
                self._phase_cpu = False
                if self.action_grammar is not None:
                    self.action_grammar.reset()
                t_start = torch.tensor([[st.THOUGHT_START_ID]], dtype=torch.long, device=DEVICE)
                d = self._ensure_mtp_prefill(req, t_start, None)
                emitted, _, d = self.decode_step_spec4(req, t_start, d)
                # Force partial acceptance (acc < 3) in reasoning phase via deliberately mismatched draft
                bad_draft = torch.tensor([[st.IM_END_ID]], dtype=torch.long, device=DEVICE)
                if self._phase_cpu and emitted:
                    conf = torch.tensor([[int(emitted[-1].item())]], dtype=torch.long, device=DEVICE)
                    if int(conf.item()) not in (st.THOUGHT_END_ID, st.IM_END_ID, st.ACTION_END_ID):
                        self.decode_step_spec4(req, conf, bad_draft)
                # Exercise <|thought_end|> transition + rejected d0 rollback
                if self._phase_cpu:
                    t_end = torch.tensor([[st.THOUGHT_END_ID]], dtype=torch.long, device=DEVICE)
                    self.decode_step_spec4(req, t_end, bad_draft)
                self._restore_slot(0)
        finally:
            if tp2_coord is not None and hasattr(tp2_coord, "end_warmup"):
                tp2_coord.end_warmup()
            self.reset()
            self.spec_seed.copy_(seed_saved)
            self.spec_counter.copy_(counter_saved)
            torch.set_rng_state(cpu_rng)
            torch.cuda.set_rng_state(cuda_rng)
            torch.cuda.empty_cache()
            torch.cuda.synchronize()

    def decode_step_spec4(self, req, confirm_id, draft_id):
        """T=4 speculative decode: 3 drafts (or 2 in reasoning if MTP_REASONING_HOPS=2), emits 1–4 tokens."""
        draft_id = self._ensure_mtp_prefill(req, confirm_id, draft_id)
        use_r2 = (
            getattr(self, "mtp_reasoning_hops", 3) == 2
            and getattr(self, "_phase_cpu", False)
            and getattr(self, "spec_preamble_graph_r2", None) is not None
        )
        chain_entries = 1 if use_r2 else 2
        self._last_step_chain_entries = chain_entries
        self._last_step_drafts = 2 if use_r2 else 3
        self._last_step_use_r2 = bool(use_r2)
        rec_srcs = self._rec_srcs_r2 if use_r2 else getattr(self, "_rec_srcs_r3", self._rec_srcs)
        self._last_step_rec_srcs = rec_srcs

        if getattr(self, "_use_unified_step_graph", False):
            # Unified device-driven full-step CUDA graph:
            # 1-launch pre-step setup -> single unified replay (d1/d2 + main + sampler
            # + device KV/MTP/GDN conditional rollback + next-step d0 MTP + int32[11]
            # metadata pack) -> single pinned async DMA + 1 event sync at end of step.
            from sash.kernels.decode_preamble_graph import unified_step_setup
            if getattr(self, "_tp2_coord", None) is not None:
                # Zero-sync lock-free doorbell wake on the hot decode loop: Rank 1 already holds
                # confirm_id in ex.mtp_tok_in and draft_id in ex.draft_id on GPU 1. When a caller
                # injects an explicit synthetic draft tensor (e.g. warmup/verify bad_draft), pass
                # both token ids explicitly so Rank 1 mirrors the exact same inputs.
                if draft_id.data_ptr() != self.draft_id.data_ptr():
                    self._tp2_coord.dispatch_decode_step(
                        req.rope_pos, use_r2,
                        confirm_id=int(confirm_id.reshape(()).item()),
                        draft_id=int(draft_id.reshape(()).item()),
                    )
                else:
                    self._tp2_coord.dispatch_decode_step(req.rope_pos, use_r2)
            unified_step_setup(self, req.rope_pos, confirm_id, draft_id)
            if self._prev_mtp_logits.data_ptr() != self.spec_q0.data_ptr():
                self.spec_q0.copy_(self._prev_mtp_logits)
            if use_r2:
                self.spec_preamble_graph_r2.replay()
            else:
                self.spec_preamble_graph.replay()
            self._step_meta_pin.copy_(self._step_meta_dev, non_blocking=True)
            self._step_meta_event.record()
            self._step_meta_event.synchronize()
            metadata = self._step_meta_pin.tolist()
            if self.action_grammar is not None and metadata[10]:
                raise RuntimeError('Invalid action grammar state in verified prefix')
            accepts, sampled, draft_cpu = metadata[:3], metadata[3:7], metadata[7:10]
            self._last_draft_token_ids = draft_cpu[:self._last_step_drafts]
            if spec_diag.ENABLED:
                spec_diag.record(self.spec_p, self.spec_q, self.spec_draft_ids, accepts, sampled)
            max_acc = 2 if use_r2 else 3
            accept_count = accepts.index(0) if 0 in accepts[:max_acc] else max_acc
            drafts = [self.spec_d0, self.spec_d1, self.spec_d2]
            emitted = drafts[:accept_count] + [self.spec_sampled[accept_count:accept_count+1].view(1, 1)]
            self._step_kv_rows = accept_count + 1
            req.pos += accept_count + 1
            req.rope_pos += accept_count + 1
            self._emitted_token_ids = draft_cpu[:accept_count] + [sampled[accept_count]]
            for tid in self._emitted_token_ids:
                self._advance_phase_cpu(tid)
            self._last_step_accept_count = accept_count
            if hasattr(self, "_mtp_seq_cpu"):
                for _ in range(chain_entries):
                    self._mtp_seq_cpu = min(self._mtp_seq_cpu, self.mtp_max_len - 1) + 1
                if MTP_ROLLBACK and accept_count < chain_entries:
                    self._mtp_seq_cpu -= (chain_entries - accept_count)
                self._mtp_seq_cpu = min(self._mtp_seq_cpu, self.mtp_max_len - 1) + 1
            self._prev_mtp_logits = self.spec_q0
            return emitted, accept_count, self.draft_id

        c, rope_s = self._rope_at(req.rope_pos, 4)
        self.cos.copy_(c)
        self.sin.copy_(rope_s)
        self.spec_d0.copy_(draft_id)
        if self._prev_mtp_logits.data_ptr() != self.spec_q0.data_ptr():
            self.spec_q0.copy_(self._prev_mtp_logits)
        self.tok[:, 0:1].copy_(confirm_id)
        if use_r2:
            self.spec_preamble_graph_r2.replay()
        else:
            self.spec_preamble_graph.replay()
        d0, d1, d2 = self.spec_d0, self.spec_d1, self.spec_d2
        accept_t, sampled_t = self.spec_accepts, self.spec_sampled
        draft_ids = self.spec_draft_ids

        # Collect emitted-token metadata in the same blocking transfer as acceptance.
        # Future MTP work can then remain asynchronous while run() checks stop IDs.
        fields = [accept_t, sampled_t, draft_ids.to(torch.int32)]
        if self.action_grammar is not None:
            fields.append(self.action_grammar.invalid_commit.to(torch.int32).reshape(1))
        metadata = torch.cat(fields).tolist()
        if self.action_grammar is not None:
            if metadata.pop():
                raise RuntimeError('Invalid action grammar state in verified prefix')
        accepts, sampled, draft_cpu = metadata[:3], metadata[3:7], metadata[7:]
        self._last_draft_token_ids = draft_cpu[:self._last_step_drafts]

        if spec_diag.ENABLED:
            # Off unless SPEC_DIAG=1.  Pulls p and q to the host, so it perturbs
            # latency; it does not change what is emitted.
            spec_diag.record(self.spec_p, self.spec_q, draft_ids, accepts, sampled)
        max_acc = 2 if use_r2 else 3
        accept_count = accepts.index(0) if 0 in accepts[:max_acc] else max_acc

        drafts  = [d0, d1, d2]
        emitted = drafts[:accept_count]
        # KV rows this step keeps: [confirm, d0 .. d(k-1)].  The token emitted last is
        # sampled from this step's logits and only gets a row when the next step writes
        # it as `confirm`, so it is always one ahead of the cache.
        self._step_kv_rows = accept_count + 1

        if accept_count == 3:
            bonus = sampled_t[3:4].view(1, 1)
            emitted = emitted + [bonus]
            req.pos      += 4
            req.rope_pos += 4
            next_tok         = bonus
            next_hidden_slot = 3
        else:
            k    = accept_count
            corr = sampled_t[k:k+1].view(1, 1)
            emitted = emitted + [corr]
            req.pos      += k + 1
            req.rope_pos += k + 1
            self.kv_seq -= (3 - k)
            next_tok         = corr
            next_hidden_slot = k
            rec_srcs = self._rec_srcs_r2 if use_r2 else getattr(self, "_rec_srcs_r3", self._rec_srcs)
            self._restore_slot(k, rec_srcs=rec_srcs)

        self._emitted_token_ids = draft_cpu[:accept_count] + [sampled[accept_count]]
        for tid in self._emitted_token_ids:
            self._advance_phase_cpu(tid)
        self._last_step_accept_count = accept_count

        # The chained MTP replays above were conditioned on accepted/drafted tokens and
        # wrote `chain_entries` entries. If those drafts were rejected, drop their entries.
        if MTP_ROLLBACK and accept_count < chain_entries:
            self.mtp_seq -= (chain_entries - accept_count)
        if hasattr(self, "_mtp_seq_cpu"):
            for _ in range(chain_entries):
                self._mtp_seq_cpu = min(self._mtp_seq_cpu, self.mtp_max_len - 1) + 1
            if MTP_ROLLBACK and accept_count < chain_entries:
                self._mtp_seq_cpu -= (chain_entries - accept_count)

        # ── Prepare next step's d0 via MTP ────────────────────────────────
        mtp_pos = req.rope_pos - 1
        c, s = self._rope_at(mtp_pos, 1)
        self.mtp_hidden_in.copy_(self.hidden[:, next_hidden_slot:next_hidden_slot+1, :])
        self.mtp_tok_in.copy_(next_tok)
        if MTP_PHASE_AWARE:
            # The global phase includes only verified inputs. A rejected draft
            # delimiter must not affect the correction/bonus token's proposal.
            self.mtp_phase_in.copy_(self.temperature_phase)
        if getattr(self, 'mtp_action_grammar', False):
            self.mtp_grammar_in.copy_(self.action_grammar.state)
        self.mtp_cos.copy_(c); self.mtp_sin.copy_(s)
        self.mtp_graph.replay()
        if hasattr(self, "_mtp_seq_cpu"):
            self._mtp_seq_cpu = min(self._mtp_seq_cpu, self.mtp_max_len - 1) + 1

        # mtp_graph already updated self.spec_q0 and self.draft_id in-graph.
        self._prev_mtp_logits = self.spec_q0
        return emitted, accept_count, self.draft_id

    def turn_tail_ids(self, tail: int | None, already_closed: bool) -> torch.Tensor:
        """Ids the next prefill must write to finish the previous assistant turn.

        Three things can be owed, in order: the last generated token if the decode
        loop left it without a KV row (see run()), the <|im_end|> that terminates the
        turn, and the newline after it.

        The <|im_end|> is skipped when the reply already ended with one — it is a
        stop token, so a turn can end on it, and adding the close's copy on top would
        write it twice.

        These used to be written by replaying the T=4 decode graph, which cost a whole
        main-model forward pass per turn *and* corrupted the GDN state: dn_decode_spec_t4
        advances conv and rec_in through all four slots, so the two newline pad tokens in
        slots [2:4] were permanently folded into every linear-attention layer's recurrent
        state even though kv_seq only advanced by 2.  Carrying them into the next
        prefill costs ~0.2 ms and advances the recurrent state by exactly the real tokens.
        """
        ids = [] if tail is None else [tail]
        if not already_closed:
            ids.append(st.IM_END_ID)
        ids.append(st.NEWLINE_ID)
        return torch.tensor([ids], dtype=torch.long, device=DEVICE)

    @torch.inference_mode()
    def prefill(self, req, input_ids, pixel_values=None, grid_thw=None):
        """Append prompt tokens, returning logits and a deferred draft (None).

        First-token policy belongs to the caller. The first decode step seeds
        MTP from that exact token. Prefills that only close a turn or append more
        prompt text therefore consume no draft RNG and create no draft entries.
        """
        self._decode_start_checkpoint = None
        kv_fill = req.pos
        assert kv_fill + input_ids.shape[1] <= self.max_len, \
            f"KV buffer full: {kv_fill} + {input_ids.shape[1]} exceeds max_len {self.max_len}"
        coord = getattr(self, "_tp2_coord", None)
        if coord is not None:
            vis_ov = getattr(self, "_next_prefill_vision_embeds", None)
            p2p_vis_rows = 0
            if self.w.vit is not None and not getattr(self.w.vit, "tp_sharded", False):
                if vis_ov is not None:
                    p2p_vis_rows = int(vis_ov.shape[0])
                elif pixel_values is not None and grid_thw is not None:
                    cpu_grid = getattr(grid_thw, "_cpu_grid", None)
                    if cpu_grid is None:
                        cpu_grid = grid_thw.tolist()
                    m2 = self.w.vit.merge ** 2
                    p2p_vis_rows = sum((int(t) * int(h) * int(w)) // m2 for t, h, w in cpu_grid)
            self._next_prefill_p2p_vis_rows = p2p_vis_rows
            coord.dispatch_prefill(
                req.pos, req.rope_pos, input_ids, pixel_values, grid_thw,
                vis_ov,
                getattr(self, "_next_prefill_mtp_cap", None),
                bool(getattr(self, "_next_prefill_skip_lm_head", False)),
                p2p_vis_rows=p2p_vis_rows,
                mtp_seq_sync=getattr(self, "_mtp_seq_cpu", None),
            )
        try:
            hidden, logits = _prefill(input_ids, self, req, pixel_values, grid_thw)
            self._prefill_hidden.copy_(hidden)
            self._mtp_prefill_pos = req.pos
            self._mtp_prefill_rope_pos = req.rope_pos
            self._mtp_prefill_pending = True
        except BaseException:
            if coord is not None:
                try:
                    coord.wait_prefill()
                except Exception:
                    pass
            raise
        if coord is not None:
            coord.wait_prefill()
        return logits, None

    def _ensure_mtp_prefill(self, req, first_id, draft_id):
        """Initialize once on the first real decode, including direct-step callers."""
        if self._mtp_prefill_pending:
            if (req.pos != self._mtp_prefill_pos
                    or req.rope_pos != self._mtp_prefill_rope_pos):
                raise RuntimeError("Prompt positions changed before the first MTP draft")
            first_int = int(first_id.reshape(()).item())
            coord = getattr(self, "_tp2_coord", None)
            if coord is not None:
                coord.dispatch_mtp_prefill(
                    req.pos, req.rope_pos, first_int, 0,
                    mtp_seq_sync=getattr(self, "_mtp_seq_cpu", None),
                )
            try:
                self._advance_phase_cpu(first_int)
                draft_id, self._prev_mtp_logits = _mtp_prefill(
                    self._prefill_hidden, first_id, self, last_pos=req.rope_pos - 1)
                self.draft_id.copy_(draft_id)
                self._mtp_prefill_pending = False
            except BaseException:
                if coord is not None:
                    try:
                        coord.wait_mtp_prefill()
                    except Exception:
                        pass
                raise
            if coord is not None:
                coord.wait_mtp_prefill()
        elif draft_id is None:
            raise RuntimeError("Decode requires a fresh prefill or a continuation draft")
        return draft_id

    @torch.inference_mode()
    def run(self, req, tok_id, init_draft, max_new_tokens=20):
        """Speculative decode loop. Returns (tokens, accept_rate, n_steps)."""
        from sash.diagnostics.phase_decode_timing import DecodePhaseTimer
        phase_timer = DecodePhaseTimer(self._phase_timing_pool)
        begin_sampling_request(self.spec_seed, self.spec_counter)


        first_tok_int = tok_id.item()
        draft     = init_draft
        if max_new_tokens > 1:
            self.temperature_phase.zero_()
            self._phase_cpu = False
            if self.action_grammar is not None:
                self.action_grammar.reset()
            draft = self._ensure_mtp_prefill(req, tok_id, draft)
            self._advance_phase_cpu(first_tok_int)
        generated = [first_tok_int]
        from sash.diagnostics.mtp_phase_metrics import PhaseMetrics
        phase_metrics = PhaseMetrics(generated[0])
        confirm   = tok_id
        drafted   = accepted = step_count = 0
        slot_accepts = [0, 0, 0]
        # Between steps the cache is always exactly one token behind the text: the
        # freshly sampled token gets its row when the next step writes it as `confirm`.
        # The caller settles that debt by carrying the token into the next prefill.
        self.tail_unbacked = True

        def _done(tok):
            return tok in st.STOP_IDS

        def _store(sc=step_count):
            n_steps = max(sc, 1)
            self._slot_accept_rates = [s / n_steps for s in slot_accepts]
            self._mtp_phase_metrics = phase_metrics.snapshot()
            phase_timer.finish()
            self._phase_decode_timer = phase_timer
            self._last_decode_steps = sc
            self._last_emitted_tokens = len(generated) - 1

        while len(generated) < max_new_tokens and not _done(generated[-1]):
            phase_timer.begin_step(phase_metrics.section)
            emitted, n_acc, next_draft = self.decode_step_spec4(req, confirm, draft)
            phase_timer.finish_step(
                self._emitted_token_ids, max_new_tokens - len(generated),
                self._last_step_drafts, n_acc,
            )
            phase_metrics.record_step(self._last_draft_token_ids, n_acc)
            step_count += 1
            drafted  += getattr(self, "_last_step_drafts", 3)
            accepted += n_acc
            for s in range(n_acc):
                slot_accepts[s] += 1
            for idx, tok in enumerate(emitted):
                generated.append(self._emitted_token_ids[idx])
                phase_metrics.observe(generated[-1])
                if _done(generated[-1]) or len(generated) >= max_new_tokens:
                    # Slots 0..idx+1 of this step back [confirm, e0..e_idx].  Anything
                    # emitted after e_idx was sampled past the stop and must not stay
                    # in the cache; e_idx itself is only backed if it is not the last
                    # entry, which is the one still awaiting its row.
                    if idx < len(emitted) - 1:
                        self.truncate_step(req, idx + 2)
                        self.tail_unbacked = False
                    self.last_finish_reason = "stop" if _done(generated[-1]) else "length"
                    _store(step_count)
                    return generated[:max_new_tokens], accepted / drafted, drafted
            confirm = emitted[-1]
            draft   = next_draft

        self.last_finish_reason = (
            "stop" if _done(generated[-1]) else ("length" if len(generated) >= max_new_tokens else "stop")
        )
        _store(step_count)
        return generated[:max_new_tokens], accepted / drafted if drafted else 0.0, drafted

    def run_streaming(self, req, tok_id, init_draft, max_new_tokens=20):
        """Speculative decode loop. Yields token ids one at a time for SSE streaming.
        Stores accept_rate, slot_accepts, n_steps as self._stream_* after completion."""
        begin_sampling_request(self.spec_seed, self.spec_counter)


        last_id     = tok_id.item()
        draft       = init_draft
        if max_new_tokens > 1:
            self.temperature_phase.zero_()
            self._phase_cpu = False
            if self.action_grammar is not None:
                self.action_grammar.reset()
            draft = self._ensure_mtp_prefill(req, tok_id, draft)
            self._advance_phase_cpu(last_id)
        n_generated = 1   # tok_id already emitted by caller before iterating
        confirm     = tok_id
        drafted = accepted = step_count = 0
        slot_accepts = [0, 0, 0]
        self.tail_unbacked = True   # see run(): the cache trails the text by one token

        def _done(tok):
            return tok in st.STOP_IDS

        def _store_stats(sc=step_count):
            n_steps = max(sc, 1)
            self._stream_accept_rate  = accepted / drafted if drafted else 0.0
            self._stream_slot_accepts = [s / n_steps for s in slot_accepts]
            self._stream_n_steps      = drafted
            self._stream_n_generated  = n_generated
            self._last_decode_steps   = sc
            self._last_emitted_tokens = max(n_generated - 1, 0)

        while n_generated < max_new_tokens and not _done(last_id):
            emitted, n_acc, next_draft = self.decode_step_spec4(req, confirm, draft)
            step_count += 1
            drafted  += getattr(self, "_last_step_drafts", 3)
            accepted += n_acc
            for s in range(n_acc):
                slot_accepts[s] += 1
            for idx, tok in enumerate(emitted):
                tid = self._emitted_token_ids[idx]
                last_id = tid
                yield tid
                n_generated += 1
                if _done(tid) or n_generated >= max_new_tokens:
                    if idx < len(emitted) - 1:
                        self.truncate_step(req, idx + 2)
                        self.tail_unbacked = False
                    self.last_finish_reason = "stop" if _done(tid) else "length"
                    confirm = tok
                    _store_stats(step_count)
                    return
            confirm = emitted[-1]
            draft   = next_draft

        self.last_finish_reason = (
            "stop" if _done(last_id) else ("length" if n_generated >= max_new_tokens else "stop")
        )
        _store_stats(step_count)

"""Unified 4-bit group-128 (W4-g128) MLP & LM-Head kernels for SASH.

Supports both quantization paths with a single shared packed weight format:
  - Packed weights: uint8 [N, K // 2] (split-half per 128-element group:
    low nibble = k in 0..63, high nibble = k in 64..127, stored as q + 8 in [0..15])
  - Group scales:   bfloat16 [N, K // 128]

Prefill paths (M > 4):
  1. W4A8-FP8 (`w4a8_fp8_gemm`):
     Unpacks signed int4 [-8, 7] bit-exactly to float8_e4m3fn in registers and
     multiplies against SASH's existing FP8 activations using native Ada/Hopper/
     Blackwell FP8 Tensor Cores (both fp16-accum and fp32-accum modes).
  2. W4A8-QQQ (`w4a8_qqq_gemm`):
     Unpacks signed int4 [-8, 7] to int8 in registers and multiplies against
     dynamic per-token int8 activations using native Ampere/Ada/Hopper/Blackwell
     INT8 Tensor Cores (exact int32 accumulation, immune to FP16 overflow and
     Triton 3.8 fp16-accum regression).

Decode path (M <= 4):
  - Shared `w4a16_decode_gemm`:
    Unpacks W4 -> FP16 in registers and runs BM_PAD=16 FP16 Tensor Core dots
    with L2-cold SM89-tuned (BN, SPLIT_K, num_warps, num_stages) configs.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Weight packing (RTN or activation-weighted MSE scale search)
# ---------------------------------------------------------------------------
@torch.no_grad()
def _pack_w4_chunk(
    w_chunk: torch.Tensor,
    group_size: int = 128,
    act_sq: torch.Tensor | None = None,
    mse_ratios: tuple[float, ...] = (0.78, 0.84, 0.88, 0.92, 0.96, 1.00),
) -> tuple[torch.Tensor, torch.Tensor]:
    N, K = w_chunk.shape
    G = K // group_size
    wg = w_chunk.float().view(N, G, group_size)
    amax = wg.abs().amax(dim=-1).clamp(min=1e-12)  # [N, G]

    if act_sq is not None:
        # Activation-weighted MSE search for optimal group clipping ratio
        aw = act_sq.float().to(w_chunk.device).view(1, G, group_size)
        best_err = torch.full((N, G), float("inf"), dtype=torch.float32, device=w_chunk.device)
        best_scale = amax / 7.0
        for r in mse_ratios:
            sc = (amax * r) / 7.0
            q = torch.clamp(torch.round(wg / sc.unsqueeze(-1)), -8, 7)
            diff = wg - q * sc.unsqueeze(-1)
            err = (diff * diff * aw).sum(dim=-1)
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_scale = torch.where(better, sc, best_scale)
        scales = best_scale
    else:
        scales = amax / 7.0

    q = torch.clamp(torch.round(wg / scales.unsqueeze(-1)), -8, 7).to(torch.int16) + 8
    lo = q[:, :, : group_size // 2].to(torch.uint8)
    hi = q[:, :, group_size // 2 :].to(torch.uint8)
    packed = (lo | (hi << 4)).reshape(N, K // 2).contiguous()
    return packed, scales.to(torch.bfloat16).contiguous()


@torch.no_grad()
def pack_w4_g128(
    w_bf16: torch.Tensor,
    group_size: int = 128,
    act_sq: torch.Tensor | None = None,
    chunk_rows: int = 4096,
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack [N, K] BF16/FP32 weight into split-half uint8 [N, K//2] + bf16 scales [N, K//128].

    Processes large weights in row chunks on `device` to bound transient VRAM usage
    (supports streaming directly from a CPU safetensors tensor).
    """
    N, K = w_bf16.shape
    assert K % group_size == 0, f"K={K} must be divisible by group_size={group_size}"
    dev = w_bf16.device if device is None else torch.device(device)
    if N <= chunk_rows and w_bf16.device == dev:
        return _pack_w4_chunk(w_bf16, group_size=group_size, act_sq=act_sq)

    w_pack = torch.empty((N, K // 2), dtype=torch.uint8, device=dev)
    sg = torch.empty((N, K // group_size), dtype=torch.bfloat16, device=dev)
    for i in range(0, N, chunk_rows):
        j = min(i + chunk_rows, N)
        chunk = w_bf16[i:j].to(device=dev, dtype=torch.bfloat16)
        p_c, s_c = _pack_w4_chunk(chunk, group_size=group_size, act_sq=act_sq)
        w_pack[i:j].copy_(p_c)
        sg[i:j].copy_(s_c)
    return w_pack, sg


@torch.no_grad()
def compute_smooth_scale(
    x_absmax: torch.Tensor,
    w_absmax: torch.Tensor,
    alpha: float = 0.35,
) -> torch.Tensor:
    """Compute SmoothQuant channel migration vector s = x_max^alpha / w_max^(1-alpha)."""
    x_m = x_absmax.float().clamp(min=1e-5)
    w_m = w_absmax.float().clamp(min=1e-5)
    return (x_m.pow(alpha) / w_m.pow(1.0 - alpha)).clamp(min=1e-2, max=1e2)


# ---------------------------------------------------------------------------
# Dynamic per-token BF16 -> INT8 activation quantization kernel
# ---------------------------------------------------------------------------
@triton.jit
def _quant_bf16_to_int8_row_kernel(
    X_ptr, Out_ptr, Scale_ptr,
    K,
    stride_xm, stride_xk,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    amax = 0.0
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mask = offs_k < K
        x = tl.load(X_ptr + row * stride_xm + offs_k * stride_xk, mask=mask, other=0.0).to(tl.float32)
        amax = tl.maximum(amax, tl.max(tl.abs(x), axis=0))
    scale = tl.maximum(amax / 127.0, 1e-12)
    inv_scale = 1.0 / scale
    tl.store(Scale_ptr + row, scale)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mask = offs_k < K
        x = tl.load(X_ptr + row * stride_xm + offs_k * stride_xk, mask=mask, other=0.0).to(tl.float32)
        q = tl.extra.cuda.libdevice.rint(x * inv_scale)
        q = tl.clamp(q, -127.0, 127.0).to(tl.int8)
        tl.store(Out_ptr + row * K + offs_k, q, mask=mask)


def quant_bf16_to_int8_row(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    shape = x.shape
    K = shape[-1]
    x2d = x.reshape(-1, K).contiguous()
    M = x2d.shape[0]
    out = torch.empty((M, K), dtype=torch.int8, device=x.device)
    scale = torch.empty((M,), dtype=torch.float32, device=x.device)
    block_k = 4096 if K <= 4096 else 2048
    _quant_bf16_to_int8_row_kernel[(M,)](
        x2d, out, scale, K, x2d.stride(0), x2d.stride(1),
        BLOCK_K=block_k, num_warps=4,
    )
    return out, scale


# ---------------------------------------------------------------------------
# Prefill Kernel 1: W4A8-FP8-g128 (in-register W4 -> E4M3FN + FP8 TC)
# ---------------------------------------------------------------------------
@triton.jit
def _w4a8_fp8_gemm_kernel(
    A_ptr, W_pack_ptr, SA_ptr, SG_ptr, C_ptr,
    M, N, K,
    stride_am, stride_ak, stride_wn, stride_wk, stride_sgn, stride_sgk, stride_cm, stride_cn,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GROUP_M: tl.constexpr,
    USE_FP16_ACC: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BM)
    num_pid_n = tl.cdiv(N, BN)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_kh = tl.arange(0, BK // 2)

    a_lo_ptrs = A_ptr + offs_m[:, None] * stride_am + offs_kh[None, :] * stride_ak
    a_hi_ptrs = A_ptr + offs_m[:, None] * stride_am + (offs_kh[None, :] + BK // 2) * stride_ak
    w_ptrs = W_pack_ptr + offs_n[:, None] * stride_wn + offs_kh[None, :] * stride_wk

    acc_f32 = tl.zeros((BM, BN), dtype=tl.float32)
    num_groups = K // BK
    for g in range(0, num_groups):
        packed = tl.load(w_ptrs, mask=(offs_n[:, None] < N), other=0x88)
        w_lo = ((packed & 0x0F).to(tl.int8) - 8).to(tl.float16).to(tl.float8e4nv)
        w_hi = (((packed >> 4) & 0x0F).to(tl.int8) - 8).to(tl.float16).to(tl.float8e4nv)

        a_lo = tl.load(a_lo_ptrs, mask=(offs_m[:, None] < M), other=0.0)
        a_hi = tl.load(a_hi_ptrs, mask=(offs_m[:, None] < M), other=0.0)

        if USE_FP16_ACC:
            dot_part = tl.dot(a_lo, tl.trans(w_lo), out_dtype=tl.float16)
            dot_part = tl.dot(a_hi, tl.trans(w_hi), dot_part, out_dtype=tl.float16)
            dot_f32 = dot_part.to(tl.float32)
        else:
            dot_f32 = tl.dot(a_lo, tl.trans(w_lo), out_dtype=tl.float32)
            dot_f32 = tl.dot(a_hi, tl.trans(w_hi), dot_f32, out_dtype=tl.float32)

        sg = tl.load(SG_ptr + offs_n * stride_sgn + g * stride_sgk, mask=offs_n < N, other=0.0).to(tl.float32)
        acc_f32 += dot_f32 * sg[None, :]

        a_lo_ptrs += BK * stride_ak
        a_hi_ptrs += BK * stride_ak
        w_ptrs += (BK // 2) * stride_wk

    sa = tl.load(SA_ptr + offs_m, mask=offs_m < M, other=0.0).to(tl.float32)
    out = (acc_f32 * sa[:, None]).to(tl.bfloat16)
    tl.store(
        C_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn,
        out,
        mask=(offs_m[:, None] < M) & (offs_n[None, :] < N),
    )


def w4a8_fp8_gemm(
    x_fp8: torch.Tensor,
    sa: torch.Tensor,
    w_pack: torch.Tensor,
    sg: torch.Tensor,
    use_fp16_acc: bool = True,
) -> torch.Tensor:
    orig_shape = x_fp8.shape
    K = orig_shape[-1]
    x2d = x_fp8.reshape(-1, K)
    M = x2d.shape[0]
    N = w_pack.shape[0]
    sa_1d = sa.reshape(-1)
    out = torch.empty((M, N), dtype=torch.bfloat16, device=x_fp8.device)
    bm, bn = 64, 128
    nw = 4 if use_fp16_acc else 8
    grid = (triton.cdiv(M, bm) * triton.cdiv(N, bn),)
    _w4a8_fp8_gemm_kernel[grid](
        x2d, w_pack, sa_1d, sg, out, M, N, K,
        x2d.stride(0), x2d.stride(1),
        w_pack.stride(0), w_pack.stride(1),
        sg.stride(0), sg.stride(1),
        out.stride(0), out.stride(1),
        BM=bm, BN=bn, BK=128, GROUP_M=8, USE_FP16_ACC=use_fp16_acc,
        num_warps=nw, num_stages=3,
    )
    return out.reshape(*orig_shape[:-1], N)


# ---------------------------------------------------------------------------
# Prefill Kernel 2: W4A8-QQQ-g128 (in-register W4 -> INT8 + INT8 TC s32 accum)
# ---------------------------------------------------------------------------
@triton.jit
def _w4a8_qqq_gemm_kernel(
    A_ptr, W_pack_ptr, SA_ptr, SG_ptr, C_ptr,
    M, N, K,
    stride_am, stride_ak, stride_wn, stride_wk, stride_sgn, stride_sgk, stride_cm, stride_cn,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BM)
    num_pid_n = tl.cdiv(N, BN)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_kh = tl.arange(0, BK // 2)

    a_lo_ptrs = A_ptr + offs_m[:, None] * stride_am + offs_kh[None, :] * stride_ak
    a_hi_ptrs = A_ptr + offs_m[:, None] * stride_am + (offs_kh[None, :] + BK // 2) * stride_ak
    w_ptrs = W_pack_ptr + offs_n[:, None] * stride_wn + offs_kh[None, :] * stride_wk

    acc_f32 = tl.zeros((BM, BN), dtype=tl.float32)
    num_groups = K // BK
    for g in range(0, num_groups):
        packed = tl.load(w_ptrs, mask=(offs_n[:, None] < N), other=0x88)
        w_lo = (packed & 0x0F).to(tl.int8) - 8
        w_hi = ((packed >> 4) & 0x0F).to(tl.int8) - 8

        a_lo = tl.load(a_lo_ptrs, mask=(offs_m[:, None] < M), other=0)
        a_hi = tl.load(a_hi_ptrs, mask=(offs_m[:, None] < M), other=0)

        dot_s32 = tl.dot(a_lo, tl.trans(w_lo), out_dtype=tl.int32)
        dot_s32 = tl.dot(a_hi, tl.trans(w_hi), dot_s32, out_dtype=tl.int32)

        sg = tl.load(SG_ptr + offs_n * stride_sgn + g * stride_sgk, mask=offs_n < N, other=0.0).to(tl.float32)
        acc_f32 += dot_s32.to(tl.float32) * sg[None, :]

        a_lo_ptrs += BK * stride_ak
        a_hi_ptrs += BK * stride_ak
        w_ptrs += (BK // 2) * stride_wk

    sa = tl.load(SA_ptr + offs_m, mask=offs_m < M, other=0.0).to(tl.float32)
    out = (acc_f32 * sa[:, None]).to(tl.bfloat16)
    tl.store(
        C_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn,
        out,
        mask=(offs_m[:, None] < M) & (offs_n[None, :] < N),
    )


def w4a8_qqq_gemm_prequant(
    x_i8: torch.Tensor,
    sa_i8: torch.Tensor,
    w_pack: torch.Tensor,
    sg: torch.Tensor,
    orig_prefix_shape: tuple[int, ...] | None = None,
) -> torch.Tensor:
    M, K = x_i8.shape
    N = w_pack.shape[0]
    out = torch.empty((M, N), dtype=torch.bfloat16, device=x_i8.device)
    bm, bn = 64, 128
    grid = (triton.cdiv(M, bm) * triton.cdiv(N, bn),)
    _w4a8_qqq_gemm_kernel[grid](
        x_i8, w_pack, sa_i8, sg, out, M, N, K,
        x_i8.stride(0), x_i8.stride(1),
        w_pack.stride(0), w_pack.stride(1),
        sg.stride(0), sg.stride(1),
        out.stride(0), out.stride(1),
        BM=bm, BN=bn, BK=128, GROUP_M=8,
        num_warps=4, num_stages=3,
    )
    if orig_prefix_shape is not None:
        return out.reshape(*orig_prefix_shape, N)
    return out


def w4a8_qqq_gemm(x_bf16: torch.Tensor, w_pack: torch.Tensor, sg: torch.Tensor) -> torch.Tensor:
    x_i8, sa_i8 = quant_bf16_to_int8_row(x_bf16)
    return w4a8_qqq_gemm_prequant(x_i8, sa_i8, w_pack, sg, orig_prefix_shape=x_bf16.shape[:-1])


# ---------------------------------------------------------------------------
# Shared Fast Decode Kernel (M <= 16): W4A16-g128 via FP16 Tensor Core
# ---------------------------------------------------------------------------
@triton.jit
def _w4a16_decode_dot_kernel(
    X_ptr, W_pack_ptr, SG_ptr, Out_ptr,
    M, N, K,
    stride_xm, stride_xk, stride_wn, stride_wk, stride_sgn, stride_sgk,
    BM_PAD: tl.constexpr, BN: tl.constexpr, SPLIT_K: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_m = tl.arange(0, BM_PAD)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_kh = tl.arange(0, 64)

    num_groups = K // 128
    g_per_split = tl.cdiv(num_groups, SPLIT_K)
    g_start = pid_k * g_per_split
    g_end = tl.minimum(g_start + g_per_split, num_groups)

    x_lo_ptrs = X_ptr + offs_m[:, None] * stride_xm + (g_start * 128 + offs_kh)[None, :] * stride_xk
    x_hi_ptrs = x_lo_ptrs + 64 * stride_xk
    w_ptrs = W_pack_ptr + offs_n[:, None] * stride_wn + (g_start * 64 + offs_kh)[None, :] * stride_wk
    sg_ptrs = SG_ptr + offs_n * stride_sgn + g_start * stride_sgk

    mask_m = offs_m[:, None] < M
    mask_n = offs_n[:, None] < N
    mask_n1 = offs_n < N

    acc = tl.zeros((BM_PAD, BN), dtype=tl.float32)
    for _ in range(g_start, g_end):
        packed = tl.load(w_ptrs, mask=mask_n, other=0x88, eviction_policy="evict_first")
        sg = tl.load(sg_ptrs, mask=mask_n1, other=0.0).to(tl.float32)
        x_lo = tl.load(x_lo_ptrs, mask=mask_m, other=0.0).to(tl.float16)
        x_hi = tl.load(x_hi_ptrs, mask=mask_m, other=0.0).to(tl.float16)

        w_lo = ((packed & 0x0F).to(tl.int8) - 8).to(tl.float16)
        w_hi = (((packed >> 4) & 0x0F).to(tl.int8) - 8).to(tl.float16)

        part = tl.dot(x_lo, tl.trans(w_lo), out_dtype=tl.float32)
        part = tl.dot(x_hi, tl.trans(w_hi), part, out_dtype=tl.float32)
        acc += part * sg[None, :]

        x_lo_ptrs += 128 * stride_xk
        x_hi_ptrs += 128 * stride_xk
        w_ptrs += 64 * stride_wk
        sg_ptrs += stride_sgk

    if SPLIT_K == 1:
        tl.store(
            Out_ptr + offs_m[:, None] * N + offs_n[None, :],
            acc.to(tl.bfloat16),
            mask=mask_m & (offs_n[None, :] < N),
        )
    else:
        tl.store(
            Out_ptr + pid_k * (M * N) + offs_m[:, None] * N + offs_n[None, :],
            acc,
            mask=mask_m & (offs_n[None, :] < N),
        )


@triton.jit
def _w4_splitk_reduce_kernel(Part_ptr, Out_ptr, M, N, SPLIT_K: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask = offs_n < N
    acc = tl.zeros((BN,), dtype=tl.float32)
    for k in tl.static_range(SPLIT_K):
        acc += tl.load(Part_ptr + k * (M * N) + pid_m * N + offs_n, mask=mask, other=0.0)
    tl.store(Out_ptr + pid_m * N + offs_n, acc.to(tl.bfloat16), mask=mask)


# Deterministic per-shape (BN, SPLIT_K, num_warps, num_stages) decode configs.
# High-SM GPUs (>=96 SMs: RTX 5090 170 SMs, RTX 4090 128 SMs, H100 132 SMs) use
# SPLIT_K=4 on narrow-N down_proj (N=4096 -> 128*4=512 CTAs) to saturate all SMs.
_SM_COUNT_CACHE: dict[int, int] = {}


def _get_sm_count(device: torch.device) -> int:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    sm = _SM_COUNT_CACHE.get(idx)
    if sm is None:
        sm = int(torch.cuda.get_device_properties(idx).multi_processor_count)
        _SM_COUNT_CACHE[idx] = sm
    return sm


_DECODE_CONFIGS_SMALL_SM: dict[tuple[int, int], tuple[int, int, int, int]] = {
    (24576, 4096):  (64, 1, 8, 3),  # gateup: ~221 GB/s (1.80x vs FP8), zero Split-K buffer
    (12288, 4096):  (64, 1, 8, 3),  # TP2 gateup
    (4096, 12288):  (32, 1, 4, 3),  # down:   ~213 GB/s (1.74x vs FP8), zero Split-K buffer
    (4096, 6144):   (32, 1, 4, 3),  # TP2 down
    (248320, 4096): (64, 1, 2, 3),  # lm_head: zero extra reduce buffer, ~2.7x vs FP8
}

_DECODE_CONFIGS_LARGE_SM: dict[tuple[int, int], tuple[int, int, int, int]] = {
    (24576, 4096):  (64, 1, 8, 3),  # 384 CTAs (>2 waves on 170-SM RTX 5090)
    (12288, 4096):  (32, 1, 4, 3),  # 384 CTAs on TP2
    (4096, 12288):  (32, 4, 4, 3),  # 512 CTAs (3 waves on 170-SM RTX 5090)
    (4096, 6144):   (32, 4, 4, 3),  # 512 CTAs on TP2
    (248320, 4096): (64, 1, 2, 3),  # 3880 CTAs
}


def get_decode_config(N: int, K: int, device: torch.device) -> tuple[int, int, int, int]:
    sm_count = _get_sm_count(device)
    table = _DECODE_CONFIGS_LARGE_SM if sm_count >= 96 else _DECODE_CONFIGS_SMALL_SM
    return table.get((N, K), (32, 4 if (sm_count >= 96 and N <= 4096 and K >= 4096) else 1, 4, 3))


def w4a16_decode_gemm(
    x_bf16: torch.Tensor,
    w_pack: torch.Tensor,
    sg: torch.Tensor,
    split_k_override: int | None = None,
) -> torch.Tensor:
    orig_shape = x_bf16.shape
    K = orig_shape[-1]
    x2d = x_bf16.reshape(-1, K)
    M = x2d.shape[0]
    N = w_pack.shape[0]
    assert M <= 16, f"w4a16_decode_gemm expects M <= 16, got M={M}"

    bn, sk, nw, ns = get_decode_config(N, K, x_bf16.device)
    if split_k_override is not None:
        sk = int(split_k_override)
    out = torch.empty((M, N), dtype=torch.bfloat16, device=x_bf16.device)
    grid = (triton.cdiv(N, bn), sk)
    if sk == 1:
        _w4a16_decode_dot_kernel[grid](
            x2d, w_pack, sg, out, M, N, K,
            x2d.stride(0), x2d.stride(1),
            w_pack.stride(0), w_pack.stride(1),
            sg.stride(0), sg.stride(1),
            BM_PAD=16, BN=bn, SPLIT_K=1,
            num_warps=nw, num_stages=ns,
        )
    else:
        part = torch.empty((sk, M, N), dtype=torch.float32, device=x_bf16.device)
        _w4a16_decode_dot_kernel[grid](
            x2d, w_pack, sg, part, M, N, K,
            x2d.stride(0), x2d.stride(1),
            w_pack.stride(0), w_pack.stride(1),
            sg.stride(0), sg.stride(1),
            BM_PAD=16, BN=bn, SPLIT_K=sk,
            num_warps=nw, num_stages=ns,
        )
        _w4_splitk_reduce_kernel[(M, triton.cdiv(N, 256))](
            part, out, M, N, SPLIT_K=sk, BN=256, num_warps=4,
        )
    return out.reshape(*orig_shape[:-1], N)

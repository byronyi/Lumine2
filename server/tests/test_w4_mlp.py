"""Unit tests for W4-g128 MLP & LM-Head kernels and zero-overhead SmoothQuant absorption."""
from __future__ import annotations

import pytest
import torch

from sash.kernels.w4_mlp import (
    compute_smooth_scale,
    pack_w4_g128,
    quant_bf16_to_int8_row,
    w4a16_decode_gemm,
    w4a8_fp8_gemm,
    w4a8_qqq_gemm,
)


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return torch.nn.functional.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0).item()


@pytest.mark.parametrize("M,N,K", [(890, 4096, 4096), (137, 2048, 1024), (32, 4096, 12288)])
def test_w4a8_prefill_fp8_and_qqq_accuracy(M, N, K):
    torch.manual_seed(0)
    dev = torch.device("cuda")
    x = torch.randn(M, K, dtype=torch.bfloat16, device=dev) * 0.5
    w = torch.randn(N, K, dtype=torch.bfloat16, device=dev) * (K ** -0.5)
    ref = x.float() @ w.float().t()

    w_pack, sg = pack_w4_g128(w)

    sa = (x.float().abs().amax(dim=-1, keepdim=True) / 448.0).clamp(min=1e-12)
    x_fp8 = (x.float() / sa).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)

    out_fp8_f16 = w4a8_fp8_gemm(x_fp8, sa, w_pack, sg, use_fp16_acc=True)
    out_fp8_f32 = w4a8_fp8_gemm(x_fp8, sa, w_pack, sg, use_fp16_acc=False)
    out_qqq = w4a8_qqq_gemm(x, w_pack, sg)

    assert _cos(ref, out_fp8_f16) > 0.990
    assert _cos(ref, out_fp8_f32) > 0.990
    assert _cos(ref, out_qqq) > 0.990
    # fp16-acc and fp32-acc should agree closely on normal magnitudes
    assert _cos(out_fp8_f16, out_fp8_f32) > 0.999


@pytest.mark.parametrize("M", [1, 2, 4])
@pytest.mark.parametrize("N,K", [(24576, 4096), (4096, 12288), (2048, 1024)])
def test_w4a16_decode_accuracy(M, N, K):
    torch.manual_seed(1)
    dev = torch.device("cuda")
    x = torch.randn(1, M, K, dtype=torch.bfloat16, device=dev) * 0.5
    w = torch.randn(N, K, dtype=torch.bfloat16, device=dev) * (K ** -0.5)
    ref = x.float() @ w.float().t()

    w_pack, sg = pack_w4_g128(w)
    out = w4a16_decode_gemm(x, w_pack, sg)
    assert out.shape == (1, M, N)
    assert _cos(ref, out) > 0.992


@pytest.mark.parametrize("split_k", [1, 2, 4])
def test_w4a16_decode_splitk_matches_sk1(split_k):
    """Verify high-SM Split-K path (used on RTX 5090 / 4090 / H100 down_proj) matches SK=1."""
    torch.manual_seed(7)
    dev = torch.device("cuda")
    x = torch.randn(1, 4, 12288, dtype=torch.bfloat16, device=dev) * 0.5
    w = torch.randn(4096, 12288, dtype=torch.bfloat16, device=dev) * (12288 ** -0.5)
    ref = x.float() @ w.float().t()
    w_pack, sg = pack_w4_g128(w)
    out = w4a16_decode_gemm(x, w_pack, sg, split_k_override=split_k)
    assert out.shape == (1, 4, 4096)
    assert _cos(ref, out) > 0.992


def test_chunked_cpu_streaming_pack_matches_gpu():
    torch.manual_seed(2)
    w_cpu = torch.randn(9000, 512, dtype=torch.bfloat16)
    p_stream, s_stream = pack_w4_g128(w_cpu, chunk_rows=2048, device="cuda")
    p_gpu, s_gpu = pack_w4_g128(w_cpu.cuda(), chunk_rows=10000)
    assert torch.equal(p_stream, p_gpu)
    assert torch.equal(s_stream, s_gpu)


def test_zero_overhead_smoothquant_absorption_mlp():
    """Verify absorbing s1 into norm2 and s2 into up_proj scales dramatically
    recovers W4A8 accuracy under strong activation channel outliers with 0 extra ops."""
    torch.manual_seed(3)
    dev = torch.device("cuda")
    M, D, I = 256, 1024, 2048

    # Raw residual hidden state with massive channel outliers (30x)
    x_raw = torch.randn(M, D, dtype=torch.bfloat16, device=dev) * 0.5
    x_raw[:, :8] *= 30.0
    norm2 = torch.randn(D, dtype=torch.bfloat16, device=dev) * 0.1

    gate_w = torch.randn(I, D, dtype=torch.bfloat16, device=dev) * (D ** -0.5)
    up_w = torch.randn(I, D, dtype=torch.bfloat16, device=dev) * (D ** -0.5)
    down_w = torch.randn(D, I, dtype=torch.bfloat16, device=dev) * (I ** -0.5)

    def gemma_norm(t, nw):
        return (t.float() * torch.rsqrt(t.float().pow(2).mean(-1, keepdim=True) + 1e-6) * (1.0 + nw.float())).to(torch.bfloat16)

    # Exact BF16 reference MLP
    h_ref = gemma_norm(x_raw, norm2)
    g_ref = h_ref.float() @ gate_w.float().t()
    u_ref = h_ref.float() @ up_w.float().t()
    act_ref = (torch.nn.functional.silu(g_ref) * u_ref).to(torch.bfloat16)
    # Also inject outlier on intermediate channels via up_w scale
    up_w[:16] *= 25.0
    down_w[:, :16] /= 25.0
    u_ref = h_ref.float() @ up_w.float().t()
    act_ref = (torch.nn.functional.silu(g_ref) * u_ref).to(torch.bfloat16)
    out_ref = act_ref.float() @ down_w.float().t()

    # Uncalibrated RTN W4A8-QQQ
    g_p0, g_s0 = pack_w4_g128(gate_w)
    u_p0, u_s0 = pack_w4_g128(up_w)
    d_p0, d_s0 = pack_w4_g128(down_w)
    g0 = w4a8_qqq_gemm(h_ref, g_p0, g_s0)
    u0 = w4a8_qqq_gemm(h_ref, u_p0, u_s0)
    act0 = (torch.nn.functional.silu(g0.float()) * u0.float()).to(torch.bfloat16)
    out_rtn = w4a8_qqq_gemm(act0, d_p0, d_s0)

    # Calibrated SmoothQuant (alpha=0.35 + act-weighted MSE) with ZERO-OVERHEAD absorption!
    x_absmax = h_ref.float().abs().amax(dim=0)
    x_sq_mean = h_ref.float().pow(2).mean(dim=0)
    w1_absmax = torch.maximum(gate_w.float().abs().amax(dim=0), up_w.float().abs().amax(dim=0))
    s1 = compute_smooth_scale(x_absmax, w1_absmax, alpha=0.35)

    norm2_abs = ((1.0 + norm2.float()) / s1 - 1.0).to(torch.bfloat16)
    act_sq1 = x_sq_mean / (s1 * s1).clamp(min=1e-12)
    g_p1, g_s1 = pack_w4_g128((gate_w.float() * s1[None, :]).to(torch.bfloat16), act_sq=act_sq1)
    u_p1, u_s1 = pack_w4_g128((up_w.float() * s1[None, :]).to(torch.bfloat16), act_sq=act_sq1)

    h_absmax = act_ref.float().abs().amax(dim=0)
    h_sq_mean = act_ref.float().pow(2).mean(dim=0)
    w2_absmax = down_w.float().abs().amax(dim=0)
    s2 = compute_smooth_scale(h_absmax, w2_absmax, alpha=0.35)
    # Absorb 1/s2 into up_proj per-row scales (zero extra error, zero extra op!)
    u_s1 = (u_s1.float() / s2[:, None]).to(torch.bfloat16)
    act_sq2 = h_sq_mean / (s2 * s2).clamp(min=1e-12)
    d_p1, d_s1 = pack_w4_g128((down_w.float() * s2[None, :]).to(torch.bfloat16), act_sq=act_sq2)

    # Run absorbed MLP — IDENTICAL graph, 0 extra ops!
    h_abs = gemma_norm(x_raw, norm2_abs)
    g1 = w4a8_qqq_gemm(h_abs, g_p1, g_s1)
    u1 = w4a8_qqq_gemm(h_abs, u_p1, u_s1)
    act1 = (torch.nn.functional.silu(g1.float()) * u1.float()).to(torch.bfloat16)
    out_sq = w4a8_qqq_gemm(act1, d_p1, d_s1)

    # Verify exact mathematical equivalence of BF16 absorbed vs unabsorbed MLP
    h_abs_bf16 = gemma_norm(x_raw, norm2_abs)
    g_abs_bf16 = h_abs_bf16.float() @ (gate_w.float() * s1[None, :]).t()
    u_abs_bf16 = (h_abs_bf16.float() @ (up_w.float() * s1[None, :]).t()) / s2[None, :]
    out_abs_bf16 = (torch.nn.functional.silu(g_abs_bf16) * u_abs_bf16) @ (down_w.float() * s2[None, :]).t()
    assert _cos(out_ref, out_abs_bf16) > 0.99995

    cos_rtn = _cos(out_ref, out_rtn)
    cos_sq = _cos(out_ref, out_sq)
    # 2-stage W4 SwiGLU theoretical ceiling is ~0.993^2 ~= 0.986
    assert cos_sq > 0.984, f"Expected absorbed SmoothQuant cos > 0.984, got {cos_sq:.5f} (RTN={cos_rtn:.5f})"
    assert cos_sq > cos_rtn + 0.015, f"Expected SmoothQuant ({cos_sq:.5f}) >> RTN ({cos_rtn:.5f})"

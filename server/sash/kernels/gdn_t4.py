"""Fused GDN T=4 recurrence, conv1d, and gated RMSNorm kernels."""
import torch
import triton
import triton.language as tl

@triton.jit
def _gdn_t4_kernel(
    A_log, a, b, dt_bias,
    q, k, v, o,
    h0, ht0, ht1, ht2,
    scale,
    stride_qkv_tok, stride_ab_tok,
    H: tl.constexpr, HV: tl.constexpr,
    K_: tl.constexpr, V: tl.constexpr,
    BK: tl.constexpr, BV: tl.constexpr,
):
    i_v, i_nh = tl.program_id(0), tl.program_id(1)
    i_hv = i_nh % HV
    i_h  = i_hv // (HV // H)      # 2:1 value:key head mapping, as in § 3a

    o_k = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    mask_k = o_k < K_
    mask_v = o_v < V
    mask_h = mask_k[:, None] & mask_v[None, :]

    p_q = q + i_h * K_ + o_k
    p_k = k + i_h * K_ + o_k
    p_v = v + i_hv * V + o_v
    p_a = a + i_hv
    p_b = b + i_hv
    p_o = o + i_hv * V + o_v

    b_A_log = tl.load(A_log + i_hv).to(tl.float32)
    b_dt    = tl.load(dt_bias + i_hv).to(tl.float32)

    # The state tile stays in registers for all four timesteps.  This is the
    # whole point: the T=2 version reloads it for the second pass.
    st_off = i_hv * K_ * V + o_k[:, None] * V + o_v[None, :]
    b_h = tl.load(h0 + st_off, mask=mask_h, other=0).to(tl.float32)

    for i_t in tl.static_range(4):
        b_q = tl.load(p_q, mask=mask_k, other=0).to(tl.float32)
        b_k = tl.load(p_k, mask=mask_k, other=0).to(tl.float32)
        b_v = tl.load(p_v, mask=mask_v, other=0).to(tl.float32)
        b_a = tl.load(p_a).to(tl.float32)
        b_b = tl.load(p_b).to(tl.float32)

        x   = b_a + b_dt
        sp  = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))
        b_g = -tl.exp(b_A_log) * sp
        b_beta = tl.sigmoid(b_b)

        b_q = b_q / tl.sqrt(tl.sum(b_q * b_q) + 1e-6) * scale
        b_k = b_k / tl.sqrt(tl.sum(b_k * b_k) + 1e-6)

        b_h *= tl.exp(b_g)
        b_v  = b_beta * (b_v - tl.sum(b_h * b_k[:, None], 0))
        b_h += b_k[:, None] * b_v
        b_o  = tl.sum(b_h * b_q[:, None], 0)
        tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=mask_v)

        # Snapshots after tok0/1/2 are rollback sources; after tok3 the state is
        # live and goes straight back into h0, which is what removes both
        # rec_in.copy_ calls the two-pass chain needed.
        if i_t == 0:
            tl.store(ht0 + st_off, b_h, mask=mask_h)
        elif i_t == 1:
            tl.store(ht1 + st_off, b_h, mask=mask_h)
        elif i_t == 2:
            tl.store(ht2 + st_off, b_h, mask=mask_h)
        else:
            tl.store(h0 + st_off, b_h, mask=mask_h)

        p_q += stride_qkv_tok
        p_k += stride_qkv_tok
        p_v += stride_qkv_tok
        p_o += HV * V
        p_a += stride_ab_tok
        p_b += stride_ab_tok


from sash.kernels.arch_profile import get_arch_profile


def gdn_t4(A_log, a, b, dt_bias, q, k, v, h0, scale=1.0,
           BV=None, num_warps=1, num_stages=1,
           rec0=None, rec1=None, rec2=None):
    """4-token GDN recurrence.  `h0` is updated IN PLACE to the state after tok-3.

    Returns (o [B,4,HV,V], rec0, rec1, rec2) -- the three rollback snapshots.
    When pre-allocated `rec0`/`rec1`/`rec2` buffers are supplied, writes into
    them in place so multiple mutually-exclusive CUDA graphs share one set of
    rollback buffers instead of pinning duplicate 144 MiB copies per graph.

    BV=8/num_warps=1 is the measured cold-L2 optimum on Hopper SM90 (132 SMs);
    BV=16/num_warps=1 is retained for SM120 via ArchProfile.gdn_bv.
    """
    if BV is None:
        BV = get_arch_profile(v.device).gdn_bv
    B, _, H, Kd = k.shape
    V  = v.shape[-1]
    HV = v.shape[2]
    BK = triton.next_power_of_2(Kd)
    o    = torch.empty(B, 4, HV, V, dtype=v.dtype, device=v.device)
    if rec0 is None:
        rec0 = torch.empty(1, HV, Kd, V, dtype=torch.float32, device=v.device)
    if rec1 is None:
        rec1 = torch.empty(1, HV, Kd, V, dtype=torch.float32, device=v.device)
    if rec2 is None:
        rec2 = torch.empty(1, HV, Kd, V, dtype=torch.float32, device=v.device)
    _gdn_t4_kernel[(triton.cdiv(V, BV), B * HV)](
        A_log, a, b, dt_bias, q, k, v, o,
        h0.view(HV, Kd, V), rec0.view(HV, Kd, V),
        rec1.view(HV, Kd, V), rec2.view(HV, Kd, V),
        scale,
        stride_qkv_tok=q.stride(1), stride_ab_tok=a.stride(1),
        H=H, HV=HV, K_=Kd, V=V, BK=BK, BV=BV,
        num_warps=num_warps, num_stages=num_stages,
    )
    return o, rec0, rec1, rec2


@triton.jit
def _conv_t4_kernel(
    x, state, mid0, mid1, mid2, weight, out,
    stride_x_tok, stride_s_w,
    DIM: tl.constexpr, BLOCK_D: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_d = tl.program_id(1)
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_d = offs_d < DIM

    ps = state + pid_b * DIM * 3 + offs_d
    s0 = tl.load(ps + 0 * stride_s_w, mask=mask_d).to(tl.float32)
    s1 = tl.load(ps + 1 * stride_s_w, mask=mask_d).to(tl.float32)
    s2 = tl.load(ps + 2 * stride_s_w, mask=mask_d).to(tl.float32)

    pw = weight + offs_d * 4
    w0 = tl.load(pw + 0, mask=mask_d).to(tl.float32)
    w1 = tl.load(pw + 1, mask=mask_d).to(tl.float32)
    w2 = tl.load(pw + 2, mask=mask_d).to(tl.float32)
    w3 = tl.load(pw + 3, mask=mask_d).to(tl.float32)

    px = x + pid_b * 4 * stride_x_tok + offs_d
    x0 = tl.load(px + 0 * stride_x_tok, mask=mask_d).to(tl.float32)
    x1 = tl.load(px + 1 * stride_x_tok, mask=mask_d).to(tl.float32)
    x2 = tl.load(px + 2 * stride_x_tok, mask=mask_d).to(tl.float32)
    x3 = tl.load(px + 3 * stride_x_tok, mask=mask_d).to(tl.float32)

    # width-4 depthwise causal conv, unrolled over the 4 tokens
    y0 = w0*s0 + w1*s1 + w2*s2 + w3*x0
    y1 = w0*s1 + w1*s2 + w2*x0 + w3*x1
    y2 = w0*s2 + w1*x0 + w2*x1 + w3*x2
    y3 = w0*x0 + w1*x1 + w2*x2 + w3*x3
    y0 = y0 * tl.sigmoid(y0)
    y1 = y1 * tl.sigmoid(y1)
    y2 = y2 * tl.sigmoid(y2)
    y3 = y3 * tl.sigmoid(y3)

    # rollback snapshots after tok0/1/2, then the live state after tok3
    pm0 = mid0 + pid_b * DIM * 3 + offs_d
    tl.store(pm0 + 0 * stride_s_w, s1.to(tl.bfloat16), mask=mask_d)
    tl.store(pm0 + 1 * stride_s_w, s2.to(tl.bfloat16), mask=mask_d)
    tl.store(pm0 + 2 * stride_s_w, x0.to(tl.bfloat16), mask=mask_d)
    pm1 = mid1 + pid_b * DIM * 3 + offs_d
    tl.store(pm1 + 0 * stride_s_w, s2.to(tl.bfloat16), mask=mask_d)
    tl.store(pm1 + 1 * stride_s_w, x0.to(tl.bfloat16), mask=mask_d)
    tl.store(pm1 + 2 * stride_s_w, x1.to(tl.bfloat16), mask=mask_d)
    pm2 = mid2 + pid_b * DIM * 3 + offs_d
    tl.store(pm2 + 0 * stride_s_w, x0.to(tl.bfloat16), mask=mask_d)
    tl.store(pm2 + 1 * stride_s_w, x1.to(tl.bfloat16), mask=mask_d)
    tl.store(pm2 + 2 * stride_s_w, x2.to(tl.bfloat16), mask=mask_d)
    tl.store(ps + 0 * stride_s_w, x1.to(tl.bfloat16), mask=mask_d)
    tl.store(ps + 1 * stride_s_w, x2.to(tl.bfloat16), mask=mask_d)
    tl.store(ps + 2 * stride_s_w, x3.to(tl.bfloat16), mask=mask_d)

    po = out + pid_b * 4 * DIM + offs_d
    tl.store(po + 0 * DIM, y0.to(tl.bfloat16), mask=mask_d)
    tl.store(po + 1 * DIM, y1.to(tl.bfloat16), mask=mask_d)
    tl.store(po + 2 * DIM, y2.to(tl.bfloat16), mask=mask_d)
    tl.store(po + 3 * DIM, y3.to(tl.bfloat16), mask=mask_d)


def causal_conv1d_t4(x, state, mid0, mid1, mid2, weight, BLOCK_D=256, num_warps=4):
    """T=4 depthwise causal conv1d (width=4) writing all three rollback states.

    All three rollback states are written by the kernel from registers, so no
    host-side copy of the live state is needed between tokens.

    x:     [B, 4, DIM] bf16 (token dim may be non-contiguous)
    state: [B, DIM, 3] bf16, updated in place to the state after tok-3
    mid0/1/2: [B, DIM, 3] bf16, states after tok-0 / tok-1 / tok-2
    """
    B, _, DIM = x.shape
    BD = min(BLOCK_D, triton.next_power_of_2(DIM))
    out = torch.empty(B, 4, DIM, dtype=x.dtype, device=x.device)
    _conv_t4_kernel[(B, triton.cdiv(DIM, BD))](
        x=x, state=state, mid0=mid0, mid1=mid1, mid2=mid2,
        weight=weight, out=out,
        stride_x_tok=x.stride(1), stride_s_w=state.stride(2),
        DIM=DIM, BLOCK_D=BD, num_warps=num_warps,
    )
    return out


@triton.jit
def _rms_gated_t4_kernel(
    O_ptr, Z_ptr, W_ptr, Out_ptr,
    stride_z_tok, stride_o_tok,
    H: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr, EPS: tl.constexpr,
):
    tok = tl.program_id(0)
    h   = tl.program_id(1)
    o_ptr = O_ptr + tok * stride_o_tok + h * D
    z_ptr = Z_ptr + tok * stride_z_tok + h * D
    out_p = Out_ptr + tok * H * D + h * D

    cols = tl.arange(0, BLOCK)
    mask = cols < D
    x = tl.load(o_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    rms_inv = tl.rsqrt(tl.sum(x * x) / D + EPS)
    w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    z = tl.load(z_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    normed = (x * rms_inv).to(tl.bfloat16) * w.to(tl.bfloat16)
    silu_z = (z / (1.0 + tl.exp(-z))).to(tl.bfloat16)
    tl.store(out_p + cols, (normed * silu_z).to(tl.bfloat16), mask=mask)


def fused_rms_norm_gated_t4(o, z, w, eps=1e-6):
    """Per-head RMSNorm * silu(z) over all 4 tokens at once.

    The grid is (4, H), so the token dim is a grid axis and the output lands
    contiguous with no concatenation.

    o: [B, 4, H, D] bf16 contiguous ; z: [1, 4, H*D] bf16 ; -> [4, H*D] bf16
    """
    H, D = o.shape[-2], o.shape[-1]
    out = torch.empty(4, H * D, dtype=torch.bfloat16, device=w.device)
    BLOCK = triton.next_power_of_2(D)
    _rms_gated_t4_kernel[(4, H)](
        o, z, w, out,
        stride_z_tok=z.stride(-2), stride_o_tok=H * D,
        H=H, D=D, BLOCK=BLOCK, EPS=eps,
        num_warps=max(1, min(16, BLOCK // 64)),
    )
    return out


# ══════════════════════════════════════════════════════════════════════════════
# § 3b  fused_qk_norm_rope
# ══════════════════════════════════════════════════════════════════════════════

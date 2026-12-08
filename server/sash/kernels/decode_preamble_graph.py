"""Capture the CPU-independent speculative decode graph without changing token policy.

When `ArchProfile.unified_decode_graph` is enabled (default True on Hopper SM90,
env-overridable via `UNIFIED_DECODE_GRAPH` on SM120), captures a unified
device-driven full-step CUDA graph (MTP d1/d2 proposals -> T=4 main model ->
exact sampler -> device-side KV/MTP/GDN conditional rollback -> next-step d0 MTP
proposal -> packed int32 metadata), eliminating the mid-step host synchronization
bubble and ~18 eager kernel launches per decode step.
"""
import torch
import triton
import triton.language as tl
from sash.kernels.arch_profile import get_arch_profile
from sash.kernels.phase_temperature import scale_target, commit_verified_phase


def is_unified_decode_graph_enabled(device) -> bool:
    return get_arch_profile(device).unified_decode_graph


@triton.jit(
    do_not_specialize=("rope_idx", "ring_len"),
    do_not_specialize_on_alignment=("Confirm_ptr", "Draft_ptr"),
)
def _step_setup_kernel(
    RopeCos_ptr, RopeSin_ptr, Cos_out, Sin_out,
    Confirm_ptr, Draft_ptr, Tok_ptr, D0_ptr,
    rope_idx, ring_len,
    ROT_HALF: tl.constexpr,
    CONFIRM_I32: tl.constexpr,
    DRAFT_I32: tl.constexpr,
):
    """Single-launch pre-step input setup: copies 4 RoPE rows + confirm_id + draft_id."""
    cols = tl.arange(0, ROT_HALF)
    for t in tl.static_range(4):
        src_row = (rope_idx + t) % ring_len
        c = tl.load(RopeCos_ptr + src_row * ROT_HALF + cols)
        s = tl.load(RopeSin_ptr + src_row * ROT_HALF + cols)
        tl.store(Cos_out + t * ROT_HALF + cols, c)
        tl.store(Sin_out + t * ROT_HALF + cols, s)
    c_val = tl.load(Confirm_ptr).to(tl.int64)
    d_val = tl.load(Draft_ptr).to(tl.int64)
    tl.store(Tok_ptr, c_val)
    tl.store(D0_ptr, d_val)


def unified_step_setup(ex, rope_pos: int, confirm_id: torch.Tensor, draft_id: torch.Tensor):
    ring_len = ex.rope_cos.shape[0]
    rot_half = ex.rope_cos.shape[1]
    rope_idx = rope_pos % ring_len
    _step_setup_kernel[(1,)](
        ex.rope_cos, ex.rope_sin, ex.cos, ex.sin,
        confirm_id, draft_id, ex.tok, ex.spec_d0,
        rope_idx, ring_len,
        ROT_HALF=rot_half,
        CONFIRM_I32=(confirm_id.dtype == torch.int32),
        DRAFT_I32=(draft_id.dtype == torch.int32),
        num_warps=4,
    )


@triton.jit
def _post_verify_transition_kernel(
    Accepts_ptr, Sampled_ptr, Drafts_ptr, InvalidCommit_ptr, MetaOut_ptr,
    KvSeq_ptr, MtpSeq_ptr,
    Hidden_ptr, MtpHiddenOut_ptr,
    Cos_ptr, Sin_ptr, MtpCosOut_ptr, MtpSinOut_ptr,
    MtpTokOut_ptr,
    PhaseSrc_ptr, PhaseDst_ptr,
    GramSrc_ptr, GramDst_ptr,
    MAX_ACC: tl.constexpr,
    CHAIN_ENTRIES: tl.constexpr,
    MTP_ROLLBACK: tl.constexpr,
    HAS_GRAMMAR: tl.constexpr,
    MTP_PHASE_AWARE: tl.constexpr,
    MTP_GRAMMAR: tl.constexpr,
    HIDDEN: tl.constexpr,
    ROT_HALF: tl.constexpr,
):
    """In-graph post-verify state update, metadata packing, and next-d0 MTP input selection."""
    a0 = tl.load(Accepts_ptr + 0)
    a1 = tl.load(Accepts_ptr + 1)
    a2 = tl.load(Accepts_ptr + 2)
    ok0 = a0 != 0
    ok1 = a1 != 0
    ok2 = (a2 != 0) & (MAX_ACC == 3)
    k = tl.where(ok0, tl.where(ok1, tl.where(ok2, 3, 2), 1), 0)

    # Adjust KV and MTP cursors in-place for rejected tail slots.
    kv_cur = tl.load(KvSeq_ptr)
    tl.store(KvSeq_ptr, kv_cur - (3 - k))
    if MTP_ROLLBACK:
        drop_mtp = tl.maximum(CHAIN_ENTRIES - k, 0)
        mtp_cur = tl.load(MtpSeq_ptr)
        tl.store(MtpSeq_ptr, mtp_cur - drop_mtp)

    # Pack compact int32[11] metadata for single pinned D2H copy at end of step.
    tl.store(MetaOut_ptr + 0, a0)
    tl.store(MetaOut_ptr + 1, a1)
    tl.store(MetaOut_ptr + 2, a2)
    s0 = tl.load(Sampled_ptr + 0)
    s1 = tl.load(Sampled_ptr + 1)
    s2 = tl.load(Sampled_ptr + 2)
    s3 = tl.load(Sampled_ptr + 3)
    tl.store(MetaOut_ptr + 3, s0)
    tl.store(MetaOut_ptr + 4, s1)
    tl.store(MetaOut_ptr + 5, s2)
    tl.store(MetaOut_ptr + 6, s3)
    tl.store(MetaOut_ptr + 7, tl.load(Drafts_ptr + 0).to(tl.int32))
    tl.store(MetaOut_ptr + 8, tl.load(Drafts_ptr + 1).to(tl.int32))
    tl.store(MetaOut_ptr + 9, tl.load(Drafts_ptr + 2).to(tl.int32))
    if HAS_GRAMMAR:
        inv = tl.load(InvalidCommit_ptr).to(tl.int32)
    else:
        inv = 0
    tl.store(MetaOut_ptr + 10, inv)

    # Select winning slot k token, hidden, RoPE, phase, and grammar state for next d0 MTP.
    next_tok = tl.where(k == 0, s0, tl.where(k == 1, s1, tl.where(k == 2, s2, s3)))
    tl.store(MtpTokOut_ptr, next_tok.to(tl.int64))

    h_cols = tl.arange(0, HIDDEN)
    h_val = tl.load(Hidden_ptr + k * HIDDEN + h_cols)
    tl.store(MtpHiddenOut_ptr + h_cols, h_val)

    r_cols = tl.arange(0, ROT_HALF)
    tl.store(MtpCosOut_ptr + r_cols, tl.load(Cos_ptr + k * ROT_HALF + r_cols))
    tl.store(MtpSinOut_ptr + r_cols, tl.load(Sin_ptr + k * ROT_HALF + r_cols))

    if MTP_PHASE_AWARE:
        tl.store(PhaseDst_ptr, tl.load(PhaseSrc_ptr))
    if MTP_GRAMMAR:
        tl.store(GramDst_ptr, tl.load(GramSrc_ptr))


@triton.jit
def _conditional_gdn_rollback_layer_kernel(
    Accepts_ptr,
    RecIn_ptr, Rec0_ptr, Rec1_ptr, Rec2_ptr,
    Conv_ptr, Mid0_ptr, Mid1_ptr, Mid2_ptr,
    MAX_ACC: tl.constexpr,
    REC_NUMEL: tl.constexpr,
    CONV_NUMEL: tl.constexpr,
    REC_PER_CTA: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """In-graph conditional GDN rec+conv rollback for one layer (zero traffic when k==3)."""
    a0 = tl.load(Accepts_ptr + 0) != 0
    a1 = tl.load(Accepts_ptr + 1) != 0
    a2 = (tl.load(Accepts_ptr + 2) != 0) & (MAX_ACC == 3)
    k = tl.where(a0, tl.where(a1, tl.where(a2, 3, 2), 1), 0)
    if k == 3:
        return

    pid = tl.program_id(0)
    base = pid * REC_PER_CTA
    for off in tl.static_range(0, REC_PER_CTA, BLOCK):
        idx = base + off + tl.arange(0, BLOCK)
        m = idx < REC_NUMEL
        if k == 0:
            v = tl.load(Rec0_ptr + idx, mask=m)
        elif k == 1:
            v = tl.load(Rec1_ptr + idx, mask=m)
        else:
            v = tl.load(Rec2_ptr + idx, mask=m)
        tl.store(RecIn_ptr + idx, v, mask=m)

    c_start = pid * BLOCK
    if c_start < CONV_NUMEL:
        c_idx = c_start + tl.arange(0, BLOCK)
        cm = c_idx < CONV_NUMEL
        if k == 0:
            cv = tl.load(Mid0_ptr + c_idx, mask=cm)
        elif k == 1:
            cv = tl.load(Mid1_ptr + c_idx, mask=cm)
        else:
            cv = tl.load(Mid2_ptr + c_idx, mask=cm)
        tl.store(Conv_ptr + c_idx, cv, mask=cm)


def _emit_post_verify_and_d0(ex, drafts, accepts, sampled, max_acc: int, chain_entries: int):
    """Run in-graph post-verify rollback + metadata pack + next-step d0 MTP proposal."""
    from sash.engine import _draft_sample, _mtp_forward, MTP_PHASE_AWARE, MTP_ROLLBACK

    has_grammar = ex.action_grammar is not None
    mtp_grammar = bool(getattr(ex, "mtp_action_grammar", False))
    dummy_i8 = ex._dummy_i8
    dummy_i32 = ex._dummy_i32

    inv_ptr = ex.action_grammar.invalid_commit.view(torch.int8) if has_grammar else dummy_i8
    phase_src = ex.temperature_phase.view(torch.int8) if MTP_PHASE_AWARE else dummy_i8
    phase_dst = ex.mtp_phase_in.view(torch.int8) if MTP_PHASE_AWARE else dummy_i8
    gram_src = ex.action_grammar.state if mtp_grammar else dummy_i32
    gram_dst = ex.mtp_grammar_in if mtp_grammar else dummy_i32

    _post_verify_transition_kernel[(1,)](
        accepts, sampled, drafts, inv_ptr, ex._step_meta_dev,
        ex.kv_seq, ex.mtp_seq,
        ex.hidden, ex.mtp_hidden_in,
        ex.cos, ex.sin, ex.mtp_cos, ex.mtp_sin,
        ex.mtp_tok_in,
        phase_src, phase_dst,
        gram_src, gram_dst,
        MAX_ACC=max_acc,
        CHAIN_ENTRIES=chain_entries,
        MTP_ROLLBACK=bool(MTP_ROLLBACK),
        HAS_GRAMMAR=has_grammar,
        MTP_PHASE_AWARE=bool(MTP_PHASE_AWARE),
        MTP_GRAMMAR=mtp_grammar,
        HIDDEN=ex.hidden.shape[-1],
        ROT_HALF=ex.cos.shape[-1],
        num_warps=8,
    )

    # Conditional GDN state rollback across all 24 linear-attention layers (0 traffic when k==3).
    for d in ex.dn.values():
        conv, rec_in, rec0, rec1, rec2, _, mid0, mid1, mid2 = d
        rec_numel = rec_in.numel()
        conv_numel = conv.numel()
        n_ctas = 32
        rec_per_cta = (rec_numel + n_ctas - 1) // n_ctas
        _conditional_gdn_rollback_layer_kernel[(n_ctas,)](
            accepts,
            rec_in, rec0, rec1, rec2,
            conv, mid0, mid1, mid2,
            MAX_ACC=max_acc,
            REC_NUMEL=rec_numel,
            CONV_NUMEL=conv_numel,
            REC_PER_CTA=rec_per_cta,
            BLOCK=4096,
            num_warps=8,
        )

    # Run next step's d0 MTP hop immediately in-graph (phase & grammar already committed above).
    tp_ctx = getattr(ex, "tp_ctx", None)
    mtp_h_out, mtp_logits = _mtp_forward(
        ex.mtp_hidden_in, ex.mtp_tok_in, ex, ex.mtp_cos, ex.mtp_sin)
    ex.mtp_h_out_.copy_(mtp_h_out)
    if tp_ctx is None or tp_ctx.rank == 0:
        ex.mtp_logits_out.copy_(mtp_logits)
        ex.spec_q0.copy_(mtp_logits)
        ex.draft_id.copy_(_draft_sample(mtp_logits[0, 0].float(), ex.w))
    if tp_ctx is not None:
        tp_ctx.bcast_i64(ex.draft_id)


def install(ex):
    # Startup only: capturing over an active session would discard recurrent state.
    assert ex.kv_seq.item() == 0 and not hasattr(ex, "spec_preamble_graph")
    from sash.engine import (
        _draft_sample, _embed, _mtp_forward, decode_trunk_forward,
        MTP_PHASE_AWARE, _target_head,
    )
    import torch.nn.functional as F
    from sash.kernels.spec_sampler_exact_parallel import spec_sample_t4

    from sash.diagnostics import spec_diag

    use_unified = is_unified_decode_graph_enabled(ex.tok.device)
    if getattr(ex, "tp_ctx", None) is not None and not use_unified:
        raise RuntimeError("TP_SIZE=2 requires UNIFIED_DECODE_GRAPH=1")
    if use_unified:
        # Validate contiguous underlying storage layout of conv & rec snapshots once at startup.
        for d in ex.dn.values():
            conv, rec_in, _, _, _, _, mid0, mid1, mid2 = d
            assert rec_in.is_contiguous() and rec_in.storage_offset() == 0
            assert (conv.storage_offset() == 0
                    and conv.untyped_storage().nbytes() == conv.numel() * conv.element_size())
            for mid in (mid0, mid1, mid2):
                assert mid.stride() == conv.stride() and mid.storage_offset() == 0
        ex._step_meta_dev = torch.zeros(11, dtype=torch.int32, device=ex.tok.device)
        ex._step_meta_pin = torch.zeros(11, dtype=torch.int32, pin_memory=True)
        ex._step_meta_event = torch.cuda.Event()
        ex._dummy_i8 = torch.zeros(1, dtype=torch.int8, device=ex.tok.device)
        ex._dummy_i32 = torch.zeros(1, dtype=torch.int32, device=ex.tok.device)
    ex._use_unified_step_graph = use_unified

    # Graph setup must not change live buffers or the histories saved by the
    # benchmark. Preserve graph input/output tensors before warmup.
    saved = [(v, v.clone()) for v in vars(ex).values() if isinstance(v, torch.Tensor)]
    rng = torch.cuda.get_rng_state()
    dev = ex.tok.device
    k = ex.mtp_logits_out.shape[-1]
    if not hasattr(ex, "spec_q0") or ex.spec_q0 is None:
        ex.spec_q0 = torch.zeros((1, 1, k), dtype=ex.mtp_logits_out.dtype, device=dev)
    ex.spec_d0 = torch.zeros((1, 1), dtype=torch.long, device=dev)

    tp_ctx = getattr(ex, "tp_ctx", None)
    is_rank1 = tp_ctx is not None and tp_ctx.rank == 1

    def _run_main_and_constrain(d1, d2):
        ex.tok[:, 1:2].copy_(ex.spec_d0)
        ex.tok[:, 2:3].copy_(d1)
        ex.tok[:, 3:4].copy_(d2)
        x = _embed(ex.w, ex.tok)
        hidden = decode_trunk_forward(x, ex.w, ex, ex.cos, ex.sin)
        logits = _target_head(hidden, ex)
        ex.hidden.copy_(hidden)
        ex.kv_seq += 4
        if is_rank1:
            return None, None, None
        ex.out_logits.copy_(logits)
        target_logits = ex.out_logits[0, :4].float()
        if hasattr(ex, "mask_action_only_logits"):
            target_logits = ex.mask_action_only_logits(target_logits)
        grammar_states = None
        if ex.action_grammar is not None:
            target_logits, grammar_states = ex.action_grammar.constrain(target_logits, ex.tok)
        p, phases = scale_target(
            target_logits, ex.tok, ex.temperature_phase,
            ex.reasoning_temperature, ex.action_temperature,
            ex.reasoning_top_p, getattr(ex, "action_top_p", 1.0),
            preserve_zero_mass=ex.action_grammar is not None,
            action_token_ids=(
                getattr(ex.action_grammar, "non_thought_ids", None)
                if ex.action_grammar is not None else None
            ),
        )
        if hasattr(ex, "mask_action_only_logits"):
            p = ex.mask_action_only_logits(p)
        return p, phases, grammar_states

    def _pack_q(qs):
        if ex.q_dense is not None:
            ex.q_dense[:, ex.w.draft_ids] = torch.stack(qs)
            return ex.q_dense
        return torch.stack(qs)

    def _sync_verify_consensus(accepts, sampled, drafts):
        if tp_ctx is None:
            return
        has_gram = ex.action_grammar is not None
        g_state = ex.action_grammar.state if has_gram else ex._dummy_i32
        g_inv = ex.action_grammar.invalid_commit if has_gram else ex._dummy_i8.view(torch.bool)
        tp_ctx.sync_consensus(
            accepts, sampled, drafts, ex.temperature_phase, g_state, g_inv, has_gram
        )

    def preamble():
        q0 = ex.spec_q0[0, 0].float() if not is_rank1 else None
        ex.mtp_hidden_in.copy_(ex.mtp_h_out_)
        ex.mtp_tok_in.copy_(ex.spec_d0)
        if MTP_PHASE_AWARE:
            ex.mtp_phase_in.copy_(ex.mtp_phase_out)
        if getattr(ex, 'mtp_action_grammar', False):
            ex.mtp_grammar_in.copy_(ex.mtp_grammar_out)
        ex.mtp_cos.copy_(ex.cos[:1])
        ex.mtp_sin.copy_(ex.sin[:1])
        h1, logits1 = _mtp_forward(ex.mtp_hidden_in, ex.mtp_tok_in, ex, ex.mtp_cos, ex.mtp_sin)
        if not is_rank1:
            q1 = logits1[0, 0].float()
            d1 = _draft_sample(q1, ex.w)
        else:
            q1 = None
            d1 = torch.zeros((1, 1), dtype=torch.long, device=dev)
        if tp_ctx is not None:
            tp_ctx.bcast_i64(d1)

        ex.mtp_hidden_in.copy_(h1)
        ex.mtp_tok_in.copy_(d1)
        if MTP_PHASE_AWARE:
            ex.mtp_phase_in.copy_(ex.mtp_phase_out)
        if getattr(ex, 'mtp_action_grammar', False):
            ex.mtp_grammar_in.copy_(ex.mtp_grammar_out)
        ex.mtp_cos.copy_(ex.cos[1:2])
        ex.mtp_sin.copy_(ex.sin[1:2])
        h2, logits2 = _mtp_forward(ex.mtp_hidden_in, ex.mtp_tok_in, ex, ex.mtp_cos, ex.mtp_sin)
        ex.mtp_h_out_.copy_(h2)
        if not is_rank1:
            ex.mtp_logits_out.copy_(logits2)
            q2 = logits2[0, 0].float()
            d2 = _draft_sample(q2, ex.w)
        else:
            q2 = None
            d2 = torch.zeros((1, 1), dtype=torch.long, device=dev)
        if tp_ctx is not None:
            tp_ctx.bcast_i64(d2)

        p, phases, grammar_states = _run_main_and_constrain(d1, d2)
        drafts = torch.cat([ex.spec_d0, d1, d2]).view(3)
        if not is_rank1:
            q = _pack_q([q0, q1, q2])
            acc_rand = torch.rand(3, device=dev).log_()
            accepts, sampled = spec_sample_t4(
                p, q, drafts, acc_rand, seed=ex.spec_seed, counter=ex.spec_counter)
            commit_verified_phase(ex.temperature_phase, phases, accepts)
            if ex.action_grammar is not None:
                ex.action_grammar.commit(grammar_states, accepts)
        else:
            q = None
            accepts = torch.zeros(3, dtype=torch.int32, device=dev)
            sampled = torch.zeros(4, dtype=torch.int32, device=dev)
        _sync_verify_consensus(accepts, sampled, drafts)
        if use_unified:
            _emit_post_verify_and_d0(ex, drafts, accepts, sampled, max_acc=3, chain_entries=2)
        return d1, d2, drafts, accepts, sampled, p, q

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    ex._record_dn_snaps = True
    with torch.cuda.stream(stream):
        for _ in range(3):
            warm_outputs = preamble()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    # Pre-allocate persistent outputs outside the shared CUDA graph pool so
    # r3, r2, g1, g2, and ViT graphs can share one private pool safely.
    ex.spec_d1 = torch.empty_like(warm_outputs[0])
    ex.spec_d2 = torch.empty_like(warm_outputs[1])
    ex.spec_draft_ids = torch.empty_like(warm_outputs[2])
    ex.spec_accepts = torch.empty_like(warm_outputs[3])
    ex.spec_sampled = torch.empty_like(warm_outputs[4])
    if spec_diag.ENABLED and not is_rank1 and warm_outputs[5] is not None:
        ex.spec_p = torch.empty_like(warm_outputs[5])
        ex.spec_q = torch.empty_like(warm_outputs[6])
    else:
        ex.spec_p = None
        ex.spec_q = None
    del warm_outputs
    graph_pool = getattr(ex, "_graph_pool", None)
    graph = torch.cuda.CUDAGraph()
    ex.capturing = True
    with torch.cuda.graph(graph, pool=graph_pool):
        d1_o, d2_o, drafts_o, accepts_o, sampled_o, p_o, q_o = preamble()
        ex.spec_d1.copy_(d1_o)
        ex.spec_d2.copy_(d2_o)
        ex.spec_draft_ids.copy_(drafts_o)
        ex.spec_accepts.copy_(accepts_o)
        ex.spec_sampled.copy_(sampled_o)
        if ex.spec_p is not None and p_o is not None:
            ex.spec_p.copy_(p_o)
            ex.spec_q.copy_(q_o)
    ex.capturing = False
    dn = list(ex.dn.values())
    ex._rec0_list = [d[2] for d in dn]
    ex._rec1_list = [d[3] for d in dn]
    ex._rec2_list = [d[4] for d in dn]
    ex._rec3_list = [d[5] for d in dn]
    ex._rec_srcs = [ex._rec0_list, ex._rec1_list, ex._rec2_list]
    ex._rec_srcs_r3 = ex._rec_srcs
    ex.spec_preamble_graph = graph

    ex.spec_preamble_graph_r2 = None
    ex._rec_srcs_r2 = None
    if getattr(ex, "mtp_reasoning_hops", 3) == 2:
        def preamble_r2():
            q0 = ex.spec_q0[0, 0].float() if not is_rank1 else None
            ex.mtp_hidden_in.copy_(ex.mtp_h_out_)
            ex.mtp_tok_in.copy_(ex.spec_d0)
            if MTP_PHASE_AWARE:
                ex.mtp_phase_in.copy_(ex.mtp_phase_out)
            if getattr(ex, 'mtp_action_grammar', False):
                ex.mtp_grammar_in.copy_(ex.mtp_grammar_out)
            ex.mtp_cos.copy_(ex.cos[:1])
            ex.mtp_sin.copy_(ex.sin[:1])
            h1, logits1 = _mtp_forward(ex.mtp_hidden_in, ex.mtp_tok_in, ex, ex.mtp_cos, ex.mtp_sin)
            ex.mtp_h_out_.copy_(h1)
            if not is_rank1:
                ex.mtp_logits_out.copy_(logits1)
                q1 = logits1[0, 0].float()
                d1 = _draft_sample(q1, ex.w)
            else:
                q1 = None
                d1 = torch.zeros((1, 1), dtype=torch.long, device=dev)
            if tp_ctx is not None:
                tp_ctx.bcast_i64(d1)

            p, phases, grammar_states = _run_main_and_constrain(d1, d1)
            drafts = torch.cat([ex.spec_d0, d1, d1]).view(3)
            if not is_rank1:
                # Only 2 drafts (d0, d1) exist: slot 3 is unused in r2, so point slot 3
                # at p[2] so spec_sample_t4's fast Triton bonus kernel draws the exact
                # bonus token for slot 2 without an extra full-vocab _gumbel_argmax.
                p[3].copy_(p[2])
                q = _pack_q([q0, q1, q1])
                acc_rand = torch.rand(3, device=dev).log_()
                accepts, sampled = spec_sample_t4(
                    p, q, drafts, acc_rand, seed=ex.spec_seed, counter=ex.spec_counter)
                accepts[2:3].zero_()
                sampled[2:3].copy_(sampled[3:4])
                commit_verified_phase(ex.temperature_phase, phases, accepts)
                if ex.action_grammar is not None:
                    ex.action_grammar.commit(grammar_states, accepts)
            else:
                q = None
                accepts = torch.zeros(3, dtype=torch.int32, device=dev)
                sampled = torch.zeros(4, dtype=torch.int32, device=dev)
            _sync_verify_consensus(accepts, sampled, drafts)
            ex.spec_d1.copy_(d1)
            ex.spec_d2.copy_(d1)
            ex.spec_draft_ids.copy_(drafts)
            ex.spec_accepts.copy_(accepts)
            ex.spec_sampled.copy_(sampled)
            if spec_diag.ENABLED and not is_rank1:
                ex.spec_p.copy_(p)
                ex.spec_q.copy_(q)
            if use_unified:
                _emit_post_verify_and_d0(
                    ex, ex.spec_draft_ids, ex.spec_accepts, ex.spec_sampled,
                    max_acc=2, chain_entries=1,
                )

        ex._reset_local() if hasattr(ex, "_reset_local") else ex.reset()
        ex.temperature_phase.zero_()
        with torch.cuda.stream(stream):
            for _ in range(3):
                preamble_r2()
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        graph_r2 = torch.cuda.CUDAGraph()
        ex.capturing = True
        with torch.cuda.graph(graph_r2, pool=graph_pool):
            preamble_r2()
        ex.capturing = False
        dn_r2 = list(ex.dn.values())
        ex._rec_srcs_r2 = [[d[2] for d in dn_r2], [d[3] for d in dn_r2], [d[4] for d in dn_r2]]
        ex.spec_preamble_graph_r2 = graph_r2

    ex._record_dn_snaps = False
    ex._reset_local() if hasattr(ex, "_reset_local") else ex.reset()
    for live, value in saved:
        live.copy_(value)
    torch.cuda.set_rng_state(rng)
    if ex.action_grammar is not None:
        ex.action_grammar.reset()
    torch.cuda.synchronize()
    tag = "unified full-step (MTP + main + sampler + rollback + d0)" if use_unified else "MTP chain + main model + exact sampler"
    print(f'[Decode graph] captured {tag}', flush=True)

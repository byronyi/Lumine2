"""
OpenAI-compatible /v1/chat/completions server for Qwen3.5.

Designed for 1:1 game-instance mapping: one server process per game.
State is maintained across requests; each new call only prefills the
delta (new user message) rather than re-prefilling the full history.

When the client's sliding-window evicts the oldest turn, the server
matches by calling evict_oldest_turn() on the GQA KV cache.

Endpoints:
  POST /v1/chat/completions   — OpenAI-compatible inference
  POST /reset                 — clear all state (new game / new episode)
  GET  /health                — liveness check + full state snapshot

Logging:
  Structured JSON-lines written to --log-file (default: server.jsonl).
  Every request, eviction, reset, overflow, and error is a separate record.
  Human-readable summary also printed to stdout.

Usage:
  MODEL_PATH=... python -m sash.server [--host 0.0.0.0] [--port 8000] [--log-file server.jsonl]
"""

from sash import config
config.apply_defaults()

import argparse
import asyncio
import base64
import math
import concurrent.futures
import copy
import ctypes
import io
import json
import logging
import os
import sys
import threading
import time
import traceback
import uuid

from sash.protocol.reasoning_history import ReasoningHistory, check_thought_format
from sash.protocol.action_validation import validate_action_reply
from sash.protocol.action_only import (
    PROTOCOL_VERSION as ACTION_ONLY_PROTOCOL_VERSION,
    FORBIDDEN_MARKERS,
    ActionOnlyViolation,
    parse_action_only,
    validate_clean_history,
    validated_decoder_policy,
)
from sash import special_tokens
from sash.special_tokens import (
    ACTION_START_ID,
    IMAGE_PAD_ID,
    IM_END_ID,
    NEWLINE_ID,
    STOP_IDS,
    THOUGHT_END_ID,
    THOUGHT_START_ID,
)

import numpy as np
import torch
from PIL import Image
try:
    from torchvision.io import decode_jpeg as _tv_decode_jpeg
except Exception:
    _tv_decode_jpeg = None
from transformers import AutoProcessor
from transformers.image_processing_utils_fast import SizeDict
from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize as _smart_resize

from sash import ENGINE, engine
from sash.engine import GraphExecutor, Req, MODEL_PATH, DEVICE, DTYPE, _gumbel_argmax
from sash.kernels import triton_jit_guard
triton_jit_guard.install_hooks()

try:
    from fastapi import FastAPI, HTTPException, Request
    from fastapi.responses import JSONResponse, StreamingResponse
    from starlette.background import BackgroundTask
    import uvicorn
except ImportError as exc:
    raise SystemExit("pip install fastapi uvicorn") from exc


# ── structured logger ─────────────────────────────────────────────────────────

class _JsonlHandler(logging.Handler):
    """Appends one JSON object per log record to a file."""
    def __init__(self, path: str):
        super().__init__()
        self._f = open(path, "a", buffering=1, encoding="utf-8")   # line-buffered

    def emit(self, record: logging.LogRecord):
        try:
            payload = record.msg if isinstance(record.msg, dict) else {"msg": record.getMessage()}
            payload.setdefault("ts", record.created)
            payload.setdefault("level", record.levelname)
            self._f.write(json.dumps(payload, default=str) + "\n")
        except Exception:
            self.handleError(record)


_log = logging.getLogger("qwen_server")
_log.setLevel(logging.DEBUG)


def _install_log_handlers(log_file: str) -> None:
    """Human-readable one-liner per event on stdout, plus the structured JSONL log."""
    stdout_handler = logging.StreamHandler(sys.stdout)
    stdout_handler.setFormatter(logging.Formatter("[%(asctime)s] %(message)s", datefmt="%H:%M:%S"))
    _log.addHandler(stdout_handler)
    _log.addHandler(_JsonlHandler(log_file))

def _git_commit() -> str:
    """The checkout this process is running, for the startup record.

    Every deployment records its build identifier because config fields alone do
    not pin down kernel or weight-packing changes.
    Best-effort — a deployment that is not a git checkout just records "".
    """
    try:
        import subprocess
        out = subprocess.run(["git", "-C", os.path.dirname(os.path.abspath(__file__)),
                              "describe", "--always", "--dirty"],
                             capture_output=True, text=True, timeout=5)
        return out.stdout.strip() if out.returncode == 0 else ""
    except Exception:
        return ""


_jit_emit_snap: dict | None = None


def _emit(event: dict):
    """Emit a structured event to both stdout (summary) and the JSONL log."""
    global _jit_emit_snap
    ev   = event.get("event", "?")
    extra_jit: dict = {}
    if ev in ("request", "async_context_compact"):
        extra_jit = triton_jit_guard.delta_fields(_jit_emit_snap)
        if extra_jit:
            _jit_emit_snap = triton_jit_guard.snapshot()
    msg  = _event_summary(event)
    _log.info({"event": ev, **event, **extra_jit, "_summary": msg})


def _event_summary(e: dict) -> str:
    ev = e.get("event", "?")
    if ev == "request":
        return (
            f"turn={e['turn']}  n_hist={e['n_history']}  n_cached={e['n_cached']}  "
            f"evict={e['n_evicted']}  kv={e['kv_before']}→{e['kv_after']}  "
            f"pos={e['req_pos_before']}→{e['req_pos_after']}  "
            f"prefill={e['n_prefill_tok']}tok  gen={e['n_generated']}tok  "
            f"parse={e['parse_ms']:.0f}+prep={e['prepare_ms']:.0f}+pre={e['preprocess_ms']:.0f}+"
            f"prefill={e['prefill_ms']:.0f}+decode={e['decode_ms']:.0f}+close={e['close_ms']:.0f}ms  "
            f"total={e['total_ms']:.0f}ms  img={'yes' if e['has_image'] else 'no'}"
        )
    if ev == "evict":
        return (
            f"evict_count={e['evict_count']}  "
            f"kv={e['kv_before']}→{e['kv_after']}  "
            f"cached_turns={e['cached_turns_before']}→{e['cached_turns_after']}"
        )
    if ev == "reset":
        return f"source={e['source']}  kv_before={e['kv_before']}  cached_turns={e['cached_turns']}"
    if ev == "overflow":
        return (
            f"kv_fill={e['kv_fill']}  n_new={e['n_new_tokens']}  max_len={e['max_len']}  "
            f"req_pos={e['req_pos']}  kv_fill={e['kv_fill']}"
        )
    if ev == "fallback_reset":
        return f"n_history={e['n_history']}  n_cached={e['n_cached']}  reason={e['reason']}"
    if ev == "error":
        return f"{e['exc_type']}: {e['msg']}"
    if ev == "startup":
        return f"model={e['model_path']}  max_len={e['max_len']}  device={e['device']}"
    if ev == "async_context_compact":
        return f"turn={e['turn']}  compact_ms={e['compact_ms']}  kv={e['kv_after']}"
    return str(e)


# ── model init ────────────────────────────────────────────────────────────────

# Populated by init_engine(); importing this module never loads weights, so the
# TP2 Rank-1 worker (spawned with this file as __mp_main__) and CPU tests can
# import it freely.
_weights = None
_executor: GraphExecutor | None = None
_processor = None
_ip = None                     # the checkpoint's image processor
_ps = _ms = _tps = 0           # patch, merge and temporal patch sizes
_ev: list = []                 # pre-allocated CUDA timing events, reused every request


def init_engine() -> None:
    """Load weights, build the CUDA-graph executor and warm it up (TP rank 0)."""
    global _weights, _executor, _processor, _ip, _ps, _ms, _tps, _ev
    print(f"Loading weights from {MODEL_PATH} ...", flush=True)
    _weights = engine.load_weights(MODEL_PATH)
    _executor = GraphExecutor(_weights)
    _processor = AutoProcessor.from_pretrained(MODEL_PATH)
    _ip = _processor.image_processor
    _ps, _ms, _tps = _ip.patch_size, _ip.merge_size, _ip.temporal_patch_size
    _ev = [torch.cuda.Event(enable_timing=True) for _ in range(5)]
    special_tokens.validate(_processor.tokenizer)
    if getattr(_executor, "_tp2_coord", None) is not None:
        import atexit
        atexit.register(_executor._tp2_coord.shutdown)
    print("Model ready.", flush=True)
    _warmup_and_arm_executor()


# ── session state ─────────────────────────────────────────────────────────────

class SessionState:
    def __init__(self):
        self.req              = Req()
        self.system_prefix: int       = 0
        self.system_prompt: str | None = None
        self.turn_kv_counts: list[int] = []
        # Same turns, measured in M-RoPE positions instead of KV slots.  An image turn
        # spans 840 fewer positions than tokens, and eviction's spin-back needs the
        # position span, so the two are tracked side by side.
        self.turn_rope_counts: list[int] = []
        # Same turns again, measured in MTP draft-cache entries — one first-token
        # primer plus 3 per decode step, less speculative rollback. Eviction
        # needs it to drop the evicted turn's draft entries instead of the whole
        # cache; without it the draft head re-warms from empty every turn and
        # acceptance falls 0.57 -> 0.41.  See GraphExecutor.evict_oldest_mtp.
        self.turn_mtp_counts: list[int] = []
        self.history: list[dict]       = []   # flat [user, asst, user, asst, …] message dicts
        self.reasoning_context: ReasoningHistory | None = None
        self.reasoning_boundary: str | None = None
        # Counts distinct new-thought boundaries in this session. Cache-only
        # rebuilds preserve it; full session resets restart the refresh cadence.
        self.reasoning_new_thoughts: int = 0
        # Leading cached turns that form the protected reasoning prefix; the
        # clean GDN checkpoint is taken right after them.
        self.reasoning_prefix_turns: int = 0
        # (user, reply, cached_vision) of a new thought awaiting compaction into
        # the reasoning prefix by _compact_reasoning.
        self.pending_reasoning_turn: tuple | None = None
        self.pending_compact_fn = None
        self.last_compact_error: dict | None = None
        self.context_initialized: bool = False
        self.total_turns: int          = 0   # monotonic, never reset
        self.episode_turns: int        = 0   # resets with state — turn within current episode
        self.steps_since_thinking: int = 0   # completed action-only turns since last thought turn
        self.last_request_ts: float   = 0.0  # wall time of last completed request
        # The <|im_end|>\n that terminates the last assistant turn is not written to KV
        # when that turn finishes — it rides along on the next turn's prefill, which is
        # a whole main-model forward pass cheaper.  See GraphExecutor.close_turn_ids.
        self.pending_close: bool      = False
        # The final token of the last reply, when the decode loop left it unbacked by a
        # KV row (GraphExecutor.tail_unbacked).  Rides the next prefill ahead of the
        # close, so the cache ends up holding exactly the text that was returned.
        self.pending_tail: int | None = None
        # Whether that reply's last token was already <|im_end|>, in which case the
        # carried close must not add a second one.
        self.pending_closed_by_reply: bool = False

    def reset(self):
        self.req             = Req()
        self.system_prefix   = 0
        self.system_prompt   = None
        self.turn_kv_counts  = []
        self.turn_rope_counts = []
        self.turn_mtp_counts = []
        self.history         = []
        self.reasoning_context = None
        self.reasoning_boundary = None
        self.reasoning_new_thoughts = 0
        self.reasoning_prefix_turns = 0
        self.pending_reasoning_turn = None
        self.pending_compact_fn = None
        self.last_compact_error = None
        self.context_initialized = False
        self.episode_turns   = 0
        self.steps_since_thinking = 0
        self.pending_close   = False
        self.pending_tail    = None
        self.pending_closed_by_reply = False
        # total_turns / last_request_ts intentionally NOT reset


_state          = SessionState()
_idle_secs      = 10.0     # overwritten by --idle-reset-secs at startup
_kv_window      = 32768    # overwritten by --kv-window at startup
_stateless      = False    # overwritten by --stateless at startup; reset before every request
_force_thinking_steps = -1 # <= 0 disables periodic forced thinking
_request_slot_lock = threading.Lock()  # non-blocking 409 guard for active HTTP requests/SSE streams
_inference_lock = threading.RLock()  # one GPU operation at a time (active turn or background compaction)
_tp2_health_cache: dict | None = None
_context_compact_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="ctx-compact")
_predecoded_tls = threading.local()


def _cuda_sync() -> None:
    """Synchronize CUDA only when a CUDA device is available (safe in CPU-only unit tests)."""
    cuda = getattr(torch, "cuda", None)
    if cuda is None:
        return
    is_avail = getattr(cuda, "is_available", None)
    if is_avail is None or is_avail():
        cuda.synchronize()


def _action_format_guard_enabled() -> bool:
    return config.get_bool("ACTION_FORMAT_GUARD")


def _max_decode_retries() -> int:
    return max(0, config.get_int("MAX_DECODE_RETRIES"))


def _refresh_tp2_health_cache_locked() -> dict | None:
    """Refresh cached Rank-1 TP2 health stats while _inference_lock is held."""
    global _tp2_health_cache
    ex = _executor
    tp2_coord = getattr(ex, "_tp2_coord", None)
    if tp2_coord is None:
        return None
    r1_jit = tp2_coord.get_jit_stats()
    r1_digest = tp2_coord.get_state_digest()
    r0_kv = int(ex.kv_seq.item())
    r0_phase = bool(ex.temperature_phase.item())
    r0_gstate = (
        int(ex.action_grammar.state.item())
        if getattr(ex, "action_grammar", None) is not None
        else None
    )
    r1_gdn_finite = all(
        math.isfinite(x) for x in (r1_digest.get("rec_norms", []) + r1_digest.get("conv_norms", []))
    )
    snap = {
        "r1_jit": dict(r1_jit),
        "r1_digest": dict(r1_digest),
        "rank1_post_warmup_new_specializations": int(r1_jit["post_warmup_new_specializations"]),
        "rank1_post_warmup_jit_compiles": int(r1_jit["post_warmup_jit_compiles"]),
        "rank1_kv_seq": int(r1_digest["kv_seq"]),
        "rank1_phase": bool(r1_digest["phase"]),
        "rank1_gdn_finite": bool(r1_gdn_finite),
        "tp2_consensus_ok": bool(
            int(r1_digest["kv_seq"]) == r0_kv
            and bool(r1_digest["phase"]) == r0_phase
            and r1_digest.get("grammar_state") == r0_gstate
            and r1_gdn_finite
        ),
    }
    _tp2_health_cache = snap
    return snap

_LIBC_SCHED_GETCPU = None
if sys.platform.startswith("linux"):
    try:
        _LIBC_SCHED_GETCPU = ctypes.CDLL(None).sched_getcpu
        _LIBC_SCHED_GETCPU.argtypes = []
        _LIBC_SCHED_GETCPU.restype = ctypes.c_int
    except Exception:
        _LIBC_SCHED_GETCPU = None


def _current_cpu_id() -> int | None:
    """Return calling thread's current Linux CPU core id, or None if unavailable."""
    fn = _LIBC_SCHED_GETCPU
    if fn is None:
        return None
    try:
        cpu = int(fn())
        return cpu if cpu >= 0 else None
    except Exception:
        return None


def _inherit_hot_cpu_affinity(hot_cpu: int | None) -> set[int] | None:
    """Pin calling thread to hot_cpu (intersected with allowed cpuset) to avoid schedutil cold-core ramp.

    Returns the previous affinity set when changed so callers can restore it in a finally block,
    ensuring subsequent dispatches re-evaluate the full allowed mask while sibling threads
    (such as _predecode_user_image_maybe_async) remain free to run on other NUMA-local cores.
    """
    if hot_cpu is None:
        return None
    try:
        allowed = os.sched_getaffinity(0)
        target = {hot_cpu} & allowed
        if not target or target == allowed:
            return None
        os.sched_setaffinity(0, target)
        return allowed
    except (AttributeError, OSError):
        return None


def _restore_cpu_affinity(prev_allowed: set[int] | None) -> None:
    if prev_allowed is None:
        return
    try:
        os.sched_setaffinity(0, prev_allowed)
    except (AttributeError, OSError):
        pass


def _inference_lock_contended() -> bool:
    """Return True if another thread currently holds _inference_lock (e.g., async context compaction)."""
    if _inference_lock.acquire(blocking=False):
        _inference_lock.release()
        return False
    return True


async def _predecode_user_image_maybe_async(cur_user: dict) -> dict | None:
    """Decode user image inline when uncontended; offload only when _inference_lock is held."""
    if _inference_lock_contended():
        return await asyncio.to_thread(_predecode_user_image_cpu, cur_user)
    return _predecode_user_image_cpu(cur_user)


def _async_context_compact_enabled() -> bool:
    """Run reasoning-mode cache work after the response is sent (ASYNC_CONTEXT_COMPACT, default 1)."""
    return config.get_bool("ASYNC_CONTEXT_COMPACT")


def _drain_pending_context_compact_locked() -> None:
    fn = getattr(_state, "pending_compact_fn", None)
    if fn is not None:
        _state.pending_compact_fn = None
        fn()


def _drain_pending_context_compact() -> None:
    with _inference_lock:
        _drain_pending_context_compact_locked()


def _schedule_context_compact() -> None:
    _context_compact_pool.submit(_drain_pending_context_compact)


def _warmup_and_arm_executor() -> None:
    """Warm orthogonal Triton specialization shapes, clean reset, and arm post-warmup JIT guard."""
    if config.get_bool("SKIP_ENGINE_WARMUP"):
        return
    t0 = time.perf_counter()
    _executor.warmup()
    _executor.reset()
    _state.reset()
    _drain_pending_context_compact()
    _cuda_sync()
    arm_snap = triton_jit_guard.arm_guard()
    _tp2 = getattr(_executor, "_tp2_coord", None)
    if _tp2 is not None:
        _tp2.arm_jit_guard(strict=arm_snap["strict"])
        with _inference_lock:
            _refresh_tp2_health_cache_locked()
    dt = time.perf_counter() - t0
    print(
        f"[Warmup] completed in {dt:.2f}s "
        f"(specializations={arm_snap['warmup_specializations']}, "
        f"ptxas_compiles={arm_snap['warmup_jit_compiles']}, "
        f"strict={arm_snap['strict']})",
        flush=True,
    )



def _check_idle_reset():
    """Reset session state if _idle_secs > 0 and idle longer than _idle_secs."""
    has_context = _state.turn_kv_counts or (
        _reasoning and _state.reasoning_context is not None
    )
    if _idle_secs > 0 and has_context and _state.last_request_ts > 0:
        if time.time() - _state.last_request_ts > _idle_secs:
            _do_reset(source="idle_timeout")
            return True
    return False


def _do_reset(source: str = "api"):
    _emit({
        "event":        "reset",
        "source":       source,
        "kv_before":    _executor.kv_seq.item(),
        "req_pos":      _state.req.pos,
        "mtp_seq":      _executor.mtp_seq.item(),
        "cached_turns": len(_state.turn_kv_counts),
        "total_turns":  _state.total_turns,
        "steps_since_thinking": _state.steps_since_thinking,
    })
    _executor.reset()
    # Cache-only flush: preserve messages, reasoning history and episode
    # counters, but rebuild KV, MTP and GDN from the retained prompt next time.
    if source in ("stateless", "reasoning_refresh"):
        _state.req            = Req()
        _state.system_prefix  = 0
        _state.turn_kv_counts = []
        _state.turn_rope_counts = []
        _state.turn_mtp_counts = []
        _state.pending_close  = False   # KV is gone; nothing left to close
        _state.pending_tail   = None
        _state.pending_closed_by_reply = False
        _state.context_initialized = False
        _state.reasoning_prefix_turns = 0
        _state.pending_reasoning_turn = None
        _state.pending_compact_fn = None
    else:
        _state.reset()


# ── helpers ───────────────────────────────────────────────────────────────────

def _decode_image(data_url: str) -> tuple[bytes, bool]:
    """Return (raw_bytes, is_jpeg). Caller passes raw bytes to _image_preprocess."""
    if data_url.startswith("data:"):
        mime, encoded = data_url.split(",", 1)
        is_jpeg = "jpeg" in mime or "jpg" in mime
    else:
        encoded = data_url
        is_jpeg = False
    raw = base64.b64decode(encoded)
    # Detect JPEG by magic bytes if MIME was absent or generic.
    if not is_jpeg:
        is_jpeg = raw[:2] == b'\xff\xd8'
    return raw, is_jpeg


def _measure_system_prefix(system_content: str) -> int:
    with_sys = _processor.apply_chat_template(
        [{"role": "system", "content": system_content}, {"role": "user", "content": "x"}],
        tokenize=False, add_generation_prompt=False,
    )
    without_sys = _processor.apply_chat_template(
        [{"role": "user", "content": "x"}],
        tokenize=False, add_generation_prompt=False,
    )
    return (
        _processor.tokenizer(with_sys,    return_tensors="pt").input_ids.shape[1]
      - _processor.tokenizer(without_sys, return_tensors="pt").input_ids.shape[1]
    )


def _parse_user_content(content) -> tuple[str, tuple[bytes, bool] | None]:
    if isinstance(content, str):
        return content, None
    text  = ""
    image = None
    for part in content:
        if part.get("type") == "text":
            text = part.get("text", "")
        elif part.get("type") == "image_url":
            raw = part.get("image_url", "")
            url = raw.get("url", "") if isinstance(raw, dict) else raw
            if url:
                image = _decode_image(url)
    return text, image


def _predecode_user_image_cpu(user_msg: dict) -> dict | None:
    """CPU base64 + JPEG decode + bicubic resize, safe to run outside _inference_lock."""
    if config.get_bool("VISION_FEATURE_CACHE") or not isinstance(user_msg, dict):
        return None
    try:
        _, cur_image = _parse_user_content(user_msg.get("content", ""))
        if cur_image is None:
            return None
        raw, is_jpeg = cur_image
        if is_jpeg and _tv_decode_jpeg is not None:
            t_raw = _tv_decode_jpeg(torch.frombuffer(bytearray(raw), dtype=torch.uint8))
            t = t_raw.unsqueeze(0) if t_raw.shape[0] == 3 else None
        else:
            t = None
        if t is None:
            pil = Image.open(io.BytesIO(raw)).convert("RGB")
            t = torch.from_numpy(np.asarray(pil)).permute(2, 0, 1).unsqueeze(0)
        h, w = t.shape[-2:]
        rh, rw = _smart_resize(
            h, w, factor=_ps * _ms,
            min_pixels=_ip.size["shortest_edge"],
            max_pixels=_ip.size["longest_edge"],
        )
        t_cpu = _ip.resize(image=t, size=SizeDict(height=rh, width=rw), resample=_ip.resample)
        return {
            "source_content": user_msg.get("content"),
            "raw": raw,
            "is_jpeg": is_jpeg,
            "image_wh": (int(w), int(h)),
            "t_cpu": t_cpu,
            "rh": int(rh),
            "rw": int(rw),
        }
    except Exception:
        return None


def _image_preprocess(raw: bytes, is_jpeg: bool) -> tuple[torch.Tensor, torch.Tensor, int, int]:
    """Preprocess one frame: the checkpoint's processor, split across CPU and GPU.

    Bit-identical to `_ip(images=[pil])` — verified elementwise, not eyeballed — while
    running in ~3.1 ms instead of ~10.

    The split is chosen by where the numerics live.  Interpolation is the only step
    whose result depends on which device runs it (torchvision's CPU and CUDA bicubic
    kernels differ), so the resize stays on CPU and uses the processor's own method.
    Everything after it is elementwise arithmetic and pure data movement, which is
    deterministic across devices, so it goes to the GPU.

    That distinction is not academic.  Running the whole processor with device="cuda"
    is 2.8 ms, but its output differs from the CPU path on 0.040% of elements by at
    most 0.0078 — and that alone moves the first token's distribution by KL 0.087,
    over half the KL of the nvJPEG pipeline this replaced.  The fp8 activation path
    amplifies tiny input perturbations, so "close enough" is not a safe standard here;
    the only acceptable check is bit equality against the CPU processor.

    History: this was a hand-rolled nvJPEG + torchvision pipeline, worth ~126 ms/turn
    when a request carried 15 frames.  The single-frame protocol reduced that to one
    decode, and the shortcut was then costing accuracy for ~8 ms.
    """
    pre = getattr(_predecoded_tls, "entry", None)
    if pre is not None and pre["is_jpeg"] == is_jpeg and (pre["raw"] is raw or pre["raw"] == raw):
        _predecoded_tls.entry = None
        t, rh, rw = pre["t_cpu"], pre["rh"], pre["rw"]
    else:
        if is_jpeg and _tv_decode_jpeg is not None:
            t = _tv_decode_jpeg(torch.frombuffer(bytearray(raw), dtype=torch.uint8)).unsqueeze(0)
        else:
            pil = Image.open(io.BytesIO(raw)).convert("RGB")
            t   = torch.from_numpy(np.asarray(pil)).permute(2, 0, 1).unsqueeze(0)   # [1,C,H,W] u8
        h, w   = t.shape[-2:]
        rh, rw = _smart_resize(h, w, factor=_ps * _ms,
                               min_pixels=_ip.size["shortest_edge"],
                               max_pixels=_ip.size["longest_edge"])
        t = _ip.resize(image=t, size=SizeDict(height=rh, width=rw), resample=_ip.resample)

    t = t.to(DEVICE, non_blocking=True)
    t = _ip.rescale_and_normalize(t, _ip.do_rescale, _ip.rescale_factor,
                                  _ip.do_normalize, _ip.image_mean, _ip.image_std)
    bs, ch = t.shape[:2]
    nH, nW = rh // _ps, rw // _ps
    p = (t.reshape(bs, ch, nH // _ms, _ms, _ps, nW // _ms, _ms, _ps)
          .permute(0, 2, 5, 3, 6, 1, 4, 7))
    pv = (p.unsqueeze(6)
           .expand(-1, -1, -1, -1, -1, -1, _tps, -1, -1)
           .reshape(bs, nH * nW, ch * _tps * _ps * _ps)[0]
           .to(dtype=DTYPE))
    thw = torch.tensor([[1, nH, nW]], dtype=torch.long)   # kept on CPU, as before
    return pv, thw, nH, nW


def _tokenise_rendered(text: str, images: list[tuple[bytes, bool]]) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    ids  = _processor.tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids
    if not images:
        gpu_ids = ids.to(DEVICE)
        gpu_ids._cpu_token_ids = ids[0].tolist()
        gpu_ids._n_image_tok = 0
        return gpu_ids, None, None
    # Preprocess all images; apply_chat_template inserts one <|image_pad|> per image.
    # Expand each placeholder to nH*nW//ms² copies in order.
    processed = [_image_preprocess(*img) for img in images]
    n_imgs    = [(nH * nW) // (_ms ** 2) for _, _, nH, nW in processed]
    pad_pos   = (ids[0] == IMAGE_PAD_ID).nonzero(as_tuple=True)[0]
    assert pad_pos.numel() == len(images), \
        f"expected {len(images)} image_pad token(s), got {pad_pos.numel()}"
    # Rebuild ids expanding each placeholder in reverse order (avoids index shift).
    for i in reversed(range(len(images))):
        p   = pad_pos[i].item()
        ids = torch.cat([ids[:, :p],
                         ids.new_full((1, n_imgs[i]), IMAGE_PAD_ID),
                         ids[:, p + 1:]], dim=1)
    all_pv  = torch.cat([pv for pv, _, _, _ in processed], dim=0)
    cpu_thw = torch.cat([thw for _, thw, _, _ in processed], dim=0)
    all_thw = cpu_thw.to(DEVICE)
    all_thw._cpu_grid = cpu_thw.tolist()
    gpu_ids = ids.to(DEVICE)
    gpu_ids._cpu_token_ids = ids[0].tolist()
    gpu_ids._n_image_tok = sum(n_imgs)
    return gpu_ids, all_pv, all_thw


def _tokenise(messages: list[dict], images: list[tuple[bytes, bool]]) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    # No <think> token in KV: use add_generation_prompt=False and append the assistant
    # header manually.  add_generation_prompt=True would append Qwen3.5's generic
    # reasoning prefix `<think>\n`, which the chat template is disabled for on both
    # the training and the inference side -- send it and <|action_start|> drops from
    # p=0.9998 to rank 2159+ and the model answers in prose.  Nothing downstream
    # forces the first token; it does not need to be forced.
    # ProcessorMixin normalizes image_url blocks in place. Keep the request intact
    # so a capacity retry can still recover its current image via _parse_user_content.
    text = _processor.apply_chat_template(copy.deepcopy(messages), tokenize=False, add_generation_prompt=False) \
           + "<|im_start|>assistant\n"
    return _tokenise_rendered(text, images)


def _tokenise_turn_pair(user_msg: dict, assistant_content: str, cached_vision=None) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Tokenise one completed [user, assistant] turn without repeating the system header."""
    content = user_msg.get("content", "")
    if cached_vision is not None and isinstance(content, list):
        img_indices = [
            idx for idx, part in enumerate(content)
            if isinstance(part, dict) and part.get("type") == "image_url"
            and bool(part.get("image_url", {}).get("url", "")
                     if isinstance(part.get("image_url"), dict) else part.get("image_url", ""))
        ]
        if len(img_indices) == 1:
            vis_tensor, (t_g, nH, nW) = cached_vision
            n_img = (t_g * nH * nW) // (_ms ** 2)
            if vis_tensor.shape[0] == n_img:
                sanitized_parts = [
                    {"type": "image_url", "image_url": {"url": "placeholder"}}
                    if idx == img_indices[0] else copy.deepcopy(part)
                    for idx, part in enumerate(content)
                ]
                pair = [{**user_msg, "content": sanitized_parts},
                        {"role": "assistant", "content": assistant_content}]
                text = _processor.apply_chat_template(pair, tokenize=False, add_generation_prompt=False)
                ids = _processor.tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids
                pad_pos = (ids[0] == IMAGE_PAD_ID).nonzero(as_tuple=True)[0]
                if pad_pos.numel() == 1:
                    p = pad_pos[0].item()
                    ids = torch.cat([ids[:, :p],
                                     ids.new_full((1, n_img), IMAGE_PAD_ID),
                                     ids[:, p + 1:]], dim=1)
                    cpu_thw = torch.tensor([[t_g, nH, nW]], dtype=torch.long)
                    all_thw = cpu_thw.to(DEVICE)
                    all_thw._cpu_grid = cpu_thw.tolist()
                    gpu_ids = ids.to(DEVICE)
                    gpu_ids._cpu_token_ids = ids[0].tolist()
                    gpu_ids._n_image_tok = n_img
                    return gpu_ids, None, all_thw
    _, cur_image = _parse_user_content(content)
    images = [cur_image] if cur_image is not None else []
    pair = [copy.deepcopy(user_msg), {"role": "assistant", "content": assistant_content}]
    text = _processor.apply_chat_template(pair, tokenize=False, add_generation_prompt=False)
    return _tokenise_rendered(text, images)


def _prefill_reasoning(messages, ids, pv, thw):
    """Prefill a reasoning-mode turn, checkpointing clean GDN state on cold start.

    A cold start rebuilds the retained thought rounds as the protected reasoning
    prefix (one bucket per round) and snapshots the GDN/cursor state right after
    it, before the current frame is prefilled. Warm turns prefill only the delta.
    """
    if not _state.context_initialized:
        if _state.history and len(messages) > 1:
            start = int(messages[0]["role"] == "system")
            previous_kv = previous_rope = _state.system_prefix
            rebuilt_buckets = []
            cpu_grids = thw._cpu_grid if thw is not None else []
            prefix_end = _state.system_prefix
            m_prefix = 0
            for end in range(start + 2, len(messages), 2):
                text = _processor.apply_chat_template(
                    copy.deepcopy(messages[:end]), tokenize=False, add_generation_prompt=False)
                prefix_ids = _processor.tokenizer(text, add_special_tokens=False).input_ids
                grids = iter(cpu_grids)
                expanded = []
                compression = 0
                img_count = 0
                for token in prefix_ids:
                    if token == IMAGE_PAD_ID:
                        t, h, w = next(grids)
                        h, w = h // _ms, w // _ms
                        n = t * h * w
                        expanded.extend([token] * n)
                        compression += n - max(h, w)
                        img_count += 1
                    else:
                        expanded.append(token)
                assert ids._cpu_token_ids[:len(expanded)] == expanded, "reasoning rebuild token mismatch"
                prefix_kv = len(expanded)
                prefix_rope = prefix_kv - compression
                rebuilt_buckets.append((prefix_kv - previous_kv, prefix_rope - previous_rope))
                previous_kv, previous_rope = prefix_kv, prefix_rope
                prefix_end = prefix_kv
                m_prefix = img_count
            if prefix_end > 0:
                pv_rows = sum(t * h * w for t, h, w in cpu_grids[:m_prefix])
                if thw is not None and m_prefix > 0:
                    pv_prefix = pv[:pv_rows]
                    thw_prefix = thw[:m_prefix]
                    thw_prefix._cpu_grid = cpu_grids[:m_prefix]
                else:
                    pv_prefix = thw_prefix = None
                if thw is not None and len(cpu_grids) > m_prefix:
                    pv_cur = pv[pv_rows:]
                    thw_cur = thw[m_prefix:]
                    thw_cur._cpu_grid = cpu_grids[m_prefix:]
                else:
                    pv_cur = thw_cur = None
                mtp_before = getattr(_executor, "_mtp_seq_cpu", None)
                if mtp_before is None:
                    mtp_before = _executor.mtp_seq.item()
                _executor._next_prefill_mtp_cap = 256
                _executor._next_prefill_skip_lm_head = True
                try:
                    _executor.prefill(_state.req, ids[:, :prefix_end], pixel_values=pv_prefix, grid_thw=thw_prefix)
                finally:
                    _executor._next_prefill_mtp_cap = None
                    _executor._next_prefill_skip_lm_head = False
                _executor._mtp_prefill_pending = False
                mtp_after = getattr(_executor, "_mtp_seq_cpu", None)
                if mtp_after is None:
                    mtp_after = _executor.mtp_seq.item()
                mtp_added = mtp_after - mtp_before
                n_b = len(rebuilt_buckets)
                for b_idx, (kv_count, rope_count) in enumerate(rebuilt_buckets):
                    _state.turn_kv_counts.append(kv_count)
                    _state.turn_rope_counts.append(rope_count)
                    _state.turn_mtp_counts.append(mtp_added if b_idx == n_b - 1 else 0)
                _state.reasoning_prefix_turns = len(rebuilt_buckets)
                _executor.snapshot_reasoning_state(_state.req)
                return _executor.prefill(_state.req, ids[:, prefix_end:], pixel_values=pv_cur, grid_thw=thw_cur)
        sys_n = _state.system_prefix
        if 0 < sys_n < ids.shape[1]:
            _executor._next_prefill_mtp_cap = 0
            _executor._next_prefill_skip_lm_head = True
            try:
                _executor.prefill(_state.req, ids[:, :sys_n], pixel_values=None, grid_thw=None)
            finally:
                _executor._next_prefill_mtp_cap = None
                _executor._next_prefill_skip_lm_head = False
            _executor.snapshot_reasoning_state(_state.req)
            return _executor.prefill(_state.req, ids[:, sys_n:], pixel_values=pv, grid_thw=thw)
        _executor.snapshot_reasoning_state(_state.req)
    return _executor.prefill(_state.req, ids, pixel_values=pv, grid_thw=thw)


def _pending_prefix_len() -> int:
    """Tokens _prepend_pending_close will add to this prefill — 0, 1, 2, or 3."""
    if not _state.pending_close:
        return 0
    return ((0 if _state.pending_tail is None else 1)
            + (0 if _state.pending_closed_by_reply else 1)
            + 1)


def _prepend_pending_close(ids: torch.Tensor) -> torch.Tensor:
    """Prefix the previous turn's unwritten tail onto this prefill.

    Two things can be owed.  The <|im_end|>\\n terminating the assistant turn is never
    written by the decode graph.  And the last token the model actually emitted may
    have no KV row either: decode_step_spec4 samples it from the final slot's logits
    and only writes it when the next step takes it as `confirm`, which at end of turn
    never happens.  Both ride this prefill, in order, so the cache ends up holding
    exactly the text that was returned to the client.

    Kept out of _tokenise so that stays a pure function of (messages, images), and
    deliberately does not clear the flags — the caller clears them only once the
    prefill has actually written the tokens, so an overflow leaves the debt owed
    rather than silently dropping it.
    """
    if not _state.pending_close:
        return ids
    prefix = _executor.turn_tail_ids(_state.pending_tail,
                                     _state.pending_closed_by_reply)
    result = torch.cat([prefix, ids], dim=1)
    if hasattr(ids, "_cpu_token_ids"):
        tail = [] if _state.pending_tail is None else [_state.pending_tail]
        if not _state.pending_closed_by_reply:
            tail.append(IM_END_ID)
        tail.append(NEWLINE_ID)
        result._cpu_token_ids = tail + ids._cpu_token_ids
    result._n_image_tok = getattr(ids, "_n_image_tok", 0)
    return result


def _account_pending_close(kv_delta: int, rope_delta: int, carried: int) -> tuple[int, int]:
    """Move the carried close (and tail) tokens onto the turn that produced them.

    They were prefilled with *this* turn but belong to the previous one, so
    turn_kv_counts stays a list of whole turns and _evict_one keeps evicting
    whole turns.  Every scheme evicts turns, so the books must stay right
    either way.  The carried tokens are text, so they span one M-RoPE position
    each and both books move by the same amount.
    """
    if carried and _state.turn_kv_counts:
        _state.turn_kv_counts[-1]   += carried
        _state.turn_rope_counts[-1] += carried
        return kv_delta - carried, rope_delta - carried
    return kv_delta, rope_delta


class _KVOverflow(Exception):
    """The turn does not fit, but dropping the episode would make room.

    Raised out of _check_capacity so _handle_chat can reset and re-prefill the
    current frame cold.  Never escapes to the client: a request that cannot fit
    even from a cold start raises 507 below instead.
    """


def _check_capacity(n_new_tokens: int, auto_evict: bool = False):
    """Check KV buffer capacity.
    auto_evict=True (streaming): evict oldest turns until room is available.
    auto_evict=False (non-streaming): raise _KVOverflow so the caller can reset."""
    n_cached = len(_state.turn_kv_counts)
    while True:
        kv_fill = _state.req.pos
        if kv_fill + n_new_tokens <= _executor.max_len:
            return
        if not auto_evict or not _state.turn_kv_counts:
            recoverable = kv_fill > 0
            if _reasoning:
                # _reset_reasoning_segment can make room by clearing action
                # frames or sliding out the oldest reasoning round.
                context = _state.reasoning_context
                recoverable = bool(_state.turn_kv_counts) or bool(
                    context is not None and (context.continuous or context.reasoning))
            _emit({
                "event":        "overflow",
                "req_pos":      _state.req.pos,
                "kv_fill":      kv_fill,
                "n_new_tokens": n_new_tokens,
                "max_len":      _executor.max_len,
                "cached_turns": len(_state.turn_kv_counts),
                "total_turns":  _state.total_turns,
                "recoverable":  (not auto_evict) and recoverable,
            })
            # Anything already in the buffer can be dropped to make room; only a
            # request that overruns max_len on its own is genuinely unservable.
            # Streaming has no reset-and-retry wrapper, so it keeps the 507.
            if not auto_evict and recoverable:
                raise _KVOverflow
            raise HTTPException(
                status_code=507,
                detail=(
                    f"KV buffer full: kv_fill={kv_fill} + {n_new_tokens} tokens "
                    f"exceeds max_len={_executor.max_len}. "
                    f"Trim history and retry, or call POST /reset."
                ),
            )
        n_cached = _evict_one(n_cached)


def _evict_one(n_cached: int) -> int:
    """Evict the oldest cached turn. Returns updated n_cached."""
    ev_count    = _state.turn_kv_counts[0]
    ev_rope     = _state.turn_rope_counts[0]
    ev_mtp      = _state.turn_mtp_counts[0]
    kv_before_e = _state.req.pos
    if not _executor.evict_oldest_turn(_state.req, ev_count, _state.system_prefix,
                                       rope_count=ev_rope, mtp_count=ev_mtp):
        if _executor.evict_oldest_turn(_state.req, ev_count, _state.system_prefix,
                                       rope_count=ev_rope, mtp_count=None):
            _state.turn_mtp_counts = [0] * len(_state.turn_mtp_counts)
    _state.turn_kv_counts.pop(0)
    _state.turn_rope_counts.pop(0)
    _state.turn_mtp_counts.pop(0)
    # Keep explicit history aligned with the surviving complete KV turns; it may
    # already be shorter because of the image limit.
    remaining = len(_state.turn_kv_counts)
    if len(_state.history) // 2 > remaining:
        _state.history = _state.history[-2 * remaining:] if remaining else []
    _emit({
        "event":               "evict",
        "total_turns":         _state.total_turns,
        "evict_count":         ev_count,
        "kv_before":           kv_before_e,
        "kv_after":            _state.req.pos,
        "req_pos":             _state.req.pos,
        "cached_turns_before": n_cached,
        "cached_turns_after":  len(_state.turn_kv_counts),
    })
    return n_cached - 1


def _mtp_trim_budget() -> int:
    mtp_max = int(getattr(_executor, "mtp_max_len", 16384))
    return min(3072, max(256, mtp_max // 2))


def _needs_mtp_trim() -> bool:
    """Return True if MTP draft cache spans can be trimmed now without affecting active turns."""
    if _reasoning:
        return any(
            _state.turn_mtp_counts[j] > 0
            for j in range(_state.reasoning_prefix_turns, max(0, len(_state.turn_mtp_counts) - 1))
        )
    return sum(_state.turn_mtp_counts) > _mtp_trim_budget() and len(_state.turn_mtp_counts) > 2


def _trim_mtp_cache() -> bool:
    """Trim old MTP draft cache spans; idempotent so post-response async and pre-turn fallback share one path."""
    trimmed = False
    if _reasoning:
        for _j in range(_state.reasoning_prefix_turns, max(0, len(_state.turn_mtp_counts) - 1)):
            _mc = _state.turn_mtp_counts[_j]
            if _mc > 0 and _executor.evict_mtp_span(sum(_state.turn_mtp_counts[:_j]), _mc, rope_count=0):
                _state.turn_mtp_counts[_j] = 0
                trimmed = True
    else:
        budget = _mtp_trim_budget()
        if sum(_state.turn_mtp_counts) > budget and len(_state.turn_mtp_counts) > 2:
            for _j in range(len(_state.turn_mtp_counts) - 2):
                if sum(_state.turn_mtp_counts) <= budget:
                    break
                _mc = _state.turn_mtp_counts[_j]
                if _mc > 0 and _executor.evict_mtp_span(sum(_state.turn_mtp_counts[:_j]), _mc, rope_count=0):
                    _state.turn_mtp_counts[_j] = 0
                    trimmed = True
    return trimmed


def _prefill_and_decode(
    messages: list[dict],
    images: list[tuple[bytes, bool]],
    max_tokens: int,
    image_wh: tuple[int, int] | None,
    force_thinking: bool = False,
    action_only: bool = False,
) -> tuple[str, int, dict]:
    """
    Tokenise, prefill, decode. Returns (reply, net_kv_tokens, timing_dict).
    timing_dict keys: preprocess_ms, prefill_ms, decode_ms, close_ms, n_prefill_tok, n_image_tok, n_generated.
    """
    # No-op when async compaction already trimmed after the previous response.
    _trim_mtp_cache()
    e0, e1, e2, e3, e4 = _ev

    e0.record()
    ids, pv, thw = _tokenise(messages, images)
    carried_prev = _pending_prefix_len()
    ids = _prepend_pending_close(ids)
    # +3: the T=4 graph writes four KV rows per step and rolls back the rejected
    # ones afterwards, so the buffer must hold the scratch even on the last step.
    _check_capacity(ids.shape[1] + max_tokens + 3)
    n_prefill_tok = ids.shape[1]
    n_image_tok   = getattr(ids, "_n_image_tok", 0) if images else 0
    e1.record()

    kv_before   = _state.req.pos
    mtp_before  = getattr(_executor, "_mtp_seq_cpu", None)
    if mtp_before is None:
        mtp_before = _executor.mtp_seq.item()
    sum_mtp_before = sum(_state.turn_mtp_counts)

    t_gpu0 = time.perf_counter()
    if _reasoning:
        logits, draft = _prefill_reasoning(messages, ids, pv, thw)
    else:
        logits, draft = _executor.prefill(_state.req, ids, pixel_values=pv, grid_thw=thw)
    _state.context_initialized = True
    _state.pending_close = False   # now actually in KV
    _state.pending_tail  = None
    _state.pending_closed_by_reply = False
    e2.record()

    _executor.set_action_only(action_only)
    if action_only:
        first_tok = _sample_first_token(logits, force_thinking=force_thinking, action_only=True)
        tokens, accept_rate, n_steps, reply, guard_info = _decode_with_format_guard(
            first_tok, draft, max_tokens, action_only=True)
    else:
        first_tok = _sample_first_token(logits, force_thinking=force_thinking)
        tokens, accept_rate, n_steps, reply, guard_info = _decode_with_format_guard(
            first_tok, draft, max_tokens)
    e3.record()

    _state.pending_close = True   # <|im_end|>\n rides on the next turn's prefill
    _state.pending_tail  = tokens[-1] if _executor.tail_unbacked else None
    _state.pending_closed_by_reply = tokens[-1] == IM_END_ID
    e4.record()

    # elapsed_time() syncs just enough to read the two events.
    _cuda_sync()
    gpu_wall_ms   = (time.perf_counter() - t_gpu0) * 1000.0
    preprocess_ms = e0.elapsed_time(e1)
    prefill_ms    = e1.elapsed_time(e2)
    decode_ms     = e2.elapsed_time(e3)
    close_ms      = e3.elapsed_time(e4)

    if tokens and tokens[-1] in STOP_IDS:
        finish_reason = "stop"
    elif max_tokens > 0 and len(tokens) >= max_tokens:
        finish_reason = "length"
    else:
        finish_reason = getattr(_executor, "last_finish_reason", "stop")

    decoder_policy = None
    if action_only:
        try:
            truncated = finish_reason == "length" and 0 < max_tokens < _min_action_tokens()
            decoder_policy = validated_decoder_policy(action_only, tokens, reply, allow_truncated=truncated)
        except Exception:
            _do_reset(source="action_only_invalid_decode")
            raise

    kv_after = _executor.kv_seq.item()
    assert kv_after == _state.req.pos, "Host/device KV cursors differ"
    net_kv   = kv_after - kv_before
    # Read after the synchronize above, so the speculative rollbacks this turn made
    # are already reflected: the book has to match what the cache actually holds.
    mtp_after = _executor.mtp_seq.item()
    mtp_cpu   = getattr(_executor, "_mtp_seq_cpu", None)
    if mtp_cpu is not None:
        assert mtp_after == mtp_cpu, f"Host/device MTP cursors differ: {mtp_cpu} vs {mtp_after}"
    net_mtp   = (mtp_after - mtp_before) - (sum(_state.turn_mtp_counts) - sum_mtp_before)

    timing = dict(
        preprocess_ms = round(preprocess_ms, 1),
        prefill_ms    = round(prefill_ms,  1),
        decode_ms     = round(decode_ms,   1),
        close_ms      = round(close_ms,    1),
        gpu_wall_ms   = round(gpu_wall_ms, 2),
        n_prefill_tok = n_prefill_tok,
        n_image_tok   = n_image_tok,
        n_generated   = len(tokens),
        finish_reason = finish_reason,
        generated_token_ids = tokens,
        mtp_phase_metrics = getattr(_executor, "_mtp_phase_metrics", None),
        phase_decode_timing = (
            _executor._phase_decode_timer.snapshot()
            if getattr(_executor, "_phase_decode_timer", None) is not None else None
        ),
        decode_steps  = getattr(_executor, "_last_decode_steps", 0),
        emitted_tokens = getattr(_executor, "_last_emitted_tokens", max(len(tokens) - 1, 0)),
        accept_rate        = round(accept_rate, 3),
        slot_accept_rates  = [round(r, 3) for r in _executor._slot_accept_rates],
        n_steps            = n_steps,
        image_wh      = list(image_wh) if image_wh else None,
        started_thinking = tokens[0] == THOUGHT_START_ID,
        forced_thinking  = force_thinking,
        carried_prev     = carried_prev,
        tail_unbacked    = _executor.tail_unbacked,
        net_mtp          = net_mtp,
    )
    if decoder_policy is not None:
        timing["decoder_policy"] = decoder_policy
    if guard_info is not None:
        timing["decode_guard"] = guard_info
    return reply, net_kv, timing


_MINIMUM_ACTION_TEMPLATE = "<|action_start|>0 0 0<|action_sep|><|action_end|>"


def _min_action_tokens() -> int:
    """Minimum token count required to express a complete valid action block."""
    return max(1, len(_processor.tokenizer.encode(_MINIMUM_ACTION_TEMPLATE, add_special_tokens=False)))


def _decode_with_format_guard(first_tok, draft, max_tokens, action_only=False):
    """Decode one reply, retrying until its thought and action blocks are well formed.

    A malformed thought (unclosed or empty) retries the whole reply. A valid closed
    thought with a bad action is replayed from its exact token IDs into a clean
    cache, then held fixed while retrying only the action suffix under the
    action-only token mask. Total retries are bounded by _max_decode_retries().

    When the caller sets a max_tokens budget strictly smaller than the minimum
    valid action envelope and decoding hits that length cap, retries are skipped
    so the turn commits cleanly with finish_reason="length" instead of exhausting
    retries into an HTTP 500.

    Returns (tokens, accept_rate, n_steps, reply, guard_info); guard_info is None
    when no validation is enabled.
    """
    validate_action_fn = validate_action_reply if _action_format_guard_enabled() else None
    guarded = validate_action_fn is not None or action_only
    check_thought = validate_action_fn is not None and not action_only
    max_retries = _max_decode_retries()
    min_action_toks = _min_action_tokens()
    checkpoint = _executor.snapshot_decode_start(_state.req) if guarded else None
    retries = rejected_tokens = action_retries = thought_retries = 0
    require_thought = False
    retained = []
    retained_verdict = None
    decode_budget = max_tokens

    def guard_info(**extra):
        if not guarded:
            return None
        return {**extra, "retries": retries, "rejected_tokens": rejected_tokens,
                "action_retries": action_retries, "thought_retries": thought_retries,
                "retained_thought_tokens": len(retained)}

    try:
        while True:
            suffix, accept_rate, n_steps = _executor.run(
                _state.req, first_tok, draft, max_new_tokens=decode_budget)
            tokens = retained + suffix
            reply = _processor.tokenizer.decode(tokens, skip_special_tokens=False)
            ended_on_stop = bool(tokens and tokens[-1] in STOP_IDS)
            if max_tokens > 0 and max_tokens < min_action_toks and len(tokens) >= max_tokens and not ended_on_stop:
                if action_only:
                    validated_decoder_policy(True, tokens, reply, allow_truncated=True)
                return tokens, accept_rate, n_steps, reply, guard_info(
                    accepted=False, reason="max_tokens_budget_too_small", budget_truncated=True)
            verdict = (retained_verdict if retained else
                       check_thought_format(reply) if check_thought else None)
            # A failed thought must not disappear in an action-only retry.
            if require_thought and verdict is None:
                verdict = dict(accepted=False, reason="missing_thought", thought_count=0)
            thought_failed = verdict is not None and not verdict["accepted"]
            action_error = None
            if not thought_failed:
                try:
                    if validate_action_fn is not None:
                        validate_action_fn(reply)
                    if action_only:
                        validated_decoder_policy(True, tokens, reply)
                except ValueError as exc:
                    action_error = str(exc)
            if not thought_failed and action_error is None:
                return tokens, accept_rate, n_steps, reply, guard_info(**(verdict or {"accepted": True}))
            require_thought = require_thought or verdict is not None
            if thought_failed:
                thought_retries += 1
            else:
                action_retries += 1
            retries += 1
            rejected_tokens += len(suffix)
            _executor.restore_decode_start(_state.req, checkpoint)
            if retries > max_retries:
                last_reason = verdict["reason"] if thought_failed else action_error
                _emit({
                    "event": "decode_retry_exhausted",
                    "retries": retries - 1,
                    "max_retries": max_retries,
                    "action_retries": action_retries,
                    "thought_retries": thought_retries,
                    "retained_thought_tokens": len(retained),
                    "reason": last_reason,
                })
                _do_reset(source="decode_retry_exhausted")
                raise RuntimeError(f"Exceeded max decode retries ({max_retries}): {last_reason}")
            if thought_failed:
                _emit({"event": "thought_format_retry", "retry": retries,
                       "n_generated": len(suffix), **verdict})
                first_tok = _sample_first_token(None, force_thinking=True)
            else:
                if verdict is not None and not retained:
                    # Freeze only the thought prefix BEFORE the action, never
                    # an invalid action followed by another thought block.
                    # Use exact generated IDs, not decoded/re-encoded text.
                    action_at = next((i for i, token in enumerate(tokens) if token == ACTION_START_ID), len(tokens))
                    end = max((i + 1 for i, token in enumerate(tokens[:action_at]) if token == THOUGHT_END_ID),
                              default=0)
                    if not end:
                        raise RuntimeError("Cannot preserve thought: missing atomic thought end token")
                    prefix = tokens[:end]
                    if validate_action_fn is not None:
                        try:
                            validate_action_fn(_processor.tokenizer.decode(prefix, skip_special_tokens=False)
                                               + _MINIMUM_ACTION_TEMPLATE)
                        except ValueError as exc:
                            raise RuntimeError("Cannot preserve malformed thought prefix") from exc
                    remaining = max_tokens - len(prefix)
                    if remaining >= min_action_toks:
                        ids = torch.tensor([prefix], dtype=torch.long, device=DEVICE)
                        _executor.prefill(_state.req, ids)
                        # Prefill invalidates the old checkpoint. All later retries
                        # start from this new boundary after the fixed thought.
                        checkpoint = _executor.snapshot_decode_start(_state.req)
                        retained = prefix
                        retained_verdict = verdict
                        decode_budget = remaining
                        _executor.set_action_only(True)
                _emit({"event": "action_format_retry", "retry": retries,
                       "action_retry": action_retries, "reason": action_error,
                       "retained_thought_tokens": len(retained),
                       "n_generated": len(suffix)})
                first_tok = _sample_first_token(None, action_only=True)
            draft = None
    finally:
        if retained:
            _executor.set_action_only(action_only)


def _sample_first_token(logits: torch.Tensor, force_thinking: bool = False, action_only: bool = False) -> torch.Tensor:
    """Sample the first assistant token, with optional action grammar and top-p.

    ACTION_GRAMMAR=1 (enabled by default, see sash/config.py) restricts the opening to
    action_start/thought_start as part of its constrained target policy.

    action_only=True hard-selects <|action_start|> and suppresses force_thinking.
    force_thinking hard-selects <|thought_start|>; it is off under
    --force-thinking-steps <= 0.
    """
    if action_only:
        return torch.tensor([[ACTION_START_ID]], dtype=torch.long, device=DEVICE)
    if force_thinking:
        return torch.tensor([[THOUGHT_START_ID]], dtype=torch.long, device=DEVICE)
    grammar = getattr(_executor, 'action_grammar', None)
    initial_ids = getattr(grammar, 'initial_ids', None) if grammar is not None else None
    if initial_ids is not None and initial_ids.numel() > 0:
        # Opening grammar state only permits initial_ids (2 tokens: action_start / thought_start).
        # Gather and apply temperature/top-p over just those legal entries instead of sorting 248K logits.
        legal = logits[0, -1].index_select(0, initial_ids).float()
        temp = _executor.action_temperature
        if temp != 1.0:
            legal = legal / temp
        top_p = float(getattr(_executor, "action_top_p", 1.0))
        if top_p < 1.0 and legal.numel() > 1:
            ordered, indices = legal.sort(dim=-1, descending=True)
            probs = ordered.softmax(dim=-1)
            remove_sorted = (probs.cumsum(dim=-1) - probs) >= top_p
            remove_sorted[0] = False
            remove = torch.zeros_like(remove_sorted).scatter(0, indices, remove_sorted)
            legal = legal.masked_fill(remove, -1e30)
        return initial_ids[_gumbel_argmax(legal)].view(1, 1)
    raw = logits[0, -1].float()
    if grammar is not None:
        raw = grammar.mask(raw, grammar.initial)
    temp = _executor.action_temperature
    if temp != 1.0:
        first_logits = raw / temp
        if grammar is not None:
            first_logits = first_logits.masked_fill(raw == -1e30, -1e30)
    else:
        first_logits = raw
    top_p = float(getattr(_executor, "action_top_p", 1.0))
    if top_p < 1.0:
        ordered, indices = first_logits.sort(dim=-1, descending=True)
        probs = ordered.softmax(dim=-1)
        remove_sorted = (probs.cumsum(dim=-1) - probs) >= top_p
        remove_sorted[0] = False
        remove = torch.zeros_like(remove_sorted).scatter(0, indices, remove_sorted)
        first_logits = first_logits.masked_fill(remove, -1e30)
    return _gumbel_argmax(first_logits).view(1, 1)


def _should_force_thinking() -> bool:
    """Force turn N when the preceding N-1 turns did not start thinking."""
    return (
        _force_thinking_steps > 0
        and _state.steps_since_thinking >= _force_thinking_steps - 1
    )


def _record_thinking_result(started_thinking: bool):
    if started_thinking:
        _state.steps_since_thinking = 0
    else:
        _state.steps_since_thinking += 1


# ── chat completion handler ────────────────────────────────────────────────────

def _prepare_chat(messages: list[dict], streaming: bool = False) -> tuple:
    """Parse messages and align cache.
    Non-streaming: client sends full history; evict to match client's window.
    Streaming: client sends only current turn; skip history alignment (server
               owns eviction via _check_capacity auto_evict=True).
    Returns (prefill_msgs, images, image_wh, n_evicted, cold_start).
    images is a list of (bytes, is_jpeg) — one per image in prefill_msgs, in order."""
    if not messages:
        raise HTTPException(status_code=400, detail="messages must not be empty")

    idx    = 0
    system = None
    if messages[0]["role"] == "system":
        system = messages[0]["content"]
        idx    = 1

    tail = messages[idx:]
    if not tail or tail[-1]["role"] != "user":
        raise HTTPException(status_code=400, detail="last message must be from user")

    new_user_msg  = tail[-1]
    history_pairs = tail[:-1]

    if len(history_pairs) % 2 != 0:
        raise HTTPException(status_code=400, detail="history must be complete user/assistant pairs")
    n_history_turns = len(history_pairs) // 2

    pre = getattr(_predecoded_tls, "entry", None)
    if pre is not None and (pre.get("source_content") is new_user_msg["content"]
                            or pre.get("source_content") == new_user_msg["content"]):
        cur_image = (pre["raw"], pre["is_jpeg"])
        image_wh = pre["image_wh"]
    else:
        _, cur_image = _parse_user_content(new_user_msg["content"])
        if cur_image is not None:
            raw_bytes, _ = cur_image
            pil_meta = Image.open(io.BytesIO(raw_bytes))
            image_wh = pil_meta.size
        else:
            image_wh = None

    n_evicted = 0

    # The system prompt is part of the cached token prefix.  Adaptive
    # reasoning promotes a newly generated thought to the next instruction,
    # which changes that prefix.  Reusing the old KV in that case would make
    # the server silently keep using the stale instruction, so cold-start from
    # the new system prompt and the request's latest image instead.
    has_context = _state.turn_kv_counts or (
        _reasoning and _state.reasoning_context is not None
    )
    if has_context and system != _state.system_prompt:
        _emit({
            "event":    "fallback_reset",
            "n_history": n_history_turns,
            "n_cached": len(_state.turn_kv_counts),
            "reason":   "system prompt changed; dropping history and re-prefilling latest turn",
        })
        # `messages` was assembled before the reset and still contains the old
        # server-owned history.  Do not pass it through after a new reasoning
        # result changes the system prompt: the new prompt and current image
        # define a fresh context.
        fresh_messages = ([{"role": "system", "content": system}]
                          if system is not None else [])
        fresh_messages.append(new_user_msg)
        _do_reset(source="system_prompt_changed")
        return _prepare_chat(fresh_messages, streaming=streaming)

    cold_start = (not _state.context_initialized if _reasoning
                  else not _state.turn_kv_counts)
    if cold_start:
        _state.system_prompt = system
        if system:
            _state.system_prefix = _measure_system_prefix(system)
        sys_msgs = [{"role": "system", "content": system}] if system else []
        # Collect images from all history user turns + current turn, in order.
        history_images = []
        for msg in history_pairs:
            if msg["role"] == "user":
                _, img = _parse_user_content(msg["content"])
                if img is not None:
                    history_images.append(img)
        images = history_images + ([cur_image] if cur_image else [])
        return sys_msgs + history_pairs + [new_user_msg], images, image_wh, n_evicted, True

    if _reasoning:
        # Segment boundaries are compacted by _advance_context_window; a warm
        # segment only prefills the new image.
        return [new_user_msg], ([cur_image] if cur_image else []), image_wh, n_evicted, False

    # Both endpoints are handed the full server-owned history by the route, so both
    # align the cache against it.  Streaming additionally evicts for capacity.
    n_cached = len(_state.turn_kv_counts)
    if n_history_turns < n_cached:
        for _ in range(n_cached - n_history_turns):
            n_cached  = _evict_one(n_cached)
            n_evicted += 1
    elif n_history_turns > n_cached:
        _emit({
            "event":    "fallback_reset",
            "n_history": n_history_turns,
            "n_cached":  n_cached,
            "reason":   "client history exceeds server cache; re-prefilling from scratch",
        })
        _do_reset(source="fallback")
        return _prepare_chat(messages, streaming=streaming)

    return [new_user_msg], ([cur_image] if cur_image else []), image_wh, n_evicted, False


# Context management, shared by streaming and non-streaming paths.  Every turn
# carries exactly one frame; --action-window-frames counts frames in context,
# including the current one.
#
# --no-reasoning — every request decodes action-only (no thoughts) and history
#   is trimmed to the newest --action-window-frames - 1 completed turns;
#   _prepare_chat evicts one KV turn per request to match, so context depth is
#   constant after warm-up.
#
# --reasoning (default) — sliding and sawtooth: a protected prefix of up to
#   --reasoning-history-rounds (default 15) thought rounds, followed by the
#   current segment of action frames.  A clean GDN/cursor checkpoint is kept
#   right after the reasoning prefix.
#     * Sliding: once the segment holds --action-window-frames (default 120)
#       frames, including the incoming one, the oldest action frame slides out of
#       KV/MTP after every turn (_slide_action_window).  As with --no-reasoning,
#       the GDN recurrent state is not rewound by this.
#     * Sawtooth: every turn with a nonempty thought (identical thoughts are not
#       deduplicated) drops all action frames by restoring the checkpoint,
#       prefills the new thought round onto the prefix in a separate step, slides
#       out the oldest round beyond the limit and retakes the checkpoint
#       (_compact_reasoning).
#     * --force-thinking-steps N (> 0, default 120) independently forces a
#       thought when N-1 turns in a row did not think; matching
#       --action-window-frames (default 120) gives pure sawtooth resets without
#       action sliding.
#     * KV pressure first drops action frames, then slides out reasoning rounds
#       (_reset_reasoning_segment).
#   With ASYNC_CONTEXT_COMPACT=1 (default) this cache work runs after the
#   response is sent.  REASONING_REFRESH_EVERY=N (default 0, disabled) flushes all
#   model caches after every N thoughts and rebuilds the retained reasoning
#   prefix from scratch, preserving the logical history.
_reasoning = True
_reasoning_history_rounds = 15
_action_window_frames = 120


def _advance_context_window() -> bool:
    """Bound history after a completed turn; return whether a boundary flushed KV."""
    if _reasoning:
        source = _state.reasoning_boundary
        if source is None:
            _slide_action_window()
            return False
        _state.reasoning_boundary = None
        _state.reasoning_new_thoughts += 1
        refresh_every = config.get_int("REASONING_REFRESH_EVERY")
        refresh = refresh_every > 0 and _state.reasoning_new_thoughts % refresh_every == 0
        if not refresh:
            _compact_reasoning()
        _emit({"event": "reasoning_segment", "source": source,
               "reasoning": _reasoning,
               "reasoning_rounds": len(_state.reasoning_context.reasoning),
               "action_frames": _state.reasoning_context.action_frames,
               "reasoning_prefix_turns": (0 if refresh else _state.reasoning_prefix_turns),
               "kv_reused": not refresh})
        if refresh:
            _emit({"event": "reasoning_refresh", "new_thoughts": _state.reasoning_new_thoughts,
                   "every": refresh_every,
                   "reasoning_rounds": len(_state.reasoning_context.reasoning)})
            _do_reset(source="reasoning_refresh")
            return True
        return False
    max_completed_turns = _action_window_frames - 1
    if max_completed_turns == 0:
        _state.history = []
    else:
        _state.history = _state.history[-max_completed_turns * 2:]
    return False


def _cold_messages(messages: list[dict]) -> list[dict]:
    """System prompt + current user turn — the message set for a cold re-prefill."""
    fresh = [messages[0]] if messages and messages[0]["role"] == "system" else []
    if messages:
        fresh.append(messages[-1])
    return fresh


def _slide_reasoning_turns(start: int, count: int) -> None:
    """Remove complete KV/MTP turns anywhere in the sparse/current layout."""
    if count == 0:
        return
    n_turns = len(_state.turn_kv_counts)
    if start < 0 or count < 0 or start + count > n_turns:
        raise RuntimeError("Reasoning cache span does not match completed turns")
    end = start + count
    offset = _state.system_prefix + sum(_state.turn_kv_counts[:start])
    ev_count = sum(_state.turn_kv_counts[start:end])
    ev_rope = sum(_state.turn_rope_counts[start:end])
    mtp_offset = sum(_state.turn_mtp_counts[:start])
    ev_mtp = sum(_state.turn_mtp_counts[start:end])
    mtp_reset = False
    if not _executor.evict_turn_span(
            _state.req, ev_count, offset, rope_count=ev_rope,
            mtp_count=ev_mtp, mtp_offset=mtp_offset):
        # When MTP_KV_LEN saturates, mtp_seq clamps below sum(turn_mtp_counts).
        # Fall back to clearing the draft cache so main KV sliding still succeeds.
        if not _executor.evict_turn_span(
                _state.req, ev_count, offset, rope_count=ev_rope,
                mtp_count=None):
            raise RuntimeError("Reasoning cache span could not be compacted")
        mtp_reset = True
    del _state.turn_kv_counts[start:end]
    del _state.turn_rope_counts[start:end]
    del _state.turn_mtp_counts[start:end]
    if mtp_reset:
        _state.turn_mtp_counts = [0] * len(_state.turn_mtp_counts)
        ckpt = getattr(_executor, "_reasoning_checkpoint", None)
        if isinstance(ckpt, dict):
            ckpt["mtp_seq"] = 0
            ckpt["mtp_seq_cpu"] = 0
        ev_mtp = 0
    if end == n_turns:
        # The last reply was discarded, including its not-yet-prefilled tail.
        _state.pending_close = False
        _state.pending_tail = None
        _state.pending_closed_by_reply = False
    assert _state.req.pos == _state.system_prefix + sum(_state.turn_kv_counts)
    _emit({"event": "reasoning_slide", "start": start, "turns_removed": count,
           "evict_count": ev_count, "rope_count": ev_rope, "mtp_count": ev_mtp,
           "kv_after": _state.req.pos, "cached_turns": len(_state.turn_kv_counts)})


def _action_frames_over_window() -> int:
    """Completed action frames that must slide out so the next request holds at
    most --action-window-frames frames, including its own."""
    context = _state.reasoning_context
    if context is None:
        return 0
    return max(0, context.action_frames - (_action_window_frames - 1))


def _slide_action_window() -> int:
    """Evict the oldest cached action frames beyond --action-window-frames.

    KV and MTP spans are removed and the surviving keys are spun back; the GDN
    recurrent state is kept, exactly as --no-reasoning evicts.  The next thought
    restores the clean checkpoint and drops the remaining frames.
    """
    excess = _action_frames_over_window()
    if not excess:
        return 0
    context = _state.reasoning_context
    prefix = _state.reasoning_prefix_turns
    if len(_state.turn_kv_counts) != prefix + context.action_frames:
        raise RuntimeError(
            f"Cached turns ({len(_state.turn_kv_counts)}) != reasoning prefix ({prefix}) "
            f"+ action frames ({context.action_frames})")
    _slide_reasoning_turns(prefix, excess)
    context.drop_oldest_actions(excess)
    _state.history = context.messages
    return excess


def _clear_action_frames(source: str = "action_clear") -> int:
    """Drop all cached action frames and restore the clean GDN/cursor checkpoint."""
    prefix = _state.reasoning_prefix_turns
    n_turns = len(_state.turn_kv_counts)
    if prefix > n_turns:
        raise RuntimeError(f"Reasoning prefix turns ({prefix}) exceed cached turns ({n_turns})")
    dropped = n_turns - prefix
    _executor.restore_reasoning_state(_state.req)
    del _state.turn_kv_counts[prefix:]
    del _state.turn_rope_counts[prefix:]
    del _state.turn_mtp_counts[prefix:]
    _state.pending_close = False
    _state.pending_tail = None
    _state.pending_closed_by_reply = False
    assert _state.req.pos == _state.system_prefix + sum(_state.turn_kv_counts)
    _emit({
        "event": "clear_action_frames",
        "source": source,
        "actions_cleared": dropped,
        "prefix_turns": prefix,
        "kv_after": _state.req.pos,
        "rope_after": _state.req.rope_pos,
    })
    return dropped


def _compact_reasoning() -> None:
    """Fold a new thought into the reasoning prefix: clear actions, prefill R_new, slide oldest, checkpoint."""
    pending = _state.pending_reasoning_turn
    _state.pending_reasoning_turn = None
    actions_cleared = _clear_action_frames(source="reasoning_new_thought")
    if _reasoning_history_rounds <= 0 or pending is None:
        _state.reasoning_prefix_turns = len(_state.turn_kv_counts)
        _executor.snapshot_reasoning_state(_state.req)
        return
    user_msg, content, cached_vis = pending
    r_ids, r_pv, r_thw = _tokenise_turn_pair(user_msg, content, cached_vision=cached_vis)
    n_tok = int(r_ids.shape[1])
    # Slide oldest reasoning turn(s) before prefill only when needed to stay inside max_len.
    if _state.req.pos + n_tok > _executor.max_len and _state.turn_kv_counts:
        pre_excess = min(len(_state.turn_kv_counts),
                         max(1, len(_state.turn_kv_counts) - _reasoning_history_rounds + 1))
        _slide_reasoning_turns(0, pre_excess)
        while _state.turn_kv_counts and _state.req.pos + n_tok > _executor.max_len:
            _slide_reasoning_turns(0, 1)
    if _state.req.pos + n_tok > _executor.max_len:
        raise RuntimeError(
            f"Compacted reasoning turn ({n_tok} tokens at pos {_state.req.pos}) exceeds max_len={_executor.max_len}"
        )
    kv_before = _state.req.pos
    rope_before = _state.req.rope_pos
    mtp_before = getattr(_executor, "_mtp_seq_cpu", None)
    if mtp_before is None:
        mtp_before = _executor.mtp_seq.item()
    _executor._next_prefill_mtp_cap = 256
    _executor._next_prefill_skip_lm_head = True
    _executor._next_prefill_vision_embeds = (
        cached_vis[0] if (cached_vis is not None and r_pv is None and r_thw is not None) else None
    )
    try:
        _executor.prefill(_state.req, r_ids, pixel_values=r_pv, grid_thw=r_thw)
    finally:
        _executor._next_prefill_mtp_cap = None
        _executor._next_prefill_skip_lm_head = False
        _executor._next_prefill_vision_embeds = None
    _executor._mtp_prefill_pending = False
    _executor._prev_mtp_logits = None
    _executor._step_kv_rows = 0
    mtp_after = getattr(_executor, "_mtp_seq_cpu", None)
    if mtp_after is None:
        mtp_after = _executor.mtp_seq.item()
    _state.turn_kv_counts.append(_state.req.pos - kv_before)
    _state.turn_rope_counts.append(_state.req.rope_pos - rope_before)
    _state.turn_mtp_counts.append(mtp_after - mtp_before)
    expired = max(0, len(_state.turn_kv_counts) - _reasoning_history_rounds)
    if expired > 0:
        _slide_reasoning_turns(0, expired)
    context = _state.reasoning_context
    if context is not None and len(context.reasoning) > len(_state.turn_kv_counts):
        del context.reasoning[:len(context.reasoning) - len(_state.turn_kv_counts)]
        _state.history = context.messages
    _state.reasoning_prefix_turns = len(_state.turn_kv_counts)
    assert _state.req.pos == _state.system_prefix + sum(_state.turn_kv_counts)
    _executor.snapshot_reasoning_state(_state.req)
    _emit({
        "event": "reasoning_compact",
        "reasoning": _reasoning,
        "actions_cleared": actions_cleared,
        "prefilled_tokens": n_tok,
        "slides": expired,
        "prefix_turns": _state.reasoning_prefix_turns,
        "kv_after": _state.req.pos,
        "rope_after": _state.req.rope_pos,
    })


def _record_history(user_message: dict, reply: str) -> None:
    """Publish a completed turn to server-owned history, for both API modes.

    Streaming used to skip this entirely: the turn's KV was written but never
    recorded, so the next non-streaming request saw fewer history turns than
    cached turns and _prepare_chat evicted real context to match.

    <|im_end|> is the chat envelope, not assistant content.  apply_chat_template
    re-adds it whenever history is re-templated (cold start, --stateless), so
    storing it here would double it.

    Reasoning mode only records the turn and its boundary here; the cache work happens in
    _advance_context_window, possibly after the response is sent.
    """
    if _reasoning:
        if _state.reasoning_context is None:
            _state.reasoning_context = ReasoningHistory(_reasoning_history_rounds)
        context = _state.reasoning_context
        _state.reasoning_boundary = context.append_turn(user_message, reply)
        if _state.reasoning_boundary == "reasoning_new_thought":
            # Reuse this turn's vision embeddings when compacting it into the
            # reasoning prefix, so the frame is not re-encoded.
            vis_cached = getattr(_executor, "_last_turn_vision", None)
            _state.pending_reasoning_turn = (
                user_message if vis_cached is not None else copy.deepcopy(user_message),
                reply.removesuffix("<|im_end|>"),
                vis_cached,
            )
        else:
            _state.pending_reasoning_turn = None
        _state.history = context.messages
        return
    _state.history.append(copy.deepcopy(user_message))
    _state.history.append({"role": "assistant",
                           "content": reply.removesuffix("<|im_end|>")})


def _reasoning_messages(messages: list[dict]) -> list[dict]:
    """Rebuild from live state after a reset instead of reusing a stale snapshot."""
    system = messages[:1] if messages and messages[0]["role"] == "system" else []
    # Shallow list copy avoids cloning historical base64 image dicts every turn.
    return system + list(_state.history) + [copy.deepcopy(messages[-1])]


def _reset_reasoning_segment() -> None:
    """On KV pressure, drop action frames first, then the oldest reasoning round."""
    context = _state.reasoning_context
    if len(_state.turn_kv_counts) > _state.reasoning_prefix_turns:
        _clear_action_frames(source="overflow")
        if context is not None:
            context.clear_continuous()
            _state.history = context.messages
    elif _state.reasoning_prefix_turns > 0:
        _executor.restore_reasoning_state(_state.req)
        _slide_reasoning_turns(0, 1)
        _state.reasoning_prefix_turns -= 1
        if getattr(_executor, "_tp2_coord", None) is not None:
            _executor.snapshot_reasoning_state(_state.req)
        else:
            ckpt = getattr(_executor, "_reasoning_checkpoint", None)
            if ckpt is not None:
                ckpt["pos"] = int(_state.req.pos)
                ckpt["rope_pos"] = int(_state.req.rope_pos)
                ckpt["kv_seq"] = int(_executor.kv_seq.item())
                ckpt["mtp_seq"] = int(_executor.mtp_seq.item())
                ckpt["mtp_seq_cpu"] = int(getattr(_executor, "_mtp_seq_cpu", ckpt["mtp_seq"]))
        if context is not None and context.reasoning:
            del context.reasoning[0]
            _state.history = context.messages
    elif not _state.context_initialized and context is not None and context.reasoning:
        del context.reasoning[0]
        _state.history = context.messages
    _state.reasoning_boundary = None
    _state.pending_reasoning_turn = None


def _snapshot_reasoning_context(allow_images: bool | None = None) -> dict:
    """The sparse prefix actually used for this inference, before its reply.

    Raw base64 image payloads are stripped to lightweight image_ref placeholders
    by default so include_reasoning_context=true responses stay compact (< 8 KiB).
    """
    context = _state.reasoning_context
    keep_images = (
        bool(allow_images)
        if allow_images is not None
        else bool(getattr(_state, "_include_reasoning_context_images", False))
    )
    if context is None:
        history = []
    elif keep_images:
        history = copy.deepcopy(context.reasoning)
    else:
        def _image_url_bytes(part: dict) -> int:
            raw = part.get("image_url", "")
            url = raw.get("url", "") if isinstance(raw, dict) else (raw or "")
            if not isinstance(url, str):
                return 0
            if ";base64," in url:
                b64 = url.split(";base64,", 1)[1].strip()
                n = len(b64)
                pad = 2 if b64.endswith("==") else (1 if b64.endswith("=") else 0)
                return max(0, (n * 3) // 4 - pad)
            return len(url) if url.isascii() else len(url.encode("utf-8"))

        history = []
        for turn_idx, pair in enumerate(context.reasoning):
            sanitized_pair = []
            for msg in pair:
                content = msg.get("content")
                if isinstance(content, list):
                    parts = []
                    for part in content:
                        if isinstance(part, dict) and part.get("type") == "image_url":
                            parts.append({
                                "type": "image_ref",
                                "turn": turn_idx,
                                "bytes": _image_url_bytes(part),
                            })
                        else:
                            parts.append(copy.deepcopy(part))
                    sanitized_pair.append({**msg, "content": parts})
                else:
                    sanitized_pair.append(dict(msg))
            history.append(sanitized_pair)
    return {
        "history": history,
        "reasoning_history_rounds": _reasoning_history_rounds,
        "action_frames_before_current": context.action_frames if context is not None else 0,
        "action_window_frames": _action_window_frames,
    }


def _handle_chat(messages: list[dict], max_tokens: int, parse_ms: float = 0.0, action_only: bool = False) -> tuple[str, dict]:
    """Returns (reply, log_extras) — log_extras is merged into the request event."""
    _check_idle_reset()
    if _stateless:
        _do_reset(source="stateless")
    if _reasoning:
        messages = _reasoning_messages(messages)
    while True:
        try:
            return (_run_turn(messages, max_tokens, parse_ms, action_only=True)
                    if action_only else _run_turn(messages, max_tokens, parse_ms))
        except _KVOverflow:
            if _reasoning:
                # Free space step by step and retry against the shrunk history.
                _reset_reasoning_segment()
                messages = _reasoning_messages(messages)
                continue
            _do_reset(source="overflow")
            return (_run_turn(_cold_messages(messages), max_tokens, parse_ms, action_only=True)
                    if action_only else _run_turn(_cold_messages(messages), max_tokens, parse_ms))


def _run_turn(messages: list[dict], max_tokens: int, parse_ms: float, action_only: bool = False) -> tuple[str, dict]:
    """One prepare + prefill + decode attempt.  May raise _KVOverflow."""
    # Capture baseline AFTER reset so logged kv_before/pos_before reflect the actual start.
    kv_before  = _state.req.pos
    pos_before = _state.req.pos
    n_cached   = len(_state.turn_kv_counts)
    t_prep = time.perf_counter()
    prefill_msgs, images, image_wh, n_evicted, cold_start = _prepare_chat(messages)
    reasoning_snapshot = (_snapshot_reasoning_context()
                          if getattr(_state, "_include_reasoning_context", False)
                          and _reasoning else None)
    prepare_ms = (time.perf_counter() - t_prep) * 1000
    force_thinking = False if action_only else _should_force_thinking()
    if action_only:
        reply, net_kv, timing = _prefill_and_decode(
            prefill_msgs, images, max_tokens, image_wh,
            force_thinking=force_thinking, action_only=True,
        )
    else:
        reply, net_kv, timing = _prefill_and_decode(
            prefill_msgs, images, max_tokens, image_wh,
            force_thinking=force_thinking,
        )
    _record_thinking_result(timing["started_thinking"])
    timing["steps_since_thinking"] = _state.steps_since_thinking
    if reasoning_snapshot is not None:
        timing["reasoning_context"] = reasoning_snapshot
    # The system prefix is text-only, so it spans the same count in both spaces.
    kv_delta   = _state.req.pos - _state.system_prefix - sum(_state.turn_kv_counts)
    rope_delta = _state.req.rope_pos - _state.system_prefix - sum(_state.turn_rope_counts)
    kv_delta, rope_delta = _account_pending_close(kv_delta, rope_delta,
                                                  timing.pop("carried_prev"))
    _state.turn_kv_counts.append(kv_delta)
    _state.turn_rope_counts.append(rope_delta)
    # No system-prefix subtraction and no carried-close adjustment here: the MTP
    # cache summarises draft steps, not prompt tokens, so a cold start's entries
    # belong to the turn that produced them like any other turn's.
    _state.turn_mtp_counts.append(timing.pop("net_mtp"))
    assert _state.req.pos == _state.system_prefix + sum(_state.turn_kv_counts)
    _state.total_turns  += 1
    _state.episode_turns += 1
    _state.last_request_ts = time.time()
    return reply, {**timing, "cold_start": cold_start, "n_evicted": n_evicted,
                   "kv_before": kv_before, "pos_before": pos_before, "n_cached": n_cached,
                   "parse_ms": round(parse_ms, 1), "prepare_ms": round(prepare_ms, 1)}


def _stream_checked_reasoning(messages, max_tokens, base, parse_ms, action_only=False):
    """Buffer the validated turn so rejected thoughts never reach SSE clients.

    The caller holds _inference_lock. Share the regular decode path to keep
    retry, cache bookkeeping and history publication identical for both APIs.
    """
    def sse(obj):
        return (f"data: {json.dumps(obj)}\n\n").encode()

    started = time.perf_counter()
    reply, extras = _handle_chat(messages, max_tokens, parse_ms=parse_ms, action_only=action_only)
    _record_history(messages[-1], reply)
    turn_idx = _state.episode_turns
    cycle_reset = _advance_context_window()
    # The context snapshot can contain image payloads; keep it out of JSONL.
    log_extras = {key: value for key, value in extras.items() if key != "reasoning_context"}
    pos_before = log_extras.pop("pos_before")
    _emit({**log_extras, "event": "request", "turn": turn_idx, "stream": True,
           "stream_buffered": True, "reasoning": _reasoning,
           "cycle_reset": cycle_reset,
           "n_history": max(0, sum(m["role"] == "user" for m in messages) - 1),
           "has_image": extras["image_wh"] is not None,
           "kv_after": _executor.kv_seq.item(), "req_pos_before": pos_before,
           "req_pos_after": _state.req.pos, "mtp_seq": _executor.mtp_seq.item(),
           "system_prefix": _state.system_prefix, "max_tokens": max_tokens,
           "total_ms": round((time.perf_counter() - started) * 1000, 1)})
    yield sse({**base, "choices": [{"index": 0,
        "delta": {"role": "assistant", "content": reply}, "finish_reason": None}]})
    yield sse({**base, "choices": [{"index": 0, "delta": {}, "finish_reason": extras.get("finish_reason", "stop")}],
               "usage": {"prompt_tokens": extras["n_prefill_tok"],
                         "completion_tokens": extras["n_generated"],
                         "total_tokens": extras["n_prefill_tok"] + extras["n_generated"]}})
    yield b"data: [DONE]\n\n"


def _stream_chat_sync(
    messages: list[dict],
    max_tokens: int,
    cid: str,
    model_name: str,
    parse_ms: float = 0.0,
    predecoded: dict | None = None,
    release_slot: bool = False,
    action_only: bool = False,
):
    """Sync generator yielding SSE bytes. FastAPI runs this in a thread pool.

    Always buffers and validates the complete turn via _stream_checked_reasoning
    before yielding chunks, so malformed thoughts/actions never reach clients and
    client disconnects (GeneratorExit) cannot leave half-written KV/GDN state.
    """
    def _sse(obj: dict) -> bytes:
        return (f"data: {json.dumps(obj)}\n\n").encode()

    base = {"id": cid, "object": "chat.completion.chunk",
            "created": int(time.time()), "model": model_name}

    try:
        with _inference_lock:
            _drain_pending_context_compact_locked()
            _predecoded_tls.entry = predecoded
            try:
                if action_only:
                    try:
                        validate_clean_history(_state.history)
                    except ActionOnlyViolation as exc:
                        raise HTTPException(status_code=409, detail=str(exc)) from exc
                yield from _stream_checked_reasoning(messages, max_tokens, base, parse_ms,
                                                     action_only=action_only)
            except HTTPException as exc:
                yield _sse({"error": {"message": exc.detail, "code": exc.status_code}})
                yield b"data: [DONE]\n\n"
            except Exception as exc:
                _emit({"event": "error", "exc_type": type(exc).__name__,
                       "msg": str(exc), "tb": traceback.format_exc(), "stream": True})
                yield _sse({"error": {"message": f"{type(exc).__name__}: {exc}", "code": 500}})
                yield b"data: [DONE]\n\n"
            finally:
                _predecoded_tls.entry = None
                _executor.set_action_only(False)
    finally:
        if release_slot and _request_slot_lock.locked():
            _request_slot_lock.release()


# ── FastAPI app ────────────────────────────────────────────────────────────────

app = FastAPI()


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    t_parse = time.perf_counter()
    request_id = request.headers.get("x-evaluation-request-id", "")[:128]
    raw_body = await request.body()
    body_ready = time.perf_counter()
    json_cpu_start = time.thread_time()
    body = json.loads(raw_body)
    json_cpu_ms = (time.thread_time() - json_cpu_start) * 1000
    json_ready = time.perf_counter()
    parse_ms = (json_ready - t_parse) * 1000
    transport_timing = {
        "body_receive_ms": round((body_ready - t_parse) * 1000, 3),
        "json_decode_ms": round((json_ready - body_ready) * 1000, 3),
        "json_decode_thread_cpu_ms": round(json_cpu_ms, 3),
        "request_bytes": len(raw_body),
    }
    try:
        # Without reasoning every request is action-only; with it, clients opt in per request.
        action_only = parse_action_only(body) or not _reasoning
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    client_msgs = body.get("messages", [])
    sys_end     = 1 if (client_msgs and client_msgs[0]["role"] == "system") else 0
    sys_msgs    = client_msgs[:sys_end]
    cur_user    = client_msgs[-1] if client_msgs else {}
    include_ctx = bool(body.get("include_reasoning_context"))
    allow_ctx_images = (
        body.get("include_reasoning_context_images") is True
        and config.get_bool("ALLOW_CONTEXT_IMAGE_ECHO")
    )

    raw_max_tokens = body.get("max_completion_tokens")
    if raw_max_tokens is None:
        raw_max_tokens = body.get("max_tokens")
    if raw_max_tokens is None:
        max_tokens = 512
    else:
        if type(raw_max_tokens) is bool:
            raise HTTPException(status_code=400, detail="max_tokens must be a positive integer")
        try:
            max_tokens = int(raw_max_tokens)
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail="max_tokens must be a positive integer") from exc
        if max_tokens < 1:
            raise HTTPException(status_code=400, detail="max_tokens must be >= 1")
    output_cap = config.get_int("SERVER_MAX_OUTPUT_TOKENS")
    if output_cap > 0:
        max_tokens = min(max_tokens, output_cap)
    stream     = bool(body.get("stream", False))
    model_name = os.path.basename(MODEL_PATH)
    cid        = f"chatcmpl-{uuid.uuid4().hex}"

    if not _request_slot_lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="Model inference slot is busy")

    if stream:
        try:
            predecoded = await _predecode_user_image_maybe_async(cur_user)

            def _prepare_stream_messages():
                with _inference_lock:
                    _drain_pending_context_compact_locked()
                    # Shallow list copy on server-owned history avoids deep-copying prior base64 turns.
                    return sys_msgs + list(_state.history) + [copy.deepcopy(cur_user)]

            messages = await asyncio.to_thread(_prepare_stream_messages)
            async def _stream_chat_async():
                try:
                    chunks = await asyncio.to_thread(
                        lambda: list(_stream_chat_sync(
                            messages, max_tokens, cid, model_name,
                            parse_ms=parse_ms, predecoded=predecoded, release_slot=False,
                            action_only=action_only,
                        ))
                    )
                    for chunk in chunks:
                        yield chunk
                finally:
                    if _request_slot_lock.locked():
                        _request_slot_lock.release()

            return StreamingResponse(
                _stream_chat_async(),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )
        except BaseException:
            if _request_slot_lock.locked():
                _request_slot_lock.release()
            raise

    t0 = time.perf_counter()
    try:
        predecoded = await _predecode_user_image_maybe_async(cur_user)
        image_predecode_ms = (time.perf_counter() - t0) * 1000

        def _run_nonstreaming_locked():
            bg_task_local = None
            with _inference_lock:
                _drain_pending_context_compact_locked()
                if action_only:
                    try:
                        validate_clean_history(_state.history)
                    except ActionOnlyViolation as exc:
                        raise HTTPException(status_code=409, detail=str(exc)) from exc
                # Shallow list copy on server-owned history avoids deep-copying prior base64 turns;
                # _tokenise deep-copies only the active prefill messages before template normalization.
                messages  = sys_msgs + list(_state.history) + [cur_user]
                n_history = max(0, sum(1 for m in messages if m["role"] == "user") - 1)
                try:
                    _predecoded_tls.entry = predecoded
                    _state._include_reasoning_context = include_ctx
                    _state._include_reasoning_context_images = allow_ctx_images
                    try:
                        reply_local, extras_local = _handle_chat(
                            messages, max_tokens, parse_ms=parse_ms, action_only=action_only
                        )
                    finally:
                        _predecoded_tls.entry = None
                        _state._include_reasoning_context = False
                        _state._include_reasoning_context_images = False
                        _executor.set_action_only(False)
                    _record_history(cur_user, reply_local)
                    turn_idx = _state.episode_turns
                    # Compaction and MTP trimming run after the response is sent.
                    defer_compact = (
                        _async_context_compact_enabled()
                        and _reasoning
                        and (_state.reasoning_boundary is not None
                             or _action_frames_over_window() > 0
                             or _needs_mtp_trim())
                    )
                    if defer_compact:
                        cycle_reset = False
                    else:
                        cycle_reset = _advance_context_window()
                    kv_before      = extras_local.pop("kv_before")
                    pos_before     = extras_local.pop("pos_before")
                    n_cached       = extras_local.pop("n_cached")
                    req_pos_after  = _state.req.pos
                    rope_pos_after = _state.req.rope_pos
                    kv_after       = req_pos_after if defer_compact else _executor.kv_seq.item()
                    _mtp_cpu_now   = getattr(_executor, "_mtp_seq_cpu", None)
                    mtp_seq_after  = _mtp_cpu_now if (defer_compact and _mtp_cpu_now is not None) else _executor.mtp_seq.item()
                    sys_prefix_now = _state.system_prefix
                    total_ms_local = (time.perf_counter() - t0) * 1000
                    _emit({
                        "event":          "request",
                        "request_id":     request_id,
                        "generated_token_ids": extras_local.get("generated_token_ids"),
                        "mtp_phase_metrics": extras_local.get("mtp_phase_metrics"),
                        "phase_decode_timing": extras_local.get("phase_decode_timing"),
                        "turn":           turn_idx,
                        "stream":         False,
                        "reasoning": _reasoning,
                        "cycle_reset":    cycle_reset,
                        "async_context_compact_deferred": defer_compact,
                        "n_history":      n_history,
                        "n_cached":       n_cached,
                        "n_prefill_tok":  extras_local["n_prefill_tok"],
                        "n_image_tok":    extras_local["n_image_tok"],
                        "n_generated":    extras_local["n_generated"],
                        "finish_reason":  extras_local.get("finish_reason", "stop"),
                        # kv_after - kv_before must equal n_prefill_tok + n_generated - tail_unbacked.
                        "tail_unbacked":  extras_local["tail_unbacked"],
                        "n_evicted":      extras_local["n_evicted"],
                        "cold_start":     extras_local["cold_start"],
                        "has_image":      extras_local["image_wh"] is not None,
                        "image_wh":       extras_local["image_wh"],
                        "kv_before":      kv_before,
                        "kv_after":       kv_after,
                        "req_pos_before": pos_before,
                        "req_pos_after":  req_pos_after,
                        "rope_pos_after": rope_pos_after,
                        "mtp_seq":        mtp_seq_after,
                        "system_prefix":  sys_prefix_now,
                        "max_tokens":     max_tokens,
                        "forced_thinking": extras_local["forced_thinking"],
                        "started_thinking": extras_local["started_thinking"],
                        "steps_since_thinking": extras_local["steps_since_thinking"],
                        "accept_rate":       extras_local["accept_rate"],
                        "slot_accept_rates": extras_local["slot_accept_rates"],
                        "n_steps":           extras_local["n_steps"],
                        "decode_steps":      extras_local.get("decode_steps", 0),
                        "emitted_tokens":    extras_local.get("emitted_tokens", max(extras_local["n_generated"] - 1, 0)),
                        "image_predecode_ms": round(image_predecode_ms, 4),
                        "parse_ms":       extras_local["parse_ms"],
                        "prepare_ms":     extras_local["prepare_ms"],
                        "preprocess_ms":  extras_local["preprocess_ms"],
                        "prefill_ms":     extras_local["prefill_ms"],
                        "decode_ms":      extras_local["decode_ms"],
                        "close_ms":       extras_local["close_ms"],
                        "gpu_wall_ms":    extras_local.get("gpu_wall_ms", 0.0),
                        "total_ms":       round(total_ms_local, 1),
                        "decoder_policy": extras_local.get("decoder_policy"),
                        "decode_guard":   extras_local.get("decode_guard"),
                        "reply_chars":    len(reply_local),
                        "reply_preview":  reply_local[:80],
                    })
                    if defer_compact:
                        hot_cpu = _current_cpu_id()

                        def _run_deferred_compact(tid=turn_idx, _hot_cpu=hot_cpu):
                            prev_affinity = _inherit_hot_cpu_affinity(_hot_cpu)
                            try:
                                tc0 = time.perf_counter()
                                with torch.inference_mode():
                                    did_refresh = _advance_context_window()
                                    mtp_trimmed = False if did_refresh else _trim_mtp_cache()
                                    _cuda_sync()
                                compact_ms = (time.perf_counter() - tc0) * 1000.0
                                _state.last_compact_error = None
                                _emit({
                                    "event": "async_context_compact",
                                    "turn": tid,
                                    "cycle_reset": did_refresh,
                                    "mtp_trimmed": mtp_trimmed,
                                    "compact_ms": round(compact_ms, 2),
                                    "kv_after": _executor.kv_seq.item(),
                                    "req_pos_after": _state.req.pos,
                                    "rope_pos_after": _state.req.rope_pos,
                                    "mtp_seq": _executor.mtp_seq.item(),
                                })
                                if getattr(_executor, "_tp2_coord", None) is not None and did_refresh:
                                    _refresh_tp2_health_cache_locked()
                            except Exception as exc:
                                err_info = {
                                    "event": "async_compact_error",
                                    "turn": tid,
                                    "exc_type": type(exc).__name__,
                                    "msg": str(exc),
                                    "tb": traceback.format_exc(),
                                }
                                _state.last_compact_error = {
                                    "turn": tid,
                                    "exc_type": type(exc).__name__,
                                    "msg": str(exc),
                                }
                                _emit(err_info)
                                print(
                                    f"[async_compact_error] turn={tid} {type(exc).__name__}: {exc}",
                                    file=sys.stderr,
                                    flush=True,
                                )
                            finally:
                                _restore_cpu_affinity(prev_affinity)
                        _state.pending_compact_fn = _run_deferred_compact
                        bg_task_local = BackgroundTask(_schedule_context_compact)
                    return reply_local, extras_local, total_ms_local, bg_task_local
                except HTTPException:
                    raise
                except Exception as exc:
                    _emit({
                        "event":        "error",
                        "exc_type":     type(exc).__name__,
                        "msg":          str(exc),
                        "tb":           traceback.format_exc(),
                        "kv_seq":       _executor.kv_seq.item(),
                        "req_pos":      _state.req.pos,
                        "cached_turns": len(_state.turn_kv_counts),
                        "total_turns":  _state.total_turns,
                    })
                    raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}") from exc

        reply, extras, total_ms, bg_task = await asyncio.to_thread(_run_nonstreaming_locked)
    finally:
        if _request_slot_lock.locked():
            _request_slot_lock.release()

    response_body = {
        "id":      cid,
        "object":  "chat.completion",
        "created": int(time.time()),
        "model":   model_name,
        "choices": [{
            "index":         0,
            "message":       {"role": "assistant", "content": reply},
            "finish_reason": extras.get("finish_reason", "stop"),
        }],
        "usage": {
            "prompt_tokens":     extras["n_prefill_tok"],
            "completion_tokens": extras["n_generated"],
            "total_tokens":      extras["n_prefill_tok"] + extras["n_generated"],
        },
        "_latency_ms": round(total_ms, 1),
        "_gpu_wall_ms": extras.get("gpu_wall_ms", 0.0),
    }
    if action_only and extras.get("decoder_policy") is not None:
        response_body["decoder_policy"] = extras["decoder_policy"]
    if include_ctx and _reasoning:
        response_body["reasoning_context"] = extras["reasoning_context"]
    serialize_start = time.perf_counter()
    response = JSONResponse(response_body, background=bg_task)
    transport_timing.update(
        response_json_encode_ms=round((time.perf_counter() - serialize_start) * 1000, 3),
        response_bytes=len(response.body),
        server_total_ms=round(total_ms, 3),
        handler_before_response_ms=round((time.perf_counter() - t_parse) * 1000, 3),
    )
    response.headers["X-Evaluation-Timing"] = json.dumps(transport_timing, separators=(",", ":"))
    response.headers["X-Evaluation-Request-Id"] = request_id
    return response


@app.post("/reset")
async def reset():
    if not _request_slot_lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="Model inference slot is busy")

    def _run_reset_locked():
        with _inference_lock:
            _drain_pending_context_compact_locked()
            _do_reset(source="api")
            _refresh_tp2_health_cache_locked()

    try:
        await asyncio.to_thread(_run_reset_locked)
    finally:
        if _request_slot_lock.locked():
            _request_slot_lock.release()
    return {"status": "ok", "kv_seq": 0, "cached_turns": 0}


@app.get("/health")
async def health():
    lock = _inference_lock
    slot_busy = _request_slot_lock.locked()
    lock_acquired = False if slot_busy else lock.acquire(blocking=False)
    busy = not lock_acquired
    try:
        action_top_p = float(getattr(_executor, "action_top_p", 1.0))
        reasoning_temp = float(getattr(_executor, "reasoning_temperature", 1.0))
        action_temp = float(getattr(_executor, "action_temperature", 1.0))
        mtp_local_prefill = config.get_bool("MTP_LOCAL_PREFILL")
        mtp_local_max_tokens = config.get_int("MTP_LOCAL_MAX_CHUNK")
        phase_adaptive_draft = config.get_bool("PHASE_ADAPTIVE_DRAFT")
        action_grammar_on = getattr(_executor, "action_grammar", None) is not None
        async_compact_on = _async_context_compact_enabled()
        mtp_hops = int(getattr(_executor, "mtp_reasoning_hops", config.get_int("MTP_REASONING_HOPS")))
        _ex_w = getattr(_executor, "w", None)
        _jit_health = triton_jit_guard.health_fields()
        _tp2_coord = getattr(_executor, "_tp2_coord", None)
        if _tp2_coord is not None:
            snap = None
            if lock_acquired and _state.pending_compact_fn is None:
                snap = _refresh_tp2_health_cache_locked()
            else:
                snap = _tp2_health_cache
            if snap is not None:
                _r1_jit = snap["r1_jit"]
                _jit_health = {
                    "post_warmup_jit_compiles": int(_jit_health["post_warmup_jit_compiles"]) + int(_r1_jit["post_warmup_jit_compiles"]),
                    "post_warmup_new_specializations": int(_jit_health["post_warmup_new_specializations"]) + int(_r1_jit["post_warmup_new_specializations"]),
                    "post_warmup_jit_events": list(_jit_health["post_warmup_jit_events"]) + list(_r1_jit["post_warmup_jit_events"]),
                    "strict_no_post_warmup_jit": bool(_jit_health["strict_no_post_warmup_jit"] and _r1_jit["strict"]),
                    "rank1_post_warmup_new_specializations": snap["rank1_post_warmup_new_specializations"],
                    "rank1_post_warmup_jit_compiles": snap["rank1_post_warmup_jit_compiles"],
                    "rank1_kv_seq": snap["rank1_kv_seq"],
                    "rank1_phase": snap["rank1_phase"],
                    "rank1_gdn_finite": snap["rank1_gdn_finite"],
                    "tp2_consensus_ok": snap["tp2_consensus_ok"],
                }
        req_pos_val = _state.req.pos
        if busy:
            kv_seq_val = req_pos_val
            mtp_seq_val = int(getattr(_executor, "_mtp_seq_cpu", sum(getattr(_state, "turn_mtp_counts", []))))
        else:
            kv_seq_val = _executor.kv_seq.item()
            mtp_seq_val = _executor.mtp_seq.item()
        return {
            "status":        "ok",
            "engine":        ENGINE,
            "busy":          busy,
            "action_only_supported": True,
            "action_only_protocol_version": ACTION_ONLY_PROTOCOL_VERSION,
            "action_only_streaming_supported": True,
            "action_only_forbidden_markers": list(FORBIDDEN_MARKERS),
            "action_format_guard_enabled": _action_format_guard_enabled(),
            "max_decode_retries": _max_decode_retries(),
            "last_compact_error": getattr(_state, "last_compact_error", None),
            "max_output_tokens": config.get_int("SERVER_MAX_OUTPUT_TOKENS") or None,
            "reasoning_temperature": _executor.reasoning_temperature,
            "reasoning_top_p": _executor.reasoning_top_p,
            "action_temperature": _executor.action_temperature,
            "action_top_p": action_top_p,
            "reasoning_temp": reasoning_temp,
            "action_temp": action_temp,
            "mtp_post_norm": True,
            "mtp_phase_metrics_enabled": True,
            "phase_decode_timing_enabled": True,
            "mtp_rollback": getattr(engine, "MTP_ROLLBACK", True),
            "mtp_local_max_chunk": getattr(engine, "MTP_LOCAL_MAX_CHUNK", 1024),
            "mtp_reasoning_temperature": getattr(engine, "MTP_REASONING_TEMPERATURE", 1.0),
            "mtp_action_temperature": getattr(engine, "MTP_ACTION_TEMPERATURE", 1.0),
            "draft_vocab_count": (
                len(_ex_w.draft_ids) if getattr(_ex_w, "draft_ids", None) is not None else 0
            ),
            "reasoning_draft_vocab_count": (
                len(_ex_w.reason_draft_ids)
                if getattr(_ex_w, "reason_draft_ids", None) is not None
                else getattr(engine, "VOCAB", 248320)
            ),
            "full_vocab_count": getattr(engine, "VOCAB", 248320),
            "grammar_sparse_head": bool(getattr(getattr(_executor, "action_grammar", None), "sparse_head", False)),
            "mtp_action_grammar": bool(getattr(_executor, "mtp_action_grammar", False)),
            "arch_name": getattr(getattr(_executor, "arch", None), "arch_name", "unknown"),
            "tp_size": int(getattr(_executor, "tp_size", 1)),
            "tp_rank": int(getattr(_executor, "tp_rank", 0)),
            "tp2_nv12_p2p": bool(getattr(_executor, "tp_ctx", None) is not None),
            "kv_backend": getattr(getattr(_executor, "kv_backend", None), "kind", "paged_fp8"),
            "decode_nsplit": getattr(getattr(_executor, "arch", None), "decode_nsplit", getattr(engine, "FUSED_DECODE_NSPLIT", 32)),
            "unified_decode_graph": bool(getattr(_executor, "_use_unified_step_graph", False)),
            "fused_fp8_decode": bool(getattr(getattr(_executor, "arch", None), "fused_fp8_decode", False)),
            "vit_fp8_opt": bool(getattr(getattr(_executor, "arch", None), "vit_fp8_opt", False)),
            "sm90_fa3_kv": bool(getattr(_executor, "_use_sm90_fa3_kv", False)),
            "sm90_kv_dtype": getattr(_executor, "_sm90_kv_dtype", "paged_fp8"),
            "sm90_fp8_nsplit": getattr(_executor, "_sm90_fp8_nsplit", None),
            "sm90_vit_opt": bool(getattr(getattr(_executor, "arch", None), "vit_fp8_opt", False)),
            "sm90_unified_decode_graph": bool(getattr(_executor, "_use_unified_step_graph", False)),
            "sm90_fused_fp8_decode": bool(getattr(getattr(_executor, "arch", None), "fused_fp8_decode", False)),
            **_jit_health,
            "jpeg_decoder": "torchvision" if _tv_decode_jpeg is not None else "PIL",
            "mtp_local_prefill": mtp_local_prefill,
            "mtp_local_max_tokens": mtp_local_max_tokens,
            "phase_adaptive_draft": phase_adaptive_draft,
            "action_grammar": action_grammar_on,
            "async_context_compact": async_compact_on,
            "mtp_reasoning_hops": mtp_hops,
            "kv_seq":        kv_seq_val,
            "req_pos":       req_pos_val,
            "mtp_seq":       mtp_seq_val,
            "cached_turns":  len(_state.turn_kv_counts),
            "turn_kv_counts": list(_state.turn_kv_counts),
            "turn_rope_counts": list(_state.turn_rope_counts),
            "turn_mtp_counts": list(_state.turn_mtp_counts),
            "rope_pos":      _state.req.rope_pos,
            "system_prefix": _state.system_prefix,
            "total_turns":   _state.total_turns,
            "episode_turns": _state.episode_turns,
            "steps_since_thinking": _state.steps_since_thinking,
            "force_thinking_steps": _force_thinking_steps,
            "reasoning": _reasoning,
            "reasoning_history_rounds": _reasoning_history_rounds,
            "action_window_frames": _action_window_frames,
            "reasoning_rounds": (len(_state.reasoning_context.reasoning)
                                 if _state.reasoning_context is not None else 0),
            "reasoning_prefix_turns": _state.reasoning_prefix_turns,
            "reasoning_refresh_every": config.get_int("REASONING_REFRESH_EVERY"),
            "reasoning_new_thoughts": _state.reasoning_new_thoughts,
            "action_frames": (_state.reasoning_context.action_frames
                              if _state.reasoning_context is not None else 0),
            "max_len":       _executor.max_len,
            "capacity_left": _executor.max_len - req_pos_val,
        }
    finally:
        if lock_acquired:
            lock.release()


# ── entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host",            default="0.0.0.0")
    parser.add_argument("--port",            type=int, default=8000)
    parser.add_argument("--log-file",        default="server.jsonl",
                        help="Path for structured JSONL log (appended, never truncated)")
    parser.add_argument("--idle-reset-secs", type=float, default=10.0,
                        help="Reset GDN/KV state after this many seconds of inactivity (default: 10; <= 0 disables)")
    parser.add_argument("--stateless",  action="store_true",
                        help="Reset session before every request (baseline eval mode)")
    parser.add_argument("--kv-window", type=int, default=config.get_int("MAX_LEN"),
                        help="Max KV tokens to keep in streaming mode; evict oldest turns above this (default: MAX_LEN, otherwise 131072)")
    parser.add_argument(
        "--reasoning", action=argparse.BooleanOptionalAction, default=True,
        help=(
            "Let the model think (default). Up to --reasoning-history-rounds thought "
            "rounds are kept as a protected prefix with a clean GDN checkpoint; action "
            "frames slide within --action-window-frames, and every new thought drops "
            "them all and compacts itself into the prefix. --no-reasoning decodes every "
            "request action-only and keeps a constant window of the newest frames"
        ),
    )
    parser.add_argument(
        "--action-window-frames", type=int, default=None,
        help=(
            "Frames kept in context, including the current one; older frames slide out "
            "(default: ACTION_WINDOW_FRAMES, otherwise 120 with reasoning and 135 without)"
        ),
    )
    parser.add_argument(
        "--reasoning-history-rounds", type=int, default=None,
        help="Thought rounds retained in the reasoning prefix "
             "(default: REASONING_HISTORY_ROUNDS, otherwise 15); 0 disables history",
    )
    parser.add_argument(
        "--force-thinking-steps", type=int, default=None,
        help=(
            "Force <|thought_start|> on turn N if the preceding N-1 turns did not "
            "start thinking; thinking or a session reset restarts the count. "
            "1 forces every turn; <= 0 disables forced thinking "
            "(default: FORCE_THINKING_STEPS, otherwise 120 in reasoning mode)"
        ),
    )
    parser.add_argument(
        "--run-note",
        default="",
        help=(
            "Free-text label recorded in the startup event (e.g. environment or "
            "client pacing mode)"
        ),
    )
    sampling_settings = (
        "REASONING_TEMPERATURE", "REASONING_TOP_P",
        "ACTION_TEMPERATURE", "ACTION_TOP_P",
    )
    for name in sampling_settings:
        parser.add_argument(
            "--" + name.lower().replace("_", "-"), type=float, default=None,
            help=f"Override {name} (default: {config.get_float(name)}). "
                 + ("Must be in (0, 1]." if name.endswith("TOP_P")
                    else "Must be finite and positive."),
        )
    args = parser.parse_args()
    if not args.reasoning:
        for flag, value in (("--reasoning-history-rounds", args.reasoning_history_rounds),
                            ("--force-thinking-steps", args.force_thinking_steps),
                            ("--reasoning-temperature", args.reasoning_temperature),
                            ("--reasoning-top-p", args.reasoning_top_p)):
            if value is not None:
                parser.error(f"{flag} has no effect with --no-reasoning")
    elif args.stateless:
        parser.error("reasoning mode requires incremental caching; omit --stateless or pass --no-reasoning")
    # 在模型初始化前应用采样参数；子进程也会继承这些设置。
    # Apply sampling overrides before engine initialization, including child workers.
    for name in sampling_settings:
        value = getattr(args, name.lower())
        if value is None:
            continue
        flag = "--" + name.lower().replace("_", "-")
        if not math.isfinite(value) or value <= 0:
            parser.error(f"{flag} must be finite and positive")
        if name.endswith("TOP_P") and value > 1:
            parser.error(f"{flag} must be in (0, 1]")
        os.environ[name] = str(value)
    refresh_every = config.get_int("REASONING_REFRESH_EVERY")
    if refresh_every < 0:
        parser.error("REASONING_REFRESH_EVERY must be a nonnegative integer")
    if args.action_window_frames is None:
        args.action_window_frames = config.get_int("ACTION_WINDOW_FRAMES", 120 if args.reasoning else 135)
    if args.reasoning_history_rounds is None:
        args.reasoning_history_rounds = config.get_int("REASONING_HISTORY_ROUNDS")
    if args.force_thinking_steps is None:
        args.force_thinking_steps = config.get_int("FORCE_THINKING_STEPS") if args.reasoning else -1
    if args.action_window_frames < 1:
        parser.error("--action-window-frames must be >= 1")
    if args.reasoning_history_rounds < 0:
        parser.error("--reasoning-history-rounds must be >= 0")

    global _idle_secs, _kv_window, _stateless
    global _force_thinking_steps, _reasoning, _reasoning_history_rounds
    global _action_window_frames
    _idle_secs         = args.idle_reset_secs
    _kv_window         = args.kv_window
    _stateless         = args.stateless
    _reasoning         = args.reasoning
    _reasoning_history_rounds = args.reasoning_history_rounds
    _force_thinking_steps = args.force_thinking_steps
    _action_window_frames = args.action_window_frames

    _install_log_handlers(args.log_file)
    init_engine()

    _emit({
        "event":      "startup",
        "engine":     ENGINE,
        "attention_backend": engine.ATTENTION_BACKEND,
        "runtime_settings": config.snapshot(),
        "model_path": MODEL_PATH,
        "max_len":    _executor.max_len,
        "mtp_kv_len": _executor.mtp_max_len,
        "mtp_rollback":    engine.MTP_ROLLBACK,
        "arch_name": getattr(getattr(_executor, "arch", None), "arch_name", "unknown"),
        "tp_size": int(getattr(_executor, "tp_size", 1)),
        "tp_rank": int(getattr(_executor, "tp_rank", 0)),
        "tp2_nv12_p2p": bool(getattr(_executor, "tp_ctx", None) is not None),
        "kv_backend": getattr(getattr(_executor, "kv_backend", None), "kind", "paged_fp8"),
        "decode_nsplit": getattr(getattr(_executor, "arch", None), "decode_nsplit", engine.FUSED_DECODE_NSPLIT),
        "fused_decode_nsplit": engine.FUSED_DECODE_NSPLIT,
        "sm90_kv_dtype": getattr(_executor, "_sm90_kv_dtype", "paged_fp8"),
        "sm90_fp8_nsplit": getattr(_executor, "_sm90_fp8_nsplit", None),
        "device":     DEVICE,
        "dtype":      str(DTYPE),
        "host":            args.host,
        "port":            args.port,
        "log_file":        args.log_file,
        "idle_reset_secs": _idle_secs,
        "stateless":       _stateless,
        "reasoning":       _reasoning,
        "reasoning_history_rounds": _reasoning_history_rounds,
        "reasoning_refresh_every": refresh_every,
        "action_window_frames": _action_window_frames,
        "force_thinking_steps": _force_thinking_steps,
        "run_note":        args.run_note,
        "git_commit":      _git_commit(),
        "pid":        os.getpid(),
        **{
            k: triton_jit_guard.snapshot()[k]
            for k in ("warmup_specializations", "warmup_jit_compiles", "strict_no_post_warmup_jit")
        },
    })

    if config.get_bool("VISION_FEATURE_CACHE"):
        from sash.vision_cache import install as install_vision_cache
        install_vision_cache(sys.modules[__name__], engine)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()

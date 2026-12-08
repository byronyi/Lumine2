"""CPU & numeric regression tests for the reasoning-mode (sliding and sawtooth) cache workflow."""
import ast
import copy
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sash.protocol.reasoning_history import ReasoningHistory
from sash.special_tokens import IM_END_ID, NEWLINE_ID, THOUGHT_START_ID
from sash.kernels.kv_backend import ContigBF16Backend
from tests.server_harness import load_server

INFER_PATH = Path(__file__).resolve().parents[1] / "sash" / "engine.py"
# GraphExecutor's cache-editing methods are pure torch; lift just those out of
# engine.py (which needs CUDA kernels to import) into a CPU "Executor" class.
_EXECUTOR_METHODS = {
    "_apply_rope_shift",
    "_spinback_factors",
    "_spin_back",
    "evict_mtp_span",
    "evict_turn_span",
    "reset",
    "_reset_local",
    "_gdn_state_tensors",
    "snapshot_reasoning_state",
    "restore_reasoning_state",
}


def _load_server_ns():
    """server.py (CPU harness) plus a numeric stand-in for GraphExecutor."""
    ns = load_server()
    ns.update({
        "DEVICE": "cpu",
        "DTYPE": torch.float64,
        "ROT_DIMS": 4,
        "RUNTIME_THETA": 10000.0,
        "Req": lambda: SimpleNamespace(pos=0, rope_pos=0),
        "IMAGE_PAD_ID": 99,
        "_ms": 1,
        "_kv_window": 131072,
        "_idle_secs": 10.0,
        "_stateless": False,
        "_force_thinking_steps": -1,
        "_reasoning_history_rounds": 15,
        "_action_window_frames": 120,
        "_reasoning": True,
        "_emit": lambda event: None,
        "_should_force_thinking": lambda: False,
        "_record_thinking_result": lambda started: None,
        "_decode_image": lambda url: (__import__("base64").b64decode(url.split(",", 1)[1]), True),
    })
    infer_tree = ast.parse(INFER_PATH.read_text(encoding="utf-8"))
    exec_cls = next(n for n in infer_tree.body if isinstance(n, ast.ClassDef) and n.name == "GraphExecutor")
    methods = [n for n in exec_cls.body if isinstance(n, ast.FunctionDef) and n.name in _EXECUTOR_METHODS]
    mod = ast.Module(
        body=[ast.ClassDef(name="Executor", bases=[], keywords=[], body=methods, decorator_list=[])],
        type_ignores=[],
    )
    exec(compile(ast.fix_missing_locations(mod), str(INFER_PATH), "exec"), ns)
    return ns


def _make_numeric_executor(ns, max_len=16384, n_layers=2):
    ex = ns["Executor"]()
    ex.max_len = max_len
    ex.mtp_max_len = 256
    ex.kv_seq = torch.tensor([0], dtype=torch.int32)
    ex.mtp_seq = torch.tensor([0], dtype=torch.int32)
    ex._mtp_seq_cpu = 0
    ex._mtp_prefill_pending = False
    ex._prev_mtp_logits = None
    ex._step_kv_rows = 0
    ex._stream_accept_rate = 1.0
    ex._stream_n_steps = 1
    ex.tail_unbacked = False
    ex.set_action_only = lambda enabled: None
    # The float64 contiguous cache below has the KV_CACHE_DTYPE=bf16 layout.
    ex.kv_backend = ContigBF16Backend(SimpleNamespace(decode_nsplit=1), q_heads=1, kv_heads=1,
                                      head_dim=4, dtype=torch.float64)
    ex.kv = {
        "layer": (
            torch.zeros(1, max_len, 1, 4, dtype=torch.float64),
            torch.zeros(1, max_len, 1, 4, dtype=torch.float64),
        )
    }
    ex.mtp_kc = torch.zeros(1, 256, 1, 4, dtype=torch.float64)
    ex.mtp_vc = torch.zeros(1, 256, 1, 4, dtype=torch.float64)
    ex.dn = {
        i: [
            torch.zeros(1, 4, 3, dtype=torch.float64),
            torch.zeros(1, 2, 4, 4, dtype=torch.float64),
        ]
        for i in range(n_layers)
    }
    ex.stream_copy = SimpleNamespace(synchronize=lambda: None)
    ex.temperature_phase = torch.zeros(1, dtype=torch.int32)
    ex.action_grammar = SimpleNamespace(reset=lambda: None)
    ex.turn_tail_ids = lambda tail_id=None, closed_by_reply=False: torch.tensor(
        [[*([tail_id] if tail_id is not None else []), *(() if closed_by_reply else (IM_END_ID, NEWLINE_ID))]],
        dtype=torch.long,
    )
    return ex


class _NumericSim:
    """Deterministic causal GDN + RoPE KV simulator with explicit action poisoning detection."""

    def __init__(self, ex):
        self.ex = ex
        self.base = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float64)
        self.freq = torch.tensor([1.0, 0.01, 1.0, 0.01], dtype=torch.float64)
        self.rotated = torch.tensor([-3.0, -4.0, 1.0, 2.0], dtype=torch.float64)

    def key_at(self, rope_pos: int) -> torch.Tensor:
        return self.base * (rope_pos * self.freq).cos() + self.rotated * (rope_pos * self.freq).sin()

    def gdn_step(self, token_id: int) -> None:
        # Causal recurrent update on all GDN layers so any action token mutates conv/rec_in.
        for layer_idx, (conv, rec_in) in self.ex.dn.items():
            conv.mul_(0.9).add_(float(token_id) * 0.01 + layer_idx * 0.1)
            rec_in.mul_(0.95).add_(float(token_id) * 0.001 + layer_idx * 0.05)

    def prefill(self, req, ids, pixel_values=None, grid_thw=None):
        toks = ids[0].tolist()
        for tok in toks:
            pos = req.pos
            rope = req.rope_pos
            self.ex.kv["layer"][0][0, pos, 0] = self.key_at(rope)
            self.ex.kv["layer"][1][0, pos, 0] = float(tok)
            self.gdn_step(tok)
            req.pos += 1
            req.rope_pos += 1
        self.ex.kv_seq.fill_(req.pos)
        self.ex.tail_unbacked = False
        return toks, "draft"


class ReasoningHistoryUnitTests(unittest.TestCase):
    def test_every_thought_is_a_new_round_without_deduplication(self):
        hist = ReasoningHistory(history_rounds=2)
        same_thought = "<|thought_start|>observe target<|thought_end|><|action_start|>W<|action_end|>"
        action_only = "<|action_start|>W<|action_end|>"

        self.assertEqual(hist.append_turn({"role": "user", "content": "u0"}, same_thought), "reasoning_new_thought")
        self.assertIsNone(hist.append_turn({"role": "user", "content": "a0"}, action_only))
        # The identical thought is promoted again and clears the action segment.
        self.assertEqual(hist.append_turn({"role": "user", "content": "u1"}, same_thought), "reasoning_new_thought")
        self.assertEqual(hist.continuous, [])
        self.assertEqual(hist.append_turn({"role": "user", "content": "u2"}, same_thought), "reasoning_new_thought")
        self.assertEqual([p[0]["content"] for p in hist.reasoning], ["u1", "u2"])

    def test_whitespace_only_thought_does_not_promote(self):
        hist = ReasoningHistory(history_rounds=15)
        blank = "<|thought_start|>   \n\t <|thought_end|><|action_start|>W<|action_end|>"
        self.assertIsNone(hist.append_turn({"role": "user", "content": "f0"}, blank))
        self.assertEqual(len(hist.reasoning), 0)
        self.assertEqual(hist.action_frames, 1)


class _WorkflowHarness:
    """Numeric executor + fake tokenizer driving the real server bookkeeping."""

    def setUp(self):
        self.ns = _load_server_ns()
        self.ex = _make_numeric_executor(self.ns, max_len=16384)
        self.sim = _NumericSim(self.ex)
        self.state = self.ns["SessionState"]()
        self.events = []

        # Deterministic integer-encoded tokenizer mapping characters to tiny IDs.
        def apply_template(msgs, tokenize=False, add_generation_prompt=False):
            parts = []
            for m in msgs:
                if isinstance(m["content"], str):
                    c = m["content"]
                else:
                    segs = []
                    for p in m["content"]:
                        if p.get("type") == "text":
                            segs.append(p.get("text", ""))
                        elif p.get("type") == "image_url":
                            segs.append("<IMG>")
                    c = "|".join(segs)
                parts.append(f"[{m['role']}:{c}]")
            return "".join(parts)

        class Tok:
            def __call__(self, text, return_tensors=None, add_special_tokens=False):
                # Map <IMG> to IMAGE_PAD_ID (99) and characters cleanly to >=200.
                vals = []
                i = 0
                while i < len(text):
                    if text.startswith("<IMG>", i):
                        vals.append(99)
                        i += 5
                    else:
                        vals.append(200 + (ord(text[i]) % 50))
                        i += 1
                t = torch.tensor([vals], dtype=torch.long) if return_tensors == "pt" else vals
                return SimpleNamespace(input_ids=t)

            def decode(self, ids, skip_special_tokens=False):
                return "".join(str(x) for x in ids)

        self.processor = SimpleNamespace(apply_chat_template=apply_template, tokenizer=Tok())
        self.ex.prefill = self.sim.prefill
        self.ns.update(
            _state=self.state,
            _executor=self.ex,
            _processor=self.processor,
            _emit=lambda ev: self.events.append(ev),
            _image_preprocess=lambda raw, is_jpeg: (
                torch.ones(1, 2), torch.tensor([[1, 2, 2]], dtype=torch.long), 2, 2
            ),
            _ev=[SimpleNamespace(record=lambda: None, elapsed_time=lambda other: 0.1) for _ in range(5)],
        )

    def _run_sim_turn(self, user_msg, scripted_reply, images=None):
        """Drive cold/warm prefill + simulated decode + record_history + advance_context_window."""
        messages = [{"role": "system", "content": "SYS"}] + copy.deepcopy(self.state.history) + [user_msg]
        messages = self.ns["_reasoning_messages"](messages)
        prefill_msgs, imgs, _, _, _ = self.ns["_prepare_chat"](messages)
        ids, pv, thw = self.ns["_tokenise"](prefill_msgs, imgs)
        carried = self.ns["_pending_prefix_len"]()
        ids = self.ns["_prepend_pending_close"](ids)
        # Check capacity using auto_evict=False, retrying via _reset_reasoning_segment on overflow.
        while True:
            try:
                self.ns["_check_capacity"](ids.shape[1] + 5, auto_evict=False)
                break
            except self.ns["_KVOverflow"]:
                self.ns["_reset_reasoning_segment"]()
                messages = self.ns["_reasoning_messages"](messages)
                prefill_msgs, imgs, _, _, _ = self.ns["_prepare_chat"](messages)
                ids, pv, thw = self.ns["_tokenise"](prefill_msgs, imgs)
                carried = self.ns["_pending_prefix_len"]()
                ids = self.ns["_prepend_pending_close"](ids)
        self.ns["_prefill_reasoning"](prefill_msgs, ids, pv, thw)
        self.state.context_initialized = True
        self.state.pending_close = False
        self.state.pending_tail = None
        self.state.pending_closed_by_reply = False

        # Simulate decode writing assistant tokens + MTP draft entries + GDN pollution.
        gen_toks = self.processor.tokenizer(scripted_reply).input_ids
        for tok in gen_toks[:-1]:
            p = self.state.req.pos
            r = self.state.req.rope_pos
            self.ex.kv["layer"][0][0, p, 0] = self.sim.key_at(r)
            self.ex.kv["layer"][1][0, p, 0] = float(tok)
            self.sim.gdn_step(tok)
            self.state.req.pos += 1
            self.state.req.rope_pos += 1
        self.ex.kv_seq.fill_(self.state.req.pos)
        self.ex.tail_unbacked = True
        self.state.pending_close = True
        self.state.pending_tail = gen_toks[-1]
        self.state.pending_closed_by_reply = False

        # Write bogus speculative MTP entries to confirm reasoning compaction resets mtp_seq=0.
        self.ex.mtp_kc[0, self.ex._mtp_seq_cpu, 0] = 777.0
        self.ex.mtp_vc[0, self.ex._mtp_seq_cpu, 0] = float(self.state.episode_turns + 1)
        self.ex._mtp_seq_cpu += 1
        self.ex.mtp_seq.fill_(self.ex._mtp_seq_cpu)

        kv_delta = self.state.req.pos - self.state.system_prefix - sum(self.state.turn_kv_counts)
        rope_delta = self.state.req.rope_pos - self.state.system_prefix - sum(self.state.turn_rope_counts)
        kv_delta, rope_delta = self.ns["_account_pending_close"](kv_delta, rope_delta, carried)
        self.state.turn_kv_counts.append(kv_delta)
        self.state.turn_rope_counts.append(rope_delta)
        self.state.turn_mtp_counts.append(1)
        self.state.episode_turns += 1
        self.state.total_turns += 1

        self.ns["_record_history"](user_msg, scripted_reply)
        self.ns["_advance_context_window"]()


class SashWorkflowTests(_WorkflowHarness, unittest.TestCase):
    def test_action_window_slides_oldest_frames_then_thought_restores_clean_gdn(self):
        # A 3-frame window (including the incoming frame) keeps 2 completed frames.
        self.ns["_action_window_frames"] = 3
        action = "<|action_start|>W<|action_end|>"
        # Cold start on action frame 0: snapshots post-system GDN checkpoint.
        self._run_sim_turn({"role": "user", "content": "f0"}, action)
        ckpt_after_sys = copy.deepcopy(self.ex._reasoning_checkpoint)
        self.assertEqual(self.state.reasoning_prefix_turns, 0)
        # During actions, GDN state diverges from the post-system checkpoint.
        self.assertFalse(torch.equal(self.ex.dn[0][0], ckpt_after_sys["conv"][0]))

        for frame in range(1, 6):
            self._run_sim_turn({"role": "user", "content": f"f{frame}"}, action)
            self.assertEqual(len(self.state.turn_kv_counts), min(frame + 1, 2))
            self.assertEqual(self.state.req.pos,
                             self.state.system_prefix + sum(self.state.turn_kv_counts))
        # Frames f2..f5 each pushed the oldest frame out; nothing was cleared.
        self.assertEqual([m["content"] for m in self.state.history if m["role"] == "user"],
                         ["f4", "f5"])
        self.assertEqual(
            [e["start"] for e in self.events if e["event"] == "reasoning_slide"], [0, 0, 0, 0])
        self.assertFalse(any(e["event"] == "clear_action_frames" for e in self.events))
        self.assertTrue(self.state.pending_close)
        # Surviving keys were spun back to their compacted positions.
        for pos in range(self.state.req.pos):
            torch.testing.assert_close(
                self.ex.kv["layer"][0][0, pos, 0], self.sim.key_at(pos), rtol=1e-6, atol=1e-6)
        # As with --no-reasoning, sliding does not rewind the GDN recurrent state.
        self.assertFalse(torch.equal(self.ex.dn[0][0], ckpt_after_sys["conv"][0]))

        # Sawtooth: a thought drops every action frame (f4, f5 and its own frame),
        # restores the checkpoint and compacts the thought onto the prefix.
        thought = "<|thought_start|>go<|thought_end|><|action_start|>W<|action_end|>"
        self._run_sim_turn({"role": "user", "content": "r0"}, thought)
        clear_events = [e for e in self.events if e["event"] == "clear_action_frames"]
        self.assertEqual([e["actions_cleared"] for e in clear_events], [3])
        self.assertEqual(self.state.reasoning_prefix_turns, 1)
        self.assertEqual(len(self.state.turn_kv_counts), 1)
        self.assertEqual(int(self.ex.mtp_seq.item()), 0)

        oracle_ex = _make_numeric_executor(self.ns, max_len=16384)
        oracle_sim = _NumericSim(oracle_ex)
        oracle_req = SimpleNamespace(pos=0, rope_pos=0)
        for msgs in ([{"role": "system", "content": "SYS"}],
                     [{"role": "user", "content": "r0"}, {"role": "assistant", "content": thought}]):
            text = self.processor.apply_chat_template(msgs, tokenize=False)
            oracle_sim.prefill(oracle_req, self.processor.tokenizer(text, return_tensors="pt").input_ids)
        for l in range(len(self.ex.dn)):
            torch.testing.assert_close(self.ex.dn[l][0], oracle_ex.dn[l][0], rtol=0, atol=0)
            torch.testing.assert_close(self.ex.dn[l][1], oracle_ex.dn[l][1], rtol=0, atol=0)

    def test_one_frame_window_keeps_only_the_incoming_frame(self):
        self.ns["_action_window_frames"] = 1
        for frame in range(3):
            self._run_sim_turn({"role": "user", "content": f"f{frame}"}, "<|action_start|>W<|action_end|>")
            # The just-decoded frame slides out too, cancelling its pending close.
            self.assertEqual(self.state.turn_kv_counts, [])
            self.assertEqual(self.state.history, [])
            self.assertEqual(self.state.req.pos, self.state.system_prefix)
            self.assertFalse(self.state.pending_close)
            self.assertIsNone(self.state.pending_tail)

    def test_force_thinking_steps_does_not_cap_the_action_segment(self):
        self.ns["_force_thinking_steps"] = 2
        for frame in range(5):
            self._run_sim_turn({"role": "user", "content": f"f{frame}"}, "<|action_start|>W<|action_end|>")
        self.assertEqual(len(self.state.turn_kv_counts), 5)
        self.assertFalse(any(e["event"] in ("clear_action_frames", "reasoning_slide") for e in self.events))

    def test_15_reasoning_prefix_plus_120_actions_and_natural_compaction_exact_gdn_and_rope(self):
        self.ns["_reasoning_history_rounds"] = 15
        self.ns["_action_window_frames"] = 120
        def thought(r):
            return f"<|thought_start|>plan {r}<|thought_end|><|action_start|>W<|action_end|>"

        # Build 15 reasoning rounds interleaved with action frames, proving GDN
        # state equals an oracle run that NEVER saw ANY action frames!
        for r in range(15):
            # Pollute GDN with 2 action frames before every reasoning frame.
            self._run_sim_turn({"role": "user", "content": f"act_{r}_a"}, "<|action_start|>A<|action_end|>")
            self._run_sim_turn({"role": "user", "content": f"act_{r}_b"}, "<|action_start|>B<|action_end|>")
            self._run_sim_turn({"role": "user", "content": f"rea_{r}"}, thought(r))

        self.assertEqual(self.state.reasoning_prefix_turns, 15)
        self.assertEqual(len(self.state.turn_kv_counts), 15)
        self.assertEqual([p[0]["content"] for p in self.state.reasoning_context.reasoning],
                         [f"rea_{i}" for i in range(15)])

        # Oracle reference over ONLY [Sys] + [rea_0 .. rea_14] (zero action frames!).
        oracle_ex = _make_numeric_executor(self.ns, max_len=16384)
        oracle_sim = _NumericSim(oracle_ex)
        oracle_req = SimpleNamespace(pos=0, rope_pos=0)
        sys_txt = self.processor.apply_chat_template([{"role": "system", "content": "SYS"}], tokenize=False)
        oracle_sim.prefill(oracle_req, self.processor.tokenizer(sys_txt, return_tensors="pt").input_ids)
        for r in range(15):
            r_txt = self.processor.apply_chat_template(
                [{"role": "user", "content": f"rea_{r}"}, {"role": "assistant", "content": thought(r)}],
                tokenize=False,
            )
            oracle_sim.prefill(oracle_req, self.processor.tokenizer(r_txt, return_tensors="pt").input_ids)

        for l in range(len(self.ex.dn)):
            torch.testing.assert_close(self.ex.dn[l][0], oracle_ex.dn[l][0], rtol=0, atol=0)
            torch.testing.assert_close(self.ex.dn[l][1], oracle_ex.dn[l][1], rtol=0, atol=0)

        # Now feed 119 action frames, then trigger R_15 ON the 120th frame!
        for a in range(119):
            self._run_sim_turn({"role": "user", "content": f"tail_{a}"}, "<|action_start|>W<|action_end|>")
        self.assertEqual(len(self.state.turn_kv_counts), 15 + 119)

        # Frame 120 naturally emits reasoning: must clear all 119 actions, compact R_15,
        # and slide R_0 out -> keeping [rea_1 .. rea_15] cleanly!
        self._run_sim_turn({"role": "user", "content": "rea_15"}, thought(15))

        self.assertEqual(self.state.reasoning_prefix_turns, 15)
        self.assertEqual(len(self.state.turn_kv_counts), 15)
        self.assertEqual([p[0]["content"] for p in self.state.reasoning_context.reasoning],
                         [f"rea_{i}" for i in range(1, 16)])
        self.assertEqual(int(self.ex.mtp_seq.item()), 0)

        # Oracle advance with rea_15: GDN must STILL match 15+1 clean reasoning prefill bit-for-bit!
        r15_txt = self.processor.apply_chat_template(
            [{"role": "user", "content": "rea_15"}, {"role": "assistant", "content": thought(15)}],
            tokenize=False,
        )
        oracle_sim.prefill(oracle_req, self.processor.tokenizer(r15_txt, return_tensors="pt").input_ids)
        for l in range(len(self.ex.dn)):
            torch.testing.assert_close(self.ex.dn[l][0], oracle_ex.dn[l][0], rtol=0, atol=0)
            torch.testing.assert_close(self.ex.dn[l][1], oracle_ex.dn[l][1], rtol=0, atol=0)

        # Verify every single surviving KV row in [Sys, rea_1..rea_15] has exact spun-back M-RoPE key!
        for pos in range(self.state.req.pos):
            torch.testing.assert_close(
                self.ex.kv["layer"][0][0, pos, 0], self.sim.key_at(pos), rtol=1e-6, atol=1e-6
            )

        # 125 action frames WITHOUT reasoning: the oldest 6 slide out behind the
        # untouched reasoning prefix, keeping 119 completed frames + the next one.
        for a in range(125):
            self._run_sim_turn({"role": "user", "content": f"full_{a}"}, "<|action_start|>W<|action_end|>")
        self.assertEqual(len(self.state.turn_kv_counts), 15 + 119)
        self.assertEqual(self.state.reasoning_prefix_turns, 15)
        self.assertEqual([p[0]["content"] for p in self.state.reasoning_context.reasoning],
                         [f"rea_{i}" for i in range(1, 16)])
        self.assertEqual(self.state.reasoning_context.continuous[0]["content"], "full_6")
        for pos in range(self.state.req.pos):
            torch.testing.assert_close(
                self.ex.kv["layer"][0][0, pos, 0], self.sim.key_at(pos), rtol=1e-6, atol=1e-6
            )

    def test_kv_overflow_clears_only_actions_and_falls_back_to_reasoning_slide(self):
        self.ns["_reasoning_history_rounds"] = 3
        self.ns["_action_window_frames"] = 120
        def thought(r):
            return f"<|thought_start|>keep me {r}<|thought_end|><|action_start|>W<|action_end|>"
        self._run_sim_turn({"role": "user", "content": "r0"}, thought(0))
        self._run_sim_turn({"role": "user", "content": "r1"}, thought(1))
        self._run_sim_turn({"role": "user", "content": "a0"}, "<|action_start|>W<|action_end|>")
        self._run_sim_turn({"role": "user", "content": "a1"}, "<|action_start|>W<|action_end|>")
        self.assertEqual(self.state.reasoning_prefix_turns, 2)
        self.assertEqual(len(self.state.turn_kv_counts), 4)

        # Tighten max_len so adding a2 overflows while [Sys, r0, r1, a2] fits cleanly.
        prefix_pos = self.state.system_prefix + sum(self.state.turn_kv_counts[:2])
        self.ex.max_len = prefix_pos + 55
        self._run_sim_turn({"role": "user", "content": "a2"}, "<|action_start|>W<|action_end|>")
        # Both r0 and r1 survived; only old actions a0, a1 were wiped!
        self.assertEqual(self.state.reasoning_prefix_turns, 2)
        self.assertEqual([p[0]["content"] for p in self.state.reasoning_context.reasoning], ["r0", "r1"])
        overflow_clears = [e for e in self.events if e["event"] == "clear_action_frames" and e["source"] == "overflow"]
        self.assertEqual(len(overflow_clears), 1)
        self.assertEqual(overflow_clears[0]["actions_cleared"], 2)

        # If max_len cannot hold both r0 and r1 + a3, overflow slides oldest r0 cleanly.
        self.ex.max_len = self.state.system_prefix + self.state.turn_kv_counts[1] + 55
        self._run_sim_turn({"role": "user", "content": "a3"}, "<|action_start|>W<|action_end|>")
        self.assertEqual(self.state.reasoning_prefix_turns, 1)
        self.assertEqual([p[0]["content"] for p in self.state.reasoning_context.reasoning], ["r1"])

    def test_streaming_and_nonstreaming_routes_clear_actions_and_compact_reasoning(self):
        self.ns["_reasoning_history_rounds"] = 2
        self.ns["_action_window_frames"] = 3
        replies = iter([
            "<|thought_start|>r0<|thought_end|><|action_start|>W<|action_end|>",
            "<|action_start|>A<|action_end|>",
            "<|action_start|>S<|action_end|>",
            "<|action_start|>D<|action_end|>",
        ])
        action_toks = [201, 202]
        thought_toks = [THOUGHT_START_ID, 203, 204]

        def fake_decode(first_tok, draft, max_tokens):
            reply = next(replies)
            toks = thought_toks if "<|thought_start|>" in reply else action_toks
            for t in toks[:-1]:
                p = self.state.req.pos
                r = self.state.req.rope_pos
                self.ex.kv["layer"][0][0, p, 0] = self.sim.key_at(r)
                self.sim.gdn_step(t)
                self.state.req.pos += 1
                self.state.req.rope_pos += 1
            self.ex.kv_seq.fill_(self.state.req.pos)
            self.ex.tail_unbacked = True
            return toks, 1.0, 1, reply, None

        def fake_run_streaming(req, first_tok, draft, max_new_tokens=32):
            for t in [205, 206]:
                p = req.pos
                r = req.rope_pos
                self.ex.kv["layer"][0][0, p, 0] = self.sim.key_at(r)
                self.sim.gdn_step(t)
                req.pos += 1
                req.rope_pos += 1
                yield t
            self.ex.kv_seq.fill_(req.pos)
            self.ex.tail_unbacked = True

        _buf = __import__("io").BytesIO()
        __import__("PIL.Image", fromlist=["Image"]).new("RGB", (8, 8)).save(_buf, format="JPEG")
        img_url = "data:image/jpeg;base64," + __import__("base64").b64encode(_buf.getvalue()).decode()
        def make_req(tag):
            return [
                {"role": "system", "content": "SYS"},
                {"role": "user", "content": [
                    {"type": "text", "text": tag},
                    {"type": "image_url", "image_url": {"url": img_url}},
                ]},
            ]

        class _NullLock:
            def __enter__(self): return None
            def __exit__(self, *a): return False

        with patch.dict(self.ns, {
            "_sample_first_token": lambda logits, force_thinking=False: torch.tensor([[201]]),
            "_decode_with_format_guard": fake_decode,
            "_inference_lock": _NullLock(),
            "_slot_accept_rates": [],
            "_parse_user_content": self.ns["_parse_user_content"],
        }, clear=False):
            self.ex._slot_accept_rates = [1.0]
            self.ex.run_streaming = fake_run_streaming
            # Turn 0 (non-streaming reasoning): promotes r0 via separate incremental prefill!
            msgs = make_req("f0")
            reply0, _ = self.ns["_handle_chat"](msgs, max_tokens=16)
            self.ns["_record_history"](msgs[-1], reply0)
            self.assertFalse(self.ns["_advance_context_window"]())
            self.assertEqual(self.state.reasoning_prefix_turns, 1)

            # Turn 1 (non-streaming action): appends action 0.
            msgs1 = make_req("f1")
            reply1, _ = self.ns["_handle_chat"](msgs1, max_tokens=16)
            self.ns["_record_history"](msgs1[-1], reply1)
            self.assertFalse(self.ns["_advance_context_window"]())
            self.assertEqual(len(self.state.turn_kv_counts), 2)

            # Turn 2 (streaming action hits _KVOverflow): clears action 0 and still completes!
            prefix_pos = self.state.system_prefix + self.state.turn_kv_counts[0]
            # Wait: max_len fits [Sys + r0 + f2], but NOT [Sys + r0 + f1 + f2]!
            self.ex.max_len = prefix_pos + 60
            self.processor.tokenizer.decode = (
                lambda ids, skip_special_tokens=False: "<|action_start|>S<|action_end|>"
            )
            chunks = list(self.ns["_stream_chat_sync"](make_req("f2"), 8, "cid", "m"))
            self.assertTrue(any(b"[DONE]" in c for c in chunks))
            overflow_clears = [
                e for e in self.events
                if e["event"] == "clear_action_frames" and e["source"] == "overflow"
            ]
            self.assertEqual(len(overflow_clears), 1)
            self.assertEqual(overflow_clears[0]["actions_cleared"], 1)
            self.assertEqual(self.state.reasoning_prefix_turns, 1)
            # Only r0 (prefix) + streamed f2 remain!
            self.assertEqual(len(self.state.turn_kv_counts), 2)

    def test_periodic_refresh_rebuilds_retained_episodes_and_clean_gdn_checkpoint(self):
        self.ns["_reasoning_history_rounds"] = 2
        self.ns["_action_window_frames"] = 120
        buf = __import__("io").BytesIO()
        __import__("PIL.Image", fromlist=["Image"]).new("RGB", (8, 8)).save(buf, format="JPEG")
        img_url = "data:image/jpeg;base64," + __import__("base64").b64encode(buf.getvalue()).decode()

        def img_msg(tag):
            return {
                "role": "user",
                "content": [
                    {"type": "text", "text": tag},
                    {"type": "image_url", "image_url": {"url": img_url}},
                ],
            }

        # Upgrade simulator to apply real M-RoPE compression for contiguous IMAGE_PAD_ID spans (n=4 -> span=2).
        orig_prefill = self.sim.prefill

        def compressed_prefill(req, ids, pixel_values=None, grid_thw=None):
            toks = ids[0].tolist()
            grid_iter = iter(getattr(grid_thw, "_cpu_grid", []) or [])
            idx = 0
            while idx < len(toks):
                if toks[idx] == 99:
                    t, h, w = next(grid_iter)
                    n = t * h * w
                    span = max(h, w)
                    base_rope = req.rope_pos
                    for j in range(n):
                        pos = req.pos
                        r_pos = base_rope + min(j, span - 1)
                        self.ex.kv["layer"][0][0, pos, 0] = self.sim.key_at(r_pos)
                        self.ex.kv["layer"][1][0, pos, 0] = float(toks[idx + j])
                        self.sim.gdn_step(toks[idx + j])
                        req.pos += 1
                    req.rope_pos += span
                    idx += n
                else:
                    pos = req.pos
                    self.ex.kv["layer"][0][0, pos, 0] = self.sim.key_at(req.rope_pos)
                    self.ex.kv["layer"][1][0, pos, 0] = float(toks[idx])
                    self.sim.gdn_step(toks[idx])
                    req.pos += 1
                    req.rope_pos += 1
                    idx += 1
            self.ex.kv_seq.fill_(req.pos)
            self.ex.tail_unbacked = False
            if pixel_values is not None and grid_thw is not None:
                expected_rows = sum(t * h * w for t, h, w in grid_thw.tolist())
                self.assertEqual(pixel_values.shape[0], expected_rows)
                self.assertEqual(len(grid_iter._it if hasattr(grid_iter, "_it") else list(grid_iter)), 0)
            return toks, "draft"

        t0 = "<|thought_start|>step zero<|thought_end|><|action_start|>W<|action_end|>"
        t1 = "<|thought_start|>step one<|thought_end|><|action_start|>A<|action_end|>"
        t2 = "<|thought_start|>step two<|thought_end|><|action_start|>S<|action_end|>"
        t3 = "<|thought_start|>step three<|thought_end|><|action_start|>D<|action_end|>"
        act = "<|action_start|>W<|action_end|>"

        with patch.dict(os.environ, {"REASONING_REFRESH_EVERY": "3"}), patch.dict(
            self.ns,
            {"_image_preprocess": lambda raw, is_jpeg: (
                torch.ones(4, 2), torch.tensor([[1, 2, 2]], dtype=torch.long), 2, 2
            )},
            clear=False,
        ):
            self.ex.prefill = compressed_prefill
            self._run_sim_turn(img_msg("a0"), act)
            self._run_sim_turn(img_msg("r0"), t0)   # thought 1 -> compact
            self._run_sim_turn(img_msg("a1"), act)
            self._run_sim_turn(img_msg("r1"), t1)   # thought 2 -> compact
            self._run_sim_turn(img_msg("a2"), act)
            self._run_sim_turn(img_msg("r2"), t2)   # thought 3 -> periodic refresh!

            refresh_events = [e for e in self.events if e["event"] == "reasoning_refresh"]
            self.assertEqual(len(refresh_events), 1)
            self.assertEqual(refresh_events[0]["new_thoughts"], 3)
            self.assertEqual(refresh_events[0]["every"], 3)
            self.assertEqual(refresh_events[0]["reasoning_rounds"], 2)
            self.assertFalse(self.state.context_initialized)
            self.assertEqual([p[0]["content"][0]["text"] for p in self.state.reasoning_context.reasoning], ["r1", "r2"])

            # Next turn triggers clean rebuild of [SYS, r1, r2] + checkpoint before a3.
            self._run_sim_turn(img_msg("a3"), act)
            self.assertTrue(self.state.context_initialized)
            self.assertEqual(self.state.reasoning_prefix_turns, 2)
            self.assertEqual(len(self.state.turn_kv_counts), 3)

            # Compare checkpoint GDN state against clean oracle prefilled with ONLY [SYS, r1, r2].
            oracle_ex = _make_numeric_executor(self.ns, max_len=16384)
            oracle_sim = _NumericSim(oracle_ex)
            oracle_req = SimpleNamespace(pos=0, rope_pos=0)
            sys_txt = self.processor.apply_chat_template([{"role": "system", "content": "SYS"}], tokenize=False)
            sys_ids, _, _ = self.ns["_tokenise_rendered"](sys_txt, [])
            oracle_sim.prefill(oracle_req, sys_ids)
            dummy_img = (b"jpg", True)
            for tag, rep in (("r1", t1), ("r2", t2)):
                pair_txt = self.processor.apply_chat_template(
                    [img_msg(tag), {"role": "assistant", "content": rep}], tokenize=False
                )
                pair_ids, _, _ = self.ns["_tokenise_rendered"](pair_txt, [dummy_img])
                oracle_sim.prefill(oracle_req, pair_ids)

            ckpt = self.ex._reasoning_checkpoint
            for l in range(len(self.ex.dn)):
                torch.testing.assert_close(ckpt["conv"][l], oracle_ex.dn[l][0], rtol=0, atol=0)
                torch.testing.assert_close(ckpt["rec_in"][l], oracle_ex.dn[l][1], rtol=0, atol=0)

            # Following non-refresh thought compacts [r2, r3] cleanly on top of rebuilt prefix.
            self._run_sim_turn(img_msg("r3"), t3)
            self.assertEqual([p[0]["content"][0]["text"] for p in self.state.reasoning_context.reasoning], ["r2", "r3"])
            self.assertEqual(self.state.reasoning_prefix_turns, 2)
            self.assertEqual(len(self.state.turn_kv_counts), 2)
            # Verify M-RoPE spin-back integrity across [SYS, r2, r3] (compressed images -> check non-image & compressed spans).
            for pos in range(self.state.system_prefix):
                torch.testing.assert_close(
                    self.ex.kv["layer"][0][0, pos, 0], self.sim.key_at(pos), rtol=1e-6, atol=1e-6
                )
            self.ex.prefill = orig_prefill

    def test_restore_reasoning_state_resets_mtp_action_grammar_buffers(self):
        ex = _make_numeric_executor(self.ns, max_len=256)
        req = SimpleNamespace(pos=0, rope_pos=0)
        ex.snapshot_reasoning_state(req)
        grammar_state = torch.tensor(5, dtype=torch.int32)
        ex.action_grammar = SimpleNamespace(
            state=grammar_state,
            reset=lambda: grammar_state.fill_(0),
        )
        ex.mtp_action_grammar = True
        ex.mtp_grammar_in = torch.tensor(9, dtype=torch.int32)
        ex.mtp_grammar_out = torch.tensor(7, dtype=torch.int32)

        ex.restore_reasoning_state(req)
        self.assertEqual(int(ex.action_grammar.state.item()), 0)
        self.assertEqual(int(ex.mtp_grammar_in.item()), 0)
        self.assertEqual(int(ex.mtp_grammar_out.item()), 0)


class ReasoningSessionResetTests(_WorkflowHarness, unittest.TestCase):
    """Session-level resets and capacity limits on the real reasoning-mode path."""

    THOUGHT = "<|thought_start|>first<|thought_end|><|action_start|>W<|action_end|>"
    ACTION = "<|action_start|>W<|action_end|>"

    def _seed_session(self):
        self.ns["_reasoning_history_rounds"] = 15
        self._run_sim_turn({"role": "user", "content": "r0"}, self.THOUGHT)
        self._run_sim_turn({"role": "user", "content": "a0"}, self.ACTION)
        self.assertEqual(self.state.reasoning_prefix_turns, 1)
        self.assertEqual(len(self.state.turn_kv_counts), 2)

    def _assert_empty_session(self):
        self.assertEqual(self.state.history, [])
        self.assertIsNone(self.state.reasoning_context)
        self.assertIsNone(self.state.reasoning_boundary)
        self.assertEqual(self.state.turn_kv_counts, [])
        self.assertEqual(self.state.reasoning_prefix_turns, 0)
        self.assertFalse(self.state.context_initialized)

    def test_api_reset_starts_an_empty_session_and_forgets_duplicate_thoughts(self):
        self._seed_session()
        self.ns["_do_reset"](source="api")
        self._assert_empty_session()
        # The same thought text starts a new round again after the reset.
        self._run_sim_turn({"role": "user", "content": "r1"}, self.THOUGHT)
        self.assertEqual([p[0]["content"] for p in self.state.reasoning_context.reasoning], ["r1"])
        self.assertEqual(self.state.reasoning_prefix_turns, 1)

    def test_idle_timeout_resets_session_and_nonpositive_idle_secs_disables_it(self):
        self._seed_session()
        self.state.last_request_ts = __import__("time").time() - 100.0
        for idle_secs in (0.0, -1.0):
            self.ns["_idle_secs"] = idle_secs
            self.assertFalse(self.ns["_check_idle_reset"]())
            self.assertIsNotNone(self.state.reasoning_context)
        self.ns["_idle_secs"] = 10.0
        self.assertTrue(self.ns["_check_idle_reset"]())
        self._assert_empty_session()
        self.assertEqual(self.events[-1]["source"], "idle_timeout")

    def test_system_prompt_change_drops_reasoning_and_cold_starts(self):
        self._seed_session()
        new_user = {"role": "user", "content": "f1"}
        messages = self.ns["_reasoning_messages"](
            [{"role": "system", "content": "NEW"}, new_user])
        prefill, images, _, _, cold = self.ns["_prepare_chat"](messages)
        self.assertEqual(prefill, [{"role": "system", "content": "NEW"}, new_user])
        self.assertEqual(images, [])
        self.assertTrue(cold)
        self.assertIsNone(self.state.reasoning_context)
        self.assertEqual(self.state.system_prompt, "NEW")
        self.assertEqual(
            [e["reason"] for e in self.events if e["event"] == "fallback_reset"],
            ["system prompt changed; dropping history and re-prefilling latest turn"])

    def test_capacity_overflow_is_recoverable_only_while_context_remains(self):
        self._seed_session()
        self.ex.max_len = self.state.req.pos
        with self.assertRaises(self.ns["_KVOverflow"]):
            self.ns["_check_capacity"](8, auto_evict=False)
        # A request that cannot fit even from a cold start is a 507.
        self.ns["_do_reset"](source="api")
        self.ex.max_len = 4
        with self.assertRaises(self.ns["HTTPException"]) as caught:
            self.ns["_check_capacity"](8, auto_evict=False)
        self.assertEqual(caught.exception.status_code, 507)

    def test_slide_reasoning_turns_recovers_when_mtp_cache_saturates(self):
        self._seed_session()
        self._run_sim_turn({"role": "user", "content": "a1"}, self.ACTION)
        self.assertEqual(len(self.state.turn_kv_counts), 3)
        # Simulate MTP_KV_LEN saturation where mtp_seq clamped below booked turn_mtp_counts.
        self.state.turn_mtp_counts = [120, 40, 40]
        self.ex.mtp_seq.fill_(100)
        self.ex._mtp_seq_cpu = 100
        self.ex._reasoning_checkpoint["mtp_seq"] = 120
        self.ex._reasoning_checkpoint["mtp_seq_cpu"] = 120
        pos_before = self.state.req.pos
        evicted_kv = self.state.turn_kv_counts[1]

        # Must compact main KV cleanly by resetting MTP cache rather than raising.
        self.ns["_slide_reasoning_turns"](1, 1)
        self.assertEqual(self.state.req.pos, pos_before - evicted_kv)
        self.assertEqual(int(self.ex.mtp_seq.item()), 0)
        self.assertEqual(self.ex._mtp_seq_cpu, 0)
        self.assertEqual(self.state.turn_mtp_counts, [0, 0])
        self.assertEqual(self.ex._reasoning_checkpoint["mtp_seq"], 0)
        self.assertEqual(self.ex._reasoning_checkpoint["mtp_seq_cpu"], 0)

        # Restoring the reasoning boundary afterwards must keep MTP cursor consistent.
        self.ns["_clear_action_frames"](source="test")
        self.assertEqual(int(self.ex.mtp_seq.item()), 0)
        self.assertEqual(self.state.turn_mtp_counts, [0])


if __name__ == "__main__":
    unittest.main()

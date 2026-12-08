"""Every runtime setting of the serving stack, declared in one place.

Settings are environment variables, because the TP2 Rank-1 worker is spawned
with a copy of the parent's environment. ``apply_defaults()`` fills in every
unset setting once at startup, and code reads settings only through the typed
getters below, which reject names that are not declared in ``SETTINGS``.

``python -m sash.config`` prints docs/CONFIGURATION.md; add ``--lang zh-CN`` for
docs/CONFIGURATION.zh-CN.md. The test suite keeps both in sync with the registry.
"""
from __future__ import annotations

from dataclasses import dataclass
from html import escape
import math
import os
from pathlib import Path
import sys
from typing import MutableMapping

ROOT = Path(__file__).resolve().parents[1]   # directory that contains the sash package
ASSETS = Path(__file__).resolve().parent / "assets"

KINDS = ("bool", "int", "float", "str", "path")
_TRUE = frozenset({"1", "true", "on", "yes"})
_FALSE = frozenset({"0", "false", "off", "no", ""})
_DISABLED = frozenset({"", "0", "off", "none", "false"})


@dataclass(frozen=True)
class Setting:
    name: str
    kind: str
    default: str | None   # None: unset by default, or resolved at startup (see help)
    group: str
    help: str
    help_zh: str
    advanced: bool = False  # tuning / debugging switch rather than a user option
    choices: tuple[str, ...] | None = None  # allowed values of a str setting

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"{self.name}: unknown kind {self.kind!r}")
        if self.choices is not None and self.kind != "str":
            raise ValueError(f"{self.name}: choices apply to str settings only")


def _s(name, kind, default, group, help, help_zh, advanced=False, choices=None):
    return Setting(name, kind, default, group, help, help_zh, advanced, choices)


MODEL, CONTEXT, SAMPLING, MTP, ACTION, SERVER, HARDWARE, PARALLEL, DEBUG = (
    "Model", "Context", "Sampling", "Speculative decoding (MTP)", "Action grammar and validation",
    "Server", "Kernels and hardware", "Tensor parallelism (TP2)", "Diagnostics",
)

SETTINGS: tuple[Setting, ...] = (
    # ── model ────────────────────────────────────────────────────────────────
    _s("MODEL_PATH", "path", None, MODEL,
       "Local checkpoint directory (config.json, safetensors, tokenizer). Required to serve.",
       "本地模型检查点目录，包含 config.json、safetensors 权重和分词器。启动服务时必须提供。"),
    _s("MAX_LEN", "int", "131072", MODEL, "KV cache capacity in tokens.",
       "KV 缓存容量，以 token 数计。"),
    _s("TRAIN_LEN", "int", "131072", MODEL,
       "Context length the checkpoint was fine-tuned at; RoPE is in-distribution up to here.",
       "模型微调时的上下文长度；在此长度以内，RoPE 位置编码处于训练分布范围内。",
       advanced=True),
    # ── context ──────────────────────────────────────────────────────────────
    _s("ACTION_WINDOW_FRAMES", "int", None, CONTEXT,
       "Frames kept in context, including the current one (default of --action-window-frames; "
       "120 with reasoning, 135 with --no-reasoning).",
       "上下文中保留的帧数，包含当前帧。对应 --action-window-frames 的默认值：推理模式为 120，--no-reasoning 模式为 135。"),
    _s("REASONING_HISTORY_ROUNDS", "int", "15", CONTEXT,
       "Thought rounds kept in the reasoning prefix (default of --reasoning-history-rounds).",
       "推理前缀中保留的思考轮数，对应 --reasoning-history-rounds 的默认值。"),
    _s("FORCE_THINKING_STEPS", "int", "120", CONTEXT,
       "Reasoning mode: force a thought on turn N when the preceding N-1 turns had none "
       "(default of --force-thinking-steps; matching ACTION_WINDOW_FRAMES gives pure sawtooth "
       "reset without sliding); <= 0 disables.",
       "推理模式下，若前 N-1 轮均未思考，则在第 N 轮强制思考。对应 --force-thinking-steps 的默认值；与 ACTION_WINDOW_FRAMES 相等时，动作窗口按锯齿式增长并重置，无需滑动。小于等于 0 时禁用。"),
    _s("ASYNC_CONTEXT_COMPACT", "bool", "1", CONTEXT,
       "Reasoning mode: run compaction, action-window sliding and MTP trimming after the "
       "response is sent.",
       "推理模式下，在响应发送后执行上下文压缩、动作窗口滑动和 MTP 缓存裁剪。"),
    _s("REASONING_REFRESH_EVERY", "int", "0", CONTEXT,
       "Reasoning mode: flush all caches and rebuild the reasoning prefix every N thoughts; "
       "0 disables.",
       "推理模式下，每产生 N 次思考就清空所有缓存并重建推理前缀；0 表示禁用。",
       advanced=True),
    _s("VISION_FEATURE_CACHE", "bool", "0", CONTEXT,
       "Cache preprocessed frames and ViT features across turns.",
       "跨轮次缓存预处理后的图像帧和视觉 Transformer（ViT）特征。", advanced=True),
    _s("VISION_CACHE_MAX_ENTRIES", "int", "32", CONTEXT,
       "Frames kept by VISION_FEATURE_CACHE.",
       "VISION_FEATURE_CACHE 最多保留的帧数。", advanced=True),
    # ── sampling ─────────────────────────────────────────────────────────────
    _s("REASONING_TEMPERATURE", "float", "1.0", SAMPLING, "Target temperature inside thoughts.",
       "目标模型生成思考内容时的采样温度。"),
    _s("REASONING_TOP_P", "float", "0.95", SAMPLING, "Target top-p inside thoughts, in (0, 1].",
       "目标模型生成思考内容时的 top-p 采样阈值，取值范围为 (0, 1]。"),
    _s("ACTION_TEMPERATURE", "float", "1.0", SAMPLING, "Target temperature for actions.",
       "目标模型生成动作时的采样温度。"),
    _s("ACTION_TOP_P", "float", "0.99", SAMPLING,
       "Target top-p for actions, in (0, 1]. Uses a register-resident sparse kernel over "
       "grammar-legal tokens when ACTION_GRAMMAR=1; setting both ACTION_TOP_P and "
       "REASONING_TOP_P to 1.0 takes the zero-sort fast path.",
       "目标模型生成动作时的 top-p 阈值，取值范围为 (0, 1]。ACTION_GRAMMAR=1 时，使用驻留寄存器的稀疏内核，仅处理符合语法的 token；此项与 REASONING_TOP_P 均为 1.0 时，走无需排序的快速路径。"),
    _s("PHASE_TOP_P_IMPL", "str", "auto", SAMPLING,
       "Top-p kernel: auto, torch, segmented or bf16_histogram.",
       "Top-p 计算内核，可选 auto、torch、segmented 或 bf16_histogram。", advanced=True),
    # ── speculative decoding ─────────────────────────────────────────────────
    _s("DRAFT_VOCAB", "path", str(ASSETS / "draft_vocab.json"), MTP,
       "Shortlist vocabulary of the MTP draft head; 0/none/off uses the full vocabulary.",
       "MTP 草稿头使用的候选词表；设为 0、none 或 off 时使用完整词表。"),
    _s("REASONING_DRAFT_VOCAB", "path", str(ASSETS / "reason_draft_vocab.json"), MTP,
       "Draft shortlist used inside thoughts; skipped when the file is missing.",
       "生成思考内容时使用的草稿候选词表；文件不存在时跳过。"),
    _s("PHASE_ADAPTIVE_DRAFT", "bool", "1", MTP,
       "Switch between the action and reasoning draft shortlists by phase.",
       "根据当前阶段，在动作与思考的草稿候选词表之间切换。"),
    _s("MTP_REASONING_TEMPERATURE", "float", "0.75", MTP, "Draft proposal temperature inside thoughts.",
       "生成思考内容时，草稿提议分布的采样温度。"),
    _s("MTP_ACTION_TEMPERATURE", "float", "1.0", MTP, "Draft proposal temperature for actions.",
       "生成动作时，草稿提议分布的采样温度。"),
    _s("MTP_REASONING_HOPS", "int", "2", MTP, "Draft hops per step inside thoughts: 2 or 3.",
       "生成思考内容时，每个解码步骤的草稿跳数，可设为 2 或 3。"),
    _s("MTP_ROLLBACK", "bool", "1", MTP,
       "Roll the MTP cache back over entries conditioned on rejected drafts.",
       "回滚 MTP 缓存，移除依赖已被拒绝草稿的缓存条目。", advanced=True),
    _s("MTP_LOCAL_PREFILL", "bool", "1", MTP,
       "Prefill the MTP cache with the last MTP_LOCAL_MAX_CHUNK prompt tokens.",
       "使用提示序列末尾的 MTP_LOCAL_MAX_CHUNK 个 token 预填充 MTP 缓存。", advanced=True),
    _s("MTP_LOCAL_MAX_CHUNK", "int", "1024", MTP, "Window of MTP_LOCAL_PREFILL.",
       "MTP_LOCAL_PREFILL 的窗口大小，以 token 数计。", advanced=True),
    _s("MTP_KV_LEN", "int", "16384", MTP, "MTP draft cache capacity in entries.",
       "MTP 草稿缓存的条目容量。", advanced=True),
    # ── action grammar and validation ────────────────────────────────────────
    _s("ACTION_GRAMMAR", "bool", "1", ACTION, "Constrain action blocks with the GPU grammar.",
       "使用 GPU 上的语法约束限制动作块的生成。"),
    _s("GRAMMAR_SPARSE_HEAD", "bool", "1", ACTION,
       "Evaluate only grammar-legal logits inside action blocks.",
       "在动作块内仅计算符合语法的 token 的 logits。", advanced=True),
    _s("MTP_ACTION_GRAMMAR", "bool", "1", ACTION,
       "Apply the grammar to draft proposals as well.",
       "对草稿提议同样施加动作语法约束。", advanced=True),
    _s("ACTION_FORMAT_GUARD", "bool", "1", ACTION,
       "Validate every reply's thought and action format and retry malformed ones.",
       "校验每条回复的思考和动作格式，格式不合法时重试。"),
    _s("MAX_DECODE_RETRIES", "int", "8", ACTION, "Retry budget of ACTION_FORMAT_GUARD per turn.",
       "ACTION_FORMAT_GUARD 每轮允许的最大重试次数。"),
    # ── server ───────────────────────────────────────────────────────────────
    _s("SERVER_MAX_OUTPUT_TOKENS", "int", "0", SERVER,
       "Upper bound applied to every request's max_tokens; 0 disables.",
       "对每个请求的 max_tokens 施加统一上限；0 表示不启用此上限。"),
    _s("ALLOW_CONTEXT_IMAGE_ECHO", "bool", "0", SERVER,
       "Allow include_reasoning_context_images to return raw base64 frames.",
       "允许 include_reasoning_context_images 返回 Base64 编码的原始图像帧。"),
    _s("OMP_NUM_THREADS", "int", "8", SERVER, "CPU threads of torch and the image libraries.",
       "PyTorch 和图像处理库使用的 CPU 线程数。",
       advanced=True),
    _s("SKIP_ENGINE_WARMUP", "bool", "0", SERVER,
       "Skip the startup Triton warmup (first requests will JIT-compile).",
       "跳过启动时的 Triton 预热；最初的请求将触发即时编译（JIT）。", advanced=True),
    # ── kernels and hardware ─────────────────────────────────────────────────
    _s("KV_CACHE_DTYPE", "str", "fp8", HARDWARE,
       "KV cache of the attention layers. fp8 uses the architecture's FP8 layout (paged on "
       "SM120 and other GPUs, contiguous on SM90); bf16 keeps contiguous BF16 keys and values "
       "on any GPU: higher precision, twice the KV memory, FlashAttention decode.",
       "注意力层 KV 缓存的数据类型。fp8 使用对应架构的 FP8 布局（SM120 等 GPU 使用分页布局，SM90 使用连续布局）；bf16 在所有 GPU 上使用连续 BF16 键值缓存，精度更高、KV 显存占用加倍，并使用 FlashAttention 解码。",
       choices=("fp8", "bf16")),
    _s("ATTENTION_BACKEND", "str", None, HARDWARE,
       "Prefill attention: fa3 (Hopper), fa2, or portable (PyTorch SDPA / Triton). Default: portable on ROCm, fa3 on SM90, fa2 elsewhere (portable if flash-attn is absent).",
       "预填充注意力后端，可选 fa3（Hopper）、fa2 或 portable（PyTorch SDPA / Triton）。默认在 ROCm 上使用 portable，在 SM90 上使用 fa3，在其他 GPU 上使用 fa2（未安装 flash-attn 时回退为 portable）。",
       choices=("fa2", "fa3", "portable")),
    _s("SM90_FA3_KV", "bool", "1", HARDWARE,
       "SM90: contiguous FP8 KV cache with FA3 prefill.",
       "在 SM90 上使用连续 FP8 KV 缓存，并通过 FA3 执行预填充。", advanced=True),
    _s("SM90_FP8_NSPLIT", "int", None, HARDWARE,
       "SM90: split-KV count of FP8 decode attention. Default: from SM count.",
       "SM90 上 FP8 解码注意力的 split-KV 分块数，默认根据 SM 数量确定。", advanced=True),
    _s("FUSED_DECODE_NSPLIT", "int", "32", HARDWARE,
       "Split count of the fused T=4 decode attention (non-SM90).",
       "非 SM90 架构上，融合 T=4 解码注意力的分块数。", advanced=True),
    _s("UNIFIED_DECODE_GRAPH", "bool", None, HARDWARE,
       "Single CUDA graph per speculative step. Default: on for SM90.",
       "每个推测解码步骤使用单个 CUDA 图；SM90 默认启用。", advanced=True),
    _s("FUSED_FP8_DECODE", "bool", None, HARDWARE,
       "FP8xFP8 decode trunk with fused Split-K epilogues. Default: on for SM90.",
       "使用 FP8×FP8 解码主干，并融合 Split-K 后处理；SM90 默认启用。", advanced=True),
    _s("VIT_FP8_OPT", "bool", None, HARDWARE,
       "FP8 ViT blocks. Default: on for SM90.",
       "使用 FP8 ViT 模块；SM90 默认启用。", advanced=True),
    _s("GDN_PREFILL_GVA", "bool", "1", HARDWARE,
       "Grouped-value GDN prefill preprocessing.",
       "在 GatedDeltaNet（GDN）预填充阶段启用按 value 分组的预处理。", advanced=True),
    _s("PREFILL_CHUNK", "int", "2048", HARDWARE,
       "Maximum tokens per prefill chunk (default: 2048; set to 1024 on 8 GB GPUs to cut transient prefill VRAM by ~120-160 MiB with no single-frame speed penalty).",
       "单次预填充块的最大 token 数（默认 2048；8 GB 显存 GPU 可设为 1024，减少约 120–160 MiB 峰值激活显存且不影响单帧速度）。",
       advanced=True),
    _s("PINNED_EMBED_OFFLOAD", "bool", "0", HARDWARE,
       "Keep embed_tokens in zero-copy pinned host RAM (via cudaHostGetDevicePointer) to save ~2 GB VRAM; CUDA-graph compatible.",
       "将 embed_tokens 驻留在零拷贝锁页主机内存中（通过 cudaHostGetDevicePointer），可节省约 2 GB 显存且兼容 CUDA Graph。",
       advanced=True),
    _s("W4_MLP", "str", "off", HARDWARE,
       "Quantize transformer MLP weights (gate/up/down) to 4-bit group-128 with W4A16 decode and W4A8 prefill (off, qqq, fp8_f16, fp8_f32). Recommended: qqq with W4_CALIB_PATH.",
       "将 Transformer MLP 权重（gate/up/down）量化为 4-bit group-128，解码走 W4A16、预填充走 W4A8（可选 off、qqq、fp8_f16、fp8_f32）。推荐使用 qqq 并配合 W4_CALIB_PATH。",
       advanced=True, choices=("off", "qqq", "fp8_f16", "fp8_f32")),
    _s("W4_CALIB_PATH", "str", "", HARDWARE,
       "Optional calibration or pre-packed GPTQ file (.pt) for W4_MLP; scales are absorbed into norm2 and up_proj with zero runtime overhead.",
       "可选的 W4_MLP 校准或预打包 GPTQ 文件（.pt），缩放因子直接吸收进 norm2 与 up_proj，零运行时开销。",
       advanced=True),
    _s("W4_MLP_SKIP_LAYERS", "str", "1,7,9,11", HARDWARE,
       "Comma-separated transformer layer indices to keep in FP8 when W4_MLP is enabled (default: '1,7,9,11'). Set to '' or 'none' for 0-skip (all 32 layers in W4).",
       "启用 W4_MLP 时保留为 FP8 的 Transformer 层索引（逗号分隔，默认 '1,7,9,11'）；设为 '' 或 'none' 表示全部 32 层均使用 W4（0-skip）。",
       advanced=True),
    _s("W4_LM_HEAD", "bool", "0", HARDWARE,
       "Quantize lm_head to 4-bit group-128 (saves ~500 MB VRAM on 8 GB GPUs; requires PHASE_ADAPTIVE_DRAFT=0, MTP_ACTION_GRAMMAR=0, GRAMMAR_SPARSE_HEAD=0).",
       "将 lm_head 量化为 4-bit group-128（在 8 GB GPU 上额外节省约 500 MB 显存；需配合 PHASE_ADAPTIVE_DRAFT=0、MTP_ACTION_GRAMMAR=0、GRAMMAR_SPARSE_HEAD=0）。",
       advanced=True),
    # ── tensor parallelism ───────────────────────────────────────────────────
    _s("TP_SIZE", "int", "1", PARALLEL, "1 or 2 GPUs.", "使用 1 张或 2 张 GPU。"),
    _s("TP2_ALLOW_ANY_PAIR", "bool", "0", PARALLEL,
       "Accept any peer-capable GPU pair (e.g. NVSwitch SXM5), not only NVLink-bridged NV12.",
       "允许任意支持 GPU 对等访问的双卡组合（如 NVSwitch SXM5），不局限于 NVLink 桥接的 NV12 组合。"),
    _s("TP2_ALLOW_PCIE_NV12_PAIR", "bool", "0", PARALLEL,
       "Accept a PCIe pair reported as NV12.",
       "允许拓扑报告为 NV12 的 PCIe 双卡组合。", advanced=True),
    _s("TP2_SHARD_VIT", "bool", "0", PARALLEL, "Shard the ViT across both GPUs.",
       "将 ViT 分片到两张 GPU 上运行。", advanced=True),
    _s("TP2_P2P_STRICT_FENCE", "bool", None, PARALLEL,
       "Use system-scope fences in the TP2 all-reduce. Default: on for shm, off for p2p.",
       "在 TP2 all-reduce 中使用系统作用域的内存栅栏；默认在 shm 下启用，在 p2p 下禁用。",
       advanced=True),
    _s("TP2_TRANSPORT", "str", "auto", PARALLEL,
       "TP2 collective transport: auto (NVLink/CUDA P2P when supported, else zero-copy mapped host SHM), p2p, or shm.",
       "TP2 通信传输后端：auto（支持时使用 NVLink/CUDA P2P，否则使用零拷贝映射主机共享内存）、p2p 或 shm。",
       advanced=True, choices=("auto", "p2p", "shm")),
    _s("TP_RANK", "int", "0", PARALLEL, "Set by the runtime for the Rank-1 worker; do not set.",
       "由运行时为 Rank-1 工作进程设置，请勿手动设置。",
       advanced=True),
    # ── diagnostics ──────────────────────────────────────────────────────────
    _s("STRICT_NO_POST_WARMUP_JIT", "bool", "0", DEBUG,
       "Raise on any Triton compilation after warmup.",
       "预热完成后，若再次发生 Triton 编译则抛出异常。", advanced=True),
    _s("SPEC_DIAG", "bool", "0", DEBUG, "Record per-hop speculative-decoding diagnostics.",
       "记录推测解码每一跳的诊断信息。",
       advanced=True),
    _s("VISION_CACHE_AUDIT", "bool", "0", DEBUG,
       "Check every VISION_FEATURE_CACHE hit against an uncached ViT pass.",
       "每次 VISION_FEATURE_CACHE 命中时，重新运行一次不使用缓存的 ViT 计算以核对结果。", advanced=True),
)

BY_NAME: dict[str, Setting] = {s.name: s for s in SETTINGS}
if len(BY_NAME) != len(SETTINGS):
    raise RuntimeError("duplicate setting names")


# ── reading ──────────────────────────────────────────────────────────────────

def _raw(name: str, environ) -> str | None:
    try:
        setting = BY_NAME[name]
    except KeyError:
        raise KeyError(f"{name} is not a declared setting; add it to config.SETTINGS") from None
    source = os.environ if environ is None else environ
    value = source.get(name)
    return setting.default if value is None else value


def is_disabled(value: str | None) -> bool:
    """True for a path-like setting explicitly switched off (0, none, off, false or empty)."""
    return value is not None and str(value).strip().lower() in _DISABLED


def parse_w4_skip_layers(raw: str | None = None, environ=None) -> set[int]:
    """Parse W4_MLP_SKIP_LAYERS into a set of integer layer indices.

    Unset defaults to ``{1, 7, 9, 11}`` via the config registry; explicit empty
    string, ``'none'``, ``'off'``, or ``'false'`` returns an empty set (0-skip).
    """
    val = get_str("W4_MLP_SKIP_LAYERS", environ=environ) if raw is None else raw
    text = (val or "").strip()
    if not text or text.lower() in ("none", "off", "false"):
        return set()
    return {int(tok.strip()) for tok in text.split(",") if tok.strip()}


def get_str(name: str, environ=None) -> str | None:
    value = _raw(name, environ)
    choices = BY_NAME[name].choices
    if choices is not None and value is not None and value not in choices:
        raise ValueError(f"{name}={value!r}; use one of {', '.join(choices)}")
    return value


def get_bool(name: str, default: bool | None = None, environ=None) -> bool:
    """``default`` is required for settings whose default depends on the hardware."""
    raw = _raw(name, environ)
    if raw is None:
        if default is None:
            raise KeyError(f"{name} has no static default; pass one")
        return default
    value = raw.strip().lower()
    if value in _TRUE:
        return True
    if value in _FALSE:
        return False
    raise ValueError(f"{name}={raw!r} is not a boolean (use 1/0, true/false, on/off)")


def get_int(name: str, default: int | None = None, environ=None) -> int:
    raw = _raw(name, environ)
    if raw is None:
        if default is None:
            raise KeyError(f"{name} has no static default; pass one")
        return default
    try:
        return int(raw)
    except ValueError:
        raise ValueError(f"{name}={raw!r} is not an integer") from None


def get_float(name: str, environ=None) -> float:
    raw = _raw(name, environ)
    try:
        value = float(raw)
    except (TypeError, ValueError):
        raise ValueError(f"{name}={raw!r} is not a number") from None
    if not math.isfinite(value):
        raise ValueError(f"{name}={raw!r} must be finite")
    return value


_GETTERS = {"bool": get_bool, "int": get_int, "float": get_float, "str": get_str, "path": get_str}


def validate(environ=None) -> None:
    """Parse every setting that has a value, so a typo fails at startup, not mid-run."""
    for setting in SETTINGS:
        if _raw(setting.name, environ) is not None:
            _GETTERS[setting.kind](setting.name, environ=environ)


# ── defaults ─────────────────────────────────────────────────────────────────

def _module_installed(name: str) -> bool:
    import importlib.util
    return importlib.util.find_spec(name) is not None


def recommended_backend() -> str:
    """FA3 only builds for Hopper; ROCm and flash-attn-less installs fall back to portable."""
    try:
        import torch
        if getattr(torch.version, "hip", None) is not None:
            return "portable"
        if torch.cuda.is_available() and torch.cuda.get_device_capability() != (9, 0):
            return "fa2" if _module_installed("flash_attn") else "portable"
    except Exception:
        pass
    if _module_installed("flash_attn_interface"):
        return "fa3"
    return "fa2" if _module_installed("flash_attn") else "portable"


def apply_defaults(environ: MutableMapping[str, str] | None = None) -> None:
    """Write the default of every unset setting into the environment, then validate."""
    env = os.environ if environ is None else environ
    if not env.get("ATTENTION_BACKEND"):
        env["ATTENTION_BACKEND"] = recommended_backend()
    # Turning a feature off also turns off what depends on it, unless set explicitly.
    if is_disabled(env.get("DRAFT_VOCAB")):
        env.setdefault("PHASE_ADAPTIVE_DRAFT", "0")
        env.setdefault("MTP_ACTION_GRAMMAR", "0")
    if "ACTION_GRAMMAR" in env and not get_bool("ACTION_GRAMMAR", environ=env):
        env.setdefault("MTP_ACTION_GRAMMAR", "0")
        env.setdefault("GRAMMAR_SPARSE_HEAD", "0")
    for setting in SETTINGS:
        if setting.default is not None:
            env.setdefault(setting.name, setting.default)
    validate(env)


def snapshot(environ=None) -> dict[str, str | None]:
    """Effective value of every setting, for the startup log record."""
    return {setting.name: _raw(setting.name, environ) for setting in SETTINGS}


# ── documentation ────────────────────────────────────────────────────────────

_DOC_SECTIONS = (
    (MODEL, "model", "Model and Capacity", "模型与容量",
     "Checkpoint location, KV cache capacity and the context length used during fine-tuning.",
     "查询模型检查点位置、KV 缓存容量，以及微调时的上下文长度。"),
    (CONTEXT, "context", "Context and Reasoning History", "上下文与思考历史",
     "Action-frame windows, retained thoughts and cache maintenance. Frame counts here are distinct from the token capacity set by MAX_LEN.",
     "控制动作帧窗口、保留的思考轮数和缓存整理。这里的帧数窗口与 MAX_LEN 的 token 容量是不同的限制。"),
    (SAMPLING, "sampling", "Sampling", "采样",
     "Target-model temperature and top-p settings for thoughts and actions. You can try adjusting them yourself for better results in a particular game. Draft proposal temperatures are listed under [MTP](#mtp).",
     "分别设置目标模型生成思考和动作时的温度与 top-p，可以尝试自行调节以在具体游戏中获得更好的效果；草稿提议温度见 [MTP](#mtp) 章节。"),
    (MTP, "mtp", "Speculative Decoding (MTP)", "推测解码（MTP）",
     "Draft vocabularies, proposal temperatures, draft hops and MTP cache management.",
     "查询草稿词表、提议温度、草稿跳数和 MTP 缓存管理参数。"),
    (ACTION, "action", "Action Grammar and Validation", "动作语法与校验",
     "Grammar constraints during generation and retries when a reply has an invalid format.",
     "控制生成过程中的动作语法约束，以及回复格式不合法时的重试。"),
    (SERVER, "server", "Server Limits and Resources", "服务限制与资源",
     "Request output limits, image-echo permissions, CPU threads and startup warmup. Host, port and session flags are listed in the [CLI reference](#command-line).",
     "设置请求输出上限、图像回传权限、CPU 线程数和启动预热。监听地址、端口及会话选项见[命令行参数](#command-line)。"),
    (HARDWARE, "hardware", "KV Cache and Compute Backends", "KV 缓存与计算后端",
     "KV cache precision, attention backends and architecture-specific kernel switches.",
     "选择 KV 缓存精度、注意力后端，以及特定 GPU 架构的计算内核开关。"),
    (PARALLEL, "parallel", "Tensor Parallelism (TP2)", "双卡张量并行（TP2）",
     "GPU count, supported pairs and two-GPU execution options. TP_RANK is set by the runtime and should not be configured manually.",
     "设置 GPU 数量、双卡组合及并行执行选项。TP_RANK 由运行时设置，请勿手动修改。"),
    (DEBUG, "diagnostics", "Diagnostics and Auditing", "诊断与审计",
     "Advanced checks for post-warmup compilation, speculative decoding and vision-cache correctness.",
     "用于检查预热后编译、推测解码和视觉缓存正确性的高级诊断开关。"),
)


_DOC_CLI_FLAGS = (
    ("--reasoning-temperature FLOAT", "1.0",
     "Thought temperature; finite and positive. Overrides REASONING_TEMPERATURE.",
     "思考采样温度，必须为有限正数。覆盖 REASONING_TEMPERATURE。"),
    ("--reasoning-top-p FLOAT", "0.95",
     "Thought top-p in (0, 1]. Overrides REASONING_TOP_P.",
     "思考 top-p，范围为 (0, 1]。覆盖 REASONING_TOP_P。"),
    ("--action-temperature FLOAT", "1.0",
     "Action temperature; finite and positive. Overrides ACTION_TEMPERATURE.",
     "动作采样温度，必须为有限正数。覆盖 ACTION_TEMPERATURE。"),
    ("--action-top-p FLOAT", "0.99",
     "Action top-p in (0, 1]. Overrides ACTION_TOP_P.",
     "动作 top-p，范围为 (0, 1]。覆盖 ACTION_TOP_P。"),
    ("--reasoning / --no-reasoning", "--reasoning",
     "Select Reasoning with retained thought history, or Instant (actions only). See the startup examples above.",
     "选择 Reasoning（思考与思考历史）或 Instant（仅动作）；见上方启动示例。"),
    ("--action-window-frames N", "120 / 135",
     "Frames kept, including the current frame. Uses ACTION_WINDOW_FRAMES if set; otherwise 120 with reasoning or 135 without.",
     "保留的帧数，包含当前帧。优先读取 ACTION_WINDOW_FRAMES；未设置时，思考模式为 120，纯动作模式为 135。"),
    ("--reasoning-history-rounds N", "REASONING_HISTORY_ROUNDS (15)",
     "Thought rounds kept in the protected prefix; 0 keeps none. Reasoning mode only.",
     "受保护前缀中保留的思考轮数；0 表示不保留。仅用于思考模式。"),
    ("--force-thinking-steps N", "FORCE_THINKING_STEPS (120)",
     "Force a thought on turn N when the preceding N-1 turns had none. A thought or session reset restarts the count; 1 forces every turn, <= 0 disables. Reasoning mode only.",
     "前 N-1 轮均未思考时，在第 N 轮强制思考。思考或会话重置后重新计数；1 表示每轮强制思考，<= 0 表示禁用。仅用于思考模式。"),
    ("--host", "0.0.0.0", "Listen address.", "监听地址。"),
    ("--port", "8000", "Listen port.", "监听端口。"),
    ("--log-file PATH", "server.jsonl",
     "Structured JSONL log path; entries are appended.", "结构化 JSONL 日志路径，以追加方式写入。"),
    ("--idle-reset-secs S", "10",
     "Reset the session after S seconds of inactivity; <= 0 disables idle resets.",
     "空闲 S 秒后重置会话；<= 0 表示禁用空闲重置。"),
    ("--stateless", "off",
     "Reset the session before every request. Requires --no-reasoning.",
     "每次请求前重置会话，需要同时使用 --no-reasoning。"),
    ("--kv-window N", "MAX_LEN (131072)",
     "KV token window; evict the oldest turns when it is exceeded.",
     "KV token 窗口；超过限制时移除最早的轮次。"),
    ("--run-note TEXT", "\"\"",
     "Free-text label recorded in the startup log.", "写入启动日志的自定义标签。"),
    ("--help / -h", "—", "Show command-line help and exit.", "显示命令行帮助并退出。"),
)


_DOC_STARTUP_EXAMPLES = {
    'zh-CN': r"""<a id="startup-examples"></a>

### 使用 start.sh 启动

以下命令在已完成安装的 `server/` 目录执行，模型路径会从安装时保存的设置读取。采样、模式与窗口参数统一写在 `bash start.sh` 后；修改后重启服务。示例使用默认值，可省略不需要调整的参数。显式采样参数优先于对应环境变量。

**Reasoning：思考与动作分别采样**

```bash
bash start.sh --reasoning \
  --reasoning-temperature 1.0 --reasoning-top-p 0.95 \
  --action-temperature 1.0 --action-top-p 0.99 \
  --action-window-frames 120 --reasoning-history-rounds 15 \
  --force-thinking-steps 120 --idle-reset-secs 3600
```

示例保留 15 轮思考历史、最多 120 帧近期历史。`--force-thinking-steps 120` 在连续 119 轮未思考后强制下一轮思考；思考或会话重置后重新计数。设为 `-1` 只关闭周期性强制思考，模型仍可自行选择思考。

**Instant：仅动作模式**

```bash
bash start.sh --no-reasoning \
  --action-temperature 1.0 --action-top-p 0.99 \
  --action-window-frames 135 --idle-reset-secs 3600
```

只生成动作，使用动作采样参数；保留最近 135 帧，旧帧滑动移除。思考采样参数在此模式下不参与生成。

`--action-window-frames` 是上下文中的帧数上限（含当前帧），不是游戏测试总轮数；总轮数由 Client 的 `--max-steps` 控制。Instant 不接受 `--force-thinking-steps` 或 `--reasoning-history-rounds`。

**更换端口或模型**：在上述命令末尾添加 `--port 8002`，并让 Client 的 API 地址使用同一端口。需要临时覆盖模型路径或上下文容量时：

```bash
MODEL_PATH=/path/to/model MAX_LEN=32768 \
bash start.sh --port 8002 --idle-reset-secs 3600
```
""",
    'en': r"""<a id="startup-examples"></a>

### Start with start.sh

Run these commands from `server/` after installation; the saved model path is loaded automatically. Put sampling, mode and window flags after `bash start.sh`, then restart Server to apply changes. The examples use defaults; omit flags you do not need to change. Explicit sampling flags override the corresponding environment variables.

**Reasoning: separate thought and action sampling**

```bash
bash start.sh --reasoning \
  --reasoning-temperature 1.0 --reasoning-top-p 0.95 \
  --action-temperature 1.0 --action-top-p 0.99 \
  --action-window-frames 120 --reasoning-history-rounds 15 \
  --force-thinking-steps 120 --idle-reset-secs 3600
```

This retains 15 thought rounds and at most 120 recent frames. `--force-thinking-steps 120` forces a thought after 119 consecutive turns without one; a thought or session reset restarts the count. Set it to `-1` to disable periodic forcing while allowing the model to choose when to think.

**Instant: action-only mode**

```bash
bash start.sh --no-reasoning \
  --action-temperature 1.0 --action-top-p 0.99 \
  --action-window-frames 135 --idle-reset-secs 3600
```

Generate actions only, using action sampling settings. Retain the latest 135 frames and slide out older ones. Thought sampling settings do not participate in generation in this mode.

`--action-window-frames` limits context frames, including the current one; it does not set the total test length. Use Client’s `--max-steps` for that. Instant does not accept `--force-thinking-steps` or `--reasoning-history-rounds`.

**Change the port or model**: append `--port 8002` to either command and match that port in Client’s API URL. To override the model path or context capacity for one launch:

```bash
MODEL_PATH=/path/to/model MAX_LEN=32768 \
bash start.sh --port 8002 --idle-reset-secs 3600
```
""",
}


def markdown(lang: str = "en") -> str:
    if lang not in ("en", "zh-CN"):
        raise ValueError(f"Unsupported documentation language: {lang!r}")
    zh = lang == "zh-CN"
    if zh:
        lines = [
            '<h1 align="center">配置附录</h1>',
            "",
            '<p align="center"><a href="CONFIGURATION.md">English</a> · <strong>简体中文</strong> · <a href="INSTALL.zh-CN.md">返回安装指南</a></p>',
            "",
            "<!-- 由 `python -m sash.config --lang zh-CN > docs/CONFIGURATION.zh-CN.md` 生成；请修改 sash/config.py。 -->",
            "",
            "本页是[安装指南](INSTALL.zh-CN.md)的参数附录，A–I 章按主题列出运行时环境变量，第 J 章集中列出命令行参数。",
            "",
            "[阅读约定](#conventions) · [J. 命令行参数](#command-line) · [模型下载设置](INSTALL.zh-CN.md#step-3)",
        ]
    else:
        lines = [
            '<h1 align="center">Configuration Appendix</h1>',
            "",
            '<p align="center"><strong>English</strong> · <a href="CONFIGURATION.zh-CN.md">简体中文</a> · <a href="INSTALL.md">Back to installation</a></p>',
            "",
            "<!-- Generated by `python -m sash.config > docs/CONFIGURATION.md`; edit sash/config.py instead. -->",
            "",
            "This appendix accompanies the [installation guide](INSTALL.md). Chapters A–I group runtime environment variables by topic; chapter J lists command-line flags.",
            "",
            "[Reading Conventions](#conventions) · [J. Command-Line Flags](#command-line) · [Model download settings](INSTALL.md#step-3)",
        ]

    lines += ["", '<table align="center">']
    for start in range(0, len(_DOC_SECTIONS), 3):
        lines.append("  <tr>")
        for index in range(start, min(start + 3, len(_DOC_SECTIONS))):
            _, anchor, title_en, title_zh, _, _ = _DOC_SECTIONS[index]
            title = title_zh if zh else title_en
            lines += [
                '    <td width="33%" align="center">',
                f'      <p align="center"><a href="#{anchor}"><strong>{chr(65 + index)}. {title}</strong></a></p>',
                "    </td>",
            ]
        lines.append("  </tr>")
    lines += ["</table>", "", '<a id="conventions"></a>', "",
              "## 阅读约定" if zh else "## Reading Conventions", ""]

    if zh:
        lines += [
            "**范围与设置方式**",
            "",
            "环境变量定义在 [sash/config.py](../sash/config.py)，命令行选项定义在 [sash/server.py](../sash/server.py)；中英文共用同一组参数和默认值。",
            "对于有对应环境变量的 `python -m sash.server` 命令行选项，显式传入的选项会覆盖该环境变量提供的默认值。",
            "安装后可在 `server/` 目录执行以下命令；两种模式的完整命令见[启动示例](#startup-examples)：",
            "",
            "```bash",
            "MODEL_PATH=/path/to/local/model MAX_LEN=131072 bash start.sh --port 8000",
            "```",
            "",
            "**如何阅读参数表**",
            "",
            "- **类型**：`path` 为路径，`int` 为整数，`float` 为浮点数，`str` 为字符串；`bool` 为布尔值，`1` 启用、`0` 禁用。",
            "- **默认值 `—`**：没有固定默认值，可能需要手动提供，也可能在启动时根据硬件或运行模式确定，具体见该行说明。",
            "- **常用与高级**：每章先列常用参数，再列调优或调试参数。高级参数通常保留默认值；诊断章节的参数均为高级开关。",
        ]
    else:
        lines += [
            "**Scope and setting values**",
            "",
            "Environment variables are declared in [sash/config.py](../sash/config.py), and CLI flags in [sash/server.py](../sash/server.py); both languages share the same settings and defaults.",
            "For `python -m sash.server` flags with a matching environment variable, an explicit flag overrides the default supplied by that variable.",
            "After installation, run the following command from `server/`. See [startup examples](#startup-examples) for both modes:",
            "",
            "```bash",
            "MODEL_PATH=/path/to/local/model MAX_LEN=131072 bash start.sh --port 8000",
            "```",
            "",
            "**Reading the tables**",
            "",
            "- **Types**: `path` is a file or directory path, `int` an integer, `float` a floating-point number, `str` a string, and `bool` a boolean (`1` enables, `0` disables).",
            "- **Default `—`**: No fixed default. The value may be required or resolved at startup from the hardware or mode; see the row's description.",
            "- **Common and advanced**: Each chapter lists common settings before tuning or debugging settings. Normally, keep advanced defaults. All settings in the diagnostics chapter are advanced.",
        ]
    headers = ("参数", "类型", "默认值", "说明") if zh else (
        "Setting", "Type", "Default", "Description")
    for index, (group, anchor, title_en, title_zh, intro_en, intro_zh) in enumerate(_DOC_SECTIONS):
        title = title_zh if zh else title_en
        lines += ["", f'<a id="{anchor}"></a>', "", f"## {chr(65 + index)}. {title}",
                  "", intro_zh if zh else intro_en]
        for advanced in (False, True):
            settings = [s for s in SETTINGS if s.group == group and s.advanced == advanced]
            if not settings:
                continue
            subtitle = ("高级参数" if advanced else "常用参数") if zh else (
                "Advanced Settings" if advanced else "Common Settings")
            lines += ["", f"### {subtitle}", ""]
            rows = []
            for s in settings:
                default = "—" if s.default is None else _doc_code(_display_default(s.default))
                note = (" <em>（高级）</em>" if zh else " <em>(advanced)</em>") if s.advanced else ""
                kind = " | ".join(_doc_code(c) for c in s.choices) if s.choices else s.kind
                description = _doc_text(s.help_zh if zh else s.help)
                rows.append((_doc_code(s.name), kind, default, description + note))
            lines += _doc_table(headers, (26, 10, 18, 46), rows)
    lines += ["", '<a id="command-line"></a>', "",
              "## J. 命令行参数" if zh else "## J. Command-Line Flags", "",
              ("以下选项用于 `python -m sash.server`，也可传给 `bash start.sh`。以下示例均通过 `start.sh` 启动。"
               if zh else "These flags work with `python -m sash.server` and can also be passed to `bash start.sh`. The examples below all use `start.sh`."), ""]
    lines += _DOC_STARTUP_EXAMPLES[lang].strip().splitlines()
    lines += ["", "### 参数列表" if zh else "### Flag Reference", ""]
    cli_headers = ("参数", "默认值", "说明") if zh else ("Flag", "Default", "Description")
    rows = [(_doc_code(flag), _doc_code(default), _doc_text(zh_help if zh else en_help))
            for flag, default, en_help, zh_help in _DOC_CLI_FLAGS]
    lines += _doc_table(cli_headers, (30, 24, 46), rows)
    return "\n".join(lines) + "\n"


def _doc_table(headers, widths, rows) -> list[str]:
    # Width attributes and soft breaks provide a fallback on Markdown hosts
    # that strip inline CSS; fixed layout keeps local previews consistent.
    lines = ['<table width="100%" style="display: table; width: 100%; table-layout: fixed;">',
             "  <thead>", "    <tr>"]
    for label, width in zip(headers, widths):
        lines.append(f'      <th width="{width}%" align="left" scope="col">{label}</th>')
    lines += ["    </tr>", "  </thead>", "  <tbody>"]
    for row in rows:
        lines.append("    <tr>")
        for cell in row:
            lines.append('      <td valign="top" style="vertical-align: top; overflow-wrap: anywhere;">'
                         f'{cell}</td>')
        lines.append("    </tr>")
    return lines + ["  </tbody>", "</table>"]


def _doc_text(value: str) -> str:
    # <wbr> adds a visual break opportunity without changing copied text.
    return escape(value).replace("_", "_<wbr>").replace("/", "/<wbr>")


def _doc_code(value: str) -> str:
    return ('<code style="white-space: normal; overflow-wrap: anywhere;">'
            f'{_doc_text(value)}</code>')


def _display_default(value: str) -> str:
    try:
        return Path(value).relative_to(ROOT).as_posix()
    except ValueError:
        return value


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate the configuration reference as Markdown.")
    parser.add_argument("--lang", choices=("en", "zh-CN"), default="en",
                        help="Documentation language (default: en).")
    args = parser.parse_args()
    sys.stdout.buffer.write(markdown(args.lang).encode("utf-8"))

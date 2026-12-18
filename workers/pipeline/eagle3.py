"""Auto-discovered EAGLE-3 & Native MTP speculative draft heads for µSwarm's pipeline workers.

Supports:
  1. Automatic discovery of verified EAGLE-3 checkpoints on Hugging Face (curated official map +
     HF Hub API search strictly verified against target `hidden_size` & `vocab_size`, safetensors-only,
     zero `trust_remote_code`).
  2. Native zero-dependency PyTorch `Eagle3DraftHead` compatible with:
       - RedHatAI Speculators (`Eagle3Speculator`, e.g. `RedHatAI/Qwen3-32B-speculator.eagle3`)
       - NVIDIA EAGLE-3 (`nvidia/Llama-3.3-70B-Instruct-Eagle3`, etc.)
       - yuhuili / AngelSlim / SGLang (`LlamaForCausalLMEagle3`)
     Runs on Stage N-1 (or local Tail in Shielded mode) with preallocated static KV cache,
     optional CUDA Graph acceleration, and <0.4 ms/token drafting (~75-90% acceptance!).
  3. Built-in Native MTP (`DeepSeek-V3`, `Qwen3.5`, `Qwen4`) detection & single-step head support.
"""

from __future__ import annotations

import json
import math
import os
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    import torch
    import torch.nn.functional as F
    from safetensors import safe_open
    from torch import nn
except ImportError:  # Apple Silicon MLX-only venv: discovery helpers still work without PyTorch
    class _DummyTorch:
        @staticmethod
        def inference_mode():
            return lambda fn: fn

    torch = _DummyTorch()  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    safe_open = None  # type: ignore[assignment]

    class _DummyNN:
        Module = object

    nn = _DummyNN()  # type: ignore[assignment]

# Curated verified safetensors DFlash2 parallel block-diffusion drafters (4-6 accepted tokens/step in 1 forward pass!).
# Normalized repo keys strip precision suffixes (`-fp8`, `-bf16`, `-nvfp4`, `-int4`, `-awq`, `-gptq`).
CURATED_DFLASH_MAP: Dict[str, str] = {
    "qwen/qwen4-35b-a3b": "RadixArk/Qwen4-35B-A3B-Dflash2",
    "qwen/qwen3.8-27b": "incoai/Qwen3.8-27B-DFlash2",
    "qwen/qwen3.8-flash-next": "incoai/Qwen3.8-Flash-Next-DFlash2",
    "qwen/qwen3.6-35b-a3b": "incoai/Qwen3.6-35B-A3B-DFlash2",
}

# Curated verified safetensors EAGLE-3 draft heads (exact verifier match, zero pickle/remote code).
CURATED_EAGLE3_MAP: Dict[str, str] = {
    "qwen/qwen3-32b": "RedHatAI/Qwen3-32B-speculator.eagle3",
    "qwen/qwen3-14b": "RedHatAI/Qwen3-14B-speculator.eagle3",
    "qwen/qwen3-8b": "RedHatAI/Qwen3-8B-speculator.eagle3",
    "qwen/qwen3-4b": "RedHatAI/Qwen3-4B-speculator.eagle3",
    "qwen/qwen3-30b-a3b": "RedHatAI/Qwen3-30B-A3B-speculator.eagle3",
    "qwen/qwen3-235b-a22b": "RedHatAI/Qwen3-235B-A22B-speculator.eagle3",
    "meta-llama/llama-3.1-8b-instruct": "RedHatAI/Llama-3.1-8B-Instruct-speculator.eagle3",
    "meta-llama/llama-3.3-70b-instruct": "RedHatAI/Llama-3.3-70B-Instruct-speculator.eagle3",
    "openai/gpt-oss-20b": "RedHatAI/gpt-oss-20b-speculator.eagle3",
    "openai/gpt-oss-120b": "RedHatAI/gpt-oss-120b-speculator.eagle3",
}


def default_eagle3_tap_layers(num_hidden_layers: int, eagle_cfg: Optional[dict[str, Any]] = None) -> List[int]:
    """Return the 3 zero-indexed transformer layer outputs (`global_idx`) whose hidden states
    feed EAGLE-3's `fc` fusion layer.

    Matches vLLM / SGLang / Speculators convention:
      HF `outputs.hidden_states[k]` is the output of `layers[k - 1]`.
      Default HF indices `[2, N // 2, N - 3]` -> 0-indexed layer outputs `[1, N // 2 - 1, N - 4]`.
    """
    if isinstance(eagle_cfg, dict):
        explicit = eagle_cfg.get("eagle_aux_hidden_state_layer_ids") or eagle_cfg.get("aux_hidden_state_layers")
        if isinstance(explicit, list) and len(explicit) == 3:
            # Explicit IDs follow HF hidden_states convention (1-based after embed); convert safely.
            return [max(0, min(num_hidden_layers - 1, int(i) - 1)) for i in explicit]
    if num_hidden_layers < 6:
        return [0, max(0, num_hidden_layers // 2 - 1), max(0, num_hidden_layers - 1)]
    return [1, num_hidden_layers // 2 - 1, num_hidden_layers - 4]


def _extract_eagle3_layer_cfg(raw_cfg: dict[str, Any]) -> Tuple[dict[str, Any], int, int, bool]:
    """Normalize both RedHatAI Speculators (`transformer_layer_config`) and flat `LlamaForCausalLMEagle3` configs."""
    tcfg = raw_cfg.get("transformer_layer_config") if isinstance(raw_cfg.get("transformer_layer_config"), dict) else raw_cfg
    hidden_size = int(tcfg.get("hidden_size") or raw_cfg.get("hidden_size") or 0)
    target_hidden = int(raw_cfg.get("target_hidden_size") or hidden_size)
    vocab_size = int(tcfg.get("vocab_size") or raw_cfg.get("vocab_size") or 0)
    norm_before_residual = bool(raw_cfg.get("norm_before_residual", False))
    return tcfg, target_hidden, vocab_size, norm_before_residual


def _is_dflash_config(raw_cfg: dict[str, Any]) -> bool:
    archs = [str(a).lower() for a in (raw_cfg.get("architectures") or [])]
    if any("dflash" in a for a in archs):
        return True
    return isinstance(raw_cfg.get("dflash_config"), dict)


def dflash_tap_layers(num_hidden_layers: int, cfg: Optional[dict[str, Any]] = None) -> List[int]:
    """Return 0-indexed target decoder layer IDs tapped into a DFlash / DFlash2 draft model."""
    dcfg = (cfg.get("dflash_config") if isinstance(cfg, dict) and isinstance(cfg.get("dflash_config"), dict) else cfg) or {}
    explicit = dcfg.get("target_layer_ids")
    if isinstance(explicit, list) and explicit:
        return [max(0, min(max(0, num_hidden_layers - 1), int(i))) for i in explicit]
    # Standard evenly spaced 5-layer fallback if a checkpoint omits target_layer_ids.
    n = max(1, int(num_hidden_layers))
    count = min(5, n)
    if count == 1:
        return [n - 1]
    return [min(n - 1, max(0, round(i * (n - 1) / (count - 1)))) for i in range(count)]


def _normalize_target_repo_key(repo: str) -> str:
    low = repo.strip().lower()
    for suf in ("-fp8", "-bf16", "-fp16", "-nvfp4", "-mxfp4", "-int4", "-int8", "-awq", "-gptq", "-w4a16", "-w8a8"):
        if low.endswith(suf):
            low = low[: -len(suf)]
    return low


def _is_eagle3_config(raw_cfg: dict[str, Any]) -> bool:
    archs = [str(a).lower() for a in (raw_cfg.get("architectures") or [])]
    if any("eagle3" in a for a in archs):
        return True
    if str(raw_cfg.get("speculators_model_type", "")).lower() == "eagle3":
        return True
    sc = raw_cfg.get("speculators_config")
    if isinstance(sc, dict) and str(sc.get("algorithm", "")).lower() == "eagle3":
        return True
    return False


def _http_json(url: str, timeout: float = 4.0) -> Optional[Any]:
    req = urllib.request.Request(url, headers={"User-Agent": "uSwarm"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None


def _verify_hf_dflash_candidate(repo_id: str, target_hidden: int, target_vocab: int, num_layers: int = 0, timeout: float = 4.0) -> Optional[dict[str, Any]]:
    meta = _http_json(f"https://huggingface.co/api/models/{urllib.parse.quote(repo_id, safe='/')}", timeout=timeout)
    if not isinstance(meta, dict):
        return None
    siblings = [str(s.get("rfilename", "")) for s in (meta.get("siblings") or [])]
    if not any(f.endswith(".safetensors") for f in siblings):
        return None
    cfg = _http_json(f"https://huggingface.co/{repo_id}/resolve/main/config.json", timeout=timeout)
    if not isinstance(cfg, dict) or not _is_dflash_config(cfg):
        return None
    cand_hidden = int(cfg.get("hidden_size") or 0)
    cand_vocab = int(cfg.get("vocab_size") or 0)
    if cand_hidden != target_hidden or cand_vocab != target_vocab:
        return None
    dcfg = cfg.get("dflash_config") if isinstance(cfg.get("dflash_config"), dict) else {}
    # Reject MLA-only DFlash checkpoints for now unless GQA/standard attention.
    if str(dcfg.get("attention_mode") or "gqa").lower() == "mla":
        return None
    target_ids = dcfg.get("target_layer_ids")
    if num_layers > 0 and isinstance(target_ids, list) and any(int(i) >= num_layers for i in target_ids):
        return None
    return {
        "repo_id": repo_id,
        "kind": "dflash2" if dcfg.get("selector_rank") else "dflash",
        "verifier": str(meta.get("cardData", {}).get("base_model") or "") if isinstance(meta.get("cardData"), dict) else None,
        "draft_vocab_size": int(cfg.get("draft_vocab_size") or cand_vocab),
        "config": cfg,
    }


def _verify_hf_eagle3_candidate(repo_id: str, target_hidden: int, target_vocab: int, timeout: float = 4.0) -> Optional[dict[str, Any]]:
    meta = _http_json(f"https://huggingface.co/api/models/{urllib.parse.quote(repo_id, safe='/')}", timeout=timeout)
    if not isinstance(meta, dict):
        return None
    siblings = [str(s.get("rfilename", "")) for s in (meta.get("siblings") or [])]
    # Security & portability: only auto-download safetensors EAGLE-3 checkpoints (never pickle .bin!).
    if not any(f.endswith(".safetensors") for f in siblings):
        return None
    cfg = _http_json(f"https://huggingface.co/{repo_id}/resolve/main/config.json", timeout=timeout)
    if not isinstance(cfg, dict) or not _is_eagle3_config(cfg):
        return None
    _tcfg, cand_hidden, cand_vocab, _ = _extract_eagle3_layer_cfg(cfg)
    if cand_hidden != target_hidden or cand_vocab != target_vocab:
        return None
    verifier = ((cfg.get("speculators_config") or {}).get("verifier") or {}).get("name_or_path")
    return {
        "repo_id": repo_id,
        "verifier": verifier,
        "draft_vocab_size": int(cfg.get("draft_vocab_size") or cand_vocab),
        "config": cfg,
    }


def _infer_repo_from_model_dir(model_dir: str) -> Optional[str]:
    p = Path(model_dir).resolve()
    for part in p.parts:
        if part.startswith("models--"):
            bits = part[len("models--") :].split("--")
            if len(bits) >= 2:
                return f"{bits[0]}/{'-'.join(bits[1:])}" if len(bits) > 2 else f"{bits[0]}/{bits[1]}"
    return None


def discover_eagle3_repo(
    model_dir: str,
    repo_id: Optional[str] = None,
    timeout: float = 4.0,
    hidden_size: int = 0,
    vocab_size: int = 0,
    num_layers: int = 0,
) -> Optional[dict[str, Any]]:
    """Auto-discover a verified `.safetensors` DFlash2 or EAGLE-3 draft head on Hugging Face for `model_dir` / `repo_id`.

    Strictly checks `hidden_size` & `vocab_size` against the target model's `config.json` (or passed
    dimensions in All-Cloud mode) so a mismatched draft head is never returned.
    """
    target_hidden = int(hidden_size or 0)
    target_vocab = int(vocab_size or 0)
    target_layers = int(num_layers or 0)
    cfg_path = Path(model_dir) / "config.json" if model_dir else None
    if cfg_path is not None and cfg_path.exists():
        try:
            raw_target = json.loads(cfg_path.read_text(encoding="utf-8"))
            tcfg = raw_target.get("text_config") or raw_target
            if target_hidden <= 0:
                target_hidden = int(tcfg.get("hidden_size") or 0)
            if target_vocab <= 0:
                target_vocab = int(tcfg.get("vocab_size") or 0)
            if target_layers <= 0:
                target_layers = int(tcfg.get("num_hidden_layers") or tcfg.get("n_layer") or 0)
        except Exception:
            pass
    if target_hidden <= 0 or target_vocab <= 0:
        return None

    inferred_repo = (repo_id or (_infer_repo_from_model_dir(model_dir) if model_dir else None) or "").strip()
    norm_repo = inferred_repo.lower()
    base_repo = _normalize_target_repo_key(norm_repo)
    num_layers = target_layers

    # 1. Curated verified official DFlash2 parallel drafters (instant 1-request verification)
    dflash_curated = CURATED_DFLASH_MAP.get(norm_repo) or CURATED_DFLASH_MAP.get(base_repo)
    if dflash_curated:
        cand = _verify_hf_dflash_candidate(dflash_curated, target_hidden, target_vocab, num_layers=num_layers, timeout=timeout)
        if cand is not None:
            return cand

    # 2. Curated verified official EAGLE-3 heads (instant 1-request verification)
    eagle_curated = CURATED_EAGLE3_MAP.get(norm_repo) or CURATED_EAGLE3_MAP.get(base_repo)
    if eagle_curated:
        cand = _verify_hf_eagle3_candidate(eagle_curated, target_hidden, target_vocab, timeout=timeout)
        if cand is not None:
            return cand

    # 3. Automatic HF Hub search fallback (DFlash2 first, then EAGLE-3)
    raw_short = inferred_repo.split("/")[-1] if inferred_repo else Path(model_dir).name
    short_name = _normalize_target_repo_key(raw_short)
    if not short_name or len(short_name) < 3:
        return None
    q_df = urllib.parse.quote(f"{short_name} DFlash2")
    df_items = _http_json(f"https://huggingface.co/api/models?search={q_df}&sort=downloads&limit=6", timeout=timeout)
    if isinstance(df_items, list):
        for item in df_items:
            cid = str(item.get("id") or "")
            if not cid or short_name not in cid.lower():
                continue
            cand = _verify_hf_dflash_candidate(cid, target_hidden, target_vocab, num_layers=num_layers, timeout=timeout)
            if cand is not None:
                return cand
    q = urllib.parse.quote(f"{short_name} eagle3")
    items = _http_json(f"https://huggingface.co/api/models?search={q}&sort=downloads&limit=8", timeout=timeout)
    if not isinstance(items, list):
        return None
    for item in items:
        cid = str(item.get("id") or "")
        if not cid or "thinking" in cid.lower() and "thinking" not in norm_repo:
            continue
        cand = _verify_hf_eagle3_candidate(cid, target_hidden, target_vocab, timeout=timeout)
        if cand is not None:
            v = str(cand.get("verifier") or "").lower()
            if not v or not norm_repo or v == norm_repo or short_name in v:
                return cand
    return None


def download_eagle3_repo(repo_id: str) -> str:
    """Download only `config.json` + `*.safetensors` of a verified EAGLE-3 head (never remote python code)."""
    from huggingface_hub import snapshot_download

    return snapshot_download(repo_id, allow_patterns=["config.json", "*.safetensors", "model.safetensors.index.json"])


# ---------------------------------------------------------------------------
# Fast, CUDA-Graph-safe PyTorch EAGLE-3 Draft Head (zero external deps)
# ---------------------------------------------------------------------------

class _RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        var = xf.pow(2).mean(dim=-1, keepdim=True)
        out = xf * torch.rsqrt(var + self.eps)
        return (out.to(orig_dtype)) * self.weight


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    # cos, sin: [1, L, head_dim] -> [1, 1, L, head_dim]
    cos_u = cos.unsqueeze(1)
    sin_u = sin.unsqueeze(1)
    return (q * cos_u) + (_rotate_half(q) * sin_u), (k * cos_u) + (_rotate_half(k) * sin_u)


class _Eagle3SessionState:
    def __init__(self, num_kv_heads: int, max_seq_len: int, head_dim: int, device: torch.device, dtype: torch.dtype) -> None:
        self.k_cache = torch.zeros((1, num_kv_heads, max_seq_len, head_dim), device=device, dtype=dtype)
        self.v_cache = torch.zeros((1, num_kv_heads, max_seq_len, head_dim), device=device, dtype=dtype)
        self.seq_len = 0
        self.max_seq_len = max_seq_len


class Eagle3DraftHead(nn.Module):
    """Self-contained 1-layer EAGLE-3 speculative draft head with static KV cache and CUDA Graph decode."""

    def __init__(
        self,
        eagle_dir: str,
        device: torch.device,
        dtype: torch.dtype,
        num_target_layers: int,
        max_seq_len: int = 4096,
        shared_embed_weight: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.eagle_dir = Path(eagle_dir)
        self.device = device
        self.dtype = dtype
        self.max_seq_len = max_seq_len

        raw_cfg = json.loads((self.eagle_dir / "config.json").read_text(encoding="utf-8"))
        self.raw_cfg = raw_cfg
        tcfg, target_hidden, target_vocab, norm_before_residual = _extract_eagle3_layer_cfg(raw_cfg)
        self.hidden_size = int(tcfg["hidden_size"])
        self.target_hidden_size = target_hidden
        self.target_vocab_size = target_vocab
        self.draft_vocab_size = int(raw_cfg.get("draft_vocab_size") or target_vocab)
        self.num_heads = int(tcfg["num_attention_heads"])
        self.num_kv_heads = int(tcfg.get("num_key_value_heads") or self.num_heads)
        self.head_dim = int(tcfg.get("head_dim") or (self.hidden_size // self.num_heads))
        self.intermediate_size = int(tcfg["intermediate_size"])
        self.rms_eps = float(tcfg.get("rms_norm_eps", 1e-6))
        self.rope_theta = float(tcfg.get("rope_theta", 10000.0))
        self.norm_before_residual = norm_before_residual
        self.tap_layers = default_eagle3_tap_layers(num_target_layers, raw_cfg)

        # Build weights directly on target device
        self.embed_tokens = nn.Embedding(self.target_vocab_size, self.hidden_size, device=device, dtype=dtype)
        self.fc = nn.Linear(3 * self.target_hidden_size, self.hidden_size, bias=False, device=device, dtype=dtype)
        self.input_layernorm = _RMSNorm(self.hidden_size, eps=self.rms_eps).to(device=device, dtype=dtype)
        self.hidden_norm = _RMSNorm(self.hidden_size, eps=self.rms_eps).to(device=device, dtype=dtype)
        self.q_proj = nn.Linear(2 * self.hidden_size, self.num_heads * self.head_dim, bias=False, device=device, dtype=dtype)
        self.k_proj = nn.Linear(2 * self.hidden_size, self.num_kv_heads * self.head_dim, bias=False, device=device, dtype=dtype)
        self.v_proj = nn.Linear(2 * self.hidden_size, self.num_kv_heads * self.head_dim, bias=False, device=device, dtype=dtype)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False, device=device, dtype=dtype)
        self.post_attention_layernorm = _RMSNorm(self.hidden_size, eps=self.rms_eps).to(device=device, dtype=dtype)
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False, device=device, dtype=dtype)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False, device=device, dtype=dtype)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False, device=device, dtype=dtype)
        self.norm = _RMSNorm(self.hidden_size, eps=self.rms_eps).to(device=device, dtype=dtype)
        self.lm_head = nn.Linear(self.hidden_size, self.draft_vocab_size, bias=False, device=device, dtype=dtype)
        self.register_buffer("d2t", torch.zeros(self.draft_vocab_size, device=device, dtype=torch.long))
        self._has_d2t = False

        self._load_weights(shared_embed_weight)
        self.eval()

        # Precompute full RoPE cos/sin table up to max_seq_len (zero per-step trig overhead!)
        inv_freq = 1.0 / (self.rope_theta ** (torch.arange(0, self.head_dim, 2, device=device, dtype=torch.float32) / self.head_dim))
        pos = torch.arange(0, max_seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("_cos_table", emb.cos().to(dtype), persistent=False)
        self.register_buffer("_sin_table", emb.sin().to(dtype), persistent=False)
        self.register_buffer("_pos_table", torch.arange(0, max_seq_len, device=device, dtype=torch.long), persistent=False)
        self.register_buffer("_zero_scalar", torch.zeros((), device=device, dtype=dtype), persistent=False)
        self.register_buffer("_ninf_scalar", torch.full((), torch.finfo(dtype).min, device=device, dtype=dtype), persistent=False)

        self.sessions: Dict[str, _Eagle3SessionState] = {}
        # Optional single-step CUDA Graph cache for ultra-fast <0.25 ms autoregressive drafting
        self._cg_bundle: Optional[dict[str, Any]] = None
        self._cg_sid: Optional[str] = None
        self._use_cg = device.type == "cuda" and not getattr(torch.version, "hip", None)

    def _load_weights(self, shared_embed_weight: Optional[torch.Tensor]) -> None:
        st_files = sorted(self.eagle_dir.glob("*.safetensors"))
        if not st_files:
            raise FileNotFoundError(f"No .safetensors files in EAGLE-3 directory {self.eagle_dir}")
        raw: Dict[str, torch.Tensor] = {}
        for sf in st_files:
            with safe_open(str(sf), framework="pt", device="cpu") as f:
                for k in f.keys():
                    raw[k] = f.get_tensor(k)

        def _pick(*names: str) -> Optional[torch.Tensor]:
            for n in names:
                if n in raw:
                    return raw[n]
            return None

        def _assign(param_owner: nn.Module, attr: str, tensor: Optional[torch.Tensor], required: bool = True) -> None:
            if tensor is None:
                if required:
                    raise KeyError(f"Missing required EAGLE-3 weight for {attr}")
                return
            t = tensor.to(device=self.device, dtype=self.dtype)
            setattr(param_owner, attr, nn.Parameter(t, requires_grad=False))

        emb_w = _pick("embed_tokens.weight", "model.embed_tokens.weight")
        if emb_w is not None:
            _assign(self.embed_tokens, "weight", emb_w)
        elif shared_embed_weight is not None:
            self.embed_tokens.weight = nn.Parameter(shared_embed_weight.detach().to(device=self.device, dtype=self.dtype), requires_grad=False)

        _assign(self.fc, "weight", _pick("fc.weight", "model.fc.weight"))
        _assign(self.input_layernorm, "weight", _pick("layers.0.input_layernorm.weight", "midlayer.input_layernorm.weight", "model.layers.0.input_layernorm.weight"))
        _assign(self.hidden_norm, "weight", _pick("layers.0.hidden_norm.weight", "midlayer.hidden_norm.weight", "model.layers.0.hidden_norm.weight"))
        _assign(self.q_proj, "weight", _pick("layers.0.self_attn.q_proj.weight", "midlayer.self_attn.q_proj.weight", "model.layers.0.self_attn.q_proj.weight"))
        _assign(self.k_proj, "weight", _pick("layers.0.self_attn.k_proj.weight", "midlayer.self_attn.k_proj.weight", "model.layers.0.self_attn.k_proj.weight"))
        _assign(self.v_proj, "weight", _pick("layers.0.self_attn.v_proj.weight", "midlayer.self_attn.v_proj.weight", "model.layers.0.self_attn.v_proj.weight"))
        _assign(self.o_proj, "weight", _pick("layers.0.self_attn.o_proj.weight", "midlayer.self_attn.o_proj.weight", "model.layers.0.self_attn.o_proj.weight"))
        _assign(self.post_attention_layernorm, "weight", _pick("layers.0.post_attention_layernorm.weight", "midlayer.post_attention_layernorm.weight", "model.layers.0.post_attention_layernorm.weight"))
        _assign(self.gate_proj, "weight", _pick("layers.0.mlp.gate_proj.weight", "midlayer.mlp.gate_proj.weight", "model.layers.0.mlp.gate_proj.weight"))
        _assign(self.up_proj, "weight", _pick("layers.0.mlp.up_proj.weight", "midlayer.mlp.up_proj.weight", "model.layers.0.mlp.up_proj.weight"))
        _assign(self.down_proj, "weight", _pick("layers.0.mlp.down_proj.weight", "midlayer.mlp.down_proj.weight", "model.layers.0.mlp.down_proj.weight"))
        _assign(self.norm, "weight", _pick("norm.weight", "model.norm.weight"))
        _assign(self.lm_head, "weight", _pick("lm_head.weight"))

        d2t_t = _pick("d2t", "model.d2t")
        if d2t_t is not None:
            self.d2t.copy_(d2t_t.to(device=self.device, dtype=torch.long))
            self._has_d2t = True

    def _get_sess(self, session_id: str) -> _Eagle3SessionState:
        s = self.sessions.get(session_id)
        if s is None:
            s = _Eagle3SessionState(self.num_kv_heads, self.max_seq_len, self.head_dim, self.device, self.dtype)
            self.sessions[session_id] = s
        return s

    def close(self, session_id: str) -> None:
        if self._cg_sid == session_id:
            self._cg_sid = None
        self.sessions.pop(session_id, None)

    @torch.inference_mode()
    def truncate(self, session_id: str, new_len: int) -> None:
        s = self.sessions.get(session_id)
        if s is not None:
            s.seq_len = max(0, min(new_len, s.seq_len))

    def _layer_step(
        self,
        embeds: torch.Tensor,
        hidden: torch.Tensor,
        pos_ids: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        attn_mask: Optional[torch.Tensor],
        kv_end: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run the single EAGLE-3 decoder layer + lm_head, updating `k_cache`/`v_cache` at `pos_ids`."""
        bsz, seq_len, _ = hidden.shape
        if self.norm_before_residual:
            hidden_n = self.hidden_norm(hidden)
            residual = hidden_n
        else:
            residual = hidden
            hidden_n = self.hidden_norm(hidden)
        emb_n = self.input_layernorm(embeds)
        attn_in = torch.cat((emb_n, hidden_n), dim=-1)

        q = self.q_proj(attn_in).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(attn_in).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(attn_in).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        cos = self._cos_table.index_select(0, pos_ids).unsqueeze(0)
        sin = self._sin_table.index_select(0, pos_ids).unsqueeze(0)
        q, k = _apply_rope(q, k, cos, sin)

        k_cache.index_copy_(2, pos_ids, k)
        v_cache.index_copy_(2, pos_ids, v)

        if kv_end is not None:
            k_full = k_cache[:, :, :kv_end, :]
            v_full = v_cache[:, :, :kv_end, :]
        else:
            k_full = k_cache
            v_full = v_cache

        if self.num_heads != self.num_kv_heads:
            rep = self.num_heads // self.num_kv_heads
            k_full = k_full.repeat_interleave(rep, dim=1)
            v_full = v_full.repeat_interleave(rep, dim=1)

        attn_out = F.scaled_dot_product_attention(q, k_full, v_full, attn_mask=attn_mask, is_causal=False)
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.num_heads * self.head_dim)
        h = residual + self.o_proj(attn_out)

        res2 = h
        hn = self.post_attention_layernorm(h)
        h = res2 + self.down_proj(F.silu(self.gate_proj(hn)) * self.up_proj(hn))

        logits = self.lm_head(self.norm(h[:, -1:, :]))  # [1, 1, draft_V]
        return h, logits

    def _map_draft_tok(self, draft_idx: torch.Tensor) -> int:
        idx = int(draft_idx.item())
        if self._has_d2t:
            return idx + int(self.d2t[idx].item())
        return idx

    def _ensure_cg(self) -> dict[str, Any]:
        if self._cg_bundle is not None:
            return self._cg_bundle
        dev = self.device
        dtype = self.dtype
        k_buf = torch.zeros((1, self.num_kv_heads, self.max_seq_len, self.head_dim), device=dev, dtype=dtype)
        v_buf = torch.zeros((1, self.num_kv_heads, self.max_seq_len, self.head_dim), device=dev, dtype=dtype)
        tok_buf = torch.ones((1, 1), device=dev, dtype=torch.long)
        hid_buf = torch.zeros((1, 1, self.hidden_size), device=dev, dtype=dtype)
        pos_buf = torch.zeros((1,), device=dev, dtype=torch.long)
        mask_buf = torch.zeros((1, 1, 1, self.max_seq_len), device=dev, dtype=dtype)

        def one_step():
            emb = self.embed_tokens(tok_buf)
            h_out, logits = self._layer_step(emb, hid_buf, pos_buf, k_buf, v_buf, mask_buf, kv_end=None)
            d_idx = logits[0, 0].argmax()
            t_tok = (d_idx + self.d2t[d_idx]) if self._has_d2t else d_idx
            return h_out, t_tok

        stream = torch.cuda.Stream(device=dev)
        stream.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(stream):
            for _ in range(3):
                h_out_buf, tok_out_buf = one_step()
        torch.cuda.current_stream(dev).wait_stream(stream)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=stream):
            h_out_buf, tok_out_buf = one_step()
        torch.cuda.current_stream(dev).wait_stream(stream)

        self._cg_bundle = {
            "graph": g,
            "k_buf": k_buf,
            "v_buf": v_buf,
            "tok_buf": tok_buf,
            "hid_buf": hid_buf,
            "pos_buf": pos_buf,
            "mask_buf": mask_buf,
            "h_out_buf": h_out_buf,
            "tok_out_buf": tok_out_buf,
        }
        return self._cg_bundle

    @torch.inference_mode()
    def ingest_and_draft(
        self,
        session_id: str,
        aux_hidden_3h: torch.Tensor,
        shifted_token_ids: Sequence[int],
        k: int = 8,
        commit_len: Optional[int] = None,
        eos_token_ids: Optional[set[int]] = None,
        min_prob: float = 0.0,
        max_k: int = 0,
    ) -> List[int]:
        """Ingest accepted verifier hidden states `[1, L_acc, 3*H]` paired with shifted target tokens
        `shifted_token_ids` (length `L_acc`), commit them to the EAGLE-3 KV cache, and autoregressively
        draft the next `k` candidate target token IDs!

        When `commit_len` is given, the EAGLE-3 KV cache is rolled back to `commit_len` first (after
        a partial speculative rejection).
        """
        if k <= 0 or aux_hidden_3h.shape[1] == 0 or len(shifted_token_ids) == 0:
            return []
        sess = self._get_sess(session_id)
        if commit_len is not None:
            sess.seq_len = max(0, min(int(commit_len), sess.seq_len))

        L_in = min(int(aux_hidden_3h.shape[1]), len(shifted_token_ids))
        base = sess.seq_len
        end = base + L_in
        eff_max_k = max(k, int(max_k)) if max_k and max_k > k else k
        if end + eff_max_k >= self.max_seq_len:
            eff_max_k = max(k, self.max_seq_len - end - 1)
            if end + k >= self.max_seq_len:
                return []

        h_fused = self.fc(aux_hidden_3h[:, :L_in, :].to(device=self.device, dtype=self.dtype))
        tok_t = torch.tensor([list(shifted_token_ids[:L_in])], device=self.device, dtype=torch.long)
        emb = self.embed_tokens(tok_t)
        pos_ids = self._pos_table[base:end]

        if L_in == 1:
            attn_mask = None
        else:
            q_p = pos_ids[:, None]
            k_p = self._pos_table[:end][None, :]
            attn_mask = torch.where((k_p <= q_p).unsqueeze(0).unsqueeze(0), self._zero_scalar, self._ninf_scalar)

        h_out, logits = self._layer_step(emb, h_fused, pos_ids, sess.k_cache, sess.v_cache, attn_mask, kv_end=end)
        sess.seq_len = end

        if min_prob > 0.0 or eff_max_k > k:
            first_idx, last_prob = _top1_prob_torch(logits[0, 0])
            first_draft = self._map_draft_tok(torch.tensor(first_idx, device=self.device))
        else:
            first_draft = self._map_draft_tok(logits[0, 0].argmax())
            last_prob = 1.0
        drafts = [first_draft]
        if k == 1 or (eos_token_ids and first_draft in eos_token_ids) or (min_prob > 0.0 and last_prob < min_prob):
            return drafts

        # Autoregressive rollout of remaining draft tokens (pure 1-layer Eagle3, ~0.25 ms/tok!)
        # Note: we do NOT advance `sess.seq_len` for speculative draft rollout positions — they will
        # be overwritten by true verifier hidden states on the next `ingest_and_draft` call!
        cur_h = h_out[:, -1:, :]
        cur_tok = first_draft
        cur_pos = end

        if self._use_cg and min_prob <= 0.0 and eff_max_k == k:
            try:
                cg = self._ensure_cg()
                cg["k_buf"][:, :, :end, :].copy_(sess.k_cache[:, :, :end, :])
                cg["v_buf"][:, :, :end, :].copy_(sess.v_cache[:, :, :end, :])
                cg["hid_buf"].copy_(cur_h)
                for _ in range(k - 1):
                    cg["tok_buf"].fill_(cur_tok)
                    cg["pos_buf"].fill_(cur_pos)
                    keep = (self._pos_table <= cur_pos).view(1, 1, 1, self.max_seq_len)
                    cg["mask_buf"].copy_(torch.where(keep, self._zero_scalar, self._ninf_scalar))
                    cg["graph"].replay()
                    nxt_tok = int(cg["tok_out_buf"].item())
                    drafts.append(nxt_tok)
                    if eos_token_ids and nxt_tok in eos_token_ids:
                        break
                    cg["hid_buf"].copy_(cg["h_out_buf"])
                    cur_tok = nxt_tok
                    cur_pos += 1
                return drafts
            except Exception:
                self._use_cg = False

        # Eager / adaptive confidence-gated rollout
        for step_i in range(1, eff_max_k):
            if step_i >= k and last_prob < 0.78:
                break
            t_in = torch.tensor([[cur_tok]], device=self.device, dtype=torch.long)
            emb_i = self.embed_tokens(t_in)
            pos_i = self._pos_table[cur_pos : cur_pos + 1]
            cur_h, logits_i = self._layer_step(emb_i, cur_h, pos_i, sess.k_cache, sess.v_cache, None, kv_end=cur_pos + 1)
            if min_prob > 0.0 or eff_max_k > k:
                nxt_idx, last_prob = _top1_prob_torch(logits_i[0, 0])
                nxt_tok = self._map_draft_tok(torch.tensor(nxt_idx, device=self.device))
            else:
                nxt_tok = self._map_draft_tok(logits_i[0, 0].argmax())
            drafts.append(nxt_tok)
            if eos_token_ids and nxt_tok in eos_token_ids:
                break
            if min_prob > 0.0 and last_prob < min_prob:
                break
            cur_tok = nxt_tok
            cur_pos += 1
        return drafts

    @torch.inference_mode()
    def ingest_and_draft_tree(
        self,
        session_id: str,
        aux_hidden_3h: torch.Tensor,
        shifted_token_ids: Sequence[int],
        width: int = 3,
        depth: int = 5,
        max_nodes: int = 16,
        commit_len: Optional[int] = None,
        eos_token_ids: Optional[set[int]] = None,
        min_prob: float = 0.02,
    ) -> Optional[dict[str, Any]]:
        """Ingest accepted verifier hidden states and beam-expand a multi-branch speculative token tree.

        Returns `{tokens, parents, top_chain, top_prob}` where `tokens[0]` is `shifted_token_ids[-1]`,
        `parents[0] == -1`, `0 <= parents[i] < i`, `top_chain` is the highest-probability continuation,
        and `top_prob` is the cumulative probability of the top leaf (for async WAN lookahead gating).
        """
        width = max(1, min(6, int(width)))
        depth = max(1, min(10, int(depth)))
        max_nodes = max(2, min(32, int(max_nodes)))
        if aux_hidden_3h.shape[1] == 0 or not shifted_token_ids:
            return None
        sess = self._get_sess(session_id)
        if commit_len is not None:
            sess.seq_len = max(0, min(int(commit_len), sess.seq_len))

        L_in = min(int(aux_hidden_3h.shape[1]), len(shifted_token_ids))
        base = sess.seq_len
        end = base + L_in
        if end + depth + 2 >= self.max_seq_len:
            return None

        h_fused = self.fc(aux_hidden_3h[:, :L_in, :].to(device=self.device, dtype=self.dtype))
        tok_t = torch.tensor([list(shifted_token_ids[:L_in])], device=self.device, dtype=torch.long)
        emb = self.embed_tokens(tok_t)
        pos_ids = self._pos_table[base:end]
        if L_in == 1:
            attn_mask = None
        else:
            q_p = pos_ids[:, None]
            k_p = self._pos_table[:end][None, :]
            attn_mask = torch.where((k_p <= q_p).unsqueeze(0).unsqueeze(0), self._zero_scalar, self._ninf_scalar)

        h_out, logits_0 = self._layer_step(emb, h_fused, pos_ids, sess.k_cache, sess.v_cache, attn_mask, kv_end=end)
        sess.seq_len = end

        root_tok = int(shifted_token_ids[L_in - 1])
        tokens: List[int] = [root_tok]
        parents: List[int] = [-1]
        node_logp: List[float] = [0.0]

        logp0 = F.log_softmax(logits_0[0, 0].float(), dim=-1)
        k1 = min(width, logp0.shape[-1], max_nodes - 1)
        vals1, idxs1 = torch.topk(logp0, k=k1)
        min_logp = math.log(max(1e-4, float(min_prob)))

        h_root = h_out[:, -1:, :]
        frontier: List[Tuple[int, int, float, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]] = []
        for rank in range(k1):
            lp = float(vals1[rank].item())
            if rank > 0 and lp < min_logp:
                continue
            tid = self._map_draft_tok(idxs1[rank])
            nid = len(tokens)
            tokens.append(tid)
            parents.append(0)
            node_logp.append(lp)
            if not (eos_token_ids and tid in eos_token_ids):
                frontier.append((nid, tid, lp, h_root, None, None))

        if len(tokens) <= 1:
            return None

        # Batched beam expansion for depths 2..depth (only `depth - 1` GPU steps, never mutates sess KV!)
        k_prefix = sess.k_cache[:, :, :end, :]
        v_prefix = sess.v_cache[:, :, :end, :]

        for d in range(1, depth):
            if not frontier or len(tokens) >= max_nodes:
                break
            B_f = len(frontier)
            cur_pos = end + d - 1
            pos_i = self._pos_table[cur_pos : cur_pos + 1]
            tok_b = torch.tensor([[f[1]] for f in frontier], device=self.device, dtype=torch.long)
            emb_b = self.embed_tokens(tok_b)
            hid_b = torch.cat([f[3] for f in frontier], dim=0)

            if d == 1:
                k_in = k_prefix.expand(B_f, -1, -1, -1)
                v_in = v_prefix.expand(B_f, -1, -1, -1)
            else:
                k_suf = torch.cat([f[4] for f in frontier], dim=0)
                v_suf = torch.cat([f[5] for f in frontier], dim=0)
                k_in = torch.cat((k_prefix.expand(B_f, -1, -1, -1), k_suf), dim=2)
                v_in = torch.cat((v_prefix.expand(B_f, -1, -1, -1), v_suf), dim=2)

            if self.norm_before_residual:
                hidden_n = self.hidden_norm(hid_b)
                residual = hidden_n
            else:
                residual = hid_b
                hidden_n = self.hidden_norm(hid_b)
            attn_in = torch.cat((self.input_layernorm(emb_b), hidden_n), dim=-1)
            q = self.q_proj(attn_in).view(B_f, 1, self.num_heads, self.head_dim).transpose(1, 2)
            k_new = self.k_proj(attn_in).view(B_f, 1, self.num_kv_heads, self.head_dim).transpose(1, 2)
            v_new = self.v_proj(attn_in).view(B_f, 1, self.num_kv_heads, self.head_dim).transpose(1, 2)
            cos = self._cos_table.index_select(0, pos_i).unsqueeze(0)
            sin = self._sin_table.index_select(0, pos_i).unsqueeze(0)
            q, k_new = _apply_rope(q, k_new, cos, sin)

            k_full = torch.cat((k_in, k_new), dim=2)
            v_full = torch.cat((v_in, v_new), dim=2)
            if self.num_heads != self.num_kv_heads:
                rep = self.num_heads // self.num_kv_heads
                k_att = k_full.repeat_interleave(rep, dim=1)
                v_att = v_full.repeat_interleave(rep, dim=1)
            else:
                k_att, v_att = k_full, v_full

            attn_out = F.scaled_dot_product_attention(q, k_att, v_att, attn_mask=None, is_causal=False)
            attn_out = attn_out.transpose(1, 2).contiguous().view(B_f, 1, self.num_heads * self.head_dim)
            h_next = residual + self.o_proj(attn_out)
            h_post = self.post_attention_layernorm(h_next)
            h_next = h_next + self.down_proj(F.silu(self.gate_proj(h_post)) * self.up_proj(h_post))
            logits_b = self.lm_head(self.norm(h_next))[:, 0, :].float()
            logp_b = F.log_softmax(logits_b, dim=-1)

            per_beam_k = min(width, logp_b.shape[-1])
            vals_b, idxs_b = torch.topk(logp_b, k=per_beam_k, dim=-1)
            candidates: List[Tuple[float, int, int, int]] = []
            for b_i in range(B_f):
                parent_nid, _, parent_lp, _, _, _ = frontier[b_i]
                for r in range(per_beam_k):
                    cum = parent_lp + float(vals_b[b_i, r].item())
                    tid = self._map_draft_tok(idxs_b[b_i, r])
                    candidates.append((cum, b_i, parent_nid, tid))
            candidates.sort(key=lambda c: c[0], reverse=True)

            next_frontier: List[Tuple[int, int, float, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]] = []
            for rank, (cum, b_i, parent_nid, tid) in enumerate(candidates):
                if len(tokens) >= max_nodes or len(next_frontier) >= width:
                    break
                if rank > 0 and cum < min_logp:
                    continue
                nid = len(tokens)
                tokens.append(tid)
                parents.append(parent_nid)
                node_logp.append(cum)
                if not (eos_token_ids and tid in eos_token_ids):
                    prev_k_suf = frontier[b_i][4]
                    prev_v_suf = frontier[b_i][5]
                    kn_i = k_new[b_i : b_i + 1]
                    vn_i = v_new[b_i : b_i + 1]
                    new_k_suf = kn_i if prev_k_suf is None else torch.cat((prev_k_suf, kn_i), dim=2)
                    new_v_suf = vn_i if prev_v_suf is None else torch.cat((prev_v_suf, vn_i), dim=2)
                    next_frontier.append((nid, tid, cum, h_next[b_i : b_i + 1], new_k_suf, new_v_suf))
            frontier = next_frontier

        depths_arr = [0] * len(tokens)
        for i in range(1, len(tokens)):
            depths_arr[i] = depths_arr[parents[i]] + 1
        max_d = max(depths_arr)
        best_leaf = max(
            (i for i in range(1, len(tokens)) if depths_arr[i] == max_d),
            key=lambda i: node_logp[i],
        )
        chain_rev: List[int] = []
        cur_idx = best_leaf
        while cur_idx > 0:
            chain_rev.append(tokens[cur_idx])
            cur_idx = parents[cur_idx]
        top_chain = list(reversed(chain_rev))
        top_prob = float(math.exp(max(-20.0, node_logp[best_leaf])))
        return {
            "tokens": tokens,
            "parents": parents,
            "top_chain": top_chain,
            "top_prob": round(top_prob, 4),
        }

    def info(self) -> dict[str, Any]:
        return {
            "kind": "eagle3",
            "dir": str(self.eagle_dir),
            "tap_layers": list(self.tap_layers),
            "draft_vocab_size": self.draft_vocab_size,
            "cuda_graphs": self._use_cg,
        }


# ---------------------------------------------------------------------------
# Built-in Native MTP Draft Head (DeepSeek-V3/R1, Qwen3.5, Qwen4, GLM-4.5+)
# Loads directly from the target model's final safetensors shard — ZERO extra download!
# ---------------------------------------------------------------------------

def _top1_prob_torch(logits_1d: torch.Tensor) -> Tuple[int, float]:
    """Return `(argmax_idx, top1_softmax_prob)` in fp32 without materializing extra copies."""
    f = logits_1d.float()
    max_v, idx = torch.max(f, dim=-1)
    lse = torch.logsumexp(f, dim=-1)
    prob = float(torch.exp(max_v - lse).item())
    return int(idx.item()), prob


def _top1_prob_torch_gpu(logits_1d: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return `(argmax_idx_tensor, top1_prob_tensor)` directly on device with ZERO CPU sync."""
    f = logits_1d.float()
    max_v, idx = torch.max(f, dim=-1)
    lse = torch.logsumexp(f, dim=-1)
    prob = torch.exp(max_v - lse)
    return idx, prob


class _MTPStaticGraphCache:
    """1-layer static KV cache for CUDA/HIP Graph capture of `NativeMTPDraftHead` rollouts."""

    def __init__(self, k_buf: torch.Tensor, v_buf: torch.Tensor, write_pos: torch.Tensor) -> None:
        self.k_buf = k_buf
        self.v_buf = v_buf
        self.write_pos = write_pos

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return 0

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int = 0,
        cache_kwargs: Optional[dict[str, Any]] = None,
        **extra: Any,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        self.k_buf.index_copy_(2, self.write_pos, key_states)
        self.v_buf.index_copy_(2, self.write_pos, value_states)
        return self.k_buf, self.v_buf


def _mtp_rocm_supports_hip_graphs(device: torch.device) -> bool:
    if not getattr(torch.version, "hip", None):
        return True
    try:
        gcn_arch = str(getattr(torch.cuda.get_device_properties(device), "gcnArchName", "") or "").lower()
        base_arch = gcn_arch.split(":", 1)[0]
        return base_arch.startswith(("gfx90a", "gfx94", "gfx95", "gfx11", "gfx12"))
    except Exception:
        return False


class _GroupRMSNorm(nn.Module):
    """Per-stream zero-centered grouped RMSNorm used by Qwen4 hyper-connection MTP (`group_size=hidden_size`)."""

    def __init__(self, total_dim: int, group_size: int, eps: float = 1e-6, zero_centered: bool = True) -> None:
        super().__init__()
        self.group_size = group_size
        self.eps = eps
        self.zero_centered = zero_centered
        self.weight = nn.Parameter(torch.zeros(total_dim) if zero_centered else torch.ones(total_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        g = x.unflatten(-1, (-1, self.group_size)).float()
        var = g.pow(2).mean(dim=-1, keepdim=True)
        out = (g * torch.rsqrt(var + self.eps)).flatten(-2)
        w = (1.0 + self.weight.float()) if self.zero_centered else self.weight.float()
        return (out * w).to(orig_dtype)


class NativeMTPDraftHead(nn.Module):
    """Built-in Multi-Token Prediction (MTP) drafter loaded straight from target `.safetensors`.

    Supports DeepSeek-V3/GLM (`model.layers.<N>.{enorm,hnorm,eh_proj,...}`),
    Qwen3.5/MiMo (`mtp.{pre_fc_norm_embedding,pre_fc_norm_hidden,fc,layers.0,...}`), and
    Qwen4/Qwen3.8-Flash-Next hyper-connection MTP (`mtp.{pre_fc_norm_*,fc_embedding,fc_hidden,hyper_connection_mixer,layers.0,...}`).
    Runs strictly on Stage N-1 using its own pre-norm hidden state — 0 extra downloads & 0 extra wire bytes!
    """

    def __init__(
        self,
        mtp_layer: nn.Module,
        enorm: nn.Module,
        hnorm: nn.Module,
        eh_proj: Optional[nn.Linear],
        final_norm: nn.Module,
        embed_weight: torch.Tensor,
        lm_head: nn.Module,
        rotary_emb: Optional[nn.Module],
        layer_sig: dict[str, bool],
        config: Any,
        device: torch.device,
        dtype: torch.dtype,
        max_seq_len: int = 4096,
        layout: str = "mtp",
        e_proj: Optional[nn.Linear] = None,
        h_proj: Optional[nn.Linear] = None,
        hc_mixer: Optional[nn.Module] = None,
        mtp_cache_cfg: Optional[Any] = None,
        create_compression_mask: Optional[Any] = None,
    ) -> None:
        super().__init__()
        self.mtp_layer = mtp_layer
        try:
            from stage_torch import _patch_qsa_indexer_fast_path
            _patch_qsa_indexer_fast_path(mtp_layer)
        except Exception:
            pass
        self.enorm = enorm
        self.hnorm = hnorm
        self.eh_proj = eh_proj
        self.e_proj = e_proj
        self.h_proj = h_proj
        self.hc_mixer = hc_mixer
        self.mtp_cache_cfg = mtp_cache_cfg
        self.create_compression_mask = create_compression_mask
        self.hc_count = int(getattr(config, "hc_count", 1) or 1)
        self.hidden_size = int(getattr(config, "hidden_size", 0))
        self.final_norm = final_norm
        self.embed_tokens = nn.Embedding.from_pretrained(embed_weight.detach().to(device=device, dtype=dtype), freeze=True)
        self.lm_head = lm_head
        self.rotary_emb = rotary_emb
        self.layer_sig = layer_sig
        self.config = config
        self.device = device
        self.dtype = dtype
        self.max_seq_len = max_seq_len
        self.layout = layout
        mtype = str(getattr(config, "model_type", "") or "").lower()
        self.uses_mrope = bool(
            (isinstance(getattr(config, "rope_parameters", None), dict) and "mrope_section" in config.rope_parameters)
            or (isinstance(getattr(config, "rope_scaling", None), dict) and "mrope_section" in config.rope_scaling)
            or any(mtype.startswith(p) for p in ("qwen4", "qwen3_5", "qwen3_vl", "qwen2_vl", "qwen2_5_vl"))
        )
        self.register_buffer("_pos_table", torch.arange(0, max_seq_len, device=device, dtype=torch.long), persistent=False)
        self.register_buffer("_zero_scalar", torch.zeros((), device=device, dtype=dtype), persistent=False)
        self.register_buffer("_ninf_scalar", torch.full((), torch.finfo(dtype).min, device=device, dtype=dtype), persistent=False)
        self.sessions: Dict[str, Any] = {}
        cg_env = os.environ.get("USWARM_MTP_CUDA_GRAPHS", "1").strip().lower()
        self._use_cg: bool = (
            device.type == "cuda"
            and cg_env not in ("0", "false", "no", "off")
            and (cg_env == "force" or _mtp_rocm_supports_hip_graphs(device))
            and self.layout != "qwen4_hc_mtp"
            and self.mtp_cache_cfg is None
            and getattr(mtp_layer, "linear_attn", None) is None
            and getattr(getattr(mtp_layer, "self_attn", None), "indexer", None) is None
            and not getattr(config, "kv_lora_rank", None)
        )
        self._cg_bundle: Optional[dict[str, Any]] = None
        self.eval()

    @classmethod
    def try_load(
        cls,
        model_dir: str,
        stage_mod: Any,
        config: Any,
        device: torch.device,
        dtype: torch.dtype,
        max_seq_len: int = 4096,
        quantize_bits: int = 0,
    ) -> Optional["NativeMTPDraftHead"]:
        """Auto-detect and load built-in MTP weights from `model_dir` without downloading anything."""
        import copy
        from transformers.cache_utils import DynamicCache

        mpath = Path(model_dir)
        idx_file = mpath / "model.safetensors.index.json"
        if idx_file.exists():
            wmap = json.loads(idx_file.read_text(encoding="utf-8")).get("weight_map") or {}
            tensor_map = {k: mpath / v for k, v in wmap.items()}
        else:
            tensor_map = {}
            for sf in sorted(mpath.glob("*.safetensors")):
                with safe_open(str(sf), framework="pt", device="cpu") as f:
                    for k in f.keys():
                        tensor_map[k] = sf

        n_layers = int(getattr(config, "num_hidden_layers", 0))
        # Detect layout: Qwen3.5/Qwen4 (`mtp.*`) vs DeepSeek-V3/GLM (`model.layers.<N>.*`)
        mtp_prefix = None
        layout = ""
        for cand_p, cand_l in (
            ("mtp.", "qwen_mtp"),
            (f"model.layers.{n_layers}.", "deepseek_mtp"),
            (f"language_model.model.layers.{n_layers}.", "deepseek_mtp"),
        ):
            if any(k.startswith(cand_p) for k in tensor_map):
                mtp_prefix = cand_p
                layout = cand_l
                break
        if mtp_prefix is None:
            return None

        # Collect only non-expert MTP keys first (experts are streamed directly into fused FP8/INT4 below!).
        is_qwen4_hc = (mtp_prefix + "fc_embedding.weight") in tensor_map and (mtp_prefix + "fc_hidden.weight") in tensor_map
        if is_qwen4_hc:
            layout = "qwen4_hc_mtp"
        needed_keys = [
            k for k in tensor_map
            if k.startswith(mtp_prefix) and not (".mlp.experts." in k and (k.endswith(".weight") or k.endswith(".weight_scale_inv")))
        ]
        emb_key = None
        if getattr(stage_mod, "embed_tokens", None) is None:
            for cand_e in (
                "model.language_model.embed_tokens.weight",
                "model.embed_tokens.weight",
                "language_model.model.embed_tokens.weight",
                "embed_tokens.weight",
            ):
                if cand_e in tensor_map:
                    emb_key = cand_e
                    needed_keys.append(cand_e)
                    break
        by_shard: Dict[Path, List[str]] = {}
        for k in needed_keys:
            by_shard.setdefault(tensor_map[k], []).append(k)
        raw: Dict[str, torch.Tensor] = {}
        for sp, ks in by_shard.items():
            with safe_open(str(sp), framework="pt", device="cpu") as f:
                for k in ks:
                    raw[k] = f.get_tensor(k)

        def _pick(*suffixes: str) -> Optional[torch.Tensor]:
            for s in suffixes:
                full_k = mtp_prefix + s
                if full_k in raw:
                    return raw[full_k]
            return None

        if getattr(stage_mod, "lm_head", None) is None or not getattr(stage_mod, "layers", None):
            return None

        hidden_size = int(config.hidden_size)
        rms_eps = float(getattr(config, "rms_norm_eps", 1e-6))

        if is_qwen4_hc:
            e_proj_w = _pick("fc_embedding.weight")
            h_proj_w = _pick("fc_hidden.weight")
            enorm_w = _pick("pre_fc_norm_embedding.weight")
            hnorm_w = _pick("pre_fc_norm_hidden.weight")
            if e_proj_w is None or h_proj_w is None or enorm_w is None or hnorm_w is None:
                return None
            enorm: nn.Module = _GroupRMSNorm(hidden_size, hidden_size, eps=rms_eps, zero_centered=True).to(device=device, dtype=dtype)
            enorm.weight = nn.Parameter(enorm_w.to(device=device, dtype=dtype), requires_grad=False)
            hc_count = int(getattr(config, "hc_count", 4) or 4)
            hnorm: nn.Module = _GroupRMSNorm(hc_count * hidden_size, hidden_size, eps=rms_eps, zero_centered=True).to(device=device, dtype=dtype)
            hnorm.weight = nn.Parameter(hnorm_w.to(device=device, dtype=dtype), requires_grad=False)
            e_proj = nn.Linear(e_proj_w.shape[1], e_proj_w.shape[0], bias=False, device=device, dtype=dtype)
            e_proj.weight = nn.Parameter(e_proj_w.to(device=device, dtype=dtype), requires_grad=False)
            h_proj = nn.Linear(h_proj_w.shape[1], h_proj_w.shape[0], bias=False, device=device, dtype=dtype)
            h_proj.weight = nn.Parameter(h_proj_w.to(device=device, dtype=dtype), requires_grad=False)
            eh_proj = None
        else:
            eh_w = _pick("eh_proj.weight", "fc.weight")
            enorm_w = _pick("enorm.weight", "pre_fc_norm_embedding.weight")
            hnorm_w = _pick("hnorm.weight", "pre_fc_norm_hidden.weight")
            if eh_w is None or enorm_w is None or hnorm_w is None:
                return None
            mtype_l = str(getattr(config, "model_type", "") or "").lower()
            use_zc_norm = mtype_l.startswith(("qwen3_5", "qwen4"))
            enorm = (
                _GroupRMSNorm(hidden_size, hidden_size, eps=rms_eps, zero_centered=True)
                if use_zc_norm
                else _RMSNorm(hidden_size, eps=rms_eps)
            ).to(device=device, dtype=dtype)
            enorm.weight = nn.Parameter(enorm_w.to(device=device, dtype=dtype), requires_grad=False)
            hnorm = (
                _GroupRMSNorm(hidden_size, hidden_size, eps=rms_eps, zero_centered=True)
                if use_zc_norm
                else _RMSNorm(hidden_size, eps=rms_eps)
            ).to(device=device, dtype=dtype)
            hnorm.weight = nn.Parameter(hnorm_w.to(device=device, dtype=dtype), requires_grad=False)
            eh_proj = nn.Linear(eh_w.shape[1], eh_w.shape[0], bias=False, device=device, dtype=dtype)
            eh_proj.weight = nn.Parameter(eh_w.to(device=device, dtype=dtype), requires_grad=False)
            e_proj = None
            h_proj = None

        # Clone the architecture's own final decoder layer structure (for Qwen4 it is full_attention + QSAIndexer)
        # and load ONLY MTP layer weights!
        mtp_layer = copy.deepcopy(stage_mod.layers[-1]).to(device=device)
        for sub in mtp_layer.modules():
            if hasattr(sub, "layer_idx"):
                sub.layer_idx = 0
        layer_sub_prefix = (mtp_prefix + "layers.0.") if any(k.startswith(mtp_prefix + "layers.0.") for k in raw) else mtp_prefix
        qcfg = getattr(config, "quantization_config", None) or {}
        raw_bs = qcfg.get("weight_block_size") if isinstance(qcfg, dict) else None
        bs = (int(raw_bs[0]), int(raw_bs[1])) if (isinstance(raw_bs, (list, tuple)) and len(raw_bs) == 2) else (128, 128)
        # Reload any block-FP8 linear submodules inside mtp_layer (e.g. Qwen3.5-FP8 self_attn & shared_expert).
        from stage_torch import _BlockFP8Linear, _load_fused_fp8_experts_batch, _set_submodule
        for sub_name, _child in list(mtp_layer.named_modules()):
            if not sub_name or ".experts" in sub_name:
                continue
            w_k = f"{layer_sub_prefix}{sub_name}.weight"
            s_k = f"{layer_sub_prefix}{sub_name}.weight_scale_inv"
            if w_k in raw and s_k in raw:
                b_k = f"{layer_sub_prefix}{sub_name}.bias"
                bias_t = raw[b_k].to(device=device, dtype=dtype) if b_k in raw else None
                _set_submodule(
                    mtp_layer,
                    sub_name,
                    _BlockFP8Linear(raw[w_k].to(device=device), raw[s_k].to(device=device), bias=bias_t, block_size=bs),
                )
        layer_sd: Dict[str, torch.Tensor] = {}
        for pname, _p in list(mtp_layer.named_parameters()) + list(mtp_layer.named_buffers()):
            ck = layer_sub_prefix + pname
            if ck in raw:
                layer_sd[pname] = raw[ck].to(device=device, dtype=dtype if raw[ck].is_floating_point() else raw[ck].dtype)
        if not layer_sd:
            return None
        mtp_layer.load_state_dict(layer_sd, strict=False, assign=True)
        if hasattr(mtp_layer, "mlp") and hasattr(mtp_layer.mlp, "experts"):
            exp_ckpt_prefix = f"{layer_sub_prefix}mlp.experts"
            if f"{exp_ckpt_prefix}.0.gate_proj.weight" in tensor_map and f"{exp_ckpt_prefix}.0.gate_proj.weight_scale_inv" in tensor_map:
                _load_fused_fp8_experts_batch(
                    mtp_layer,
                    [("mlp.experts", exp_ckpt_prefix, device, mtp_layer.mlp.experts)],
                    tensor_map,
                    dtype=dtype,
                    default_block_size=bs,
                    quantize_bits=quantize_bits,
                )
        mtp_layer.eval()

        hc_mixer: Optional[nn.Module] = None
        mtp_cache_cfg: Optional[Any] = None
        comp_mask_fn = None
        if is_qwen4_hc and getattr(stage_mod, "hyper_connection_mixer", None) is not None:
            hc_mixer = copy.deepcopy(stage_mod.hyper_connection_mixer).to(device=device)
            mix_sd: Dict[str, torch.Tensor] = {}
            for pname, _p in list(hc_mixer.named_parameters()) + list(hc_mixer.named_buffers()):
                ck = f"{mtp_prefix}hyper_connection_mixer.{pname}"
                if ck in raw:
                    mix_sd[pname] = raw[ck].to(device=device, dtype=dtype if raw[ck].is_floating_point() else raw[ck].dtype)
            hc_mixer.load_state_dict(mix_sd, strict=False, assign=True)
            hc_mixer.eval()
            mtp_cache_cfg = copy.deepcopy(config)
            mtp_cache_cfg.num_hidden_layers = 1
            mtp_cache_cfg.layer_types = [stage_mod.layer_types[-1]]
            if hasattr(mtp_cache_cfg, "ple_layer_ids"):
                mtp_cache_cfg.ple_layer_ids = []
            comp_mask_fn = getattr(stage_mod, "_create_compression_mask", None)

        norm_w = _pick("shared_head.norm.weight", "norm.weight")
        if is_qwen4_hc:
            final_norm: nn.Module = nn.Identity()
        elif norm_w is not None:
            mtype_l = str(getattr(config, "model_type", "") or "").lower()
            final_norm = (
                _GroupRMSNorm(hidden_size, hidden_size, eps=rms_eps, zero_centered=True)
                if mtype_l.startswith(("qwen3_5", "qwen4"))
                else _RMSNorm(hidden_size, eps=rms_eps)
            ).to(device=device, dtype=dtype)
            final_norm.weight = nn.Parameter(norm_w.to(device=device, dtype=dtype), requires_grad=False)
        elif getattr(stage_mod, "norm", None) is not None:
            final_norm = stage_mod.norm
        else:
            final_norm = nn.Identity()

        if getattr(stage_mod, "embed_tokens", None) is not None:
            emb_weight = stage_mod.embed_tokens.weight
        elif emb_key is not None and emb_key in raw:
            emb_weight = raw[emb_key]
        else:
            return None

        layer_sig = dict(stage_mod._layer_sig_info[-1]) if getattr(stage_mod, "_layer_sig_info", None) else {}
        return cls(
            mtp_layer=mtp_layer,
            enorm=enorm,
            hnorm=hnorm,
            eh_proj=eh_proj,
            final_norm=final_norm,
            embed_weight=emb_weight,
            lm_head=stage_mod.lm_head,
            rotary_emb=getattr(stage_mod, "rotary_emb", None),
            layer_sig=layer_sig,
            config=config,
            device=device,
            dtype=dtype,
            max_seq_len=max_seq_len,
            layout=layout,
            e_proj=e_proj,
            h_proj=h_proj,
            hc_mixer=hc_mixer,
            mtp_cache_cfg=mtp_cache_cfg,
            create_compression_mask=comp_mask_fn,
        )

    def _new_cache(self) -> Any:
        from transformers.cache_utils import DynamicCache

        if self.mtp_cache_cfg is not None:
            return DynamicCache(config=self.mtp_cache_cfg)
        return DynamicCache()

    def _get_sess(self, session_id: str) -> dict[str, Any]:
        s = self.sessions.get(session_id)
        if s is None:
            s = {"cache": self._new_cache(), "seq_len": 0}
            self.sessions[session_id] = s
        return s

    @torch.inference_mode()
    def truncate(self, session_id: str, new_len: int) -> None:
        s = self.sessions.get(session_id)
        if s is None:
            return
        cur = s["seq_len"]
        if new_len <= 0:
            s["cache"] = self._new_cache()
            s["seq_len"] = 0
        elif new_len < cur:
            delta = cur - new_len
            try:
                s["cache"].crop(-delta)
            except Exception:
                try:
                    s["cache"].crop(new_len)
                except Exception:
                    s["cache"] = self._new_cache()
                    new_len = 0
            for l in getattr(s["cache"], "layers", []):
                if hasattr(l, "record_past"):
                    l.record_past = False
            s["seq_len"] = new_len

    def close(self, session_id: str) -> None:
        self.sessions.pop(session_id, None)

    def _run_one(self, h_in: torch.Tensor, tok_ids: torch.Tensor, pos_ids: torch.Tensor, cache: Any, end_pos: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.layout == "qwen4_hc_mtp":
            assert self.e_proj is not None and self.h_proj is not None and self.hc_mixer is not None
            emb_raw = self.embed_tokens(tok_ids)
            emb = self.e_proj(self.enorm(emb_raw))
            hn = self.hnorm(h_in).unflatten(-1, (self.hc_count, self.hidden_size))
            x = (self.h_proj(hn) + emb.unsqueeze(-2)).flatten(-2)
            has_qsa_indexer = getattr(getattr(self.mtp_layer, "self_attn", None), "indexer", None) is not None
            if has_qsa_indexer and not callable(self.create_compression_mask):
                full_pos = (
                    self._pos_table[:end_pos]
                    if end_pos <= self._pos_table.shape[0]
                    else torch.arange(0, end_pos, device=emb_raw.device, dtype=torch.long)
                )
                pos3d = full_pos.view(1, 1, -1).expand(3, 1, -1)
            else:
                pos3d = pos_ids.view(1, 1, -1).expand(3, 1, -1)
            pos_emb = self.rotary_emb(emb_raw, pos3d) if self.rotary_emb is not None else None
            if callable(self.create_compression_mask):
                comp_mask = self.create_compression_mask(
                    config=self.mtp_cache_cfg, inputs_embeds=emb_raw, attention_mask=None, cache=cache, layer_idx=0
                )
            elif has_qsa_indexer:
                L = emb_raw.shape[1]
                if L == 1:
                    comp_mask = torch.ones((1, 1, 1, end_pos), dtype=torch.bool, device=emb_raw.device)
                else:
                    q_p = pos_ids[:, None]
                    k_p = (
                        self._pos_table[:end_pos]
                        if end_pos <= self._pos_table.shape[0]
                        else torch.arange(0, end_pos, device=emb_raw.device, dtype=torch.long)
                    )[None, :]
                    comp_mask = (k_p <= q_p).unsqueeze(0).unsqueeze(0)
            else:
                comp_mask = None
            if comp_mask is not None:
                comp_mask._uswarm_unpadded_causal = True  # type: ignore[attr-defined]
            out = self.mtp_layer(
                x,
                position_embeddings=pos_emb,
                attention_mask=comp_mask,
                conv_mask=None,
                cache=cache,
            )
            h_out = out[0] if isinstance(out, tuple) else out
            mixed = self.hc_mixer(h_out)
            logits = self.lm_head(mixed[:, -1:, :])
            return h_out, logits

        assert self.eh_proj is not None
        emb = self.enorm(self.embed_tokens(tok_ids))
        hn = self.hnorm(h_in)
        x = self.eh_proj(torch.cat((emb, hn), dim=-1))
        L = x.shape[1]
        if L == 1:
            attn_mask = None
        else:
            q_p = pos_ids[:, None]
            k_p = self._pos_table[:end_pos][None, :]
            attn_mask = torch.where((k_p <= q_p).unsqueeze(0).unsqueeze(0), self._zero_scalar, self._ninf_scalar)
        pos2d = pos_ids.unsqueeze(0)
        pos_rot = pos2d[None, ...].expand(3, 1, L) if self.uses_mrope else pos2d
        kw: dict[str, Any] = {"attention_mask": attn_mask}
        if self.layer_sig.get("has_pos_emb") and self.rotary_emb is not None:
            kw["position_embeddings"] = self.rotary_emb(x, pos_rot)
        if self.layer_sig.get("has_pos_ids"):
            kw["position_ids"] = pos_rot
        if self.layer_sig.get("has_use_cache"):
            kw["use_cache"] = True
        if self.layer_sig.get("has_cache"):
            kw["cache"] = cache
        elif self.layer_sig.get("has_past_kv"):
            kw["past_key_values"] = cache
        if self.layer_sig.get("has_cache_pos"):
            kw["cache_position"] = pos_ids
        out = self.mtp_layer(x, **kw)
        h_out = out[0] if isinstance(out, tuple) else out
        logits = self.lm_head(self.final_norm(h_out[:, -1:, :]))
        return h_out, logits

    @staticmethod
    def _extract_layer0_kv(cache: Any) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        """Extract `(k, v)` tensors from layer 0 of an HF DynamicCache (4.x or 5.x)."""
        layers = getattr(cache, "layers", None)
        if layers and len(layers) > 0:
            l0 = layers[0]
            k = getattr(l0, "keys", None)
            v = getattr(l0, "values", None)
            if isinstance(k, torch.Tensor) and isinstance(v, torch.Tensor):
                return k, v
        kc = getattr(cache, "key_cache", None)
        vc = getattr(cache, "value_cache", None)
        if isinstance(kc, list) and isinstance(vc, list) and kc and vc:
            if isinstance(kc[0], torch.Tensor) and isinstance(vc[0], torch.Tensor):
                return kc[0], vc[0]
        return None

    def _ensure_mtp_cg(self, num_kv_heads: int, head_dim: int) -> dict[str, Any]:
        """Capture a static 1-step CUDA/HIP graph for `NativeMTPDraftHead` autoregressive rollouts."""
        if self._cg_bundle is not None:
            return self._cg_bundle
        assert self.eh_proj is not None
        dev = self.device
        dt = self.dtype
        k_buf = torch.zeros((1, num_kv_heads, self.max_seq_len, head_dim), device=dev, dtype=dt)
        v_buf = torch.zeros((1, num_kv_heads, self.max_seq_len, head_dim), device=dev, dtype=dt)
        hid_buf = torch.zeros((1, 1, self.hidden_size), device=dev, dtype=dt)
        tok_buf = torch.ones((1, 1), device=dev, dtype=torch.long)
        pos_buf = torch.zeros((1,), device=dev, dtype=torch.long)
        mask_buf = torch.full((1, 1, 1, self.max_seq_len), torch.finfo(dt).min, device=dev, dtype=dt)
        gcache = _MTPStaticGraphCache(k_buf, v_buf, pos_buf)

        def step() -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            emb = self.enorm(self.embed_tokens(tok_buf))
            hn = self.hnorm(hid_buf)
            x = self.eh_proj(torch.cat((emb, hn), dim=-1))
            pos2d = pos_buf.unsqueeze(0)
            pos_rot = pos2d[None, ...].expand(3, 1, 1) if self.uses_mrope else pos2d
            kw: dict[str, Any] = {"attention_mask": mask_buf}
            if self.layer_sig.get("has_pos_emb") and self.rotary_emb is not None:
                kw["position_embeddings"] = self.rotary_emb(x, pos_rot)
            if self.layer_sig.get("has_pos_ids"):
                kw["position_ids"] = pos_rot
            if self.layer_sig.get("has_use_cache"):
                kw["use_cache"] = True
            if self.layer_sig.get("has_cache"):
                kw["cache"] = gcache
            elif self.layer_sig.get("has_past_kv"):
                kw["past_key_values"] = gcache
            if self.layer_sig.get("has_cache_pos"):
                kw["cache_position"] = pos_buf
            out = self.mtp_layer(x, **kw)
            h_out = out[0] if isinstance(out, tuple) else out
            logits = self.lm_head(self.final_norm(h_out[:, -1:, :]))
            idx_t, prob_t = _top1_prob_torch_gpu(logits[0, 0])
            return h_out, idx_t.view(1, 1), prob_t.view(1)

        with torch.cuda.device(dev):
            stream = torch.cuda.Stream(device=dev)
            stream.wait_stream(torch.cuda.current_stream(dev))
            with torch.cuda.stream(stream):
                for _ in range(3):
                    h_out_buf, tok_out_buf, prob_out_buf = step()
            torch.cuda.current_stream(dev).wait_stream(stream)

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=stream):
                h_out_buf, tok_out_buf, prob_out_buf = step()
            torch.cuda.current_stream(dev).wait_stream(stream)

        self._cg_bundle = {
            "graph": g,
            "k_buf": k_buf,
            "v_buf": v_buf,
            "hid_buf": hid_buf,
            "tok_buf": tok_buf,
            "pos_buf": pos_buf,
            "mask_buf": mask_buf,
            "h_out_buf": h_out_buf,
            "tok_out_buf": tok_out_buf,
            "prob_out_buf": prob_out_buf,
            "cache": gcache,
        }
        return self._cg_bundle

    @torch.inference_mode()
    def ingest_and_draft(
        self,
        session_id: str,
        h_pre_norm: torch.Tensor,
        shifted_token_ids: Sequence[int],
        k: int = 4,
        eos_token_ids: Optional[set[int]] = None,
        min_prob: float = 0.0,
        max_k: int = 0,
    ) -> List[int]:
        if k <= 0 or h_pre_norm.shape[1] == 0 or not shifted_token_ids:
            return []
        sess = self._get_sess(session_id)
        L_in = min(int(h_pre_norm.shape[1]), len(shifted_token_ids))
        base = sess["seq_len"]
        end = base + L_in
        eff_max_k = max(k, int(max_k)) if max_k and max_k > k else k
        if end + eff_max_k >= self.max_seq_len:
            eff_max_k = max(k, self.max_seq_len - end - 1)
            if end + k >= self.max_seq_len:
                return []

        tok_t = torch.tensor([list(shifted_token_ids[:L_in])], device=self.device, dtype=torch.long)
        pos_ids = self._pos_table[base:end]
        h_out, logits = self._run_one(h_pre_norm[:, :L_in, :].to(device=self.device, dtype=self.dtype), tok_t, pos_ids, sess["cache"], end)
        sess["seq_len"] = end

        need_probs = (min_prob > 0.0) or (eff_max_k > k)
        if k == 1 and eff_max_k == 1:
            return [int(logits[0, 0].argmax().item())]

        # Keep predicted token IDs (and optional top-1 probs) on GPU across all rollout steps;
        # perform ONE single `.tolist()` sync after the k-step loop (zero per-step `.item()` stalls!).
        draft_toks_gpu = torch.empty((eff_max_k,), device=self.device, dtype=torch.long)
        draft_probs_gpu = torch.empty((eff_max_k,), device=self.device, dtype=torch.float32) if need_probs else None

        if need_probs and draft_probs_gpu is not None:
            first_idx_t, first_prob_t = _top1_prob_torch_gpu(logits[0, 0])
            draft_toks_gpu[0] = first_idx_t
            draft_probs_gpu[0] = first_prob_t
        else:
            first_idx_t = logits[0, 0].argmax()
            draft_toks_gpu[0] = first_idx_t

        def _trim_chunk(tok_vals: List[int], prob_vals: Optional[List[float]], start_i: int) -> Tuple[List[int], bool, float]:
            kept: List[int] = []
            last_p = 1.0
            for idx_local, tv in enumerate(tok_vals):
                gi = start_i + idx_local
                pv = prob_vals[idx_local] if prob_vals is not None else 1.0
                if gi >= k and last_p < 0.78:
                    return kept, False, last_p
                kept.append(int(tv))
                last_p = pv
                if eos_token_ids and tv in eos_token_ids:
                    return kept, False, last_p
                if min_prob > 0.0 and pv < min_prob:
                    return kept, False, last_p
            return kept, True, last_p

        # Fast path: static CUDA/HIP Graph replay for standard-attention MTP rollouts (ZERO cache crop & ZERO syncs!)
        if self._use_cg and k > 1:
            kv0 = self._extract_layer0_kv(sess["cache"])
            if kv0 is not None and int(kv0[0].shape[2]) >= end:
                try:
                    k0, v0 = kv0
                    cg = self._ensure_mtp_cg(int(k0.shape[1]), int(k0.shape[3]))
                    with torch.cuda.device(self.device):
                        cg["k_buf"][:, :, :end, :].copy_(k0[:, :, :end, :])
                        cg["v_buf"][:, :, :end, :].copy_(v0[:, :, :end, :])
                        cg["hid_buf"].copy_(h_out[:, -1:, :])
                        cg["tok_buf"].copy_(first_idx_t.view(1, 1))
                        cur_pos = end
                        for step_i in range(1, k):
                            cg["pos_buf"].copy_(self._pos_table[cur_pos : cur_pos + 1])
                            keep = (self._pos_table <= cur_pos).view(1, 1, 1, self.max_seq_len)
                            cg["mask_buf"].copy_(torch.where(keep, self._zero_scalar, self._ninf_scalar))
                            cg["graph"].replay()
                            draft_toks_gpu[step_i] = cg["tok_out_buf"][0, 0]
                            if draft_probs_gpu is not None:
                                draft_probs_gpu[step_i] = cg["prob_out_buf"][0]
                            cg["hid_buf"].copy_(cg["h_out_buf"])
                            cg["tok_buf"].copy_(cg["tok_out_buf"])
                            cur_pos += 1
                        tok_k = draft_toks_gpu[:k].tolist()
                        prob_k = draft_probs_gpu[:k].tolist() if draft_probs_gpu is not None else None
                        drafts, cont, last_p = _trim_chunk(tok_k, prob_k, 0)
                        if cont and eff_max_k > k and last_p >= 0.78:
                            for step_i in range(k, eff_max_k):
                                cg["pos_buf"].copy_(self._pos_table[cur_pos : cur_pos + 1])
                                keep = (self._pos_table <= cur_pos).view(1, 1, 1, self.max_seq_len)
                                cg["mask_buf"].copy_(torch.where(keep, self._zero_scalar, self._ninf_scalar))
                                cg["graph"].replay()
                                draft_toks_gpu[step_i] = cg["tok_out_buf"][0, 0]
                                if draft_probs_gpu is not None:
                                    draft_probs_gpu[step_i] = cg["prob_out_buf"][0]
                                cg["hid_buf"].copy_(cg["h_out_buf"])
                                cg["tok_buf"].copy_(cg["tok_out_buf"])
                                cur_pos += 1
                            tok_ext = draft_toks_gpu[k:eff_max_k].tolist()
                            prob_ext = draft_probs_gpu[k:eff_max_k].tolist() if draft_probs_gpu is not None else None
                            # Check continuation from last_p of step k-1
                            ext_kept: List[int] = []
                            prev_p = last_p
                            for idx_local, tv in enumerate(tok_ext):
                                if prev_p < 0.78:
                                    break
                                pv = prob_ext[idx_local] if prob_ext is not None else 1.0
                                ext_kept.append(int(tv))
                                prev_p = pv
                                if eos_token_ids and tv in eos_token_ids:
                                    break
                                if min_prob > 0.0 and pv < min_prob:
                                    break
                            drafts.extend(ext_kept)
                        return drafts
                except Exception:
                    self._use_cg = False
                    self._cg_bundle = None

        # Enable past recording on DynamicCompressedLayer before speculative rollout so crop(-rolled) is exact!
        for l in getattr(sess["cache"], "layers", []):
            fn = getattr(l, "activate_past_recording", None)
            if callable(fn):
                try:
                    fn(recurrent_states_to_keep=eff_max_k)
                except TypeError:
                    fn()

        # Zero-sync GPU-resident eager rollout: keep `cur_tok_t` on GPU across all k steps,
        # syncing ONCE via `.tolist()` at the end of the k-step loop (and at most once more for extension)!
        cur_h = h_out[:, -1:, :]
        cur_tok_t = first_idx_t.view(1, 1)
        cur_pos = end
        for step_i in range(1, k):
            p_i = self._pos_table[cur_pos : cur_pos + 1]
            cur_h, logits_i = self._run_one(cur_h, cur_tok_t, p_i, sess["cache"], cur_pos + 1)
            if need_probs and draft_probs_gpu is not None:
                nxt_t, nxt_p = _top1_prob_torch_gpu(logits_i[0, 0])
                draft_toks_gpu[step_i] = nxt_t
                draft_probs_gpu[step_i] = nxt_p
            else:
                nxt_t = logits_i[0, 0].argmax()
                draft_toks_gpu[step_i] = nxt_t
            cur_tok_t = nxt_t.view(1, 1)
            cur_pos += 1

        tok_k = draft_toks_gpu[:k].tolist()
        prob_k = draft_probs_gpu[:k].tolist() if draft_probs_gpu is not None else None
        drafts, cont, last_p = _trim_chunk(tok_k, prob_k, 0)

        if cont and eff_max_k > k and last_p >= 0.78:
            for step_i in range(k, eff_max_k):
                p_i = self._pos_table[cur_pos : cur_pos + 1]
                cur_h, logits_i = self._run_one(cur_h, cur_tok_t, p_i, sess["cache"], cur_pos + 1)
                if need_probs and draft_probs_gpu is not None:
                    nxt_t, nxt_p = _top1_prob_torch_gpu(logits_i[0, 0])
                    draft_toks_gpu[step_i] = nxt_t
                    draft_probs_gpu[step_i] = nxt_p
                else:
                    nxt_t = logits_i[0, 0].argmax()
                    draft_toks_gpu[step_i] = nxt_t
                cur_tok_t = nxt_t.view(1, 1)
                cur_pos += 1
            tok_ext = draft_toks_gpu[k:eff_max_k].tolist()
            prob_ext = draft_probs_gpu[k:eff_max_k].tolist() if draft_probs_gpu is not None else None
            prev_p = last_p
            for idx_local, tv in enumerate(tok_ext):
                if prev_p < 0.78:
                    break
                pv = prob_ext[idx_local] if prob_ext is not None else 1.0
                drafts.append(int(tv))
                prev_p = pv
                if eos_token_ids and tv in eos_token_ids:
                    break
                if min_prob > 0.0 and pv < min_prob:
                    break

        # Roll back speculative rollout entries in MTP cache so next verified step stays aligned with `end`.
        rolled = cur_pos - end
        if rolled > 0:
            try:
                sess["cache"].crop(-rolled)
            except Exception:
                try:
                    sess["cache"].crop(end)
                except Exception:
                    pass
            for l in getattr(sess["cache"], "layers", []):
                if hasattr(l, "record_past"):
                    l.record_past = False
        return drafts

    @torch.inference_mode()
    def ingest_and_draft_tree(
        self,
        session_id: str,
        h_pre_norm: torch.Tensor,
        shifted_token_ids: Sequence[int],
        width: int = 3,
        depth: int = 5,
        max_nodes: int = 16,
        eos_token_ids: Optional[set[int]] = None,
        min_prob: float = 0.02,
    ) -> Optional[dict[str, Any]]:
        """Ingest accepted verifier hidden states and build a multi-branch speculative token tree.

        Safe for BOTH standard attention MTP (DeepSeek-V3 / Qwen3.5) and hybrid recurrent MTP
        (Qwen4 GatedDeltaNet): branches top-`width` candidates at depth 1 and top-2 siblings along
        the primary rollout, rolling the MTP cache cleanly back to the committed length `end`.
        """
        width = max(1, min(6, int(width)))
        depth = max(1, min(8, int(depth)))
        max_nodes = max(2, min(24, int(max_nodes)))
        if h_pre_norm.shape[1] == 0 or not shifted_token_ids:
            return None
        sess = self._get_sess(session_id)
        L_in = min(int(h_pre_norm.shape[1]), len(shifted_token_ids))
        base = sess["seq_len"]
        end = base + L_in
        if end + depth + 1 >= self.max_seq_len:
            return None

        tok_t = torch.tensor([list(shifted_token_ids[:L_in])], device=self.device, dtype=torch.long)
        pos_ids = self._pos_table[base:end]
        h_out, logits_0 = self._run_one(
            h_pre_norm[:, :L_in, :].to(device=self.device, dtype=self.dtype),
            tok_t,
            pos_ids,
            sess["cache"],
            end,
        )
        sess["seq_len"] = end

        root_tok = int(shifted_token_ids[L_in - 1])
        tokens: List[int] = [root_tok]
        parents: List[int] = [-1]
        node_logp: List[float] = [0.0]

        logp0 = F.log_softmax(logits_0[0, 0].float(), dim=-1)
        k1 = min(width, logp0.shape[-1], max_nodes - 1)
        vals1, idxs1 = torch.topk(logp0, k=k1)
        min_logp = math.log(max(1e-4, float(min_prob)))

        depth1_nodes: List[Tuple[int, int, float]] = []
        for rank in range(k1):
            lp = float(vals1[rank].item())
            if rank > 0 and lp < min_logp:
                continue
            tid = int(idxs1[rank].item())
            nid = len(tokens)
            tokens.append(tid)
            parents.append(0)
            node_logp.append(lp)
            depth1_nodes.append((nid, tid, lp))

        if not depth1_nodes:
            return None

        for l in getattr(sess["cache"], "layers", []):
            fn = getattr(l, "activate_past_recording", None)
            if callable(fn):
                try:
                    fn(recurrent_states_to_keep=depth)
                except TypeError:
                    fn()

        primary_nid, primary_tok, primary_lp = depth1_nodes[0]
        top_chain: List[int] = [primary_tok]
        top_cum_lp = primary_lp
        cur_parent = primary_nid
        cur_tok = primary_tok
        cur_h = h_out[:, -1:, :]
        cur_pos = end

        if not (eos_token_ids and cur_tok in eos_token_ids):
            for _ in range(depth - 1):
                if len(tokens) >= max_nodes:
                    break
                t_i = torch.tensor([[cur_tok]], device=self.device, dtype=torch.long)
                p_i = self._pos_table[cur_pos : cur_pos + 1]
                cur_h, logits_i = self._run_one(cur_h, t_i, p_i, sess["cache"], cur_pos + 1)
                cur_pos += 1
                logp_i = F.log_softmax(logits_i[0, 0].float(), dim=-1)
                k_step = min(2 if width >= 2 else 1, logp_i.shape[-1], max_nodes - len(tokens))
                vals_i, idxs_i = torch.topk(logp_i, k=k_step)
                parent_lp_before = top_cum_lp
                best_tid = int(idxs_i[0].item())
                best_lp = parent_lp_before + float(vals_i[0].item())
                best_nid = len(tokens)
                tokens.append(best_tid)
                parents.append(cur_parent)
                node_logp.append(best_lp)
                top_chain.append(best_tid)
                top_cum_lp = best_lp
                if k_step >= 2 and len(tokens) < max_nodes:
                    alt_lp = parent_lp_before + float(vals_i[1].item())
                    if alt_lp >= min_logp:
                        tokens.append(int(idxs_i[1].item()))
                        parents.append(cur_parent)
                        node_logp.append(alt_lp)
                cur_parent = best_nid
                cur_tok = best_tid
                if eos_token_ids and best_tid in eos_token_ids:
                    break

        rolled = cur_pos - end
        if rolled > 0:
            try:
                sess["cache"].crop(-rolled)
            except Exception:
                try:
                    sess["cache"].crop(end)
                except Exception:
                    pass
            for l in getattr(sess["cache"], "layers", []):
                if hasattr(l, "record_past"):
                    l.record_past = False

        if self.layout != "qwen4_hc_mtp" and len(depth1_nodes) >= 2 and depth >= 2 and len(tokens) < max_nodes:
            sec_nid, sec_tok, sec_lp = depth1_nodes[1]
            if not (eos_token_ids and sec_tok in eos_token_ids):
                cur_parent2 = sec_nid
                cur_tok2 = sec_tok
                cur_h2 = h_out[:, -1:, :]
                cur_pos2 = end
                cur_lp2 = sec_lp
                for _ in range(min(2, depth - 1)):
                    if len(tokens) >= max_nodes:
                        break
                    t_i = torch.tensor([[cur_tok2]], device=self.device, dtype=torch.long)
                    p_i = self._pos_table[cur_pos2 : cur_pos2 + 1]
                    cur_h2, logits_i = self._run_one(cur_h2, t_i, p_i, sess["cache"], cur_pos2 + 1)
                    cur_pos2 += 1
                    logp_i = F.log_softmax(logits_i[0, 0].float(), dim=-1)
                    v1, i1 = torch.topk(logp_i, k=1)
                    cand_lp = cur_lp2 + float(v1[0].item())
                    if cand_lp < min_logp:
                        break
                    tid2 = int(i1[0].item())
                    nid2 = len(tokens)
                    tokens.append(tid2)
                    parents.append(cur_parent2)
                    node_logp.append(cand_lp)
                    cur_parent2 = nid2
                    cur_tok2 = tid2
                    cur_lp2 = cand_lp
                    if eos_token_ids and tid2 in eos_token_ids:
                        break
                rolled2 = cur_pos2 - end
                if rolled2 > 0:
                    try:
                        sess["cache"].crop(-rolled2)
                    except Exception:
                        try:
                            sess["cache"].crop(end)
                        except Exception:
                            pass

        return {
            "tokens": tokens,
            "parents": parents,
            "top_chain": top_chain,
            "top_prob": round(float(math.exp(max(-20.0, top_cum_lp))), 4),
        }

    def info(self) -> dict[str, Any]:
        return {"kind": "native_mtp", "layout": self.layout, "cuda_graphs": self._use_cg}


# ---------------------------------------------------------------------------
# Generic DFlash / DFlash2 Parallel Block-Diffusion Speculative Draft Head
# (compatible with DFlashDraftModel, DFlash2DraftModel, MiniMaxDFlash2DraftModel, etc.)
# ---------------------------------------------------------------------------

class _DFlashGemmaRMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        var = xf.pow(2).mean(dim=-1, keepdim=True)
        out = xf * torch.rsqrt(var + self.eps)
        return (out * (1.0 + self.weight.float())).to(orig_dtype)


class _DFlashGroupedConv(nn.Module):
    """Grouped dynamic depthwise K-tap convolution across one DFlash2 block."""

    def __init__(self, hidden_size: int, block_size: int, taps: int, group_size: int) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.block_size = int(block_size)
        self.taps = int(taps)
        self.group_size = int(group_size)
        self.num_groups = self.hidden_size // self.group_size
        base = torch.zeros(2, self.taps, self.hidden_size)
        base[:, 0] = 1.0
        self.base_kernel = nn.Parameter(base)
        self.kernel_projection = nn.Linear(self.hidden_size, 2 * self.taps * self.num_groups, bias=False)

    def _convolve(self, hidden_states: torch.Tensor, delta: torch.Tensor, side: int) -> torch.Tensor:
        # hidden_states: [N, H], delta: [N, taps, num_groups]
        orig_shape = hidden_states.shape
        x = hidden_states.reshape(-1, self.hidden_size)
        d = delta.reshape(-1, self.taps, self.num_groups)
        blocks = x.unflatten(-1, (self.num_groups, self.group_size))
        coeffs = self.base_kernel[side].view(1, self.taps, self.num_groups, self.group_size) + d.unsqueeze(-1)
        out = coeffs[:, 0] * blocks
        pos = torch.arange(x.shape[0], device=x.device)
        if self.block_size & (self.block_size - 1) == 0:
            pos = pos & (self.block_size - 1)
        else:
            pos = pos % self.block_size
        for tap in range(1, self.taps):
            if x.shape[0] > tap:
                shifted = F.pad(blocks[:-tap], (0, 0, 0, 0, tap, 0))
            else:
                shifted = torch.zeros_like(blocks)
            shifted = torch.where((pos >= tap).view(-1, 1, 1), shifted, torch.zeros_like(shifted))
            out = out + coeffs[:, tap] * shifted
        return out.flatten(-2).reshape(orig_shape)

    def prepare(self, hidden_states: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        coeffs = self.kernel_projection(hidden_states).reshape(
            *hidden_states.shape[:-1], 2, self.taps, self.num_groups
        )
        return self._convolve(hidden_states, coeffs[..., 0, :, :], side=0), coeffs[..., 1, :, :]

    def finish(self, hidden_states: torch.Tensor, coeffs: torch.Tensor) -> torch.Tensor:
        return self._convolve(hidden_states, coeffs, side=1)


class _DFlashDecoderLayer(nn.Module):
    def __init__(
        self,
        *,
        hidden_size: int,
        intermediate_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        rms_norm_eps: float,
        use_gemma_norm: bool,
        attention_bias: bool,
        has_qk_norm: bool,
        block_size: int,
        conv_kernel_size: int,
        conv_group_size: int,
        v_scale: Optional[float] = None,
    ) -> None:
        super().__init__()
        norm_cls = _DFlashGemmaRMSNorm if use_gemma_norm else _RMSNorm
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.v_scale = v_scale

        self.input_layernorm = norm_cls(hidden_size, eps=rms_norm_eps)
        self.q_proj = nn.Linear(hidden_size, num_heads * head_dim, bias=attention_bias)
        self.k_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=attention_bias)
        self.v_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=attention_bias)
        self.o_proj = nn.Linear(num_heads * head_dim, hidden_size, bias=attention_bias)
        self.q_norm: Optional[nn.Module] = norm_cls(head_dim, eps=rms_norm_eps) if has_qk_norm else None
        self.k_norm: Optional[nn.Module] = norm_cls(head_dim, eps=rms_norm_eps) if has_qk_norm else None

        self.post_attention_layernorm = norm_cls(hidden_size, eps=rms_norm_eps)
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

        self.attention_conv: Optional[_DFlashGroupedConv] = (
            _DFlashGroupedConv(hidden_size, block_size, conv_kernel_size, conv_group_size)
            if conv_kernel_size > 0 and conv_group_size > 0 and hidden_size % conv_group_size == 0
            else None
        )
        self.mlp_conv: Optional[_DFlashGroupedConv] = (
            _DFlashGroupedConv(hidden_size, block_size, conv_kernel_size, conv_group_size)
            if conv_kernel_size > 0 and conv_group_size > 0 and hidden_size % conv_group_size == 0
            else None
        )

    def project_context_kv(
        self,
        ctx_hidden: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # ctx_hidden: [1, L, H]
        bsz, seq_len, _ = ctx_hidden.shape
        k = self.k_proj(ctx_hidden).view(bsz, seq_len, self.num_kv_heads, self.head_dim)
        v = self.v_proj(ctx_hidden).view(bsz, seq_len, self.num_kv_heads, self.head_dim)
        if self.k_norm is not None:
            k = self.k_norm(k)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        if self.v_scale is not None:
            v = v * self.v_scale
        k = _apply_rope_partial_single(k, cos, sin)
        return k, v

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        ctx_k: Optional[torch.Tensor],
        ctx_v: Optional[torch.Tensor],
        attn_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        bsz, blk_len, _ = hidden_states.shape
        residual = hidden_states
        h = self.input_layernorm(hidden_states)

        attn_coeff = None
        if self.attention_conv is not None:
            h, attn_coeff = self.attention_conv.prepare(h)

        q = self.q_proj(h).view(bsz, blk_len, self.num_heads, self.head_dim)
        k = self.k_proj(h).view(bsz, blk_len, self.num_kv_heads, self.head_dim)
        v = self.v_proj(h).view(bsz, blk_len, self.num_kv_heads, self.head_dim)
        if self.q_norm is not None:
            q = self.q_norm(q)
        if self.k_norm is not None:
            k = self.k_norm(k)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        if self.v_scale is not None:
            v = v * self.v_scale
        q = _apply_rope_partial_single(q, cos, sin)
        k = _apply_rope_partial_single(k, cos, sin)

        full_k = torch.cat([ctx_k, k], dim=2) if ctx_k is not None and ctx_k.shape[2] > 0 else k
        full_v = torch.cat([ctx_v, v], dim=2) if ctx_v is not None and ctx_v.shape[2] > 0 else v

        if self.num_kv_heads != self.num_heads:
            rep = self.num_heads // self.num_kv_heads
            full_k = full_k.repeat_interleave(rep, dim=1)
            full_v = full_v.repeat_interleave(rep, dim=1)

        attn_out = F.scaled_dot_product_attention(q, full_k, full_v, attn_mask=attn_mask, is_causal=False)
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, blk_len, self.num_heads * self.head_dim)
        attn_out = self.o_proj(attn_out)
        if self.attention_conv is not None and attn_coeff is not None:
            attn_out = self.attention_conv.finish(attn_out, attn_coeff)

        h = residual + attn_out
        residual = h
        h = self.post_attention_layernorm(h)

        mlp_coeff = None
        if self.mlp_conv is not None:
            h, mlp_coeff = self.mlp_conv.prepare(h)
        mlp_out = self.down_proj(F.silu(self.gate_proj(h)) * self.up_proj(h))
        if self.mlp_conv is not None and mlp_coeff is not None:
            mlp_out = self.mlp_conv.finish(mlp_out, mlp_coeff)
        return residual + mlp_out


def _apply_rope_partial_single(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, L, head_dim]; cos/sin: [1, L, rotary_dim]
    rotary_dim = cos.shape[-1]
    cos_u = cos.unsqueeze(1)
    sin_u = sin.unsqueeze(1)
    if rotary_dim == x.shape[-1]:
        return (x * cos_u) + (_rotate_half(x) * sin_u)
    x_rot, x_pass = x[..., :rotary_dim], x[..., rotary_dim:]
    x_rot = (x_rot * cos_u) + (_rotate_half(x_rot) * sin_u)
    return torch.cat([x_rot, x_pass], dim=-1)


class _DFlashCandidateSelector(nn.Module):
    """DFlash2 low-rank transition lattice scoring K×K adjacent proposal transitions."""

    def __init__(self, hidden_size: int, vocab_size: int, state_rank: int, top_k: int) -> None:
        super().__init__()
        self.top_k = int(top_k)
        self.state_rank = int(state_rank)
        self.hidden_projection = nn.Linear(hidden_size, self.state_rank, bias=False)
        self.predecessor_codebook = nn.Parameter(torch.zeros(int(vocab_size), self.state_rank), requires_grad=False)
        self.successor_codebook = nn.Parameter(torch.zeros(int(vocab_size), self.state_rank), requires_grad=False)

    def select_greedy(
        self,
        *,
        candidate_ids: torch.Tensor,
        unary_logits: torch.Tensor,
        hidden_states: torch.Tensor,
        anchor_token_id: int,
    ) -> Tuple[List[int], float]:
        # candidate_ids/unary_logits: [1, S, K]; hidden_states: [1, S, H]
        _, slots, top_k = candidate_ids.shape
        proj_h = self.hidden_projection(hidden_states).float()  # [1, S, R]
        keys = self.successor_codebook[candidate_ids].float()  # [1, S, K, R]
        anchor_t = torch.tensor([[[anchor_token_id]]], device=candidate_ids.device, dtype=torch.long).expand(1, 1, top_k)
        pred_ids = torch.cat([anchor_t, candidate_ids[:, :-1]], dim=1) if slots > 1 else anchor_t
        preds = self.predecessor_codebook[pred_ids].float()  # [1, S, K, R]
        scores = unary_logits.float().unsqueeze(2) + torch.einsum("blpr,blcr->blpc", preds * proj_h.unsqueeze(2), keys)

        # Walk greedy path through the K×K lattice.
        idx = int(scores[0, 0, 0].argmax().item())
        probs0 = F.softmax(scores[0, 0, 0], dim=-1)
        top_prob = float(probs0[idx].item())
        tokens = [int(candidate_ids[0, 0, idx].item())]
        for edge in range(1, slots):
            idx = int(scores[0, edge, idx].argmax().item())
            tokens.append(int(candidate_ids[0, edge, idx].item()))
        return tokens, top_prob


class _DFlashSessionState:
    def __init__(self, num_layers: int, num_kv_heads: int, max_seq_len: int, head_dim: int, device: torch.device, dtype: torch.dtype) -> None:
        self.k_caches = [torch.zeros((1, num_kv_heads, max_seq_len, head_dim), device=device, dtype=dtype) for _ in range(num_layers)]
        self.v_caches = [torch.zeros((1, num_kv_heads, max_seq_len, head_dim), device=device, dtype=dtype) for _ in range(num_layers)]
        self.seq_len = 0
        self.max_seq_len = max_seq_len


class DFlashDraftHead(nn.Module):
    """Generic PyTorch DFlash / DFlash2 parallel block-diffusion speculative draft head.

    Proposes `block_size - 1` tokens (typically 7) in a single parallel forward pass using cached
    multi-layer target hidden states (`tap_layers`) + optional DFlash2 grouped dynamic convolutions
    and low-rank candidate transition selector.
    """

    def __init__(
        self,
        draft_dir: str,
        device: torch.device,
        dtype: torch.dtype,
        num_target_layers: int,
        max_seq_len: int = 4096,
        shared_embed_weight: Optional[torch.Tensor] = None,
        shared_lm_head: Optional[nn.Module] = None,
    ) -> None:
        super().__init__()
        self.draft_dir = Path(draft_dir)
        self.device = device
        self.dtype = dtype
        self.max_seq_len = max_seq_len

        raw_cfg = json.loads((self.draft_dir / "config.json").read_text(encoding="utf-8"))
        self.raw_cfg = raw_cfg
        dcfg = raw_cfg.get("dflash_config") if isinstance(raw_cfg.get("dflash_config"), dict) else {}

        self.hidden_size = int(raw_cfg["hidden_size"])
        self.intermediate_size = int(raw_cfg.get("intermediate_size") or self.hidden_size * 3)
        self.num_layers = int(raw_cfg.get("num_hidden_layers") or 5)
        self.num_heads = int(raw_cfg["num_attention_heads"])
        self.num_kv_heads = int(raw_cfg.get("num_key_value_heads") or self.num_heads)
        self.head_dim = int(raw_cfg.get("head_dim") or (self.hidden_size // self.num_heads))
        self.vocab_size = int(raw_cfg.get("vocab_size") or 0)
        self.rms_norm_eps = float(raw_cfg.get("rms_norm_eps") or 1e-6)
        self.use_gemma_norm = bool(raw_cfg.get("use_gemma_norm", False))
        self.attention_bias = bool(raw_cfg.get("attention_bias", False))
        self.is_causal = bool(raw_cfg.get("is_causal", True))
        self.sliding_window = int(raw_cfg.get("sliding_window") or 0)

        self.block_size = int(dcfg.get("block_size") or raw_cfg.get("block_size") or 8)
        self.mask_token_id = int(dcfg.get("mask_token_id") if dcfg.get("mask_token_id") is not None else 0)
        self.tap_layers: List[int] = dflash_tap_layers(num_target_layers, raw_cfg)
        self.output_multiplier = float(dcfg.get("output_multiplier") if dcfg.get("output_multiplier") is not None else 1.0)
        raw_softcap = dcfg.get("final_logit_softcapping")
        self.final_logit_softcapping: Optional[float] = float(raw_softcap) if raw_softcap is not None else None
        raw_vscale = dcfg.get("attention_value_scale")
        v_scale = float(raw_vscale) if raw_vscale is not None else None

        # Load safetensors weights first so we know exact optional modules (convs, qk_norm, selector, norm).
        weights = self._read_safetensors(self.draft_dir)
        norm_weights: Dict[str, torch.Tensor] = {}
        for k, v in weights.items():
            nk = k[len("model.") :] if k.startswith("model.") else k
            if nk == "encoder.fc.weight":
                nk = "fc.weight"
            elif nk == "encoder.output_norm_enc.weight":
                nk = "hidden_norm.weight"
            norm_weights[nk] = v

        has_qk_norm = "layers.0.self_attn.q_norm.weight" in norm_weights or "layers.0.self_attn.k_norm.weight" in norm_weights
        has_conv = "layers.0.attention_conv.base_kernel" in norm_weights
        conv_k = int(dcfg.get("conv_kernel_size") or 0) if has_conv else 0
        conv_g = int(dcfg.get("conv_group_size") or 0) if has_conv else 0

        norm_cls = _DFlashGemmaRMSNorm if self.use_gemma_norm else _RMSNorm
        fc_in = int(norm_weights["fc.weight"].shape[1]) if "fc.weight" in norm_weights else len(self.tap_layers) * self.hidden_size
        self.fc = nn.Linear(fc_in, self.hidden_size, bias=("fc.bias" in norm_weights))
        self.hidden_norm = norm_cls(self.hidden_size, eps=self.rms_norm_eps)
        self.layers = nn.ModuleList(
            [
                _DFlashDecoderLayer(
                    hidden_size=self.hidden_size,
                    intermediate_size=self.intermediate_size,
                    num_heads=self.num_heads,
                    num_kv_heads=self.num_kv_heads,
                    head_dim=self.head_dim,
                    rms_norm_eps=self.rms_norm_eps,
                    use_gemma_norm=self.use_gemma_norm,
                    attention_bias=self.attention_bias,
                    has_qk_norm=has_qk_norm,
                    block_size=self.block_size,
                    conv_kernel_size=conv_k,
                    conv_group_size=conv_g,
                    v_scale=v_scale,
                )
                for _ in range(self.num_layers)
            ]
        )
        self.norm: Optional[nn.Module] = norm_cls(self.hidden_size, eps=self.rms_norm_eps) if "norm.weight" in norm_weights else None

        sel_rank = int(dcfg.get("selector_rank") or 0)
        sel_topk = int(dcfg.get("selector_top_k") or 16)
        self.candidate_selector: Optional[_DFlashCandidateSelector] = (
            _DFlashCandidateSelector(self.hidden_size, self.vocab_size, sel_rank, sel_topk)
            if sel_rank > 0 and "candidate_selector.hidden_projection.weight" in norm_weights
            else None
        )
        self.kind = "dflash2" if self.candidate_selector is not None else "dflash"

        # Bind weights cleanly into submodules.
        self._load_state(norm_weights)

        # Shared token embedding & LM head from the target model (zero extra VRAM!).
        if "embed_tokens.weight" in norm_weights:
            self.embed_tokens = nn.Embedding.from_pretrained(norm_weights["embed_tokens.weight"].to(device=device, dtype=dtype), freeze=True)
        elif shared_embed_weight is not None:
            self.embed_tokens = nn.Embedding.from_pretrained(shared_embed_weight.detach().to(device=device, dtype=dtype), freeze=True)
        else:
            raise RuntimeError("DFlashDraftHead requires target embed_tokens.weight")
        if shared_lm_head is None:
            raise RuntimeError("DFlashDraftHead requires target lm_head")
        self.lm_head = shared_lm_head

        # Precompute RoPE cos/sin table (supports partial_rotary_factor!).
        rope_params = raw_cfg.get("rope_parameters") or raw_cfg.get("rope_scaling") or {}
        rope_theta = float(raw_cfg.get("rope_theta") or rope_params.get("rope_theta") or 10000000.0)
        partial = float(raw_cfg.get("partial_rotary_factor") or rope_params.get("partial_rotary_factor") or 1.0)
        rotary_dim = max(2, int(self.head_dim * partial) & ~1)
        inv_freq = 1.0 / (rope_theta ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32) / rotary_dim))
        pos = torch.arange(0, max_seq_len + self.block_size + 16, dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        self.register_buffer("_rope_cos", emb.cos().to(device=device, dtype=dtype), persistent=False)
        self.register_buffer("_rope_sin", emb.sin().to(device=device, dtype=dtype), persistent=False)

        self.to(device=device, dtype=dtype)
        self.eval()
        self.sessions: Dict[str, _DFlashSessionState] = {}

    @staticmethod
    def _read_safetensors(draft_dir: Path) -> Dict[str, torch.Tensor]:
        out: Dict[str, torch.Tensor] = {}
        files = sorted(draft_dir.glob("*.safetensors"))
        if not files:
            raise FileNotFoundError(f"No .safetensors files in DFlash draft dir {draft_dir}")
        for sf in files:
            with safe_open(str(sf), framework="pt", device="cpu") as f:
                for k in f.keys():
                    out[k] = f.get_tensor(k)
        return out

    def _load_state(self, norm_weights: Dict[str, torch.Tensor]) -> None:
        def _copy(param: nn.Parameter, key: str) -> None:
            if key in norm_weights:
                with torch.no_grad():
                    param.copy_(norm_weights[key].to(dtype=param.dtype))

        _copy(self.fc.weight, "fc.weight")
        if self.fc.bias is not None:
            _copy(self.fc.bias, "fc.bias")
        _copy(self.hidden_norm.weight, "hidden_norm.weight")
        if self.norm is not None:
            _copy(self.norm.weight, "norm.weight")

        for i, layer in enumerate(self.layers):
            p = f"layers.{i}."
            _copy(layer.input_layernorm.weight, p + "input_layernorm.weight")
            _copy(layer.post_attention_layernorm.weight, p + "post_attention_layernorm.weight")
            _copy(layer.q_proj.weight, p + "self_attn.q_proj.weight")
            _copy(layer.k_proj.weight, p + "self_attn.k_proj.weight")
            _copy(layer.v_proj.weight, p + "self_attn.v_proj.weight")
            _copy(layer.o_proj.weight, p + "self_attn.o_proj.weight")
            if layer.q_proj.bias is not None:
                _copy(layer.q_proj.bias, p + "self_attn.q_proj.bias")
                _copy(layer.k_proj.bias, p + "self_attn.k_proj.bias")
                _copy(layer.v_proj.bias, p + "self_attn.v_proj.bias")
                _copy(layer.o_proj.bias, p + "self_attn.o_proj.bias")
            if layer.q_norm is not None:
                _copy(layer.q_norm.weight, p + "self_attn.q_norm.weight")
            if layer.k_norm is not None:
                _copy(layer.k_norm.weight, p + "self_attn.k_norm.weight")
            _copy(layer.gate_proj.weight, p + "mlp.gate_proj.weight")
            _copy(layer.up_proj.weight, p + "mlp.up_proj.weight")
            _copy(layer.down_proj.weight, p + "mlp.down_proj.weight")
            if layer.attention_conv is not None:
                _copy(layer.attention_conv.base_kernel, p + "attention_conv.base_kernel")
                _copy(layer.attention_conv.kernel_projection.weight, p + "attention_conv.kernel_projection.weight")
            if layer.mlp_conv is not None:
                _copy(layer.mlp_conv.base_kernel, p + "mlp_conv.base_kernel")
                _copy(layer.mlp_conv.kernel_projection.weight, p + "mlp_conv.kernel_projection.weight")

        if self.candidate_selector is not None:
            _copy(self.candidate_selector.hidden_projection.weight, "candidate_selector.hidden_projection.weight")
            _copy(self.candidate_selector.predecessor_codebook, "candidate_selector.predecessor_codebook")
            _copy(self.candidate_selector.successor_codebook, "candidate_selector.successor_codebook")

    def _get_session(self, session_id: str) -> _DFlashSessionState:
        sess = self.sessions.get(session_id)
        if sess is None:
            sess = _DFlashSessionState(self.num_layers, self.num_kv_heads, self.max_seq_len, self.head_dim, self.device, self.dtype)
            self.sessions[session_id] = sess
        return sess

    def truncate(self, session_id: str, new_len: int) -> None:
        sess = self.sessions.get(session_id)
        if sess is not None:
            sess.seq_len = max(0, min(sess.seq_len, int(new_len)))

    def reset(self, session_id: str) -> None:
        self.sessions.pop(session_id, None)

    @torch.inference_mode()
    def _draft_block(
        self,
        session_id: str,
        aux_hidden: torch.Tensor,
        token_ids: Sequence[int],
    ) -> Tuple[List[int], float]:
        sess = self._get_session(session_id)
        new_len = int(aux_hidden.shape[1])
        if new_len <= 0 or not token_ids:
            return [], 0.0
        base_pos = sess.seq_len
        end_pos = base_pos + new_len
        if end_pos + self.block_size >= sess.max_seq_len:
            return [], 0.0

        # 1. Project multi-layer target hidden states and materialize context K/V into each draft layer's cache.
        ctx_hidden = self.hidden_norm(self.fc(aux_hidden.to(device=self.device, dtype=self.dtype)))
        ctx_cos = self._rope_cos[base_pos:end_pos].unsqueeze(0)
        ctx_sin = self._rope_sin[base_pos:end_pos].unsqueeze(0)
        for idx, layer in enumerate(self.layers):
            ck, cv = layer.project_context_kv(ctx_hidden, ctx_cos, ctx_sin)
            sess.k_caches[idx][:, :, base_pos:end_pos, :].copy_(ck)
            sess.v_caches[idx][:, :, base_pos:end_pos, :].copy_(cv)
        sess.seq_len = end_pos

        # 2. Build one parallel block `[anchor_tok, MASK, MASK, ..., MASK]` of length `block_size`.
        anchor_id = int(token_ids[-1])
        blk = self.block_size
        block_ids = torch.full((1, blk), self.mask_token_id, device=self.device, dtype=torch.long)
        block_ids[0, 0] = anchor_id
        h = self.embed_tokens(block_ids)

        # Sliding-window slice of cached context K/V.
        win_start = max(0, end_pos - max(1, self.sliding_window - blk)) if self.sliding_window > blk else 0
        ctx_len = end_pos - win_start

        # Attention mask: block queries attend to all context keys, plus causal or bidirectional self-attention within block.
        attn_mask: Optional[torch.Tensor] = None
        if self.is_causal:
            m = torch.ones((1, 1, blk, ctx_len + blk), device=self.device, dtype=torch.bool)
            m[:, :, :, ctx_len:] = torch.tril(torch.ones((blk, blk), device=self.device, dtype=torch.bool))
            attn_mask = m

        blk_cos = self._rope_cos[end_pos : end_pos + blk].unsqueeze(0)
        blk_sin = self._rope_sin[end_pos : end_pos + blk].unsqueeze(0)
        for idx, layer in enumerate(self.layers):
            ck = sess.k_caches[idx][:, :, win_start:end_pos, :] if ctx_len > 0 else None
            cv = sess.v_caches[idx][:, :, win_start:end_pos, :] if ctx_len > 0 else None
            h = layer(h, blk_cos, blk_sin, ck, cv, attn_mask)

        if self.norm is not None:
            h = self.norm(h)

        # 3. Score proposal slots 1..(block_size-1) through target LM head (+ DFlash2 lattice selector if present).
        pred_h = h[:, 1:, :]  # [1, block_size - 1, H]
        logits = self.lm_head(pred_h).float()
        if self.output_multiplier != 1.0:
            logits = logits * self.output_multiplier
        if self.final_logit_softcapping is not None and self.final_logit_softcapping > 0:
            logits = torch.tanh(logits / self.final_logit_softcapping) * self.final_logit_softcapping

        if self.candidate_selector is not None:
            k_sel = min(self.candidate_selector.top_k, logits.shape[-1])
            unary_vals, cand_ids = torch.topk(logits, k=k_sel, dim=-1)
            tokens, top_prob = self.candidate_selector.select_greedy(
                candidate_ids=cand_ids,
                unary_logits=unary_vals,
                hidden_states=pred_h,
                anchor_token_id=anchor_id,
            )
            return tokens, top_prob

        probs0 = F.softmax(logits[0, 0], dim=-1)
        top_idx = logits[0].argmax(dim=-1)
        return [int(t) for t in top_idx.tolist()], float(probs0[int(top_idx[0].item())].item())

    @torch.inference_mode()
    def ingest_and_draft(
        self,
        session_id: str,
        aux_hidden: torch.Tensor,
        token_ids: Sequence[int],
        k: int = 7,
        eos_token_ids: Optional[set[int]] = None,
        min_prob: float = 0.0,
        max_k: int = 0,
    ) -> List[int]:
        drafts, _ = self._draft_block(session_id, aux_hidden, token_ids)
        if not drafts:
            return []
        out: List[int] = []
        limit = min(len(drafts), max(int(k), int(max_k)) if max_k > 0 else int(k))
        for tid in drafts[: max(1, limit)]:
            out.append(tid)
            if eos_token_ids and tid in eos_token_ids:
                break
        return out

    @torch.inference_mode()
    def ingest_and_draft_tree(
        self,
        session_id: str,
        aux_hidden: torch.Tensor,
        token_ids: Sequence[int],
        width: int = 3,
        depth: int = 7,
        max_nodes: int = 16,
        eos_token_ids: Optional[set[int]] = None,
    ) -> Optional[dict[str, Any]]:
        drafts, top_prob = self._draft_block(session_id, aux_hidden, token_ids)
        if not drafts:
            return None
        chain: List[int] = []
        for tid in drafts[: max(1, min(depth, max_nodes))]:
            chain.append(tid)
            if eos_token_ids and tid in eos_token_ids:
                break
        return {
            "tokens": chain,
            "parents": [-1] + list(range(len(chain) - 1)),
            "top_chain": chain,
            "top_prob": round(float(top_prob), 4),
        }

    def info(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "block_size": self.block_size,
            "tap_layers": list(self.tap_layers),
            "num_layers": self.num_layers,
        }


def load_speculative_head(
    draft_dir: str,
    device: torch.device,
    dtype: torch.dtype,
    num_target_layers: int,
    max_seq_len: int = 4096,
    shared_embed_weight: Optional[torch.Tensor] = None,
    shared_lm_head: Optional[nn.Module] = None,
) -> nn.Module:
    """Generic factory: loads either `DFlashDraftHead` (DFlash/DFlash2) or `Eagle3DraftHead` from `config.json`."""
    cfg_path = Path(draft_dir) / "config.json"
    raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    if _is_dflash_config(raw_cfg):
        return DFlashDraftHead(
            draft_dir,
            device=device,
            dtype=dtype,
            num_target_layers=num_target_layers,
            max_seq_len=max_seq_len,
            shared_embed_weight=shared_embed_weight,
            shared_lm_head=shared_lm_head,
        )
    return Eagle3DraftHead(
        draft_dir,
        device=device,
        dtype=dtype,
        num_target_layers=num_target_layers,
        max_seq_len=max_seq_len,
        shared_embed_weight=shared_embed_weight,
    )

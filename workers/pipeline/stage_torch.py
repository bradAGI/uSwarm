"""Universal PyTorch partial-layer stage runner for NVIDIA CUDA, AMD ROCm, Apple MPS, and CPU.

Supports virtually ANY Hugging Face CausalLM architecture (Qwen3, Qwen3-MoE, Qwen2/2.5, Llama 3/4,
Mistral, Mixtral, DeepSeek-V3/R1, Gemma 2/3, Phi-3/4, Cohere, Olmo2, Granite, StarCoder2, etc.)
inside ONE unified cross-vendor pool alongside Apple MLX:
  - Instantiates the HF model on the zero-memory `meta` device via `AutoModelForCausalLM.from_config`,
    prunes to ONLY `layers[start_layer:end_layer]`, and streams ONLY owned tensors from `.safetensors`
    via `safe_open` (unowned shards are never opened; unowned layers never touch RAM or VRAM).
  - Re-indexes attention `layer_idx` to stage-local `0..k-1`, handles dual global/sliding-window
    RoPE & attention masks (Gemma 2/3), embedding scaling, logit soft-capping, MoE layers, and
    MLA (DeepSeek-V3).
  - Uses O(1)-truncate `StaticStageKVCache` for standard GQA/MHA models and `DynamicCache` for
    non-uniform KV geometries (e.g., DeepSeek-V3 MLA), plus local shared-seed sampling on Stage N-1.
"""

from __future__ import annotations

import copy
import importlib
import inspect
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from safetensors import safe_open
from torch import nn
from transformers import AutoConfig, AutoModelForCausalLM
from transformers.cache_utils import DynamicCache

from wire import (
    decode_mxfp8_numpy,
    encode_mxfp8_numpy,
    sample_token_from_logits,
    verify_speculative_logits,
)


def resolve_device(device: str = "auto") -> torch.device:
    if device != "auto":
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _detect_torch_device_profile(device: torch.device) -> Tuple[str, int, float]:
    """Return `(device_label, vram_mb, estimated_bandwidth_gbps)` for proportional layer splitting."""
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        name = props.name
        vram_mb = int(props.total_memory // (1024 * 1024))
        low = name.lower()
        is_rocm = bool(getattr(torch.version, "hip", None))
        label = f"amd-rocm:{name}" if is_rocm else f"nvidia-cuda:{name}"
        if any(k in low for k in ("h100", "h200", "b200", "mi300", "mi325")):
            bw = 3000.0
        elif any(k in low for k in ("5090", "a100", "mi250")):
            bw = 1600.0
        elif any(k in low for k in ("4090", "3090", "7900 xtx", "a6000", "l40")):
            bw = 950.0
        elif any(k in low for k in ("4080", "3080", "7900 xt", "4070 ti")):
            bw = 700.0
        else:
            bw = 400.0
        return label, vram_mb, bw
    if device.type == "mps":
        return "apple-mps", 16384, 350.0
    return "cpu", 4096, 50.0


def resolve_dtype(config: Any, device: torch.device, dtype: str = "auto") -> torch.dtype:
    if dtype != "auto":
        return {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[dtype.lower()]
    cfg_dtype = getattr(config, "dtype", None) or getattr(config, "torch_dtype", None)
    if isinstance(cfg_dtype, str):
        cfg_dtype = getattr(torch, cfg_dtype, None)
    if isinstance(cfg_dtype, torch.dtype):
        return cfg_dtype
    return torch.bfloat16 if device.type in ("cuda", "mps") else torch.float32


class StaticStageKVCache:
    """Preallocated per-session KV cache with O(1) truncate() and zero decode reallocation."""

    def __init__(
        self,
        num_layers: int,
        num_kv_heads: int,
        max_seq_len: int,
        head_dim: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        self.max_seq_len = max_seq_len
        self.seq_len = 0
        self._write_pos: Optional[torch.Tensor] = None
        self._end_pos = 0
        self.k_cache = [
            torch.zeros((1, num_kv_heads, max_seq_len, head_dim), device=device, dtype=dtype)
            for _ in range(num_layers)
        ]
        self.v_cache = [
            torch.zeros((1, num_kv_heads, max_seq_len, head_dim), device=device, dtype=dtype)
            for _ in range(num_layers)
        ]

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return self.seq_len

    def prepare_step(self, cache_position: torch.Tensor, end_pos: int) -> None:
        self._write_pos = cache_position
        self._end_pos = end_pos

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: Optional[dict[str, Any]] = None,
        **extra: Any,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        assert self._write_pos is not None
        self.k_cache[layer_idx].index_copy_(2, self._write_pos, key_states)
        self.v_cache[layer_idx].index_copy_(2, self._write_pos, value_states)
        return (
            self.k_cache[layer_idx][:, :, : self._end_pos, :],
            self.v_cache[layer_idx][:, :, : self._end_pos, :],
        )

    def truncate(self, new_len: int) -> None:
        if new_len < 0 or new_len > self.seq_len:
            raise ValueError(f"Invalid truncate new_len={new_len} for seq_len={self.seq_len}")
        self.seq_len = new_len


@dataclass
class _TorchSession:
    cache: Any  # StaticStageKVCache or DynamicCache
    seq_len: int = 0


def _index_safetensors(model_dir: Path) -> Dict[str, Path]:
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.exists():
        data = json.loads(index_path.read_text())
        return {k: model_dir / v for k, v in data["weight_map"].items()}
    single = model_dir / "model.safetensors"
    if single.exists():
        with safe_open(str(single), framework="pt", device="cpu") as f:
            return {k: single for k in f.keys()}
    shards = sorted(model_dir.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No safetensors weights found in {model_dir}")
    out: Dict[str, Path] = {}
    for shard in shards:
        with safe_open(str(shard), framework="pt", device="cpu") as f:
            for k in f.keys():
                out[k] = shard
    return out


def _extract_backbone(full_model: nn.Module) -> Tuple[nn.Module, nn.Module, str]:
    """Unwrap `(lm_container, transformer_backbone, ckpt_prefix)` across standard CausalLM & VLM text backbones."""
    if hasattr(full_model, "language_model"):
        lm = full_model.language_model
        if hasattr(lm, "model") and hasattr(lm.model, "layers"):
            return lm, lm.model, "language_model.model."
    if hasattr(full_model, "model") and hasattr(full_model.model, "layers"):
        return full_model, full_model.model, "model."
    if hasattr(full_model, "transformer") and hasattr(full_model.transformer, "h"):
        return full_model, full_model.transformer, "transformer."
    raise ValueError(f"Unsupported HF CausalLM backbone structure: {type(full_model).__name__}")


def _reinit_rotary_on_device(rotary_mod: nn.Module, config: Any, device: torch.device) -> nn.Module:
    """Re-instantiate a tiny RoPE helper directly on `device` (meta tensors have no data)."""
    cls = type(rotary_mod)
    sig = inspect.signature(cls.__init__).parameters
    kwargs: dict[str, Any] = {}
    if "config" in sig:
        kwargs["config"] = config
    if "device" in sig:
        kwargs["device"] = device
    # Preserve local/sliding layer_type if this is a secondary RoPE (e.g. Gemma 3 rotary_emb_local).
    if "layer_type" in sig and hasattr(rotary_mod, "layer_type"):
        kwargs["layer_type"] = rotary_mod.layer_type
    inst = cls(**kwargs)
    return inst.to(device=device)


class UniversalPartialTorchModule(nn.Module):
    """Universal partial-layer wrapper built from any HF `AutoModelForCausalLM` on `meta` device."""

    def __init__(self, config: Any, start_layer: int, end_layer: int, device: torch.device) -> None:
        super().__init__()
        self.config = config
        self.start_layer = start_layer
        self.end_layer = end_layer
        self.num_layers = int(config.num_hidden_layers)
        self.is_first = start_layer == 0
        self.is_last = end_layer == self.num_layers
        self.model_type = getattr(config, "model_type", "")
        self.hc_count = int(getattr(config, "hc_count", 1) or 1)
        self.wire_hidden_size = int(config.hidden_size) * self.hc_count

        # Note: HF's Gemma2/Gemma3 embed_tokens (Gemma2ScaledWordEmbedding) already applies sqrt(hidden_size) internally.
        self.final_logit_softcapping: Optional[float] = getattr(config, "final_logit_softcapping", None)

        all_types = getattr(config, "layer_types", None)
        if not all_types:
            # Gemma 2 alternates sliding_attention / full_attention when sliding_window is set.
            if self.model_type == "gemma2" and getattr(config, "sliding_window", None):
                all_types = ["sliding_attention" if i % 2 == 0 else "full_attention" for i in range(self.num_layers)]
            else:
                all_types = ["full_attention"] * self.num_layers
        self.layer_types: List[str] = [all_types[i] for i in range(start_layer, end_layer)]
        self.has_linear_attention = "linear_attention" in self.layer_types
        self.has_indexed_attention = "indexed_attention" in self.layer_types
        self.uses_mrope = bool(
            (isinstance(getattr(config, "rope_parameters", None), dict) and "mrope_section" in config.rope_parameters)
            or (isinstance(getattr(config, "rope_scaling", None), dict) and "mrope_section" in config.rope_scaling)
            or any(self.model_type.startswith(p) for p in ("qwen4", "qwen3_5", "qwen3_vl", "qwen2_vl", "qwen2_5_vl"))
        )

        # Stage-sliced config for hybrid DynamicCache (Qwen4 / Qwen3.5 linear + indexed/full attention).
        stage_cfg = copy.deepcopy(config)
        stage_cfg.num_hidden_layers = end_layer - start_layer
        if hasattr(stage_cfg, "layer_types") and stage_cfg.layer_types is not None:
            stage_cfg.layer_types = list(self.layer_types)
        self.stage_config = stage_cfg

        # Instantiate full architecture on zero-memory meta device, then keep ONLY owned slices!
        # Prefer SDPA (FlashAttention-2 / ROCm CK / Metal SDPA), falling back to eager for models
        # like Gemma 2 whose attention soft-capping does not support SDPA.
        with torch.device("meta"):
            try:
                full = AutoModelForCausalLM.from_config(config)
            except ValueError as err:
                if "scaled_dot_product_attention" not in str(err) and "sdpa" not in str(err).lower():
                    raise
                config._attn_implementation = "eager"
                full = AutoModelForCausalLM.from_config(config)
        lm, inner, ckpt_prefix = _extract_backbone(full)
        self.ckpt_prefix = ckpt_prefix

        self.embed_tokens: Optional[nn.Module] = getattr(inner, "embed_tokens", None) if self.is_first else None
        all_layers = inner.layers if hasattr(inner, "layers") else inner.h
        kept_layers = []
        for local_idx, global_idx in enumerate(range(start_layer, end_layer)):
            layer = all_layers[global_idx]
            # Re-index attention layer_idx to stage-local 0..(k-1) so caches stay compact and aligned.
            for sub in layer.modules():
                if hasattr(sub, "layer_idx"):
                    sub.layer_idx = local_idx
            kept_layers.append(layer)
        self.layers = nn.ModuleList(kept_layers)
        self.hyper_connection_mixer: Optional[nn.Module] = (
            getattr(inner, "hyper_connection_mixer", None) if self.is_last else None
        )
        self.norm: Optional[nn.Module] = getattr(inner, "norm", None) if self.is_last else None
        self.lm_head: Optional[nn.Module] = getattr(lm, "lm_head", None) if self.is_last else None
        # Optional compression mask factory for Qwen4 indexed_attention layers.
        inner_mod = importlib.import_module(type(inner).__module__)
        self._create_compression_mask = getattr(inner_mod, "create_compression_mask", None)

        # Re-materialize tiny non-persistent RoPE modules on `device`.
        self.rotary_emb: Optional[nn.Module] = (
            _reinit_rotary_on_device(inner.rotary_emb, config, device) if hasattr(inner, "rotary_emb") and inner.rotary_emb is not None else None
        )
        self.rotary_emb_local: Optional[nn.Module] = (
            _reinit_rotary_on_device(inner.rotary_emb_local, config, device)
            if hasattr(inner, "rotary_emb_local") and inner.rotary_emb_local is not None
            else None
        )
        # Cache rotary forward signature & PLE flag once (zero inspect overhead in the per-token hot loop!).
        self.rotary_takes_layer_type: bool = (
            "layer_type" in inspect.signature(self.rotary_emb.forward).parameters
            if self.rotary_emb is not None
            else False
        )
        self.distinct_layer_types: Tuple[str, ...] = tuple(dict.fromkeys(self.layer_types))
        self.needs_ple_ids: bool = bool(getattr(config, "ple_layer_ids", None))

        # Precompute per-layer forward signature flags once (zero overhead during decode!).
        self._layer_sig_info = []
        for layer in self.layers:
            params = inspect.signature(layer.forward).parameters
            self._layer_sig_info.append({
                "has_cache": "cache" in params,
                "has_past_kv": "past_key_values" in params,
                "has_pos_emb": "position_embeddings" in params,
                "has_pos_ids": "position_ids" in params,
                "has_cache_pos": "cache_position" in params,
                "has_use_cache": "use_cache" in params,
                "has_conv_mask": "conv_mask" in params,
                "has_ple_ids": "ple_input_ids" in params,
            })

    def _needed_weights(self, tensor_map: Dict[str, Path]) -> Dict[str, str]:
        """Map each parameter/buffer of this pruned stage back to its exact safetensors key."""
        # Auto-detect the checkpoint prefix (handles standalone `model.`, VLM `model.language_model.`,
        # `language_model.model.`, and GPT-style `transformer.`).
        p = self.ckpt_prefix
        for cand_p in (p, "model.language_model.", "language_model.model.", "model.", ""):
            if f"{cand_p}layers.{self.start_layer}.input_layernorm.weight" in tensor_map or any(
                k.startswith(f"{cand_p}layers.{self.start_layer}.") for k in tensor_map
            ):
                p = cand_p
                break
        mapping: Dict[str, str] = {}
        local_keys = [k for k, _ in self.named_parameters()] + [
            k for k, _ in self.named_buffers() if not k.startswith("rotary_emb")
        ]
        for lk in local_keys:
            if lk.startswith("embed_tokens."):
                cand = p + lk
                if cand in tensor_map:
                    mapping[lk] = cand
            elif lk.startswith("norm.") or lk.startswith("hyper_connection_mixer."):
                cand = p + lk
                if cand in tensor_map:
                    mapping[lk] = cand
            elif lk.startswith("lm_head."):
                lm_pref = p[:-len("model.")] if p.endswith("model.") else ""
                tied = bool(getattr(self.config, "tie_word_embeddings", False))
                embed_key = f"{p}embed_tokens.weight"
                lm_key = f"{lm_pref}{lk}"
                if self.is_first and tied and embed_key in tensor_map:
                    mapping[lk] = embed_key
                elif lm_key in tensor_map:
                    mapping[lk] = lm_key
                elif tied and embed_key in tensor_map:
                    mapping[lk] = embed_key
                else:
                    raise KeyError(f"Missing checkpoint weight for {lk} (tried {lm_key} and {embed_key})")
            elif lk.startswith("layers."):
                rest = lk[len("layers.") :]
                dot = rest.find(".")
                local_idx = int(rest[:dot])
                global_idx = self.start_layer + local_idx
                cand = f"{p}layers.{global_idx}.{rest[dot + 1 :]}"
                if cand in tensor_map:
                    mapping[lk] = cand
        return mapping

    def load_partial_weights(self, model_dir: Path, device: torch.device, dtype: torch.dtype) -> int:
        tensor_map = _index_safetensors(model_dir)
        key_map = self._needed_weights(tensor_map)

        by_shard: Dict[Path, List[Tuple[str, str]]] = {}
        for local_key, ckpt_key in key_map.items():
            by_shard.setdefault(tensor_map[ckpt_key], []).append((local_key, ckpt_key))

        state_dict: Dict[str, torch.Tensor] = {}
        loaded_ckpt: Dict[str, torch.Tensor] = {}
        loaded_bytes = 0
        for shard_path, pairs in by_shard.items():
            with safe_open(str(shard_path), framework="pt", device="cpu") as f:
                for local_key, ckpt_key in pairs:
                    if ckpt_key in loaded_ckpt:
                        state_dict[local_key] = loaded_ckpt[ckpt_key]
                        continue
                    raw = f.get_tensor(ckpt_key)
                    # Preserve per-tensor checkpoint dtypes (e.g. Qwen4/Qwen3.5 float32 A_log / dt_bias)
                    # while moving weights to `device`; only cast when checkpoint is fp32 and target is reduced precision on non-special params.
                    keep_raw_dtype = (not raw.is_floating_point()) or raw.dtype == dtype or ckpt_key.endswith((".A_log", ".dt_bias"))
                    t = raw.to(device=device) if keep_raw_dtype else raw.to(device=device, dtype=dtype)
                    loaded_ckpt[ckpt_key] = t
                    state_dict[local_key] = t
                    loaded_bytes += t.numel() * t.element_size()

        self.load_state_dict(state_dict, strict=False, assign=True)
        # Re-materialize any remaining non-persistent meta buffers (e.g. Gemma2/3 embed_scale).
        for name, buf in list(self.named_buffers()):
            if buf.is_meta:
                parts = name.split(".")
                parent = self
                for part in parts[:-1]:
                    parent = getattr(parent, part)
                if parts[-1] == "embed_scale":
                    val = torch.tensor(math.sqrt(float(self.config.hidden_size)), dtype=dtype, device=device)
                else:
                    val = torch.zeros(buf.shape, dtype=buf.dtype, device=device)
                setattr(parent, parts[-1], val)

        if (
            self.is_first
            and self.is_last
            and getattr(self.config, "tie_word_embeddings", False)
            and self.lm_head is not None
            and self.embed_tokens is not None
            and key_map.get("lm_head.weight") == f"{self.ckpt_prefix}embed_tokens.weight"
        ):
            self.lm_head.weight = self.embed_tokens.weight
        return loaded_bytes


def _decode_hidden_torch(payload: bytes, shape: Tuple[int, ...], wire_dtype: str, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if wire_dtype == "bf16":
        u16 = torch.frombuffer(bytearray(payload), dtype=torch.uint16).reshape(shape)
        return u16.view(torch.bfloat16).to(device=device, dtype=dtype)
    if wire_dtype == "fp16":
        t = torch.frombuffer(bytearray(payload), dtype=torch.float16).reshape(shape)
        return t.to(device=device, dtype=dtype)
    if wire_dtype == "mxfp8":
        f32 = decode_mxfp8_numpy(payload, shape)
        return torch.from_numpy(f32).to(device=device, dtype=dtype)
    raise ValueError(f"Unsupported wire_dtype: {wire_dtype}")


def _encode_hidden_torch(h: torch.Tensor, wire_dtype: str) -> bytes:
    if wire_dtype == "bf16":
        u16 = h.detach().to(device="cpu", dtype=torch.bfloat16).contiguous().view(torch.uint16)
        return u16.numpy().tobytes()
    if wire_dtype == "fp16":
        return h.detach().to(device="cpu", dtype=torch.float16).contiguous().numpy().tobytes()
    if wire_dtype == "mxfp8":
        f32 = h.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()
        return encode_mxfp8_numpy(f32)
    raise ValueError(f"Unsupported wire_dtype: {wire_dtype}")


def _crop_dynamic_cache(cache: DynamicCache, cur_len: int, new_len: int) -> DynamicCache:
    if new_len <= 0:
        return DynamicCache()
    delta = cur_len - new_len
    if delta <= 0:
        return cache
    # transformers 5.x requires a negative delta; transformers 4.x takes positive new_len.
    try:
        cache.crop(-delta)
    except ValueError:
        cache.crop(new_len)
    return cache


class TorchStageBackend:
    backend_name = "torch"

    def __init__(self, device: str = "auto") -> None:
        self.device = resolve_device(device)
        self.device_label, self.vram_mb, self.bandwidth_gbps = _detect_torch_device_profile(self.device)
        self.model: Optional[UniversalPartialTorchModule] = None
        self.config: Optional[Any] = None
        self.dtype = torch.bfloat16
        self.max_seq_len = 4096
        self.use_static_cache = True
        self.sessions: Dict[str, _TorchSession] = {}
        self.start_layer = 0
        self.end_layer = 0
        self.num_layers = 0
        self.hidden_size = 0
        self.loaded_bytes = 0

    def info(self) -> dict[str, Any]:
        return {
            "backend": "torch",
            "device": self.device_label,
            "vram_mb": self.vram_mb,
            "bandwidth_gbps": self.bandwidth_gbps,
            "wire_dtypes": ["bf16", "mxfp8", "fp16"],
            "loaded": self.model is not None,
            "start_layer": self.start_layer,
            "end_layer": self.end_layer,
            "num_layers": self.num_layers,
            "hidden_size": self.model.wire_hidden_size if self.model is not None else self.hidden_size,
            "needs_ple_ids": bool(self.model.needs_ple_ids) if self.model is not None else False,
            "active_mb": round(self.loaded_bytes / (1024 * 1024), 2),
        }

    def open(self, model_dir: str, start_layer: int, end_layer: int, max_seq_len: int = 4096) -> dict[str, Any]:
        model_path = Path(model_dir)
        raw_cfg = AutoConfig.from_pretrained(str(model_path), local_files_only=True)
        # Unwrap VLM configs (e.g., Gemma 3 4B/12B/27B) to their text backbone config.
        config = getattr(raw_cfg, "text_config", None) or raw_cfg
        config._attn_implementation = "sdpa"
        dtype = resolve_dtype(config, self.device, "auto")
        if start_layer < 0 or end_layer > config.num_hidden_layers or start_layer >= end_layer:
            raise ValueError(f"Invalid layer range [{start_layer}, {end_layer}) for {config.num_hidden_layers} layers")

        mod = UniversalPartialTorchModule(config, start_layer, end_layer, self.device)
        loaded_bytes = mod.load_partial_weights(model_path, self.device, dtype)
        mod.eval()

        # DeepSeek-V2/V3 MLA and Qwen4/Qwen3.5 hybrid linear/indexed attention use HF's DynamicCache(config=stage_config).
        model_type = getattr(config, "model_type", "")
        self.use_static_cache = (
            not bool(getattr(config, "kv_lora_rank", None))
            and not mod.has_linear_attention
            and not mod.has_indexed_attention
            and model_type not in ("deepseek_v2", "deepseek_v3")
        )
        self.model = mod
        self.config = config
        self.dtype = dtype
        self.max_seq_len = min(int(max_seq_len), int(getattr(config, "max_position_embeddings", 4096)))
        # Pre-allocate position index buffer on device so decode steps never launch torch.arange!
        self._pos_table = torch.arange(0, self.max_seq_len, device=self.device, dtype=torch.long)
        self.sessions.clear()
        self.start_layer = start_layer
        self.end_layer = end_layer
        self.num_layers = int(config.num_hidden_layers)
        self.hidden_size = mod.wire_hidden_size
        self.loaded_bytes = loaded_bytes
        return self.info()

    def _get_session(self, session_id: str) -> _TorchSession:
        sess = self.sessions.get(session_id)
        if sess is None:
            assert self.config is not None and self.model is not None
            if self.use_static_cache:
                head_dim = getattr(self.config, "head_dim", None) or (self.config.hidden_size // self.config.num_attention_heads)
                num_kv_heads = getattr(self.config, "num_key_value_heads", self.config.num_attention_heads)
                cache: Any = StaticStageKVCache(
                    num_layers=self.end_layer - self.start_layer,
                    num_kv_heads=num_kv_heads,
                    max_seq_len=self.max_seq_len,
                    head_dim=head_dim,
                    device=self.device,
                    dtype=self.dtype,
                )
            else:
                try:
                    cache = DynamicCache(config=self.model.stage_config)
                except TypeError:
                    cache = DynamicCache()
            sess = _TorchSession(cache=cache, seq_len=0)
            self.sessions[session_id] = sess
        return sess

    def truncate(self, session_id: str, new_len: int) -> dict[str, Any]:
        sess = self.sessions.get(session_id)
        if not sess:
            return {"session_id": session_id, "seq_len": 0}
        if isinstance(sess.cache, StaticStageKVCache):
            sess.cache.truncate(new_len)
        else:
            sess.cache = _crop_dynamic_cache(sess.cache, sess.seq_len, new_len)
        sess.seq_len = new_len
        return {"session_id": session_id, "seq_len": sess.seq_len}

    def close(self, session_id: str) -> dict[str, Any]:
        self.sessions.pop(session_id, None)
        return {"session_id": session_id, "closed": True}

    @torch.inference_mode()
    def forward(self, meta: dict[str, Any], payload: bytes) -> Tuple[dict[str, Any], bytes]:
        if self.model is None or self.config is None:
            raise RuntimeError("Stage model is not open")
        session_id = str(meta["session_id"])
        sess = self._get_session(session_id)

        truncate_to = meta.get("truncate_to")
        if truncate_to is not None:
            self.truncate(session_id, int(truncate_to))

        base_pos = sess.seq_len
        token_ids_list = meta.get("token_ids")
        ple_input_ids: Optional[torch.Tensor] = (
            torch.tensor([token_ids_list], dtype=torch.long, device=self.device)
            if token_ids_list is not None
            else None
        )
        if self.model.is_first:
            if token_ids_list is None:
                raise ValueError("First stage forward requires meta.token_ids")
            seq_len = len(token_ids_list)
            assert self.model.embed_tokens is not None and ple_input_ids is not None
            base_embeds = self.model.embed_tokens(ple_input_ids)
            hidden_states = base_embeds.repeat(1, 1, self.model.hc_count) if self.model.hc_count > 1 else base_embeds
        else:
            seq_len = int(meta["seq_len"])
            in_dtype = str(meta.get("wire_dtype", "bf16"))
            hidden_states = _decode_hidden_torch(payload, (1, seq_len, self.hidden_size), in_dtype, self.device, self.dtype)
            base_embeds = hidden_states[..., : int(self.config.hidden_size)] if self.model.hc_count > 1 else hidden_states

        end_pos = base_pos + seq_len
        if isinstance(sess.cache, StaticStageKVCache) and end_pos > sess.cache.max_seq_len:
            raise ValueError(f"Sequence length {end_pos} exceeds max_seq_len {sess.cache.max_seq_len}")
        cache_position = (
            self._pos_table[base_pos:end_pos]
            if end_pos <= self._pos_table.shape[0]
            else torch.arange(base_pos, end_pos, device=self.device, dtype=torch.long)
        )
        position_ids_2d = cache_position.unsqueeze(0)
        position_ids = position_ids_2d[None, ...].expand(3, 1, seq_len) if self.model.uses_mrope else position_ids_2d
        if isinstance(sess.cache, StaticStageKVCache):
            sess.cache.prepare_step(cache_position, end_pos)

        # Build causal, sliding-window, linear-attention, and Qwen4 indexed-attention masks.
        sw = getattr(self.config, "sliding_window", None)
        if seq_len == 1:
            causal_mask = None
            sliding_mask = None
            if sw and end_pos > sw:
                neg_inf = torch.finfo(self.dtype).min
                k_pos = self._pos_table[:end_pos][None, :] if end_pos <= self._pos_table.shape[0] else torch.arange(0, end_pos, device=self.device)[None, :]
                keep = (k_pos > (end_pos - 1 - sw)).unsqueeze(0).unsqueeze(0)
                sliding_mask = torch.where(keep, torch.zeros((), dtype=self.dtype, device=self.device), torch.full((), neg_inf, dtype=self.dtype, device=self.device))
        else:
            neg_inf = torch.finfo(self.dtype).min
            q_pos = cache_position[:, None]
            k_pos = (self._pos_table[:end_pos] if end_pos <= self._pos_table.shape[0] else torch.arange(0, end_pos, device=self.device))[None, :]
            keep_full = (k_pos <= q_pos).unsqueeze(0).unsqueeze(0)
            zero = torch.zeros((), dtype=self.dtype, device=self.device)
            ninf = torch.full((), neg_inf, dtype=self.dtype, device=self.device)
            causal_mask = torch.where(keep_full, zero, ninf)
            if sw:
                keep_slide = ((k_pos <= q_pos) & ((q_pos - k_pos) < sw)).unsqueeze(0).unsqueeze(0)
                sliding_mask = torch.where(keep_slide, zero, ninf)
            else:
                sliding_mask = causal_mask

        indexed_mask = causal_mask
        if self.model.has_indexed_attention and callable(self.model._create_compression_mask):
            indexed_mask = self.model._create_compression_mask(
                config=self.model.stage_config,
                inputs_embeds=base_embeds,
                attention_mask=None,
                cache=sess.cache,
            )
        causal_mask_mapping = {
            "full_attention": causal_mask,
            "sliding_attention": sliding_mask,
            "linear_attention": None,
            "indexed_attention": indexed_mask,
        }

        # Precompute RoPE embeddings using cached signature flag (zero inspect.signature per token!).
        pos_emb_by_type: dict[str, Any] = {}
        if self.model.rotary_emb is not None:
            if self.model.rotary_takes_layer_type:
                for lt in self.model.distinct_layer_types:
                    pos_emb_by_type[lt] = self.model.rotary_emb(base_embeds, position_ids, layer_type=lt)
            else:
                global_emb = self.model.rotary_emb(base_embeds, position_ids)
                local_emb = (
                    self.model.rotary_emb_local(base_embeds, position_ids)
                    if self.model.rotary_emb_local is not None
                    else global_emb
                )
                pos_emb_by_type["full_attention"] = global_emb
                pos_emb_by_type["sliding_attention"] = local_emb
                pos_emb_by_type["linear_attention"] = global_emb
                pos_emb_by_type["indexed_attention"] = global_emb

        for local_idx, layer in enumerate(self.model.layers):
            sig = self.model._layer_sig_info[local_idx]
            ltype = self.model.layer_types[local_idx]
            # Qwen4 layers expect `attention_mask=indexed_mask` + `conv_mask=None` even on linear_attention layers.
            attn_m = indexed_mask if sig["has_conv_mask"] else causal_mask_mapping.get(ltype, causal_mask)
            kwargs: dict[str, Any] = {"attention_mask": attn_m}
            if sig["has_conv_mask"]:
                kwargs["conv_mask"] = None
            if sig["has_ple_ids"] and ple_input_ids is not None:
                kwargs["ple_input_ids"] = ple_input_ids
            if sig["has_pos_emb"] and pos_emb_by_type:
                kwargs["position_embeddings"] = pos_emb_by_type.get(ltype) or next(iter(pos_emb_by_type.values()))
            if sig["has_pos_ids"]:
                kwargs["position_ids"] = position_ids
            if sig["has_use_cache"]:
                kwargs["use_cache"] = True
            if sig["has_cache"]:
                kwargs["cache"] = sess.cache
            elif sig["has_past_kv"]:
                kwargs["past_key_values"] = sess.cache
            if sig["has_cache_pos"]:
                kwargs["cache_position"] = cache_position
            layer_out = layer(hidden_states, **kwargs)
            hidden_states = layer_out[0] if isinstance(layer_out, tuple) else layer_out

        sess.seq_len = end_pos
        if isinstance(sess.cache, StaticStageKVCache):
            sess.cache.seq_len = end_pos

        if not self.model.is_last:
            out_dtype = str(meta.get("out_wire_dtype") or meta.get("wire_dtype") or ("mxfp8" if seq_len > 1 else "bf16"))
            out_bytes = _encode_hidden_torch(hidden_states, out_dtype)
            return (
                {
                    "session_id": session_id,
                    "seq_len": seq_len,
                    "hidden_size": self.hidden_size,
                    "wire_dtype": out_dtype,
                    "cache_len": sess.seq_len,
                },
                out_bytes,
            )

        assert self.model.lm_head is not None
        if self.model.hyper_connection_mixer is not None:
            hidden_states = self.model.hyper_connection_mixer(hidden_states)
        if self.model.norm is not None:
            hidden_states = self.model.norm(hidden_states)
        logits = self.model.lm_head(hidden_states)
        if self.model.final_logit_softcapping:
            cap = float(self.model.final_logit_softcapping)
            logits = torch.tanh(logits / cap) * cap

        temperature = float(meta.get("temperature", 0.0))
        top_p = float(meta.get("top_p", 1.0))
        seed = meta.get("seed")
        draft_ids = meta.get("draft_ids")

        if draft_ids is not None:
            if temperature <= 0.0:
                # On-GPU greedy argmax: transfers 4*k bytes instead of 608 KB*k full logits!
                pred_list = logits[0].argmax(dim=-1).tolist()
                accepted = []
                k = len(draft_ids)
                for i in range(min(k, len(pred_list))):
                    t_tok = int(pred_list[i])
                    if t_tok == int(draft_ids[i]):
                        accepted.append(t_tok)
                    else:
                        return (
                            {
                                "session_id": session_id,
                                "sampled": True,
                                "cache_len": sess.seq_len,
                                "accepted_count": len(accepted),
                                "tokens": accepted + [t_tok],
                            },
                            b"",
                        )
                tokens = list(accepted)
                if len(pred_list) > k:
                    tokens.append(int(pred_list[k]))
                return (
                    {
                        "session_id": session_id,
                        "sampled": True,
                        "cache_len": sess.seq_len,
                        "accepted_count": len(accepted),
                        "tokens": tokens,
                    },
                    b"",
                )
            logits_np = logits[0].detach().to(device="cpu", dtype=torch.float32).numpy()
            result = verify_speculative_logits(
                logits_np,
                draft_ids=draft_ids,
                temperature=temperature,
                top_p=top_p,
                seed=seed,
                base_position=base_pos,
            )
            return (
                {
                    "session_id": session_id,
                    "sampled": True,
                    "cache_len": sess.seq_len,
                    **result,
                },
                b"",
            )

        if temperature <= 0.0:
            # On-GPU greedy argmax: transfers 4 bytes instead of 608 KB vocab logits!
            tok = int(logits[0, -1, :].argmax().item())
        else:
            last_logits = logits[0, -1, :].detach().to(device="cpu", dtype=torch.float32).numpy()
            tok = sample_token_from_logits(
                last_logits,
                temperature=temperature,
                top_p=top_p,
                seed=seed,
                position=base_pos + seq_len - 1,
            )
        return (
            {
                "session_id": session_id,
                "sampled": True,
                "tokens": [tok],
                "accepted_count": 0,
                "cache_len": sess.seq_len,
            },
            b"",
        )

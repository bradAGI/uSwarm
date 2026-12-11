"""Production PyTorch partial-layer stage runner for NVIDIA CUDA, AMD ROCm, Apple MPS, and CPU.

Targets both NVIDIA CUDA and AMD ROCm through PyTorch's unified `cuda` backend, plus MPS/CPU.
Loads ONLY `layers[start_layer:end_layer]` via `meta`-device instantiation + shard-selective
`safetensors.safe_open`, uses `StaticStageKVCache` for O(1) speculative `truncate()`, and
performs local shared-seed sampling on the final stage.
"""

from __future__ import annotations

import importlib
import inspect
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
from safetensors import safe_open
from torch import nn
from transformers import AutoConfig

from wire import (
    bf16_bytes_to_f32,
    decode_mxfp8_numpy,
    encode_mxfp8_numpy,
    f32_to_bf16_bytes,
    sample_token_from_logits,
    verify_speculative_logits,
)

# Model architectures whose HF decoder layers share the standard (hidden, attention_mask,
# position_embeddings, position_ids, past_key_values/cache) call signature.
_ARCH_SPECS = {
    "qwen3": ("transformers.models.qwen3.modeling_qwen3", "Qwen3DecoderLayer", "Qwen3RMSNorm", "Qwen3RotaryEmbedding"),
    "qwen2": ("transformers.models.qwen2.modeling_qwen2", "Qwen2DecoderLayer", "Qwen2RMSNorm", "Qwen2RotaryEmbedding"),
    "llama": ("transformers.models.llama.modeling_llama", "LlamaDecoderLayer", "LlamaRMSNorm", "LlamaRotaryEmbedding"),
    "mistral": ("transformers.models.mistral.modeling_mistral", "MistralDecoderLayer", "MistralRMSNorm", "MistralRotaryEmbedding"),
}


def _load_arch_classes(model_type: str):
    spec = _ARCH_SPECS.get(model_type)
    if not spec:
        raise ValueError(f"Unsupported PyTorch stage model_type={model_type!r}; supported={list(_ARCH_SPECS)}")
    mod_name, layer_name, norm_name, rope_name = spec
    mod = importlib.import_module(mod_name)
    return getattr(mod, layer_name), getattr(mod, norm_name), getattr(mod, rope_name)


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
    """Preallocated per-session KV cache with O(1) truncate() and zero allocation during decode."""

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
    cache: StaticStageKVCache


def _index_safetensors(model_dir: Path) -> Dict[str, Path]:
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.exists():
        data = json.loads(index_path.read_text())
        return {k: model_dir / v for k, v in data["weight_map"].items()}
    single = model_dir / "model.safetensors"
    if not single.exists():
        raise FileNotFoundError(f"No safetensors weights found in {model_dir}")
    with safe_open(str(single), framework="pt", device="cpu") as f:
        return {k: single for k in f.keys()}


class PartialTorchModule(nn.Module):
    def __init__(self, config: Any, start_layer: int, end_layer: int, device: torch.device) -> None:
        super().__init__()
        layer_cls, norm_cls, rope_cls = _load_arch_classes(config.model_type)
        self.config = config
        self.start_layer = start_layer
        self.end_layer = end_layer
        self.num_layers = config.num_hidden_layers
        self.is_first = start_layer == 0
        self.is_last = end_layer == self.num_layers
        all_types = getattr(config, "layer_types", None) or ["full_attention"] * self.num_layers
        self.layer_types = [all_types[i] for i in range(start_layer, end_layer)]
        self.has_sliding_layers = "sliding_attention" in self.layer_types

        with torch.device("meta"):
            self.embed_tokens = (
                nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)
                if self.is_first
                else None
            )
            layers = []
            for local_idx, global_idx in enumerate(range(start_layer, end_layer)):
                layer = layer_cls(config, global_idx)
                layer.self_attn.layer_idx = local_idx
                layers.append(layer)
            self.layers = nn.ModuleList(layers)
            self.norm = norm_cls(config.hidden_size, eps=config.rms_norm_eps) if self.is_last else None
            self.lm_head = (
                nn.Linear(config.hidden_size, config.vocab_size, bias=False) if self.is_last else None
            )
        self.rotary_emb = rope_cls(config=config).to(device=device)

    def _needed_weights(self, tensor_map: Dict[str, Path]) -> Dict[str, str]:
        mapping: Dict[str, str] = {}
        if self.is_first:
            mapping["embed_tokens.weight"] = "model.embed_tokens.weight"
        for local_idx, global_idx in enumerate(range(self.start_layer, self.end_layer)):
            src_prefix = f"model.layers.{global_idx}."
            dst_prefix = f"layers.{local_idx}."
            for k in tensor_map:
                if k.startswith(src_prefix):
                    mapping[dst_prefix + k[len(src_prefix) :]] = k
        if self.is_last:
            mapping["norm.weight"] = "model.norm.weight"
            if (
                self.is_first
                and getattr(self.config, "tie_word_embeddings", False)
                and "model.embed_tokens.weight" in tensor_map
            ):
                mapping["lm_head.weight"] = "model.embed_tokens.weight"
            elif "lm_head.weight" in tensor_map:
                mapping["lm_head.weight"] = "lm_head.weight"
            elif getattr(self.config, "tie_word_embeddings", False):
                mapping["lm_head.weight"] = "model.embed_tokens.weight"
            else:
                raise KeyError("lm_head.weight missing and tie_word_embeddings is False")
        return mapping

    def load_partial_weights(self, model_dir: Path, device: torch.device, dtype: torch.dtype) -> int:
        tensor_map = _index_safetensors(model_dir)
        key_map = self._needed_weights(tensor_map)
        by_shard: Dict[Path, list[Tuple[str, str]]] = {}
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
                    t = f.get_tensor(ckpt_key).to(device=device, dtype=dtype, non_blocking=False)
                    loaded_ckpt[ckpt_key] = t
                    state_dict[local_key] = t
                    loaded_bytes += t.numel() * t.element_size()

        self.load_state_dict(state_dict, strict=True, assign=True)
        if (
            self.is_first
            and self.is_last
            and getattr(self.config, "tie_word_embeddings", False)
            and self.lm_head is not None
            and self.embed_tokens is not None
            and key_map["lm_head.weight"] == "model.embed_tokens.weight"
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


class TorchStageBackend:
    backend_name = "torch"

    def __init__(self, device: str = "auto") -> None:
        self.device = resolve_device(device)
        self.device_label, self.vram_mb, self.bandwidth_gbps = _detect_torch_device_profile(self.device)
        self.model: Optional[PartialTorchModule] = None
        self.config: Optional[Any] = None
        self.dtype = torch.bfloat16
        self.max_seq_len = 4096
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
            "hidden_size": self.hidden_size,
            "active_mb": round(self.loaded_bytes / (1024 * 1024), 2),
        }

    def open(self, model_dir: str, start_layer: int, end_layer: int, max_seq_len: int = 4096) -> dict[str, Any]:
        model_path = Path(model_dir)
        config = AutoConfig.from_pretrained(str(model_path), local_files_only=True)
        config._attn_implementation = "sdpa"
        dtype = resolve_dtype(config, self.device, "auto")
        if start_layer < 0 or end_layer > config.num_hidden_layers or start_layer >= end_layer:
            raise ValueError(f"Invalid layer range [{start_layer}, {end_layer}) for {config.num_hidden_layers} layers")

        mod = PartialTorchModule(config, start_layer, end_layer, self.device)
        loaded_bytes = mod.load_partial_weights(model_path, self.device, dtype)
        mod.eval()

        self.model = mod
        self.config = config
        self.dtype = dtype
        self.max_seq_len = min(int(max_seq_len), int(getattr(config, "max_position_embeddings", 4096)))
        self.sessions.clear()
        self.start_layer = start_layer
        self.end_layer = end_layer
        self.num_layers = config.num_hidden_layers
        self.hidden_size = config.hidden_size
        self.loaded_bytes = loaded_bytes
        return self.info()

    def _get_session(self, session_id: str) -> _TorchSession:
        sess = self.sessions.get(session_id)
        if sess is None:
            assert self.config is not None
            head_dim = getattr(self.config, "head_dim", self.config.hidden_size // self.config.num_attention_heads)
            num_kv_heads = getattr(self.config, "num_key_value_heads", self.config.num_attention_heads)
            cache = StaticStageKVCache(
                num_layers=self.end_layer - self.start_layer,
                num_kv_heads=num_kv_heads,
                max_seq_len=self.max_seq_len,
                head_dim=head_dim,
                device=self.device,
                dtype=self.dtype,
            )
            sess = _TorchSession(cache=cache)
            self.sessions[session_id] = sess
        return sess

    def truncate(self, session_id: str, new_len: int) -> dict[str, Any]:
        sess = self.sessions.get(session_id)
        if not sess:
            return {"session_id": session_id, "seq_len": 0}
        sess.cache.truncate(new_len)
        return {"session_id": session_id, "seq_len": sess.cache.seq_len}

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
            sess.cache.truncate(int(truncate_to))

        base_pos = sess.cache.seq_len
        if self.model.is_first:
            token_ids = meta.get("token_ids")
            if token_ids is None:
                raise ValueError("First stage forward requires meta.token_ids")
            seq_len = len(token_ids)
            ids_t = torch.tensor([token_ids], dtype=torch.long, device=self.device)
            hidden_states = self.model.embed_tokens(ids_t)
        else:
            seq_len = int(meta["seq_len"])
            in_dtype = str(meta.get("wire_dtype", "bf16"))
            hidden_states = _decode_hidden_torch(payload, (1, seq_len, self.hidden_size), in_dtype, self.device, self.dtype)

        end_pos = base_pos + seq_len
        if end_pos > sess.cache.max_seq_len:
            raise ValueError(f"Sequence length {end_pos} exceeds max_seq_len {sess.cache.max_seq_len}")
        cache_position = torch.arange(base_pos, end_pos, device=self.device, dtype=torch.long)
        position_ids = cache_position.unsqueeze(0)
        sess.cache.prepare_step(cache_position, end_pos)

        # Direct boolean causal mask works identically across transformers 4.x and 5.x with SDPA.
        if seq_len == 1:
            causal_mask = None
            sliding_mask = None
        else:
            q_pos = torch.arange(base_pos, end_pos, device=self.device)[:, None]
            k_pos = torch.arange(0, end_pos, device=self.device)[None, :]
            causal_mask = (k_pos <= q_pos).unsqueeze(0).unsqueeze(0)
            sw = getattr(self.config, "sliding_window", None)
            sliding_mask = ((k_pos <= q_pos) & (q_pos - k_pos < sw)).unsqueeze(0).unsqueeze(0) if sw else causal_mask
        causal_mask_mapping = {"full_attention": causal_mask, "sliding_attention": sliding_mask}

        position_embeddings = self.model.rotary_emb(hidden_states, position_ids)
        for local_idx, layer in enumerate(self.model.layers):
            fwd_params = inspect.signature(layer.forward).parameters
            kwargs: dict[str, Any] = {
                "attention_mask": causal_mask_mapping[self.model.layer_types[local_idx]],
                "position_embeddings": position_embeddings,
                "position_ids": position_ids,
                "use_cache": True,
            }
            if "cache" in fwd_params:
                kwargs["cache"] = sess.cache
            else:
                kwargs["past_key_values"] = sess.cache
            if "cache_position" in fwd_params:
                kwargs["cache_position"] = cache_position
            layer_out = layer(hidden_states, **kwargs)
            hidden_states = layer_out[0] if isinstance(layer_out, tuple) else layer_out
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
                    "cache_len": sess.cache.seq_len,
                },
                out_bytes,
            )

        assert self.model.norm is not None and self.model.lm_head is not None
        logits = self.model.lm_head(self.model.norm(hidden_states))
        temperature = float(meta.get("temperature", 0.0))
        top_p = float(meta.get("top_p", 1.0))
        seed = meta.get("seed")
        draft_ids = meta.get("draft_ids")

        if draft_ids is not None:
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
                    "cache_len": sess.cache.seq_len,
                    **result,
                },
                b"",
            )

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
                "cache_len": sess.cache.seq_len,
            },
            b"",
        )

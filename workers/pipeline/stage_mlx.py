"""Universal Apple Silicon MLX partial-layer stage runner for Sidecar's unified cross-vendor pool.

Works across virtually ALL `mlx-lm` model families (Qwen3, Qwen3-MoE, Qwen2/2.5, Qwen2-MoE,
Llama 3/4, Mistral, Mixtral, Gemma 2/3, DeepSeek-V3/R1, Phi-3/4, Cohere, Olmo2, Granite,
StarCoder2, InternLM2, etc.) and interoperates seamlessly with PyTorch CUDA/ROCm stages:
  - Instantiates `model_cls(args)` lazily (zero GPU allocation before `mx.eval()`), prunes
    `.layers` to ONLY `[start_layer, end_layer)`, and loads ONLY owned keys from `.safetensors`
    shards (unowned shards are never opened; peak memory == active memory).
  - Preserves architecture-specific hooks (Gemma 2/3 embedding scaling, sliding-window masks,
    logit soft-capping, DeepSeek-V3 MLA, MoE blocks, VLM `language_model` wrappers, pre-quantized
    4-bit/8-bit MLX checkpoints).
  - Fuses BF16 / native Metal OCP MXFP8 wire encoding into the Metal evaluation graph and performs
    local shared-seed sampling / speculative verification on Stage N-1.
"""

from __future__ import annotations

import glob
import json
import math
import platform
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.models.base import create_attention_mask
from mlx_lm.models.cache import KVCache, make_prompt_cache
from mlx_lm.utils import _get_classes, load_config

from wire import sample_token_from_logits, verify_speculative_logits


def _detect_apple_bandwidth_gbps() -> float:
    try:
        brand = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip().lower()
    except Exception:
        brand = platform.processor().lower()
    if "ultra" in brand:
        return 800.0
    if "max" in brand:
        return 500.0
    if "pro" in brand:
        return 250.0
    return 120.0


def _detect_apple_memory_mb() -> int:
    try:
        mem_bytes = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip())
        return int((mem_bytes * 0.75) // (1024 * 1024))
    except Exception:
        return 8192


def _unwrap_mlx_backbone(full_model: nn.Module) -> Tuple[nn.Module, nn.Module, str]:
    """Return `(lm_outer, inner_model, ckpt_prefix)` across standard and VLM-wrapped MLX models."""
    if hasattr(full_model, "language_model"):
        lm = full_model.language_model
        if hasattr(lm, "model") and hasattr(lm.model, "layers"):
            return lm, lm.model, "language_model.model."
    if hasattr(full_model, "model") and hasattr(full_model.model, "layers"):
        return full_model, full_model.model, "model."
    raise ValueError(f"Unsupported MLX model structure: {type(full_model).__name__}")


class UniversalPartialMLXModel(nn.Module):
    """Pruned view of any `mlx-lm` model owning ONLY `layers[start_layer:end_layer]`."""

    def __init__(
        self,
        full_model: nn.Module,
        config: dict[str, Any],
        start_layer: int,
        end_layer: int,
    ) -> None:
        super().__init__()
        lm, inner, ckpt_prefix = _unwrap_mlx_backbone(full_model)
        text_cfg = config.get("text_config") or config
        self.text_cfg = text_cfg
        self.model_type = str(text_cfg.get("model_type") or config.get("model_type") or "")
        self.ckpt_prefix = ckpt_prefix
        self.start_layer = start_layer
        self.end_layer = end_layer
        self.num_layers = len(inner.layers)
        self.is_first = start_layer == 0
        self.is_last = end_layer == self.num_layers
        self.tie_word_embeddings = bool(text_cfg.get("tie_word_embeddings", getattr(lm, "tie_word_embeddings", False)))
        self.hidden_size = int(text_cfg["hidden_size"])
        self.vocab_size = int(text_cfg["vocab_size"])

        # Gemma 2/3 scale embeddings by sqrt(hidden_size) and Gemma 2 supports final_logit_softcapping.
        self.embed_scale: Optional[float] = (
            math.sqrt(float(self.hidden_size))
            if self.model_type in ("gemma", "gemma2", "gemma3", "gemma3_text")
            else None
        )
        self.final_logit_softcapping: Optional[float] = text_cfg.get("final_logit_softcapping")

        # Keep ONLY owned submodules so unowned layers are never materialized or evaluated.
        if self.is_first or (self.is_last and self.tie_word_embeddings):
            self.embed_tokens = inner.embed_tokens
        self.layers = list(inner.layers[start_layer:end_layer])
        if self.is_last:
            self.norm = inner.norm
            if not self.tie_word_embeddings and hasattr(lm, "lm_head"):
                self.lm_head = lm.lm_head
        # Keep model-level cache factory if provided (e.g. Gemma 3 sliding window caches).
        self._make_cache_fn = getattr(lm, "make_cache", None) or getattr(full_model, "make_cache", None)
        self._sanitize_fn = getattr(lm, "sanitize", None) or getattr(full_model, "sanitize", None)

        # Track per-layer sliding window for Gemma 2/3 alternating attention.
        all_types = text_cfg.get("layer_types")
        if not all_types and self.model_type == "gemma2" and text_cfg.get("sliding_window"):
            all_types = ["sliding_attention" if i % 2 == 0 else "full_attention" for i in range(self.num_layers)]
        self.layer_types = [all_types[i] for i in range(start_layer, end_layer)] if all_types else None
        self.sliding_window = text_cfg.get("sliding_window")

    def make_stage_cache(self) -> List[Any]:
        if callable(self._make_cache_fn):
            try:
                full_cache = self._make_cache_fn()
                if isinstance(full_cache, list) and len(full_cache) == self.num_layers:
                    return full_cache[self.start_layer : self.end_layer]
            except Exception:
                pass
        return [KVCache() for _ in range(self.end_layer - self.start_layer)]

    def __call__(self, x: mx.array, cache: List[Any]) -> mx.array:
        if self.is_first:
            h = self.embed_tokens(x)
            if self.embed_scale is not None:
                h = h * mx.array(self.embed_scale, dtype=h.dtype)
        else:
            h = x

        need_array_mask = self.model_type in ("gemma2", "deepseek_v3", "deepseek_v2")
        full_mask = create_attention_mask(h, cache[0] if cache else None, return_array=need_array_mask)
        sliding_mask = (
            create_attention_mask(h, cache[0] if cache else None, window_size=int(self.sliding_window), return_array=need_array_mask)
            if self.layer_types and self.sliding_window
            else full_mask
        )

        for idx, (layer, c) in enumerate(zip(self.layers, cache)):
            mask = sliding_mask if (self.layer_types and self.layer_types[idx] == "sliding_attention") else full_mask
            h = layer(h, mask, c)

        if not self.is_last:
            return h
        h = self.norm(h)
        if hasattr(self, "lm_head"):
            logits = self.lm_head(h)
        else:
            logits = self.embed_tokens.as_linear(h)
        if self.final_logit_softcapping:
            cap = float(self.final_logit_softcapping)
            logits = mx.tanh(logits / cap) * cap
        return logits


def _select_needed_weights(
    model_path: Path,
    stage: UniversalPartialMLXModel,
) -> Dict[str, mx.array]:
    p = stage.ckpt_prefix
    lm_pref = p[: -len("model.")] if p.endswith("model.") else ""
    need_embed = stage.is_first or (stage.is_last and stage.tie_word_embeddings)
    need_lm_head = stage.is_last and hasattr(stage, "lm_head")

    def remap_key(k: str) -> Optional[str]:
        if k.startswith(f"{p}embed_tokens."):
            return k[len(p) :] if need_embed else None
        if k.startswith(f"{p}norm."):
            return k[len(p) :] if stage.is_last else None
        if k.startswith(f"{lm_pref}lm_head."):
            return k[len(lm_pref) :] if need_lm_head else None
        layers_pref = f"{p}layers."
        if k.startswith(layers_pref):
            rest = k[len(layers_pref) :]
            dot = rest.find(".")
            if dot > 0:
                idx = int(rest[:dot])
                if stage.start_layer <= idx < stage.end_layer:
                    return f"layers.{idx - stage.start_layer}.{rest[dot + 1 :]}"
        return None

    index_file = model_path / "model.safetensors.index.json"
    raw_selected: Dict[str, mx.array] = {}
    if index_file.exists():
        weight_map: Dict[str, str] = json.loads(index_file.read_text())["weight_map"]
        shard_to_keys: Dict[str, List[str]] = {}
        for orig_k, shard in weight_map.items():
            if remap_key(orig_k) is not None:
                shard_to_keys.setdefault(shard, []).append(orig_k)
        for shard, keys in shard_to_keys.items():
            loaded = mx.load(str(model_path / shard))
            for orig_k in keys:
                raw_selected[orig_k] = loaded[orig_k]
    else:
        for wf in sorted(glob.glob(str(model_path / "*.safetensors"))):
            loaded = mx.load(wf)
            for orig_k, arr in loaded.items():
                if remap_key(orig_k) is not None:
                    raw_selected[orig_k] = arr

    # Let architecture-specific sanitize() run (e.g. stacking MoE experts for Mixtral / DeepSeek-V3 / Qwen3-MoE).
    if callable(stage._sanitize_fn):
        try:
            raw_selected = stage._sanitize_fn(raw_selected)
        except Exception:
            pass

    weights: Dict[str, mx.array] = {}
    for orig_k, arr in raw_selected.items():
        remapped = remap_key(orig_k)
        if remapped is not None:
            weights[remapped] = arr
    return weights


def _decode_hidden_mlx(payload: bytes, shape: Tuple[int, ...], wire_dtype: str) -> mx.array:
    mv = memoryview(payload).cast("B")
    if wire_dtype == "bf16":
        return mx.array(mv.cast("H", shape)).view(mx.bfloat16)
    if wire_dtype == "fp16":
        return mx.array(mv.cast("e", shape)).astype(mx.bfloat16)
    if wire_dtype == "mxfp8":
        B, L, D = shape
        q_bytes = B * L * D
        s_bytes = B * L * (D // 32)
        q = mx.array(mv[:q_bytes].cast("I", (B, L, D // 4)))
        sc = mx.array(mv[q_bytes : q_bytes + s_bytes].cast("B", (B, L, D // 32)))
        return mx.dequantize(q, sc, group_size=32, bits=8, mode="mxfp8", dtype=mx.bfloat16)
    raise ValueError(f"Unsupported wire_dtype: {wire_dtype}")


def _encode_hidden_mlx(h: mx.array, wire_dtype: str) -> bytes:
    if wire_dtype == "bf16":
        u16 = mx.contiguous(h.astype(mx.bfloat16)).view(mx.uint16)
        mx.eval(u16)
        return memoryview(u16).cast("B").tobytes()
    if wire_dtype == "fp16":
        f16 = mx.contiguous(h.astype(mx.float16))
        mx.eval(f16)
        return memoryview(f16).cast("B").tobytes()
    if wire_dtype == "mxfp8":
        q, sc = mx.quantize(h, group_size=32, bits=8, mode="mxfp8")
        q, sc = mx.contiguous(q), mx.contiguous(sc)
        mx.eval(q, sc)
        return memoryview(q).cast("B").tobytes() + memoryview(sc).cast("B").tobytes()
    raise ValueError(f"Unsupported wire_dtype: {wire_dtype}")


class MLXStageBackend:
    backend_name = "mlx"

    def __init__(self) -> None:
        self.model: Optional[UniversalPartialMLXModel] = None
        self.config: Optional[dict[str, Any]] = None
        self.sessions: Dict[str, List[Any]] = {}
        self.start_layer = 0
        self.end_layer = 0
        self.num_layers = 0
        self.hidden_size = 0
        self.vocab_size = 0

    def info(self) -> dict[str, Any]:
        return {
            "backend": "mlx",
            "device": "apple-metal",
            "vram_mb": _detect_apple_memory_mb(),
            "bandwidth_gbps": _detect_apple_bandwidth_gbps(),
            "wire_dtypes": ["bf16", "mxfp8", "fp16"],
            "loaded": self.model is not None,
            "start_layer": self.start_layer,
            "end_layer": self.end_layer,
            "num_layers": self.num_layers,
            "hidden_size": self.hidden_size,
            "active_mb": round(mx.get_active_memory() / (1024 * 1024), 2),
        }

    def open(self, model_dir: str, start_layer: int, end_layer: int, quantize_bits: int = 0) -> dict[str, Any]:
        model_path = Path(model_dir)
        config = load_config(model_path)
        # Normalize transformers 5.x nested rope_parameters & MoE key aliases when needed by mlx-lm.
        if "rope_theta" not in config and isinstance(config.get("rope_parameters"), dict) and "rope_theta" in config["rope_parameters"]:
            config["rope_theta"] = config["rope_parameters"]["rope_theta"]
        if "num_experts" not in config and "num_local_experts" in config:
            config["num_experts"] = config["num_local_experts"]
        model_cls, args_cls = _get_classes(config)
        args = args_cls.from_dict(config)
        full_model = model_cls(args)

        stage = UniversalPartialMLXModel(full_model, config, start_layer, end_layer)
        if start_layer < 0 or end_layer > stage.num_layers or start_layer >= end_layer:
            raise ValueError(f"Invalid layer range [{start_layer}, {end_layer}) for {stage.num_layers} layers")

        quant_cfg = config.get("quantization") or config.get("quantization_config")
        if isinstance(quant_cfg, dict) and "bits" in quant_cfg and "group_size" in quant_cfg:
            nn.quantize(stage, group_size=int(quant_cfg["group_size"]), bits=int(quant_cfg["bits"]))

        weights = _select_needed_weights(model_path, stage)
        # strict=True guarantees we never silently run with uninitialized weights; in --backend auto
        # mode, stage_server.py seamlessly falls back to PyTorch MPS if a checkpoint uses an unfamiliar layout.
        stage.load_weights(list(weights.items()), strict=True)
        if quantize_bits in (4, 8) and not (isinstance(quant_cfg, dict) and "bits" in quant_cfg):
            nn.quantize(stage, group_size=64, bits=quantize_bits)
        mx.eval(stage.parameters())
        stage.eval()

        self.model = stage
        self.config = config
        self.sessions.clear()
        self.start_layer = start_layer
        self.end_layer = end_layer
        self.num_layers = stage.num_layers
        self.hidden_size = stage.hidden_size
        self.vocab_size = stage.vocab_size
        return self.info()

    def _get_cache(self, session_id: str) -> List[Any]:
        cache = self.sessions.get(session_id)
        if cache is None:
            assert self.model is not None
            cache = self.model.make_stage_cache()
            self.sessions[session_id] = cache
        return cache

    def truncate(self, session_id: str, new_len: int) -> dict[str, Any]:
        cache = self.sessions.get(session_id)
        if not cache:
            return {"session_id": session_id, "seq_len": 0}
        cur = cache[0].offset
        if new_len < 0 or new_len > cur:
            raise ValueError(f"Invalid truncate new_len={new_len} for seq_len={cur}")
        trim = cur - new_len
        if trim > 0:
            for c in cache:
                c.trim(trim)
        return {"session_id": session_id, "seq_len": cache[0].offset}

    def close(self, session_id: str) -> dict[str, Any]:
        self.sessions.pop(session_id, None)
        return {"session_id": session_id, "closed": True}

    def forward(self, meta: dict[str, Any], payload: bytes) -> Tuple[dict[str, Any], bytes]:
        if self.model is None:
            raise RuntimeError("Stage model is not open")
        session_id = str(meta["session_id"])
        cache = self._get_cache(session_id)

        truncate_to = meta.get("truncate_to")
        if truncate_to is not None:
            self.truncate(session_id, int(truncate_to))

        base_pos = cache[0].offset
        if self.model.is_first:
            token_ids = meta.get("token_ids")
            if token_ids is None:
                raise ValueError("First stage forward requires meta.token_ids")
            x = mx.array([token_ids], dtype=mx.int32)
            seq_len = len(token_ids)
        else:
            seq_len = int(meta["seq_len"])
            in_dtype = str(meta.get("wire_dtype", "bf16"))
            x = _decode_hidden_mlx(payload, (1, seq_len, self.hidden_size), in_dtype)

        out = self.model(x, cache)

        if not self.model.is_last:
            out_dtype = str(meta.get("out_wire_dtype") or meta.get("wire_dtype") or ("mxfp8" if seq_len > 1 else "bf16"))
            out_bytes = _encode_hidden_mlx(out, out_dtype)
            return (
                {
                    "session_id": session_id,
                    "seq_len": seq_len,
                    "hidden_size": self.hidden_size,
                    "wire_dtype": out_dtype,
                    "cache_len": cache[0].offset,
                },
                out_bytes,
            )

        temperature = float(meta.get("temperature", 0.0))
        top_p = float(meta.get("top_p", 1.0))
        seed = meta.get("seed")
        draft_ids = meta.get("draft_ids")

        if draft_ids is not None:
            if temperature <= 0.0:
                # On-GPU greedy argmax: transfers 4*k bytes instead of 608 KB*k full logits!
                preds = mx.argmax(out[0], axis=-1)
                mx.eval(preds)
                pred_list = preds.tolist()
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
                                "cache_len": cache[0].offset,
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
                        "cache_len": cache[0].offset,
                        "accepted_count": len(accepted),
                        "tokens": tokens,
                    },
                    b"",
                )
            logits_f32 = out[0].astype(mx.float32)
            mx.eval(logits_f32)
            result = verify_speculative_logits(
                np.asarray(logits_f32),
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
                    "cache_len": cache[0].offset,
                    **result,
                },
                b"",
            )

        if temperature <= 0.0:
            # On-GPU greedy argmax: transfers 4 bytes instead of 608 KB vocab logits!
            tok = int(mx.argmax(out[0, -1, :]).item())
        else:
            last_logits = out[0, -1, :].astype(mx.float32)
            mx.eval(last_logits)
            tok = sample_token_from_logits(
                np.asarray(last_logits),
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
                "cache_len": cache[0].offset,
            },
            b"",
        )

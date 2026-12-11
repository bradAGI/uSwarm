"""Production Apple Silicon MLX partial-layer stage runner for Sidecar Pipeline Cluster.

Implements the 4-verb stage interface (`open`, `forward`, `truncate`, `close`) plus `info`:
  - Loads ONLY `layers[start_layer:end_layer]` lazily from safetensors shards (zero RAM wasted on
    unowned layers; peak memory == active memory).
  - Supports raw BF16 (`uint16` view) and native Metal OCP MXFP8 (`group_size=32`) wire activations,
    fused into the Metal evaluation graph.
  - Performs local sampling & shared-seed speculative verification on the final stage so full
    vocabulary logits never leave the node.
"""

from __future__ import annotations

import glob
import inspect
import json
import platform
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.models.base import create_attention_mask
from mlx_lm.models.cache import KVCache
from mlx_lm.utils import _get_classes, load_config

from wire import sample_token_from_logits, verify_speculative_logits


def _detect_apple_bandwidth_gbps() -> float:
    """Rough Apple Silicon memory-bandwidth estimate for proportional layer weighting."""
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
        # Apple Silicon typically allows ~75% unified memory for Metal GPU allocation.
        return int((mem_bytes * 0.75) // (1024 * 1024))
    except Exception:
        return 8192


class PartialCausalLM(nn.Module):
    """Owns ONLY `layers[start_layer:end_layer]` plus boundary embeddings/head."""

    def __init__(self, args: Any, block_cls: type, start_layer: int, end_layer: int):
        super().__init__()
        self.args = args
        self.start_layer = start_layer
        self.end_layer = end_layer
        self.num_layers = args.num_hidden_layers
        self.is_first = start_layer == 0
        self.is_last = end_layer == self.num_layers
        self.tie_word_embeddings = bool(getattr(args, "tie_word_embeddings", False))

        if self.is_first or (self.is_last and self.tie_word_embeddings):
            self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = [block_cls(args) for _ in range(end_layer - start_layer)]
        if self.is_last:
            self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
            if not self.tie_word_embeddings:
                self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)

    def __call__(self, x: mx.array, cache: List[KVCache]) -> mx.array:
        h = self.embed_tokens(x) if self.is_first else x
        mask = create_attention_mask(h, cache[0] if cache else None)
        for layer, c in zip(self.layers, cache):
            h = layer(h, mask, c)
        if not self.is_last:
            return h
        h = self.norm(h)
        if self.tie_word_embeddings:
            return self.embed_tokens.as_linear(h)
        return self.lm_head(h)


def _select_needed_weights(
    model_path: Path,
    start_layer: int,
    end_layer: int,
    num_layers: int,
    tie_word_embeddings: bool,
) -> Dict[str, mx.array]:
    is_first = start_layer == 0
    is_last = end_layer == num_layers
    need_embed = is_first or (is_last and tie_word_embeddings)
    need_lm_head = is_last and not tie_word_embeddings

    def remap_key(k: str) -> Optional[str]:
        if k.startswith("model.embed_tokens."):
            return k[len("model.") :] if need_embed else None
        if k.startswith("model.norm."):
            return k[len("model.") :] if is_last else None
        if k.startswith("lm_head."):
            return k if need_lm_head else None
        if k.startswith("model.layers."):
            rest = k[len("model.layers.") :]
            dot = rest.find(".")
            if dot > 0:
                idx = int(rest[:dot])
                if start_layer <= idx < end_layer:
                    return f"layers.{idx - start_layer}.{rest[dot + 1 :]}"
        return None

    index_file = model_path / "model.safetensors.index.json"
    weights: Dict[str, mx.array] = {}
    if index_file.exists():
        weight_map: Dict[str, str] = json.loads(index_file.read_text())["weight_map"]
        shard_to_keys: Dict[str, List[Tuple[str, str]]] = {}
        for orig_k, shard in weight_map.items():
            remapped = remap_key(orig_k)
            if remapped is not None:
                shard_to_keys.setdefault(shard, []).append((orig_k, remapped))
        for shard, pairs in shard_to_keys.items():
            loaded = mx.load(str(model_path / shard))
            for orig_k, remapped in pairs:
                weights[remapped] = loaded[orig_k]
    else:
        for wf in sorted(glob.glob(str(model_path / "*.safetensors"))):
            loaded = mx.load(wf)
            for orig_k, arr in loaded.items():
                remapped = remap_key(orig_k)
                if remapped is not None:
                    weights[remapped] = arr
    return weights


def _find_block_class(model_cls: type) -> type:
    mod = inspect.getmodule(model_cls)
    for name in ("TransformerBlock", "DecoderLayer"):
        if hasattr(mod, name):
            return getattr(mod, name)
    raise RuntimeError(f"Could not locate transformer block class in {mod}")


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
    # Fuse wire conversion with the Metal evaluation so we never pay a second command-buffer dispatch.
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
        self.model: Optional[PartialCausalLM] = None
        self.config: Optional[dict[str, Any]] = None
        self.sessions: Dict[str, List[KVCache]] = {}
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
        model_cls, args_cls = _get_classes(config)
        args = args_cls.from_dict(config)
        block_cls = _find_block_class(model_cls)

        if start_layer < 0 or end_layer > args.num_hidden_layers or start_layer >= end_layer:
            raise ValueError(f"Invalid layer range [{start_layer}, {end_layer}) for {args.num_hidden_layers} layers")

        stage = PartialCausalLM(args, block_cls, start_layer, end_layer)
        # Handle pre-quantized MLX safetensors checkpoints automatically.
        quant_cfg = config.get("quantization") or config.get("quantization_config")
        if isinstance(quant_cfg, dict) and "bits" in quant_cfg and "group_size" in quant_cfg:
            nn.quantize(stage, group_size=int(quant_cfg["group_size"]), bits=int(quant_cfg["bits"]))

        weights = _select_needed_weights(
            model_path, start_layer, end_layer, args.num_hidden_layers, stage.tie_word_embeddings
        )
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
        self.num_layers = args.num_hidden_layers
        self.hidden_size = args.hidden_size
        self.vocab_size = args.vocab_size
        return self.info()

    def _get_cache(self, session_id: str) -> List[KVCache]:
        cache = self.sessions.get(session_id)
        if cache is None:
            cache = [KVCache() for _ in range(self.end_layer - self.start_layer)]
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

        # Piggybacked truncation: zero extra network round-trips after speculative rejections.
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

        # Final stage: sample locally (never ship full 304 KB/tok logits across WAN!).
        temperature = float(meta.get("temperature", 0.0))
        top_p = float(meta.get("top_p", 1.0))
        seed = meta.get("seed")
        draft_ids = meta.get("draft_ids")

        if draft_ids is not None:
            # Verify k speculative draft tokens in one pass using shared-seed coupled sampling.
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

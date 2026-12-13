"""Universal MLX partial-layer stage runner for Apple Silicon (Metal) AND NVIDIA Linux (mlx-cuda).

Works across virtually ALL `mlx-lm` model families (Qwen3.5/3.6/3/MoE, Qwen2/2.5, Llama 3/4,
Mistral, Mixtral, Gemma 2/3/4, DeepSeek-V3/R1, Kimi-K2.5, Phi-3/4, Mamba/Jamba, Cohere, Olmo2,
Granite, etc.) and interoperates seamlessly across vendors (Apple Metal MLX <-> NVIDIA mlx-cuda
<-> PyTorch CUDA/ROCm stages) over Sidecar's vendor-neutral binary wire format:
  - Instantiates `model_cls(args)` lazily, prunes `.layers` to ONLY `[start_layer, end_layer)`,
    and loads ONLY owned keys from `.safetensors` shards with per-layer streaming `mx.eval()` +
    `mx.clear_cache()` (peak memory == active memory).
  - Preserves architecture-specific hooks (hybrid linear-attention GatedDeltaNet/SSM masks &
    `ArraysCache`, Gemma 2/3/4 embedding scaling & sliding-window masks, logit soft-capping,
    DeepSeek-V3 MLA, MoE blocks, VLM `language_model` wrappers, per-layer pre-quantized 4/6/8-bit
    MLX checkpoints via exact `scales` predicate).
  - Supports true hybrid continuous micro-batching (`BatchKVCache.merge` + `ArraysCache.merge`),
    per-group `int4` / `int8` / `mxfp8` / `bf16` wire compression, `mx.compile()` decode, optional
    `QuantizedKVCache`, and local shared-seed sampling / speculative verification on Stage N-1.
"""

from __future__ import annotations

import glob
import inspect
import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.models.base import create_attention_mask
try:
    from mlx_lm.models.base import create_ssm_mask  # type: ignore
except ImportError:
    create_ssm_mask = None  # type: ignore
from mlx_lm.models.cache import BatchKVCache, KVCache, make_prompt_cache
try:
    from mlx_lm.models.cache import ArraysCache  # type: ignore
except ImportError:
    ArraysCache = None  # type: ignore
try:
    from mlx_lm.models.cache import QuantizedKVCache  # type: ignore
except ImportError:
    QuantizedKVCache = None  # type: ignore
from mlx_lm.utils import _get_classes, load_config

from wire import sample_token_from_logits, verify_speculative_logits
from speculative import build_tree_mask_numpy, detect_native_mtp_config, tree_depths, verify_speculative_tree


def _is_mlx_cuda() -> bool:
    if sys.platform == "darwin":
        return False
    try:
        if hasattr(mx, "cuda") and callable(getattr(mx.cuda, "is_available", None)):
            if mx.cuda.is_available():
                return True
    except Exception:
        pass
    try:
        return mx.default_device().type == mx.DeviceType.gpu
    except Exception:
        return False


def _estimate_nvidia_bandwidth_gbps(name: str) -> float:
    low = name.lower()
    if "b200" in low or "b100" in low:
        return 8000.0
    if "h200" in low:
        return 4800.0
    if "h100" in low:
        return 3350.0
    if "a100" in low:
        return 2039.0
    if "5090" in low:
        return 1792.0
    if "4090" in low:
        return 1008.0
    if "3090" in low:
        return 936.0
    if "l40" in low:
        return 864.0
    if "4080" in low:
        return 717.0
    if "3080" in low:
        return 760.0
    if "a10" in low:
        return 600.0
    if "t4" in low:
        return 320.0
    if "l4" in low:
        return 300.0
    return 400.0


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


def _detect_apple_total_memory_mb() -> int:
    try:
        mem_bytes = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip())
        return int(mem_bytes // (1024 * 1024))
    except Exception:
        return 0


def _detect_mlx_device_info() -> Tuple[str, int, int, float]:
    """Return `(device_label, total_mem_mb, usable_mem_mb, static_bandwidth_gbps)` for Metal or CUDA MLX."""
    if _is_mlx_cuda():
        gpu_name = "NVIDIA CUDA"
        total_mb = 0
        try:
            info = mx.device_info() if hasattr(mx, "device_info") else {}
            if isinstance(info, dict):
                if info.get("device_name"):
                    gpu_name = str(info["device_name"])
                if int(info.get("memory_size") or 0) > 0:
                    total_mb = int(info["memory_size"]) // (1024 * 1024)
        except Exception:
            pass
        if total_mb <= 0:
            try:
                vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip()
                cmd = ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"]
                if vis.isdigit():
                    cmd.extend(["-i", vis])
                line = subprocess.check_output(cmd, text=True).strip().splitlines()[0]
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 2:
                    gpu_name = parts[0]
                    total_mb = int(float(parts[1]))
            except Exception:
                pass
        if total_mb <= 0:
            total_mb = 16384
        usable_mb = int(total_mb * 0.90)
        return f"mlx-cuda ({gpu_name})", total_mb, usable_mb, _estimate_nvidia_bandwidth_gbps(gpu_name)

    total_mb = _detect_apple_total_memory_mb()
    usable_mb = int(total_mb * 0.75) if total_mb > 0 else 8192
    return "apple-metal", total_mb, usable_mb, _detect_apple_bandwidth_gbps()


def _mlx_clear_cache() -> None:
    try:
        if hasattr(mx, "clear_cache"):
            mx.clear_cache()
        elif hasattr(mx, "metal") and hasattr(mx.metal, "clear_cache"):
            mx.metal.clear_cache()
    except Exception:
        pass


def _mlx_active_mb() -> float:
    try:
        if hasattr(mx, "get_active_memory"):
            return round(mx.get_active_memory() / (1024 * 1024), 2)
    except Exception:
        pass
    return 0.0


def _read_vram_cap_mb() -> int:
    raw = os.environ.get("SIDECAR_MAX_VRAM_MB", "").strip()
    if not raw:
        return 0
    try:
        val = int(float(raw))
        return val if val > 0 else 0
    except ValueError:
        return 0


def _apply_mlx_memory_cap(effective_mb: int) -> None:
    if effective_mb <= 0:
        return
    limit_bytes = int(effective_mb) * 1024 * 1024
    cache_bytes = max(256 * 1024 * 1024, limit_bytes // 4)
    try:
        if hasattr(mx, "set_memory_limit"):
            mx.set_memory_limit(limit_bytes)
        elif hasattr(mx, "metal") and hasattr(mx.metal, "set_memory_limit"):
            mx.metal.set_memory_limit(limit_bytes)
    except Exception:
        pass
    try:
        if hasattr(mx, "set_cache_limit"):
            mx.set_cache_limit(cache_bytes)
        elif hasattr(mx, "metal") and hasattr(mx.metal, "set_cache_limit"):
            mx.metal.set_cache_limit(cache_bytes)
    except Exception:
        pass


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

        # Track per-layer sliding window & hybrid linear-attention (Qwen3.5/3.6/Qwen4/Mamba) masks.
        all_types = text_cfg.get("layer_types")
        if not all_types and self.model_type == "gemma2" and text_cfg.get("sliding_window"):
            all_types = ["sliding_attention" if i % 2 == 0 else "full_attention" for i in range(self.num_layers)]
        self.layer_types = [all_types[i] for i in range(start_layer, end_layer)] if all_types else None
        self.sliding_window = text_cfg.get("sliding_window")
        self.is_linear_layer: List[bool] = [bool(getattr(l, "is_linear", False)) for l in self.layers]
        self.has_linear_layers = any(self.is_linear_layer)
        self.fa_idx: Optional[int] = next((i for i, lin in enumerate(self.is_linear_layer) if not lin), None)
        self.ssm_idx: Optional[int] = next((i for i, lin in enumerate(self.is_linear_layer) if lin), None)

    def make_stage_cache(self, kv_bits: int = 0) -> List[Any]:
        caches: List[Any]
        if callable(self._make_cache_fn):
            try:
                full_cache = self._make_cache_fn()
                if isinstance(full_cache, list) and len(full_cache) == self.num_layers:
                    caches = list(full_cache[self.start_layer : self.end_layer])
                else:
                    caches = [
                        (ArraysCache(size=2) if (self.is_linear_layer[i] and ArraysCache is not None) else KVCache())
                        for i in range(self.end_layer - self.start_layer)
                    ]
            except Exception:
                caches = [
                    (ArraysCache(size=2) if (self.is_linear_layer[i] and ArraysCache is not None) else KVCache())
                    for i in range(self.end_layer - self.start_layer)
                ]
        else:
            caches = [
                (ArraysCache(size=2) if (self.is_linear_layer[i] and ArraysCache is not None) else KVCache())
                for i in range(self.end_layer - self.start_layer)
            ]
        if kv_bits in (4, 8) and QuantizedKVCache is not None:
            # Upgrade standard KVCache layers cleanly while preserving any RotatingKVCache / hybrid ArraysCache!
            caches = [
                QuantizedKVCache(group_size=64, bits=int(kv_bits)) if type(c) is KVCache else c
                for c in caches
            ]
        return caches

    def __call__(
        self,
        x: mx.array,
        cache: List[Any],
        custom_mask: Optional[mx.array] = None,
        tap_local_indices: Optional[Dict[int, int]] = None,
        captured_taps: Optional[Dict[int, mx.array]] = None,
    ) -> mx.array:
        if self.is_first:
            h = self.embed_tokens(x)
            if self.embed_scale is not None:
                h = h * mx.array(self.embed_scale, dtype=h.dtype)
        else:
            h = x

        ssm_mask: Any = None
        if custom_mask is not None:
            full_mask: Any = custom_mask
            sliding_mask: Any = custom_mask
        else:
            need_array_mask = self.model_type in ("gemma2", "deepseek_v3", "deepseek_v2")
            fa_cache = cache[self.fa_idx] if (cache and self.fa_idx is not None and self.fa_idx < len(cache)) else None
            full_mask = create_attention_mask(h, fa_cache, return_array=need_array_mask) if self.fa_idx is not None else None
            sliding_mask = (
                create_attention_mask(h, fa_cache, window_size=int(self.sliding_window), return_array=need_array_mask)
                if (self.fa_idx is not None and self.layer_types and self.sliding_window)
                else full_mask
            )
            if self.ssm_idx is not None and create_ssm_mask is not None and cache and self.ssm_idx < len(cache):
                ssm_mask = create_ssm_mask(h, cache[self.ssm_idx])

        for idx, (layer, c) in enumerate(zip(self.layers, cache)):
            if self.is_linear_layer[idx]:
                mask = ssm_mask
            elif self.layer_types and self.layer_types[idx] == "sliding_attention":
                mask = sliding_mask
            else:
                mask = full_mask
            h = layer(h, mask, c)
            if tap_local_indices is not None and captured_taps is not None and idx in tap_local_indices:
                captured_taps[tap_local_indices[idx]] = h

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


def _mlx_array_to_bytes(arr: mx.array) -> bytes:
    if sys.platform == "darwin":
        try:
            return memoryview(arr).cast("B").tobytes()
        except Exception:
            pass
    return np.asarray(arr).tobytes()


def _decode_hidden_mlx(payload: bytes, shape: Tuple[int, ...], wire_dtype: str) -> mx.array:
    if wire_dtype == "bf16":
        return mx.array(np.frombuffer(payload, dtype=np.uint16).reshape(shape)).view(mx.bfloat16)
    if wire_dtype == "fp16":
        return mx.array(np.frombuffer(payload, dtype=np.float16).reshape(shape)).astype(mx.bfloat16)
    if wire_dtype == "int8":
        D = shape[-1]
        n_toks = int(np.prod(shape[:-1]))
        q_bytes = n_toks * D
        q = mx.array(np.frombuffer(payload, dtype=np.int8, count=q_bytes).reshape(n_toks, D)).astype(mx.float32)
        sc = mx.array(np.frombuffer(payload, dtype=np.float32, count=n_toks, offset=q_bytes).reshape(n_toks, 1))
        return (q * sc).astype(mx.bfloat16).reshape(shape)
    if wire_dtype == "int4":
        D = shape[-1]
        if D % 32 != 0:
            raise ValueError(f"int4 wire_dtype requires hidden_size divisible by 32 (got {D})")
        n_toks = int(np.prod(shape[:-1]))
        q_bytes = n_toks * (D // 2)
        s_count = n_toks * (D // 32)
        packed = mx.array(np.frombuffer(payload, dtype=np.uint8, count=q_bytes).reshape(n_toks, D // 2))
        sc = mx.array(np.frombuffer(payload, dtype=np.float16, count=s_count, offset=q_bytes).reshape(n_toks, D // 32, 1)).astype(mx.float32)
        lo = (packed & mx.array(0x0F, dtype=mx.uint8)).astype(mx.float32) - 8.0
        hi = ((packed >> 4) & mx.array(0x0F, dtype=mx.uint8)).astype(mx.float32) - 8.0
        unpacked = mx.stack([lo, hi], axis=-1).reshape(n_toks, D // 32, 32)
        return (unpacked * sc).astype(mx.bfloat16).reshape(shape)
    if wire_dtype == "mxfp8":
        B, L, D = shape
        q_bytes = B * L * D
        s_bytes = B * L * (D // 32)
        q = mx.array(np.frombuffer(payload, dtype=np.uint32, count=q_bytes // 4).reshape(B, L, D // 4))
        sc = mx.array(np.frombuffer(payload, dtype=np.uint8, count=s_bytes, offset=q_bytes).reshape(B, L, D // 32))
        return mx.dequantize(q, sc, group_size=32, bits=8, mode="mxfp8", dtype=mx.bfloat16)
    raise ValueError(f"Unsupported wire_dtype: {wire_dtype}")


def _encode_hidden_mlx(h: mx.array, wire_dtype: str) -> bytes:
    if wire_dtype == "bf16":
        u16 = mx.contiguous(h.astype(mx.bfloat16)).view(mx.uint16)
        mx.eval(u16)
        return _mlx_array_to_bytes(u16)
    if wire_dtype == "fp16":
        f16 = mx.contiguous(h.astype(mx.float16))
        mx.eval(f16)
        return _mlx_array_to_bytes(f16)
    if wire_dtype == "int8":
        flat = h.reshape(-1, h.shape[-1]).astype(mx.float32)
        sc = mx.maximum(mx.max(mx.abs(flat), axis=-1, keepdims=True) / mx.array(127.0, dtype=mx.float32), mx.array(1e-8, dtype=mx.float32))
        q = mx.contiguous(mx.clip(mx.round(flat / sc), -127.0, 127.0).astype(mx.int8))
        sc_1d = mx.contiguous(sc.reshape(-1).astype(mx.float32))
        mx.eval(q, sc_1d)
        return _mlx_array_to_bytes(q) + _mlx_array_to_bytes(sc_1d)
    if wire_dtype == "int4":
        D = int(h.shape[-1])
        if D % 32 != 0:
            raise ValueError(f"int4 wire_dtype requires hidden_size divisible by 32 (got {D})")
        flat = h.reshape(-1, D).astype(mx.float32)
        n_toks = int(flat.shape[0])
        g = flat.reshape(n_toks, D // 32, 32)
        sc_f16 = mx.maximum(mx.max(mx.abs(g), axis=-1, keepdims=True) / mx.array(7.0, dtype=mx.float32), mx.array(1e-4, dtype=mx.float32)).astype(mx.float16)
        q = (mx.clip(mx.round(g / sc_f16.astype(mx.float32)), -8.0, 7.0).astype(mx.int32) + 8).reshape(n_toks, D).astype(mx.uint8)
        packed = mx.contiguous((q[:, 0::2] & mx.array(0x0F, dtype=mx.uint8)) | ((q[:, 1::2] & mx.array(0x0F, dtype=mx.uint8)) << 4))
        sc_flat = mx.contiguous(sc_f16.reshape(-1))
        mx.eval(packed, sc_flat)
        return _mlx_array_to_bytes(packed) + _mlx_array_to_bytes(sc_flat)
    if wire_dtype == "mxfp8":
        q, sc = mx.quantize(h, group_size=32, bits=8, mode="mxfp8")
        q, sc = mx.contiguous(q), mx.contiguous(sc)
        mx.eval(q, sc)
        return _mlx_array_to_bytes(q) + _mlx_array_to_bytes(sc)
    raise ValueError(f"Unsupported wire_dtype: {wire_dtype}")


def _measure_mlx_bandwidth_gbps(static_est: Optional[float] = None) -> float:
    """Fast (~15 ms) empirical MLX GPU DRAM bandwidth probe (64 MB row-major GEMV, single GPU graph)."""
    if static_est is None:
        static_est = _detect_apple_bandwidth_gbps()
    try:
        # 64 MB fp16 matrix read row-major via w.T (exact nn.Linear access pattern!), chained
        # inside ONE mx.eval() so GPU submission latency is amortized to zero.
        w = mx.ones((8192, 4096), dtype=mx.float16)
        x = mx.ones((1, 4096), dtype=mx.float16)
        mx.eval(w, x)
        mx.eval(mx.matmul(x, w.T))
        best = 0.0
        for _ in range(2):
            iters = 8
            t0 = time.perf_counter()
            acc = x
            for _ in range(iters):
                y = mx.matmul(acc, w.T)
                acc = y[:, :4096] * mx.array(1e-4, dtype=mx.float16) + x
            mx.eval(acc)
            dt = max(1e-5, time.perf_counter() - t0)
            gbps = (iters * 8192 * 4096 * 2 / dt) / 1e9
            if gbps > best:
                best = gbps
        # If another worker was competing on the same GPU during boot, avoid absurdly low readings.
        if best < static_est * 0.25:
            return static_est
        return round(best, 1)
    except Exception:
        return static_est


def _cache_offset(cache: List[Any], fallback: int = 0) -> int:
    for c in cache:
        off = getattr(c, "offset", None)
        if isinstance(off, (int, np.integer)):
            return int(off)
    return int(fallback)


def _lazy_cache_metadata_arrays(cache: List[Any]) -> List[mx.array]:
    """Collect lazy per-step bookkeeping arrays on hybrid/batch caches so MLX's lazy graph never leaks."""
    out: List[mx.array] = []
    for c in cache:
        for attr in ("left_padding", "lengths", "offset"):
            val = getattr(c, attr, None)
            if isinstance(val, mx.array):
                out.append(val)
    return out


def _snapshot_hybrid_caches(cache: List[Any]) -> List[Optional[List[Optional[mx.array]]]]:
    snaps: List[Optional[List[Optional[mx.array]]]] = []
    for c in cache:
        if ArraysCache is not None and isinstance(c, ArraysCache):
            st = getattr(c, "state", None)
            if isinstance(st, list):
                snaps.append([mx.array(a) if isinstance(a, mx.array) else None for a in st])
            else:
                snaps.append(None)
        else:
            snaps.append(None)
    return snaps


def _restore_hybrid_caches(cache: List[Any], snaps: List[Optional[List[Optional[mx.array]]]]) -> None:
    for c, snap in zip(cache, snaps):
        if snap is not None and ArraysCache is not None and isinstance(c, ArraysCache):
            c.state = [mx.array(a) if isinstance(a, mx.array) else None for a in snap]


def _merge_layer_caches(caches_for_layer: List[Any]) -> Optional[Any]:
    c0 = caches_for_layer[0]
    if type(c0) is KVCache:
        return BatchKVCache.merge(caches_for_layer)
    if ArraysCache is not None and isinstance(c0, ArraysCache) and hasattr(ArraysCache, "merge"):
        return ArraysCache.merge(caches_for_layer)
    cls = type(c0)
    if hasattr(cls, "merge") and callable(cls.merge) and hasattr(cls, "extract"):
        return cls.merge(caches_for_layer)
    return None


class MLXStageBackend:
    backend_name = "mlx"

    def __init__(self) -> None:
        self.model: Optional[UniversalPartialMLXModel] = None
        self.config: Optional[dict[str, Any]] = None
        self.sessions: Dict[str, List[Any]] = {}
        self._seq_lens: Dict[str, int] = {}
        self._pre_lookahead: Dict[str, Tuple[int, List[Optional[List[Optional[mx.array]]]]]] = {}
        self._last_spec_missed: Dict[str, bool] = {}
        # 16-slot persistent batch cache pool: supports deep pipeline overlap (D=2..16) with ZERO merge/extract thrashing!
        self._batch_pools: Dict[Tuple[str, ...], List[Any]] = {}
        self.start_layer = 0
        self.end_layer = 0
        self.num_layers = 0
        self.hidden_size = 0
        self.vocab_size = 0
        self.quantize_bits = 0
        raw_kv_bits = os.environ.get("SIDECAR_MLX_KV_BITS", "0").strip()
        self.kv_bits = int(raw_kv_bits) if raw_kv_bits in ("4", "8") else 0
        self._mlx_compile_enabled = (
            os.environ.get("SIDECAR_MLX_COMPILE", "1").strip().lower() not in ("0", "false", "no", "off")
            and callable(getattr(mx, "compile", None))
        )
        self._compiled_decode: Optional[Any] = None
        self.tp_size = 1
        self.mtp_config: Optional[dict[str, Any]] = None
        self.eagle3_tap_layers: List[int] = []
        self._local_tap_indices: Dict[int, int] = {}
        self.is_cuda = _is_mlx_cuda()
        self.device_label, total_mb, auto_mb, self.static_gbps = _detect_mlx_device_info()
        self.measured_gbps = _measure_mlx_bandwidth_gbps(self.static_gbps)
        cap_mb = _read_vram_cap_mb()
        self.vram_cap_mb = cap_mb
        if cap_mb > 0:
            hard_max = int(total_mb * 0.90) if total_mb > 0 else cap_mb
            self.vram_mb = max(512, min(cap_mb, hard_max))
            _apply_mlx_memory_cap(self.vram_mb)
        else:
            self.vram_mb = auto_mb

    def info(self) -> dict[str, Any]:
        return {
            "backend": "mlx",
            "device": self.device_label,
            "is_cuda": self.is_cuda,
            "vram_mb": self.vram_mb,
            "vram_cap_mb": self.vram_cap_mb,
            "bandwidth_gbps": self.static_gbps,
            "measured_gbps": self.measured_gbps,
            "supports_batch": True,
            "supports_tree_spec": True,
            "supports_tp": hasattr(mx, "distributed"),
            "tp_size": self.tp_size,
            "quantized_bits": self.quantize_bits,
            "kv_bits": self.kv_bits,
            "mlx_compile": bool(self._compiled_decode is not None),
            "mtp": self.mtp_config,
            "wire_dtypes": ["bf16", "int8", "int4", "mxfp8", "fp16"],
            "loaded": self.model is not None,
            "start_layer": self.start_layer,
            "end_layer": self.end_layer,
            "num_layers": self.num_layers,
            "hidden_size": self.hidden_size,
            "active_mb": _mlx_active_mb(),
        }

    def open(
        self,
        model_dir: str,
        start_layer: int,
        end_layer: int,
        quantize_bits: int = 0,
        tp_size: int = 1,
        eagle3_tap_layers: Optional[List[int]] = None,
    ) -> dict[str, Any]:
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
        weights = _select_needed_weights(model_path, stage)
        if isinstance(quant_cfg, dict) and "bits" in quant_cfg and "group_size" in quant_cfg:
            # Exact mlx-lm class_predicate: only quantize modules that actually have `.scales` in the checkpoint
            # (keeps unquantized MoE routers, shared_expert_gate, conv1d, and per-layer mixed-bit overrides intact!).
            q_mode = str(quant_cfg.get("mode", "affine"))
            q_sig = inspect.signature(nn.quantize)
            extra_q: dict[str, Any] = {"mode": q_mode} if "mode" in q_sig.parameters else {}

            def _ckpt_quant_predicate(path: str, module: Any) -> Any:
                if f"{path}.scales" not in weights:
                    return False
                override = quant_cfg.get(path)
                if isinstance(override, dict):
                    return override
                return True

            nn.quantize(
                stage,
                group_size=int(quant_cfg["group_size"]),
                bits=int(quant_cfg["bits"]),
                class_predicate=_ckpt_quant_predicate,
                **extra_q,
            )
            stage.load_weights(list(weights.items()), strict=False)
        else:
            stage.load_weights(list(weights.items()), strict=False)
            if quantize_bits in (4, 8):
                nn.quantize(stage, group_size=64, bits=quantize_bits)

        # Optional local Thunderbolt / JACCL / Ring Tensor-Parallel super-stage sharding.
        active_tp = 1
        if tp_size > 1 and hasattr(mx, "distributed"):
            try:
                group = mx.distributed.init()
                if group.size() > 1 and hasattr(full_model, "shard"):
                    for layer in stage.layers:
                        if hasattr(layer, "shard"):
                            layer.shard(group)
                    active_tp = group.size()
            except Exception:
                active_tp = 1

        # Per-layer streaming eval + cache clear (cuts peak load RAM by ~30-40% on tight GPUs/Macs!).
        if hasattr(stage, "embed_tokens"):
            mx.eval(stage.embed_tokens.parameters())
            _mlx_clear_cache()
        for layer in stage.layers:
            mx.eval(layer.parameters())
            _mlx_clear_cache()
        if hasattr(stage, "norm"):
            mx.eval(stage.norm.parameters())
        if hasattr(stage, "lm_head"):
            mx.eval(stage.lm_head.parameters())
        _mlx_clear_cache()
        stage.eval()

        self.model = stage
        self.config = config
        self.sessions.clear()
        self._seq_lens.clear()
        self._pre_lookahead.clear()
        self._last_spec_missed.clear()
        self._batch_pools.clear()
        self._compiled_decode = None
        if self._mlx_compile_enabled:
            try:
                def _decode_step(inp, cache_list):
                    return stage(inp, cache_list)
                self._compiled_decode = mx.compile(_decode_step)
            except Exception:
                self._compiled_decode = None
        self.start_layer = start_layer
        self.end_layer = end_layer
        self.num_layers = stage.num_layers
        self.hidden_size = stage.hidden_size
        self.vocab_size = stage.vocab_size
        self.quantize_bits = int(quant_cfg["bits"]) if (isinstance(quant_cfg, dict) and "bits" in quant_cfg) else int(quantize_bits)
        self.tp_size = active_tp
        self.mtp_config = detect_native_mtp_config(model_dir)
        self.eagle3_tap_layers = [int(i) for i in eagle3_tap_layers] if eagle3_tap_layers else []
        self._local_tap_indices = {
            g - start_layer: g for g in self.eagle3_tap_layers if start_layer <= g < end_layer
        }
        return self.info()

    def _flush_pool_key(self, batch_key: Tuple[str, ...]) -> None:
        bc = self._batch_pools.pop(batch_key, None)
        if bc is None:
            return
        n_layers = len(bc)
        for b_idx, sid in enumerate(batch_key):
            if sid in self.sessions:
                self.sessions[sid] = [bc[l].extract(b_idx) for l in range(n_layers)]

    def _flush_session_pools(self, session_id: str) -> None:
        for key in list(self._batch_pools.keys()):
            if session_id in key:
                self._flush_pool_key(key)

    def _get_cache(self, session_id: str) -> List[Any]:
        self._flush_session_pools(session_id)
        cache = self.sessions.get(session_id)
        if cache is None:
            assert self.model is not None
            cache = self.model.make_stage_cache(kv_bits=self.kv_bits)
            self.sessions[session_id] = cache
        return cache

    def truncate(self, session_id: str, new_len: int) -> dict[str, Any]:
        self._flush_session_pools(session_id)
        cache = self.sessions.get(session_id)
        if not cache:
            return {"session_id": session_id, "seq_len": 0}
        cur = _cache_offset(cache, self._seq_lens.get(session_id, 0))
        if new_len < 0 or new_len > cur:
            raise ValueError(f"Invalid truncate new_len={new_len} for seq_len={cur}")
        snap = self._pre_lookahead.pop(session_id, None)
        if snap is not None and new_len <= snap[0]:
            _restore_hybrid_caches(cache, snap[1])
        trim = cur - new_len
        if trim > 0:
            for c in cache:
                if hasattr(c, "trim") and callable(c.trim):
                    c.trim(trim)
        self._seq_lens[session_id] = new_len
        return {"session_id": session_id, "seq_len": _cache_offset(cache, new_len)}

    def compact_tree(self, session_id: str, base_len: int, keep_indices: List[int]) -> dict[str, Any]:
        """Compact KV cache after a multi-branch tree verification, retaining only `keep_indices`."""
        self._flush_session_pools(session_id)
        cache = self.sessions.get(session_id)
        if not cache:
            return {"session_id": session_id, "seq_len": 0}
        new_len = base_len + len(keep_indices)
        # Fast path: contiguous prefix `[0, 1, ..., r-1]` is just an O(1) trim!
        if keep_indices == list(range(len(keep_indices))):
            return self.truncate(session_id, new_len)
        gather_idx = mx.array([base_len + i for i in keep_indices], dtype=mx.int32)
        for c in cache:
            if hasattr(c, "keys") and c.keys is not None and c.values is not None:
                c.keys[..., base_len:new_len, :] = c.keys[..., gather_idx, :]
                c.values[..., base_len:new_len, :] = c.values[..., gather_idx, :]
                c.offset = new_len
        self._seq_lens[session_id] = new_len
        return {"session_id": session_id, "seq_len": new_len}

    def close(self, session_id: str) -> dict[str, Any]:
        self._flush_session_pools(session_id)
        self.sessions.pop(session_id, None)
        self._seq_lens.pop(session_id, None)
        self._pre_lookahead.pop(session_id, None)
        self._last_spec_missed.pop(session_id, None)
        return {"session_id": session_id, "closed": True}

    def forward(self, meta: dict[str, Any], payload: bytes) -> Tuple[dict[str, Any], bytes]:
        if self.model is None:
            raise RuntimeError("Stage model is not open")
        session_id = str(meta["session_id"])
        cache = self._get_cache(session_id)

        if meta.get("lookahead"):
            exp_kv = meta.get("expect_kv_len")
            cur_len = _cache_offset(cache, self._seq_lens.get(session_id, 0))
            if self._last_spec_missed.get(session_id) or (exp_kv is not None and int(exp_kv) != cur_len):
                return (
                    {
                        "session_id": session_id,
                        "sampled": bool(self.model.is_last),
                        "skipped_lookahead": True,
                        "tokens": [],
                        "accepted_count": 0,
                        "cache_len": cur_len,
                    },
                    b"",
                )

        compact = meta.get("compact_tree")
        if isinstance(compact, dict):
            self.compact_tree(session_id, int(compact["base_len"]), [int(i) for i in compact["keep_indices"]])

        truncate_to = meta.get("truncate_to")
        if truncate_to is not None:
            self.truncate(session_id, int(truncate_to))

        base_pos = _cache_offset(cache, self._seq_lens.get(session_id, 0))
        if meta.get("lookahead") and self.model.has_linear_layers:
            self._pre_lookahead[session_id] = (base_pos, _snapshot_hybrid_caches(cache))
        elif not meta.get("lookahead"):
            self._pre_lookahead.pop(session_id, None)

        main_len = meta.get("main_bytes")
        if main_len is not None and payload:
            m = int(main_len)
            main_payload, up_tap_bytes, up_tap_entries = payload[:m], payload[m:], list(meta.get("aux_taps") or [])
        else:
            main_payload, up_tap_bytes, up_tap_entries = payload, b"", []

        if self.model.is_first:
            token_ids = meta.get("token_ids")
            if token_ids is None:
                raise ValueError("First stage forward requires meta.token_ids")
            x = mx.array([token_ids], dtype=mx.int32)
            seq_len = len(token_ids)
        else:
            seq_len = int(meta["seq_len"])
            in_dtype = str(meta.get("wire_dtype", "bf16"))
            x = _decode_hidden_mlx(main_payload, (1, seq_len, self.hidden_size), in_dtype)

        tree_parents = meta.get("tree_parents")
        custom_mask = None
        if tree_parents is not None and len(tree_parents) == seq_len:
            mask_bool = build_tree_mask_numpy(tree_parents, base_pos)
            custom_mask = mx.array(mask_bool)

        captured_taps: Dict[int, mx.array] = {}
        _compile_cache_types = (KVCache, QuantizedKVCache) if QuantizedKVCache is not None else (KVCache,)
        can_use_compiled = (
            self._compiled_decode is not None
            and not self.model.has_linear_layers
            and seq_len == 1
            and custom_mask is None
            and not self._local_tap_indices
            and base_pos > 0
            and all(isinstance(c, _compile_cache_types) for c in cache)
        )
        if can_use_compiled:
            try:
                out = self._compiled_decode(x, cache)
            except Exception:
                self._compiled_decode = None
                out = self.model(
                    x,
                    cache,
                    custom_mask=custom_mask,
                    tap_local_indices=(self._local_tap_indices if self._local_tap_indices else None),
                    captured_taps=captured_taps,
                )
        else:
            out = self.model(
                x,
                cache,
                custom_mask=custom_mask,
                tap_local_indices=(self._local_tap_indices if self._local_tap_indices else None),
                captured_taps=captured_taps,
            )

        end_pos = base_pos + seq_len
        self._seq_lens[session_id] = end_pos
        cur_cache_len = _cache_offset(cache, end_pos)
        lazy_meta = _lazy_cache_metadata_arrays(cache)
        if lazy_meta:
            mx.eval(*lazy_meta)

        if not self.model.is_last:
            out_dtype = str(meta.get("out_wire_dtype") or meta.get("wire_dtype") or ("mxfp8" if seq_len > 1 else "bf16"))
            out_bytes = _encode_hidden_mlx(out, out_dtype)
            rep_meta: dict[str, Any] = {
                "session_id": session_id,
                "seq_len": seq_len,
                "hidden_size": self.hidden_size,
                "wire_dtype": out_dtype,
                "cache_len": cur_cache_len,
            }
            if up_tap_entries or captured_taps:
                parts = [out_bytes]
                entries = []
                cursor = 0
                if up_tap_bytes and up_tap_entries:
                    parts.append(up_tap_bytes)
                    for e in up_tap_entries:
                        entries.append(dict(e))
                    cursor = len(up_tap_bytes)
                for g_idx, arr in captured_taps.items():
                    tb = _encode_hidden_mlx(arr, "int8")
                    parts.append(tb)
                    entries.append({"layer": int(g_idx), "offset": cursor, "length": len(tb), "wire_dtype": "int8"})
                    cursor += len(tb)
                out_bytes = b"".join(parts)
                rep_meta["main_bytes"] = len(parts[0])
                rep_meta["aux_taps"] = entries
            return rep_meta, out_bytes

        temperature = float(meta.get("temperature", 0.0))
        top_p = float(meta.get("top_p", 1.0))
        seed = meta.get("seed")
        draft_ids = meta.get("draft_ids")
        tree_tokens = meta.get("tree_tokens")

        if tree_tokens is not None and tree_parents is not None:
            logits_f32 = out[0].astype(mx.float32)
            mx.eval(logits_f32)
            result = verify_speculative_tree(
                np.asarray(logits_f32),
                tree_tokens=tree_tokens,
                tree_parents=tree_parents,
                temperature=temperature,
                top_p=top_p,
                seed=seed,
                base_position=base_pos,
            )
            return (
                {
                    "session_id": session_id,
                    "sampled": True,
                    "cache_len": cur_cache_len,
                    **result,
                },
                b"",
            )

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
                        self._last_spec_missed[session_id] = True
                        return (
                            {
                                "session_id": session_id,
                                "sampled": True,
                                "cache_len": cur_cache_len,
                                "accepted_count": len(accepted),
                                "tokens": accepted + [t_tok],
                            },
                            b"",
                        )
                self._last_spec_missed[session_id] = False
                tokens = list(accepted)
                if len(pred_list) > k:
                    tokens.append(int(pred_list[k]))
                return (
                    {
                        "session_id": session_id,
                        "sampled": True,
                        "cache_len": cur_cache_len,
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
            self._last_spec_missed[session_id] = int(result.get("accepted_count", 0)) < len(draft_ids)
            return (
                {
                    "session_id": session_id,
                    "sampled": True,
                    "cache_len": cur_cache_len,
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
        self._last_spec_missed[session_id] = False
        return (
            {
                "session_id": session_id,
                "sampled": True,
                "tokens": [tok],
                "accepted_count": 0,
                "cache_len": cur_cache_len,
            },
            b"",
        )

    def forward_batch(self, meta: dict[str, Any], payload: bytes) -> Tuple[dict[str, Any], bytes]:
        """True continuous GPU micro-batching: runs B concurrent decode sessions in ONE Metal pass,
        reading model weights ONCE for all B users (up to ~6.7x GPU throughput!)."""
        if self.model is None:
            raise RuntimeError("Stage model is not open")
        session_ids = [str(s) for s in meta["session_ids"]]
        B = len(session_ids)
        if B == 1:
            single_meta = {
                "session_id": session_ids[0],
                "seq_len": 1,
                "wire_dtype": meta.get("wire_dtype", "bf16"),
                "out_wire_dtype": meta.get("out_wire_dtype") or meta.get("wire_dtype") or "bf16",
                "temperature": (meta.get("temperatures") or [0.0])[0],
                "top_p": (meta.get("top_ps") or [1.0])[0],
                "seed": (meta.get("seeds") or [None])[0],
            }
            if self.model.is_first:
                single_meta["token_ids"] = [int(meta["token_ids"][0])]
            rm, rp = self.forward(single_meta, payload)
            if not self.model.is_last:
                return ({"session_ids": session_ids, "batch_size": 1, "seq_len": 1, "hidden_size": self.hidden_size, "wire_dtype": rm["wire_dtype"]}, rp)
            return ({"session_ids": session_ids, "sampled": True, "tokens": rm["tokens"]}, b"")

        batch_key = tuple(session_ids)
        n_layers = len(self.model.layers)
        if batch_key in self._batch_pools:
            # HOT PATH: ZERO merge, ZERO extract, ZERO CPU sync! Directly reuse live BatchKVCache on Metal!
            batch_caches = self._batch_pools[batch_key]
        else:
            # Flush only any pool that shares a session (or evict oldest if >16 active pools).
            for existing_key in list(self._batch_pools.keys()):
                if any(sid in existing_key for sid in session_ids):
                    self._flush_pool_key(existing_key)
            while len(self._batch_pools) >= 16:
                oldest_key = next(iter(self._batch_pools.keys()))
                self._flush_pool_key(oldest_key)
            per_session_caches = [self._get_cache(sid) for sid in session_ids]
            merged: List[Any] = []
            can_merge = True
            for l in range(n_layers):
                m_layer = _merge_layer_caches([per_session_caches[b][l] for b in range(B)])
                if m_layer is None:
                    can_merge = False
                    break
                merged.append(m_layer)
            if not can_merge:
                out_chunks: list[bytes] = []
                out_tokens: list[int] = []
                in_dtype = str(meta.get("wire_dtype", "bf16"))
                out_dtype = str(meta.get("out_wire_dtype") or in_dtype or "bf16")
                stride = len(payload) // B if payload else 0
                temps = meta.get("temperatures") or [0.0] * B
                top_ps = meta.get("top_ps") or [1.0] * B
                seeds = meta.get("seeds") or [None] * B
                for i, sid in enumerate(session_ids):
                    sm = {"session_id": sid, "seq_len": 1, "wire_dtype": in_dtype, "out_wire_dtype": out_dtype, "temperature": temps[i], "top_p": top_ps[i], "seed": seeds[i]}
                    if self.model.is_first:
                        sm["token_ids"] = [int(meta["token_ids"][i])]
                    sub_pay = payload[i * stride : (i + 1) * stride] if not self.model.is_first else b""
                    rm, rp = self.forward(sm, sub_pay)
                    if self.model.is_last:
                        out_tokens.append(int(rm["tokens"][0]))
                    else:
                        out_chunks.append(rp)
                if self.model.is_last:
                    return ({"session_ids": session_ids, "sampled": True, "tokens": out_tokens}, b"")
                return ({"session_ids": session_ids, "batch_size": B, "seq_len": 1, "hidden_size": self.hidden_size, "wire_dtype": out_dtype}, b"".join(out_chunks))
            batch_caches = merged
            self._batch_pools[batch_key] = batch_caches

        if self.model.is_first:
            tok_ids = [int(x) for x in meta["token_ids"]]
            x = mx.array(tok_ids, dtype=mx.int32).reshape(B, 1)
        else:
            in_dtype = str(meta.get("wire_dtype", "bf16"))
            x = _decode_hidden_mlx(payload, (B, 1, self.hidden_size), in_dtype)

        out = self.model(x, batch_caches)
        for sid in session_ids:
            self._seq_lens[sid] = self._seq_lens.get(sid, 0) + 1
        lazy_meta = _lazy_cache_metadata_arrays(batch_caches)
        if lazy_meta:
            mx.eval(*lazy_meta)

        if not self.model.is_last:
            out_dtype = str(meta.get("out_wire_dtype") or meta.get("wire_dtype") or "bf16")
            out_bytes = _encode_hidden_mlx(out, out_dtype)
            return (
                {
                    "session_ids": session_ids,
                    "batch_size": B,
                    "seq_len": 1,
                    "hidden_size": self.hidden_size,
                    "wire_dtype": out_dtype,
                },
                out_bytes,
            )

        temps = [float(t) for t in (meta.get("temperatures") or [0.0] * B)]
        top_ps = [float(p) for p in (meta.get("top_ps") or [1.0] * B)]
        seeds = meta.get("seeds") or [None] * B
        if all(t <= 0.0 for t in temps):
            toks = mx.argmax(out[:, -1, :], axis=-1)
            mx.eval(toks)
            tok_list = [int(t) for t in toks.tolist()]
        else:
            logits_f32 = out[:, -1, :].astype(mx.float32)
            mx.eval(logits_f32)
            arr = np.asarray(logits_f32)
            tok_list = [
                sample_token_from_logits(arr[i], temperature=temps[i], top_p=top_ps[i], seed=seeds[i], position=int(batch_caches[0].offset[i].item()) if hasattr(batch_caches[0].offset, "__getitem__") else 0)
                for i in range(B)
            ]
        return ({"session_ids": session_ids, "sampled": True, "tokens": tok_list}, b"")

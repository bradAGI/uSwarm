"""Universal MLX partial-layer stage runner for Apple Silicon (Metal) AND NVIDIA Linux (mlx-cuda).

Works across virtually ALL `mlx-lm` model families (Qwen3.5/3.6/3/MoE, Qwen2/2.5, Llama 3/4,
Mistral, Mixtral, Gemma 2/3/4, DeepSeek-V3/R1, Kimi-K2.5, Phi-3/4, Mamba/Jamba, Cohere, Olmo2,
Granite, etc.) and interoperates seamlessly across vendors (Apple Metal MLX <-> NVIDIA mlx-cuda
<-> PyTorch CUDA/ROCm stages) over µSwarm's vendor-neutral binary wire format:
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

import collections
import glob
import importlib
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

if sys.platform == "linux":
    # Prevent stale system /usr/local/cuda (<12.8) headers from breaking mlx-cuda-12/13 NVRTC JIT
    # when pip-installed nvidia-cuda-runtime / cuda-toolkit headers are present in the venv.
    _c_home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH") or ""
    if _c_home:
        _ver_json = Path(_c_home) / "version.json"
        try:
            if _ver_json.exists():
                _v = str(json.loads(_ver_json.read_text()).get("cuda", {}).get("version", ""))
                _parts = [int(x) for x in _v.split(".")[:2] if x.isdigit()]
                if len(_parts) == 2 and tuple(_parts) < (12, 8):
                    os.environ.pop("CUDA_HOME", None)
                    os.environ.pop("CUDA_PATH", None)
        except Exception:
            pass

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

from speculative import build_tree_mask_numpy, detect_native_mtp_config, tree_depths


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
    raw = os.environ.get("USWARM_MAX_VRAM_MB", "").strip()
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
        self.tie_word_embeddings = bool(
            text_cfg.get(
                "tie_word_embeddings",
                config.get("tie_word_embeddings", getattr(lm, "tie_word_embeddings", False)),
            )
        )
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
        self._sanitize_fn = getattr(full_model, "sanitize", None) or getattr(lm, "sanitize", None)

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
        self._compiled_embed: Optional[Any] = None
        self._compiled_lm_head: Optional[Any] = None

    @property
    def has_compiled_projections(self) -> bool:
        return self._compiled_embed is not None or self._compiled_lm_head is not None

    def compile_projections(self, enabled: bool) -> bool:
        """Compile pure-tensor projection paths (`embed_tokens` + `norm`/`lm_head`) with `mx.compile`.

        Unlike compiling over `KVCache` objects (which MLX rejects at trace time), pure tensor-in /
        tensor-out projections compile cleanly with `shapeless=True` and are verified with a tiny
        probe immediately so `info()['mlx_compile']` truthfully reflects active compilation.
        """
        self._compiled_embed = None
        self._compiled_lm_head = None
        if not enabled or not callable(getattr(mx, "compile", None)):
            return False
        if self.is_first and hasattr(self, "embed_tokens"):
            try:
                embed_mod = self.embed_tokens
                embed_scale = self.embed_scale

                def _embed_proj(tok_ids: mx.array) -> mx.array:
                    h = embed_mod(tok_ids)
                    if embed_scale is not None:
                        h = h * mx.array(embed_scale, dtype=h.dtype)
                    return h

                compiled_emb = mx.compile(_embed_proj, inputs=embed_mod.state, shapeless=True)
                probe_emb = compiled_emb(mx.zeros((1, 1), dtype=mx.int32))
                mx.eval(probe_emb)
                self._compiled_embed = compiled_emb
            except Exception:
                self._compiled_embed = None

        if self.is_last and hasattr(self, "norm"):
            try:
                norm_mod = self.norm
                has_head = hasattr(self, "lm_head")
                head_mod = self.lm_head if has_head else self.embed_tokens
                softcap = float(self.final_logit_softcapping) if self.final_logit_softcapping else 0.0

                def _lm_head_proj(h: mx.array) -> mx.array:
                    h_n = norm_mod(h)
                    logits = head_mod(h_n) if has_head else head_mod.as_linear(h_n)
                    if softcap:
                        logits = mx.tanh(logits / softcap) * softcap
                    return logits

                compiled_head = mx.compile(
                    _lm_head_proj,
                    inputs=[norm_mod.state, head_mod.state],
                    shapeless=True,
                )
                norm_w = getattr(norm_mod, "weight", None)
                probe_dtype = norm_w.dtype if isinstance(norm_w, mx.array) else mx.bfloat16
                probe_logits = compiled_head(mx.zeros((1, 1, self.hidden_size), dtype=probe_dtype))
                mx.eval(probe_logits)
                self._compiled_lm_head = compiled_head
            except Exception:
                self._compiled_lm_head = None

        return self.has_compiled_projections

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
        skip_lm_head: bool = False,
        lm_head_pos: Optional[int] = None,
    ) -> mx.array:
        if self.is_first:
            if self._compiled_embed is not None:
                try:
                    h = self._compiled_embed(x)
                except Exception:
                    self._compiled_embed = None
                    h = self.embed_tokens(x)
                    if self.embed_scale is not None:
                        h = h * mx.array(self.embed_scale, dtype=h.dtype)
            else:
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

        if not self.is_last or skip_lm_head:
            return h
        # Final-token-only lm_head on prefill: all taps above already captured full [1, S, H] states.
        if lm_head_pos is not None and h.shape[1] > 1:
            pos = int(lm_head_pos)
            if pos < 0:
                pos = int(h.shape[1]) + pos
            h = h[:, pos : pos + 1, :]
        if self._compiled_lm_head is not None:
            try:
                return self._compiled_lm_head(h)
            except Exception:
                self._compiled_lm_head = None
        h = self.norm(h)
        if hasattr(self, "lm_head"):
            logits = self.lm_head(h)
        else:
            logits = self.embed_tokens.as_linear(h)
        if self.final_logit_softcapping:
            cap = float(self.final_logit_softcapping)
            logits = mx.tanh(logits / cap) * cap
        return logits


def _fp8_e4m3_to_bf16_mlx(arr: mx.array) -> mx.array:
    """Convert raw safetensors F8_E4M3 (`uint8`) array to `bfloat16` on Metal/CUDA."""
    if hasattr(mx, "from_fp8"):
        return mx.from_fp8(arr, dtype=mx.bfloat16)
    lut_vals = np.zeros(256, dtype=np.float32)
    for b in range(256):
        sign = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 3) & 0x0F
        man = b & 0x07
        if exp == 15 and man == 7:
            lut_vals[b] = 0.0
        elif exp == 0:
            lut_vals[b] = sign * (man / 8.0) * (2.0 ** -6)
        else:
            lut_vals[b] = sign * (1.0 + man / 8.0) * (2.0 ** (exp - 7))
    lut = mx.array(lut_vals, dtype=mx.bfloat16)
    return lut[arr.astype(mx.int32)]


def _dequantize_fp8_weights_mlx(weights: Dict[str, mx.array], config: Optional[dict[str, Any]] = None) -> Dict[str, mx.array]:
    """Dequantize Hugging Face FP8 (`F8_E4M3` + `*_scale_inv`) tensors into BF16 on GPU.

    Supports 2D linear `[O, I]`, 3D MoE expert `[E, O, I]`, block-128 (`weight_block_size`),
    per-channel, and per-tensor scales generically across Qwen4-FP8, Qwen3.5-FP8, DeepSeek-V3, and Kimi.
    """
    scale_keys = [k for k in weights if k.endswith("_scale_inv")]
    if not scale_keys:
        return weights
    qcfg = (config or {}).get("quantization_config") or {}
    default_bs = qcfg.get("weight_block_size") or [128, 128]
    def_by, def_bx = int(default_bs[0]), int(default_bs[1])
    out = dict(weights)
    for sk in scale_keys:
        wk = sk[: -len("_scale_inv")]
        if wk not in out:
            out.pop(sk, None)
            continue
        w_raw = out[wk]
        sc = out.pop(sk)
        if w_raw.dtype != mx.uint8:
            continue
        w_bf = _fp8_e4m3_to_bf16_mlx(w_raw)
        sc_bf = sc.astype(mx.bfloat16)
        if w_bf.ndim == 2 and sc_bf.ndim == 2:
            o_dim, i_dim = int(w_bf.shape[0]), int(w_bf.shape[1])
            so, si = int(sc_bf.shape[0]), int(sc_bf.shape[1])
            by = max(1, (o_dim + so - 1) // so) if so > 1 else def_by
            bx = max(1, (i_dim + si - 1) // si) if si > 1 else def_bx
            if so == 1 and si == 1:
                w_bf = w_bf * sc_bf
            elif o_dim == so * by and i_dim == si * bx:
                w_bf = (w_bf.reshape(so, by, si, bx) * sc_bf.reshape(so, 1, si, 1)).reshape(o_dim, i_dim)
            else:
                sc_exp = mx.repeat(mx.repeat(sc_bf, by, axis=0), bx, axis=1)[:o_dim, :i_dim]
                w_bf = w_bf * sc_exp
        elif w_bf.ndim == 3 and sc_bf.ndim == 3:
            e_dim, o_dim, i_dim = int(w_bf.shape[0]), int(w_bf.shape[1]), int(w_bf.shape[2])
            so, si = int(sc_bf.shape[1]), int(sc_bf.shape[2])
            by = max(1, (o_dim + so - 1) // so) if so > 1 else def_by
            bx = max(1, (i_dim + si - 1) // si) if si > 1 else def_bx
            if o_dim == so * by and i_dim == si * bx:
                w_bf = (w_bf.reshape(e_dim, so, by, si, bx) * sc_bf.reshape(e_dim, so, 1, si, 1)).reshape(e_dim, o_dim, i_dim)
            else:
                sc_exp = mx.repeat(mx.repeat(sc_bf, by, axis=1), bx, axis=2)[:, :o_dim, :i_dim]
                w_bf = w_bf * sc_exp
        else:
            w_bf = w_bf * sc_bf
        out[wk] = w_bf
    return out


def _select_needed_weights(
    model_path: Path,
    stage: UniversalPartialMLXModel,
    config: Optional[dict[str, Any]] = None,
) -> Dict[str, mx.array]:
    p = stage.ckpt_prefix
    lm_pref = p[: -len("model.")] if p.endswith("model.") else ""
    need_embed = stage.is_first or (stage.is_last and stage.tie_word_embeddings)
    need_lm_head = stage.is_last and hasattr(stage, "lm_head")

    def make_remapper(prefix: str, head_prefix: str):
        def _remap(k: str) -> Optional[str]:
            if k.startswith(f"{prefix}embed_tokens."):
                return k[len(prefix) :] if need_embed else None
            if k.startswith(f"{prefix}norm."):
                return k[len(prefix) :] if stage.is_last else None
            if k.startswith(f"{head_prefix}lm_head."):
                return k[len(head_prefix) :] if need_lm_head else None
            layers_pref = f"{prefix}layers."
            if k.startswith(layers_pref):
                rest = k[len(layers_pref) :]
                dot = rest.find(".")
                if dot > 0 and rest[:dot].isdigit():
                    idx = int(rest[:dot])
                    if stage.start_layer <= idx < stage.end_layer:
                        return f"layers.{idx - stage.start_layer}.{rest[dot + 1 :]}"
            return None
        return _remap

    remap_post = make_remapper(p, lm_pref)

    def detect_raw_prefix(all_keys: Any) -> Tuple[str, str]:
        for cand in (p, "model.language_model.", "language_model.model.", "model.", ""):
            needle = f"{cand}layers.{stage.start_layer}."
            if any(k.startswith(needle) for k in all_keys):
                if cand == "model.language_model.":
                    return cand, ""
                hp = cand[: -len("model.")] if cand.endswith("model.") else ""
                return cand, hp
        return p, lm_pref

    index_file = model_path / "model.safetensors.index.json"
    raw_selected: Dict[str, mx.array] = {}
    if index_file.exists():
        weight_map: Dict[str, str] = json.loads(index_file.read_text())["weight_map"]
        raw_p, raw_hp = detect_raw_prefix(weight_map.keys())
        remap_pre = make_remapper(raw_p, raw_hp)
        shard_to_keys: Dict[str, List[str]] = {}
        for orig_k, shard in weight_map.items():
            if remap_pre(orig_k) is not None:
                shard_to_keys.setdefault(shard, []).append(orig_k)
        for shard, keys in shard_to_keys.items():
            loaded = mx.load(str(model_path / shard))
            for orig_k in keys:
                raw_selected[orig_k] = loaded[orig_k]
    else:
        for wf in sorted(glob.glob(str(model_path / "*.safetensors"))):
            loaded = mx.load(wf)
            raw_p, raw_hp = detect_raw_prefix(loaded.keys())
            remap_pre = make_remapper(raw_p, raw_hp)
            for orig_k, arr in loaded.items():
                if remap_pre(orig_k) is not None:
                    raw_selected[orig_k] = arr

    # Dequantize HF FP8 (`F8_E4M3` + `*_scale_inv`) checkpoints before sanitize/quantize
    # so MLX (Metal & mlx-cuda) can load Qwen4-FP8, Qwen3.5-FP8, DeepSeek-V3-FP8 directly into 4-bit!
    raw_selected = _dequantize_fp8_weights_mlx(raw_selected, config)

    # Let architecture-specific sanitize() run (e.g. stacking MoE experts, VLM key prefix rewrite,
    # conv1d axis transpose, and Qwen3.5 zero-centered RMSNorm +1.0 offset).
    if callable(stage._sanitize_fn):
        try:
            raw_selected = stage._sanitize_fn(raw_selected)
        except Exception:
            pass

    weights: Dict[str, mx.array] = {}
    for orig_k, arr in raw_selected.items():
        remapped = remap_post(orig_k)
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


def _is_hybrid_cache(c: Any) -> bool:
    return ArraysCache is not None and isinstance(c, ArraysCache)


def _has_hybrid_caches(cache: List[Any]) -> bool:
    return any(_is_hybrid_cache(c) for c in cache)


def _arrays_cache_list(c: Any) -> Optional[List[Any]]:
    arrs = getattr(c, "cache", None)
    if isinstance(arrs, list):
        return arrs
    st = getattr(c, "state", None)
    if isinstance(st, list):
        return st
    if isinstance(st, tuple) and st and isinstance(st[0], list):
        return st[0]
    return None


def _hybrid_cache_arrays(cache: List[Any]) -> List[mx.array]:
    """Collect live MLX arrays inside non-KV `ArraysCache` layers for clean evaluation after replay."""
    out: List[mx.array] = []
    for c in cache:
        if _is_hybrid_cache(c):
            arrs = _arrays_cache_list(c)
            if arrs is not None:
                for a in arrs:
                    if isinstance(a, mx.array):
                        out.append(a)
            for attr in ("left_padding", "lengths"):
                val = getattr(c, attr, None)
                if isinstance(val, mx.array):
                    out.append(val)
    return out


# Zero-copy immutable snapshot per layer: `(tuple(state_arrays), left_padding, lengths)` for `ArraysCache`, else `None`.
HybridCacheSnap = List[Optional[Tuple[Tuple[Optional[mx.array], ...], Optional[mx.array], Optional[mx.array]]]]


def _snapshot_hybrid_caches(cache: List[Any]) -> HybridCacheSnap:
    """Snapshot lightweight immutable references to every `ArraysCache` layer (`conv_state`, `recurrent_state`)."""
    snaps: HybridCacheSnap = []
    for c in cache:
        if _is_hybrid_cache(c):
            arrs = _arrays_cache_list(c)
            if arrs is not None:
                arr_refs = tuple(a if isinstance(a, mx.array) else None for a in arrs)
                lp = getattr(c, "left_padding", None)
                lengths = getattr(c, "lengths", None)
                snaps.append((arr_refs, lp if isinstance(lp, mx.array) else None, lengths if isinstance(lengths, mx.array) else None))
            else:
                snaps.append(None)
        else:
            snaps.append(None)
    return snaps


def _restore_hybrid_caches(cache: List[Any], snaps: HybridCacheSnap) -> None:
    """Restore `ArraysCache` layers from a lightweight immutable snapshot."""
    for c, snap in zip(cache, snaps):
        if snap is not None and _is_hybrid_cache(c):
            arr_refs, lp, lengths = snap
            restored = list(arr_refs)
            if isinstance(getattr(c, "cache", None), list):
                c.cache = restored
            else:
                c.state = restored
            if hasattr(c, "left_padding"):
                c.left_padding = lp
            if hasattr(c, "lengths"):
                c.lengths = lengths


def _mlx_async_eval(*arrays: mx.array) -> None:
    """Schedule non-blocking GPU evaluation when MLX supports `async_eval`, else fall back to `mx.eval`."""
    if not arrays:
        return
    fn = getattr(mx, "async_eval", None)
    if callable(fn):
        fn(*arrays)
    else:
        mx.eval(*arrays)


# ---------------------------------------------------------------------------
# Fast MLX GPU-side sampling & speculative verification (zero full-vocab CPU copy)
# ---------------------------------------------------------------------------

_MLX_SAMPLE_TOPK = 1024


def _seeded_uniform(seed: Optional[int], position: int) -> float:
    rng = (
        np.random.default_rng((int(seed) + int(position) * 0x9E3779B9) & 0xFFFFFFFFFFFFFFFF)
        if seed is not None
        else np.random.default_rng()
    )
    return float(rng.random())


def _mlx_topk_sample_core_eager(
    logits_2d: mx.array,
    inv_temp: mx.array,
    top_p_arr: mx.array,
    u_col: mx.array,
) -> Tuple[mx.array, mx.array, mx.array]:
    scaled = logits_2d.astype(mx.float32) * inv_temp
    lse = mx.logsumexp(scaled, axis=-1, keepdims=True)
    k = _MLX_SAMPLE_TOPK
    top_idx = mx.argpartition(-scaled, kth=k - 1, axis=-1)[..., :k]
    top_v = mx.take_along_axis(scaled, top_idx, axis=-1)
    top_probs = mx.exp(top_v - lse)
    order = mx.argsort(-top_probs, axis=-1)
    sp = mx.take_along_axis(top_probs, order, axis=-1)
    si = mx.take_along_axis(top_idx, order, axis=-1)
    cum = mx.cumsum(sp, axis=-1)
    mass_k = cum[..., -1]
    prev_cum = cum - sp
    use_top_p = (top_p_arr > 0.0) & (top_p_arr < 1.0)
    keep = (prev_cum < top_p_arr) | (mx.arange(k) == 0)
    kept = mx.where(keep, sp, mx.zeros_like(sp))
    norm_p = kept / mx.maximum(mx.sum(kept, axis=-1, keepdims=True), mx.array(1e-12, dtype=mx.float32))
    cdf = mx.where(use_top_p, mx.cumsum(norm_p, axis=-1), cum)
    last_kept = mx.maximum(mx.sum(keep.astype(mx.int32), axis=-1) - 1, 0)
    max_pick = mx.where(use_top_p.squeeze(-1), last_kept, mx.array(k - 1, dtype=mx.int32))
    pick = mx.minimum(mx.sum((cdf <= u_col).astype(mx.int32), axis=-1), max_pick)
    tok = mx.take_along_axis(si, pick[..., None], axis=-1).squeeze(-1)
    prob = mx.take_along_axis(sp, pick[..., None], axis=-1).squeeze(-1)
    needs_fb = mx.where(use_top_p.squeeze(-1), mass_k < top_p_arr.squeeze(-1), u_col.squeeze(-1) >= mass_k)
    return tok, needs_fb, prob


_MLX_TOPK_SAMPLE_COMPILED: Optional[Any] = None
if callable(getattr(mx, "compile", None)):
    try:
        _MLX_TOPK_SAMPLE_COMPILED = mx.compile(_mlx_topk_sample_core_eager)
    except Exception:
        _MLX_TOPK_SAMPLE_COMPILED = None


def _mlx_full_vocab_sample_row(
    logits_1d: mx.array,
    temperature: float,
    top_p: float,
    u_val: float,
) -> Tuple[int, float]:
    """Exact full-vocab GPU fallback when top-1024 cumulative mass < `top_p` (or `u >= mass_k`)."""
    scaled = logits_1d.astype(mx.float32) / mx.array(max(float(temperature), 1e-6), dtype=mx.float32)
    lse = mx.logsumexp(scaled, axis=-1)
    order = mx.argsort(-scaled, axis=-1)
    sp = mx.exp(scaled[order] - lse)
    cum = mx.cumsum(sp, axis=-1)
    v = int(scaled.shape[-1])
    if 0.0 < top_p < 1.0:
        prev_cum = cum - sp
        keep = (prev_cum < mx.array(float(top_p), dtype=mx.float32)) | (mx.arange(v) == 0)
        kept = mx.where(keep, sp, mx.zeros_like(sp))
        norm_p = kept / mx.maximum(mx.sum(kept, axis=-1), mx.array(1e-12, dtype=mx.float32))
        cdf = mx.cumsum(norm_p, axis=-1)
        max_pick = mx.maximum(mx.sum(keep.astype(mx.int32), axis=-1) - 1, 0)
    else:
        cdf = cum
        max_pick = mx.array(v - 1, dtype=mx.int32)
    u_arr = mx.array(float(u_val), dtype=mx.float32)
    pick = mx.minimum(mx.sum((cdf <= u_arr).astype(mx.int32), axis=-1), max_pick)
    tok = order[pick]
    prob = sp[pick]
    mx.eval(tok, prob)
    return int(tok.item()), float(prob.item())


def _mlx_sample_tokens_2d(
    logits_2d: mx.array,
    temperatures: List[float],
    top_ps: List[float],
    seeds: List[Optional[int]],
    positions: List[int],
    return_probs: bool = False,
) -> Tuple[List[int], Optional[List[float]]]:
    """Batched MLX GPU-side sampling for `[N, V]` logits, materializing ONLY int token IDs (and optional probs)."""
    n_rows = int(logits_2d.shape[0])
    vocab = int(logits_2d.shape[-1])
    if n_rows == 0:
        return [], ([] if return_probs else None)

    is_greedy = [float(t) <= 0.0 for t in temperatures]
    if all(is_greedy):
        if not return_probs:
            toks = mx.argmax(logits_2d, axis=-1)
            mx.eval(toks)
            return [int(t) for t in toks.tolist()], None
        f = logits_2d.astype(mx.float32)
        toks = mx.argmax(f, axis=-1)
        probs = mx.exp(mx.max(f, axis=-1) - mx.logsumexp(f, axis=-1))
        mx.eval(toks, probs)
        return [int(t) for t in toks.tolist()], [float(p) for p in probs.tolist()]

    u_list = [_seeded_uniform(seeds[i], positions[i]) if not is_greedy[i] else 0.0 for i in range(n_rows)]
    inv_t_list = [1.0 / max(float(temperatures[i]), 1e-6) if not is_greedy[i] else 1.0 for i in range(n_rows)]
    tp_list = [float(top_ps[i]) for i in range(n_rows)]

    inv_temp = mx.array(inv_t_list, dtype=mx.float32)[:, None]
    top_p_arr = mx.array(tp_list, dtype=mx.float32)[:, None]
    u_col = mx.array(u_list, dtype=mx.float32)[:, None]

    if vocab > _MLX_SAMPLE_TOPK:
        global _MLX_TOPK_SAMPLE_COMPILED
        if _MLX_TOPK_SAMPLE_COMPILED is not None:
            try:
                tok_arr, fb_arr, prob_arr = _MLX_TOPK_SAMPLE_COMPILED(logits_2d, inv_temp, top_p_arr, u_col)
            except Exception:
                _MLX_TOPK_SAMPLE_COMPILED = None
                tok_arr, fb_arr, prob_arr = _mlx_topk_sample_core_eager(logits_2d, inv_temp, top_p_arr, u_col)
        else:
            tok_arr, fb_arr, prob_arr = _mlx_topk_sample_core_eager(logits_2d, inv_temp, top_p_arr, u_col)
    else:
        scaled = logits_2d.astype(mx.float32) * inv_temp
        lse = mx.logsumexp(scaled, axis=-1, keepdims=True)
        order = mx.argsort(-scaled, axis=-1)
        sp = mx.exp(mx.take_along_axis(scaled, order, axis=-1) - lse)
        cum = mx.cumsum(sp, axis=-1)
        prev_cum = cum - sp
        use_top_p = (top_p_arr > 0.0) & (top_p_arr < 1.0)
        keep = (prev_cum < top_p_arr) | (mx.arange(vocab) == 0)
        kept = mx.where(keep, sp, mx.zeros_like(sp))
        norm_p = kept / mx.maximum(mx.sum(kept, axis=-1, keepdims=True), mx.array(1e-12, dtype=mx.float32))
        cdf = mx.where(use_top_p, mx.cumsum(norm_p, axis=-1), cum)
        last_kept = mx.maximum(mx.sum(keep.astype(mx.int32), axis=-1) - 1, 0)
        max_pick = mx.where(use_top_p.squeeze(-1), last_kept, mx.array(vocab - 1, dtype=mx.int32))
        pick = mx.minimum(mx.sum((cdf <= u_col).astype(mx.int32), axis=-1), max_pick)
        tok_arr = mx.take_along_axis(order, pick[..., None], axis=-1).squeeze(-1)
        prob_arr = mx.take_along_axis(sp, pick[..., None], axis=-1).squeeze(-1)
        fb_arr = mx.zeros((n_rows,), dtype=mx.bool_)

    if any(is_greedy):
        greedy_mask = mx.array(is_greedy, dtype=mx.bool_)
        f = logits_2d.astype(mx.float32)
        g_tok = mx.argmax(f, axis=-1)
        tok_arr = mx.where(greedy_mask, g_tok, tok_arr)
        fb_arr = mx.where(greedy_mask, mx.zeros((n_rows,), dtype=mx.bool_), fb_arr)
        if return_probs:
            g_prob = mx.exp(mx.max(f, axis=-1) - mx.logsumexp(f, axis=-1))
            prob_arr = mx.where(greedy_mask, g_prob, prob_arr)

    if return_probs:
        mx.eval(tok_arr, fb_arr, prob_arr)
        toks_out = [int(t) for t in tok_arr.tolist()]
        probs_out: Optional[List[float]] = [float(p) for p in prob_arr.tolist()]
    else:
        mx.eval(tok_arr, fb_arr)
        toks_out = [int(t) for t in tok_arr.tolist()]
        probs_out = None

    fb_flags = fb_arr.tolist()
    for i, need_fb in enumerate(fb_flags):
        if need_fb and not is_greedy[i]:
            t_fb, p_fb = _mlx_full_vocab_sample_row(logits_2d[i], temperatures[i], top_ps[i], u_list[i])
            toks_out[i] = t_fb
            if probs_out is not None:
                probs_out[i] = p_fb
    return toks_out, probs_out


def _mlx_sample_token(
    logits_1d: mx.array,
    temperature: float = 0.0,
    top_p: float = 1.0,
    seed: Optional[int] = None,
    position: int = 0,
) -> int:
    if temperature <= 0.0:
        tok = mx.argmax(logits_1d)
        mx.eval(tok)
        return int(tok.item())
    toks, _ = _mlx_sample_tokens_2d(
        logits_1d[None, :],
        temperatures=[temperature],
        top_ps=[top_p],
        seeds=[seed],
        positions=[position],
        return_probs=False,
    )
    return toks[0]


def _mlx_sample_token_with_prob(
    logits_1d: mx.array,
    temperature: float = 0.0,
    top_p: float = 1.0,
    seed: Optional[int] = None,
    position: int = 0,
) -> Tuple[int, float]:
    if temperature <= 0.0:
        f = logits_1d.astype(mx.float32)
        tok = mx.argmax(f)
        prob = mx.exp(mx.max(f) - mx.logsumexp(f))
        mx.eval(tok, prob)
        return int(tok.item()), float(prob.item())
    toks, probs = _mlx_sample_tokens_2d(
        logits_1d[None, :],
        temperatures=[temperature],
        top_ps=[top_p],
        seeds=[seed],
        positions=[position],
        return_probs=True,
    )
    return toks[0], (probs[0] if probs else 1.0)


def _mlx_verify_speculative(
    logits_2d: mx.array,
    draft_ids: List[int],
    temperature: float = 0.0,
    top_p: float = 1.0,
    seed: Optional[int] = None,
    base_position: int = 0,
) -> dict[str, Any]:
    """Verify `k = len(draft_ids)` speculative drafts entirely on GPU in ONE batched MLX pass."""
    k = len(draft_ids)
    n_rows = int(logits_2d.shape[0])
    positions = [base_position + i for i in range(n_rows)]
    pred_list, _ = _mlx_sample_tokens_2d(
        logits_2d,
        temperatures=[temperature] * n_rows,
        top_ps=[top_p] * n_rows,
        seeds=[seed] * n_rows,
        positions=positions,
        return_probs=False,
    )
    accepted: List[int] = []
    for i in range(min(k, n_rows)):
        t_tok = int(pred_list[i])
        if t_tok == int(draft_ids[i]):
            accepted.append(t_tok)
        else:
            return {
                "accepted_count": len(accepted),
                "tokens": accepted + [t_tok],
            }
    tokens = list(accepted)
    if n_rows > k:
        tokens.append(int(pred_list[k]))
    return {
        "accepted_count": len(accepted),
        "tokens": tokens,
    }


def _mlx_verify_speculative_tree(
    logits_2d: mx.array,
    tree_tokens: List[int],
    tree_parents: List[int],
    temperature: float = 0.0,
    top_p: float = 1.0,
    seed: Optional[int] = None,
    base_position: int = 0,
) -> dict[str, Any]:
    """Verify a multi-branch speculative token tree entirely on GPU, transferring only `M` int token IDs."""
    M = len(tree_tokens)
    depths = tree_depths(tree_parents)
    positions = [base_position + depths[i] for i in range(M)]
    pred_list, _ = _mlx_sample_tokens_2d(
        logits_2d[:M],
        temperatures=[temperature] * M,
        top_ps=[top_p] * M,
        seeds=[seed] * M,
        positions=positions,
        return_probs=False,
    )
    children: Dict[int, List[int]] = {}
    for idx in range(1, M):
        children.setdefault(int(tree_parents[idx]), []).append(idx)

    accepted_indices = [0]
    emitted_tokens: List[int] = []
    accepted_drafts = 0
    cur = 0
    while True:
        target_tok = int(pred_list[cur])
        matched_child = None
        for ch in children.get(cur, ()):
            if int(tree_tokens[ch]) == target_tok:
                matched_child = ch
                break
        emitted_tokens.append(target_tok)
        if matched_child is None:
            break
        accepted_drafts += 1
        accepted_indices.append(matched_child)
        cur = matched_child
        if cur not in children:
            emitted_tokens.append(int(pred_list[cur]))
            break
    return {
        "accepted_count": accepted_drafts,
        "tokens": emitted_tokens,
        "accepted_indices": accepted_indices,
    }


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


def _clone_mlx_cache_layer(c: Any, trim_to: Optional[int] = None) -> Optional[Any]:
    """Deep-copy one MLX cache layer (KVCache, QuantizedKVCache, RotatingKVCache, or ArraysCache)."""
    if type(c) is KVCache:
        dst = KVCache()
        n = int(c.offset) if trim_to is None else min(int(c.offset), int(trim_to))
        if c.keys is not None and c.values is not None and n > 0:
            dst.keys = mx.array(c.keys[..., :n, :])
            dst.values = mx.array(c.values[..., :n, :])
        dst.offset = n
        return dst
    if QuantizedKVCache is not None and isinstance(c, QuantizedKVCache):
        dst = QuantizedKVCache(group_size=getattr(c, "group_size", 64), bits=getattr(c, "bits", 8))
        n = int(c.offset) if trim_to is None else min(int(c.offset), int(trim_to))
        if c.keys is not None and c.values is not None and n > 0:
            dst.keys = tuple(mx.array(x[..., :n, :]) for x in c.keys)
            dst.values = tuple(mx.array(x[..., :n, :]) for x in c.values)
        dst.offset = n
        return dst
    if ArraysCache is not None and isinstance(c, ArraysCache):
        arrs = _arrays_cache_list(c) or []
        dst = ArraysCache(size=max(1, len(arrs)))
        cloned = [mx.array(a) if isinstance(a, mx.array) else None for a in arrs]
        if isinstance(getattr(dst, "cache", None), list):
            dst.cache = cloned
        else:
            dst.state = cloned
        lp = getattr(c, "left_padding", None)
        if isinstance(lp, mx.array):
            dst.left_padding = mx.array(lp)
        lengths = getattr(c, "lengths", None)
        if isinstance(lengths, mx.array):
            dst.lengths = mx.array(lengths)
        return dst
    return None


def _clone_mlx_cache(cache: List[Any], trim_to: Optional[int] = None) -> Optional[List[Any]]:
    out: List[Any] = []
    for c in cache:
        cloned = _clone_mlx_cache_layer(c, trim_to=trim_to)
        if cloned is None:
            return None
        out.append(cloned)
    return out


def _apply_mlx_tensor_parallel(
    stage: UniversalPartialMLXModel,
    full_model: nn.Module,
    tp_size: int,
) -> Tuple[int, str, Optional[Any]]:
    """Apply MLX Tensor Parallelism (`jaccl` TB5 RDMA or `ring` TCP/CUDA) across `stage.layers`.

    Uses model-native `layer.shard(group)` when available, falling back to generic `shard_linear`
    (`all-to-sharded` on Q/K/V/gate/up projections, `sharded-to-all` on O/down projections).
    """
    if tp_size <= 1 or not hasattr(mx, "distributed"):
        return 1, "none", None
    backend_pref = os.environ.get("USWARM_MLX_TP_BACKEND", "auto").strip().lower()
    if backend_pref == "auto":
        if os.environ.get("MLX_IBV_DEVICES"):
            backend_pref = "jaccl"
        elif os.environ.get("MLX_HOSTFILE"):
            backend_pref = "ring"
        else:
            backend_pref = "any"
    if backend_pref == "jaccl" and os.environ.get("USWARM_MLX_FAST_SYNCH", "1").strip().lower() not in ("0", "false", "no", "off"):
        os.environ.setdefault("MLX_METAL_FAST_SYNCH", "1")
    try:
        if backend_pref in ("jaccl", "ring"):
            group = mx.distributed.init(backend=backend_pref, strict=True)
        else:
            group = mx.distributed.init()
        if group.size() <= 1:
            return 1, "none", None
    except Exception:
        return 1, "none", None

    sharded_any = False
    if hasattr(full_model, "shard"):
        for layer in stage.layers:
            if hasattr(layer, "shard"):
                try:
                    layer.shard(group)
                    sharded_any = True
                except Exception:
                    pass
    if not sharded_any:
        try:
            from mlx.nn.layers.distributed import shard_linear  # type: ignore

            col_names = ("q_proj", "k_proj", "v_proj", "gate_proj", "up_proj")
            row_names = ("o_proj", "down_proj")
            for layer in stage.layers:
                for sub_attr in ("self_attn", "mlp"):
                    sub = getattr(layer, sub_attr, None)
                    if sub is None:
                        continue
                    for cname in col_names:
                        lin = getattr(sub, cname, None)
                        if isinstance(lin, (nn.Linear, nn.QuantizedLinear)):
                            setattr(sub, cname, shard_linear(lin, "all-to-sharded", group=group))
                            sharded_any = True
                    for rname in row_names:
                        lin = getattr(sub, rname, None)
                        if isinstance(lin, (nn.Linear, nn.QuantizedLinear)):
                            setattr(sub, rname, shard_linear(lin, "sharded-to-all", group=group))
                            sharded_any = True
                    # Adjust local head counts for sharded attention
                    if sub_attr == "self_attn":
                        for h_attr in ("n_heads", "n_kv_heads", "num_heads", "num_key_value_heads"):
                            hv = getattr(sub, h_attr, None)
                            if isinstance(hv, int) and hv >= group.size() and hv % group.size() == 0:
                                setattr(sub, h_attr, hv // group.size())
        except Exception:
            pass
    if not sharded_any:
        return 1, "none", None
    return int(group.size()), backend_pref, group


class NativeMTPDraftHeadMLX:
    """Zero-download Native Multi-Token Prediction (MTP) draft head for MLX (Apple Metal & mlx-cuda).

    Loads built-in `mtp.*` weights (`fc`, `pre_fc_norm_embedding`, `pre_fc_norm_hidden`, `layers.0`,
    `norm`) directly from the target checkpoint and reuses `stage.embed_tokens` + `stage.lm_head`
    so Stage N-1 drafts `k + lookahead_k` speculative tokens in ~1-2 ms with zero extra vocab memory.
    """

    def __init__(
        self,
        stage: UniversalPartialMLXModel,
        mtp_layer: nn.Module,
        fc: nn.Module,
        emb_norm: nn.Module,
        hid_norm: nn.Module,
        final_norm: nn.Module,
        layout: str,
    ) -> None:
        self.stage = stage
        self.mtp_layer = mtp_layer
        self.fc = fc
        self.emb_norm = emb_norm
        self.hid_norm = hid_norm
        self.final_norm = final_norm
        self.layout = layout
        self.sessions: Dict[str, Any] = {}

    @classmethod
    def try_load(
        cls,
        model_dir: str,
        stage: UniversalPartialMLXModel,
        full_model: nn.Module,
        config: dict[str, Any],
    ) -> Optional["NativeMTPDraftHeadMLX"]:
        if not stage.is_last or not hasattr(stage, "embed_tokens"):
            return None
        model_path = Path(model_dir)
        index_file = model_path / "model.safetensors.index.json"
        mtp_prefixes = ("mtp.", f"model.layers.{stage.num_layers}.", f"language_model.model.layers.{stage.num_layers}.")
        mtp_weights: Dict[str, mx.array] = {}
        matched_prefix: Optional[str] = None
        if index_file.exists():
            wmap: Dict[str, str] = json.loads(index_file.read_text())["weight_map"]
            for cand in mtp_prefixes:
                if any(k.startswith(cand) for k in wmap):
                    matched_prefix = cand
                    break
            if matched_prefix is None:
                return None
            shards: Dict[str, List[str]] = {}
            for k, sh in wmap.items():
                if k.startswith(matched_prefix):
                    shards.setdefault(sh, []).append(k)
            for sh, keys in shards.items():
                loaded = mx.load(str(model_path / sh))
                for k in keys:
                    mtp_weights[k[len(matched_prefix) :]] = loaded[k]
        else:
            for wf in sorted(glob.glob(str(model_path / "*.safetensors"))):
                loaded = mx.load(wf)
                if matched_prefix is None:
                    for cand in mtp_prefixes:
                        if any(k.startswith(cand) for k in loaded):
                            matched_prefix = cand
                            break
                if matched_prefix is not None:
                    for k, arr in loaded.items():
                        if k.startswith(matched_prefix):
                            mtp_weights[k[len(matched_prefix) :]] = arr
        mtp_weights = _dequantize_fp8_weights_mlx(mtp_weights, config)
        fc_prefix = "fc." if "fc.weight" in mtp_weights else ("eh_proj." if "eh_proj.weight" in mtp_weights else None)
        if not mtp_weights or fc_prefix is None:
            return None

        # Clone a fresh full-attention decoder layer from the backbone for the 1-layer MTP block!
        _lm, inner, _pref = _unwrap_mlx_backbone(full_model)
        proto_layer = None
        proto_idx = 0
        for idx, l in reversed(list(enumerate(inner.layers))):
            if not getattr(l, "is_linear", False):
                proto_layer = l
                proto_idx = idx
                break
        if proto_layer is None:
            return None

        # Instantiate a fresh full-attention decoder layer via the same class/args and load mtp.layers.0.* weights.
        text_cfg = config.get("text_config") or config
        H = int(text_cfg["hidden_size"])
        eps = float(text_cfg.get("rms_norm_eps", 1e-6))
        fc = nn.Linear(2 * H, H, bias=(f"{fc_prefix}bias" in mtp_weights))
        emb_norm = nn.RMSNorm(H, eps=eps)
        hid_norm = nn.RMSNorm(H, eps=eps)
        final_norm = nn.RMSNorm(H, eps=eps)
        layer_cls = type(proto_layer)
        mtp_layer = None
        try:
            _, args_cls = _get_classes(config)
            model_args = args_cls.from_dict(config)
            layer_args = getattr(model_args, "text_config", model_args)
            sig = inspect.signature(layer_cls.__init__)
            params = sig.parameters
            if isinstance(layer_args, dict):
                first_param = next((p for n, p in params.items() if n != "self"), None)
                ann = first_param.annotation if first_param is not None else None
                if ann is not None and hasattr(ann, "from_dict"):
                    layer_args = ann.from_dict(layer_args)
                else:
                    mod = importlib.import_module(layer_cls.__module__)
                    t_cls = getattr(mod, "TextModelArgs", None)
                    if t_cls is not None and hasattr(t_cls, "from_dict"):
                        layer_args = t_cls.from_dict(layer_args)
            if "layer_idx" in params:
                mtp_layer = layer_cls(layer_args, layer_idx=proto_idx)
            else:
                mtp_layer = layer_cls(layer_args)
        except Exception:
            return None

        # Unsanitized HF Qwen3.5 / Qwen4 checkpoints store RMSNorm weights zero-centered (eff = 1 + w).
        mtype = str(text_cfg.get("model_type") or config.get("model_type") or "").lower()
        is_mlx_quantized = isinstance(config.get("quantization"), dict) and "bits" in config["quantization"]
        is_zero_centered_norm = (
            any(mtype.startswith(p) for p in ("qwen3_5", "qwen4"))
            and not is_mlx_quantized
        )
        if is_zero_centered_norm:
            norm_suffixes = (
                "pre_fc_norm_embedding.weight",
                "pre_fc_norm_hidden.weight",
                "norm.weight",
                ".input_layernorm.weight",
                ".post_attention_layernorm.weight",
                ".q_norm.weight",
                ".k_norm.weight",
            )
            for k in list(mtp_weights.keys()):
                v = mtp_weights[k]
                if v.ndim == 1 and (k in norm_suffixes or any(k.endswith(s) for s in norm_suffixes)):
                    mtp_weights[k] = v + 1.0

        # Quantize MTP submodules matching `.scales` keys if the checkpoint quantized MTP weights too.
        quant_cfg = config.get("quantization") or config.get("quantization_config")
        if isinstance(quant_cfg, dict) and "bits" in quant_cfg and "group_size" in quant_cfg:
            q_mode = str(quant_cfg.get("mode", "affine"))
            q_sig = inspect.signature(nn.quantize)
            extra_q: dict[str, Any] = {"mode": q_mode} if "mode" in q_sig.parameters else {}
            if f"{fc_prefix}scales" in mtp_weights:
                nn.quantize(fc, group_size=int(quant_cfg["group_size"]), bits=int(quant_cfg["bits"]), **extra_q)
            has_layers0 = any(k.startswith("layers.0.") for k in mtp_weights)
            layer_w_keys = (
                {k[len("layers.0.") :] for k in mtp_weights if k.startswith("layers.0.")}
                if has_layers0
                else set(mtp_weights.keys())
            )
            nn.quantize(
                mtp_layer,
                group_size=int(quant_cfg["group_size"]),
                bits=int(quant_cfg["bits"]),
                class_predicate=lambda p, _m: f"{p}.scales" in layer_w_keys,
                **extra_q,
            )

        fc_w = [(k[len(fc_prefix) :], v) for k, v in mtp_weights.items() if k.startswith(fc_prefix)]
        emb_pref = "pre_fc_norm_embedding." if any(k.startswith("pre_fc_norm_embedding.") for k in mtp_weights) else "enorm."
        hid_pref = "pre_fc_norm_hidden." if any(k.startswith("pre_fc_norm_hidden.") for k in mtp_weights) else "hnorm."
        norm_pref = "norm." if any(k.startswith("norm.") for k in mtp_weights) else "shared_head.norm."
        emb_w = [(k[len(emb_pref) :], v) for k, v in mtp_weights.items() if k.startswith(emb_pref)]
        hid_w = [(k[len(hid_pref) :], v) for k, v in mtp_weights.items() if k.startswith(hid_pref)]
        norm_w = [(k[len(norm_pref) :], v) for k, v in mtp_weights.items() if k.startswith(norm_pref)]
        if any(k.startswith("layers.0.") for k in mtp_weights):
            lay_w = [(k[len("layers.0.") :], v) for k, v in mtp_weights.items() if k.startswith("layers.0.")]
        else:
            skip_p = (fc_prefix, emb_pref, hid_pref, norm_pref, "embed_tokens.", "shared_head.")
            lay_w = [(k, v) for k, v in mtp_weights.items() if not k.startswith(skip_p)]
        if not lay_w:
            return None
        fc.load_weights(fc_w, strict=False)
        if emb_w:
            emb_norm.load_weights(emb_w, strict=False)
        if hid_w:
            hid_norm.load_weights(hid_w, strict=False)
        if norm_w:
            final_norm.load_weights(norm_w, strict=False)
        mtp_layer.load_weights(lay_w, strict=False)
        mx.eval(fc.parameters(), emb_norm.parameters(), hid_norm.parameters(), final_norm.parameters(), mtp_layer.parameters())
        _mlx_clear_cache()
        return cls(stage, mtp_layer, fc, emb_norm, hid_norm, final_norm, layout="mlx_native_mtp")

    def info(self) -> dict[str, Any]:
        return {"kind": "native_mtp", "layout": self.layout}

    def close(self, session_id: str) -> None:
        self.sessions.pop(session_id, None)

    def truncate(self, session_id: str, new_len: int) -> None:
        c = self.sessions.get(session_id)
        if c is None:
            return
        cur = int(c.offset)
        if new_len < cur:
            c.trim(cur - new_len)

    def _step(self, h_prev: mx.array, tok_ids: mx.array, cache: KVCache) -> Tuple[mx.array, mx.array]:
        emb = self.stage.embed_tokens(tok_ids)
        if self.stage.embed_scale is not None:
            emb = emb * mx.array(self.stage.embed_scale, dtype=emb.dtype)
        fused = self.fc(mx.concatenate([self.emb_norm(emb), self.hid_norm(h_prev)], axis=-1))
        mask = create_attention_mask(fused, cache)
        h_out = self.mtp_layer(fused, mask, cache)
        h_n = self.final_norm(h_out[:, -1:, :])
        if hasattr(self.stage, "lm_head"):
            logits = self.stage.lm_head(h_n)
        else:
            logits = self.stage.embed_tokens.as_linear(h_n)
        return h_out, logits

    @staticmethod
    def _top1_prob(logits_1d: mx.array) -> Tuple[int, float]:
        f = logits_1d.astype(mx.float32)
        tok = mx.argmax(f)
        prob = mx.exp(mx.max(f) - mx.logsumexp(f))
        mx.eval(tok, prob)
        return int(tok.item()), float(prob.item())

    def ingest_and_draft(
        self,
        session_id: str,
        h_pre_norm: mx.array,
        shifted_token_ids: List[int],
        k: int = 4,
        eos_token_ids: Optional[set[int]] = None,
        min_prob: float = 0.0,
        max_k: int = 0,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: Optional[int] = None,
        base_position: int = 0,
    ) -> List[int]:
        if k <= 0 or h_pre_norm.shape[1] == 0 or not shifted_token_ids:
            return []
        cache = self.sessions.get(session_id)
        if cache is None:
            cache = KVCache()
            self.sessions[session_id] = cache
        eff_max_k = max(k, int(max_k)) if max_k and max_k > k else k
        need_prob = min_prob > 0.0 or eff_max_k > k
        L_in = min(int(h_pre_norm.shape[1]), len(shifted_token_ids))
        tok_arr = mx.array([shifted_token_ids[:L_in]], dtype=mx.int32)
        h_out, logits = self._step(h_pre_norm[:, :L_in, :], tok_arr, cache)
        if temperature > 0.0:
            if need_prob:
                first_tok, last_prob = _mlx_sample_token_with_prob(
                    logits[0, 0],
                    temperature=temperature,
                    top_p=top_p,
                    seed=seed,
                    position=base_position,
                )
            else:
                first_tok = _mlx_sample_token(
                    logits[0, 0],
                    temperature=temperature,
                    top_p=top_p,
                    seed=seed,
                    position=base_position,
                )
                last_prob = 1.0
        elif need_prob:
            first_tok, last_prob = self._top1_prob(logits[0, 0])
        else:
            first_tok_arr = mx.argmax(logits[0, 0])
            mx.eval(first_tok_arr)
            first_tok = int(first_tok_arr.item())
            last_prob = 1.0
        drafts = [first_tok]
        if k == 1 or (eos_token_ids and first_tok in eos_token_ids) or (min_prob > 0.0 and last_prob < min_prob):
            return drafts
        base_off = int(cache.offset)
        cur_h = h_out[:, -1:, :]
        cur_tok = first_tok
        for step_i in range(1, eff_max_k):
            if step_i >= k and last_prob < 0.78:
                break
            cur_h, logits_i = self._step(cur_h, mx.array([[cur_tok]], dtype=mx.int32), cache)
            if temperature > 0.0:
                if need_prob:
                    nxt, last_prob = _mlx_sample_token_with_prob(
                        logits_i[0, 0],
                        temperature=temperature,
                        top_p=top_p,
                        seed=seed,
                        position=base_position + step_i,
                    )
                else:
                    nxt = _mlx_sample_token(
                        logits_i[0, 0],
                        temperature=temperature,
                        top_p=top_p,
                        seed=seed,
                        position=base_position + step_i,
                    )
            elif need_prob:
                nxt, last_prob = self._top1_prob(logits_i[0, 0])
            else:
                nxt_arr = mx.argmax(logits_i[0, 0])
                mx.eval(nxt_arr)
                nxt = int(nxt_arr.item())
            drafts.append(nxt)
            cur_tok = nxt
            if eos_token_ids and nxt in eos_token_ids:
                break
            if min_prob > 0.0 and last_prob < min_prob:
                break
        rolled = int(cache.offset) - base_off
        if rolled > 0:
            cache.trim(rolled)
        return drafts

    def ingest_and_draft_tree(
        self,
        session_id: str,
        h_pre_norm: mx.array,
        shifted_token_ids: List[int],
        width: int = 3,
        depth: int = 5,
        max_nodes: int = 16,
        eos_token_ids: Optional[set[int]] = None,
        min_prob: float = 0.02,
    ) -> Optional[dict[str, Any]]:
        """Multi-branch speculative token tree builder for MLX Native MTP (mirrors eagle3.py)."""
        width = max(1, min(6, int(width)))
        depth = max(1, min(8, int(depth)))
        max_nodes = max(2, min(24, int(max_nodes)))
        if h_pre_norm.shape[1] == 0 or not shifted_token_ids:
            return None
        cache = self.sessions.get(session_id)
        if cache is None:
            cache = KVCache()
            self.sessions[session_id] = cache
        L_in = min(int(h_pre_norm.shape[1]), len(shifted_token_ids))
        tok_arr = mx.array([shifted_token_ids[:L_in]], dtype=mx.int32)
        h_out, logits_0 = self._step(h_pre_norm[:, :L_in, :], tok_arr, cache)
        base_off = int(cache.offset)

        root_tok = int(shifted_token_ids[L_in - 1])
        tokens: List[int] = [root_tok]
        parents: List[int] = [-1]
        node_logp: List[float] = [0.0]

        f0 = logits_0[0, 0].astype(mx.float32)
        logp0 = f0 - mx.logsumexp(f0)
        k1 = min(width, int(logp0.shape[-1]), max_nodes - 1)
        top_idx = mx.argpartition(-logp0, kth=k1 - 1)[:k1]
        top_vals = logp0[top_idx]
        mx.eval(top_vals, top_idx)
        pairs = sorted(
            zip([float(v) for v in top_vals.tolist()], [int(i) for i in top_idx.tolist()]),
            key=lambda x: x[0],
            reverse=True,
        )
        min_logp = math.log(max(min_prob, 1e-6))
        for r, (lp, tid) in enumerate(pairs):
            if r > 0 and lp < min_logp:
                continue
            tokens.append(tid)
            parents.append(0)
            node_logp.append(lp)

        if len(tokens) == 1:
            return None

        cur_parent = 1
        cur_tok = tokens[1]
        cur_lp = node_logp[1]
        cur_h = h_out[:, -1:, :]
        for _d in range(1, depth):
            if len(tokens) >= max_nodes or (eos_token_ids and cur_tok in eos_token_ids):
                break
            cur_h, logits_i = self._step(cur_h, mx.array([[cur_tok]], dtype=mx.int32), cache)
            fi = logits_i[0, 0].astype(mx.float32)
            lpi = fi - mx.logsumexp(fi)
            branch_k = min(2 if width >= 2 else 1, int(lpi.shape[-1]), max_nodes - len(tokens))
            if branch_k <= 0:
                break
            b_idx = mx.argpartition(-lpi, kth=branch_k - 1)[:branch_k]
            b_vals = lpi[b_idx]
            mx.eval(b_vals, b_idx)
            bpairs = sorted(
                zip([float(v) for v in b_vals.tolist()], [int(i) for i in b_idx.tolist()]),
                key=lambda x: x[0],
                reverse=True,
            )
            best_child: Optional[Tuple[int, int, float]] = None
            for r, (lp, tid) in enumerate(bpairs):
                cum = cur_lp + lp
                if r > 0 and cum < min_logp:
                    continue
                nid = len(tokens)
                tokens.append(tid)
                parents.append(cur_parent)
                node_logp.append(cum)
                if best_child is None:
                    best_child = (nid, tid, cum)
            if best_child is None:
                break
            cur_parent, cur_tok, cur_lp = best_child

        rolled = int(cache.offset) - base_off
        if rolled > 0:
            cache.trim(rolled)

        depths_arr = [0] * len(tokens)
        for i in range(1, len(tokens)):
            depths_arr[i] = depths_arr[parents[i]] + 1
        max_d = max(depths_arr)
        best_leaf = max(
            (i for i in range(1, len(tokens)) if depths_arr[i] == max_d),
            key=lambda i: node_logp[i],
        )
        chain_rev: List[int] = []
        c_idx = best_leaf
        while c_idx > 0:
            chain_rev.append(tokens[c_idx])
            c_idx = parents[c_idx]
        return {
            "tokens": tokens,
            "parents": parents,
            "top_chain": list(reversed(chain_rev)),
            "top_prob": round(float(math.exp(max(-20.0, node_logp[best_leaf]))), 4),
        }


class MLXStageBackend:
    backend_name = "mlx"

    def __init__(self) -> None:
        self.model: Optional[UniversalPartialMLXModel] = None
        self.config: Optional[dict[str, Any]] = None
        self.sessions: Dict[str, List[Any]] = {}
        self._seq_lens: Dict[str, int] = {}
        # Per-session lightweight rollback stack for hybrid linear-attention (`ArraysCache`) layers:
        # entries are `(base_pos, end_pos, hybrid_snap, x_saved)`.
        self._hybrid_snapshots: Dict[str, List[Tuple[int, int, HybridCacheSnap, Optional[mx.array]]]] = {}
        self._last_spec_missed: Dict[str, bool] = {}
        self._prefix_cache_cap = (
            0
            if os.environ.get("USWARM_PREFIX_CACHE", "1").strip().lower() in ("0", "false", "no", "off")
            else max(0, int(os.environ.get("USWARM_PREFIX_CACHE_ENTRIES", "16")))
        )
        self._prefix_cache: collections.OrderedDict[str, Tuple[int, bool, List[Any]]] = collections.OrderedDict()
        # 16-slot persistent batch cache pool: supports deep pipeline overlap (D=2..16) with ZERO merge/extract thrashing!
        self._batch_pools: Dict[Tuple[str, ...], List[Any]] = {}
        self.start_layer = 0
        self.end_layer = 0
        self.num_layers = 0
        self.hidden_size = 0
        self.vocab_size = 0
        self.quantize_bits = 0
        raw_kv_bits = os.environ.get("USWARM_MLX_KV_BITS", "0").strip()
        self.kv_bits = int(raw_kv_bits) if raw_kv_bits in ("4", "8") else 0
        self._mlx_compile_enabled = (
            os.environ.get("USWARM_MLX_COMPILE", "1").strip().lower() not in ("0", "false", "no", "off")
            and callable(getattr(mx, "compile", None))
        )
        self._async_eval_enabled = callable(getattr(mx, "async_eval", None))
        self.tp_size = 1
        self.tp_backend = "none"
        self._tp_group: Optional[Any] = None
        self.mtp_config: Optional[dict[str, Any]] = None
        self.mtp_head: Optional[NativeMTPDraftHeadMLX] = None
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
            "supports_prefix_cache": self._prefix_cache_cap > 0,
            "prefix_cache_entries": len(self._prefix_cache),
            "prefix_cache_exact_only": bool(self.model is not None and self.model.has_linear_layers),
            "supports_tp": hasattr(mx, "distributed"),
            "tp_size": self.tp_size,
            "tp_backend": self.tp_backend,
            "quantized_bits": self.quantize_bits,
            "kv_bits": self.kv_bits,
            "mlx_compile": bool(self.model is not None and self.model.has_compiled_projections),
            "mlx_async_eval": self._async_eval_enabled,
            "mtp": self.mtp_config,
            "mtp_head": self.mtp_head.info() if self.mtp_head is not None else None,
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
        weights = _select_needed_weights(model_path, stage, config=config)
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
            weights.clear()
            if quantize_bits in (4, 8):
                # Stream per-layer quantization + cache clear so 35B-70B FP8/BF16 models fit in 24GB GPUs!
                if hasattr(stage, "embed_tokens"):
                    nn.quantize(stage.embed_tokens, group_size=64, bits=quantize_bits)
                    mx.eval(stage.embed_tokens.parameters())
                    _mlx_clear_cache()
                for layer in stage.layers:
                    nn.quantize(layer, group_size=64, bits=quantize_bits)
                    mx.eval(layer.parameters())
                    _mlx_clear_cache()
                if hasattr(stage, "lm_head"):
                    nn.quantize(stage.lm_head, group_size=64, bits=quantize_bits)
                    mx.eval(stage.lm_head.parameters())
                    _mlx_clear_cache()

        # Optional local Thunderbolt / JACCL / Ring Tensor-Parallel super-stage sharding.
        active_tp, tp_backend, tp_group = _apply_mlx_tensor_parallel(stage, full_model, int(tp_size))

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
        self._hybrid_snapshots.clear()
        self._last_spec_missed.clear()
        self._prefix_cache.clear()
        self._batch_pools.clear()
        # Compile pure-tensor projection paths (`embed_tokens`, `norm + lm_head`) with immediate probe
        # verification so `info()['mlx_compile']` truthfully reflects whether compilation is active.
        stage.compile_projections(self._mlx_compile_enabled)
        self.start_layer = start_layer
        self.end_layer = end_layer
        self.num_layers = stage.num_layers
        self.hidden_size = stage.hidden_size
        self.vocab_size = stage.vocab_size
        self.quantize_bits = int(quant_cfg["bits"]) if (isinstance(quant_cfg, dict) and "bits" in quant_cfg) else int(quantize_bits)
        self.tp_size = active_tp
        self.tp_backend = tp_backend
        self._tp_group = tp_group
        self.mtp_config = detect_native_mtp_config(model_dir)
        self.mtp_head = None
        if stage.is_last and self.mtp_config is not None:
            try:
                self.mtp_head = NativeMTPDraftHeadMLX.try_load(model_dir, stage, full_model, config)
            except Exception:
                self.mtp_head = None
        self.eagle3_tap_layers = [int(i) for i in eagle3_tap_layers] if eagle3_tap_layers else []
        self._local_tap_indices = {
            g - start_layer: g for g in self.eagle3_tap_layers if start_layer <= g < end_layer
        }
        if self.mtp_head is not None and stage.layers:
            self._local_tap_indices[len(stage.layers) - 1] = end_layer - 1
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

    def save_prefix(self, session_id: str, prefix_id: str) -> bool:
        if self._prefix_cache_cap <= 0 or not prefix_id:
            return False
        self._flush_session_pools(session_id)
        cache = self.sessions.get(session_id)
        if not cache:
            return False
        seq_len = _cache_offset(cache, self._seq_lens.get(session_id, 0))
        if seq_len <= 0:
            return False
        cloned = _clone_mlx_cache(cache)
        if cloned is None:
            return False
        exact_only = bool(
            (self.model is not None and self.model.has_linear_layers)
            or any(ArraysCache is not None and isinstance(c, ArraysCache) for c in cache)
        )
        self._prefix_cache[prefix_id] = (seq_len, exact_only, cloned)
        self._prefix_cache.move_to_end(prefix_id)
        while len(self._prefix_cache) > self._prefix_cache_cap:
            self._prefix_cache.popitem(last=False)
        return True

    def restore_prefix(self, session_id: str, prefix_id: str, prefix_len: Optional[int] = None) -> bool:
        if self._prefix_cache_cap <= 0 or not prefix_id:
            return False
        entry = self._prefix_cache.get(prefix_id)
        if entry is None:
            return False
        saved_len, exact_only, snap = entry
        target_len = saved_len if prefix_len is None else int(prefix_len)
        if target_len <= 0 or target_len > saved_len:
            return False
        if exact_only and target_len != saved_len:
            return False
        self._prefix_cache.move_to_end(prefix_id)
        self._flush_session_pools(session_id)
        restored = _clone_mlx_cache(snap, trim_to=target_len)
        if restored is None:
            return False
        self.sessions[session_id] = restored
        self._seq_lens[session_id] = target_len
        self._hybrid_snapshots.pop(session_id, None)
        return True

    def _attach_mtp_draft(
        self,
        rep_meta: dict[str, Any],
        session_id: str,
        meta: dict[str, Any],
        base_pos: int,
        emitted_tokens: List[int],
        captured_taps: Dict[int, mx.array],
        draft_base_pos: Optional[int] = None,
    ) -> None:
        if self.mtp_head is None or not emitted_tokens:
            return
        tree_cfg = meta.get("eagle3_tree")
        eagle_k = int(meta.get("eagle3_k") or 0)
        lookahead_k = max(0, min(4, int(meta.get("eagle3_lookahead_k") or 0)))
        if not tree_cfg and eagle_k <= 0:
            return
        h_last = captured_taps.get(self.end_layer - 1)
        if h_last is None:
            return
        if base_pos == 0 and meta.get("eagle3_prompt_tail") is not None:
            shifted = [int(x) for x in meta["eagle3_prompt_tail"]] + [int(emitted_tokens[0])]
        else:
            shifted = [int(x) for x in emitted_tokens]
        eos_raw = meta.get("eos_token_ids")
        eos_set = set(int(x) for x in eos_raw) if eos_raw else None
        if isinstance(tree_cfg, dict):
            tr = self.mtp_head.ingest_and_draft_tree(
                session_id,
                h_last[:, : len(shifted), :],
                shifted,
                width=int(tree_cfg.get("width", 3)),
                depth=int(tree_cfg.get("depth", 5)),
                max_nodes=int(tree_cfg.get("max_nodes", 16)),
                eos_token_ids=eos_set,
            )
            if tr is not None:
                rep_meta["next_tree_tokens"] = tr["tokens"]
                rep_meta["next_tree_parents"] = tr["parents"]
                rep_meta["next_draft_ids"] = tr["top_chain"]
                rep_meta["next_tree_prob"] = tr["top_prob"]
            return
        total_k = eagle_k + lookahead_k
        adaptive = bool(meta.get("eagle3_adaptive", os.environ.get("USWARM_ADAPTIVE_DRAFT", "1").strip().lower() not in ("0", "false", "no", "off")))
        min_p = float(meta.get("eagle3_min_prob", 0.25)) if adaptive else 0.0
        max_k_ext = (min(10, int(meta.get("eagle3_max_k", eagle_k + 4))) + lookahead_k) if adaptive else total_k
        temperature = float(meta.get("temperature", 0.0))
        top_p = float(meta.get("top_p", 1.0))
        seed = meta.get("seed")
        eff_draft_base = int(draft_base_pos) if draft_base_pos is not None else (base_pos + len(emitted_tokens))
        drafts = self.mtp_head.ingest_and_draft(
            session_id,
            h_last[:, : len(shifted), :],
            shifted,
            k=total_k,
            eos_token_ids=eos_set,
            min_prob=min_p,
            max_k=max_k_ext,
            temperature=temperature,
            top_p=top_p,
            seed=seed,
            base_position=eff_draft_base,
        )
        if drafts:
            if lookahead_k > 0 and len(drafts) > eagle_k:
                split_at = max(eagle_k, len(drafts) - lookahead_k)
                rep_meta["next_draft_ids"] = drafts[:split_at]
                rep_meta["next_lookahead_ids"] = drafts[split_at:]
            else:
                rep_meta["next_draft_ids"] = drafts

    def _replay_hybrid_accepted(self, cache: List[Any], x_acc: mx.array) -> None:
        """Replay ONLY accepted tokens after restoring a pre-verify `ArraysCache` snapshot."""
        if self.model is None or int(x_acc.shape[1]) <= 0:
            return
        replay_out = self.model(x_acc, cache, skip_lm_head=True)
        if self.tp_size > 1 and cache:
            last_c = cache[-1]
            if hasattr(last_c, "keys") and last_c.keys is not None and hasattr(mx, "depends"):
                last_c.keys = mx.depends(last_c.keys, replay_out)
        to_eval: List[mx.array] = [replay_out]
        to_eval.extend(_hybrid_cache_arrays(cache))
        to_eval.extend(_lazy_cache_metadata_arrays(cache))
        mx.eval(*to_eval)

    def truncate(self, session_id: str, new_len: int) -> dict[str, Any]:
        if self.mtp_head is not None:
            self.mtp_head.truncate(session_id, new_len)
        self._flush_session_pools(session_id)
        cache = self.sessions.get(session_id)
        if not cache:
            self._hybrid_snapshots.pop(session_id, None)
            return {"session_id": session_id, "seq_len": 0}
        cur = _cache_offset(cache, self._seq_lens.get(session_id, 0))
        if new_len < 0 or new_len > cur:
            raise ValueError(f"Invalid truncate new_len={new_len} for seq_len={cur}")
        trim = cur - new_len
        has_hybrid = (self.model is not None and self.model.has_linear_layers) or _has_hybrid_caches(cache)
        if trim > 0:
            handled_hybrid = False
            if has_hybrid:
                hist = self._hybrid_snapshots.get(session_id) or []
                match_idx: Optional[int] = None
                for idx in range(len(hist) - 1, -1, -1):
                    if hist[idx][0] <= new_len:
                        match_idx = idx
                        break
                if match_idx is not None:
                    s_base, _s_end, s_snap, s_x = hist[match_idx]
                    _restore_hybrid_caches(cache, s_snap)
                    trim_to_base = cur - s_base
                    if trim_to_base > 0:
                        for c in cache:
                            if hasattr(c, "trim") and callable(c.trim):
                                c.trim(trim_to_base)
                    replay_len = new_len - s_base
                    if replay_len > 0 and s_x is not None and self.model is not None:
                        x_acc = s_x[:, :replay_len]
                        self._replay_hybrid_accepted(cache, x_acc)
                        self._hybrid_snapshots[session_id] = hist[:match_idx] + [(s_base, new_len, s_snap, x_acc)]
                    else:
                        rem = hist[:match_idx]
                        if rem:
                            self._hybrid_snapshots[session_id] = rem
                        else:
                            self._hybrid_snapshots.pop(session_id, None)
                    handled_hybrid = True
                else:
                    self._hybrid_snapshots.pop(session_id, None)
            if not handled_hybrid:
                for c in cache:
                    if hasattr(c, "trim") and callable(c.trim):
                        c.trim(trim)
        elif has_hybrid:
            hist = self._hybrid_snapshots.get(session_id)
            if hist:
                kept = [e for e in hist if e[0] < new_len]
                if kept:
                    self._hybrid_snapshots[session_id] = kept
                else:
                    self._hybrid_snapshots.pop(session_id, None)
        self._seq_lens[session_id] = new_len
        return {"session_id": session_id, "seq_len": _cache_offset(cache, new_len)}

    def compact_tree(self, session_id: str, base_len: int, keep_indices: List[int]) -> dict[str, Any]:
        """Compact KV & hybrid `ArraysCache` after a multi-branch tree verification, retaining only `keep_indices`."""
        self._flush_session_pools(session_id)
        cache = self.sessions.get(session_id)
        if not cache:
            self._hybrid_snapshots.pop(session_id, None)
            return {"session_id": session_id, "seq_len": 0}
        new_len = base_len + len(keep_indices)
        # Fast path: contiguous prefix `[0, 1, ..., r-1]` delegates to truncate() (handles both KV & hybrid rollback!).
        if keep_indices == list(range(len(keep_indices))):
            return self.truncate(session_id, new_len)

        has_hybrid = (self.model is not None and self.model.has_linear_layers) or _has_hybrid_caches(cache)
        if has_hybrid:
            cur = _cache_offset(cache, self._seq_lens.get(session_id, 0))
            hist = self._hybrid_snapshots.get(session_id) or []
            match_idx: Optional[int] = None
            for idx in range(len(hist) - 1, -1, -1):
                if hist[idx][0] == base_len:
                    match_idx = idx
                    break
            if match_idx is None:
                for idx in range(len(hist) - 1, -1, -1):
                    if hist[idx][0] <= base_len:
                        match_idx = idx
                        break
            if match_idx is not None:
                s_base, _s_end, s_snap, s_x = hist[match_idx]
                _restore_hybrid_caches(cache, s_snap)
                trim_to_base = cur - s_base
                if trim_to_base > 0:
                    for c in cache:
                        if hasattr(c, "trim") and callable(c.trim):
                            c.trim(trim_to_base)
                if keep_indices and s_x is not None and self.model is not None:
                    idx_arr = mx.array([int(i) for i in keep_indices], dtype=mx.int32)
                    x_win = mx.take(s_x, idx_arr, axis=1)
                    self._replay_hybrid_accepted(cache, x_win)
                    self._hybrid_snapshots[session_id] = hist[:match_idx] + [(s_base, new_len, s_snap, x_win)]
                else:
                    rem = hist[:match_idx]
                    if rem:
                        self._hybrid_snapshots[session_id] = rem
                    else:
                        self._hybrid_snapshots.pop(session_id, None)
                self._seq_lens[session_id] = new_len
                return {"session_id": session_id, "seq_len": _cache_offset(cache, new_len)}

        gather_idx = mx.array([base_len + int(i) for i in keep_indices], dtype=mx.int32)
        for c in cache:
            if hasattr(c, "keys") and c.keys is not None and c.values is not None:
                if isinstance(c.keys, tuple) and isinstance(c.values, tuple):
                    for tk in c.keys:
                        tk[..., base_len:new_len, :] = tk[..., gather_idx, :]
                    for tv in c.values:
                        tv[..., base_len:new_len, :] = tv[..., gather_idx, :]
                else:
                    c.keys[..., base_len:new_len, :] = c.keys[..., gather_idx, :]
                    c.values[..., base_len:new_len, :] = c.values[..., gather_idx, :]
                c.offset = new_len
        self._seq_lens[session_id] = new_len
        return {"session_id": session_id, "seq_len": new_len}

    def close(self, session_id: str, save_prefix_id: Optional[str] = None) -> dict[str, Any]:
        if save_prefix_id:
            try:
                self.save_prefix(session_id, str(save_prefix_id))
            except Exception:
                pass
        if self.mtp_head is not None:
            self.mtp_head.close(session_id)
        self._flush_session_pools(session_id)
        self.sessions.pop(session_id, None)
        self._seq_lens.pop(session_id, None)
        self._hybrid_snapshots.pop(session_id, None)
        self._last_spec_missed.pop(session_id, None)
        return {"session_id": session_id, "closed": True}

    def forward(self, meta: dict[str, Any], payload: bytes) -> Tuple[dict[str, Any], bytes]:
        if self.model is None:
            raise RuntimeError("Stage model is not open")
        session_id = str(meta["session_id"])
        prefix_restore = meta.get("prefix_restore")
        if isinstance(prefix_restore, dict):
            ok = self.restore_prefix(
                session_id,
                str(prefix_restore.get("prefix_id") or ""),
                prefix_restore.get("prefix_len"),
            )
            if not ok:
                return (
                    {
                        "session_id": session_id,
                        "prefix_miss": True,
                        "sampled": bool(self.model.is_last),
                        "tokens": [],
                        "accepted_count": 0,
                        "cache_len": 0,
                    },
                    b"",
                )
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

        prefill_only = bool(meta.get("prefill_only"))
        draft_ids = meta.get("draft_ids")
        tree_tokens = meta.get("tree_tokens")
        tree_parents = meta.get("tree_parents")
        s_pos = int(meta.get("sample_pos", -1))
        if s_pos >= seq_len or s_pos < -seq_len:
            s_pos = -1

        # Snapshot immutable `ArraysCache` refs BEFORE any speculative chain/tree/lookahead/decoy pass
        # so hybrid Gated DeltaNet models (Qwen3.5/Qwen4) roll back cleanly on rejected tokens!
        has_hybrid = self.model.has_linear_layers or _has_hybrid_caches(cache)
        if has_hybrid:
            has_decoy_suffix = base_pos == 0 and seq_len > 1 and s_pos != -1 and s_pos != (seq_len - 1)
            may_rollback = bool(
                meta.get("lookahead")
                or draft_ids is not None
                or tree_parents is not None
                or tree_tokens is not None
                or (seq_len > 1 and base_pos > 0 and not prefill_only)
                or has_decoy_suffix
            )
            if may_rollback:
                entry = (base_pos, base_pos + seq_len, _snapshot_hybrid_caches(cache), x)
                if meta.get("lookahead"):
                    hist = self._hybrid_snapshots.setdefault(session_id, [])
                    hist.append(entry)
                    if len(hist) > 4:
                        del hist[:-4]
                else:
                    self._hybrid_snapshots[session_id] = [entry]
            else:
                self._hybrid_snapshots.pop(session_id, None)

        custom_mask = None
        if tree_parents is not None and len(tree_parents) == seq_len:
            mask_bool = build_tree_mask_numpy(tree_parents, base_pos)
            custom_mask = mx.array(mask_bool)

        captured_taps: Dict[int, mx.array] = {}
        # Final-token-only lm_head on ordinary final prefill chunks (taps still capture full [1, S, H] first!).
        single_token_lm_head = bool(
            self.model.is_last
            and not prefill_only
            and seq_len > 1
            and draft_ids is None
            and tree_tokens is None
            and tree_parents is None
        )
        out = self.model(
            x,
            cache,
            custom_mask=custom_mask,
            tap_local_indices=(self._local_tap_indices if self._local_tap_indices else None),
            captured_taps=captured_taps,
            skip_lm_head=prefill_only,
            lm_head_pos=(s_pos if single_token_lm_head else None),
        )

        # Keep distributed TP all-reduce ops synchronized with the last cache tensor (EXO tensor.py pattern).
        if self.tp_size > 1 and cache:
            last_c = cache[-1]
            if hasattr(last_c, "keys") and last_c.keys is not None and hasattr(mx, "depends"):
                last_c.keys = mx.depends(last_c.keys, out)

        end_pos = base_pos + seq_len
        self._seq_lens[session_id] = end_pos
        cur_cache_len = _cache_offset(cache, end_pos)
        lazy_meta = _lazy_cache_metadata_arrays(cache)
        if lazy_meta:
            _mlx_async_eval(*lazy_meta)
        if meta.get("save_prefix_id"):
            self.save_prefix(session_id, str(meta["save_prefix_id"]))

        if not self.model.is_last:
            noise_std = float(meta.get("privacy_noise_std") or 0.0)
            if self.model.is_first and noise_std > 0.0:
                noise_std = min(noise_std, 0.1)
                h_f = out.astype(mx.float32)
                rms = mx.sqrt(mx.mean(h_f * h_f, axis=-1, keepdims=True) + mx.array(1e-6, dtype=mx.float32))
                out = (h_f + mx.random.normal(h_f.shape, dtype=mx.float32) * (mx.array(noise_std, dtype=mx.float32) * rms)).astype(out.dtype)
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

        if prefill_only:
            # Overlap GPU execution of chunked prefill with network reception of the next chunk.
            _mlx_async_eval(out)
            return (
                {
                    "session_id": session_id,
                    "sampled": False,
                    "prefill_only": True,
                    "tokens": [],
                    "cache_len": cur_cache_len,
                },
                b"",
            )

        temperature = float(meta.get("temperature", 0.0))
        top_p = float(meta.get("top_p", 1.0))
        seed = meta.get("seed")

        if tree_tokens is not None and tree_parents is not None:
            result = _mlx_verify_speculative_tree(
                out[0],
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
            result = _mlx_verify_speculative(
                out[0],
                draft_ids=draft_ids,
                temperature=temperature,
                top_p=top_p,
                seed=seed,
                base_position=base_pos,
            )
            self._last_spec_missed[session_id] = int(result.get("accepted_count", 0)) < len(draft_ids)
            rep_meta = {
                "session_id": session_id,
                "sampled": True,
                "cache_len": cur_cache_len,
                **result,
            }
            self._attach_mtp_draft(
                rep_meta,
                session_id,
                meta,
                base_pos,
                result["tokens"],
                captured_taps,
                draft_base_pos=base_pos + len(result["tokens"]),
            )
            return rep_meta, b""

        logits_pos = 0 if single_token_lm_head else s_pos
        row_logits = out[0, logits_pos, :]
        top_prob_val: Optional[float] = None
        alt_tok_val: Optional[int] = None
        top1_tok_cached: Optional[int] = None
        if meta.get("return_top_prob"):
            lg_f = row_logits.astype(mx.float32)
            lse = mx.logsumexp(lg_f, axis=-1)
            top_idx = mx.argpartition(-lg_f, kth=1)[:2]
            top_v = lg_f[top_idx]
            mx.eval(top_idx, top_v, lse)
            v0, v1 = float(top_v[0].item()), float(top_v[1].item())
            i0, i1 = int(top_idx[0].item()), int(top_idx[1].item())
            if v0 >= v1:
                top1_tok_cached, alt_tok_val, best_v = i0, i1, v0
            else:
                top1_tok_cached, alt_tok_val, best_v = i1, i0, v1
            top_prob_val = float(math.exp(best_v - float(lse.item())))
        sample_position = base_pos + (s_pos if s_pos >= 0 else seq_len + s_pos)
        if temperature <= 0.0:
            tok = top1_tok_cached if top1_tok_cached is not None else _mlx_sample_token(row_logits, temperature=0.0)
        else:
            tok = _mlx_sample_token(
                row_logits,
                temperature=temperature,
                top_p=top_p,
                seed=seed,
                position=sample_position,
            )
        self._last_spec_missed[session_id] = False
        rep_meta: dict[str, Any] = {
            "session_id": session_id,
            "sampled": True,
            "tokens": [tok],
            "accepted_count": 0,
            "cache_len": cur_cache_len,
        }
        if top_prob_val is not None:
            rep_meta["top_prob"] = top_prob_val
        if alt_tok_val is not None:
            rep_meta["alt_token"] = alt_tok_val
        draft_base = (s_pos + 1) if (base_pos == 0 and s_pos >= 0) else (cur_cache_len if base_pos == 0 else base_pos + 1)
        self._attach_mtp_draft(
            rep_meta,
            session_id,
            meta,
            base_pos,
            [tok],
            captured_taps,
            draft_base_pos=draft_base,
        )
        return rep_meta, b""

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
            self._hybrid_snapshots.pop(sid, None)
        lazy_meta = _lazy_cache_metadata_arrays(batch_caches)
        if lazy_meta:
            _mlx_async_eval(*lazy_meta)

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
        positions = [max(0, self._seq_lens.get(sid, 1) - 1) for sid in session_ids]
        tok_list, _ = _mlx_sample_tokens_2d(
            out[:, -1, :],
            temperatures=temps,
            top_ps=top_ps,
            seeds=seeds,
            positions=positions,
            return_probs=False,
        )
        return ({"session_ids": session_ids, "sampled": True, "tokens": tok_list}, b"")

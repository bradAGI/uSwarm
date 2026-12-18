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

import collections
import contextlib
import copy
import importlib
import inspect
import json
import math
import os
import threading
import time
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
    _sample_rows_gpu,
    decode_mxfp8_numpy,
    encode_mxfp8_numpy,
    sample_token_from_logits,
    sample_token_from_logits_gpu,
    verify_speculative_logits,
    verify_speculative_logits_gpu,
    verify_speculative_tree_gpu,
)
from eagle3 import (
    Eagle3DraftHead,
    NativeMTPDraftHead,
    default_eagle3_tap_layers,
    discover_eagle3_repo,
    download_eagle3_repo,
    load_speculative_head,
)
from fused_quant import (
    _TritonInt4Linear,
    causal_conv1d_triton_stats,
    gated_delta_rule_triton_stats,
    install_triton_causal_conv1d,
    install_triton_gated_delta_rule,
    patch_stage_fast_paths,
    patch_transformers_causal_conv1d,
    patch_transformers_gated_delta_rule,
    try_make_fused_linear,
)

# Register pure-Triton causal_conv1d + GatedDeltaNet before any HF hybrid linear-attention module is imported.
install_triton_causal_conv1d()
install_triton_gated_delta_rule()
from speculative import (
    build_tree_mask_numpy,
    detect_native_mtp_config,
    tree_depths,
    verify_speculative_tree,
)


def resolve_device(device: str = "auto") -> torch.device:
    if device != "auto":
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _cuda_free_and_total_mb(device: torch.device) -> Tuple[int, int]:
    """Return `(free_vram_mb, total_vram_mb)` across visible CUDA/ROCm GPU(s) for `device`."""
    if device.type != "cuda":
        return 0, 0
    indices = [device.index] if device.index is not None else list(range(torch.cuda.device_count()))
    free_bytes = 0
    total_bytes = 0
    for i in indices:
        dev_total = int(torch.cuda.get_device_properties(i).total_memory)
        total_bytes += dev_total
        try:
            dev_free, _ = torch.cuda.mem_get_info(i)
            free_bytes += max(0, int(dev_free))
        except Exception:
            free_bytes += dev_total
    return int(free_bytes // (1024 * 1024)), int(total_bytes // (1024 * 1024))


def _check_cuda_headroom_before_load(layer_devices: List[torch.device]) -> None:
    """Fail fast with an actionable message if another process is already occupying a target GPU."""
    seen: set[int] = set()
    for d in layer_devices:
        if d.type != "cuda":
            continue
        idx = int(d.index) if d.index is not None else int(torch.cuda.current_device())
        if idx in seen:
            continue
        seen.add(idx)
        try:
            free_b, total_b = torch.cuda.mem_get_info(idx)
            own_reserved_b = int(torch.cuda.memory_reserved(idx))
        except Exception:
            continue
        other_used_b = max(0, int(total_b) - int(free_b) - own_reserved_b)
        if int(free_b) < 1536 * 1024 * 1024 and other_used_b > int(total_b) * 0.5:
            free_gb = free_b / (1024 ** 3)
            total_gb = total_b / (1024 ** 3)
            other_gb = other_used_b / (1024 ** 3)
            raise RuntimeError(
                f"Not enough free GPU memory on GPU {idx} ({free_gb:.1f} GB free of {total_gb:.1f} GB — "
                f"{other_gb:.1f} GB is already in use by another engine or process, such as Radiance, vLLM, or Ollama). "
                "Stop that engine or unload its model before starting a GPU Pool."
            )


def _format_gpu_names(names: List[str]) -> str:
    counts: Dict[str, int] = {}
    for raw in names:
        clean = str(raw or "").strip()
        if not clean:
            continue
        counts[clean] = counts.get(clean, 0) + 1
    return " + ".join(f"{c}x {n}" if c > 1 else n for n, c in counts.items())


def _gpu_bw_gbps(name: str) -> float:
    low = name.lower()
    if any(k in low for k in ("h100", "h200", "b200", "mi300", "mi325")):
        return 3000.0
    if any(k in low for k in ("5090", "a100", "mi250")):
        return 1600.0
    if any(k in low for k in ("4090", "3090", "7900 xtx", "a6000", "l40")):
        return 950.0
    if any(k in low for k in ("4080", "3080", "7900 xt", "4070 ti")):
        return 700.0
    return 400.0


def _detect_torch_device_profile(device: torch.device) -> Tuple[str, int, float]:
    """Return `(device_label, vram_mb, estimated_bandwidth_gbps)` for proportional layer splitting.

    Automatically aggregates VRAM across all visible GPUs on multi-GPU rigs (e.g. 2x RTX 3090 or
    mixed RTX 3090 + RTX 5090) when `device` is unqualified (`cuda` without an explicit index).
    """
    if device.type == "cuda":
        n_gpus = torch.cuda.device_count() if device.index is None else 1
        indices = list(range(n_gpus)) if device.index is None else [device.index]
        props = [torch.cuda.get_device_properties(i) for i in indices]
        names = [p.name for p in props]
        mems = [int(p.total_memory) for p in props]
        vram_mb = int(sum(mems) // (1024 * 1024))
        is_rocm = bool(getattr(torch.version, "hip", None))
        desc = _format_gpu_names(names)
        label = f"amd-rocm:{desc}" if is_rocm else f"nvidia-cuda:{desc}"
        total_mem = max(1, sum(mems))
        bw = sum(_gpu_bw_gbps(n) * (m / total_mem) for n, m in zip(names, mems))
        return label, vram_mb, bw
    if device.type == "mps":
        return "apple-mps", 16384, 350.0
    return "cpu", 4096, 50.0


def _resolve_stage_layer_devices(device: torch.device, num_stage_layers: int) -> List[torch.device]:
    """Shard stage layers proportionally to each visible CUDA GPU's VRAM on multi-GPU rigs.

    When running under distributed Tensor Parallelism (`WORLD_SIZE > 1` via `torchrun`), pins every
    layer on this rank to its dedicated local GPU (`cuda:{LOCAL_RANK}`) so ranks shard layers in
    parallel instead of duplicating across GPUs.
    """
    if num_stage_layers <= 0:
        return []
    if device.type == "cuda":
        world_size = int(os.environ.get("WORLD_SIZE", "1") or "1")
        if world_size > 1:
            local_rank = int(os.environ.get("LOCAL_RANK", "0") or "0")
            if local_rank < torch.cuda.device_count():
                return [torch.device(f"cuda:{local_rank}")] * num_stage_layers
        if device.index is None:
            total_gpus = torch.cuda.device_count()
            n_gpus = min(total_gpus, num_stage_layers)
            if n_gpus > 1:
                weights = [max(1, int(torch.cuda.get_device_properties(i).total_memory)) for i in range(n_gpus)]
                total_w = sum(weights)
                counts = [max(1, int(round(num_stage_layers * (w / total_w)))) for w in weights]
                while sum(counts) > num_stage_layers:
                    idx = max(range(n_gpus), key=lambda k: (counts[k] - 1, -weights[k]))
                    counts[idx] -= 1
                while sum(counts) < num_stage_layers:
                    idx = max(range(n_gpus), key=lambda k: weights[k] / max(1, counts[k]))
                    counts[idx] += 1
                out: List[torch.device] = []
                for idx, cnt in enumerate(counts):
                    out.extend([torch.device(f"cuda:{idx}")] * cnt)
                return out
    return [device] * num_stage_layers


def _move_to_device(obj: Any, device: torch.device) -> Any:
    if obj is None:
        return None
    if isinstance(obj, torch.Tensor):
        return obj if obj.device == device else obj.to(device=device, non_blocking=True)
    if isinstance(obj, tuple):
        return tuple(_move_to_device(x, device) for x in obj)
    return obj


def resolve_dtype(config: Any, device: torch.device, dtype: str = "auto") -> torch.dtype:
    if dtype != "auto":
        return {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[dtype.lower()]
    cfg_dtype = getattr(config, "dtype", None) or getattr(config, "torch_dtype", None)
    if isinstance(cfg_dtype, str):
        cfg_dtype = getattr(torch, cfg_dtype, None)
    chosen = cfg_dtype if isinstance(cfg_dtype, torch.dtype) else (torch.bfloat16 if device.type in ("cuda", "mps") else torch.float32)
    # Pre-Ampere NVIDIA GPUs (T4 sm_75, RTX 2080 Ti sm_75, V100 sm_70) lack hardware BF16 Tensor Cores;
    # PyTorch 2.x's is_bf16_supported() returns True via slow FP32 emulation (~5-8x slower!), so check sm < 8.0!
    if device.type == "cuda" and chosen == torch.bfloat16 and not getattr(torch.version, "hip", None):
        try:
            major, _minor = torch.cuda.get_device_capability(device)
            if major < 8:
                return torch.float16
        except Exception:
            pass
    return chosen


class StaticStageKVCache:
    """Preallocated per-session KV + optional hybrid DeltaNet static cache with O(1) attention truncate,
    optional 8-bit FP8/INT8 KV storage, speculative rollback history for linear layers, and slab pooling.
    """

    def __init__(
        self,
        num_layers: int,
        num_kv_heads: int,
        max_seq_len: int,
        head_dim: int,
        device: torch.device,
        dtype: torch.dtype,
        layer_devices: Optional[List[torch.device]] = None,
        kv_bits: int = 0,
        linear_specs: Optional[Dict[int, Tuple[int, int, int, int, int]]] = None,
    ) -> None:
        self.num_layers = num_layers
        self.max_seq_len = max_seq_len
        self.seq_len = 0
        self.compute_dtype = dtype
        self.kv_bits = 8 if int(kv_bits) == 8 else 0
        self._write_pos: Optional[torch.Tensor] = None
        self._write_pos_by_dev: Dict[torch.device, torch.Tensor] = {}
        self._end_pos = 0
        devs = layer_devices if (layer_devices and len(layer_devices) == num_layers) else [device] * num_layers
        self.layer_devices = devs
        self.linear_specs: Dict[int, Tuple[int, int, int, int, int]] = dict(linear_specs or {})
        self.has_linear: bool = bool(self.linear_specs)

        # Static per-layer DeltaNet buffers for hybrid Qwen models (`linear_attention` layers need no KV cache!)
        self.conv_states: List[Optional[torch.Tensor]] = [None] * num_layers
        self.recurrent_states: List[Optional[torch.Tensor]] = [None] * num_layers
        self.conv_has_prev: List[bool] = [False] * num_layers
        self.rec_has_prev: List[bool] = [False] * num_layers
        self._record_past: bool = False
        self._rec_steps: int = 0
        self._conv_history: Dict[int, torch.Tensor] = {}
        self._rec_history: Dict[int, List[torch.Tensor]] = {}

        for l_idx, spec in self.linear_specs.items():
            conv_dim, conv_k, n_vh, dk, dv = spec
            ldev = devs[l_idx]
            self.conv_states[l_idx] = torch.zeros((1, conv_dim, conv_k), device=ldev, dtype=dtype)
            self.recurrent_states[l_idx] = torch.zeros((1, n_vh, dk, dv), device=ldev, dtype=torch.float32)

        if self.kv_bits == 8:
            use_fp8 = hasattr(torch, "float8_e4m3fn") and all(_cuda_supports_fp8(d) for d in set(devs))
            self.kv_mode = "fp8" if use_fp8 else "int8"
            self.kv_dtype = torch.float8_e4m3fn if use_fp8 else torch.int8
            self._kv_max_q = 448.0 if use_fp8 else 127.0
            self.k_cache: List[Optional[torch.Tensor]] = [
                None if i in self.linear_specs else torch.empty((1, num_kv_heads, max_seq_len, head_dim), device=devs[i], dtype=self.kv_dtype)
                for i in range(num_layers)
            ]
            self.v_cache: List[Optional[torch.Tensor]] = [
                None if i in self.linear_specs else torch.empty((1, num_kv_heads, max_seq_len, head_dim), device=devs[i], dtype=self.kv_dtype)
                for i in range(num_layers)
            ]
            self.k_scale: Optional[List[Optional[torch.Tensor]]] = [
                None if i in self.linear_specs else torch.empty((1, num_kv_heads, max_seq_len, 1), device=devs[i], dtype=torch.float16)
                for i in range(num_layers)
            ]
            self.v_scale: Optional[List[Optional[torch.Tensor]]] = [
                None if i in self.linear_specs else torch.empty((1, num_kv_heads, max_seq_len, 1), device=devs[i], dtype=torch.float16)
                for i in range(num_layers)
            ]
        else:
            self.kv_mode = "bf16" if dtype == torch.bfloat16 else "fp16"
            self.kv_dtype = dtype
            self._kv_max_q = 0.0
            self.k_cache = [
                None if i in self.linear_specs else torch.empty((1, num_kv_heads, max_seq_len, head_dim), device=devs[i], dtype=dtype)
                for i in range(num_layers)
            ]
            self.v_cache = [
                None if i in self.linear_specs else torch.empty((1, num_kv_heads, max_seq_len, head_dim), device=devs[i], dtype=dtype)
                for i in range(num_layers)
            ]
            self.k_scale = None
            self.v_scale = None

    def reset(self) -> None:
        self.seq_len = 0
        self._record_past = False
        self._rec_steps = 0
        self._conv_history.clear()
        self._rec_history.clear()
        for l_idx in self.linear_specs:
            cs = self.conv_states[l_idx]
            rs = self.recurrent_states[l_idx]
            if cs is not None:
                cs.zero_()
            if rs is not None:
                rs.zero_()
            self.conv_has_prev[l_idx] = False
            self.rec_has_prev[l_idx] = False

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return self.seq_len

    def prepare_step(self, cache_position: torch.Tensor, end_pos: int) -> None:
        self._write_pos = cache_position
        self._write_pos_by_dev = {cache_position.device: cache_position}
        self._end_pos = end_pos

    # --- Linear-attention (GatedDeltaNet) cache interface ---
    def get_conv_state(self, layer_idx: int, state_idx: int = 0) -> Optional[torch.Tensor]:
        if state_idx != 0 or not self.conv_has_prev[layer_idx]:
            return None
        return self.conv_states[layer_idx]

    def get_recurrent_state(self, layer_idx: int, state_idx: int = 0) -> Optional[torch.Tensor]:
        if state_idx != 0 or not self.rec_has_prev[layer_idx]:
            return None
        return self.recurrent_states[layer_idx]

    def is_recording_past(self, layer_idx: int = 0) -> bool:
        return self._record_past

    def get_recurrent_states_to_keep(self, layer_idx: int = 0) -> int:
        return self._rec_steps if self._record_past else 0

    def increase_count(self, layer_idx: int = 0, state_idx: int = 0) -> None:
        return

    def activate_past_recording(self, steps: int = 0) -> None:
        self._record_past = True
        self._rec_steps = int(steps)
        self._conv_history.clear()
        self._rec_history.clear()

    def clear_past_recording(self) -> None:
        self._record_past = False
        self._rec_steps = 0
        self._conv_history.clear()
        self._rec_history.clear()

    def update_conv_state(
        self,
        conv_states: torch.Tensor,
        layer_idx: int,
        state_idx: int = 0,
        conv_kernel_size: Optional[int] = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        st = self.conv_states[layer_idx]
        assert st is not None
        k_sz = int(conv_kernel_size or st.shape[-1])
        if not self.conv_has_prev[layer_idx]:
            self.conv_has_prev[layer_idx] = True
            full = conv_states
            if full.shape[-1] < k_sz:
                full = torch.nn.functional.pad(full, (k_sz - full.shape[-1], 0))
        else:
            full = torch.cat((st, conv_states), dim=-1)
        if self._record_past:
            self._conv_history[layer_idx] = full
        st.copy_(full[..., -k_sz:])
        return full

    def update_recurrent_state(
        self,
        recurrent_states: Any,
        layer_idx: int,
        state_idx: int = 0,
        **kwargs: Any,
    ) -> torch.Tensor:
        rs = self.recurrent_states[layer_idx]
        assert rs is not None
        if isinstance(recurrent_states, list):
            if self._record_past:
                prev = rs.clone() if self.rec_has_prev[layer_idx] else torch.zeros_like(rs)
                self._rec_history[layer_idx] = [prev] + list(recurrent_states)
            last_state = recurrent_states[-1]
        else:
            if self._record_past:
                prev = rs.clone() if self.rec_has_prev[layer_idx] else torch.zeros_like(rs)
                self._rec_history[layer_idx] = [prev, recurrent_states.clone()]
            last_state = recurrent_states
        rs.copy_(last_state)
        self.rec_has_prev[layer_idx] = True
        return rs

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: Optional[dict[str, Any]] = None,
        **extra: Any,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        assert self._write_pos is not None
        kc = self.k_cache[layer_idx]
        vc = self.v_cache[layer_idx]
        assert kc is not None and vc is not None
        dev = kc.device
        wp = self._write_pos_by_dev.get(dev)
        if wp is None:
            wp = self._write_pos.to(device=dev, non_blocking=True)
            self._write_pos_by_dev[dev] = wp
        if self.kv_bits == 8 and self.k_scale is not None and self.v_scale is not None:
            ks_buf = self.k_scale[layer_idx]
            vs_buf = self.v_scale[layer_idx]
            assert ks_buf is not None and vs_buf is not None
            max_q = self._kv_max_q
            ks = (key_states.abs().amax(dim=-1, keepdim=True).float() / max_q).clamp(min=1e-6)
            vs = (value_states.abs().amax(dim=-1, keepdim=True).float() / max_q).clamp(min=1e-6)
            if self.kv_mode == "fp8":
                kq = (key_states.float() / ks).clamp(-max_q, max_q).to(self.kv_dtype)
                vq = (value_states.float() / vs).clamp(-max_q, max_q).to(self.kv_dtype)
            else:
                kq = torch.round(key_states.float() / ks).clamp(-max_q, max_q).to(self.kv_dtype)
                vq = torch.round(value_states.float() / vs).clamp(-max_q, max_q).to(self.kv_dtype)
            kc.view(torch.uint8).index_copy_(2, wp, kq.view(torch.uint8))
            vc.view(torch.uint8).index_copy_(2, wp, vq.view(torch.uint8))
            ks_buf.index_copy_(2, wp, ks.to(torch.float16))
            vs_buf.index_copy_(2, wp, vs.to(torch.float16))
            dt = key_states.dtype
            k_out = kc[:, :, : self._end_pos, :].to(dt) * ks_buf[:, :, : self._end_pos, :].to(dt)
            v_out = vc[:, :, : self._end_pos, :].to(dt) * vs_buf[:, :, : self._end_pos, :].to(dt)
            return k_out, v_out
        kc.index_copy_(2, wp, key_states)
        vc.index_copy_(2, wp, value_states)
        return (
            kc[:, :, : self._end_pos, :],
            vc[:, :, : self._end_pos, :],
        )

    def snapshot_prefix(self, n: int) -> Tuple[Any, ...]:
        # Store prefix snapshots in CPU RAM so multi-turn prefix caching uses 0 MB of GPU VRAM!
        k_s = [None if k is None else k[:, :, :n, :].detach().to(device="cpu").clone() for k in self.k_cache]
        v_s = [None if v is None else v[:, :, :n, :].detach().to(device="cpu").clone() for v in self.v_cache]
        lin_snap = (
            (
                [None if c is None else c.detach().to(device="cpu").clone() for c in self.conv_states],
                [None if r is None else r.detach().to(device="cpu").clone() for r in self.recurrent_states],
                list(self.conv_has_prev),
                list(self.rec_has_prev),
            )
            if self.has_linear
            else None
        )
        if self.kv_bits == 8 and self.k_scale is not None and self.v_scale is not None:
            ks_s = [None if s is None else s[:, :, :n, :].detach().to(device="cpu").clone() for s in self.k_scale]
            vs_s = [None if s is None else s[:, :, :n, :].detach().to(device="cpu").clone() for s in self.v_scale]
            return (k_s, v_s, ks_s, vs_s, lin_snap)
        return (k_s, v_s, None, None, lin_snap)

    def restore_prefix_snap(self, snap: Tuple[Any, ...], target_len: int) -> None:
        if len(snap) >= 5:
            snap_k, snap_v, snap_ks, snap_vs, lin_snap = snap[:5]
        else:
            snap_k, snap_v, snap_ks, snap_vs = snap[:4]
            lin_snap = None
        for l_idx in range(len(self.k_cache)):
            kc = self.k_cache[l_idx]
            vc = self.v_cache[l_idx]
            if kc is not None and vc is not None and snap_k[l_idx] is not None and snap_v[l_idx] is not None:
                ldev = kc.device
                kc[:, :, :target_len, :].copy_(snap_k[l_idx][:, :, :target_len, :].to(device=ldev, non_blocking=True))
                vc[:, :, :target_len, :].copy_(snap_v[l_idx][:, :, :target_len, :].to(device=ldev, non_blocking=True))
                if snap_ks is not None and snap_vs is not None and self.k_scale is not None and self.v_scale is not None:
                    ks_b = self.k_scale[l_idx]
                    vs_b = self.v_scale[l_idx]
                    if ks_b is not None and vs_b is not None:
                        ks_b[:, :, :target_len, :].copy_(snap_ks[l_idx][:, :, :target_len, :].to(device=ldev, non_blocking=True))
                        vs_b[:, :, :target_len, :].copy_(snap_vs[l_idx][:, :, :target_len, :].to(device=ldev, non_blocking=True))
        if lin_snap is not None and self.has_linear:
            s_conv, s_rec, s_chp, s_rhp = lin_snap
            for l_idx in self.linear_specs:
                cs = self.conv_states[l_idx]
                rs = self.recurrent_states[l_idx]
                if cs is not None and s_conv[l_idx] is not None:
                    cs.copy_(s_conv[l_idx].to(device=cs.device, non_blocking=True))
                if rs is not None and s_rec[l_idx] is not None:
                    rs.copy_(s_rec[l_idx].to(device=rs.device, non_blocking=True))
                self.conv_has_prev[l_idx] = bool(s_chp[l_idx])
                self.rec_has_prev[l_idx] = bool(s_rhp[l_idx])
        self.clear_past_recording()
        self.seq_len = target_len

    def truncate(self, new_len: int) -> None:
        if new_len < 0 or new_len > self.seq_len:
            raise ValueError(f"Invalid truncate new_len={new_len} for seq_len={self.seq_len}")
        if new_len == 0:
            self.reset()
            return
        delta = self.seq_len - new_len
        if delta > 0 and self.has_linear:
            for l_idx in self.linear_specs:
                full_c = self._conv_history.get(l_idx)
                cs = self.conv_states[l_idx]
                if full_c is not None and cs is not None:
                    k_sz = int(cs.shape[-1])
                    end_i = int(full_c.shape[-1]) - delta
                    start_i = end_i - k_sz
                    if start_i >= 0 and end_i > start_i:
                        cs.copy_(full_c[..., start_i:end_i])
                hist_r = self._rec_history.get(l_idx)
                rs = self.recurrent_states[l_idx]
                if hist_r and rs is not None:
                    keep_idx = max(0, len(hist_r) - 1 - delta)
                    rs.copy_(hist_r[keep_idx])
        self.clear_past_recording()
        self.seq_len = new_len


@dataclass
class _TorchSession:
    cache: Any  # StaticStageKVCache or DynamicCache
    seq_len: int = 0
    last_spec_missed: bool = False
    pre_lookahead: Optional[Tuple[int, Any]] = None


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


def _patch_qsa_indexer_fast_path(layer: Any) -> bool:
    """Bypass Qwen4ExpTextQSAIndexer's Python/torch.nonzero loop when kv_length fits in the indexer budget.

    Mathematically bit-exact: when `kv_length < (block_topk + 1) * compress_ratio`, every complete
    block and tail token is selected, so `selected_token_mask` equals `visible_token_indices`.
    We still project and record K into `cache.update_indexer` so longer contexts transition seamlessly.
    Bound via `types.MethodType` so `copy.deepcopy(layer)` (e.g. MTP layer cloning) rebinds `self` cleanly.
    """
    import types

    attn = getattr(layer, "self_attn", None)
    indexer = getattr(attn, "indexer", None)
    if indexer is None or getattr(indexer, "_uswarm_fast_qsa", False):
        return False
    block_topk = getattr(indexer, "block_topk", None)
    compress_ratio = getattr(indexer, "compress_ratio", None)
    index_n_heads = getattr(indexer, "index_n_heads", None)
    index_kv_heads = getattr(indexer, "index_kv_heads", None)
    index_head_dim = getattr(indexer, "index_head_dim", None)
    if not all(isinstance(v, int) and v > 0 for v in (block_topk, compress_ratio, index_n_heads, index_kv_heads, index_head_dim)):
        return False

    def _fast_qsa_forward(
        self: Any,
        hidden_states: torch.Tensor,
        position_embeddings: Any,
        attention_mask: torch.Tensor,
        cache: Any = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        if cache is None and "past_key_values" in kwargs:
            cache = kwargs["past_key_values"]
        full_budget_limit = (self.block_topk + 1) * self.compress_ratio
        if attention_mask is not None and attention_mask.shape[-1] < full_budget_limit:
            batch_size, seq_length, _ = hidden_states.shape
            q_dim = self.index_n_heads * self.index_head_dim
            k_dim = self.index_kv_heads * self.index_head_dim
            proj = self.index_qk_proj
            w = getattr(proj, "weight", None)
            if (
                isinstance(proj, nn.Linear)
                and w is not None
                and w.is_floating_point()
                and proj.bias is None
                and w.shape[0] >= q_dim + k_dim
            ):
                token_k = torch.nn.functional.linear(hidden_states, w[q_dim : q_dim + k_dim])
            else:
                qk = proj(hidden_states)
                token_k = qk[..., q_dim : q_dim + k_dim]
            raw_keys = token_k.reshape(batch_size, seq_length, self.index_kv_heads, self.index_head_dim).squeeze(2)
            if cache is not None and hasattr(cache, "update_indexer"):
                cache.update_indexer(raw_keys, self.layer_idx)
            return attention_mask if attention_mask.dtype == torch.bool else (attention_mask == 0)
        return type(self).forward(self, hidden_states, position_embeddings, attention_mask, cache, **kwargs)

    indexer.forward = types.MethodType(_fast_qsa_forward, indexer)
    indexer._uswarm_fast_qsa = True
    return True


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
        if getattr(stage_cfg, "ple_layer_ids", None):
            stage_cfg.ple_layer_ids = [
                int(pid) - start_layer for pid in stage_cfg.ple_layer_ids if start_layer < int(pid) <= end_layer
            ]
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
        # Optional compression mask factory or built-in QSA indexer for Qwen4 indexed/full attention layers.
        inner_mod = importlib.import_module(type(inner).__module__)
        self._create_compression_mask = getattr(inner_mod, "create_compression_mask", None)
        self.has_qsa_indexer: bool = any(
            getattr(getattr(l, "self_attn", None), "indexer", None) is not None for l in self.layers
        )
        # Only `qwen4_exp`'s attention forward takes full [0..end_pos) RoPE tables and slices
        # `[:, -seq_len:, :]` internally; newer `qwen4_moe` expects `seq_len`-sized RoPE tables
        # directly, so passing full `end_pos` RoPE crashes in `apply_rotary_pos_emb`.
        self.qsa_expects_full_rope: bool = False
        if self.has_qsa_indexer:
            for l in self.layers:
                _patch_qsa_indexer_fast_path(l)
                attn = getattr(l, "self_attn", None)
                if getattr(attn, "indexer", None) is not None and not self.qsa_expects_full_rope:
                    mod_name = str(getattr(type(attn), "__module__", "") or "")
                    try:
                        src = inspect.getsource(type(attn).forward)
                        if "-hidden_states.shape[1]" in src or "-seq_len" in src or "-q_len" in src:
                            self.qsa_expects_full_rope = True
                    except Exception:
                        if "qwen4_exp" in mod_name:
                            self.qsa_expects_full_rope = True
        if (callable(self._create_compression_mask) or self.has_qsa_indexer) and any(
            lt in ("full_attention", "indexed_attention") for lt in self.layer_types
        ):
            self.has_indexed_attention = True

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
        self.needs_ple_ids: bool = any(getattr(l, "ple", None) is not None for l in self.layers)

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
                if p == "model.":
                    lm_pref = ""
                elif p.endswith(".model."):
                    lm_pref = p[: -len("model.")]
                else:
                    lm_pref = ""
                tied = bool(getattr(self.config, "tie_word_embeddings", False))
                embed_key = f"{p}embed_tokens.weight"
                lm_key = f"{lm_pref}{lk}"
                if self.is_first and tied and embed_key in tensor_map:
                    mapping[lk] = embed_key
                elif lm_key in tensor_map:
                    mapping[lk] = lm_key
                elif lk in tensor_map:
                    mapping[lk] = lk
                elif tied and embed_key in tensor_map:
                    mapping[lk] = embed_key
                else:
                    raise KeyError(f"Missing checkpoint weight for {lk} (tried {lm_key}, {lk} and {embed_key})")
            elif lk.startswith("layers."):
                rest = lk[len("layers.") :]
                dot = rest.find(".")
                local_idx = int(rest[:dot])
                global_idx = self.start_layer + local_idx
                cand = f"{p}layers.{global_idx}.{rest[dot + 1 :]}"
                if cand in tensor_map:
                    mapping[lk] = cand
        return mapping

    def load_partial_weights(
        self,
        model_dir: Path,
        device: torch.device,
        dtype: torch.dtype,
        layer_devices: Optional[List[torch.device]] = None,
        quantize_bits: int = 0,
        tp_rank: int = 0,
        tp_size: int = 1,
        tp_group: Any = None,
    ) -> int:
        tensor_map = _index_safetensors(model_dir)
        key_map = self._needed_weights(tensor_map)
        ckpt_p = _resolve_ckpt_prefix(tensor_map, self.start_layer, self.ckpt_prefix)
        devs = layer_devices if (layer_devices and len(layer_devices) == len(self.layers)) else [device] * len(self.layers)
        self.layer_devices: List[torch.device] = devs
        self.tail_device: torch.device = devs[-1] if devs else device
        self.prequantized_backend: str = "none"
        self.prequantized_bits: int = 0

        qcfg = getattr(self.config, "quantization_config", None) or {}
        raw_bs = qcfg.get("weight_block_size") if isinstance(qcfg, dict) else None
        default_block_size = (int(raw_bs[0]), int(raw_bs[1])) if (isinstance(raw_bs, (list, tuple)) and len(raw_bs) == 2) else (128, 128)

        def _target_dev(local_key: str) -> torch.device:
            if local_key.startswith("layers."):
                rest = local_key[len("layers.") :]
                idx = int(rest[: rest.find(".")])
                return devs[idx]
            if local_key.startswith(("norm.", "lm_head.", "hyper_connection_mixer.")):
                return self.tail_device
            return devs[0] if devs else device

        # Detect pre-quantized linear layers, 3D fused FP8 MoE experts (Qwen4/Qwen3.8-Flash-Next),
        # and sharded FP8 PLE n-gram tables so we load them straight into compact memory without BF16 explosion!
        prequant_specs: List[Tuple[str, str, str, torch.device, int, int]] = []
        fused_expert_specs: List[Tuple[str, str, torch.device, nn.Module]] = []
        sharded_fp8_embed_specs: List[Tuple[str, str, torch.device, nn.Module]] = []
        handled_local_keys: set[str] = set()
        for local_idx, layer in enumerate(self.layers):
            global_idx = self.start_layer + local_idx
            ldev = devs[local_idx]
            for sub_name, child in list(layer.named_modules()):
                if not sub_name:
                    continue
                local_mod_path = f"layers.{local_idx}.{sub_name}"
                ckpt_mod_path = f"{ckpt_p}layers.{global_idx}.{sub_name}"
                if isinstance(child, nn.Embedding):
                    if f"{ckpt_mod_path}.shard_0.weight" in tensor_map or f"{ckpt_mod_path}.weight_scale" in tensor_map:
                        sharded_fp8_embed_specs.append((local_mod_path, ckpt_mod_path, ldev, child))
                        handled_local_keys.add(f"{local_mod_path}.weight")
                    continue
                if (
                    hasattr(child, "gate_up_proj")
                    and hasattr(child, "down_proj")
                    and hasattr(child, "num_experts")
                    and f"{ckpt_mod_path}.0.gate_proj.weight" in tensor_map
                    and f"{ckpt_mod_path}.0.gate_proj.weight_scale_inv" in tensor_map
                ):
                    fused_expert_specs.append((local_mod_path, ckpt_mod_path, ldev, child))
                    handled_local_keys.add(f"{local_mod_path}.gate_up_proj")
                    handled_local_keys.add(f"{local_mod_path}.down_proj")
                    continue
                if not isinstance(child, nn.Linear):
                    continue
                if f"{ckpt_mod_path}.weight_packed" in tensor_map and f"{ckpt_mod_path}.weight_scale" in tensor_map:
                    prequant_specs.append(("compressed-int4", local_mod_path, ckpt_mod_path, ldev, child.out_features, child.in_features))
                    handled_local_keys.add(f"{local_mod_path}.weight")
                    handled_local_keys.add(f"{local_mod_path}.bias")
                elif f"{ckpt_mod_path}.weight" in tensor_map and f"{ckpt_mod_path}.weight_scale_inv" in tensor_map:
                    prequant_specs.append(("block-fp8", local_mod_path, ckpt_mod_path, ldev, child.out_features, child.in_features))
                    handled_local_keys.add(f"{local_mod_path}.weight")
                    handled_local_keys.add(f"{local_mod_path}.bias")

        for hk in handled_local_keys:
            key_map.pop(hk, None)

        by_shard: Dict[Path, List[Tuple[str, str]]] = {}
        for local_key, ckpt_key in key_map.items():
            by_shard.setdefault(tensor_map[ckpt_key], []).append((local_key, ckpt_key))

        state_dict: Dict[str, torch.Tensor] = {}
        loaded_ckpt: Dict[Tuple[str, torch.device], torch.Tensor] = {}
        loaded_bytes = 0
        # Stream layer weights via CPU when post-load CUDA quantization (4-bit/8-bit) will shrink them,
        # so 16-24 GB consumer GPUs (T4 / RTX 3090 / L4) NEVER OOM holding full 16-bit weights before quantizing!
        stream_quant_via_cpu = (quantize_bits in (4, 8)) and (not prequant_specs) and (not fused_expert_specs) and (device.type == "cuda")
        for shard_path, pairs in by_shard.items():
            with safe_open(str(shard_path), framework="pt", device="cpu") as f:
                for local_key, ckpt_key in pairs:
                    tdev = torch.device("cpu") if (stream_quant_via_cpu and local_key.startswith("layers.")) else _target_dev(local_key)
                    ck = (ckpt_key, tdev)
                    if ck in loaded_ckpt:
                        state_dict[local_key] = loaded_ckpt[ck]
                        continue
                    raw = f.get_tensor(ckpt_key)
                    # Preserve per-tensor checkpoint dtypes (e.g. Qwen4/Qwen3.5 float32 A_log / dt_bias)
                    # while moving weights to `tdev`; only cast when checkpoint is fp32 and target is reduced precision on non-special params.
                    keep_raw_dtype = (not raw.is_floating_point()) or raw.dtype == dtype or ckpt_key.endswith((".A_log", ".dt_bias"))
                    t = raw.to(device=tdev) if keep_raw_dtype else raw.to(device=tdev, dtype=dtype)
                    loaded_ckpt[ck] = t
                    state_dict[local_key] = t
                    loaded_bytes += t.numel() * t.element_size()

        self.load_state_dict(state_dict, strict=False, assign=True)

        # Stream pre-quantized linear layers directly onto their assigned GPUs (one shard opened at a time).
        if prequant_specs:
            open_handles: Dict[Path, Any] = {}
            try:
                def _get_ckpt(ck_name: str) -> torch.Tensor:
                    sp = tensor_map[ck_name]
                    h = open_handles.get(sp)
                    if h is None:
                        # Bound open shard file handles for huge 100+ shard checkpoints like Kimi K2.
                        if len(open_handles) >= 4:
                            old_p, old_h = next(iter(open_handles.items()))
                            old_h.__exit__(None, None, None)
                            del open_handles[old_p]
                        h = safe_open(str(sp), framework="pt", device="cpu")
                        h.__enter__()
                        open_handles[sp] = h
                    return h.get_tensor(ck_name)

                seen_kinds: set[str] = set()
                for kind, local_mod_path, ckpt_mod_path, ldev, out_f, in_f in prequant_specs:
                    bias_key = f"{ckpt_mod_path}.bias"
                    bias_t = _get_ckpt(bias_key).to(device=ldev, dtype=dtype) if bias_key in tensor_map else None
                    if kind == "compressed-int4":
                        w_packed = _get_ckpt(f"{ckpt_mod_path}.weight_packed").to(device=ldev)
                        w_scale = _get_ckpt(f"{ckpt_mod_path}.weight_scale").to(device=ldev, dtype=dtype)
                        zp_key = f"{ckpt_mod_path}.weight_zero_point"
                        w_zp = _get_ckpt(zp_key).to(device=ldev) if zp_key in tensor_map else None
                        shape_key = f"{ckpt_mod_path}.weight_shape"
                        if shape_key in tensor_map:
                            sh = _get_ckpt(shape_key).tolist()
                            if len(sh) == 2:
                                out_f, in_f = int(sh[0]), int(sh[1])
                        qmod: nn.Module = _CompressedInt4Linear(
                            w_packed, w_scale, out_f, in_f, weight_zero_point=w_zp, bias=bias_t
                        )
                        # Promote symmetric compressed-tensors INT4 (e.g. Kimi K2.5 / vLLM INT4) to fused Triton W4A16 on CUDA!
                        if ldev.type == "cuda" and w_zp is None and (in_f % qmod.group_size == 0) and (qmod.group_size % 8 == 0):
                            try:
                                from fused_quant import _TritonInt4Linear, _probe_triton_int4
                                if _probe_triton_int4(ldev):
                                    w_deq = qmod.dequantize_weight(dtype)
                                    tmp_l = nn.Linear(in_f, out_f, bias=bias_t is not None, device=ldev, dtype=dtype)
                                    tmp_l.weight = nn.Parameter(w_deq, requires_grad=False)
                                    if bias_t is not None:
                                        tmp_l.bias = nn.Parameter(bias_t, requires_grad=False)
                                    qmod = _TritonInt4Linear(tmp_l, group_size=qmod.group_size)
                                    del w_deq, tmp_l
                            except Exception:
                                pass
                        loaded_bytes += w_packed.numel() * w_packed.element_size() + w_scale.numel() * w_scale.element_size()
                        if w_zp is not None:
                            loaded_bytes += w_zp.numel() * w_zp.element_size()
                        seen_kinds.add("checkpoint-compressed-int4")
                    else:
                        w_fp8 = _get_ckpt(f"{ckpt_mod_path}.weight")
                        w_sinv = _get_ckpt(f"{ckpt_mod_path}.weight_scale_inv")
                        # Infer block size cleanly when weight_block_size isn't explicitly given.
                        by = default_block_size[0]
                        bx = default_block_size[1]
                        if w_sinv.ndim == 2 and w_sinv.shape[0] > 0 and w_sinv.shape[1] > 0:
                            if math.ceil(w_fp8.shape[0] / by) != w_sinv.shape[0]:
                                by = math.ceil(w_fp8.shape[0] / w_sinv.shape[0])
                            if math.ceil(w_fp8.shape[1] / bx) != w_sinv.shape[1]:
                                bx = math.ceil(w_fp8.shape[1] / w_sinv.shape[1])
                        if quantize_bits == 4 and (in_f % 64 == 0 and in_f % 2 == 0) and (not fused_expert_specs):
                            # Repack ONE FP8 tensor at a time into fused Triton W4A16 INT4 (~50% less VRAM than FP8!).
                            # (For MoE FP8 checkpoints with fused_expert_specs, the 256 experts already shrink 50% to INT4;
                            # keep tiny dense attention/SSM FP8 projections in _BlockFP8Linear for full speed & MTP precision.)
                            w_deq = _dequantize_block_fp8(w_fp8, w_sinv, (by, bx), dtype)
                            tmp_lin = nn.Linear(in_f, out_f, bias=bias_t is not None, device="cpu", dtype=dtype)
                            tmp_lin.weight = nn.Parameter(w_deq, requires_grad=False)
                            if bias_t is not None:
                                tmp_lin.bias = nn.Parameter(bias_t.cpu(), requires_grad=False)
                            fused_res = try_make_fused_linear(tmp_lin.to(ldev), 4, ldev, group_size=64) if ldev.type == "cuda" else None
                            if fused_res is not None:
                                qmod = fused_res[0]
                            else:
                                qmod = _PackedWeightOnlyLinear(tmp_lin, bits=4, group_size=64).to(ldev)
                            loaded_bytes += qmod.qweight.numel() * qmod.qweight.element_size() + qmod.scales.numel() * qmod.scales.element_size()
                            seen_kinds.add("checkpoint-fp8-to-int4")
                        elif ldev.type == "mps":
                            # Apple MPS lacks float8_e4m3fn storage; repack each FP8 tensor cleanly to INT8 on load.
                            w_deq = _dequantize_block_fp8(w_fp8, w_sinv, (by, bx), dtype)
                            tmp_lin = nn.Linear(in_f, out_f, bias=bias_t is not None, device="cpu", dtype=dtype)
                            tmp_lin.weight = nn.Parameter(w_deq, requires_grad=False)
                            if bias_t is not None:
                                tmp_lin.bias = nn.Parameter(bias_t.cpu(), requires_grad=False)
                            qmod = _PackedWeightOnlyLinear(tmp_lin, bits=8, group_size=64).to(ldev)
                            loaded_bytes += qmod.qweight.numel() * qmod.qweight.element_size() + qmod.scales.numel() * qmod.scales.element_size()
                            seen_kinds.add("checkpoint-fp8-to-int8")
                        else:
                            qmod = _BlockFP8Linear(w_fp8.to(device=ldev), w_sinv.to(device=ldev), bias=bias_t, block_size=(by, bx))
                            loaded_bytes += w_fp8.numel() * w_fp8.element_size() + w_sinv.numel() * w_sinv.element_size()
                            seen_kinds.add("checkpoint-fp8-block")
                    _set_submodule(self, local_mod_path, qmod)

                if "checkpoint-compressed-int4" in seen_kinds:
                    self.prequantized_backend = "checkpoint-compressed-int4"
                    self.prequantized_bits = 4
                elif "checkpoint-fp8-to-int4" in seen_kinds:
                    self.prequantized_backend = "checkpoint-fp8-to-int4"
                    self.prequantized_bits = 4
                elif "checkpoint-fp8-to-int8" in seen_kinds:
                    self.prequantized_backend = "checkpoint-fp8-to-int8"
                    self.prequantized_bits = 8
                elif "checkpoint-fp8-block" in seen_kinds:
                    self.prequantized_backend = "checkpoint-fp8-block"
                    self.prequantized_bits = 8
            finally:
                for h in open_handles.values():
                    try:
                        h.__exit__(None, None, None)
                    except Exception:
                        pass
        # Load sharded FP8 PLE n-gram embeddings (CPU-offloaded by default so 20-48 GB table uses 0 GB VRAM!).
        if sharded_fp8_embed_specs:
            ple_on_gpu = os.environ.get("USWARM_PLE_ON_GPU", "0").strip().lower() in ("1", "true", "yes")
            for local_mod_path, ckpt_mod_path, ldev, _child in sharded_fp8_embed_specs:
                embed_dev = ldev if ple_on_gpu else torch.device("cpu")
                prefix_s = f"{ckpt_mod_path}.shard_"
                shard_keys = [
                    (int(k[len(prefix_s) : -len(".weight")]), k)
                    for k in tensor_map
                    if k.startswith(prefix_s) and k.endswith(".weight")
                ]
                shard_keys.sort(key=lambda x: x[0])
                if shard_keys:
                    # Two-pass in-place fill avoids the 2x peak RAM spike of torch.cat on 45 GB PLE tables!
                    by_file: Dict[Path, List[Tuple[int, str]]] = {}
                    for pos_i, (_, ck) in enumerate(shard_keys):
                        by_file.setdefault(tensor_map[ck], []).append((pos_i, ck))
                    shard_shapes: List[Tuple[int, int]] = [(0, 0)] * len(shard_keys)
                    shard_dtype = None
                    for sp, items in by_file.items():
                        with safe_open(str(sp), framework="pt", device="cpu") as f:
                            for pos_i, ck in items:
                                sl = f.get_slice(ck)
                                sh = sl.get_shape()
                                shard_shapes[pos_i] = (int(sh[0]), int(sh[1]))
                                if shard_dtype is None:
                                    shard_dtype = f.get_tensor(ck)[:1].dtype
                    total_rows = sum(r for r, _ in shard_shapes)
                    cols = shard_shapes[0][1]
                    row_offsets: List[int] = []
                    off = 0
                    for r, _ in shard_shapes:
                        row_offsets.append(off)
                        off += r
                    weight_fp8 = torch.empty((total_rows, cols), dtype=shard_dtype or torch.float8_e4m3fn, device=embed_dev)
                    for sp, items in by_file.items():
                        with safe_open(str(sp), framework="pt", device="cpu") as f:
                            for pos_i, ck in items:
                                t = f.get_tensor(ck)
                                r0 = row_offsets[pos_i]
                                weight_fp8[r0 : r0 + t.shape[0]].copy_(t, non_blocking=False)
                                del t
                else:
                    ck_w = f"{ckpt_mod_path}.weight"
                    with safe_open(str(tensor_map[ck_w]), framework="pt", device="cpu") as f:
                        weight_fp8 = f.get_tensor(ck_w)
                scale_key = f"{ckpt_mod_path}.weight_scale"
                if scale_key in tensor_map:
                    with safe_open(str(tensor_map[scale_key]), framework="pt", device="cpu") as f:
                        w_scale = f.get_tensor(scale_key)
                else:
                    w_scale = torch.ones((1,), dtype=dtype)
                emb_mod = _FP8OffloadEmbedding(weight_fp8.to(embed_dev), w_scale.to(embed_dev), compute_dtype=dtype)
                _set_submodule(self, local_mod_path, emb_mod)
                if embed_dev.type != "cpu":
                    loaded_bytes += weight_fp8.numel() * weight_fp8.element_size()

        # Load 3D fused FP8 MoE experts (Qwen4 / Qwen3.8-Flash-Next) in one pass per safetensors shard!
        if fused_expert_specs:
            exp_bytes, exp_tag, exp_bits = _load_fused_fp8_experts_batch(
                self,
                fused_expert_specs,
                tensor_map,
                dtype=dtype,
                default_block_size=default_block_size,
                quantize_bits=quantize_bits,
                tp_rank=int(tp_rank),
                tp_size=int(tp_size),
                tp_group=tp_group,
            )
            loaded_bytes += exp_bytes
            if self.prequantized_backend == "none":
                self.prequantized_backend = exp_tag
                self.prequantized_bits = exp_bits

        # Re-materialize any remaining non-persistent meta buffers (e.g. Gemma2/3 embed_scale, Qwen4 PLE ngram tables).
        for name, buf in list(self.named_buffers()):
            if buf.is_meta:
                tdev = _target_dev(name)
                parts = name.split(".")
                parent = self
                for part in parts[:-1]:
                    parent = getattr(parent, part)
                if parts[-1] == "embed_scale":
                    val = torch.tensor(math.sqrt(float(self.config.hidden_size)), dtype=dtype, device=tdev)
                elif parts[-1] == "ngram_heads_vocab_sizes" and hasattr(parent, "head_vocab_sizes"):
                    val = torch.tensor(parent.head_vocab_sizes, dtype=torch.long, device=tdev)
                elif parts[-1] == "ngram_heads_offsets" and hasattr(parent, "head_offsets"):
                    val = torch.tensor(parent.head_offsets, dtype=torch.long, device=tdev)
                else:
                    val = torch.zeros(buf.shape, dtype=buf.dtype, device=tdev)
                setattr(parent, parts[-1], val)

        if (
            self.is_first
            and self.is_last
            and getattr(self.config, "tie_word_embeddings", False)
            and self.lm_head is not None
            and self.embed_tokens is not None
            and not self.embed_tokens.weight.is_meta
        ):
            if self.tail_device == self.embed_tokens.weight.device:
                self.lm_head.weight = self.embed_tokens.weight
            elif self.lm_head.weight.is_meta:
                self.lm_head.weight = nn.Parameter(
                    self.embed_tokens.weight.detach().to(device=self.tail_device),
                    requires_grad=False,
                )
        return loaded_bytes


_PINNED_TLS = threading.local()
_PINNED_MAX_BYTES = 16 * 1024 * 1024


def _get_pinned_u8(slot: str, nbytes: int) -> Optional[torch.Tensor]:
    if nbytes <= 0 or nbytes > _PINNED_MAX_BYTES or not torch.cuda.is_available():
        return None
    buf = getattr(_PINNED_TLS, slot, None)
    if buf is None or buf.numel() < nbytes:
        alloc = max(nbytes, 65536)
        buf = torch.empty(alloc, dtype=torch.uint8, pin_memory=True)
        setattr(_PINNED_TLS, slot, buf)
    return buf[:nbytes]


def _bytes_to_device_u8(payload: bytes, device: torch.device) -> torch.Tensor:
    n = len(payload)
    if device.type == "cuda":
        pin = _get_pinned_u8("h2d", n)
        if pin is not None:
            pin.numpy()[:] = np.frombuffer(payload, dtype=np.uint8)
            return pin.to(device=device, non_blocking=True)
    return torch.frombuffer(bytearray(payload), dtype=torch.uint8).to(device=device)


def _device_u8_to_bytes(gpu_u8: torch.Tensor) -> bytes:
    flat = gpu_u8.detach().contiguous().view(torch.uint8).reshape(-1)
    if flat.is_cuda:
        n = int(flat.numel())
        pin = _get_pinned_u8("d2h", n)
        if pin is not None:
            with torch.cuda.device(flat.device):
                pin.copy_(flat, non_blocking=True)
                torch.cuda.current_stream(flat.device).synchronize()
            return memoryview(pin.numpy()).tobytes()
    return flat.cpu().numpy().tobytes()


def _decode_hidden_torch(payload: bytes, shape: Tuple[int, ...], wire_dtype: str, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if wire_dtype == "bf16":
        raw = _bytes_to_device_u8(payload, device)
        return raw.view(torch.bfloat16).reshape(shape).to(dtype=dtype)
    if wire_dtype == "fp16":
        raw = _bytes_to_device_u8(payload, device)
        return raw.view(torch.float16).reshape(shape).to(dtype=dtype)
    if wire_dtype == "int8":
        D = shape[-1]
        n_toks = int(np.prod(shape[:-1]))
        q_bytes = n_toks * D
        raw = _bytes_to_device_u8(payload[: q_bytes + n_toks * 4], device)
        q = raw[:q_bytes].view(torch.int8).reshape(n_toks, D).to(dtype=dtype)
        s = raw[q_bytes : q_bytes + n_toks * 4].view(torch.float32).reshape(n_toks, 1).to(dtype=dtype)
        return (q * s).reshape(shape)
    if wire_dtype == "int4":
        D = shape[-1]
        if D % 32 != 0:
            raise ValueError(f"int4 wire_dtype requires hidden_size divisible by 32 (got {D})")
        n_toks = int(np.prod(shape[:-1]))
        q_bytes = n_toks * (D // 2)
        s_bytes = n_toks * (D // 32) * 2
        raw = _bytes_to_device_u8(payload[: q_bytes + s_bytes], device)
        packed = raw[:q_bytes].view(n_toks, D // 2)
        scales = raw[q_bytes : q_bytes + s_bytes].view(torch.float16).view(n_toks, D // 32, 1).to(dtype=dtype)
        lo = (packed & 0x0F).to(dtype) - 8.0
        hi = ((packed >> 4) & 0x0F).to(dtype) - 8.0
        unpacked = torch.stack((lo, hi), dim=-1).view(n_toks, D // 32, 32)
        return (unpacked * scales).reshape(shape)
    if wire_dtype == "mxfp8":
        if device.type == "cuda" and hasattr(torch, "float8_e4m3fn") and shape[-1] % 32 == 0:
            numel = int(np.prod(shape))
            n_groups = numel // 32
            raw = _bytes_to_device_u8(payload[: numel + n_groups], device)
            codes = raw[:numel].view(torch.float8_e4m3fn).view(-1, 32).to(torch.float32)
            scales_u8 = raw[numel : numel + n_groups].to(torch.int32)
            scale_f32 = torch.ldexp(torch.ones_like(scales_u8, dtype=torch.float32), scales_u8 - 127).unsqueeze(-1)
            return (codes * scale_f32).to(dtype=dtype).reshape(shape)
        f32 = decode_mxfp8_numpy(payload, shape)
        return torch.from_numpy(f32).to(device=device, dtype=dtype)
    raise ValueError(f"Unsupported wire_dtype: {wire_dtype}")


def _encode_hidden_torch(h: torch.Tensor, wire_dtype: str) -> bytes:
    if wire_dtype == "bf16":
        return _device_u8_to_bytes(h.detach().to(torch.bfloat16).contiguous().view(torch.uint8))
    if wire_dtype == "fp16":
        return _device_u8_to_bytes(h.detach().to(torch.float16).contiguous().view(torch.uint8))
    if wire_dtype == "int8":
        flat = h.detach().reshape(-1, h.shape[-1])
        scale = (flat.abs().amax(dim=-1, keepdim=True).float() / 127.0).clamp(min=1e-8)
        q = torch.round(flat.float() / scale).clamp(-127, 127).to(torch.int8).contiguous()
        sc = scale.squeeze(-1).contiguous()
        packed = torch.cat([q.view(torch.uint8).reshape(-1), sc.view(torch.uint8).reshape(-1)])
        return _device_u8_to_bytes(packed)
    if wire_dtype == "int4":
        D = h.shape[-1]
        if D % 32 != 0:
            raise ValueError(f"int4 wire_dtype requires hidden_size divisible by 32 (got {D})")
        flat = h.detach().reshape(-1, D).float()
        n_toks = flat.shape[0]
        g = flat.view(n_toks, D // 32, 32)
        scale_f16 = (g.abs().amax(dim=-1, keepdim=True) / 7.0).clamp(min=1e-4).to(torch.float16)
        q = (torch.round(g / scale_f16.float()).clamp(-8, 7).to(torch.int16) + 8).view(n_toks, D).to(torch.uint8)
        packed = ((q[:, 0::2] & 0x0F) | ((q[:, 1::2] & 0x0F) << 4)).contiguous()
        sc_u8 = scale_f16.squeeze(-1).contiguous().view(torch.uint8).reshape(-1)
        return _device_u8_to_bytes(torch.cat([packed.reshape(-1), sc_u8]))
    if wire_dtype == "mxfp8":
        D = h.shape[-1]
        if h.is_cuda and hasattr(torch, "float8_e4m3fn") and D % 32 == 0:
            g = h.detach().reshape(-1, D // 32, 32).float()
            max_abs = g.abs().amax(dim=-1).clamp(min=2.0 ** -126)
            e_unbiased = (torch.floor(torch.log2(max_abs)) - 8.0).clamp(-127.0, 127.0).to(torch.int32)
            scales_u8 = (e_unbiased + 127).to(torch.uint8)
            scale_f32 = torch.ldexp(torch.ones_like(max_abs, dtype=torch.float32), e_unbiased).unsqueeze(-1)
            codes_u8 = (g / scale_f32).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8)
            return _device_u8_to_bytes(torch.cat([codes_u8.reshape(-1), scales_u8.reshape(-1)]))
        f32 = h.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()
        return encode_mxfp8_numpy(f32)
    raise ValueError(f"Unsupported wire_dtype: {wire_dtype}")


def _clone_cache_obj(obj: Any, memo: dict[int, Any], target_device: Optional[torch.device] = None) -> Any:
    if obj is None or isinstance(obj, (bool, int, float, str, bytes, torch.dtype, torch.device)):
        return obj
    if isinstance(obj, torch.Tensor):
        if target_device is not None and obj.device != target_device:
            return obj.detach().to(device=target_device).clone()
        return obj.detach().clone()
    oid = id(obj)
    if oid in memo:
        return memo[oid]
    if isinstance(obj, list):
        out_l: list[Any] = []
        memo[oid] = out_l
        out_l.extend(_clone_cache_obj(v, memo, target_device) for v in obj)
        return out_l
    if isinstance(obj, collections.deque):
        out_q: Any = collections.deque(maxlen=obj.maxlen)
        memo[oid] = out_q
        out_q.extend(_clone_cache_obj(v, memo, target_device) for v in obj)
        return out_q
    if isinstance(obj, tuple):
        return tuple(_clone_cache_obj(v, memo, target_device) for v in obj)
    if isinstance(obj, collections.defaultdict):
        out_dd: Any = collections.defaultdict(obj.default_factory)
        memo[oid] = out_dd
        for k, v in obj.items():
            out_dd[k] = _clone_cache_obj(v, memo, target_device)
        return out_dd
    if isinstance(obj, dict):
        out_d: dict[Any, Any] = {}
        memo[oid] = out_d
        for k, v in obj.items():
            out_d[k] = _clone_cache_obj(v, memo, target_device)
        return out_d
    if isinstance(obj, nn.Module) or type(obj).__name__.endswith("Config"):
        return obj
    if hasattr(obj, "__dict__"):
        dup = copy.copy(obj)
        memo[oid] = dup
        for k, v in obj.__dict__.items():
            if k == "config" or k.endswith("_config"):
                setattr(dup, k, v)
            else:
                setattr(dup, k, _clone_cache_obj(v, memo, target_device))
        return dup
    return obj


def _clone_dynamic_cache(cache: Any, target_device: Optional[torch.device] = None) -> Any:
    return _clone_cache_obj(cache, {}, target_device=target_device)


def _crop_dynamic_cache(cache: DynamicCache, cur_len: int, new_len: int) -> DynamicCache:
    if new_len <= 0:
        return DynamicCache()
    delta = cur_len - new_len
    layers = getattr(cache, "layers", [])
    has_recorded = any(getattr(l, "record_past", False) or getattr(l, "_uswarm_recurrent_history", None) for l in layers)
    if delta < 0:
        return cache
    if delta == 0 and not has_recorded:
        return cache
    # transformers 5.x requires a negative delta (and crop(0) to flush recorded past states on linear/compressed layers);
    # transformers 4.x takes positive new_len. Guard LinearAttentionLayer slots whose conv_states[i] / conv_kernel_size[i]
    # are None (e.g. Qwen4Exp layers with 3 state slots where PLE slots 1/2 are unused on non-PLE layers).
    has_sparse_linear_slots = any(
        isinstance(getattr(l, "conv_states", None), dict) and isinstance(getattr(l, "conv_kernel_size", None), dict)
        for l in layers
    )
    if has_sparse_linear_slots:
        for l in layers:
            if isinstance(getattr(l, "conv_states", None), dict) and isinstance(getattr(l, "conv_kernel_size", None), dict):
                if getattr(l, "record_past", False):
                    for idx_c, st in list(l.conv_states.items()):
                        ks = l.conv_kernel_size.get(idx_c)
                        if not isinstance(st, torch.Tensor) or ks is None:
                            continue
                        if delta == 0:
                            l.conv_states[idx_c] = st[..., -ks:].contiguous()
                        else:
                            l.conv_states[idx_c] = st[..., -delta - ks : -delta].contiguous()
                hist = getattr(l, "_uswarm_recurrent_history", None)
                if isinstance(hist, list) and hist:
                    # hist[0] is the pre-verify state; hist[1..seq_len] are states after each step.
                    # When delta == 0 (all drafts accepted), rstates already holds hist[-1] -> zero copy!
                    if delta > 0:
                        keep_idx = max(0, len(hist) - 1 - delta)
                        snap = hist[keep_idx]
                        rstates = getattr(l, "recurrent_states", None)
                        if isinstance(rstates, dict):
                            for idx_r, st in snap.items():
                                if isinstance(rstates.get(idx_r), torch.Tensor) and rstates[idx_r].shape == st.shape:
                                    rstates[idx_r].copy_(st)
                                else:
                                    rstates[idx_r] = st.clone()
                    l._uswarm_recurrent_history = None
            elif hasattr(l, "crop"):
                try:
                    l.crop(-delta)
                except ValueError:
                    if delta > 0:
                        l.crop(new_len)
    else:
        try:
            cache.crop(-delta)
        except ValueError:
            if delta > 0:
                cache.crop(new_len)
    for l in layers:
        if hasattr(l, "record_past"):
            l.record_past = False
        if hasattr(l, "_uswarm_recurrent_history"):
            l._uswarm_recurrent_history = None
        # Release oversized multi-step state buffer views after speculative rollback on linear layers.
        rstates = getattr(l, "recurrent_states", None)
        if isinstance(rstates, list):
            for idx_r, st in enumerate(rstates):
                if isinstance(st, torch.Tensor) and hasattr(st, "untyped_storage") and st.untyped_storage().nbytes() > st.numel() * st.element_size():
                    rstates[idx_r] = st.clone()
        elif delta > 0 and isinstance(rstates, dict):
            for idx_r, st in list(rstates.items()):
                if isinstance(st, torch.Tensor) and hasattr(st, "untyped_storage") and st.untyped_storage().nbytes() > st.numel() * st.element_size():
                    rstates[idx_r] = st.clone()
    return cache


def _activate_dynamic_cache_past_recording(cache: Any, steps: int) -> None:
    for l in getattr(cache, "layers", []):
        fn = getattr(l, "activate_past_recording", None)
        if callable(fn):
            try:
                fn(recurrent_states_to_keep=steps)
            except TypeError:
                fn()


def _load_hf_config_safe(model_path: Path) -> Any:
    """Load HF config without ever running untrusted remote code, unwrapping VLM/Kimi K2.5 text configs."""
    cfg_file = model_path / "config.json"
    raw_dict = json.loads(cfg_file.read_text(encoding="utf-8")) if cfg_file.exists() else {}
    top_qcfg = raw_dict.get("quantization_config")
    try:
        raw_cfg = AutoConfig.from_pretrained(str(model_path), local_files_only=True)
        config = getattr(raw_cfg, "text_config", None) or raw_cfg
    except ValueError:
        # Handle VLM / custom-named or preview-renamed configs (e.g. moonshotai/Kimi-K2.5 `kimi_k25`
        # wrapping `deepseek_v3`, or `qwen4_moe`/`qwen4_moe_text` on transformers builds that register
        # it as `qwen4_exp_text`) safely using built-in `transformers` config classes with zero
        # `trust_remote_code`.
        from transformers.models.auto.configuration_auto import CONFIG_MAPPING

        text_dict = dict(raw_dict.get("text_config") or raw_dict)
        if not text_dict:
            raise
        mtype = str(text_dict.get("model_type", "")).lower()
        if mtype in ("kimi_k2", "kimi_k25", "kimi_vl", "deepseek_v3") or "kv_lora_rank" in text_dict:
            mtype = "deepseek_v3"
            text_dict["model_type"] = "deepseek_v3"
        elif mtype in ("qwen4_moe", "qwen4_moe_text") and mtype not in CONFIG_MAPPING and "qwen4_exp_text" in CONFIG_MAPPING:
            mtype = "qwen4_exp_text"
            text_dict["model_type"] = "qwen4_exp_text"
        if mtype not in CONFIG_MAPPING:
            raise
        config = CONFIG_MAPPING[mtype](**text_dict)
    if top_qcfg and not getattr(config, "quantization_config", None):
        config.quantization_config = top_qcfg
    return config


try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

if _HAS_TRITON:

    @triton.jit
    def _block_fp8_gemm_kernel(
        x_ptr,
        w_ptr,
        s_ptr,
        y_ptr,
        M,
        N,
        K,
        by: tl.constexpr,
        bx: tl.constexpr,
        stride_xm,
        stride_xk,
        stride_wn,
        stride_wk,
        stride_sn,
        stride_sk,
        stride_ym,
        stride_yn,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        n_mask = offs_n < N
        m_mask = offs_m < M
        sn_idx = offs_n // by

        for k0 in range(0, K, BLOCK_K):
            k_ids = k0 + offs_k
            k_mask = k_ids < K
            x = tl.load(
                x_ptr + offs_m[:, None] * stride_xm + k_ids[None, :] * stride_xk,
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            w = tl.load(
                w_ptr + offs_n[:, None] * stride_wn + k_ids[None, :] * stride_wk,
                mask=n_mask[:, None] & k_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            sk_idx = k0 // bx
            scale = tl.load(s_ptr + sn_idx * stride_sn + sk_idx * stride_sk, mask=n_mask, other=1.0).to(tl.float32)
            w_scaled = w * scale[:, None]
            acc += tl.dot(x, tl.trans(w_scaled), allow_tf32=False)

        tl.store(
            y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :] * stride_yn,
            acc,
            mask=m_mask[:, None] & n_mask[None, :],
        )

    @triton.jit
    def _block_fp8_gemv_kernel(
        x_ptr,
        w_ptr,
        s_ptr,
        y_ptr,
        N,
        K,
        by: tl.constexpr,
        bx: tl.constexpr,
        stride_xm,
        stride_xk,
        stride_wn,
        stride_wk,
        stride_sn,
        stride_sk,
        stride_ym,
        stride_yn,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Fast 1D decode/verify block-FP8 GEMV (M <= 8): avoids BLOCK_M=16 padding (~4.7x faster on R9700)."""
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)
        n_mask = offs_n < N
        sn_idx = offs_n // by
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        x_row = x_ptr + pid_m * stride_xm
        for k0 in range(0, K, BLOCK_K):
            k_ids = k0 + offs_k
            k_mask = k_ids < K
            x = tl.load(x_row + k_ids * stride_xk, mask=k_mask, other=0.0).to(tl.float32)
            w = tl.load(
                w_ptr + offs_n[:, None] * stride_wn + k_ids[None, :] * stride_wk,
                mask=n_mask[:, None] & k_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            scale = tl.load(s_ptr + sn_idx * stride_sn + (k0 // bx) * stride_sk, mask=n_mask, other=1.0).to(tl.float32)
            acc += tl.sum(w * x[None, :], axis=1) * scale
        tl.store(y_ptr + pid_m * stride_ym + offs_n * stride_yn, acc, mask=n_mask)

    @triton.jit
    def _block_fp8_moe_gemv_kernel(
        x_ptr,
        w_ptr,
        s_ptr,
        eid_ptr,
        y_ptr,
        N,
        K,
        by: tl.constexpr,
        bx: tl.constexpr,
        SPLIT_K: tl.constexpr,
        stride_xm,
        stride_xk,
        stride_we,
        stride_wn,
        stride_wk,
        stride_se,
        stride_sn,
        stride_sk,
        stride_ys,
        stride_ym,
        stride_yn,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        pid_sk = tl.program_id(2)
        e_id = tl.load(eid_ptr + pid_m).to(tl.int64)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)
        n_mask = offs_n < N
        sn_idx = offs_n // by
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        w_base = w_ptr + e_id * stride_we
        s_base = s_ptr + e_id * stride_se
        x_row = x_ptr + pid_m * stride_xm

        k_tiles = tl.cdiv(K, BLOCK_K)
        tiles_per_split = tl.cdiv(k_tiles, SPLIT_K)
        t_start = pid_sk * tiles_per_split
        t_end = tl.minimum(t_start + tiles_per_split, k_tiles)

        for kt in range(t_start, t_end):
            k0 = kt * BLOCK_K
            k_ids = k0 + offs_k
            k_mask = k_ids < K
            x = tl.load(x_row + k_ids * stride_xk, mask=k_mask, other=0.0).to(tl.float32)
            w = tl.load(
                w_base + offs_n[:, None] * stride_wn + k_ids[None, :] * stride_wk,
                mask=n_mask[:, None] & k_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            sk_idx = k0 // bx
            scale = tl.load(s_base + sn_idx * stride_sn + sk_idx * stride_sk, mask=n_mask, other=1.0).to(tl.float32)
            acc += tl.sum(w * x[None, :], axis=1) * scale

        tl.store(
            y_ptr + pid_sk * stride_ys + pid_m * stride_ym + offs_n * stride_yn,
            acc.to(y_ptr.dtype.element_ty),
            mask=n_mask,
        )

    @triton.jit
    def _block_fp8_moe_gate_up_silu_kernel(
        x_ptr,
        w_ptr,
        s_ptr,
        eid_ptr,
        y_ptr,
        I_DIM,
        K,
        TOP_K,
        by: tl.constexpr,
        bx: tl.constexpr,
        SPLIT_K: tl.constexpr,
        stride_xm,
        stride_xk,
        stride_we,
        stride_wn,
        stride_wk,
        stride_se,
        stride_sn,
        stride_sk,
        stride_ys,
        stride_ym,
        stride_yn,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Fused single-launch block-FP8 MoE gate+up GEMV + SiLU(gate)*up with optional Split-K.

        Reads x once per K-tile directly via `pid_m // TOP_K` (zero x_pairs copy), computes both
        gate & up FP8 dot products with block scales in registers, and fuses SiLU(gate)*up when SPLIT_K==1
        (or writes [SPLIT_K, M_pairs, 2*I_DIM] fp32 partials when SPLIT_K>1 for a 1-op reduction).
        """
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        pid_sk = tl.program_id(2)
        tok_id = pid_m // TOP_K
        e_id = tl.load(eid_ptr + pid_m).to(tl.int64)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_u = offs_n + I_DIM
        offs_k = tl.arange(0, BLOCK_K)
        n_mask = offs_n < I_DIM
        sn_g = offs_n // by
        sn_u = offs_u // by
        acc_g = tl.zeros((BLOCK_N,), dtype=tl.float32)
        acc_u = tl.zeros((BLOCK_N,), dtype=tl.float32)
        w_base = w_ptr + e_id * stride_we
        s_base = s_ptr + e_id * stride_se
        x_row = x_ptr + tok_id * stride_xm

        k_tiles = tl.cdiv(K, BLOCK_K)
        tiles_per_split = tl.cdiv(k_tiles, SPLIT_K)
        t_start = pid_sk * tiles_per_split
        t_end = tl.minimum(t_start + tiles_per_split, k_tiles)

        for kt in range(t_start, t_end):
            k0 = kt * BLOCK_K
            k_ids = k0 + offs_k
            k_mask = k_ids < K
            x = tl.load(x_row + k_ids * stride_xk, mask=k_mask, other=0.0).to(tl.float32)
            wg = tl.load(
                w_base + offs_n[:, None] * stride_wn + k_ids[None, :] * stride_wk,
                mask=n_mask[:, None] & k_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            wu = tl.load(
                w_base + offs_u[:, None] * stride_wn + k_ids[None, :] * stride_wk,
                mask=n_mask[:, None] & k_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            sk_idx = k0 // bx
            sg = tl.load(s_base + sn_g * stride_sn + sk_idx * stride_sk, mask=n_mask, other=1.0).to(tl.float32)
            su = tl.load(s_base + sn_u * stride_sn + sk_idx * stride_sk, mask=n_mask, other=1.0).to(tl.float32)
            acc_g += tl.sum(wg * x[None, :], axis=1) * sg
            acc_u += tl.sum(wu * x[None, :], axis=1) * su

        if SPLIT_K == 1:
            act = (acc_g * tl.sigmoid(acc_g)) * acc_u
            tl.store(y_ptr + pid_m * stride_ym + offs_n * stride_yn, act.to(y_ptr.dtype.element_ty), mask=n_mask)
        else:
            tl.store(y_ptr + pid_sk * stride_ys + pid_m * stride_ym + offs_n * stride_yn, acc_g, mask=n_mask)
            tl.store(y_ptr + pid_sk * stride_ys + pid_m * stride_ym + offs_u * stride_yn, acc_u, mask=n_mask)

    @triton.jit
    def _block_fp8_moe_grouped_gemm_kernel(
        x_ptr,
        w_ptr,
        s_ptr,
        tile_expert_ptr,
        tile_start_ptr,
        tile_end_ptr,
        sorted_tok_ptr,
        y_ptr,
        N,
        K,
        by: tl.constexpr,
        bx: tl.constexpr,
        stride_xm,
        stride_xk,
        stride_we,
        stride_wn,
        stride_wk,
        stride_se,
        stride_sn,
        stride_sk,
        stride_ym,
        stride_yn,
        GATHER_X: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Grouped tiled Block-FP8 MoE GEMM: reads each active expert's weights ONCE per BLOCK_M tokens."""
        pid_t = tl.program_id(0)
        pid_n = tl.program_id(1)
        m_start = tl.load(tile_start_ptr + pid_t)
        m_end = tl.load(tile_end_ptr + pid_t)
        if m_start >= m_end:
            return
        e_id = tl.load(tile_expert_ptr + pid_t).to(tl.int64)
        offs_m = m_start + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)
        m_mask = offs_m < m_end
        n_mask = offs_n < N
        if GATHER_X:
            src_m = tl.load(sorted_tok_ptr + offs_m, mask=m_mask, other=0)
        else:
            src_m = offs_m

        sn_idx = offs_n // by
        w_base = w_ptr + e_id * stride_we
        s_base = s_ptr + e_id * stride_se
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

        for k0 in range(0, K, BLOCK_K):
            k_ids = k0 + offs_k
            k_mask = k_ids < K
            a = tl.load(
                x_ptr + src_m[:, None] * stride_xm + k_ids[None, :] * stride_xk,
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            w = tl.load(
                w_base + offs_n[:, None] * stride_wn + k_ids[None, :] * stride_wk,
                mask=n_mask[:, None] & k_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            sk_idx = k0 // bx
            scale = tl.load(s_base + sn_idx * stride_sn + sk_idx * stride_sk, mask=n_mask, other=1.0).to(tl.float32)
            w_sc = (w * scale[:, None]).to(a.dtype)
            acc += tl.dot(a, tl.trans(w_sc))

        tl.store(
            y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :] * stride_yn,
            acc.to(y_ptr.dtype.element_ty),
            mask=m_mask[:, None] & n_mask[None, :],
        )

    @triton.jit
    def _int4_moe_grouped_gemm_kernel(
        x_ptr,
        q_ptr,
        s_ptr,
        tile_expert_ptr,
        tile_start_ptr,
        tile_end_ptr,
        sorted_tok_ptr,
        y_ptr,
        N,
        K,
        stride_xm,
        stride_xk,
        stride_qe,
        stride_qn,
        stride_qk,
        stride_se,
        stride_sn,
        stride_sg,
        stride_ym,
        stride_yn,
        GROUP_SIZE: tl.constexpr,
        GATHER_X: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Grouped tiled packed-INT4 MoE GEMM: reads each active expert's weights ONCE per BLOCK_M tokens."""
        pid_t = tl.program_id(0)
        pid_n = tl.program_id(1)
        m_start = tl.load(tile_start_ptr + pid_t)
        m_end = tl.load(tile_end_ptr + pid_t)
        if m_start >= m_end:
            return
        e_id = tl.load(tile_expert_ptr + pid_t).to(tl.int64)
        offs_m = m_start + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)
        m_mask = offs_m < m_end
        n_mask = offs_n < N
        if GATHER_X:
            src_m = tl.load(sorted_tok_ptr + offs_m, mask=m_mask, other=0)
        else:
            src_m = offs_m

        q_base = q_ptr + e_id * stride_qe
        s_base = s_ptr + e_id * stride_se
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

        for k0 in range(0, K, BLOCK_K):
            k_ids = k0 + offs_k
            k_mask = k_ids < K
            a = tl.load(
                x_ptr + src_m[:, None] * stride_xm + k_ids[None, :] * stride_xk,
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            kw = k_ids // 8
            shift = (k_ids % 8) * 4
            packed = tl.load(
                q_base + offs_n[:, None] * stride_qn + kw[None, :] * stride_qk,
                mask=n_mask[:, None] & k_mask[None, :],
                other=0,
            )
            g_idx = k_ids // GROUP_SIZE
            sc = tl.load(
                s_base + offs_n[:, None] * stride_sn + g_idx[None, :] * stride_sg,
                mask=n_mask[:, None] & k_mask[None, :],
                other=1.0,
            ).to(tl.float32)
            w = (((packed >> shift[None, :]) & 0x0F).to(tl.float32) - 8.0) * sc
            acc += tl.dot(a, tl.trans(w.to(a.dtype)))

        tl.store(
            y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :] * stride_yn,
            acc.to(y_ptr.dtype.element_ty),
            mask=m_mask[:, None] & n_mask[None, :],
        )

    @triton.jit
    def _int4_moe_gemv_kernel(
        x_ptr,
        q_ptr,
        s_ptr,
        eid_ptr,
        y_ptr,
        N,
        K_WORDS,
        GROUP_WORDS: tl.constexpr,
        SPLIT_K: tl.constexpr,
        stride_xm,
        stride_xk,
        stride_qe,
        stride_qn,
        stride_qk,
        stride_se,
        stride_sn,
        stride_sg,
        stride_ys,
        stride_ym,
        stride_yn,
        BLOCK_N: tl.constexpr,
    ):
        """Vectorized int32 (8x INT4 nibbles/word) + Split-K Triton MoE GEMV."""
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        pid_sk = tl.program_id(2)
        e_id = tl.load(eid_ptr + pid_m).to(tl.int64)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_kw = tl.arange(0, GROUP_WORDS)
        n_mask = offs_n < N
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        q_base = q_ptr + e_id * stride_qe
        s_base = s_ptr + e_id * stride_se
        x_row = x_ptr + pid_m * stride_xm

        groups_total = K_WORDS // GROUP_WORDS
        groups_per_split = tl.cdiv(groups_total, SPLIT_K)
        g_start = pid_sk * groups_per_split
        g_end = tl.minimum(g_start + groups_per_split, groups_total)

        for g in range(g_start, g_end):
            kw_ids = g * GROUP_WORDS + offs_kw
            qw = tl.load(
                q_base + offs_n[:, None] * stride_qn + kw_ids[None, :] * stride_qk,
                mask=n_mask[:, None],
                other=0,
            )
            scale = tl.load(s_base + offs_n * stride_sn + g * stride_sg, mask=n_mask, other=1.0).to(tl.float32)
            g_vec = tl.zeros((BLOCK_N, GROUP_WORDS), dtype=tl.float32)
            k_base = kw_ids * 8
            for sub in tl.static_range(0, 8):
                nib = ((qw >> (sub * 4)) & 0x0F).to(tl.float32) - 8.0
                x_sub = tl.load(x_row + (k_base + sub) * stride_xk).to(tl.float32)
                g_vec += nib * x_sub[None, :]
            acc += tl.sum(g_vec, axis=1) * scale

        tl.store(y_ptr + pid_sk * stride_ys + pid_m * stride_ym + offs_n * stride_yn, acc, mask=n_mask)

    @triton.jit
    def _int4_moe_gate_up_silu_kernel(
        x_ptr,
        q_ptr,
        s_ptr,
        eid_ptr,
        y_ptr,
        I_DIM,
        K_WORDS,
        TOP_K,
        GROUP_WORDS: tl.constexpr,
        SPLIT_K: tl.constexpr,
        stride_xm,
        stride_xk,
        stride_qe,
        stride_qn,
        stride_qk,
        stride_se,
        stride_sn,
        stride_sg,
        stride_ys,
        stride_ym,
        stride_yn,
        BLOCK_N: tl.constexpr,
    ):
        """Fused single-launch vectorized int32 INT4 MoE gate+up GEMV + SiLU(gate)*up with optional Split-K.

        Reads x once per group directly via `pid_m // TOP_K` (zero x_pairs copy), loads 8 INT4 weights
        per int32 word, computes gate & up simultaneously in registers, and fuses SiLU(gate)*up when SPLIT_K==1
        (or writes [SPLIT_K, M_pairs, 2*I_DIM] partials when SPLIT_K>1 for a 1-op reduction).
        """
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        pid_sk = tl.program_id(2)
        tok_id = pid_m // TOP_K
        e_id = tl.load(eid_ptr + pid_m).to(tl.int64)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_u = offs_n + I_DIM
        offs_kw = tl.arange(0, GROUP_WORDS)
        n_mask = offs_n < I_DIM
        acc_g = tl.zeros((BLOCK_N,), dtype=tl.float32)
        acc_u = tl.zeros((BLOCK_N,), dtype=tl.float32)
        q_base = q_ptr + e_id * stride_qe
        s_base = s_ptr + e_id * stride_se
        x_row = x_ptr + tok_id * stride_xm

        groups_total = K_WORDS // GROUP_WORDS
        groups_per_split = tl.cdiv(groups_total, SPLIT_K)
        g_start = pid_sk * groups_per_split
        g_end = tl.minimum(g_start + groups_per_split, groups_total)

        for g in range(g_start, g_end):
            kw_ids = g * GROUP_WORDS + offs_kw
            qg = tl.load(
                q_base + offs_n[:, None] * stride_qn + kw_ids[None, :] * stride_qk,
                mask=n_mask[:, None],
                other=0,
            )
            qu = tl.load(
                q_base + offs_u[:, None] * stride_qn + kw_ids[None, :] * stride_qk,
                mask=n_mask[:, None],
                other=0,
            )
            sg = tl.load(s_base + offs_n * stride_sn + g * stride_sg, mask=n_mask, other=1.0).to(tl.float32)
            su = tl.load(s_base + offs_u * stride_sn + g * stride_sg, mask=n_mask, other=1.0).to(tl.float32)
            g_vec = tl.zeros((BLOCK_N, GROUP_WORDS), dtype=tl.float32)
            u_vec = tl.zeros((BLOCK_N, GROUP_WORDS), dtype=tl.float32)
            k_base = kw_ids * 8
            for sub in tl.static_range(0, 8):
                x_sub = tl.load(x_row + (k_base + sub) * stride_xk).to(tl.float32)
                gn = ((qg >> (sub * 4)) & 0x0F).to(tl.float32) - 8.0
                un = ((qu >> (sub * 4)) & 0x0F).to(tl.float32) - 8.0
                g_vec += gn * x_sub[None, :]
                u_vec += un * x_sub[None, :]
            acc_g += tl.sum(g_vec, axis=1) * sg
            acc_u += tl.sum(u_vec, axis=1) * su

        if SPLIT_K == 1:
            act = (acc_g * tl.sigmoid(acc_g)) * acc_u
            tl.store(y_ptr + pid_m * stride_ym + offs_n * stride_yn, act, mask=n_mask)
        else:
            tl.store(y_ptr + pid_sk * stride_ys + pid_m * stride_ym + offs_n * stride_yn, acc_g, mask=n_mask)
            tl.store(y_ptr + pid_sk * stride_ys + pid_m * stride_ym + offs_u * stride_yn, acc_u, mask=n_mask)


def _triton_block_fp8_linear(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scale_inv: torch.Tensor,
    block_size: Tuple[int, int],
    bias: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    if not _HAS_TRITON or not x.is_cuda:
        return None
    by, bx = block_size
    if bx % 64 != 0 or by % 64 != 0:
        return None
    orig_shape = x.shape
    x2 = x.reshape(-1, orig_shape[-1]).contiguous()
    M, K = x2.shape
    N = qweight.shape[0]
    y = torch.empty((M, N), device=x.device, dtype=x.dtype)
    if M <= 8:
        BLOCK_N = 32
        BLOCK_K = 64
        grid_v = (M, triton.cdiv(N, BLOCK_N))
        with torch.cuda.device(x.device):
            _block_fp8_gemv_kernel[grid_v](
                x2, qweight, scale_inv, y,
                N, K, by, bx,
                x2.stride(0), x2.stride(1),
                qweight.stride(0), qweight.stride(1),
                scale_inv.stride(0), scale_inv.stride(1),
                y.stride(0), y.stride(1),
                BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
                num_warps=2,
            )
    else:
        BLOCK_M = 16 if M <= 16 else 32
        BLOCK_N = 64
        BLOCK_K = 64
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        with torch.cuda.device(x.device):
            _block_fp8_gemm_kernel[grid](
                x2, qweight, scale_inv, y,
                M, N, K, by, bx,
                x2.stride(0), x2.stride(1),
                qweight.stride(0), qweight.stride(1),
                scale_inv.stride(0), scale_inv.stride(1),
                y.stride(0), y.stride(1),
                BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
            )
    if bias is not None:
        y = y + bias.to(y.dtype)
    return y.reshape(*orig_shape[:-1], N)


def _choose_moe_split_k(m_tokens: int, m_pairs: int, k_dim: int, k_blocks: int) -> int:
    """Adaptive split-K for decode/verify MoE GEMVs so small-M decode saturates all GPU CUs/SMs."""
    if k_blocks < 2:
        return 1
    if m_tokens <= 2 and k_dim >= 2048 and m_pairs <= 24 and k_blocks >= 4:
        return 4
    if m_tokens <= 4 and k_dim >= 1024 and m_pairs <= 48 and k_blocks >= 2:
        return 2
    return 1


def _build_moe_grouped_schedule(
    top_k_index: torch.Tensor,
    num_experts: int,
    block_m: int = 32,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-sync GPU token-by-expert sort + tiled schedule `(order, sorted_tok, tile_expert, tile_start, tile_end, counts)`.

    Produces a deterministic fixed-size schedule of at most `ceil(M_pairs / block_m) + num_experts` tiles
    using pure GPU `argsort`, `bincount`, `cumsum`, and `searchsorted` (ZERO `.tolist()` / `.item()` syncs!).
    """
    dev = top_k_index.device
    T, K = int(top_k_index.shape[0]), int(top_k_index.shape[1])
    M_pairs = T * K
    E = int(num_experts)
    flat_e = top_k_index.reshape(-1)
    order = torch.argsort(flat_e, stable=False)
    sorted_tok = torch.div(order, K, rounding_mode="floor")

    counts = torch.bincount(flat_e, minlength=E)
    ends = torch.cumsum(counts, dim=0)
    starts = ends - counts
    n_tiles_per_e = (counts + (block_m - 1)) // block_m
    tile_ends = torch.cumsum(n_tiles_per_e, dim=0)
    tile_starts = tile_ends - n_tiles_per_e

    max_tiles = (M_pairs + block_m - 1) // block_m + E
    t_ids = torch.arange(max_tiles, device=dev, dtype=torch.long)
    tile_expert_raw = torch.searchsorted(tile_ends, t_ids, right=True)
    valid = tile_expert_raw < E
    tile_expert = tile_expert_raw.clamp(max=max(0, E - 1))
    local_tile = t_ids - tile_starts.index_select(0, tile_expert)
    m_start = starts.index_select(0, tile_expert) + local_tile * block_m
    m_end = torch.minimum(m_start + block_m, ends.index_select(0, tile_expert))
    zero_t = torch.zeros_like(m_start)
    tile_start = torch.where(valid, m_start, zero_t)
    tile_end = torch.where(valid, m_end, zero_t)
    return order, sorted_tok, tile_expert, tile_start, tile_end, counts


def _triton_block_fp8_moe_grouped_gemm(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scale_inv: torch.Tensor,
    tile_expert: torch.Tensor,
    tile_start: torch.Tensor,
    tile_end: torch.Tensor,
    sorted_tok: torch.Tensor,
    m_pairs: int,
    block_size: Tuple[int, int],
    gather_x: bool = True,
    block_m: int = 32,
) -> Optional[torch.Tensor]:
    if not _HAS_TRITON or not x.is_cuda:
        return None
    by, bx = block_size
    if bx % 64 != 0:
        return None
    N, K = int(qweight.shape[1]), int(qweight.shape[2])
    y = torch.empty((m_pairs, N), device=x.device, dtype=x.dtype)
    BLOCK_N = 64
    BLOCK_K = 64
    grid = (int(tile_expert.shape[0]), triton.cdiv(N, BLOCK_N))
    with torch.cuda.device(x.device):
        _block_fp8_moe_grouped_gemm_kernel[grid](
            x, qweight, scale_inv,
            tile_expert, tile_start, tile_end, sorted_tok, y,
            N, K, by, bx,
            x.stride(0), x.stride(1),
            qweight.stride(0), qweight.stride(1), qweight.stride(2),
            scale_inv.stride(0), scale_inv.stride(1), scale_inv.stride(2),
            y.stride(0), y.stride(1),
            GATHER_X=gather_x,
            BLOCK_M=block_m,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
            num_warps=4,
        )
    return y


def _triton_int4_moe_grouped_gemm(
    x: torch.Tensor,
    qpacked: torch.Tensor,
    scales: torch.Tensor,
    tile_expert: torch.Tensor,
    tile_start: torch.Tensor,
    tile_end: torch.Tensor,
    sorted_tok: torch.Tensor,
    m_pairs: int,
    group_size: int,
    gather_x: bool = True,
    block_m: int = 32,
) -> Optional[torch.Tensor]:
    if not _HAS_TRITON or not x.is_cuda or group_size % 8 != 0 or qpacked.shape[2] % 4 != 0:
        return None
    q32 = qpacked.view(torch.int32)
    N, K_WORDS = int(q32.shape[1]), int(q32.shape[2])
    K = K_WORDS * 8
    y = torch.empty((m_pairs, N), device=x.device, dtype=x.dtype)
    BLOCK_N = 64
    BLOCK_K = 64
    grid = (int(tile_expert.shape[0]), triton.cdiv(N, BLOCK_N))
    with torch.cuda.device(x.device):
        _int4_moe_grouped_gemm_kernel[grid](
            x, q32, scales,
            tile_expert, tile_start, tile_end, sorted_tok, y,
            N, K,
            x.stride(0), x.stride(1),
            q32.stride(0), q32.stride(1), q32.stride(2),
            scales.stride(0), scales.stride(1), scales.stride(2),
            y.stride(0), y.stride(1),
            GROUP_SIZE=group_size,
            GATHER_X=gather_x,
            BLOCK_M=block_m,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
            num_warps=4,
        )
    return y


def _triton_block_fp8_moe_gemv(
    x_pairs: torch.Tensor,
    qweight: torch.Tensor,
    scale_inv: torch.Tensor,
    expert_ids: torch.Tensor,
    block_size: Tuple[int, int],
    top_k: int = 8,
) -> Optional[torch.Tensor]:
    if not _HAS_TRITON or not x_pairs.is_cuda:
        return None
    by, bx = block_size
    if bx % 64 != 0:
        return None
    M_pairs, K = int(x_pairs.shape[0]), int(x_pairs.shape[1])
    N = int(qweight.shape[1])
    BLOCK_N = 32 if M_pairs <= 64 else 64
    BLOCK_K = 64
    n_tiles = triton.cdiv(N, BLOCK_N)
    k_tiles = triton.cdiv(K, BLOCK_K)
    m_tokens = max(1, M_pairs // max(1, int(top_k)))
    split_k = _choose_moe_split_k(m_tokens, M_pairs, K, k_tiles)
    y = torch.empty((split_k, M_pairs, N), device=x_pairs.device, dtype=(torch.float32 if split_k > 1 else x_pairs.dtype))
    grid = (M_pairs, n_tiles, split_k)
    with torch.cuda.device(x_pairs.device):
        _block_fp8_moe_gemv_kernel[grid](
            x_pairs, qweight, scale_inv, expert_ids, y,
            N, K, by, bx, split_k,
            x_pairs.stride(0), x_pairs.stride(1),
            qweight.stride(0), qweight.stride(1), qweight.stride(2),
            scale_inv.stride(0), scale_inv.stride(1), scale_inv.stride(2),
            y.stride(0), y.stride(1), y.stride(2),
            BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
            num_warps=2 if BLOCK_N == 32 else 4,
        )
    return y[0] if split_k == 1 else y.sum(dim=0).to(x_pairs.dtype)


def _triton_block_fp8_moe_gate_up_silu(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scale_inv: torch.Tensor,
    expert_ids: torch.Tensor,
    top_k: int,
    block_size: Tuple[int, int],
) -> Optional[torch.Tensor]:
    if not _HAS_TRITON or not x.is_cuda:
        return None
    by, bx = block_size
    if bx % 64 != 0:
        return None
    M_pairs = int(expert_ids.shape[0])
    I_DIM = int(qweight.shape[1]) // 2
    K = int(qweight.shape[2])
    BLOCK_N = 32 if M_pairs <= 64 else 64
    BLOCK_K = 64
    n_tiles = triton.cdiv(I_DIM, BLOCK_N)
    k_tiles = triton.cdiv(K, BLOCK_K)
    m_tokens = max(1, M_pairs // max(1, int(top_k)))
    split_k = _choose_moe_split_k(m_tokens, M_pairs, K, k_tiles)
    out_n = I_DIM if split_k == 1 else (2 * I_DIM)
    y = torch.empty((split_k, M_pairs, out_n), device=x.device, dtype=(torch.float32 if split_k > 1 else x.dtype))
    grid = (M_pairs, n_tiles, split_k)
    with torch.cuda.device(x.device):
        _block_fp8_moe_gate_up_silu_kernel[grid](
            x, qweight, scale_inv, expert_ids, y,
            I_DIM, K, int(top_k), by, bx, split_k,
            x.stride(0), x.stride(1),
            qweight.stride(0), qweight.stride(1), qweight.stride(2),
            scale_inv.stride(0), scale_inv.stride(1), scale_inv.stride(2),
            y.stride(0), y.stride(1), y.stride(2),
            BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
            num_warps=2 if BLOCK_N == 32 else 4,
        )
    if split_k == 1:
        return y[0]
    gu = y.sum(dim=0)
    g, u = gu.chunk(2, dim=-1)
    return (torch.nn.functional.silu(g) * u).to(x.dtype).contiguous()


def _triton_int4_moe_gemv(
    x_pairs: torch.Tensor,
    qpacked: torch.Tensor,
    scales: torch.Tensor,
    expert_ids: torch.Tensor,
    group_size: int,
    top_k: int = 8,
) -> Optional[torch.Tensor]:
    if not _HAS_TRITON or not x_pairs.is_cuda or group_size % 8 != 0 or qpacked.shape[2] % 4 != 0:
        return None
    group_words = group_size // 8
    if group_words < 4 or (group_words & (group_words - 1)) != 0:
        return None
    q32 = qpacked.view(torch.int32)
    M_pairs, K = int(x_pairs.shape[0]), int(x_pairs.shape[1])
    N, K_WORDS = int(q32.shape[1]), int(q32.shape[2])
    if K_WORDS % group_words != 0:
        return None
    BLOCK_N = 32 if M_pairs <= 64 else 64
    n_tiles = triton.cdiv(N, BLOCK_N)
    groups_total = K_WORDS // group_words
    m_tokens = max(1, M_pairs // max(1, int(top_k)))
    split_k = _choose_moe_split_k(m_tokens, M_pairs, K, groups_total)
    y = torch.empty((split_k, M_pairs, N), device=x_pairs.device, dtype=(torch.float32 if split_k > 1 else x_pairs.dtype))
    grid = (M_pairs, n_tiles, split_k)
    with torch.cuda.device(x_pairs.device):
        _int4_moe_gemv_kernel[grid](
            x_pairs, q32, scales, expert_ids, y,
            N, K_WORDS, group_words, split_k,
            x_pairs.stride(0), x_pairs.stride(1),
            q32.stride(0), q32.stride(1), q32.stride(2),
            scales.stride(0), scales.stride(1), scales.stride(2),
            y.stride(0), y.stride(1), y.stride(2),
            BLOCK_N=BLOCK_N,
            num_warps=2 if BLOCK_N == 32 else 4,
        )
    return y[0] if split_k == 1 else y.sum(dim=0).to(x_pairs.dtype)


def _triton_int4_moe_gate_up_silu(
    x: torch.Tensor,
    qpacked: torch.Tensor,
    scales: torch.Tensor,
    expert_ids: torch.Tensor,
    top_k: int,
    group_size: int,
) -> Optional[torch.Tensor]:
    if not _HAS_TRITON or not x.is_cuda or group_size % 8 != 0 or qpacked.shape[2] % 4 != 0:
        return None
    group_words = group_size // 8
    if group_words < 4 or (group_words & (group_words - 1)) != 0:
        return None
    q32 = qpacked.view(torch.int32)
    M_pairs = int(expert_ids.shape[0])
    I_DIM = int(q32.shape[1]) // 2
    K_WORDS = int(q32.shape[2])
    K = K_WORDS * 8
    if K_WORDS % group_words != 0:
        return None
    BLOCK_N = 32 if M_pairs <= 64 else 64
    n_tiles = triton.cdiv(I_DIM, BLOCK_N)
    groups_total = K_WORDS // group_words
    m_tokens = max(1, M_pairs // max(1, int(top_k)))
    split_k = _choose_moe_split_k(m_tokens, M_pairs, K, groups_total)
    out_n = I_DIM if split_k == 1 else (2 * I_DIM)
    y = torch.empty((split_k, M_pairs, out_n), device=x.device, dtype=(torch.float32 if split_k > 1 else x.dtype))
    grid = (M_pairs, n_tiles, split_k)
    with torch.cuda.device(x.device):
        _int4_moe_gate_up_silu_kernel[grid](
            x, q32, scales, expert_ids, y,
            I_DIM, K_WORDS, int(top_k), group_words, split_k,
            x.stride(0), x.stride(1),
            q32.stride(0), q32.stride(1), q32.stride(2),
            scales.stride(0), scales.stride(1), scales.stride(2),
            y.stride(0), y.stride(1), y.stride(2),
            BLOCK_N=BLOCK_N,
            num_warps=2 if BLOCK_N == 32 else 4,
        )
    if split_k == 1:
        return y[0]
    gu = y.sum(dim=0)
    g, u = gu.chunk(2, dim=-1)
    return (torch.nn.functional.silu(g) * u).to(x.dtype).contiguous()


def _dequantize_block_fp8(
    qweight: torch.Tensor,
    scale_inv: torch.Tensor,
    block_size: Tuple[int, int],
    dtype: torch.dtype,
) -> torch.Tensor:
    out_f, in_f = qweight.shape
    by, bx = block_size
    if out_f % by == 0 and in_f % bx == 0:
        # Fast zero-copy 4D view broadcast in compute dtype (4x less HBM bandwidth than float32 repeat_interleave).
        w = qweight.to(dtype).view(out_f // by, by, in_f // bx, bx)
        s = scale_inv.to(dtype).view(out_f // by, 1, in_f // bx, 1)
        return (w * s).reshape(out_f, in_f)
    scale = scale_inv.to(dtype).repeat_interleave(by, dim=0).repeat_interleave(bx, dim=1)[:out_f, :in_f]
    return qweight.to(dtype) * scale


class _BlockFP8Linear(nn.Module):
    """Native block-scaled FP8 E4M3 Linear for official Kimi K2 & DeepSeek-V3/R1 checkpoints (1 byte/param)."""

    def __init__(
        self,
        qweight: torch.Tensor,
        weight_scale_inv: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
        block_size: Tuple[int, int] = (128, 128),
    ) -> None:
        super().__init__()
        self.out_features, self.in_features = int(qweight.shape[0]), int(qweight.shape[1])
        self.block_size = (int(block_size[0]), int(block_size[1]))
        self.register_buffer("qweight", qweight.contiguous())
        self.register_buffer("weight_scale_inv", weight_scale_inv.to(torch.float32).contiguous())
        self.bias = nn.Parameter(bias.detach().clone(), requires_grad=False) if bias is not None else None
        self._triton_ok = _HAS_TRITON and qweight.is_cuda

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._triton_ok:
            try:
                out = _triton_block_fp8_linear(x, self.qweight, self.weight_scale_inv, self.block_size, self.bias)
                if out is not None:
                    return out
            except Exception:
                self._triton_ok = False
        w = _dequantize_block_fp8(self.qweight, self.weight_scale_inv, self.block_size, x.dtype)
        return torch.nn.functional.linear(x, w, self.bias)


class _FP8OffloadEmbedding(nn.Module):
    """Compact FP8 E4M3 embedding table with per-tensor scale (CPU-offloaded by default for Qwen4 PLE).

    Exposes `.weight` on its storage device so HF's `Qwen4MoeTextNGramEmbedding.forward` routes
    integer IDs to CPU, gathers only the few needed rows (~4 KB/token), rescales, and copies to GPU.
    Uses direct NumPy gather on CPU (~0.016 ms vs ~15-125 ms PyTorch OpenMP `aten::index` contention!).
    """

    def __init__(self, weight_fp8: torch.Tensor, weight_scale: torch.Tensor, compute_dtype: torch.dtype) -> None:
        super().__init__()
        self.compute_dtype = compute_dtype
        self.register_buffer("weight", weight_fp8.contiguous())
        self.register_buffer("weight_scale", weight_scale.to(compute_dtype).contiguous())
        self._weight_u8_np = self.weight.view(torch.uint8).numpy() if self.weight.device.type == "cpu" else None

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        if self._weight_u8_np is not None and input_ids.device.type == "cpu":
            raw_u8 = torch.from_numpy(self._weight_u8_np[input_ids.numpy()])
        else:
            raw_u8 = self.weight.view(torch.uint8)[input_ids]
        rows = raw_u8.view(self.weight.dtype).to(self.compute_dtype)
        return rows * self.weight_scale


def _dequant_block_fp8_3d(
    qweight: torch.Tensor,
    scale_inv: torch.Tensor,
    block_size: Tuple[int, int],
    dtype: torch.dtype,
) -> torch.Tensor:
    m, out_f, in_f = qweight.shape
    by, bx = block_size
    if out_f % by == 0 and in_f % bx == 0:
        w = qweight.to(dtype).view(m, out_f // by, by, in_f // bx, bx)
        s = scale_inv.to(dtype).view(m, out_f // by, 1, in_f // bx, 1)
        return (w * s).reshape(m, out_f, in_f)
    s = scale_inv.to(dtype).repeat_interleave(by, dim=1).repeat_interleave(bx, dim=2)[:, :out_f, :in_f]
    return qweight.to(dtype) * s


class _BlockFP8FusedExperts(nn.Module):
    """Vectorized block-FP8 3D MoE experts for Qwen4 / Qwen3.8-Flash-Next (dequantizes ONLY active experts!)."""

    def __init__(
        self,
        num_experts: int,
        hidden_dim: int,
        intermediate_dim: int,
        act_fn: Any,
        block_size: Tuple[int, int],
        device: torch.device,
        dtype: torch.dtype,
        tp_size: int = 1,
        tp_group: Any = None,
    ) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.hidden_dim = hidden_dim
        self.intermediate_dim = intermediate_dim
        self.act_fn = act_fn
        self.block_size = block_size
        self.tp_size = max(1, int(tp_size))
        self.tp_group = tp_group
        by, bx = block_size
        self.register_buffer("gate_up_qweight", torch.empty((num_experts, 2 * intermediate_dim, hidden_dim), dtype=torch.float8_e4m3fn, device=device))
        self.register_buffer("gate_up_scale_inv", torch.empty((num_experts, math.ceil((2 * intermediate_dim) / by), math.ceil(hidden_dim / bx)), dtype=dtype, device=device))
        self.register_buffer("down_qweight", torch.empty((num_experts, hidden_dim, intermediate_dim), dtype=torch.float8_e4m3fn, device=device))
        self.register_buffer("down_scale_inv", torch.empty((num_experts, math.ceil(hidden_dim / by), math.ceil(intermediate_dim / bx)), dtype=dtype, device=device))
        self._triton_ok = _HAS_TRITON and device.type == "cuda"
        self._is_silu = isinstance(act_fn, nn.SiLU) or "silu" in type(act_fn).__name__.lower() or getattr(act_fn, "__name__", "").lower() == "silu"
        self.defer_all_reduce = False

    def _maybe_all_reduce(self, out: torch.Tensor) -> torch.Tensor:
        if self.tp_size > 1 and not self.defer_all_reduce:
            dist = getattr(torch, "distributed", None)
            if dist is not None and dist.is_available() and dist.is_initialized():
                dist.all_reduce(out, op=dist.ReduceOp.SUM, group=self.tp_group)
        return out

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        T, H = hidden_states.shape
        K = top_k_index.shape[1]
        dt = hidden_states.dtype

        # Prefill / medium-to-large batch (T >= 32): GPU token-by-expert sorting + grouped tiled Triton GEMM
        # reading each active expert's FP8 weights ONCE across all tokens routed to it (ZERO CPU syncs!).
        if T >= 32 and self._triton_ok:
            try:
                block_m = 32
                order, sorted_tok, tile_expert, tile_start, tile_end, _counts = _build_moe_grouped_schedule(
                    top_k_index, self.num_experts, block_m=block_m
                )
                m_pairs = T * K
                gu = _triton_block_fp8_moe_grouped_gemm(
                    hidden_states.contiguous(),
                    self.gate_up_qweight,
                    self.gate_up_scale_inv,
                    tile_expert,
                    tile_start,
                    tile_end,
                    sorted_tok,
                    m_pairs,
                    self.block_size,
                    gather_x=True,
                    block_m=block_m,
                )
                if gu is not None:
                    g, u = gu.chunk(2, dim=-1)
                    act = (self.act_fn(g) * u).contiguous()
                    dn = _triton_block_fp8_moe_grouped_gemm(
                        act,
                        self.down_qweight,
                        self.down_scale_inv,
                        tile_expert,
                        tile_start,
                        tile_end,
                        sorted_tok,
                        m_pairs,
                        self.block_size,
                        gather_x=False,
                        block_m=block_m,
                    )
                    if dn is not None:
                        sorted_w = top_k_weights.reshape(-1).index_select(0, order).to(dt).unsqueeze(-1)
                        final_hidden_states = torch.zeros_like(hidden_states)
                        final_hidden_states.index_add_(0, sorted_tok, dn * sorted_w)
                        return self._maybe_all_reduce(final_hidden_states)
            except Exception:
                self._triton_ok = False

        if T <= 256:
            flat_e = top_k_index.reshape(-1)
            if self._triton_ok:
                try:
                    act = None
                    if self._is_silu and T * K <= 2048:
                        act = _triton_block_fp8_moe_gate_up_silu(
                            hidden_states.contiguous(), self.gate_up_qweight, self.gate_up_scale_inv, flat_e, K, self.block_size
                        )
                    if act is None:
                        x_pairs = hidden_states.unsqueeze(1).expand(T, K, H).reshape(T * K, H).contiguous()
                        gu = _triton_block_fp8_moe_gemv(x_pairs, self.gate_up_qweight, self.gate_up_scale_inv, flat_e, self.block_size, top_k=K)
                        if gu is not None:
                            g, u = gu.chunk(2, dim=-1)
                            act = (self.act_fn(g) * u).contiguous()
                    if act is not None:
                        dn = _triton_block_fp8_moe_gemv(act, self.down_qweight, self.down_scale_inv, flat_e, self.block_size, top_k=K)
                        if dn is not None:
                            return self._maybe_all_reduce((dn.view(T, K, H) * top_k_weights.to(dt).unsqueeze(-1)).sum(dim=1))
                except Exception:
                    self._triton_ok = False
            if T <= 32:
                # Zero-loop, zero-sync vectorized decode / spec-tree verify / micro-batch path!
                gu_w = _dequant_block_fp8_3d(self.gate_up_qweight.index_select(0, flat_e), self.gate_up_scale_inv.index_select(0, flat_e), self.block_size, dt)
                x_rep = hidden_states.unsqueeze(1).expand(T, K, H).reshape(T * K, H, 1)
                gu = torch.bmm(gu_w, x_rep).squeeze(-1)
                g, u = gu.chunk(2, dim=-1)
                act = (self.act_fn(g) * u).unsqueeze(-1)
                dn_w = _dequant_block_fp8_3d(self.down_qweight.index_select(0, flat_e), self.down_scale_inv.index_select(0, flat_e), self.block_size, dt)
                out = torch.bmm(dn_w, act).squeeze(-1).view(T, K, H)
                return self._maybe_all_reduce((out * top_k_weights.to(dt).unsqueeze(-1)).sum(dim=1))

        # Non-Triton (CPU / MPS) sorted fallback: sort once by expert ID (avoids O(E*T*K) torch.where scans!)
        final_hidden_states = torch.zeros_like(hidden_states)
        flat_e = top_k_index.reshape(-1)
        order = torch.argsort(flat_e, stable=False)
        sorted_tok = torch.div(order, K, rounding_mode="floor")
        sorted_w = top_k_weights.reshape(-1).index_select(0, order).to(dt).unsqueeze(-1)
        counts = torch.bincount(flat_e, minlength=self.num_experts)
        nz = torch.nonzero(counts, as_tuple=False).reshape(-1)
        ends = torch.cumsum(counts, dim=0)
        starts = ends - counts
        chunk = 64
        for start in range(0, nz.numel(), chunk):
            e_sub = nz[start : start + chunk]
            gu_sub = _dequant_block_fp8_3d(self.gate_up_qweight.index_select(0, e_sub), self.gate_up_scale_inv.index_select(0, e_sub), self.block_size, dt)
            dn_sub = _dequant_block_fp8_3d(self.down_qweight.index_select(0, e_sub), self.down_scale_inv.index_select(0, e_sub), self.block_size, dt)
            s_list = starts.index_select(0, e_sub).tolist()
            e_list = ends.index_select(0, e_sub).tolist()
            for j, (s_i, e_i) in enumerate(zip(s_list, e_list)):
                tok_idx = sorted_tok[s_i:e_i]
                cur = hidden_states.index_select(0, tok_idx)
                g, u = torch.nn.functional.linear(cur, gu_sub[j]).chunk(2, dim=-1)
                h = torch.nn.functional.linear(self.act_fn(g) * u, dn_sub[j]) * sorted_w[s_i:e_i]
                final_hidden_states.index_add_(0, tok_idx, h)
        return self._maybe_all_reduce(final_hidden_states)


def _dequant_int4_3d(qpacked: torch.Tensor, scales: torch.Tensor, group_size: int, dtype: torch.dtype) -> torch.Tensor:
    m, out_f, half_in = qpacked.shape
    in_f = half_in * 2
    lo = (qpacked & 0x0F).to(dtype) - 8.0
    hi = ((qpacked >> 4) & 0x0F).to(dtype) - 8.0
    unpacked = torch.stack((lo, hi), dim=-1).view(m, out_f, in_f // group_size, group_size)
    return (unpacked * scales.to(dtype).unsqueeze(-1)).reshape(m, out_f, in_f)


def _pack_int4_2d(w: torch.Tensor, group_size: int, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
    out_f, in_f = w.shape
    wf = w.float().view(out_f, in_f // group_size, group_size)
    scale = (wf.abs().amax(dim=-1, keepdim=True) / 7.0).clamp(min=1e-8)
    q = (torch.round(wf / scale).clamp(-8, 7).to(torch.int16) + 8).view(out_f, in_f).to(torch.uint8)
    packed = (q[:, 0::2] & 0x0F) | ((q[:, 1::2] & 0x0F) << 4)
    return packed.contiguous(), scale.squeeze(-1).to(dtype).contiguous()


class _PackedInt4FusedExperts(nn.Module):
    """Packed group-64 INT4 3D MoE experts (~50% less VRAM than FP8, unpacks ONLY active experts!)."""

    def __init__(
        self,
        num_experts: int,
        hidden_dim: int,
        intermediate_dim: int,
        act_fn: Any,
        group_size: int,
        device: torch.device,
        dtype: torch.dtype,
        tp_size: int = 1,
        tp_group: Any = None,
    ) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.hidden_dim = hidden_dim
        self.intermediate_dim = intermediate_dim
        self.act_fn = act_fn
        self.group_size = group_size
        self.tp_size = max(1, int(tp_size))
        self.tp_group = tp_group
        self.register_buffer("gate_up_q", torch.empty((num_experts, 2 * intermediate_dim, hidden_dim // 2), dtype=torch.uint8, device=device))
        self.register_buffer("gate_up_s", torch.empty((num_experts, 2 * intermediate_dim, hidden_dim // group_size), dtype=dtype, device=device))
        self.register_buffer("down_q", torch.empty((num_experts, hidden_dim, intermediate_dim // 2), dtype=torch.uint8, device=device))
        self.register_buffer("down_s", torch.empty((num_experts, hidden_dim, intermediate_dim // group_size), dtype=dtype, device=device))
        self._triton_ok = _HAS_TRITON and device.type == "cuda"
        self._is_silu = isinstance(act_fn, nn.SiLU) or "silu" in type(act_fn).__name__.lower() or getattr(act_fn, "__name__", "").lower() == "silu"
        self.defer_all_reduce = False

    def _maybe_all_reduce(self, out: torch.Tensor) -> torch.Tensor:
        if self.tp_size > 1 and not self.defer_all_reduce:
            dist = getattr(torch, "distributed", None)
            if dist is not None and dist.is_available() and dist.is_initialized():
                dist.all_reduce(out, op=dist.ReduceOp.SUM, group=self.tp_group)
        return out

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        T, H = hidden_states.shape
        K = top_k_index.shape[1]
        dt = hidden_states.dtype

        # Prefill / medium-to-large batch (T >= 32): GPU token-by-expert sorting + grouped tiled Triton GEMM
        # reading each active expert's INT4 weights ONCE across all tokens routed to it (ZERO CPU syncs!).
        if T >= 32 and self._triton_ok:
            try:
                block_m = 32
                order, sorted_tok, tile_expert, tile_start, tile_end, _counts = _build_moe_grouped_schedule(
                    top_k_index, self.num_experts, block_m=block_m
                )
                m_pairs = T * K
                gu = _triton_int4_moe_grouped_gemm(
                    hidden_states.contiguous(),
                    self.gate_up_q,
                    self.gate_up_s,
                    tile_expert,
                    tile_start,
                    tile_end,
                    sorted_tok,
                    m_pairs,
                    self.group_size,
                    gather_x=True,
                    block_m=block_m,
                )
                if gu is not None:
                    g, u = gu.chunk(2, dim=-1)
                    act = (self.act_fn(g) * u).contiguous()
                    dn = _triton_int4_moe_grouped_gemm(
                        act,
                        self.down_q,
                        self.down_s,
                        tile_expert,
                        tile_start,
                        tile_end,
                        sorted_tok,
                        m_pairs,
                        self.group_size,
                        gather_x=False,
                        block_m=block_m,
                    )
                    if dn is not None:
                        sorted_w = top_k_weights.reshape(-1).index_select(0, order).to(dt).unsqueeze(-1)
                        final_hidden_states = torch.zeros_like(hidden_states)
                        final_hidden_states.index_add_(0, sorted_tok, dn * sorted_w)
                        return self._maybe_all_reduce(final_hidden_states)
            except Exception:
                self._triton_ok = False

        if T <= 256:
            flat_e = top_k_index.reshape(-1)
            if self._triton_ok:
                try:
                    act = None
                    if self._is_silu and T * K <= 2048:
                        act = _triton_int4_moe_gate_up_silu(
                            hidden_states.contiguous(), self.gate_up_q, self.gate_up_s, flat_e, K, self.group_size
                        )
                    if act is None:
                        x_pairs = hidden_states.unsqueeze(1).expand(T, K, H).reshape(T * K, H).contiguous()
                        gu = _triton_int4_moe_gemv(x_pairs, self.gate_up_q, self.gate_up_s, flat_e, self.group_size, top_k=K)
                        if gu is not None:
                            g, u = gu.chunk(2, dim=-1)
                            act = (self.act_fn(g) * u).contiguous()
                    if act is not None:
                        dn = _triton_int4_moe_gemv(act, self.down_q, self.down_s, flat_e, self.group_size, top_k=K)
                        if dn is not None:
                            return self._maybe_all_reduce((dn.view(T, K, H) * top_k_weights.to(dt).unsqueeze(-1)).sum(dim=1))
                except Exception:
                    self._triton_ok = False
            if T <= 32:
                gu_w = _dequant_int4_3d(self.gate_up_q.index_select(0, flat_e), self.gate_up_s.index_select(0, flat_e), self.group_size, dt)
                x_rep = hidden_states.unsqueeze(1).expand(T, K, H).reshape(T * K, H, 1)
                gu = torch.bmm(gu_w, x_rep).squeeze(-1)
                g, u = gu.chunk(2, dim=-1)
                act = (self.act_fn(g) * u).unsqueeze(-1)
                dn_w = _dequant_int4_3d(self.down_q.index_select(0, flat_e), self.down_s.index_select(0, flat_e), self.group_size, dt)
                out = torch.bmm(dn_w, act).squeeze(-1).view(T, K, H)
                return self._maybe_all_reduce((out * top_k_weights.to(dt).unsqueeze(-1)).sum(dim=1))

        # Non-Triton (CPU / MPS) sorted fallback: sort once by expert ID (avoids O(E*T*K) torch.where scans!)
        final_hidden_states = torch.zeros_like(hidden_states)
        flat_e = top_k_index.reshape(-1)
        order = torch.argsort(flat_e, stable=False)
        sorted_tok = torch.div(order, K, rounding_mode="floor")
        sorted_w = top_k_weights.reshape(-1).index_select(0, order).to(dt).unsqueeze(-1)
        counts = torch.bincount(flat_e, minlength=self.num_experts)
        nz = torch.nonzero(counts, as_tuple=False).reshape(-1)
        ends = torch.cumsum(counts, dim=0)
        starts = ends - counts
        chunk = 64
        for start in range(0, nz.numel(), chunk):
            e_sub = nz[start : start + chunk]
            gu_sub = _dequant_int4_3d(self.gate_up_q.index_select(0, e_sub), self.gate_up_s.index_select(0, e_sub), self.group_size, dt)
            dn_sub = _dequant_int4_3d(self.down_q.index_select(0, e_sub), self.down_s.index_select(0, e_sub), self.group_size, dt)
            s_list = starts.index_select(0, e_sub).tolist()
            e_list = ends.index_select(0, e_sub).tolist()
            for j, (s_i, e_i) in enumerate(zip(s_list, e_list)):
                tok_idx = sorted_tok[s_i:e_i]
                cur = hidden_states.index_select(0, tok_idx)
                g, u = torch.nn.functional.linear(cur, gu_sub[j]).chunk(2, dim=-1)
                h = torch.nn.functional.linear(self.act_fn(g) * u, dn_sub[j]) * sorted_w[s_i:e_i]
                final_hidden_states.index_add_(0, tok_idx, h)
        return self._maybe_all_reduce(final_hidden_states)


def _available_host_ram_bytes() -> int:
    """Return available system RAM in bytes (safe cross-platform: /proc/meminfo on Linux, sysconf/ctypes fallback)."""
    try:
        if os.path.exists("/proc/meminfo"):
            with open("/proc/meminfo", "r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("MemAvailable:"):
                        return int(line.split()[1]) * 1024
    except Exception:
        pass
    try:
        pages = os.sysconf("SC_AVPHYS_PAGES")
        psize = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and psize > 0:
            return int(pages) * int(psize)
    except Exception:
        pass
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        psize = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and psize > 0:
            return int(pages * psize * 0.6)
    except Exception:
        pass
    return 0


_OFFLOAD_PIN_POOL: Dict[str, Tuple[Optional[torch.Tensor], Optional[Any]]] = {}


def _get_shared_pin_staging(device: torch.device, nbytes: int) -> Tuple[Optional[torch.Tensor], Optional[Any]]:
    """Return a shared per-device pinned uint8 staging buffer + CUDA event for race-free async DMA."""
    if device.type != "cuda" or not torch.cuda.is_available() or nbytes <= 0:
        return None, None
    key = str(device)
    entry = _OFFLOAD_PIN_POOL.get(key)
    if entry is not None:
        buf, ev = entry
        if buf is None or buf.numel() >= nbytes:
            return buf, ev
        # Growing buffer: wait for any prior DMA before replacing.
        if ev is not None:
            try:
                ev.synchronize()
            except Exception:
                pass
    try:
        with torch.cuda.device(device):
            buf = torch.empty((nbytes,), dtype=torch.uint8, pin_memory=True)
            ev = torch.cuda.Event()
        _OFFLOAD_PIN_POOL[key] = (buf, ev)
        return buf, ev
    except Exception:
        _OFFLOAD_PIN_POOL[key] = (None, None)
        return None, None


class _OffloadedFusedExperts(nn.Module):
    """Hybrid VRAM-LRU + Host-RAM 3D MoE experts (supports BOTH packed INT4 and native Block-FP8).

    Keeps all `E` experts in system DDR5 RAM and caches the `cache_slots` hottest experts in fast GPU
    VRAM. Active experts already in VRAM run with zero PCIe traffic; cold misses DMA over PCIe via a
    small reusable pinned staging buffer (~8-16 MB) directly into LRU victim slots and execute through
    the same fused Triton INT4 / Block-FP8 MoE kernels on GPU.
    """

    def __init__(
        self,
        num_experts: int,
        hidden_dim: int,
        intermediate_dim: int,
        act_fn: Any,
        mode: str,  # "int4" or "fp8"
        cache_slots: int,
        device: torch.device,
        dtype: torch.dtype,
        group_size: int = 64,
        block_size: Tuple[int, int] = (128, 128),
    ) -> None:
        super().__init__()
        self.num_experts = int(num_experts)
        self.hidden_dim = int(hidden_dim)
        self.intermediate_dim = int(intermediate_dim)
        self.act_fn = act_fn
        self.mode = mode
        self.group_size = int(group_size)
        self.block_size = (int(block_size[0]), int(block_size[1]))
        self.gpu_device = device
        self.compute_dtype = dtype
        self.cache_slots = max(1, min(int(cache_slots), self.num_experts))
        self._triton_ok = _HAS_TRITON and device.type == "cuda"
        self._is_silu = isinstance(act_fn, nn.SiLU) or "silu" in type(act_fn).__name__.lower() or getattr(act_fn, "__name__", "").lower() == "silu"

        E, H, I, C = self.num_experts, self.hidden_dim, self.intermediate_dim, self.cache_slots
        if mode == "int4":
            self.gate_up_q_cpu = torch.empty((E, 2 * I, H // 2), dtype=torch.uint8, device="cpu")
            self.gate_up_s_cpu = torch.empty((E, 2 * I, H // self.group_size), dtype=dtype, device="cpu")
            self.down_q_cpu = torch.empty((E, H, I // 2), dtype=torch.uint8, device="cpu")
            self.down_s_cpu = torch.empty((E, H, I // self.group_size), dtype=dtype, device="cpu")
            self.register_buffer("gate_up_q", torch.empty((C, 2 * I, H // 2), dtype=torch.uint8, device=device))
            self.register_buffer("gate_up_s", torch.empty((C, 2 * I, H // self.group_size), dtype=dtype, device=device))
            self.register_buffer("down_q", torch.empty((C, H, I // 2), dtype=torch.uint8, device=device))
            self.register_buffer("down_s", torch.empty((C, H, I // self.group_size), dtype=dtype, device=device))
        else:
            by, bx = self.block_size
            self.gate_up_q_cpu = torch.empty((E, 2 * I, H), dtype=torch.float8_e4m3fn, device="cpu")
            self.gate_up_s_cpu = torch.empty((E, math.ceil((2 * I) / by), math.ceil(H / bx)), dtype=dtype, device="cpu")
            self.down_q_cpu = torch.empty((E, H, I), dtype=torch.float8_e4m3fn, device="cpu")
            self.down_s_cpu = torch.empty((E, math.ceil(H / by), math.ceil(I / bx)), dtype=dtype, device="cpu")
            self.register_buffer("gate_up_q", torch.empty((C, 2 * I, H), dtype=torch.float8_e4m3fn, device=device))
            self.register_buffer("gate_up_s", torch.empty((C, math.ceil((2 * I) / by), math.ceil(H / bx)), dtype=dtype, device=device))
            self.register_buffer("down_q", torch.empty((C, H, I), dtype=torch.float8_e4m3fn, device=device))
            self.register_buffer("down_s", torch.empty((C, math.ceil(H / by), math.ceil(I / bx)), dtype=dtype, device=device))

        # Precompute 64-byte aligned offsets inside one shared per-device pinned staging buffer so
        # a 48-80 layer MoE only locks ~2-8 MB of pinned RAM total (safe even under low ulimit -l).
        def _aligned(n: int) -> int:
            return (n + 63) & ~63

        self._s_specs = [
            (self.gate_up_q_cpu.shape[1:], self.gate_up_q_cpu.dtype, self.gate_up_q_cpu[0].numel() * self.gate_up_q_cpu.element_size()),
            (self.gate_up_s_cpu.shape[1:], self.gate_up_s_cpu.dtype, self.gate_up_s_cpu[0].numel() * self.gate_up_s_cpu.element_size()),
            (self.down_q_cpu.shape[1:], self.down_q_cpu.dtype, self.down_q_cpu[0].numel() * self.down_q_cpu.element_size()),
            (self.down_s_cpu.shape[1:], self.down_s_cpu.dtype, self.down_s_cpu[0].numel() * self.down_s_cpu.element_size()),
        ]
        off = 0
        self._s_offsets: List[int] = []
        for _sh, _dt, nb in self._s_specs:
            self._s_offsets.append(off)
            off += _aligned(nb)
        self._stage_total_bytes = off
        if device.type == "cuda":
            _get_shared_pin_staging(device, self._stage_total_bytes)

        self._expert_to_slot: List[int] = [-1] * E
        self._slot_to_expert: List[int] = [-1] * C
        self._slot_tick: List[int] = [0] * C
        self._clock = 0
        self.hits = 0
        self.misses = 0

    def gpu_bytes(self) -> int:
        return (
            self.gate_up_q.numel() * self.gate_up_q.element_size()
            + self.gate_up_s.numel() * self.gate_up_s.element_size()
            + self.down_q.numel() * self.down_q.element_size()
            + self.down_s.numel() * self.down_s.element_size()
        )

    def ram_bytes(self) -> int:
        return (
            self.gate_up_q_cpu.numel() * self.gate_up_q_cpu.element_size()
            + self.gate_up_s_cpu.numel() * self.gate_up_s_cpu.element_size()
            + self.down_q_cpu.numel() * self.down_q_cpu.element_size()
            + self.down_s_cpu.numel() * self.down_s_cpu.element_size()
        )

    def _copy_expert_to_slot(self, e_id: int, slot: int) -> None:
        pin_buf, pin_ev = _get_shared_pin_staging(self.gpu_device, self._stage_total_bytes)
        if pin_buf is not None and pin_ev is not None:
            pin_ev.synchronize()
            srcs = (
                self.gate_up_q_cpu[e_id],
                self.gate_up_s_cpu[e_id],
                self.down_q_cpu[e_id],
                self.down_s_cpu[e_id],
            )
            dsts = (
                self.gate_up_q[slot],
                self.gate_up_s[slot],
                self.down_q[slot],
                self.down_s[slot],
            )
            for idx, (src, dst) in enumerate(zip(srcs, dsts)):
                shape, dt, nb = self._s_specs[idx]
                o0 = self._s_offsets[idx]
                view = pin_buf[o0 : o0 + nb].view(dt).view(shape)
                view.copy_(src)
                dst.copy_(view, non_blocking=True)
            pin_ev.record()
            return
        self.gate_up_q[slot].copy_(self.gate_up_q_cpu[e_id], non_blocking=False)
        self.gate_up_s[slot].copy_(self.gate_up_s_cpu[e_id], non_blocking=False)
        self.down_q[slot].copy_(self.down_q_cpu[e_id], non_blocking=False)
        self.down_s[slot].copy_(self.down_s_cpu[e_id], non_blocking=False)

    def warm_initial_slots(self) -> None:
        """Populate GPU LRU slots 0..cache_slots-1 after shard loading finishes."""
        for slot in range(self.cache_slots):
            self._copy_expert_to_slot(slot, slot)
            self._expert_to_slot[slot] = slot
            self._slot_to_expert[slot] = slot
            self._slot_tick[slot] = 1
        self._clock = 1

    def _ensure_resident(self, uniq_experts: List[int]) -> None:
        needed = set(uniq_experts)
        self._clock += 1
        tick = self._clock
        e2s = self._expert_to_slot
        s2e = self._slot_to_expert
        st = self._slot_tick
        C = self.cache_slots
        for e_id in uniq_experts:
            slot = e2s[e_id]
            if slot >= 0:
                st[slot] = tick
                self.hits += 1
                continue
            self.misses += 1
            # Pick oldest LRU victim slot not needed by this batch.
            victim = -1
            victim_tick = 1 << 62
            for s in range(C):
                occ = s2e[s]
                if occ < 0:
                    victim = s
                    break
                if occ not in needed and st[s] < victim_tick:
                    victim = s
                    victim_tick = st[s]
            if victim < 0:
                victim = 0
            old_e = s2e[victim]
            if old_e >= 0:
                e2s[old_e] = -1
            self._copy_expert_to_slot(e_id, victim)
            e2s[e_id] = victim
            s2e[victim] = e_id
            st[victim] = tick

    def _run_cached_gpu(
        self,
        hidden_states: torch.Tensor,
        slot_ids: torch.Tensor,
        top_k_weights: torch.Tensor,
        T: int,
        K: int,
        H: int,
    ) -> torch.Tensor:
        dt = hidden_states.dtype
        if self.mode == "int4":
            if self._triton_ok:
                try:
                    act = None
                    if self._is_silu and T * K <= 2048:
                        act = _triton_int4_moe_gate_up_silu(
                            hidden_states.contiguous(), self.gate_up_q, self.gate_up_s, slot_ids, K, self.group_size
                        )
                    if act is None:
                        x_pairs = hidden_states.unsqueeze(1).expand(T, K, H).reshape(T * K, H).contiguous()
                        gu = _triton_int4_moe_gemv(x_pairs, self.gate_up_q, self.gate_up_s, slot_ids, self.group_size)
                        if gu is not None:
                            g, u = gu.chunk(2, dim=-1)
                            act = (self.act_fn(g) * u).contiguous()
                    if act is not None:
                        dn = _triton_int4_moe_gemv(act, self.down_q, self.down_s, slot_ids, self.group_size)
                        if dn is not None:
                            return (dn.view(T, K, H) * top_k_weights.to(dt).unsqueeze(-1)).sum(dim=1)
                except Exception:
                    self._triton_ok = False
            gu_w = _dequant_int4_3d(self.gate_up_q.index_select(0, slot_ids), self.gate_up_s.index_select(0, slot_ids), self.group_size, dt)
            x_rep = hidden_states.unsqueeze(1).expand(T, K, H).reshape(T * K, H, 1)
            gu = torch.bmm(gu_w, x_rep).squeeze(-1)
            g, u = gu.chunk(2, dim=-1)
            act = (self.act_fn(g) * u).unsqueeze(-1)
            dn_w = _dequant_int4_3d(self.down_q.index_select(0, slot_ids), self.down_s.index_select(0, slot_ids), self.group_size, dt)
            out = torch.bmm(dn_w, act).squeeze(-1).view(T, K, H)
            return (out * top_k_weights.to(dt).unsqueeze(-1)).sum(dim=1)

        # Native Block-FP8 mode on cached GPU slots
        if self._triton_ok:
            try:
                act = None
                if self._is_silu and T * K <= 2048:
                    act = _triton_block_fp8_moe_gate_up_silu(
                        hidden_states.contiguous(), self.gate_up_q, self.gate_up_s, slot_ids, K, self.block_size
                    )
                if act is None:
                    x_pairs = hidden_states.unsqueeze(1).expand(T, K, H).reshape(T * K, H).contiguous()
                    gu = _triton_block_fp8_moe_gemv(x_pairs, self.gate_up_q, self.gate_up_s, slot_ids, self.block_size)
                    if gu is not None:
                        g, u = gu.chunk(2, dim=-1)
                        act = (self.act_fn(g) * u).contiguous()
                if act is not None:
                    dn = _triton_block_fp8_moe_gemv(act, self.down_q, self.down_s, slot_ids, self.block_size)
                    if dn is not None:
                        return (dn.view(T, K, H) * top_k_weights.to(dt).unsqueeze(-1)).sum(dim=1)
            except Exception:
                self._triton_ok = False
        gu_w = _dequant_block_fp8_3d(self.gate_up_q.index_select(0, slot_ids), self.gate_up_s.index_select(0, slot_ids), self.block_size, dt)
        x_rep = hidden_states.unsqueeze(1).expand(T, K, H).reshape(T * K, H, 1)
        gu = torch.bmm(gu_w, x_rep).squeeze(-1)
        g, u = gu.chunk(2, dim=-1)
        act = (self.act_fn(g) * u).unsqueeze(-1)
        dn_w = _dequant_block_fp8_3d(self.down_q.index_select(0, slot_ids), self.down_s.index_select(0, slot_ids), self.block_size, dt)
        out = torch.bmm(dn_w, act).squeeze(-1).view(T, K, H)
        return (out * top_k_weights.to(dt).unsqueeze(-1)).sum(dim=1)

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        T, H = hidden_states.shape
        K = top_k_index.shape[1]
        dt = hidden_states.dtype
        flat_e_cpu = top_k_index.reshape(-1).tolist()
        uniq = list(dict.fromkeys(flat_e_cpu))

        if T <= 256 and len(uniq) <= self.cache_slots:
            with torch.cuda.device(self.gpu_device):
                self._ensure_resident(uniq)
                slot_ids = torch.tensor(
                    [self._expert_to_slot[e] for e in flat_e_cpu],
                    device=hidden_states.device,
                    dtype=torch.long,
                )
                return self._run_cached_gpu(hidden_states, slot_ids, top_k_weights, T, K, H)

        # Large prefill path (unique active experts > GPU LRU capacity): stream in bounded chunks.
        final_hidden_states = torch.zeros_like(hidden_states)
        chunk = max(1, min(32, self.cache_slots))
        for start in range(0, len(uniq), chunk):
            sub = uniq[start : start + chunk]
            with torch.cuda.device(self.gpu_device):
                self._ensure_resident(sub)
                slots_t = torch.tensor([self._expert_to_slot[e] for e in sub], device=self.gpu_device, dtype=torch.long)
                if self.mode == "int4":
                    gu_sub = _dequant_int4_3d(self.gate_up_q.index_select(0, slots_t), self.gate_up_s.index_select(0, slots_t), self.group_size, dt)
                    dn_sub = _dequant_int4_3d(self.down_q.index_select(0, slots_t), self.down_s.index_select(0, slots_t), self.group_size, dt)
                else:
                    gu_sub = _dequant_block_fp8_3d(self.gate_up_q.index_select(0, slots_t), self.gate_up_s.index_select(0, slots_t), self.block_size, dt)
                    dn_sub = _dequant_block_fp8_3d(self.down_q.index_select(0, slots_t), self.down_s.index_select(0, slots_t), self.block_size, dt)
                for j, e_id in enumerate(sub):
                    tok_idx, k_pos = torch.where(top_k_index == e_id)
                    cur = hidden_states.index_select(0, tok_idx)
                    g, u = torch.nn.functional.linear(cur, gu_sub[j]).chunk(2, dim=-1)
                    h = torch.nn.functional.linear(self.act_fn(g) * u, dn_sub[j])
                    h = h * top_k_weights[tok_idx, k_pos].to(dt).unsqueeze(-1)
                    final_hidden_states.index_add_(0, tok_idx, h)
        return final_hidden_states


def _load_fused_fp8_experts_batch(
    root: nn.Module,
    specs: List[Tuple[str, str, torch.device, nn.Module]],
    tensor_map: Dict[str, Path],
    dtype: torch.dtype,
    default_block_size: Tuple[int, int] = (128, 128),
    quantize_bits: int = 0,
    tp_rank: int = 0,
    tp_size: int = 1,
    tp_group: Any = None,
) -> Tuple[int, str, int]:
    """Stream all 3D fused FP8 MoE experts across shards in ONE open per shard (with automatic VRAM-LRU + RAM offload and direct-on-load TP sharding!)."""
    by, bx = default_block_size
    eff_tp = max(1, int(tp_size))
    local_rank = int(tp_rank) % eff_tp
    modules_by_idx: List[nn.Module] = []
    use_int4 = False
    total_bytes = 0
    # Build target containers first, then populate shard-by-shard so every safetensors file is opened ONCE!
    # shard -> list of (spec_idx, expert_idx, proj_name, weight_key, scale_key)
    shard_tasks: Dict[Path, List[Tuple[int, int, str, str, str]]] = {}
    cross_shard_tasks: List[Tuple[int, int, str, str, str]] = []

    ram_offload_enabled = os.environ.get("USWARM_RAM_OFFLOAD", "1").strip().lower() not in ("0", "false", "no", "off")
    cache_cap_env = os.environ.get("USWARM_MOE_VRAM_CACHE_MB", "").strip()
    forced_cache_mb = int(float(cache_cap_env)) if cache_cap_env else 0

    # Pre-plan per-GPU VRAM expert cache slots so huge MoEs (185B-350B) automatically spill cold
    # experts into host DDR5 RAM instead of OOMing VRAM, while models that fit stay 100% GPU-resident!
    dtype_bytes = torch.empty((), dtype=dtype).element_size()
    dev_needed: Dict[str, int] = {}
    spec_expert_bytes: List[int] = []
    spec_is_int4: List[bool] = []
    spec_tp: List[int] = []
    for _local_mod_path, _ckpt_mod_path, ldev, child in specs:
        E = int(child.num_experts)
        H = int(child.hidden_dim)
        full_I = int(child.intermediate_dim)
        can_int4 = (quantize_bits == 4) and (H % 64 == 0) and (full_I % 64 == 0)
        can_tp = (
            eff_tp > 1
            and ldev.type == "cuda"
            and full_I % eff_tp == 0
            and (
                ((full_I // eff_tp) % 64 == 0)
                if can_int4
                else ((full_I // eff_tp) % by == 0 and (full_I // eff_tp) % bx == 0)
            )
        )
        s_tp = eff_tp if can_tp else 1
        I = full_I // s_tp
        spec_is_int4.append(can_int4)
        spec_tp.append(s_tp)
        if can_int4:
            per_e = (
                (2 * I) * (H // 2)
                + (2 * I) * (H // 64) * dtype_bytes
                + H * (I // 2)
                + H * (I // 64) * dtype_bytes
            )
        else:
            per_e = (
                (2 * I) * H
                + math.ceil((2 * I) / by) * math.ceil(H / bx) * dtype_bytes
                + H * I
                + math.ceil(H / by) * math.ceil(I / bx) * dtype_bytes
            )
        spec_expert_bytes.append(per_e)
        dkey = str(ldev)
        dev_needed[dkey] = dev_needed.get(dkey, 0) + per_e * E

    dev_slots: Dict[str, Optional[int]] = {}
    if ram_offload_enabled:
        specs_per_dev: Dict[str, int] = {}
        for _, _, ldev, _ in specs:
            if ldev.type == "cuda":
                dkey = str(ldev)
                specs_per_dev[dkey] = specs_per_dev.get(dkey, 0) + 1
        for dkey, n_layers_dev in specs_per_dev.items():
            dev_obj = torch.device(dkey)
            try:
                free_vram, total_vram = torch.cuda.mem_get_info(dev_obj)
            except Exception:
                dev_slots[dkey] = None
                continue
            headroom = max(int(total_vram * 0.14), 3 * 1024 * 1024 * 1024)
            avail_vram = max(0, free_vram - headroom)
            if forced_cache_mb > 0:
                avail_vram = min(avail_vram, forced_cache_mb * 1024 * 1024)
            needed = dev_needed.get(dkey, 0)
            if needed > avail_vram and n_layers_dev > 0:
                # Find average per-expert byte size on this device and divide available VRAM evenly across layers.
                avg_per_e = max(1, needed // max(1, sum(int(specs[i][3].num_experts) for i in range(len(specs)) if str(specs[i][2]) == dkey)))
                slots = max(8, int((avail_vram // n_layers_dev) // avg_per_e))
                dev_slots[dkey] = slots
            else:
                dev_slots[dkey] = None

    offloaded_mods: List[_OffloadedFusedExperts] = []
    for spec_idx, (local_mod_path, ckpt_mod_path, ldev, child) in enumerate(specs):
        E = int(child.num_experts)
        H = int(child.hidden_dim)
        s_tp = spec_tp[spec_idx]
        I = int(child.intermediate_dim) // s_tp
        act_fn = child.act_fn
        can_int4 = spec_is_int4[spec_idx]
        target_slots = dev_slots.get(str(ldev)) if (ldev.type == "cuda" and s_tp == 1) else None
        if target_slots is not None and target_slots < E:
            qmod: nn.Module = _OffloadedFusedExperts(
                E,
                H,
                I,
                act_fn,
                mode="int4" if can_int4 else "fp8",
                cache_slots=target_slots,
                device=ldev,
                dtype=dtype,
                group_size=64,
                block_size=(by, bx),
            )
            total_bytes += qmod.gpu_bytes()
            offloaded_mods.append(qmod)
            if can_int4:
                use_int4 = True
        elif can_int4:
            qmod = _PackedInt4FusedExperts(E, H, I, act_fn, 64, ldev, dtype, tp_size=s_tp, tp_group=tp_group if s_tp > 1 else None)
            total_bytes += (
                qmod.gate_up_q.numel() * qmod.gate_up_q.element_size()
                + qmod.gate_up_s.numel() * qmod.gate_up_s.element_size()
                + qmod.down_q.numel() * qmod.down_q.element_size()
                + qmod.down_s.numel() * qmod.down_s.element_size()
            )
            use_int4 = True
        else:
            qmod = _BlockFP8FusedExperts(E, H, I, act_fn, (by, bx), ldev, dtype, tp_size=s_tp, tp_group=tp_group if s_tp > 1 else None)
            total_bytes += (
                qmod.gate_up_qweight.numel() * qmod.gate_up_qweight.element_size()
                + qmod.gate_up_scale_inv.numel() * qmod.gate_up_scale_inv.element_size()
                + qmod.down_qweight.numel() * qmod.down_qweight.element_size()
                + qmod.down_scale_inv.numel() * qmod.down_scale_inv.element_size()
            )
        _set_submodule(root, local_mod_path, qmod)
        modules_by_idx.append(qmod)

        for e in range(E):
            for proj in ("gate_proj", "up_proj", "down_proj"):
                wk = f"{ckpt_mod_path}.{e}.{proj}.weight"
                sk = f"{ckpt_mod_path}.{e}.{proj}.weight_scale_inv"
                w_sp = tensor_map[wk]
                s_sp = tensor_map[sk]
                if w_sp == s_sp:
                    shard_tasks.setdefault(w_sp, []).append((spec_idx, e, proj, wk, sk))
                else:
                    cross_shard_tasks.append((spec_idx, e, proj, wk, sk))

    def _store(spec_idx: int, e: int, proj: str, w_fp8: torch.Tensor, s_inv: torch.Tensor) -> None:
        qmod = modules_by_idx[spec_idx]
        ldev = specs[spec_idx][2]
        s_tp = spec_tp[spec_idx]
        if s_tp > 1:
            local_I = qmod.intermediate_dim
            if proj in ("gate_proj", "up_proj"):
                r0 = local_rank * local_I
                w_fp8 = w_fp8[r0 : r0 + local_I].contiguous()
                sr0 = r0 // by
                s_rows = local_I // by
                s_inv = s_inv[sr0 : sr0 + s_rows].contiguous()
            else:
                c0 = local_rank * local_I
                w_fp8 = w_fp8[:, c0 : c0 + local_I].contiguous()
                sc0 = c0 // bx
                s_cols = local_I // bx
                s_inv = s_inv[:, sc0 : sc0 + s_cols].contiguous()
        if isinstance(qmod, _OffloadedFusedExperts):
            I = qmod.intermediate_dim
            if qmod.mode == "int4":
                w_g = w_fp8.to(ldev, non_blocking=True)
                s_g = s_inv.to(ldev, non_blocking=True)
                w_deq = _dequant_block_fp8_3d(w_g.unsqueeze(0), s_g.unsqueeze(0), (by, bx), dtype).squeeze(0)
                qp, sc = _pack_int4_2d(w_deq, 64, dtype)
                if proj == "gate_proj":
                    qmod.gate_up_q_cpu[e, :I].copy_(qp, non_blocking=False)
                    qmod.gate_up_s_cpu[e, :I].copy_(sc, non_blocking=False)
                elif proj == "up_proj":
                    qmod.gate_up_q_cpu[e, I:].copy_(qp, non_blocking=False)
                    qmod.gate_up_s_cpu[e, I:].copy_(sc, non_blocking=False)
                else:
                    qmod.down_q_cpu[e].copy_(qp, non_blocking=False)
                    qmod.down_s_cpu[e].copy_(sc, non_blocking=False)
            else:
                s_rows = math.ceil(I / by)
                if proj == "gate_proj":
                    qmod.gate_up_q_cpu[e, :I].copy_(w_fp8)
                    qmod.gate_up_s_cpu[e, :s_rows].copy_(s_inv.to(dtype))
                elif proj == "up_proj":
                    qmod.gate_up_q_cpu[e, I:].copy_(w_fp8)
                    qmod.gate_up_s_cpu[e, s_rows:].copy_(s_inv.to(dtype))
                else:
                    qmod.down_q_cpu[e].copy_(w_fp8)
                    qmod.down_s_cpu[e].copy_(s_inv.to(dtype))
        elif isinstance(qmod, _PackedInt4FusedExperts):
            w_g = w_fp8.to(ldev, non_blocking=True)
            s_g = s_inv.to(ldev, non_blocking=True)
            w_deq = _dequant_block_fp8_3d(w_g.unsqueeze(0), s_g.unsqueeze(0), (by, bx), dtype).squeeze(0)
            qp, sc = _pack_int4_2d(w_deq, 64, dtype)
            I = qmod.intermediate_dim
            if proj == "gate_proj":
                qmod.gate_up_q[e, :I].copy_(qp)
                qmod.gate_up_s[e, :I].copy_(sc)
            elif proj == "up_proj":
                qmod.gate_up_q[e, I:].copy_(qp)
                qmod.gate_up_s[e, I:].copy_(sc)
            else:
                qmod.down_q[e].copy_(qp)
                qmod.down_s[e].copy_(sc)
        else:
            assert isinstance(qmod, _BlockFP8FusedExperts)
            I = qmod.intermediate_dim
            s_rows = math.ceil(I / by)
            if proj == "gate_proj":
                qmod.gate_up_qweight[e, :I].copy_(w_fp8, non_blocking=True)
                qmod.gate_up_scale_inv[e, :s_rows].copy_(s_inv.to(dtype), non_blocking=True)
            elif proj == "up_proj":
                qmod.gate_up_qweight[e, I:].copy_(w_fp8, non_blocking=True)
                qmod.gate_up_scale_inv[e, s_rows:].copy_(s_inv.to(dtype), non_blocking=True)
            else:
                qmod.down_qweight[e].copy_(w_fp8, non_blocking=True)
                qmod.down_scale_inv[e].copy_(s_inv.to(dtype), non_blocking=True)

    for sp, items in shard_tasks.items():
        with safe_open(str(sp), framework="pt", device="cpu") as f:
            for spec_idx, e, proj, wk, sk in items:
                _store(spec_idx, e, proj, f.get_tensor(wk), f.get_tensor(sk))

    if cross_shard_tasks:
        handles: Dict[Path, Any] = {}
        try:
            def _open_get(k: str) -> torch.Tensor:
                p = tensor_map[k]
                h = handles.get(p)
                if h is None:
                    if len(handles) >= 4:
                        op, oh = next(iter(handles.items()))
                        oh.__exit__(None, None, None)
                        del handles[op]
                    h = safe_open(str(p), framework="pt", device="cpu")
                    h.__enter__()
                    handles[p] = h
                return h.get_tensor(k)

            for spec_idx, e, proj, wk, sk in cross_shard_tasks:
                _store(spec_idx, e, proj, _open_get(wk), _open_get(sk))
        finally:
            for h in handles.values():
                try:
                    h.__exit__(None, None, None)
                except Exception:
                    pass

    for om in offloaded_mods:
        om.warm_initial_slots()

    if use_int4:
        return total_bytes, "checkpoint-fp8-to-int4", 4
    return total_bytes, "checkpoint-fp8-block", 8


class _CompressedInt4Linear(nn.Module):
    """Native `compressed-tensors` pack-quantized INT4 Linear for official Kimi K2.5 & vLLM INT4 checkpoints (0.5 bytes/param).

    Loads `weight_packed` (`int32`, 8x 4-bit nibbles per word) and `weight_scale` directly onto GPU with
    zero BF16 expansion, working identically on RTX 3090 (Ampere sm_86), Ada/Hopper, AMD ROCm, MPS, and CPU.
    """

    def __init__(
        self,
        weight_packed: torch.Tensor,
        weight_scale: torch.Tensor,
        out_features: int,
        in_features: int,
        weight_zero_point: Optional[torch.Tensor] = None,
        bias: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.out_features = int(out_features)
        self.in_features = int(in_features)
        num_groups = int(weight_scale.shape[1]) if weight_scale.ndim == 2 else 1
        self.group_size = max(1, self.in_features // num_groups)
        dev = weight_packed.device
        self.register_buffer("weight_packed", weight_packed.to(torch.int32).contiguous())
        self.register_buffer("weight_scale", weight_scale.contiguous())
        if weight_zero_point is not None:
            self.register_buffer("weight_zero_point", weight_zero_point.contiguous())
        else:
            self.weight_zero_point = None
        self.register_buffer("_shifts", torch.arange(0, 32, 4, device=dev, dtype=torch.int32), persistent=False)
        self.bias = nn.Parameter(bias.detach().clone(), requires_grad=False) if bias is not None else None

    def _unpack_zp(self, dtype: torch.dtype) -> torch.Tensor:
        zp = self.weight_zero_point
        assert zp is not None
        num_groups = self.in_features // self.group_size
        if zp.dtype == torch.int32 and zp.shape[-1] * 8 == num_groups:
            unpacked = ((zp.unsqueeze(-1) >> self._shifts) & 0x0F).reshape(self.out_features, num_groups)
            return unpacked.to(dtype)
        return zp.to(dtype)

    def dequantize_weight(self, dtype: torch.dtype) -> torch.Tensor:
        nibbles = ((self.weight_packed.unsqueeze(-1) >> self._shifts) & 0x0F).reshape(self.out_features, self.in_features)
        grouped = nibbles.to(dtype).view(self.out_features, -1, self.group_size)
        if self.weight_zero_point is not None:
            signed = grouped - self._unpack_zp(dtype).unsqueeze(-1)
        else:
            signed = grouped - 8.0
        scale = self.weight_scale.to(dtype)
        if scale.ndim == 2:
            scale = scale.unsqueeze(-1)
        return (signed * scale).reshape(self.out_features, self.in_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.dequantize_weight(x.dtype)
        return torch.nn.functional.linear(x, w, self.bias)


def _set_submodule(root: nn.Module, dotted_name: str, new_mod: nn.Module) -> None:
    parts = dotted_name.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_mod)


class _TensorParallelColumnLinear(nn.Module):
    """Column-parallel Linear (`out_features // tp_size` per rank) for local NCCL Tensor Parallelism."""

    def __init__(self, linear: nn.Linear, rank: int, world_size: int) -> None:
        super().__init__()
        out_f, in_f = linear.weight.shape
        if out_f % world_size != 0:
            raise ValueError(f"out_features={out_f} not divisible by tp_size={world_size}")
        shard = out_f // world_size
        start = rank * shard
        end = start + shard
        self.in_features = in_f
        self.out_features = shard
        self.weight = nn.Parameter(linear.weight.detach()[start:end].contiguous(), requires_grad=False)
        if linear.bias is not None:
            self.bias = nn.Parameter(linear.bias.detach()[start:end].contiguous(), requires_grad=False)
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.linear(x, self.weight, self.bias)


class _TensorParallelRowLinear(nn.Module):
    """Row-parallel Linear (`in_features // tp_size` per rank) with NCCL all-reduce."""

    def __init__(self, linear: nn.Linear, rank: int, world_size: int, group: Any = None) -> None:
        super().__init__()
        out_f, in_f = linear.weight.shape
        if in_f % world_size != 0:
            raise ValueError(f"in_features={in_f} not divisible by tp_size={world_size}")
        shard = in_f // world_size
        start = rank * shard
        end = start + shard
        self.in_features = shard
        self.out_features = out_f
        self._group = group
        self.defer_all_reduce = False
        self.weight = nn.Parameter(linear.weight.detach()[:, start:end].contiguous(), requires_grad=False)
        if linear.bias is not None:
            self.bias = nn.Parameter(linear.bias.detach().clone(), requires_grad=False)
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.nn.functional.linear(x, self.weight, None)
        if not self.defer_all_reduce and torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.all_reduce(out, op=torch.distributed.ReduceOp.SUM, group=self._group)
        if self.bias is not None:
            out = out + self.bias
        return out


class _TensorParallelQuantRowLinear(nn.Module):
    """Wraps any fused quantized Linear (FP8 / Triton INT4 / packed weight-only) with NCCL/RCCL all-reduce."""

    def __init__(self, inner: nn.Module, bias: Optional[torch.Tensor] = None, group: Any = None) -> None:
        super().__init__()
        self.inner = inner
        self.in_features = int(getattr(inner, "in_features", 0))
        self.out_features = int(getattr(inner, "out_features", 0))
        self._group = group
        self.defer_all_reduce = False
        if bias is not None:
            self.bias = nn.Parameter(bias.detach().clone(), requires_grad=False)
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.inner(x)
        if not self.defer_all_reduce and torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.all_reduce(out, op=torch.distributed.ReduceOp.SUM, group=self._group)
        if self.bias is not None:
            out = out + self.bias
        return out


class _TensorParallelBlockFP8ColumnLinear(nn.Module):
    """Column-parallel native block-FP8 Linear (`out_features // tp_size` per rank)."""

    def __init__(self, linear: _BlockFP8Linear, rank: int, world_size: int) -> None:
        super().__init__()
        by, bx = linear.block_size
        out_f, in_f = linear.out_features, linear.in_features
        if out_f % world_size != 0 or (out_f // world_size) % by != 0:
            raise ValueError(f"Block-FP8 out_features={out_f} not block-divisible by tp_size={world_size} (by={by})")
        shard = out_f // world_size
        s_shard = shard // by
        start = rank * shard
        s_start = rank * s_shard
        bias_s = linear.bias.detach()[start : start + shard].contiguous() if linear.bias is not None else None
        self.inner = _BlockFP8Linear(
            linear.qweight[start : start + shard].contiguous(),
            linear.weight_scale_inv[s_start : s_start + s_shard].contiguous(),
            bias=bias_s,
            block_size=(by, bx),
        )
        self.in_features = in_f
        self.out_features = shard

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.inner(x)


class _TensorParallelBlockFP8RowLinear(nn.Module):
    """Row-parallel native block-FP8 Linear (`in_features // tp_size` per rank) with NCCL/RCCL all-reduce."""

    def __init__(self, linear: _BlockFP8Linear, rank: int, world_size: int, group: Any = None) -> None:
        super().__init__()
        by, bx = linear.block_size
        out_f, in_f = linear.out_features, linear.in_features
        if in_f % world_size != 0 or (in_f // world_size) % bx != 0:
            raise ValueError(f"Block-FP8 in_features={in_f} not block-divisible by tp_size={world_size} (bx={bx})")
        shard = in_f // world_size
        s_shard = shard // bx
        start = rank * shard
        s_start = rank * s_shard
        self._group = group
        self.defer_all_reduce = False
        self.inner = _BlockFP8Linear(
            linear.qweight[:, start : start + shard].contiguous(),
            linear.weight_scale_inv[:, s_start : s_start + s_shard].contiguous(),
            bias=None,
            block_size=(by, bx),
        )
        self.in_features = shard
        self.out_features = out_f
        self.bias = nn.Parameter(linear.bias.detach().clone(), requires_grad=False) if linear.bias is not None else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.inner(x)
        if not self.defer_all_reduce and torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.all_reduce(out, op=torch.distributed.ReduceOp.SUM, group=self._group)
        if self.bias is not None:
            out = out + self.bias
        return out


class _DistributedParallelLmHead(nn.Module):
    """Distributed vocab-sharded `lm_head` across TP ranks (`tp_size > 1`), 100% CUDA/HIP Graph capturable."""

    def __init__(self, linear: nn.Linear, rank: int, world_size: int, group: Any = None) -> None:
        super().__init__()
        self.in_features = int(linear.in_features)
        self.out_features = int(linear.out_features)
        self.world_size = int(world_size)
        self._group = group
        self.shard_size = math.ceil(self.out_features / self.world_size)
        start = rank * self.shard_size
        end = min(start + self.shard_size, self.out_features)
        w = linear.weight.detach()
        w_slice = w[start:end].contiguous()
        if w_slice.shape[0] < self.shard_size:
            pad_rows = self.shard_size - w_slice.shape[0]
            w_slice = torch.cat((w_slice, torch.zeros((pad_rows, self.in_features), device=w.device, dtype=w.dtype)), dim=0)
        self.weight = nn.Parameter(w_slice, requires_grad=False)
        if linear.bias is not None:
            b = linear.bias.detach()
            b_slice = b[start:end].contiguous()
            if b_slice.shape[0] < self.shard_size:
                pad_rows = self.shard_size - b_slice.shape[0]
                b_slice = torch.cat((b_slice, torch.zeros((pad_rows,), device=b.device, dtype=b.dtype)), dim=0)
            self.bias: Optional[nn.Parameter] = nn.Parameter(b_slice, requires_grad=False)
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        local = torch.nn.functional.linear(x, self.weight, self.bias)
        dist = getattr(torch, "distributed", None)
        if dist is None or not dist.is_available() or not dist.is_initialized():
            return local[..., : self.out_features]
        lead = local.shape[:-1]
        local_2d = local.reshape(-1, self.shard_size).contiguous()
        gathered = torch.empty((self.world_size, local_2d.shape[0], self.shard_size), device=local.device, dtype=local.dtype)
        dist.all_gather_into_tensor(gathered, local_2d, group=self._group)
        # Reorder [world_size, M, shard_size] -> [M, world_size * shard_size] -> [*lead, out_features]
        out = gathered.transpose(0, 1).reshape(*lead, self.world_size * self.shard_size)
        if self.world_size * self.shard_size != self.out_features:
            out = out[..., : self.out_features]
        return out


class _ParallelLmHead(nn.Module):
    """In-process multi-GPU Tensor-Parallel `lm_head` across all local CUDA/ROCm GPUs.

    Splits giant vocabularies (e.g. 248K vocab = 1.0 GB BF16 on Qwen4) evenly across local GPUs,
    runs all slices concurrently on per-GPU streams, and gathers logits back to `tail_device`
    (~1.67x faster lm_head on 2x R9700 + balances 500 MB VRAM across both GPUs).
    """

    def __init__(self, linear: nn.Linear, devices: List[torch.device], tail_device: torch.device) -> None:
        super().__init__()
        self.in_features = int(linear.in_features)
        self.out_features = int(linear.out_features)
        self.tail_device = tail_device
        # Keep tail_device first so its chunk never copies across PCIe.
        ordered = [tail_device] + [d for d in devices if d != tail_device]
        self.devices = ordered
        n = len(ordered)
        w = linear.weight.detach()
        b = linear.bias.detach() if linear.bias is not None else None
        base = self.out_features // n
        rem = self.out_features % n
        weights: List[nn.Parameter] = []
        biases: List[Optional[nn.Parameter]] = []
        self._streams: List[torch.cuda.Stream] = []
        cursor = 0
        for idx, dev in enumerate(ordered):
            sz = base + (1 if idx < rem else 0)
            weights.append(nn.Parameter(w[cursor : cursor + sz].to(device=dev).contiguous(), requires_grad=False))
            biases.append(nn.Parameter(b[cursor : cursor + sz].to(device=dev).contiguous(), requires_grad=False) if b is not None else None)
            self._streams.append(torch.cuda.Stream(device=dev))
            cursor += sz
        self.shards = nn.ParameterList(weights)
        self._biases = biases
        self._x_bufs: Dict[Tuple[int, Tuple[int, ...], torch.dtype], torch.Tensor] = {}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.device != self.tail_device:
            x = x.to(device=self.tail_device, non_blocking=True)
        orig_stream = torch.cuda.current_stream(self.tail_device)
        ev_in = torch.cuda.Event()
        ev_in.record(orig_stream)
        partials: List[Optional[torch.Tensor]] = [None] * len(self.devices)
        done_events: List[Optional[torch.cuda.Event]] = [None] * len(self.devices)
        # Kick off remote GPU slices first so PCIe copy overlaps with local compute.
        for idx in range(1, len(self.devices)):
            dev = self.devices[idx]
            st = self._streams[idx]
            with torch.cuda.device(dev), torch.cuda.stream(st):
                st.wait_event(ev_in)
                if x.numel() <= 32 * self.in_features:
                    key = (idx, tuple(x.shape), x.dtype)
                    buf = self._x_bufs.get(key)
                    if buf is None:
                        buf = torch.empty_like(x, device=dev)
                        self._x_bufs[key] = buf
                    buf.copy_(x, non_blocking=True)
                    x_d = buf
                else:
                    x_d = x.to(device=dev, non_blocking=True)
                partials[idx] = torch.nn.functional.linear(x_d, self.shards[idx], self._biases[idx])
                ev = torch.cuda.Event()
                ev.record(st)
                done_events[idx] = ev
        # Compute local tail_device slice concurrently.
        st0 = self._streams[0]
        with torch.cuda.device(self.tail_device), torch.cuda.stream(st0):
            st0.wait_event(ev_in)
            partials[0] = torch.nn.functional.linear(x, self.shards[0], self._biases[0])
            gathered: List[torch.Tensor] = [partials[0]]  # type: ignore[list-item]
            for idx in range(1, len(self.devices)):
                ev = done_events[idx]
                if ev is not None:
                    st0.wait_event(ev)
                p = partials[idx]
                assert p is not None
                gathered.append(p.to(device=self.tail_device, non_blocking=True))
            out = torch.cat(gathered, dim=-1)
        orig_stream.wait_stream(st0)
        return out


def _apply_torch_tensor_parallel(
    mod: nn.Module,
    config: Any,
    tp_size: int,
    device: torch.device,
) -> Tuple[int, str]:
    """Shard standard GQA/MHA attention & dense MLP projections across local GPUs via PyTorch NCCL.

    Activates only when `tp_size > 1` on CUDA inside a distributed launch (`torchrun` / `WORLD_SIZE >= tp_size`
    or already-initialized `torch.distributed`). Otherwise safely returns `(1, "none")`.
    """
    if tp_size <= 1 or device.type != "cuda":
        return 1, "none"
    dist = getattr(torch, "distributed", None)
    if dist is None or not dist.is_available():
        return 1, "none"
    try:
        if not dist.is_initialized():
            world_env = int(os.environ.get("WORLD_SIZE", "1"))
            if world_env < tp_size:
                return 1, "none"
            backend = "nccl" if dist.is_nccl_available() else "gloo"
            dist.init_process_group(backend=backend)
        world_size = int(dist.get_world_size())
        if world_size <= 1:
            return 1, "none"
        eff_tp = min(int(tp_size), world_size)
        rank = int(dist.get_rank())
        if eff_tp != world_size:
            # Partition ranks into local TP groups of size `eff_tp`
            group_idx = rank // eff_tp
            ranks = list(range(group_idx * eff_tp, (group_idx + 1) * eff_tp))
            tp_group = dist.new_group(ranks=ranks)
            local_rank = rank % eff_tp
        else:
            tp_group = None
            local_rank = rank

        num_heads = int(getattr(config, "num_attention_heads", 0) or 0)
        num_kv_heads = int(getattr(config, "num_key_value_heads", num_heads) or num_heads)
        if num_heads <= 0 or num_heads % eff_tp != 0 or num_kv_heads % eff_tp != 0:
            return 1, "none"

        layers = getattr(mod, "layers", None)
        if not layers:
            return 1, "none"

        def _can_col(m: Any) -> bool:
            if isinstance(m, nn.Linear):
                return m.out_features % eff_tp == 0
            if isinstance(m, _BlockFP8Linear):
                by = m.block_size[0]
                return m.out_features % eff_tp == 0 and (m.out_features // eff_tp) % by == 0
            return False

        def _can_row(m: Any) -> bool:
            if isinstance(m, nn.Linear):
                return m.in_features % eff_tp == 0
            if isinstance(m, _BlockFP8Linear):
                bx = m.block_size[1]
                return m.in_features % eff_tp == 0 and (m.in_features // eff_tp) % bx == 0
            return False

        def _wrap_col(m: Any) -> nn.Module:
            if isinstance(m, _BlockFP8Linear):
                return _TensorParallelBlockFP8ColumnLinear(m, local_rank, eff_tp)
            return _TensorParallelColumnLinear(m, local_rank, eff_tp)

        def _wrap_row(m: Any) -> nn.Module:
            if isinstance(m, _BlockFP8Linear):
                return _TensorParallelBlockFP8RowLinear(m, local_rank, eff_tp, group=tp_group)
            return _TensorParallelRowLinear(m, local_rank, eff_tp, group=tp_group)

        def _shard_qkv_packed(m: Any, k_dim: int, v_dim: int) -> Optional[nn.Module]:
            lk = k_dim // eff_tp
            lv = v_dim // eff_tp
            q0, q1 = local_rank * lk, (local_rank + 1) * lk
            k0, k1 = k_dim + local_rank * lk, k_dim + (local_rank + 1) * lk
            v0, v1 = 2 * k_dim + local_rank * lv, 2 * k_dim + (local_rank + 1) * lv
            if isinstance(m, nn.Linear):
                w = m.weight.detach()
                w_cat = torch.cat((w[q0:q1], w[k0:k1], w[v0:v1]), dim=0).contiguous()
                b_cat = None
                if m.bias is not None:
                    b = m.bias.detach()
                    b_cat = torch.cat((b[q0:q1], b[k0:k1], b[v0:v1]), dim=0).contiguous()
                out_lin = nn.Linear(m.in_features, 2 * lk + lv, bias=(b_cat is not None), device="meta")
                out_lin.weight = nn.Parameter(w_cat, requires_grad=False)
                if b_cat is not None:
                    out_lin.bias = nn.Parameter(b_cat, requires_grad=False)
                return out_lin
            if isinstance(m, _BlockFP8Linear):
                by, bx = m.block_size
                if lk % by != 0 or lv % by != 0 or k_dim % by != 0:
                    return None
                qw = m.qweight.detach()
                sw = m.weight_scale_inv.detach()
                qw_cat = torch.cat((qw[q0:q1], qw[k0:k1], qw[v0:v1]), dim=0).contiguous()
                sw_cat = torch.cat(
                    (sw[q0 // by : q1 // by], sw[k0 // by : k1 // by], sw[v0 // by : v1 // by]), dim=0
                ).contiguous()
                b_cat = None
                if m.bias is not None:
                    b = m.bias.detach()
                    b_cat = torch.cat((b[q0:q1], b[k0:k1], b[v0:v1]), dim=0).contiguous()
                return _BlockFP8Linear(qw_cat, sw_cat, bias=b_cat, block_size=(by, bx))
            return None

        sharded_layers = 0
        for layer in layers:
            attn = getattr(layer, "self_attn", None) or getattr(layer, "attn", None) or getattr(layer, "attention", None)
            if attn is not None:
                q_p = getattr(attn, "q_proj", None)
                k_p = getattr(attn, "k_proj", None)
                v_p = getattr(attn, "v_proj", None)
                o_p = getattr(attn, "o_proj", None)
                if _can_col(q_p) and _can_col(k_p) and _can_col(v_p) and _can_row(o_p):
                    attn.q_proj = _wrap_col(q_p)
                    attn.k_proj = _wrap_col(k_p)
                    attn.v_proj = _wrap_col(v_p)
                    attn.o_proj = _wrap_row(o_p)
                    for attr_name in ("num_heads", "num_attention_heads"):
                        if hasattr(attn, attr_name) and isinstance(getattr(attn, attr_name), int):
                            setattr(attn, attr_name, getattr(attn, attr_name) // eff_tp)
                    if hasattr(attn, "num_key_value_heads") and isinstance(attn.num_key_value_heads, int):
                        attn.num_key_value_heads = attn.num_key_value_heads // eff_tp
                    sharded_layers += 1

            # Tensor-parallel sharding of Qwen3.5 / Qwen4 GatedDeltaNet (`linear_attn`) across K/V heads!
            lin_attn = getattr(layer, "linear_attn", None)
            if lin_attn is not None:
                nk = getattr(lin_attn, "num_k_heads", None)
                nv = getattr(lin_attn, "num_v_heads", None)
                kd = getattr(lin_attn, "key_dim", None)
                vd = getattr(lin_attn, "value_dim", None)
                in_qkv = getattr(lin_attn, "in_proj_qkv", None)
                in_z = getattr(lin_attn, "in_proj_z", None)
                in_b = getattr(lin_attn, "in_proj_b", None)
                in_a = getattr(lin_attn, "in_proj_a", None)
                out_p = getattr(lin_attn, "out_proj", None)
                conv1d_m = getattr(lin_attn, "conv1d", None)
                a_log = getattr(lin_attn, "A_log", None)
                dt_bias = getattr(lin_attn, "dt_bias", None)
                if (
                    isinstance(nk, int) and isinstance(nv, int) and isinstance(kd, int) and isinstance(vd, int)
                    and nk > 0 and nv > 0 and nk % eff_tp == 0 and nv % eff_tp == 0
                    and kd % eff_tp == 0 and vd % eff_tp == 0
                    and isinstance(conv1d_m, nn.Conv1d)
                    and isinstance(a_log, torch.Tensor) and isinstance(dt_bias, torch.Tensor)
                    and _can_col(in_z) and _can_col(in_b) and _can_col(in_a) and _can_row(out_p)
                ):
                    sharded_qkv = _shard_qkv_packed(in_qkv, kd, vd)
                    if sharded_qkv is not None:
                        lk = kd // eff_tp
                        lv = vd // eff_tp
                        lnv = nv // eff_tp
                        q0, q1 = local_rank * lk, (local_rank + 1) * lk
                        k0, k1 = kd + local_rank * lk, kd + (local_rank + 1) * lk
                        v0, v1 = 2 * kd + local_rank * lv, 2 * kd + (local_rank + 1) * lv
                        lin_attn.in_proj_qkv = sharded_qkv
                        lin_attn.in_proj_z = _wrap_col(in_z)
                        lin_attn.in_proj_b = _wrap_col(in_b)
                        lin_attn.in_proj_a = _wrap_col(in_a)
                        lin_attn.out_proj = _wrap_row(out_p)
                        cw = conv1d_m.weight.detach()
                        cw_cat = torch.cat((cw[q0:q1], cw[k0:k1], cw[v0:v1]), dim=0).contiguous()
                        conv1d_m.weight = nn.Parameter(cw_cat, requires_grad=False)
                        if conv1d_m.bias is not None:
                            cb = conv1d_m.bias.detach()
                            conv1d_m.bias = nn.Parameter(
                                torch.cat((cb[q0:q1], cb[k0:k1], cb[v0:v1]), dim=0).contiguous(),
                                requires_grad=False,
                            )
                        local_conv_dim = 2 * lk + lv
                        conv1d_m.in_channels = local_conv_dim
                        conv1d_m.out_channels = local_conv_dim
                        conv1d_m.groups = local_conv_dim
                        vh0, vh1 = local_rank * lnv, (local_rank + 1) * lnv
                        lin_attn.A_log = nn.Parameter(a_log.detach()[vh0:vh1].contiguous(), requires_grad=False)
                        lin_attn.dt_bias = nn.Parameter(dt_bias.detach()[vh0:vh1].contiguous(), requires_grad=False)
                        lin_attn.num_k_heads = nk // eff_tp
                        lin_attn.num_v_heads = lnv
                        lin_attn.key_dim = lk
                        lin_attn.value_dim = lv
                        if hasattr(lin_attn, "conv_dim"):
                            lin_attn.conv_dim = local_conv_dim
                        sharded_layers += 1

            mlp = getattr(layer, "mlp", None) or getattr(layer, "feed_forward", None) or getattr(layer, "ffn", None)
            if mlp is not None:
                for target_mlp in (mlp, getattr(mlp, "shared_expert", None), getattr(mlp, "shared_experts", None)):
                    if target_mlp is None:
                        continue
                    for g_name, u_name, d_name in (("gate_proj", "up_proj", "down_proj"), ("w1", "w3", "w2")):
                        g_p = getattr(target_mlp, g_name, None)
                        u_p = getattr(target_mlp, u_name, None)
                        d_p = getattr(target_mlp, d_name, None)
                        if _can_col(g_p) and _can_col(u_p) and _can_row(d_p):
                            setattr(target_mlp, g_name, _wrap_col(g_p))
                            setattr(target_mlp, u_name, _wrap_col(u_p))
                            setattr(target_mlp, d_name, _wrap_row(d_p))
                            sharded_layers += 1
                            break
                experts = getattr(mlp, "experts", None)
                if isinstance(experts, (_BlockFP8FusedExperts, _PackedInt4FusedExperts)) and getattr(experts, "tp_size", 1) > 1:
                    sharded_layers += 1
                    # Fuse routed-expert + shared-expert all-reduces into ONE NCCL/RCCL barrier per MoE layer!
                    se = getattr(mlp, "shared_expert", None)
                    se_down = getattr(se, "down_proj", None) if se is not None else None
                    if (
                        se_down is not None
                        and hasattr(se_down, "defer_all_reduce")
                        and getattr(se_down, "bias", None) is None
                        and not getattr(mlp, "_uswarm_fused_tp_allreduce", False)
                    ):
                        import types

                        experts.defer_all_reduce = True
                        se_down.defer_all_reduce = True
                        mlp._uswarm_fused_tp_allreduce = True  # type: ignore[attr-defined]
                        mlp._uswarm_fused_tp_group = tp_group  # type: ignore[attr-defined]
                        orig_mlp_fwd = mlp.forward

                        def _make_fused_tp_mlp_fwd(orig_fn, grp):
                            def _fwd(self, hidden_states: torch.Tensor) -> torch.Tensor:
                                out = orig_fn(hidden_states)
                                if torch.distributed.is_available() and torch.distributed.is_initialized():
                                    torch.distributed.all_reduce(out, op=torch.distributed.ReduceOp.SUM, group=grp)
                                return out
                            return _fwd

                        mlp.forward = types.MethodType(_make_fused_tp_mlp_fwd(orig_mlp_fwd, tp_group), mlp)  # type: ignore[method-assign]

        if sharded_layers == 0:
            return 1, "none"
        mod._tp_group = tp_group  # type: ignore[attr-defined]
        mod._tp_rank = local_rank  # type: ignore[attr-defined]
        mod._tp_size = eff_tp  # type: ignore[attr-defined]
        backend_name = str(dist.get_backend(tp_group) if tp_group is not None else dist.get_backend())
        return eff_tp, backend_name
    except Exception:
        return 1, "none"


def _resolve_ckpt_prefix(tensor_map: Dict[str, Path], start_layer: int, default_prefix: str) -> str:
    for cand_p in (default_prefix, "model.language_model.", "language_model.model.", "model.", ""):
        if f"{cand_p}layers.{start_layer}.input_layernorm.weight" in tensor_map or any(
            k.startswith(f"{cand_p}layers.{start_layer}.") for k in tensor_map
        ):
            return cand_p
    return default_prefix


def _cuda_supports_fp8(device: torch.device) -> bool:
    """Return True on NVIDIA Ada/Hopper/Blackwell (sm >= 8.9) or AMD CDNA3/4 & RDNA4 (gfx94x/gfx95x/gfx12xx).

    Returns False on NVIDIA Ampere (RTX 3090 sm_86, A100 sm_80) and AMD RDNA2/3 (RX 6000/7900 XTX gfx10xx/gfx11xx)
    which lack native hardware FP8 matrix instructions and should cleanly fall back to INT8/INT4.
    """
    if device.type != "cuda":
        return False
    if getattr(torch.version, "hip", None):
        try:
            gcn_arch = str(getattr(torch.cuda.get_device_properties(device), "gcnArchName", "") or "").lower()
            base_arch = gcn_arch.split(":", 1)[0]
            return base_arch.startswith(("gfx94", "gfx95", "gfx12"))
        except Exception:
            return False
    try:
        major, minor = torch.cuda.get_device_capability(device)
        return major > 8 or (major == 8 and minor >= 9)
    except Exception:
        return False


class _PackedWeightOnlyLinear(nn.Module):
    """Zero-dependency FP8 (E4M3) / INT8 / packed-INT4 weight-only Linear for NVIDIA CUDA, AMD ROCm, MPS & CPU.

    Cuts weight VRAM by 50% (8-bit) or ~72% (4-bit group_size=64) while staying 100% compatible with
    the unified BF16/MXFP8 inter-stage wire format across Apple MLX + NVIDIA CUDA + AMD ROCm.
    """

    def __init__(self, linear: nn.Linear, bits: int = 8, group_size: int = 64) -> None:
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.bits = bits
        self.group_size = group_size
        self.bias = nn.Parameter(linear.bias.detach().clone(), requires_grad=False) if linear.bias is not None else None
        w = linear.weight.detach()
        self._compute_dtype = w.dtype
        device = w.device

        if bits == 8 and hasattr(torch, "float8_e4m3fn") and _cuda_supports_fp8(device):
            # Native Hopper/Ada/Blackwell/RDNA4 FP8 E4M3 per-channel weight-only quantization.
            wf = w.float()
            scale = (wf.abs().amax(dim=-1, keepdim=True) / 448.0).clamp(min=1e-8)
            q = (wf / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            self.register_buffer("qweight", q)
            self.register_buffer("scales", scale.to(self._compute_dtype))
            self.mode = "fp8"
        elif bits == 8:
            wf = w.float()
            scale = (wf.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-8)
            q = torch.round(wf / scale).clamp(-127, 127).to(torch.int8)
            self.register_buffer("qweight", q)
            self.register_buffer("scales", scale.to(self._compute_dtype))
            self.mode = "int8"
        else:
            # Packed 4-bit symmetric group-wise quantization (2 weights per uint8 byte -> 72% VRAM cut!).
            assert self.in_features % group_size == 0 and self.in_features % 2 == 0
            wf = w.float().view(self.out_features, -1, group_size)
            scale = (wf.abs().amax(dim=-1, keepdim=True) / 7.0).clamp(min=1e-8)
            q_signed = torch.round(wf / scale).clamp(-8, 7).to(torch.int16) + 8  # [0..15]
            q_flat = q_signed.view(self.out_features, self.in_features).to(torch.uint8)
            packed = (q_flat[:, 0::2] & 0x0F) | ((q_flat[:, 1::2] & 0x0F) << 4)
            self.register_buffer("qweight", packed.contiguous())
            self.register_buffer("scales", scale.squeeze(-1).to(self._compute_dtype).contiguous())
            self.mode = "int4"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.mode in ("fp8", "int8"):
            w = self.qweight.to(x.dtype) * self.scales.to(x.dtype)
            return torch.nn.functional.linear(x, w, self.bias)
        # Unpack 2x 4-bit weights per byte on-device.
        lo = (self.qweight & 0x0F).to(torch.int16) - 8
        hi = ((self.qweight >> 4) & 0x0F).to(torch.int16) - 8
        unpacked = torch.stack((lo, hi), dim=-1).view(self.out_features, -1, self.group_size)
        w = (unpacked.to(x.dtype) * self.scales.unsqueeze(-1).to(x.dtype)).view(self.out_features, self.in_features)
        return torch.nn.functional.linear(x, w, self.bias)


_SKIP_DENSE_INT4_LEAVES = frozenset({
    "gate",
    "router",
    "shared_expert_gate",
    "in_proj_a",
    "in_proj_b",
    "in_proj_ba",
    "a_proj",
    "b_proj",
    "dt_proj",
})


def _quantize_remaining_dense_linear(mod: nn.Module, bits: int, device: torch.device) -> Tuple[int, int]:
    """Quantize remaining large dense nn.Linear projections (Q/K/V/O, attention/SSM in/out, shared expert)
    on prequantized MoE/FP8/INT4 models into fused Triton INT4 (bits=4) or hardware FP8 (bits=8),
    preserving small routing/decay gates in BF16 across ALL architectures.
    Returns (replaced_count, bytes_saved).
    """
    if device.type != "cuda" or bits not in (4, 8):
        return 0, 0
    layer_devs = getattr(mod, "layer_devices", None)
    replaced = 0
    bytes_saved = 0
    for l_idx, layer in enumerate(getattr(mod, "layers", [])):
        target_dev = layer_devs[l_idx] if (layer_devs and l_idx < len(layer_devs)) else device
        for name, child in list(layer.named_modules()):
            if not isinstance(child, nn.Linear):
                continue
            leaf = name.rsplit(".", 1)[-1]
            if leaf in _SKIP_DENSE_INT4_LEAVES:
                continue
            if child.in_features < 512 or child.out_features < 512:
                continue
            if bits == 4 and (child.in_features % 64 != 0):
                continue
            if bits == 8 and (child.in_features % 16 != 0 or child.out_features % 16 != 0):
                continue
            old_bytes = child.weight.numel() * child.weight.element_size()
            child_on_gpu = child.to(target_dev) if child.weight.device != target_dev else child
            res = try_make_fused_linear(child_on_gpu, bits, target_dev, group_size=64)
            if res is None:
                continue
            qmod, _qtag = res
            qw = getattr(qmod, "qweight", None)
            sc = getattr(qmod, "scales", getattr(qmod, "w_scale", None))
            new_bytes = (
                (qw.numel() * qw.element_size() if isinstance(qw, torch.Tensor) else 0)
                + (sc.numel() * sc.element_size() if isinstance(sc, torch.Tensor) else 0)
            )
            _set_submodule(layer, name, qmod)
            replaced += 1
            if new_bytes > 0:
                bytes_saved += max(0, old_bytes - new_bytes)
    if replaced > 0:
        torch.cuda.empty_cache()
    return replaced, bytes_saved


_SHARED_CUDA_GRAPH_POOLS: Dict[int, Any] = {}
_SHARED_CUDA_GRAPH_STREAMS: Dict[int, Any] = {}


def _get_shared_cuda_graph_pool(dev: torch.device) -> Any:
    """Return one shared PyTorch CUDA/HIP graph memory pool per GPU device.

    Without a shared `graph_pool_handle()`, every captured layer/shape allocates its own
    private CUDA Graph pool (~60 MiB × 75 blocks × N shapes = 4–9+ GiB wasted VRAM and OOMs).
    Since stage layers execute sequentially on a device, sharing one pool reuses scratch buffers
    across all captured blocks and shapes (<100 MiB total instead of 9 GiB!).
    """
    idx = int(dev.index if dev.index is not None else torch.cuda.current_device())
    pool = _SHARED_CUDA_GRAPH_POOLS.get(idx)
    if pool is None:
        with torch.cuda.device(idx):
            pool = torch.cuda.graph_pool_handle()
        _SHARED_CUDA_GRAPH_POOLS[idx] = pool
    return pool


def _get_shared_cuda_graph_stream(dev: torch.device) -> Any:
    """Reuse one capture stream per GPU so `expandable_segments` never multiplies VA reservations across 75+ streams."""
    idx = int(dev.index if dev.index is not None else torch.cuda.current_device())
    stream = _SHARED_CUDA_GRAPH_STREAMS.get(idx)
    if stream is None:
        with torch.cuda.device(idx):
            stream = torch.cuda.Stream(device=idx)
        _SHARED_CUDA_GRAPH_STREAMS[idx] = stream
    return stream


class _CUDAGraphBlockWrapper(nn.Module):
    """Per-MLP static CUDA Graph wrapper for hybrid/MoE models (Qwen4, Qwen3.5, DeepSeek-V3, Kimi K2.5).

    Collapses ~15-20 eager CUDA launches per MoE block (router + topk + Triton INT4 MoE gate_up/down +
    shared expert) into 1 static CUDA Graph replay for decode/verify/batch shapes (tokens <= 32),
    without touching DynamicCache or CPU-offloaded PLE embeddings.
    """

    def __init__(self, mod: nn.Module, device: torch.device, max_tokens: int = 32, max_shapes: int = 8) -> None:
        super().__init__()
        self.mod = mod
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        self._dev = device
        self._max_tokens = max_tokens
        self._max_shapes = max_shapes
        self._graphs: Dict[Tuple[Tuple[int, ...], torch.dtype], Dict[str, Any]] = {}
        self._warmups: Dict[Tuple[Tuple[int, ...], torch.dtype], int] = {}
        self._disabled_shapes: set[Tuple[Tuple[int, ...], torch.dtype]] = set()
        self.capture_count = 0
        self.replay_count = 0

    def forward(self, x: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        if args or kwargs or not isinstance(x, torch.Tensor) or not x.is_cuda or x.device != self._dev:
            return self.mod(x, *args, **kwargs)
        n_toks = int(x.numel() // x.shape[-1]) if x.ndim >= 2 and x.shape[-1] > 0 else 0
        if n_toks < 1 or n_toks > self._max_tokens:
            return self.mod(x)
        key = (tuple(x.shape), x.dtype)
        if key in self._disabled_shapes:
            return self.mod(x)

        entry = self._graphs.get(key)
        if entry is not None:
            with torch.cuda.device(self._dev):
                entry["in"].copy_(x)
                entry["graph"].replay()
                self.replay_count += 1
                out = entry["out"]
                if entry["is_tuple"]:
                    return tuple(t.clone() for t in out)
                return out.clone()

        if len(self._graphs) >= self._max_shapes:
            return self.mod(x)

        # Warmup 2 calls eagerly first so Triton JIT & allocator pools settle before graph capture!
        w = self._warmups.get(key, 0)
        if w < 2:
            self._warmups[key] = w + 1
            return self.mod(x)

        try:
            with torch.cuda.device(self._dev):
                # Never risk OOMing on graph capture when VRAM headroom is low.
                try:
                    free_b, _ = torch.cuda.mem_get_info(self._dev)
                    if free_b < 512 * 1024 * 1024:
                        self._disabled_shapes.add(key)
                        return self.mod(x)
                except Exception:
                    pass
                in_buf = x.detach().clone()
                stream = _get_shared_cuda_graph_stream(self._dev)
                pool = _get_shared_cuda_graph_pool(self._dev)
                stream.wait_stream(torch.cuda.current_stream(self._dev))
                with torch.cuda.stream(stream):
                    probe = self.mod(in_buf)
                torch.cuda.current_stream(self._dev).wait_stream(stream)

                is_tuple = isinstance(probe, tuple)
                if is_tuple:
                    if not probe or not all(isinstance(t, torch.Tensor) for t in probe):
                        self._disabled_shapes.add(key)
                        return probe
                elif not isinstance(probe, torch.Tensor):
                    self._disabled_shapes.add(key)
                    return probe

                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, pool=pool, stream=stream):
                    out_buf = self.mod(in_buf)
                torch.cuda.current_stream(self._dev).wait_stream(stream)

                # Replay immediately on the actual input `x` so this call returns exact output!
                in_buf.copy_(x)
                g.replay()
                self._graphs[key] = {
                    "graph": g,
                    "in": in_buf,
                    "out": out_buf,
                    "is_tuple": is_tuple,
                }
                self.capture_count += 1
                self.replay_count += 1
                if is_tuple:
                    return tuple(t.clone() for t in out_buf)
                return out_buf.clone()
        except Exception:
            self._disabled_shapes.add(key)
            return self.mod(x)


_GRAPHABLE_FFN_ATTRS = ("mlp", "block_sparse_moe", "feed_forward", "ffn")


def _rocm_supports_hip_graphs(device: torch.device) -> bool:
    """Return True on AMD CDNA2/3/4 (gfx90a/gfx94x/gfx95x) and RDNA3/4 (gfx11xx/gfx12xx) with HIP Graphs."""
    if not getattr(torch.version, "hip", None):
        return True
    try:
        gcn_arch = str(getattr(torch.cuda.get_device_properties(device), "gcnArchName", "") or "").lower()
        base_arch = gcn_arch.split(":", 1)[0]
        return base_arch.startswith(("gfx90a", "gfx94", "gfx95", "gfx11", "gfx12"))
    except Exception:
        return False


def _attach_hybrid_mlp_cuda_graphs(mod: nn.Module, default_device: torch.device, include_ffn: bool = True) -> int:
    """Wrap each layer's FFN/MoE block (`mlp`, `block_sparse_moe`, `feed_forward`, `ffn`) and
    hyper-connection blocks with `_CUDAGraphBlockWrapper` for any CUDA/ROCm model that skips
    full-stage CUDA/HIP Graphs (Qwen4, Qwen3.5, DeepSeek-V3, Kimi K2.5, Mixtral, Gemma 2/3, etc.).
    """
    if default_device.type != "cuda":
        return 0
    if os.environ.get("USWARM_HYBRID_MLP_GRAPHS", "1").strip().lower() in ("0", "false", "no", "off"):
        return 0
    if not _rocm_supports_hip_graphs(default_device):
        return 0
    layer_devs = getattr(mod, "layer_devices", None)
    attached = 0
    for l_idx, layer in enumerate(getattr(mod, "layers", [])):
        ldev = layer_devs[l_idx] if (layer_devs and l_idx < len(layer_devs)) else default_device
        if ldev.type != "cuda":
            continue
        if include_ffn:
            for attr in _GRAPHABLE_FFN_ATTRS:
                block = getattr(layer, attr, None)
                if block is None or isinstance(block, _CUDAGraphBlockWrapper):
                    continue
                if any(isinstance(sub, _OffloadedFusedExperts) for sub in block.modules()):
                    continue
                setattr(layer, attr, _CUDAGraphBlockWrapper(block, ldev))
                attached += 1
                break
    return attached


def _quantize_stage_module(
    mod: nn.Module,
    bits: int,
    device: torch.device,
    allow_software: bool = False,
) -> Tuple[str, int]:
    """Quantize transformer layer linear weights (leaving lm_head & embeddings untouched).

    Uses `torchao` hardware kernels (`Float8WeightOnlyConfig` / `Int4WeightOnlyConfig`) or native
    FP8 E4M3 on NVIDIA CUDA / AMD ROCm for 2x-3x faster decode & ~70% less VRAM. On Apple MPS/CPU
    (which lack fused INT4 GEMM kernels; Apple Silicon uses MLX for fast 4-bit), stays in fast
    native BF16/FP16 unless `allow_software=True` is explicitly requested for VRAM savings.
    """
    if bits not in (4, 8):
        return "none", 0
    # Prefer hardware-fused FP8 (`torch._scaled_mm`) and fused Triton W4A16 INT4 GEMV/GEMM kernels on
    # CUDA/ROCm: zero intermediate HBM weight materialization AND 100% CUDA-Graph capturable!
    # Streams one Linear at a time from CPU -> GPU -> fused quantized so peak VRAM == final quantized VRAM!
    use_fp8 = bits == 8 and _cuda_supports_fp8(device)
    layer_devs = getattr(mod, "layer_devices", None)
    if device.type == "cuda":
        fused_replaced = 0
        fused_tag = ""
        for l_idx, layer in enumerate(getattr(mod, "layers", [])):
            target_dev = layer_devs[l_idx] if (layer_devs and l_idx < len(layer_devs)) else device
            for name, child in list(layer.named_modules()):
                is_tp_col = isinstance(child, _TensorParallelColumnLinear)
                is_tp_row = isinstance(child, _TensorParallelRowLinear)
                if (isinstance(child, nn.Linear) or is_tp_col or is_tp_row) and child.in_features >= 128 and child.out_features >= 128:
                    if name.rsplit(".", 1)[-1] in _SKIP_DENSE_INT4_LEAVES:
                        continue
                    if is_tp_col or is_tp_row:
                        tmp_lin = nn.Linear(child.in_features, child.out_features, bias=(is_tp_col and child.bias is not None), device="meta")
                        tmp_lin.weight = nn.Parameter(child.weight.detach().to(target_dev), requires_grad=False)
                        if is_tp_col and child.bias is not None:
                            tmp_lin.bias = nn.Parameter(child.bias.detach().to(target_dev), requires_grad=False)
                        child_on_gpu = tmp_lin
                    else:
                        child_on_gpu = child.to(target_dev) if child.weight.device != target_dev else child
                    res = try_make_fused_linear(child_on_gpu, bits, target_dev, group_size=64)
                    if res is not None:
                        qmod, qtag = res
                        if is_tp_row:
                            row_bias = child.bias.detach().to(target_dev) if child.bias is not None else None
                            qmod = _TensorParallelQuantRowLinear(qmod, bias=row_bias, group=child._group)
                            qmod.defer_all_reduce = bool(getattr(child, "defer_all_reduce", False))
                        parts = name.split(".")
                        parent = layer
                        for p in parts[:-1]:
                            parent = getattr(parent, p)
                        setattr(parent, parts[-1], qmod)
                        del child_on_gpu
                        fused_replaced += 1
                        fused_tag = qtag
            # Move remaining small layer weights (RMSNorm, routers, biases) onto target_dev.
            layer.to(target_dev)
        if fused_replaced > 0:
            torch.cuda.empty_cache()
            return fused_tag, bits

    # Ensure layers are on target_dev before fallback quantizers run.
    if device.type == "cuda":
        for l_idx, layer in enumerate(getattr(mod, "layers", [])):
            target_dev = layer_devs[l_idx] if (layer_devs and l_idx < len(layer_devs)) else device
            layer.to(target_dev)

    allow_torchao_fp8 = os.environ.get("USWARM_USE_TORCHAO_FP8", "0").strip().lower() in ("1", "true", "yes")
    if device.type == "cuda" and (bits == 4 or (bits == 8 and (not use_fp8 or allow_torchao_fp8))):
        try:
            from torchao.quantization import (  # type: ignore
                Float8WeightOnlyConfig,
                Int4WeightOnlyConfig,
                Int8WeightOnlyConfig,
                quantize_,
            )
            if bits == 4:
                cfg, label = Int4WeightOnlyConfig(group_size=64), "torchao-int4"
            elif use_fp8:
                cfg, label = Float8WeightOnlyConfig(), "torchao-fp8"
            else:
                cfg, label = Int8WeightOnlyConfig(), "torchao-int8"
            quantize_(mod.layers, cfg)
            return label, bits
        except Exception:
            pass
    elif device.type != "cuda" and not allow_software:
        return "none", 0

    replaced = 0
    for layer in getattr(mod, "layers", []):
        for name, child in list(layer.named_modules()):
            if isinstance(child, nn.Linear) and child.in_features >= 128 and child.out_features >= 128:
                if bits == 4 and (child.in_features % 64 != 0 or child.in_features % 2 != 0):
                    continue
                layer_dev = child.weight.device
                parts = name.split(".")
                parent = layer
                for p in parts[:-1]:
                    parent = getattr(parent, p)
                setattr(parent, parts[-1], _PackedWeightOnlyLinear(child, bits=bits, group_size=64).to(layer_dev))
                replaced += 1
    if replaced == 0:
        return "none", 0
    tag = "native-fp8" if (use_fp8 and hasattr(torch, "float8_e4m3fn")) else f"native-int{bits}"
    return tag, bits


def _measure_torch_bandwidth_gbps(device: torch.device, fallback: float) -> float:
    """Fast (~20 ms) empirical GPU DRAM bandwidth probe (64 MB matrix) across CUDA, ROCm, MPS, and CPU."""
    try:
        dtype = torch.float16 if device.type in ("cuda", "mps") else torch.float32
        elem = 2 if dtype == torch.float16 else 4
        rows, cols = 4096, (64 * 1024 * 1024) // (4096 * elem)
        w = torch.ones((rows, cols), device=device, dtype=dtype)
        x = torch.ones((1, rows), device=device, dtype=dtype)

        def sync():
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elif device.type == "mps":
                torch.mps.synchronize()

        with torch.inference_mode():
            _ = torch.matmul(x, w)
            sync()
            iters = 8
            t0 = time.perf_counter()
            for _ in range(iters):
                _ = torch.matmul(x, w)
            sync()
        dt = max(1e-5, time.perf_counter() - t0)
        return round((iters * rows * cols * elem / dt) / 1e9, 1)
    except Exception:
        return fallback


def _extract_linear_specs(mod: UniversalPartialTorchModule) -> Dict[int, Tuple[int, int, int, int, int]]:
    """Return `{local_idx: (conv_dim, conv_kernel_size, num_v_heads, head_k_dim, head_v_dim)}` for GDN layers."""
    specs: Dict[int, Tuple[int, int, int, int, int]] = {}
    for l_idx, layer in enumerate(mod.layers):
        la = getattr(layer, "linear_attn", None)
        if la is None:
            continue
        conv = getattr(la, "conv1d", None)
        kd = getattr(la, "key_dim", None)
        vd = getattr(la, "value_dim", None)
        hkd = getattr(la, "head_k_dim", None)
        hvd = getattr(la, "head_v_dim", None)
        nvh = getattr(la, "num_v_heads", None)
        if conv is None or not all(isinstance(x, int) and x > 0 for x in (kd, vd, hkd, hvd)):
            continue
        conv_dim = int(getattr(la, "conv_dim", 2 * kd + vd))
        conv_k = int(conv.weight.shape[-1])
        num_vh = int(nvh) if isinstance(nvh, int) and nvh > 0 else (vd // hvd)
        specs[l_idx] = (conv_dim, conv_k, num_vh, int(hkd), int(hvd))
    return specs


class _StaticGraphCache:
    """Fixed-shape KV + optional hybrid DeltaNet cache for full-stage CUDA/HIP Graph capture."""

    def __init__(
        self,
        k_list: List[Optional[torch.Tensor]],
        v_list: List[Optional[torch.Tensor]],
        write_pos_buf: torch.Tensor,
        batch_idx: Optional[torch.Tensor] = None,
        conv_states: Optional[List[Optional[torch.Tensor]]] = None,
        recurrent_states: Optional[List[Optional[torch.Tensor]]] = None,
        conv_hist_bufs: Optional[Dict[int, torch.Tensor]] = None,
        rec_hist_bufs: Optional[Dict[int, torch.Tensor]] = None,
        seq_len_step: int = 1,
    ) -> None:
        self.k_cache = k_list
        self.v_cache = v_list
        self.write_pos = write_pos_buf
        self.batch_idx = batch_idx
        self.conv_states = conv_states if conv_states is not None else [None] * len(k_list)
        self.recurrent_states = recurrent_states if recurrent_states is not None else [None] * len(k_list)
        self.conv_hist_bufs = conv_hist_bufs or {}
        self.rec_hist_bufs = rec_hist_bufs or {}
        self.seq_len_step = int(seq_len_step)

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return 0

    def get_conv_state(self, layer_idx: int, state_idx: int = 0) -> Optional[torch.Tensor]:
        return self.conv_states[layer_idx] if state_idx == 0 else None

    def get_recurrent_state(self, layer_idx: int, state_idx: int = 0) -> Optional[torch.Tensor]:
        return self.recurrent_states[layer_idx] if state_idx == 0 else None

    def is_recording_past(self, layer_idx: int = 0) -> bool:
        return layer_idx in self.rec_hist_bufs

    def get_recurrent_states_to_keep(self, layer_idx: int = 0) -> int:
        return self.seq_len_step if layer_idx in self.rec_hist_bufs else 0

    def increase_count(self, layer_idx: int = 0, state_idx: int = 0) -> None:
        return

    def update_conv_state(
        self,
        conv_states: torch.Tensor,
        layer_idx: int,
        state_idx: int = 0,
        conv_kernel_size: Optional[int] = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        st = self.conv_states[layer_idx]
        assert st is not None
        k_sz = int(conv_kernel_size or st.shape[-1])
        full = torch.cat((st, conv_states), dim=-1)
        ch = self.conv_hist_bufs.get(layer_idx)
        if ch is not None:
            ch.copy_(full)
        st.copy_(full[..., -k_sz:])
        return full

    def update_recurrent_state(
        self,
        recurrent_states: Any,
        layer_idx: int,
        state_idx: int = 0,
        **kwargs: Any,
    ) -> torch.Tensor:
        rs = self.recurrent_states[layer_idx]
        assert rs is not None
        rh = self.rec_hist_bufs.get(layer_idx)
        if isinstance(recurrent_states, list):
            if rh is not None:
                rh[:, 0].copy_(rs)
                for idx_s, st_s in enumerate(recurrent_states):
                    if idx_s + 1 < rh.shape[1]:
                        rh[:, idx_s + 1].copy_(st_s)
            rs.copy_(recurrent_states[-1])
        else:
            if rh is not None and rh.shape[1] >= 2:
                rh[:, 0].copy_(rs)
                rh[:, 1].copy_(recurrent_states)
            rs.copy_(recurrent_states)
        return rs

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: Optional[dict[str, Any]] = None,
        **extra: Any,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        kc = self.k_cache[layer_idx]
        vc = self.v_cache[layer_idx]
        assert kc is not None and vc is not None
        if self.batch_idx is not None:
            kc[self.batch_idx, :, self.write_pos, :] = key_states[:, :, 0, :]
            vc[self.batch_idx, :, self.write_pos, :] = value_states[:, :, 0, :]
        else:
            kc.index_copy_(2, self.write_pos, key_states)
            vc.index_copy_(2, self.write_pos, value_states)
        return kc, vc


def _run_stage_layers_graphed(
    mod: UniversalPartialTorchModule,
    hidden_states: torch.Tensor,
    position_ids: torch.Tensor,
    cache_position: torch.Tensor,
    attn_mask: torch.Tensor,
    cache: _StaticGraphCache,
    tap_bufs: Optional[Dict[int, torch.Tensor]] = None,
) -> torch.Tensor:
    assert mod.rotary_emb is not None
    pos_rot = position_ids[None, ...].expand(3, *position_ids.shape) if mod.uses_mrope else position_ids
    pos_emb_by_type: Dict[str, Any] = {}
    if mod.rotary_takes_layer_type:
        for lt in mod.distinct_layer_types:
            pos_emb_by_type[lt] = mod.rotary_emb(hidden_states, pos_rot, layer_type=lt)
    else:
        g_emb = mod.rotary_emb(hidden_states, pos_rot)
        for lt in mod.distinct_layer_types:
            pos_emb_by_type[lt] = g_emb
    for local_idx, layer in enumerate(mod.layers):
        sig = mod._layer_sig_info[local_idx]
        ltype = mod.layer_types[local_idx]
        kw: Dict[str, Any] = {"attention_mask": (None if ltype == "linear_attention" else attn_mask)}
        if sig["has_conv_mask"]:
            kw["conv_mask"] = None
        if sig["has_pos_emb"]:
            kw["position_embeddings"] = pos_emb_by_type.get(ltype) or next(iter(pos_emb_by_type.values()))
        if sig["has_pos_ids"]:
            kw["position_ids"] = pos_rot
        if sig["has_use_cache"]:
            kw["use_cache"] = True
        if sig["has_cache"]:
            kw["cache"] = cache
        elif sig["has_past_kv"]:
            kw["past_key_values"] = cache
        if sig["has_cache_pos"]:
            kw["cache_position"] = cache_position
        out = layer(hidden_states, **kw)
        hidden_states = out[0] if isinstance(out, tuple) else out
        if tap_bufs is not None and local_idx in tap_bufs:
            tap_bufs[local_idx].copy_(hidden_states)
    if mod.is_last:
        if mod.norm is not None:
            hidden_states = mod.norm(hidden_states)
        assert mod.lm_head is not None
        logits = mod.lm_head(hidden_states)
        if mod.final_logit_softcapping:
            cap = float(mod.final_logit_softcapping)
            logits = torch.tanh(logits / cap) * cap
        return logits
    return hidden_states


class CUDAGraphAccelerator:
    """Static-shape CUDA/HIP Graph accelerator for NVIDIA CUDA and AMD ROCm stages (including hybrid Qwen
    DeltaNet models for T in {1..4}, TP > 1 via NCCL/RCCL, and both greedy & sampled t > 0 decode).

    Eliminates eager PyTorch Python/kernel-launch overhead (~1,600-3,700 launches/tok -> 1 graph replay)
    with bit-exact parity and automatic fallback to eager on unsupported shapes/architectures.
    """

    def __init__(self, backend: "TorchStageBackend", pool_cap: int = 16) -> None:
        self.backend = backend
        self.pool_cap = pool_cap
        self.eligible = False
        self._has_linear = False
        self._linear_specs: Dict[int, Tuple[int, int, int, int, int]] = {}
        self._single_graphs: Dict[Tuple[int, bool], Dict[str, Any]] = {}
        self._active_sid: Optional[str] = None
        self._active_kv: Optional[Tuple[List[Optional[torch.Tensor]], List[Optional[torch.Tensor]]]] = None
        self._active_conv: Optional[List[Optional[torch.Tensor]]] = None
        self._active_rec: Optional[List[Optional[torch.Tensor]]] = None
        self._last_single_bundle: Optional[Dict[str, Any]] = None
        self._last_single_len: int = 0
        self._batch_graphs: Dict[Tuple[Tuple[str, ...], bool], Dict[str, Any]] = {}
        self._k_range: Optional[torch.Tensor] = None

    def reset(self) -> None:
        self._single_graphs.clear()
        self._batch_graphs.clear()
        self._active_sid = None
        self._active_kv = None
        self._active_conv = None
        self._active_rec = None
        self._last_single_bundle = None
        self._last_single_len = 0
        self._k_range = None
        self._has_linear = False
        self._linear_specs = {}
        self.eligible = False

    def on_open(self) -> None:
        self.reset()
        b = self.backend
        if b.device.type != "cuda" or b.model is None or b.config is None:
            return
        layer_devs = getattr(b, "layer_devices", [b.device])
        single_dev = len({str(d) for d in layer_devs}) == 1
        # In-process multi-GPU `_ParallelLmHead` spans >1 local device; distributed `_DistributedParallelLmHead` is 1 GPU/rank.
        multi_dev_lm_head = isinstance(b.model.lm_head, _ParallelLmHead) and len(b.model.lm_head.devices) > 1
        self._linear_specs = _extract_linear_specs(b.model) if b.model.has_linear_attention else {}
        self._has_linear = bool(b.model.has_linear_attention)
        # Enable full-stage CUDA/HIP graphs for standard, hybrid Qwen DeltaNet, and TP>1 stages!
        self.eligible = (
            single_dev
            and not multi_dev_lm_head
            and b.kv_bits == 0
            and b.use_static_cache
            and b.model.rotary_emb is not None
            and b.model.rotary_emb_local is None
            and not b.model.has_indexed_attention
            and not getattr(b.config, "sliding_window", None)
            and b.model.hc_count == 1
            and b.model.hyper_connection_mixer is None
            and not b.model.needs_ple_ids
            and not str(b.quant_backend).startswith("torchao-")
        )
        if self.eligible:
            self._k_range = torch.arange(b.max_seq_len, device=b.device, dtype=torch.long)

    def _ensure_single_buffers(
        self,
    ) -> Tuple[List[Optional[torch.Tensor]], List[Optional[torch.Tensor]], List[Optional[torch.Tensor]], List[Optional[torch.Tensor]]]:
        if self._active_kv is not None and self._active_conv is not None and self._active_rec is not None:
            return self._active_kv[0], self._active_kv[1], self._active_conv, self._active_rec
        b = self.backend
        assert b.model is not None and b.config is not None
        n_layers = len(b.model.layers)
        head_dim = getattr(b.config, "head_dim", None) or (b.config.hidden_size // b.config.num_attention_heads)
        num_kv_heads = getattr(b.config, "num_key_value_heads", b.config.num_attention_heads)
        if b.tp_size > 1 and num_kv_heads % b.tp_size == 0:
            num_kv_heads = num_kv_heads // b.tp_size
        k_list: List[Optional[torch.Tensor]] = [
            None if i in self._linear_specs else torch.zeros((1, num_kv_heads, b.max_seq_len, head_dim), device=b.device, dtype=b.dtype)
            for i in range(n_layers)
        ]
        v_list: List[Optional[torch.Tensor]] = [
            None if i in self._linear_specs else torch.zeros((1, num_kv_heads, b.max_seq_len, head_dim), device=b.device, dtype=b.dtype)
            for i in range(n_layers)
        ]
        conv_list: List[Optional[torch.Tensor]] = [None] * n_layers
        rec_list: List[Optional[torch.Tensor]] = [None] * n_layers
        for l_idx, (conv_dim, conv_k, n_vh, dk, dv) in self._linear_specs.items():
            conv_list[l_idx] = torch.zeros((1, conv_dim, conv_k), device=b.device, dtype=b.dtype)
            rec_list[l_idx] = torch.zeros((1, n_vh, dk, dv), device=b.device, dtype=torch.float32)
        self._active_kv = (k_list, v_list)
        self._active_conv = conv_list
        self._active_rec = rec_list
        return k_list, v_list, conv_list, rec_list

    @torch.inference_mode()
    def flush_active_single(self) -> None:
        if self._active_sid is None or self._active_kv is None:
            return
        sess = self.backend.sessions.get(self._active_sid)
        if sess is not None and isinstance(sess.cache, StaticStageKVCache) and sess.seq_len > 0:
            k_list, v_list = self._active_kv
            pos = sess.seq_len
            for l_idx in range(len(k_list)):
                if k_list[l_idx] is not None and sess.cache.k_cache[l_idx] is not None:
                    sess.cache.k_cache[l_idx][0, :, :pos, :].copy_(k_list[l_idx][0, :, :pos, :])
                    sess.cache.v_cache[l_idx][0, :, :pos, :].copy_(v_list[l_idx][0, :, :pos, :])
            if self._has_linear and self._active_conv is not None and self._active_rec is not None:
                for l_idx in self._linear_specs:
                    if self._active_conv[l_idx] is not None and sess.cache.conv_states[l_idx] is not None:
                        sess.cache.conv_states[l_idx].copy_(self._active_conv[l_idx])
                        sess.cache.conv_has_prev[l_idx] = True
                    if self._active_rec[l_idx] is not None and sess.cache.recurrent_states[l_idx] is not None:
                        sess.cache.recurrent_states[l_idx].copy_(self._active_rec[l_idx])
                        sess.cache.rec_has_prev[l_idx] = True
        self._active_sid = None
        self._last_single_bundle = None
        self._last_single_len = 0

    @torch.inference_mode()
    def _flush_batch_graph(self, bkey_full: Tuple[Tuple[str, ...], bool]) -> None:
        bg = self._batch_graphs.pop(bkey_full, None)
        if bg is None:
            return
        batch_key = bkey_full[0]
        bk, bv, positions = bg["bk"], bg["bv"], bg["positions"]
        for b_i, sid in enumerate(batch_key):
            sess = self.backend.sessions.get(sid)
            if sess is not None and isinstance(sess.cache, StaticStageKVCache):
                pos = positions[b_i]
                if pos > 0:
                    for l_idx in range(len(bk)):
                        if bk[l_idx] is not None and sess.cache.k_cache[l_idx] is not None:
                            sess.cache.k_cache[l_idx][0, :, :pos, :].copy_(bk[l_idx][b_i, :, :pos, :])
                            sess.cache.v_cache[l_idx][0, :, :pos, :].copy_(bv[l_idx][b_i, :, :pos, :])
                sess.seq_len = pos
                sess.cache.seq_len = pos

    @torch.inference_mode()
    def flush_for_sessions(self, session_ids: List[str]) -> None:
        if self._active_sid in session_ids:
            self.flush_active_single()
        for bkey_full in list(self._batch_graphs.keys()):
            if any(sid in bkey_full[0] for sid in session_ids):
                self._flush_batch_graph(bkey_full)

    @torch.inference_mode()
    def _bind_single_session(self, sid: str):
        b = self.backend
        for bkey_full in list(self._batch_graphs.keys()):
            if sid in bkey_full[0]:
                self._flush_batch_graph(bkey_full)
        sess = b._get_session(sid)
        k_list, v_list, conv_list, rec_list = self._ensure_single_buffers()
        if self._active_sid == sid:
            return sess, k_list, v_list
        if self._active_sid is not None:
            self.flush_active_single()
        pos = sess.seq_len
        if pos > 0:
            for l_idx in range(len(k_list)):
                if k_list[l_idx] is not None and sess.cache.k_cache[l_idx] is not None:
                    k_list[l_idx][0, :, :pos, :].copy_(sess.cache.k_cache[l_idx][0, :, :pos, :])
                    v_list[l_idx][0, :, :pos, :].copy_(sess.cache.v_cache[l_idx][0, :, :pos, :])
            if self._has_linear:
                for l_idx in self._linear_specs:
                    if conv_list[l_idx] is not None and sess.cache.conv_states[l_idx] is not None:
                        if sess.cache.conv_has_prev[l_idx]:
                            conv_list[l_idx].copy_(sess.cache.conv_states[l_idx])
                        else:
                            conv_list[l_idx].zero_()
                    if rec_list[l_idx] is not None and sess.cache.recurrent_states[l_idx] is not None:
                        if sess.cache.rec_has_prev[l_idx]:
                            rec_list[l_idx].copy_(sess.cache.recurrent_states[l_idx])
                        else:
                            rec_list[l_idx].zero_()
        elif self._has_linear:
            for l_idx in self._linear_specs:
                if conv_list[l_idx] is not None:
                    conv_list[l_idx].zero_()
                if rec_list[l_idx] is not None:
                    rec_list[l_idx].zero_()
        self._active_sid = sid
        self._last_single_bundle = None
        self._last_single_len = 0
        return sess, k_list, v_list

    @torch.inference_mode()
    def _get_or_capture_single_graph(self, L: int, greedy: bool) -> Dict[str, Any]:
        gkey = (L, bool(greedy))
        if gkey in self._single_graphs:
            return self._single_graphs[gkey]
        b = self.backend
        mod = b.model
        assert mod is not None and self._k_range is not None
        dev = b.device
        dtype = b.dtype
        k_list, v_list, conv_list, rec_list = self._ensure_single_buffers()

        # Save active KV + DeltaNet states so warmup/capture NEVER corrupts a live session.
        saved_len = 0
        saved_k = None
        saved_v = None
        saved_conv = None
        saved_rec = None
        if self._active_sid is not None:
            sess = b.sessions.get(self._active_sid)
            if sess is not None and sess.seq_len > 0:
                saved_len = sess.seq_len
                saved_k = [None if k is None else k[:, :, :saved_len, :].clone() for k in k_list]
                saved_v = [None if v is None else v[:, :, :saved_len, :].clone() for v in v_list]
                if self._has_linear:
                    saved_conv = [None if c is None else c.clone() for c in conv_list]
                    saved_rec = [None if r is None else r.clone() for r in rec_list]

        try:
            if mod.is_first:
                in_buf = torch.ones((1, L), device=dev, dtype=torch.long)
            else:
                in_buf = torch.zeros((1, L, b.hidden_size), device=dev, dtype=dtype)
            pos_buf = torch.arange(L, device=dev, dtype=torch.long)
            pos2d_buf = pos_buf.unsqueeze(0).clone()
            k_r = self._k_range[None, :]
            q_r = pos_buf[:, None]
            assert b._zero_scalar is not None and b._ninf_scalar is not None
            mask_buf = torch.where((k_r <= q_r).unsqueeze(0).unsqueeze(0), b._zero_scalar, b._ninf_scalar).clone()
            conv_hist_bufs: Dict[int, torch.Tensor] = {}
            rec_hist_bufs: Dict[int, torch.Tensor] = {}
            if self._has_linear and L > 1:
                for l_idx, (conv_dim, conv_k, n_vh, dk, dv) in self._linear_specs.items():
                    conv_hist_bufs[l_idx] = torch.zeros((1, conv_dim, conv_k + L), device=dev, dtype=dtype)
                    rec_hist_bufs[l_idx] = torch.zeros((1, L + 1, n_vh, dk, dv), device=dev, dtype=torch.float32)
            cache_view = _StaticGraphCache(
                k_list,
                v_list,
                pos_buf,
                conv_states=conv_list if self._has_linear else None,
                recurrent_states=rec_list if self._has_linear else None,
                conv_hist_bufs=conv_hist_bufs,
                rec_hist_bufs=rec_hist_bufs,
                seq_len_step=L,
            )
            tap_bufs: Dict[int, torch.Tensor] = {
                l_idx: torch.zeros((1, L, b.hidden_size), device=dev, dtype=dtype)
                for l_idx, _g_idx in b._local_tap_indices
            }

            def step_fn():
                h = mod.embed_tokens(in_buf) if mod.is_first else in_buf
                out = _run_stage_layers_graphed(
                    mod, h, pos2d_buf, pos_buf, mask_buf, cache_view, tap_bufs=(tap_bufs if tap_bufs else None)
                )
                if mod.is_last and greedy:
                    return out[0].argmax(dim=-1)
                return out

            stream = _get_shared_cuda_graph_stream(dev)
            pool = _get_shared_cuda_graph_pool(dev)
            stream.wait_stream(torch.cuda.current_stream(dev))
            with torch.cuda.stream(stream):
                for _ in range(3):
                    out_buf = step_fn()
            torch.cuda.current_stream(dev).wait_stream(stream)

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=pool, stream=stream):
                out_buf = step_fn()
            torch.cuda.current_stream(dev).wait_stream(stream)
        finally:
            if saved_len > 0 and saved_k is not None and saved_v is not None:
                for l_idx in range(len(k_list)):
                    if k_list[l_idx] is not None and saved_k[l_idx] is not None:
                        k_list[l_idx][:, :, :saved_len, :].copy_(saved_k[l_idx])
                        v_list[l_idx][:, :, :saved_len, :].copy_(saved_v[l_idx])
            if self._has_linear and saved_conv is not None and saved_rec is not None:
                for l_idx in self._linear_specs:
                    if conv_list[l_idx] is not None and saved_conv[l_idx] is not None:
                        conv_list[l_idx].copy_(saved_conv[l_idx])
                    if rec_list[l_idx] is not None and saved_rec[l_idx] is not None:
                        rec_list[l_idx].copy_(saved_rec[l_idx])

        bundle = {
            "graph": g,
            "greedy": bool(greedy),
            "in_buf": in_buf,
            "pos_buf": pos_buf,
            "pos2d_buf": pos2d_buf,
            "mask_buf": mask_buf,
            "out_buf": out_buf,
            "tap_bufs": tap_bufs,
            "conv_hist_bufs": conv_hist_bufs,
            "rec_hist_bufs": rec_hist_bufs,
            "cache": cache_view,
        }
        self._single_graphs[gkey] = bundle
        return bundle

    def _rollback_active_linear(self, delta: int) -> bool:
        """Roll back active DeltaNet static buffers by `delta` tokens from the last graphed verify step."""
        if not self._has_linear or delta <= 0:
            return True
        bundle = self._last_single_bundle
        if (
            bundle is None
            or self._active_conv is None
            or self._active_rec is None
            or delta > self._last_single_len
            or not bundle.get("rec_hist_bufs")
        ):
            return False
        L = self._last_single_len
        keep_idx = L - delta
        for l_idx in self._linear_specs:
            ch = bundle["conv_hist_bufs"].get(l_idx)
            cs = self._active_conv[l_idx]
            if ch is not None and cs is not None:
                k_sz = int(cs.shape[-1])
                end_i = int(ch.shape[-1]) - delta
                start_i = end_i - k_sz
                cs.copy_(ch[..., start_i:end_i])
            rh = bundle["rec_hist_bufs"].get(l_idx)
            rs = self._active_rec[l_idx]
            if rh is not None and rs is not None:
                rs.copy_(rh[:, keep_idx])
        self._last_single_bundle = None
        self._last_single_len = 0
        return True

    def truncate(self, session_id: str, new_len: int) -> Optional[dict[str, Any]]:
        for bkey_full in list(self._batch_graphs.keys()):
            if session_id in bkey_full[0]:
                self._flush_batch_graph(bkey_full)
        if self._active_sid == session_id:
            sess = self.backend.sessions.get(session_id)
            if sess is not None:
                if new_len < 0 or new_len > sess.seq_len:
                    raise ValueError(f"Invalid truncate new_len={new_len} for seq_len={sess.seq_len}")
                delta = sess.seq_len - new_len
                if new_len == 0 and self._has_linear:
                    if self._active_conv is not None and self._active_rec is not None:
                        for l_idx in self._linear_specs:
                            if self._active_conv[l_idx] is not None:
                                self._active_conv[l_idx].zero_()
                            if self._active_rec[l_idx] is not None:
                                self._active_rec[l_idx].zero_()
                    sess.cache.reset()
                elif delta > 0 and self._has_linear:
                    if not self._rollback_active_linear(delta):
                        # Cannot roll back beyond last graphed verify step -> flush to session cache.
                        self.flush_active_single()
                        return None
                sess.seq_len = new_len
                sess.cache.seq_len = new_len
                return {"session_id": session_id, "seq_len": new_len}
        return None

    def close(self, session_id: str) -> None:
        if self._active_sid == session_id:
            self._active_sid = None
            self._last_single_bundle = None
            self._last_single_len = 0
        for bkey_full in list(self._batch_graphs.keys()):
            if session_id in bkey_full[0]:
                self._flush_batch_graph(bkey_full)

    def can_handle_forward(self, meta: dict[str, Any]) -> bool:
        b = self.backend
        if not self.eligible or b.model is None or self._k_range is None:
            return False
        if meta.get("tree_parents") is not None or meta.get("compact_tree") is not None or meta.get("lookahead"):
            return False
        if b.model.is_first:
            token_ids = meta.get("token_ids")
            if token_ids is None:
                return False
            seq_len = len(token_ids)
        else:
            seq_len = int(meta["seq_len"])
        sid = str(meta["session_id"])
        sess = b.sessions.get(sid)
        # Hybrid DeltaNet models must run initial prefill eagerly (to initialize conv_state/recurrent_state from pos=0),
        # then replay static CUDA/HIP Graphs for ALL decode & verify steps T in {1..4}!
        if self._has_linear and (sess is None or sess.seq_len == 0):
            return False
        is_prefill = (sess is None or sess.seq_len == 0) and seq_len > 1
        max_l = 4 if self._has_linear else 20
        return (not is_prefill) and 1 <= seq_len <= max_l

    @torch.inference_mode()
    def forward(self, meta: dict[str, Any], payload: bytes) -> Tuple[dict[str, Any], bytes]:
        b = self.backend
        assert b.model is not None and self._k_range is not None
        sid = str(meta["session_id"])
        seq_len = len(meta["token_ids"]) if b.model.is_first else int(meta["seq_len"])
        temperature = float(meta.get("temperature", 0.0))
        top_p = float(meta.get("top_p", 1.0))
        seed = meta.get("seed")
        greedy = (not b.model.is_last) or (temperature <= 0.0)
        with torch.cuda.device(b.device):
            sess, _k_list, _v_list = self._bind_single_session(sid)
            truncate_to = meta.get("truncate_to")
            if truncate_to is not None:
                t_len = int(truncate_to)
                if t_len < 0 or t_len > sess.seq_len:
                    raise ValueError(f"Invalid truncate new_len={t_len} for seq_len={sess.seq_len}")
                delta = sess.seq_len - t_len
                if delta > 0 and self._has_linear:
                    if not self._rollback_active_linear(delta):
                        raise RuntimeError("Hybrid graph rollback exceeded recorded history")
                sess.seq_len = t_len
                sess.cache.seq_len = t_len

            base_pos = sess.seq_len
            end_pos = base_pos + seq_len
            if end_pos > b.max_seq_len:
                raise ValueError(f"Sequence length {end_pos} exceeds max_seq_len {b.max_seq_len}")
            bundle = self._get_or_capture_single_graph(seq_len, greedy=greedy)

            main_payload, up_tap_bytes, up_tap_entries = b._split_payload_and_taps(meta, payload)
            if b.model.is_first:
                bundle["in_buf"].copy_(torch.tensor([meta["token_ids"]], device=b.device, dtype=torch.long))
            else:
                in_dtype = str(meta.get("wire_dtype", "bf16"))
                h_in = _decode_hidden_torch(main_payload, (1, seq_len, b.hidden_size), in_dtype, b.device, b.dtype)
                bundle["in_buf"].copy_(h_in)

            pos_slice = b._pos_table[base_pos:end_pos]
            bundle["pos_buf"].copy_(pos_slice)
            bundle["pos2d_buf"].copy_(pos_slice.unsqueeze(0))
            keep = (self._k_range[None, :] <= pos_slice[:, None]).unsqueeze(0).unsqueeze(0)
            assert b._zero_scalar is not None and b._ninf_scalar is not None
            bundle["mask_buf"].copy_(torch.where(keep, b._zero_scalar, b._ninf_scalar))

            bundle["graph"].replay()
            if self._has_linear:
                self._last_single_bundle = bundle if seq_len > 1 else None
                self._last_single_len = seq_len if seq_len > 1 else 0

            sess.seq_len = end_pos
            sess.cache.seq_len = end_pos

            captured_taps: Dict[int, torch.Tensor] = (
                {g_idx: bundle["tap_bufs"][l_idx] for l_idx, g_idx in b._local_tap_indices}
                if b._local_tap_indices and bundle.get("tap_bufs")
                else {}
            )

            if not b.model.is_last:
                out_dtype = str(meta.get("out_wire_dtype") or meta.get("wire_dtype") or ("int8" if seq_len > 1 else "bf16"))
                out_bytes = _encode_hidden_torch(bundle["out_buf"], out_dtype)
                full_payload, tap_meta = b._pack_non_last_taps(out_bytes, up_tap_bytes, up_tap_entries, captured_taps)
                rep_meta = {
                    "session_id": sid,
                    "seq_len": seq_len,
                    "hidden_size": b.hidden_size,
                    "wire_dtype": out_dtype,
                    "cache_len": sess.seq_len,
                }
                rep_meta.update(tap_meta)
                return rep_meta, full_payload

            draft_ids = meta.get("draft_ids")
            if draft_ids is not None:
                if greedy:
                    pred_list = bundle["out_buf"].tolist()
                    accepted = []
                    k = len(draft_ids)
                    emitted: Optional[List[int]] = None
                    for i in range(min(k, len(pred_list))):
                        t_tok = int(pred_list[i])
                        if t_tok == int(draft_ids[i]):
                            accepted.append(t_tok)
                        else:
                            emitted = accepted + [t_tok]
                            break
                    if emitted is None:
                        emitted = list(accepted)
                        if len(pred_list) > k:
                            emitted.append(int(pred_list[k]))
                    result = {"accepted_count": len(accepted), "tokens": emitted}
                else:
                    result = verify_speculative_logits_gpu(
                        bundle["out_buf"][0],
                        draft_ids=draft_ids,
                        temperature=temperature,
                        top_p=top_p,
                        seed=seed,
                        base_position=base_pos,
                    )
                rep_meta = {
                    "session_id": sid,
                    "sampled": True,
                    "cache_len": sess.seq_len,
                    **result,
                }
                sess.last_spec_missed = int(result["accepted_count"]) < len(draft_ids)
                b._attach_eagle3_draft(rep_meta, sid, meta, base_pos, seq_len, result["tokens"], up_tap_bytes, up_tap_entries, captured_taps)
                return rep_meta, b""

            if greedy:
                tok = int(bundle["out_buf"][-1].item())
            else:
                tok = sample_token_from_logits_gpu(
                    bundle["out_buf"][0, -1, :],
                    temperature=temperature,
                    top_p=top_p,
                    seed=seed,
                    position=base_pos + seq_len - 1,
                )
            rep_meta = {
                "session_id": sid,
                "sampled": True,
                "tokens": [tok],
                "accepted_count": 0,
                "cache_len": sess.seq_len,
            }
            sess.last_spec_missed = False
            b._attach_eagle3_draft(rep_meta, sid, meta, base_pos, seq_len, [tok], up_tap_bytes, up_tap_entries, captured_taps)
            return rep_meta, b""

    def can_handle_batch(self, meta: dict[str, Any]) -> bool:
        b = self.backend
        if not self.eligible or b.model is None or self._k_range is None or self._has_linear:
            return False
        session_ids = meta.get("session_ids") or []
        return len(session_ids) > 1

    @torch.inference_mode()
    def forward_batch(self, meta: dict[str, Any], payload: bytes) -> Tuple[dict[str, Any], bytes]:
        b = self.backend
        assert b.model is not None and b.config is not None and self._k_range is not None
        session_ids = [str(s) for s in meta["session_ids"]]
        B = len(session_ids)
        temps = [float(t) for t in (meta.get("temperatures") or [0.0] * B)]
        top_ps = [float(p) for p in (meta.get("top_ps") or [1.0] * B)]
        seeds = meta.get("seeds") or [None] * B
        greedy = (not b.model.is_last) or all(t <= 0.0 for t in temps)
        bkey_full = (tuple(session_ids), greedy)

        with torch.cuda.device(b.device):
            if bkey_full not in self._batch_graphs:
                self.flush_for_sessions(session_ids)
                while len(self._batch_graphs) >= self.pool_cap:
                    old_k = next(iter(self._batch_graphs.keys()))
                    self._flush_batch_graph(old_k)

                sessions = [b._get_session(sid) for sid in session_ids]
                base_positions = [s.seq_len for s in sessions]
                n_layers = len(b.model.layers)
                head_dim = getattr(b.config, "head_dim", None) or (b.config.hidden_size // b.config.num_attention_heads)
                num_kv_heads = getattr(b.config, "num_key_value_heads", b.config.num_attention_heads)
                if b.tp_size > 1 and num_kv_heads % b.tp_size == 0:
                    num_kv_heads = num_kv_heads // b.tp_size
                dev = b.device
                dtype = b.dtype

                bk: List[Optional[torch.Tensor]] = [torch.zeros((B, num_kv_heads, b.max_seq_len, head_dim), device=dev, dtype=dtype) for _ in range(n_layers)]
                bv: List[Optional[torch.Tensor]] = [torch.zeros((B, num_kv_heads, b.max_seq_len, head_dim), device=dev, dtype=dtype) for _ in range(n_layers)]

                if b.model.is_first:
                    in_buf = torch.ones((B, 1), device=dev, dtype=torch.long)
                else:
                    in_buf = torch.zeros((B, 1, b.hidden_size), device=dev, dtype=dtype)
                pos_buf = torch.zeros((B,), device=dev, dtype=torch.long)
                pos2d_buf = torch.zeros((B, 1), device=dev, dtype=torch.long)
                assert b._zero_scalar is not None and b._ninf_scalar is not None
                mask_buf = torch.where((self._k_range[None, :] <= pos2d_buf).unsqueeze(1).unsqueeze(1), b._zero_scalar, b._ninf_scalar).clone()
                bidx = torch.arange(B, device=dev, dtype=torch.long)
                bcache = _StaticGraphCache(bk, bv, pos_buf, batch_idx=bidx)

                mod = b.model

                def bstep():
                    h = mod.embed_tokens(in_buf) if mod.is_first else in_buf
                    out = _run_stage_layers_graphed(mod, h, pos2d_buf, pos_buf, mask_buf, bcache)
                    if mod.is_last:
                        return out[:, -1, :].argmax(dim=-1) if greedy else out[:, -1, :]
                    return out

                stream = _get_shared_cuda_graph_stream(dev)
                pool = _get_shared_cuda_graph_pool(dev)
                stream.wait_stream(torch.cuda.current_stream(dev))
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        out_buf = bstep()
                torch.cuda.current_stream(dev).wait_stream(stream)

                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, pool=pool, stream=stream):
                    out_buf = bstep()
                torch.cuda.current_stream(dev).wait_stream(stream)

                # Populate real prefilled KV into bk, bv after warmup/capture.
                for l_idx in range(n_layers):
                    assert bk[l_idx] is not None and bv[l_idx] is not None
                    bk[l_idx].zero_()
                    bv[l_idx].zero_()
                for b_i, sess in enumerate(sessions):
                    pos = sess.seq_len
                    if pos > 0:
                        for l_idx in range(n_layers):
                            if bk[l_idx] is not None and sess.cache.k_cache[l_idx] is not None:
                                bk[l_idx][b_i, :, :pos, :].copy_(sess.cache.k_cache[l_idx][0, :, :pos, :])
                                bv[l_idx][b_i, :, :pos, :].copy_(sess.cache.v_cache[l_idx][0, :, :pos, :])

                self._batch_graphs[bkey_full] = {
                    "graph": g,
                    "greedy": greedy,
                    "bk": bk,
                    "bv": bv,
                    "bidx": bidx,
                    "cache": bcache,
                    "positions": list(base_positions),
                    "in_buf": in_buf,
                    "pos_buf": pos_buf,
                    "pos2d_buf": pos2d_buf,
                    "mask_buf": mask_buf,
                    "out_buf": out_buf,
                }

            bg = self._batch_graphs[bkey_full]
            base_positions = bg["positions"]
            if max(p + 1 for p in base_positions) > b.max_seq_len:
                raise ValueError(f"Batched sequence length {max(p + 1 for p in base_positions)} exceeds max_seq_len {b.max_seq_len}")

            if b.model.is_first:
                bg["in_buf"].copy_(torch.tensor(meta["token_ids"], dtype=torch.long, device=b.device).unsqueeze(1))
            else:
                in_dtype = str(meta.get("wire_dtype", "bf16"))
                h_in = _decode_hidden_torch(payload, (B, 1, b.hidden_size), in_dtype, b.device, b.dtype)
                bg["in_buf"].copy_(h_in)

            pos_t = torch.tensor(base_positions, dtype=torch.long, device=b.device)
            bg["pos_buf"].copy_(pos_t)
            bg["pos2d_buf"].copy_(pos_t.unsqueeze(1))
            keep = (self._k_range[None, :] <= bg["pos2d_buf"]).unsqueeze(1).unsqueeze(1)
            assert b._zero_scalar is not None and b._ninf_scalar is not None
            bg["mask_buf"].copy_(torch.where(keep, b._zero_scalar, b._ninf_scalar))

            bg["graph"].replay()
            bg["positions"] = [p + 1 for p in base_positions]

            if not b.model.is_last:
                out_dtype = str(meta.get("out_wire_dtype") or meta.get("wire_dtype") or "bf16")
                out_bytes = _encode_hidden_torch(bg["out_buf"], out_dtype)
                return (
                    {
                        "session_ids": session_ids,
                        "batch_size": B,
                        "seq_len": 1,
                        "hidden_size": b.hidden_size,
                        "wire_dtype": out_dtype,
                    },
                    out_bytes,
                )

            if greedy:
                tok_list = [int(t) for t in bg["out_buf"].tolist()]
            else:
                tok_list = _sample_rows_gpu(
                    bg["out_buf"],
                    temperatures=temps,
                    top_ps=top_ps,
                    seeds=list(seeds),
                    positions=list(base_positions),
                )
            return ({"session_ids": session_ids, "sampled": True, "tokens": tok_list}, b"")


class TorchStageBackend:
    backend_name = "torch"

    def __init__(self, device: str = "auto") -> None:
        self.device = resolve_device(device)
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.set_float32_matmul_precision("high")
        self.device_label, raw_vram_mb, self.bandwidth_gbps = _detect_torch_device_profile(self.device)
        self.total_vram_mb = raw_vram_mb
        free_vram_mb, _ = _cuda_free_and_total_mb(self.device) if self.device.type == "cuda" else (raw_vram_mb, raw_vram_mb)
        avail_vram_mb = free_vram_mb if (self.device.type == "cuda" and free_vram_mb > 0) else raw_vram_mb
        cap_raw = os.environ.get("USWARM_MAX_VRAM_MB", "").strip()
        try:
            cap_mb = int(float(cap_raw)) if cap_raw else 0
        except ValueError:
            cap_mb = 0
        self.vram_cap_mb = cap_mb if cap_mb > 0 else 0
        if self.vram_cap_mb > 0 and raw_vram_mb > 0:
            self.vram_mb = max(512, min(avail_vram_mb, self.vram_cap_mb))
            frac = min(1.0, max(0.05, min(raw_vram_mb, self.vram_cap_mb) / float(raw_vram_mb)))
            if self.device.type == "cuda":
                try:
                    if self.device.index is not None:
                        torch.cuda.set_per_process_memory_fraction(frac, self.device.index)
                    else:
                        for i in range(torch.cuda.device_count()):
                            torch.cuda.set_per_process_memory_fraction(frac, i)
                except Exception:
                    pass
            elif self.device.type == "mps":
                try:
                    if hasattr(torch, "mps") and hasattr(torch.mps, "set_per_process_memory_fraction"):
                        torch.mps.set_per_process_memory_fraction(frac)
                except Exception:
                    pass
        else:
            self.vram_mb = avail_vram_mb
        self.measured_gbps = _measure_torch_bandwidth_gbps(self.device, self.bandwidth_gbps)
        self.model: Optional[UniversalPartialTorchModule] = None
        self.config: Optional[Any] = None
        self.dtype = torch.bfloat16
        self.max_seq_len = 4096
        self.use_static_cache = True
        self.sessions: Dict[str, _TorchSession] = {}
        self._prefix_cache_cap = (
            0
            if os.environ.get("USWARM_PREFIX_CACHE", "1").strip().lower() in ("0", "false", "no", "off")
            else max(0, int(os.environ.get("USWARM_PREFIX_CACHE_ENTRIES", "16")))
        )
        self._prefix_cache: collections.OrderedDict[str, Tuple[int, str, Any]] = collections.OrderedDict()
        self._kv_slab_pool: List[StaticStageKVCache] = []
        self._kv_slab_pool_cap = 8
        kv_env = os.environ.get("USWARM_TORCH_KV_BITS", "0").strip().lower()
        self.kv_bits = 8 if kv_env in ("8", "fp8", "int8") else 0
        self.kv_mode = ("fp8" if (self.kv_bits == 8 and hasattr(torch, "float8_e4m3fn") and _cuda_supports_fp8(self.device)) else ("int8" if self.kv_bits == 8 else "bf16"))
        # 16-slot persistent batched GPU KV pool: zero torch.cat allocations & zero thrashing up to D=16!
        self._batch_pools: Dict[Tuple[str, ...], Tuple[List[torch.Tensor], List[torch.Tensor], List[int]]] = {}
        self._hybrid_batch_pools: Dict[Tuple[str, ...], Tuple[Any, List[int]]] = {}
        self._zero_scalar: Optional[torch.Tensor] = None
        self._ninf_scalar: Optional[torch.Tensor] = None
        self.start_layer = 0
        self.end_layer = 0
        self.num_layers = 0
        self.hidden_size = 0
        self.loaded_bytes = 0
        self.quantize_bits = 0
        self.quant_backend = "none"
        self.triton_int4_linears = 0
        self.hybrid_mlp_graphs = 0
        self.tp_size = 1
        self.tp_backend = "none"
        self.mtp_config: Optional[dict[str, Any]] = None
        self.eagle3_tap_layers: List[int] = []
        self._local_tap_indices: List[Tuple[int, int]] = []
        self.eagle3_head: Optional[Eagle3DraftHead] = None
        self.mtp_head: Optional[NativeMTPDraftHead] = None
        cg_env = os.environ.get("USWARM_CUDA_GRAPHS", "1").strip().lower()
        use_cg = (
            self.device.type == "cuda"
            and cg_env not in ("0", "false", "no", "off")
            and (cg_env == "force" or _rocm_supports_hip_graphs(self.device))
        )
        self._cuda_graphs: Optional[CUDAGraphAccelerator] = CUDAGraphAccelerator(self, pool_cap=16) if use_cg else None

    def _moe_offload_stats(self) -> Optional[dict[str, Any]]:
        if self.model is None:
            return None
        mods = [m for m in self.model.modules() if isinstance(m, _OffloadedFusedExperts)]
        if not mods:
            return None
        hits = sum(m.hits for m in mods)
        misses = sum(m.misses for m in mods)
        total_lookups = hits + misses
        return {
            "layers": len(mods),
            "mode": mods[0].mode,
            "gpu_slots_per_layer": mods[0].cache_slots,
            "experts_per_layer": mods[0].num_experts,
            "gpu_mb": round(sum(m.gpu_bytes() for m in mods) / (1024 * 1024), 1),
            "ram_mb": round(sum(m.ram_bytes() for m in mods) / (1024 * 1024), 1),
            "hits": hits,
            "misses": misses,
            "hit_rate": round(hits / total_lookups, 3) if total_lookups > 0 else 0.0,
        }

    def info(self) -> dict[str, Any]:
        if self.model is None and self.device.type == "cuda":
            free_vram_mb, _ = _cuda_free_and_total_mb(self.device)
            if free_vram_mb > 0:
                self.vram_mb = min(free_vram_mb, self.vram_cap_mb) if self.vram_cap_mb > 0 else free_vram_mb
        ram_offload_on = os.environ.get("USWARM_RAM_OFFLOAD", "1").strip().lower() not in ("0", "false", "no", "off")
        avail_ram_mb = int(_available_host_ram_bytes() // (1024 * 1024)) if ram_offload_on else 0
        return {
            "backend": "torch",
            "device": self.device_label,
            "vram_mb": self.vram_mb,
            "vram_cap_mb": self.vram_cap_mb,
            "ram_mb": avail_ram_mb,
            "ram_offload": ram_offload_on,
            "moe_offload": self._moe_offload_stats(),
            "bandwidth_gbps": self.bandwidth_gbps,
            "measured_gbps": self.measured_gbps,
            "supports_batch": True,
            "supports_tree_spec": True,
            "supports_prefix_cache": self._prefix_cache_cap > 0,
            "prefix_cache_entries": len(self._prefix_cache),
            "prefix_cache_exact_only": (not self.use_static_cache) or bool(self.model is not None and self.model.has_linear_attention),
            "supports_tp": self.device.type == "cuda" and torch.cuda.device_count() > 1,
            "gpu_count": torch.cuda.device_count() if self.device.type == "cuda" else 1,
            "supports_fp8": _cuda_supports_fp8(self.device),
            "cuda_graphs": bool(self._cuda_graphs is not None and self._cuda_graphs.eligible),
            "hybrid_mlp_graphs": self.hybrid_mlp_graphs,
            "triton_int4_linears": self.triton_int4_linears,
            "causal_conv1d_triton": causal_conv1d_triton_stats(),
            "gated_delta_rule_triton": gated_delta_rule_triton_stats(),
            "fast_paths": getattr(self, "fast_paths", {}),
            "tp_size": self.tp_size,
            "tp_backend": self.tp_backend,
            "quantized_bits": self.quantize_bits,
            "quant_backend": self.quant_backend,
            "kv_bits": self.kv_bits,
            "kv_mode": self.kv_mode,
            "kv_slab_pool": len(self._kv_slab_pool),
            "mtp": self.mtp_config,
            "mtp_head": self.mtp_head.info() if self.mtp_head is not None else None,
            "eagle3": self.eagle3_head.info() if self.eagle3_head is not None else None,
            "eagle3_tap_layers": list(self.eagle3_tap_layers),
            "wire_dtypes": ["bf16", "int8", "int4", "mxfp8", "fp16"],
            "loaded": self.model is not None,
            "start_layer": self.start_layer,
            "end_layer": self.end_layer,
            "num_layers": self.num_layers,
            "hidden_size": self.model.wire_hidden_size if self.model is not None else self.hidden_size,
            "needs_ple_ids": bool(self.model.needs_ple_ids) if self.model is not None else False,
            "active_mb": round(self.loaded_bytes / (1024 * 1024), 2),
        }

    def open(
        self,
        model_dir: str,
        start_layer: int,
        end_layer: int,
        max_seq_len: int = 4096,
        quantize_bits: int = 0,
        tp_size: int = 1,
        eagle3_dir: Optional[str] = None,
        eagle3_repo: Optional[str] = None,
        eagle3_tap_layers: Optional[List[int]] = None,
    ) -> dict[str, Any]:
        model_path = Path(model_dir)
        config = _load_hf_config_safe(model_path)
        config._attn_implementation = "sdpa"
        dtype = resolve_dtype(config, self.device, "auto")
        if start_layer < 0 or end_layer > config.num_hidden_layers or start_layer >= end_layer:
            raise ValueError(f"Invalid layer range [{start_layer}, {end_layer}) for {config.num_hidden_layers} layers")

        # When launched under `torchrun` (`WORLD_SIZE > 1`), auto-enable TP across ranks unless disabled.
        world_env = int(os.environ.get("WORLD_SIZE", "1") or "1")
        req_tp = int(tp_size) if int(tp_size) > 1 else (world_env if world_env > 1 else 1)
        load_tp_rank = 0
        load_tp_size = 1
        load_tp_group: Any = None
        if req_tp > 1 and self.device.type == "cuda":
            dist = getattr(torch, "distributed", None)
            if dist is not None and dist.is_available():
                try:
                    if not dist.is_initialized() and world_env >= req_tp:
                        backend = "nccl" if dist.is_nccl_available() else "gloo"
                        dist.init_process_group(backend=backend)
                    if dist.is_initialized() and int(dist.get_world_size()) >= req_tp:
                        load_tp_size = min(req_tp, int(dist.get_world_size()))
                        load_tp_rank = int(dist.get_rank()) % load_tp_size
                except Exception:
                    load_tp_size = 1
                    load_tp_rank = 0

        layer_devices = _resolve_stage_layer_devices(self.device, end_layer - start_layer)
        if self.device.type == "cuda":
            _check_cuda_headroom_before_load(layer_devices)
        mod = UniversalPartialTorchModule(config, start_layer, end_layer, layer_devices[0])
        patch_transformers_causal_conv1d()
        patch_transformers_gated_delta_rule()
        loaded_bytes = mod.load_partial_weights(
            model_path,
            layer_devices[0],
            dtype,
            layer_devices=layer_devices,
            quantize_bits=int(quantize_bits),
            tp_rank=load_tp_rank,
            tp_size=load_tp_size,
            tp_group=load_tp_group,
        )
        quant_backend = mod.prequantized_backend
        applied_bits = mod.prequantized_bits
        applied_tp_size, applied_tp_backend = (1, "none")
        if req_tp > 1 and quant_backend in ("none", "checkpoint-fp8-block", "checkpoint-fp8-to-int4"):
            applied_tp_size, applied_tp_backend = _apply_torch_tensor_parallel(mod, config, req_tp, self.device)
            if applied_tp_size > 1 and load_tp_size == 1:
                loaded_bytes = max(1, loaded_bytes // applied_tp_size)
        if quant_backend == "none" and quantize_bits in (4, 8):
            quant_backend, applied_bits = _quantize_stage_module(mod, int(quantize_bits), self.device)
            if applied_bits == 4:
                loaded_bytes = int(loaded_bytes * 0.28)
            elif applied_bits == 8:
                loaded_bytes = int(loaded_bytes * 0.52)
        elif (
            quant_backend in ("checkpoint-fp8-to-int4", "checkpoint-compressed-int4", "checkpoint-fp8-block")
            and quantize_bits in (4, 8)
            and self.device.type == "cuda"
            and os.environ.get("USWARM_QUANTIZE_MOE_DENSE", "0").strip().lower() in ("1", "true", "yes")
        ):
            # Optional opt-in quantization of remaining dense projections on prequantized MoE checkpoints
            # (disabled by default: MoE checkpoints intentionally keep tiny attention/SSM linears in BF16
            # for cuBLAS speed and high MTP/EAGLE-3 speculative acceptance).
            n_dense, saved_b = _quantize_remaining_dense_linear(mod, int(quantize_bits), self.device)
            if saved_b > 0:
                loaded_bytes = max(0, loaded_bytes - saved_b)
        self.triton_int4_linears = sum(1 for m in mod.modules() if isinstance(m, _TritonInt4Linear))
        mod.eval()
        self.layer_devices: List[torch.device] = mod.layer_devices
        self.tail_device: torch.device = mod.tail_device

        # DeepSeek-V2/V3 MLA and Qwen4 indexed/QSA attention use HF's DynamicCache(config=stage_config).
        # Hybrid Qwen GatedDeltaNet models (without indexed/QSA attention) use StaticStageKVCache with
        # preallocated DeltaNet conv_state/recurrent_state buffers -> full-stage CUDA/HIP Graph capture!
        model_type = getattr(config, "model_type", "")
        linear_specs = _extract_linear_specs(mod) if mod.has_linear_attention else {}
        all_linear_supported = (not mod.has_linear_attention) or all(
            (i in linear_specs) for i, lt in enumerate(mod.layer_types) if lt == "linear_attention"
        )
        self.use_static_cache = (
            not bool(getattr(config, "kv_lora_rank", None))
            and not mod.has_indexed_attention
            and all_linear_supported
            and model_type not in ("deepseek_v2", "deepseek_v3")
        )
        self._linear_specs: Dict[int, Tuple[int, int, int, int, int]] = linear_specs
        self.model = mod
        self.config = config
        self.dtype = dtype
        self.max_seq_len = min(int(max_seq_len), int(getattr(config, "max_position_embeddings", 4096)))
        # Pre-allocate position index buffer and mask scalars on device so decode steps allocate zero tiny tensors!
        self._pos_table = torch.arange(0, self.max_seq_len, device=self.device, dtype=torch.long)
        self._zero_scalar = torch.zeros((), dtype=self.dtype, device=self.device)
        self._ninf_scalar = torch.full((), torch.finfo(self.dtype).min, dtype=self.dtype, device=self.device)
        self.sessions.clear()
        self._prefix_cache.clear()
        self._kv_slab_pool.clear()
        self._batch_pools.clear()
        self._hybrid_batch_pools.clear()
        self.start_layer = start_layer
        self.end_layer = end_layer
        self.num_layers = int(config.num_hidden_layers)
        self.hidden_size = mod.wire_hidden_size
        self.loaded_bytes = loaded_bytes
        self.quantize_bits = applied_bits
        self.quant_backend = quant_backend
        self.tp_size = applied_tp_size
        self.tp_backend = applied_tp_backend
        # Automatic in-process multi-GPU TP `lm_head` across all local GPUs (1.67x faster giant vocab on 2x R9700
        # AND speeds up Native MTP draft steps too, while balancing ~500 MB VRAM off the tail GPU!).
        unique_cuda_devs: List[torch.device] = []
        for d in self.layer_devices:
            if d.type == "cuda" and d not in unique_cuda_devs:
                unique_cuda_devs.append(d)
        is_tied = bool(
            getattr(config, "tie_word_embeddings", False)
            and mod.embed_tokens is not None
            and mod.lm_head is not None
            and getattr(mod.lm_head, "weight", None) is getattr(mod.embed_tokens, "weight", None)
        )
        if (
            mod.is_last
            and not is_tied
            and isinstance(mod.lm_head, nn.Linear)
            and mod.lm_head.out_features >= 32768
            and os.environ.get("USWARM_TP_LM_HEAD", "1").strip().lower() not in ("0", "false", "no", "off")
        ):
            if self.tp_size > 1:
                try:
                    mod.lm_head = _DistributedParallelLmHead(
                        mod.lm_head,
                        rank=int(getattr(mod, "_tp_rank", 0)),
                        world_size=self.tp_size,
                        group=getattr(mod, "_tp_group", None),
                    )
                except Exception:
                    pass
            elif len(unique_cuda_devs) >= 2:
                try:
                    mod.lm_head = _ParallelLmHead(mod.lm_head, unique_cuda_devs, self.tail_device)
                except Exception:
                    pass
        self.mtp_config = detect_native_mtp_config(model_dir)
        self.eagle3_head = None
        self.mtp_head = None
        self.eagle3_tap_layers = [int(i) for i in eagle3_tap_layers] if eagle3_tap_layers else []
        # Try loading a verified DFlash2 / DFlash / EAGLE-3 speculative draft head first when requested
        # or auto-discovered (DFlash2 proposes 7 tokens in parallel for ~4.3-5.8 accepted tokens/step,
        # outperforming single-layer Native MTP on high-RTT WAN links!). Falls back to Native MTP below.
        resolved_eagle_dir = eagle3_dir
        if mod.is_last and not resolved_eagle_dir and eagle3_repo:
            try:
                if str(eagle3_repo).strip().lower() == "auto":
                    found = discover_eagle3_repo(model_dir)
                    if found is not None:
                        resolved_eagle_dir = download_eagle3_repo(found["repo_id"])
                else:
                    resolved_eagle_dir = download_eagle3_repo(str(eagle3_repo).strip())
            except Exception:
                resolved_eagle_dir = None
        if mod.is_last and resolved_eagle_dir:
            try:
                shared_emb = mod.embed_tokens.weight if mod.embed_tokens is not None else None
                if shared_emb is None:
                    # On multi-stage Stage N-1, load embed_tokens.weight directly from model shards (or tied lm_head).
                    mpath = Path(model_dir)
                    idx_file = mpath / "model.safetensors.index.json"
                    tmap: Dict[str, Path] = {}
                    if idx_file.exists():
                        wmap = json.loads(idx_file.read_text(encoding="utf-8")).get("weight_map") or {}
                        tmap = {k: mpath / v for k, v in wmap.items()}
                    else:
                        for sf in sorted(mpath.glob("*.safetensors")):
                            with safe_open(str(sf), framework="pt", device="cpu") as f:
                                for k in f.keys():
                                    tmap[k] = sf
                    for cand_e in (
                        "model.language_model.embed_tokens.weight",
                        "model.embed_tokens.weight",
                        "language_model.model.embed_tokens.weight",
                        "embed_tokens.weight",
                    ):
                        if cand_e in tmap and tmap[cand_e].exists():
                            with safe_open(str(tmap[cand_e]), framework="pt", device="cpu") as f:
                                shared_emb = f.get_tensor(cand_e)
                            break
                    if shared_emb is None and getattr(mod, "lm_head", None) is not None and getattr(mod.lm_head, "weight", None) is not None:
                        shared_emb = mod.lm_head.weight
                self.eagle3_head = load_speculative_head(
                    resolved_eagle_dir,
                    device=self.tail_device,
                    dtype=self.dtype,
                    num_target_layers=self.num_layers,
                    max_seq_len=self.max_seq_len,
                    shared_embed_weight=shared_emb,
                    shared_lm_head=mod.lm_head,
                )
                self.eagle3_tap_layers = list(self.eagle3_head.tap_layers)
            except Exception:
                self.eagle3_head = None
        # Auto-load built-in Native MTP head from target checkpoint (DeepSeek-V3/R1, Qwen3.5, Qwen4, GLM-4.5+)
        # with ZERO extra download whenever no DFlash2 / EAGLE-3 head is loaded!
        if mod.is_last and self.eagle3_head is None and self.mtp_config is not None:
            try:
                self.mtp_head = NativeMTPDraftHead.try_load(
                    model_dir,
                    mod,
                    config,
                    self.tail_device,
                    self.dtype,
                    max_seq_len=self.max_seq_len,
                    quantize_bits=int(quantize_bits),
                )
            except Exception:
                self.mtp_head = None
        self._local_tap_indices = [
            (g - start_layer, g) for g in self.eagle3_tap_layers if start_layer <= g < end_layer
        ]
        if self.mtp_head is not None and mod.layers:
            last_pair = (len(mod.layers) - 1, end_layer - 1)
            if last_pair not in self._local_tap_indices:
                self._local_tap_indices.append(last_pair)
        self.fast_paths: dict[str, int] = patch_stage_fast_paths(mod)
        if self.mtp_head is not None:
            mtp_fp = patch_stage_fast_paths(self.mtp_head)
            for k_fp, v_fp in mtp_fp.items():
                self.fast_paths[f"mtp_{k_fp}"] = v_fp
        self.hybrid_mlp_graphs = 0
        if self._cuda_graphs is not None:
            self._cuda_graphs.on_open()
        if (self._cuda_graphs is None or not self._cuda_graphs.eligible) and self.device.type == "cuda":
            self.hybrid_mlp_graphs = _attach_hybrid_mlp_cuda_graphs(mod, self.device, include_ffn=True)
            if (
                self.mtp_head is not None
                and hasattr(self.mtp_head, "mtp_layer")
                and os.environ.get("USWARM_HYBRID_MLP_GRAPHS", "1").strip().lower() not in ("0", "false", "no", "off")
                and _rocm_supports_hip_graphs(self.tail_device)
            ):
                mtp_mlp = getattr(self.mtp_head.mtp_layer, "mlp", None)
                if mtp_mlp is not None and not isinstance(mtp_mlp, _CUDAGraphBlockWrapper) and self.tail_device.type == "cuda":
                    self.mtp_head.mtp_layer.mlp = _CUDAGraphBlockWrapper(mtp_mlp, self.tail_device)
                    self.hybrid_mlp_graphs += 1
        self._warmup_after_open()
        return self.info()

    @torch.inference_mode()
    def _warmup_after_open(self) -> None:
        """Run a tiny 3-step 1-token dummy forward during OP_OPEN so Triton JIT & HIP/CUDA graphs
        capture at model load time instead of stalling the user's first chat message (~2.9s -> ~0.2s).
        """
        if self.device.type != "cuda" or self.model is None:
            return
        if os.environ.get("USWARM_OP_OPEN_WARMUP", "1").strip().lower() in ("0", "false", "no", "off"):
            return
        sid = "__uswarm_warmup__"
        try:
            is_first = bool(self.model.is_first)
            is_last = bool(self.model.is_last)
            dummy_payload = b"" if is_first else bytes(self.hidden_size * 2)
            for _ in range(3):
                meta: dict[str, Any] = {
                    "session_id": sid,
                    "sample": is_last,
                    "temperature": 0.0,
                    "wire_dtype": "bf16",
                    "seq_len": 1,
                }
                if is_first:
                    meta["token_ids"] = [1]
                if is_last and self.mtp_head is not None:
                    meta["eagle3_k"] = 1
                self.forward(meta, dummy_payload)
            torch.cuda.synchronize(self.device)
        except Exception:
            pass
        finally:
            try:
                self.close(sid)
            except Exception:
                pass

    @staticmethod
    def _split_payload_and_taps(meta: dict[str, Any], payload: bytes) -> Tuple[bytes, bytes, List[dict[str, Any]]]:
        main_len = meta.get("main_bytes")
        if main_len is not None and payload:
            m = int(main_len)
            return payload[:m], payload[m:], list(meta.get("aux_taps") or [])
        return payload, b"", []

    def _pack_non_last_taps(
        self,
        main_bytes: bytes,
        up_tap_bytes: bytes,
        up_tap_entries: List[dict[str, Any]],
        captured_taps: Dict[int, torch.Tensor],
    ) -> Tuple[bytes, dict[str, Any]]:
        if not up_tap_entries and not captured_taps:
            return main_bytes, {}
        parts = [main_bytes]
        entries: List[dict[str, Any]] = []
        cursor = 0
        if up_tap_bytes and up_tap_entries:
            parts.append(up_tap_bytes)
            for e in up_tap_entries:
                entries.append(dict(e))
            cursor = len(up_tap_bytes)
        for g_idx, tensor in captured_taps.items():
            # Reduce multi-stream mHC hidden states (`[B, T, hc_count * H]`) to `[B, T, H]` for draft heads.
            t_enc = tensor
            if self.hidden_size > 0 and t_enc.shape[-1] > self.hidden_size and t_enc.shape[-1] % self.hidden_size == 0:
                t_enc = t_enc.unflatten(-1, (t_enc.shape[-1] // self.hidden_size, self.hidden_size)).mean(dim=-2)
            # Piggyback tapped hidden states in compact GPU INT8 (~5 KB/tok/tap)
            t_bytes = _encode_hidden_torch(t_enc, "int8")
            parts.append(t_bytes)
            entries.append({"layer": int(g_idx), "offset": cursor, "length": len(t_bytes), "wire_dtype": "int8"})
            cursor += len(t_bytes)
        return b"".join(parts), {"main_bytes": len(main_bytes), "aux_taps": entries}

    @torch.inference_mode()
    def _maybe_run_eagle3(
        self,
        session_id: str,
        meta: dict[str, Any],
        base_pos: int,
        seq_len: int,
        emitted_tokens: List[int],
        up_tap_bytes: bytes,
        up_tap_entries: List[dict[str, Any]],
        captured_taps: Dict[int, torch.Tensor],
        accepted_indices: Optional[List[int]] = None,
    ) -> Optional[dict[str, Any]]:
        if self.eagle3_head is None and self.mtp_head is None:
            return None
        tree_cfg = meta.get("eagle3_tree")
        eagle_k = int(meta.get("eagle3_k") or 0)
        lookahead_k = max(0, min(4, int(meta.get("eagle3_lookahead_k") or 0)))
        if not tree_cfg and eagle_k <= 0:
            return None
        if not emitted_tokens:
            return None
        if base_pos == 0 and meta.get("eagle3_prompt_tail") is not None:
            shifted = [int(x) for x in meta["eagle3_prompt_tail"]] + [int(emitted_tokens[0])]
        else:
            shifted = [int(x) for x in emitted_tokens]
        eos_raw = meta.get("eos_token_ids")
        eos_set = set(int(x) for x in eos_raw) if eos_raw else None

        def _slice_hidden(t: torch.Tensor) -> torch.Tensor:
            if accepted_indices is not None:
                idx = [int(i) for i in accepted_indices if 0 <= int(i) < t.shape[1]]
                if not idx:
                    return t[:, :0, :]
                return t.index_select(1, torch.tensor(idx, device=t.device, dtype=torch.long))
            return t[:, : len(shifted), :]

        if self.mtp_head is not None:
            h_last = captured_taps.get(self.end_layer - 1)
            if h_last is None:
                return None
            h_in = _slice_hidden(h_last)
            if isinstance(tree_cfg, dict):
                tr = self.mtp_head.ingest_and_draft_tree(
                    session_id,
                    h_in,
                    shifted,
                    width=int(tree_cfg.get("width", 3)),
                    depth=int(tree_cfg.get("depth", 5)),
                    max_nodes=int(tree_cfg.get("max_nodes", 16)),
                    eos_token_ids=eos_set,
                )
                if tr is not None:
                    return {
                        "next_tree_tokens": tr["tokens"],
                        "next_tree_parents": tr["parents"],
                        "next_draft_ids": tr["top_chain"],
                        "next_tree_prob": tr["top_prob"],
                    }
                return None
            total_k = eagle_k + lookahead_k
            adaptive = bool(meta.get("eagle3_adaptive", os.environ.get("USWARM_ADAPTIVE_DRAFT", "1").strip().lower() not in ("0", "false", "no", "off")))
            min_p = float(meta.get("eagle3_min_prob", 0.25)) if adaptive else 0.0
            max_k_ext = (min(10, int(meta.get("eagle3_max_k", eagle_k + 4))) + lookahead_k) if adaptive else total_k
            drafts = self.mtp_head.ingest_and_draft(
                session_id,
                h_in,
                shifted,
                k=total_k,
                eos_token_ids=eos_set,
                min_prob=min_p,
                max_k=max_k_ext,
            )
            if not drafts:
                return None
            if lookahead_k > 0 and len(drafts) > eagle_k:
                split_at = max(eagle_k, len(drafts) - lookahead_k)
                out_d: dict[str, Any] = {"next_draft_ids": drafts[:split_at], "next_lookahead_ids": drafts[split_at:]}
            else:
                out_d = {"next_draft_ids": drafts}
            return out_d

        assert self.eagle3_head is not None
        taps: Dict[int, torch.Tensor] = {}
        for e in up_tap_entries:
            g_idx = int(e["layer"])
            off = int(e["offset"])
            ln = int(e["length"])
            wd = str(e.get("wire_dtype", "int8"))
            taps[g_idx] = _decode_hidden_torch(
                up_tap_bytes[off : off + ln], (1, seq_len, self.hidden_size), wd, self.tail_device, self.dtype
            )
        for g_idx, tensor in captured_taps.items():
            t_loc = tensor.to(device=self.tail_device, dtype=self.dtype)
            if self.hidden_size > 0 and t_loc.shape[-1] > self.hidden_size and t_loc.shape[-1] % self.hidden_size == 0:
                t_loc = t_loc.unflatten(-1, (t_loc.shape[-1] // self.hidden_size, self.hidden_size)).mean(dim=-2)
            taps[int(g_idx)] = t_loc
        need = self.eagle3_head.tap_layers
        if not all(g in taps for g in need):
            return None
        aux_3h = _slice_hidden(torch.cat([taps[g] for g in need], dim=-1))  # [1, L_acc, 3*H]
        if isinstance(tree_cfg, dict):
            tr = self.eagle3_head.ingest_and_draft_tree(
                session_id,
                aux_3h,
                shifted,
                width=int(tree_cfg.get("width", 3)),
                depth=int(tree_cfg.get("depth", 5)),
                max_nodes=int(tree_cfg.get("max_nodes", 16)),
                eos_token_ids=eos_set,
            )
            if tr is not None:
                return {
                    "next_tree_tokens": tr["tokens"],
                    "next_tree_parents": tr["parents"],
                    "next_draft_ids": tr["top_chain"],
                    "next_tree_prob": tr["top_prob"],
                }
            return None
        total_k = eagle_k + lookahead_k
        adaptive = bool(meta.get("eagle3_adaptive", os.environ.get("USWARM_ADAPTIVE_DRAFT", "1").strip().lower() not in ("0", "false", "no", "off")))
        min_p = float(meta.get("eagle3_min_prob", 0.25)) if adaptive else 0.0
        max_k_ext = (min(10, int(meta.get("eagle3_max_k", eagle_k + 4))) + lookahead_k) if adaptive else total_k
        drafts = self.eagle3_head.ingest_and_draft(
            session_id,
            aux_3h,
            shifted,
            k=total_k,
            eos_token_ids=eos_set,
            min_prob=min_p,
            max_k=max_k_ext,
        )
        if not drafts:
            return None
        if lookahead_k > 0 and len(drafts) > eagle_k:
            split_at = max(eagle_k, len(drafts) - lookahead_k)
            out_e: dict[str, Any] = {"next_draft_ids": drafts[:split_at], "next_lookahead_ids": drafts[split_at:]}
        else:
            out_e = {"next_draft_ids": drafts}
        return out_e

    def _attach_eagle3_draft(
        self,
        rep_meta: dict[str, Any],
        session_id: str,
        meta: dict[str, Any],
        base_pos: int,
        seq_len: int,
        emitted_tokens: List[int],
        up_tap_bytes: bytes,
        up_tap_entries: List[dict[str, Any]],
        captured_taps: Dict[int, torch.Tensor],
        accepted_indices: Optional[List[int]] = None,
    ) -> None:
        draft_meta = self._maybe_run_eagle3(
            session_id,
            meta,
            base_pos,
            seq_len,
            emitted_tokens,
            up_tap_bytes,
            up_tap_entries,
            captured_taps,
            accepted_indices=accepted_indices,
        )
        if draft_meta:
            rep_meta.update(draft_meta)

    @torch.inference_mode()
    def _flush_pool_key(self, batch_key: Tuple[str, ...]) -> None:
        entry = self._batch_pools.pop(batch_key, None)
        if entry is None:
            return
        bk, bv, positions = entry
        for b_i, sid in enumerate(batch_key):
            sess = self.sessions.get(sid)
            if sess is not None and isinstance(sess.cache, StaticStageKVCache):
                pos = positions[b_i]
                for l_idx in range(len(bk)):
                    sess.cache.k_cache[l_idx][0, :, :pos, :] = bk[l_idx][b_i, :, :pos, :]
                    sess.cache.v_cache[l_idx][0, :, :pos, :] = bv[l_idx][b_i, :, :pos, :]
                sess.seq_len = pos
                sess.cache.seq_len = pos

    def _flush_session_pools(self, session_id: str) -> None:
        for key in list(self._batch_pools.keys()):
            if session_id in key:
                self._flush_pool_key(key)
        for key in list(self._hybrid_batch_pools.keys()):
            if session_id in key:
                self._flush_hybrid_pool_key(key)

    @torch.inference_mode()
    def _flush_hybrid_pool_key(self, batch_key: Tuple[str, ...]) -> None:
        entry = self._hybrid_batch_pools.pop(batch_key, None)
        if entry is None:
            return
        bcache, positions = entry
        for b_i, sid in enumerate(batch_key):
            sess = self.sessions.get(sid)
            if sess is None or isinstance(sess.cache, StaticStageKVCache):
                continue
            for l_idx, bl in enumerate(getattr(bcache, "layers", [])):
                sl = sess.cache.layers[l_idx]
                if hasattr(bl, "keys") and bl.keys is not None:
                    sl.keys = bl.keys[b_i : b_i + 1].contiguous()
                    sl.values = bl.values[b_i : b_i + 1].contiguous()
                    sl.is_initialized = bl.is_initialized
                    if hasattr(bl, "compressed_states"):
                        sl.compressed_states = {k: v[b_i : b_i + 1].contiguous() for k, v in bl.compressed_states.items()}
                    if hasattr(bl, "compression_tails"):
                        sl.compression_tails = {k: v[b_i : b_i + 1].contiguous() for k, v in bl.compression_tails.items()}
                elif hasattr(bl, "conv_states"):
                    sl.conv_states = {k: (v[b_i : b_i + 1].contiguous() if isinstance(v, torch.Tensor) else v) for k, v in bl.conv_states.items()}
                    sl.recurrent_states = {k: (v[b_i : b_i + 1].contiguous() if isinstance(v, torch.Tensor) else v) for k, v in bl.recurrent_states.items()}
                    sl.is_conv_states_initialized = list(bl.is_conv_states_initialized)
                    sl.is_recurrent_states_initialized = list(bl.is_recurrent_states_initialized)
                    sl.has_previous_state = bl.has_previous_state
                    if hasattr(bl, "cumulative_length_linear") and isinstance(bl.cumulative_length_linear, torch.Tensor):
                        sl.cumulative_length_linear = bl.cumulative_length_linear.clone()
            sess.seq_len = positions[b_i]

    def _try_stack_hybrid_cache(self, sessions: List[_TorchSession]) -> Optional[Any]:
        if not sessions or any(isinstance(s.cache, StaticStageKVCache) for s in sessions):
            return None
        if len({s.seq_len for s in sessions}) != 1 or sessions[0].seq_len <= 0:
            return None
        assert self.model is not None
        try:
            bcache = DynamicCache(config=self.model.stage_config)
            for l_idx, bl in enumerate(bcache.layers):
                src_layers = [s.cache.layers[l_idx] for s in sessions]
                if hasattr(bl, "keys"):
                    if all(sl.keys is not None for sl in src_layers):
                        bl.keys = torch.cat([sl.keys for sl in src_layers], dim=0).contiguous()
                        bl.values = torch.cat([sl.values for sl in src_layers], dim=0).contiguous()
                        bl.is_initialized = True
                        if hasattr(bl, "compressed_states"):
                            bl.compressed_states = {
                                k: torch.cat([sl.compressed_states[k] for sl in src_layers], dim=0).contiguous()
                                for k in src_layers[0].compressed_states
                            }
                        if hasattr(bl, "compression_tails"):
                            bl.compression_tails = {
                                k: torch.cat([sl.compression_tails[k] for sl in src_layers], dim=0).contiguous()
                                for k in src_layers[0].compression_tails
                            }
                elif hasattr(bl, "conv_states"):
                    bl.is_conv_states_initialized = list(src_layers[0].is_conv_states_initialized)
                    bl.is_recurrent_states_initialized = list(src_layers[0].is_recurrent_states_initialized)
                    bl.has_previous_state = src_layers[0].has_previous_state
                    bl.conv_kernel_size = list(src_layers[0].conv_kernel_size)
                    bl.conv_states = {
                        k: (torch.cat([sl.conv_states[k] for sl in src_layers], dim=0).contiguous() if isinstance(v, torch.Tensor) else v)
                        for k, v in src_layers[0].conv_states.items()
                    }
                    bl.recurrent_states = {
                        k: (torch.cat([sl.recurrent_states[k] for sl in src_layers], dim=0).contiguous() if isinstance(v, torch.Tensor) else v)
                        for k, v in src_layers[0].recurrent_states.items()
                    }
                    if hasattr(bl, "cumulative_length_linear") and isinstance(src_layers[0].cumulative_length_linear, torch.Tensor):
                        bl.cumulative_length_linear = src_layers[0].cumulative_length_linear.clone()
                else:
                    return None
            return bcache
        except Exception:
            return None

    def _get_session(self, session_id: str) -> _TorchSession:
        self._flush_session_pools(session_id)
        sess = self.sessions.get(session_id)
        if sess is None:
            assert self.config is not None and self.model is not None
            if self.use_static_cache:
                if self._kv_slab_pool:
                    cache = self._kv_slab_pool.pop()
                    cache.reset()
                else:
                    head_dim = getattr(self.config, "head_dim", None) or (self.config.hidden_size // self.config.num_attention_heads)
                    num_kv_heads = getattr(self.config, "num_key_value_heads", self.config.num_attention_heads)
                    if self.tp_size > 1 and num_kv_heads % self.tp_size == 0:
                        num_kv_heads = num_kv_heads // self.tp_size
                    cache = StaticStageKVCache(
                        num_layers=self.end_layer - self.start_layer,
                        num_kv_heads=num_kv_heads,
                        max_seq_len=self.max_seq_len,
                        head_dim=head_dim,
                        device=self.device,
                        dtype=self.dtype,
                        layer_devices=getattr(self, "layer_devices", None),
                        kv_bits=self.kv_bits,
                        linear_specs=getattr(self, "_linear_specs", None),
                    )
            else:
                try:
                    cache = DynamicCache(config=self.model.stage_config)
                except TypeError:
                    cache = DynamicCache()
            sess = _TorchSession(cache=cache, seq_len=0)
            self.sessions[session_id] = sess
        return sess

    @torch.inference_mode()
    def truncate(self, session_id: str, new_len: int) -> dict[str, Any]:
        if self.eagle3_head is not None:
            self.eagle3_head.truncate(session_id, new_len)
        if self.mtp_head is not None:
            self.mtp_head.truncate(session_id, new_len)
        if self._cuda_graphs is not None:
            handled = self._cuda_graphs.truncate(session_id, new_len)
            if handled is not None:
                return handled
        self._flush_session_pools(session_id)
        sess = self.sessions.get(session_id)
        if not sess:
            return {"session_id": session_id, "seq_len": 0}
        if isinstance(sess.cache, StaticStageKVCache):
            sess.pre_lookahead = None
            sess.cache.truncate(new_len)
        else:
            if sess.pre_lookahead is not None:
                snap_len, snap_cache = sess.pre_lookahead
                sess.pre_lookahead = None
                if new_len <= snap_len:
                    sess.cache = snap_cache
                    sess.seq_len = snap_len
            sess.cache = _crop_dynamic_cache(sess.cache, sess.seq_len, new_len)
        sess.seq_len = new_len
        return {"session_id": session_id, "seq_len": sess.seq_len}

    def compact_tree(self, session_id: str, base_len: int, keep_indices: List[int]) -> dict[str, Any]:
        """Compact KV cache after a multi-branch tree verification, retaining only `keep_indices`."""
        if self._cuda_graphs is not None:
            self._cuda_graphs.flush_for_sessions([session_id])
        self._flush_session_pools(session_id)
        sess = self.sessions.get(session_id)
        if not sess:
            return {"session_id": session_id, "seq_len": 0}
        new_len = base_len + len(keep_indices)
        if keep_indices == list(range(len(keep_indices))):
            return self.truncate(session_id, new_len)
        if isinstance(sess.cache, StaticStageKVCache):
            src = torch.tensor([base_len + i for i in keep_indices], device=self.device, dtype=torch.long)
            for l_idx in range(len(sess.cache.k_cache)):
                kc = sess.cache.k_cache[l_idx]
                vc = sess.cache.v_cache[l_idx]
                if kc is None or vc is None:
                    continue
                l_src = _move_to_device(src, kc.device)
                if sess.cache.kv_bits == 8:
                    kc.view(torch.uint8)[:, :, base_len:new_len, :] = kc.view(torch.uint8).index_select(2, l_src)
                    vc.view(torch.uint8)[:, :, base_len:new_len, :] = vc.view(torch.uint8).index_select(2, l_src)
                else:
                    kc[:, :, base_len:new_len, :] = kc.index_select(2, l_src)
                    vc[:, :, base_len:new_len, :] = vc.index_select(2, l_src)
                if sess.cache.k_scale is not None and sess.cache.v_scale is not None:
                    ks = sess.cache.k_scale[l_idx]
                    vs = sess.cache.v_scale[l_idx]
                    if ks is not None and vs is not None:
                        ks[:, :, base_len:new_len, :] = ks.index_select(2, l_src)
                        vs[:, :, base_len:new_len, :] = vs.index_select(2, l_src)
            sess.cache.seq_len = new_len
            sess.seq_len = new_len
            return {"session_id": session_id, "seq_len": new_len}
        return self.truncate(session_id, new_len)

    @torch.inference_mode()
    def save_prefix(self, session_id: str, prefix_id: str) -> bool:
        if self._prefix_cache_cap <= 0 or not prefix_id:
            return False
        if self._cuda_graphs is not None:
            self._cuda_graphs.flush_for_sessions([session_id])
        self._flush_session_pools(session_id)
        sess = self.sessions.get(session_id)
        if sess is None or sess.seq_len <= 0:
            return False
        if isinstance(sess.cache, StaticStageKVCache):
            snap = sess.cache.snapshot_prefix(int(sess.seq_len))
            kind = "static"
        else:
            # Offload dynamic prefix snapshots to CPU RAM so multi-turn caching NEVER causes GPU OOM!
            snap = _clone_dynamic_cache(sess.cache, target_device=torch.device("cpu"))
            kind = "dynamic"
        self._prefix_cache[prefix_id] = (int(sess.seq_len), kind, snap)
        self._prefix_cache.move_to_end(prefix_id)
        while len(self._prefix_cache) > self._prefix_cache_cap:
            self._prefix_cache.popitem(last=False)
        return True

    @torch.inference_mode()
    def restore_prefix(self, session_id: str, prefix_id: str, prefix_len: Optional[int] = None) -> bool:
        if self._prefix_cache_cap <= 0 or not prefix_id:
            return False
        entry = self._prefix_cache.get(prefix_id)
        if entry is None:
            return False
        saved_len, kind, snap = entry
        target_len = saved_len if prefix_len is None else int(prefix_len)
        if target_len <= 0 or target_len > saved_len:
            return False
        if (kind == "dynamic" or (self.model is not None and self.model.has_linear_attention)) and target_len != saved_len:
            return False
        self._prefix_cache.move_to_end(prefix_id)
        if self._cuda_graphs is not None:
            self._cuda_graphs.flush_for_sessions([session_id])
        self._flush_session_pools(session_id)
        sess = self._get_session(session_id)
        if kind == "static" and isinstance(sess.cache, StaticStageKVCache):
            if target_len > sess.cache.max_seq_len:
                return False
            sess.cache.restore_prefix_snap(snap, target_len)
            sess.seq_len = target_len
            sess.pre_lookahead = None
            return True
        if kind == "dynamic" and not isinstance(sess.cache, StaticStageKVCache):
            sess.cache = _clone_dynamic_cache(snap, target_device=self.device)
            sess.seq_len = target_len
            sess.pre_lookahead = None
            return True
        return False

    def close(self, session_id: str, save_prefix_id: Optional[str] = None) -> dict[str, Any]:
        if save_prefix_id:
            try:
                self.save_prefix(session_id, str(save_prefix_id))
            except Exception:
                pass
        if self.eagle3_head is not None:
            self.eagle3_head.close(session_id)
        if self.mtp_head is not None:
            self.mtp_head.close(session_id)
        if self._cuda_graphs is not None:
            self._cuda_graphs.close(session_id)
        self._flush_session_pools(session_id)
        closed_sess = self.sessions.pop(session_id, None)
        if (
            closed_sess is not None
            and isinstance(closed_sess.cache, StaticStageKVCache)
            and len(self._kv_slab_pool) < self._kv_slab_pool_cap
        ):
            closed_sess.cache.reset()
            self._kv_slab_pool.append(closed_sess.cache)
        else:
            del closed_sess
            if self.device.type == "cuda":
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
        return {"session_id": session_id, "closed": True}

    @torch.inference_mode()
    def forward(self, meta: dict[str, Any], payload: bytes) -> Tuple[dict[str, Any], bytes]:
        if self.model is None or self.config is None:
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
        if self._cuda_graphs is not None and not meta.get("save_prefix_id") and not prefix_restore and not meta.get("return_top_prob") and meta.get("sample_pos") is None and not float(meta.get("privacy_noise_std") or 0.0):
            if self._cuda_graphs.can_handle_forward(meta):
                try:
                    return self._cuda_graphs.forward(meta, payload)
                except ValueError:
                    raise
                except Exception:
                    self._cuda_graphs.eligible = False
                    self._cuda_graphs.flush_for_sessions([session_id])
            else:
                self._cuda_graphs.flush_for_sessions([session_id])
        sess = self._get_session(session_id)

        # Fast-skip stale double-buffered WAN lookahead frames without touching KV cache!
        if meta.get("lookahead"):
            exp_kv = meta.get("expect_kv_len")
            if sess.last_spec_missed or (exp_kv is not None and int(exp_kv) != sess.seq_len):
                return (
                    {
                        "session_id": session_id,
                        "sampled": bool(self.model.is_last),
                        "skipped_lookahead": True,
                        "tokens": [],
                        "accepted_count": 0,
                        "cache_len": sess.seq_len,
                    },
                    b"",
                )

        compact = meta.get("compact_tree")
        if isinstance(compact, dict):
            self.compact_tree(session_id, int(compact["base_len"]), [int(i) for i in compact["keep_indices"]])

        truncate_to = meta.get("truncate_to")
        if truncate_to is not None:
            self.truncate(session_id, int(truncate_to))

        if meta.get("lookahead") and not isinstance(sess.cache, StaticStageKVCache):
            # Snapshot hybrid DynamicCache before speculative lookahead so rollback across Frame A+B
            # restores Frame A's intact recurrent_states_history without IndexError.
            sess.pre_lookahead = (sess.seq_len, _clone_dynamic_cache(sess.cache))
            sess.cache = _crop_dynamic_cache(sess.cache, sess.seq_len, sess.seq_len)
        elif not meta.get("lookahead"):
            sess.pre_lookahead = None
            if not isinstance(sess.cache, StaticStageKVCache) and any(
                getattr(l, "record_past", False) for l in getattr(sess.cache, "layers", [])
            ):
                sess.cache = _crop_dynamic_cache(sess.cache, sess.seq_len, sess.seq_len)

        base_pos = sess.seq_len
        token_ids_list = meta.get("token_ids")
        ple_input_ids: Optional[torch.Tensor] = (
            torch.tensor([token_ids_list], dtype=torch.long, device=self.device)
            if token_ids_list is not None
            else None
        )
        main_payload, up_tap_bytes, up_tap_entries = self._split_payload_and_taps(meta, payload)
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
            hidden_states = _decode_hidden_torch(main_payload, (1, seq_len, self.hidden_size), in_dtype, self.device, self.dtype)
            base_embeds = hidden_states[..., : int(self.config.hidden_size)] if self.model.hc_count > 1 else hidden_states

        end_pos = base_pos + seq_len
        if isinstance(sess.cache, StaticStageKVCache) and end_pos > sess.cache.max_seq_len:
            raise ValueError(f"Sequence length {end_pos} exceeds max_seq_len {sess.cache.max_seq_len}")
        tree_parents = meta.get("tree_parents")
        cache_position = (
            self._pos_table[base_pos:end_pos]
            if end_pos <= self._pos_table.shape[0]
            else torch.arange(base_pos, end_pos, device=self.device, dtype=torch.long)
        )
        if tree_parents is not None and len(tree_parents) == seq_len:
            depths = tree_depths(tree_parents)
            position_ids_2d = torch.tensor([[base_pos + d for d in depths]], device=self.device, dtype=torch.long)
        else:
            position_ids_2d = cache_position.unsqueeze(0)
        position_ids = position_ids_2d[None, ...].expand(3, 1, seq_len) if self.model.uses_mrope else position_ids_2d
        needs_rollback = bool(meta.get("spec_verify") or meta.get("draft_ids") or meta.get("tree_tokens") or meta.get("lookahead"))
        if isinstance(sess.cache, StaticStageKVCache):
            sess.cache.prepare_step(cache_position, end_pos)
            if sess.cache.has_linear:
                if base_pos > 0 and seq_len > 1 and needs_rollback:
                    sess.cache.activate_past_recording(seq_len)
                else:
                    sess.cache.clear_past_recording()
        elif base_pos > 0 and seq_len > 1 and needs_rollback:
            # Enable speculative rollback recording ONLY on speculative verify / lookahead steps (never multi-turn prefill!).
            _activate_dynamic_cache_past_recording(sess.cache, seq_len)

        # Build causal, tree-attention, sliding-window, linear-attention, and Qwen4 indexed-attention masks.
        sw = getattr(self.config, "sliding_window", None)
        zero = self._zero_scalar if self._zero_scalar is not None else torch.zeros((), dtype=self.dtype, device=self.device)
        ninf = self._ninf_scalar if self._ninf_scalar is not None else torch.full((), torch.finfo(self.dtype).min, dtype=self.dtype, device=self.device)
        if tree_parents is not None and len(tree_parents) == seq_len:
            mask_bool = torch.from_numpy(build_tree_mask_numpy(tree_parents, base_pos)).to(device=self.device).unsqueeze(0).unsqueeze(0)
            causal_mask = torch.where(mask_bool, zero, ninf)
            sliding_mask = causal_mask
        elif seq_len == 1:
            causal_mask = None
            sliding_mask = None
            if sw and end_pos > sw:
                k_pos = self._pos_table[:end_pos][None, :] if end_pos <= self._pos_table.shape[0] else torch.arange(0, end_pos, device=self.device)[None, :]
                keep = (k_pos > (end_pos - 1 - sw)).unsqueeze(0).unsqueeze(0)
                sliding_mask = torch.where(keep, zero, ninf)
        else:
            q_pos = cache_position[:, None]
            k_pos = (self._pos_table[:end_pos] if end_pos <= self._pos_table.shape[0] else torch.arange(0, end_pos, device=self.device))[None, :]
            keep_full = (k_pos <= q_pos).unsqueeze(0).unsqueeze(0)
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
            if indexed_mask is not None:
                indexed_mask._uswarm_unpadded_causal = True  # type: ignore[attr-defined]
        elif self.model.has_qsa_indexer and indexed_mask is None:
            # Qwen4Exp's QSA indexer always requires a 4D bool/float mask (never None, even for seq_len == 1).
            indexed_mask = torch.ones((1, 1, seq_len, end_pos), dtype=torch.bool, device=self.device)
            causal_mask = indexed_mask
        causal_mask_mapping = {
            "full_attention": causal_mask,
            "sliding_attention": sliding_mask,
            "linear_attention": None,
            "indexed_attention": indexed_mask,
        }

        # Precompute RoPE embeddings using cached signature flag (zero inspect.signature per token!).
        # Qwen4Exp's QSA indexer expects full [0..end_pos) RoPE tables and slices [:, -seq_len:, :] for queries.
        rotary_pos_ids = position_ids
        if self.model.qsa_expects_full_rope and tree_parents is None and end_pos > seq_len:
            full_pos_1d = (
                self._pos_table[:end_pos]
                if end_pos <= self._pos_table.shape[0]
                else torch.arange(0, end_pos, device=self.device, dtype=torch.long)
            )
            full_pos_2d = full_pos_1d.unsqueeze(0)
            rotary_pos_ids = full_pos_2d[None, ...].expand(3, 1, end_pos) if self.model.uses_mrope else full_pos_2d
        pos_emb_by_type: dict[str, Any] = {}
        if self.model.rotary_emb is not None:
            if self.model.rotary_takes_layer_type:
                for lt in self.model.distinct_layer_types:
                    pos_emb_by_type[lt] = self.model.rotary_emb(base_embeds, rotary_pos_ids, layer_type=lt)
            else:
                global_emb = self.model.rotary_emb(base_embeds, rotary_pos_ids)
                local_emb = (
                    self.model.rotary_emb_local(base_embeds, rotary_pos_ids)
                    if self.model.rotary_emb_local is not None
                    else global_emb
                )
                pos_emb_by_type["full_attention"] = global_emb
                pos_emb_by_type["sliding_attention"] = local_emb
                pos_emb_by_type["linear_attention"] = global_emb
                pos_emb_by_type["indexed_attention"] = global_emb

        layer_devs = getattr(self, "layer_devices", None)
        tap_lookup = dict(self._local_tap_indices)
        captured_taps: Dict[int, torch.Tensor] = {}
        # Patched GDN layers (and HF 5.x LinearAttentionLayer / StaticStageKVCache) prepend cached conv_state
        # and pass initial_state for seq_len > 1, so multi-token post-prefix prompts run in ONE vectorized forward pass!
        all_gdn_patched = all(
            getattr(getattr(l, "linear_attn", None), "_uswarm_gdn_patched", False)
            for l in self.model.layers
            if getattr(l, "linear_attn", None) is not None
        )
        cache_supports_multi_token_resume = (
            isinstance(sess.cache, StaticStageKVCache)
            or all_gdn_patched
            or any(
                hasattr(l, "has_previous_state") and hasattr(l, "update_conv_state")
                for l in getattr(sess.cache, "layers", [])
            )
        )
        needs_manual_ssm_history = (
            needs_rollback
            and base_pos > 0
            and not all_gdn_patched
            and not isinstance(sess.cache, StaticStageKVCache)
            and any(
                isinstance(getattr(l, "recurrent_states", None), dict) and not hasattr(l, "recurrent_states_history")
                for l in getattr(sess.cache, "layers", [])
            )
        )
        step_hybrid_suffix = (
            ((isinstance(prefix_restore, dict) and not cache_supports_multi_token_resume) or needs_manual_ssm_history)
            and not isinstance(sess.cache, StaticStageKVCache)
            and self.model.has_linear_attention
            and seq_len > 1
            and tree_parents is None
        )
        if step_hybrid_suffix:
            if needs_manual_ssm_history:
                for cl in getattr(sess.cache, "layers", []):
                    if isinstance(getattr(cl, "recurrent_states", None), dict):
                        cl._uswarm_recurrent_history = [
                            {k: v.clone() for k, v in cl.recurrent_states.items() if isinstance(v, torch.Tensor)}
                        ]
            out_steps: List[torch.Tensor] = []
            tap_steps: Dict[int, List[torch.Tensor]] = {g: [] for g in tap_lookup.values()}
            for t_idx in range(seq_len):
                h_t = hidden_states[:, t_idx : t_idx + 1, :]
                cp_t = cache_position[t_idx : t_idx + 1]
                pos_t = position_ids[..., t_idx : t_idx + 1]
                ple_t = ple_input_ids[:, t_idx : t_idx + 1] if ple_input_ids is not None else None
                end_t = base_pos + t_idx + 1
                slide_t = None
                if sw and end_t > sw:
                    k_pos_t = self._pos_table[:end_t][None, :] if end_t <= self._pos_table.shape[0] else torch.arange(0, end_t, device=self.device)[None, :]
                    slide_t = torch.where((k_pos_t > (end_t - 1 - sw)).unsqueeze(0).unsqueeze(0), zero, ninf)
                idx_t = None
                if self.model.has_indexed_attention and callable(self.model._create_compression_mask):
                    be_t = base_embeds[:, t_idx : t_idx + 1, :]
                    idx_t = self.model._create_compression_mask(
                        config=self.model.stage_config,
                        inputs_embeds=be_t,
                        attention_mask=None,
                        cache=sess.cache,
                    )
                    if idx_t is not None:
                        idx_t._uswarm_unpadded_causal = True  # type: ignore[attr-defined]
                elif self.model.has_qsa_indexer:
                    idx_t = torch.ones((1, 1, 1, end_t), dtype=torch.bool, device=self.device)
                mask_map_t = {
                    "full_attention": idx_t if self.model.has_qsa_indexer else None,
                    "sliding_attention": slide_t,
                    "linear_attention": None,
                    "indexed_attention": idx_t,
                }
                pe_t: dict[str, Any] = {}
                if self.model.rotary_emb is not None:
                    for lt, pe_full in pos_emb_by_type.items():
                        if isinstance(pe_full, tuple) and len(pe_full) == 2:
                            if self.model.qsa_expects_full_rope and pe_full[0].shape[1] >= end_t:
                                pe_t[lt] = (pe_full[0][:, :end_t, ...], pe_full[1][:, :end_t, ...])
                            else:
                                pe_t[lt] = (pe_full[0][:, t_idx : t_idx + 1, ...], pe_full[1][:, t_idx : t_idx + 1, ...])
                        else:
                            pe_t[lt] = pe_full
                for local_idx, layer in enumerate(self.model.layers):
                    ldev = layer_devs[local_idx] if layer_devs else h_t.device
                    if h_t.device != ldev:
                        h_t = h_t.to(device=ldev, non_blocking=True)
                    sig = self.model._layer_sig_info[local_idx]
                    ltype = self.model.layer_types[local_idx]
                    attn_m = idx_t if sig["has_conv_mask"] else mask_map_t.get(ltype, None)
                    kwargs_t: dict[str, Any] = {"attention_mask": _move_to_device(attn_m, ldev)}
                    if sig["has_conv_mask"]:
                        kwargs_t["conv_mask"] = None
                    if sig["has_ple_ids"] and ple_t is not None:
                        kwargs_t["ple_input_ids"] = _move_to_device(ple_t, ldev)
                    if sig["has_pos_emb"] and pe_t:
                        kwargs_t["position_embeddings"] = _move_to_device(
                            pe_t.get(ltype) or next(iter(pe_t.values())), ldev
                        )
                    if sig["has_pos_ids"]:
                        kwargs_t["position_ids"] = _move_to_device(pos_t, ldev)
                    if sig["has_use_cache"]:
                        kwargs_t["use_cache"] = True
                    if sig["has_cache"]:
                        kwargs_t["cache"] = sess.cache
                    elif sig["has_past_kv"]:
                        kwargs_t["past_key_values"] = sess.cache
                    if sig["has_cache_pos"]:
                        kwargs_t["cache_position"] = _move_to_device(cp_t, ldev)
                    with (torch.cuda.device(ldev) if ldev.type == "cuda" else contextlib.nullcontext()):
                        lo = layer(h_t, **kwargs_t)
                    h_t = lo[0] if isinstance(lo, tuple) else lo
                    if local_idx in tap_lookup:
                        tap_steps[tap_lookup[local_idx]].append(h_t)
                if needs_manual_ssm_history:
                    for cl in getattr(sess.cache, "layers", []):
                        if isinstance(getattr(cl, "_uswarm_recurrent_history", None), list):
                            cl._uswarm_recurrent_history.append(
                                {k: v.clone() for k, v in cl.recurrent_states.items() if isinstance(v, torch.Tensor)}
                            )
                out_steps.append(h_t)
            hidden_states = torch.cat(out_steps, dim=1)
            for g_idx, chunks in tap_steps.items():
                if chunks:
                    captured_taps[g_idx] = torch.cat(chunks, dim=1)
        else:
            for local_idx, layer in enumerate(self.model.layers):
                ldev = layer_devs[local_idx] if layer_devs else hidden_states.device
                if hidden_states.device != ldev:
                    hidden_states = hidden_states.to(device=ldev, non_blocking=True)
                sig = self.model._layer_sig_info[local_idx]
                ltype = self.model.layer_types[local_idx]
                # Qwen4 layers expect `attention_mask=indexed_mask` + `conv_mask=None` even on linear_attention layers.
                attn_m = indexed_mask if sig["has_conv_mask"] else causal_mask_mapping.get(ltype, causal_mask)
                kwargs: dict[str, Any] = {"attention_mask": _move_to_device(attn_m, ldev)}
                if sig["has_conv_mask"]:
                    kwargs["conv_mask"] = None
                if sig["has_ple_ids"]:
                    if ple_input_ids is not None:
                        kwargs["ple_input_ids"] = _move_to_device(ple_input_ids, ldev)
                    elif getattr(layer, "ple", None) is not None:
                        raise RuntimeError(
                            f"Layer {self.model.start_layer + local_idx} requires Per-Layer Embedding token IDs (ple_input_ids) — keep PLE layers on Head in Shielded Privacy mode"
                        )
                if sig["has_pos_emb"] and pos_emb_by_type:
                    kwargs["position_embeddings"] = _move_to_device(
                        pos_emb_by_type.get(ltype) or next(iter(pos_emb_by_type.values())), ldev
                    )
                if sig["has_pos_ids"]:
                    kwargs["position_ids"] = _move_to_device(position_ids, ldev)
                if sig["has_use_cache"]:
                    kwargs["use_cache"] = True
                if sig["has_cache"]:
                    kwargs["cache"] = sess.cache
                elif sig["has_past_kv"]:
                    kwargs["past_key_values"] = sess.cache
                if sig["has_cache_pos"]:
                    kwargs["cache_position"] = _move_to_device(cache_position, ldev)
                with (torch.cuda.device(ldev) if ldev.type == "cuda" else contextlib.nullcontext()):
                    layer_out = layer(hidden_states, **kwargs)
                hidden_states = layer_out[0] if isinstance(layer_out, tuple) else layer_out
                if local_idx in tap_lookup:
                    captured_taps[tap_lookup[local_idx]] = hidden_states

        sess.seq_len = end_pos
        if isinstance(sess.cache, StaticStageKVCache):
            sess.cache.seq_len = end_pos
        if meta.get("save_prefix_id"):
            try:
                self.save_prefix(session_id, str(meta["save_prefix_id"]))
            except Exception:
                pass

        if not self.model.is_last:
            noise_std = float(meta.get("privacy_noise_std") or 0.0)
            if self.model.is_first and noise_std > 0.0:
                noise_std = min(noise_std, 0.1)
                h_f = hidden_states.float()
                rms = torch.sqrt(h_f.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
                hidden_states = (h_f + torch.randn_like(h_f) * (noise_std * rms)).to(dtype=hidden_states.dtype)
            out_dtype = str(meta.get("out_wire_dtype") or meta.get("wire_dtype") or ("int8" if seq_len > 1 else "bf16"))
            out_bytes = _encode_hidden_torch(hidden_states, out_dtype)
            full_payload, tap_meta = self._pack_non_last_taps(out_bytes, up_tap_bytes, up_tap_entries, captured_taps)
            rep_meta = {
                "session_id": session_id,
                "seq_len": seq_len,
                "hidden_size": self.hidden_size,
                "wire_dtype": out_dtype,
                "cache_len": sess.seq_len,
            }
            rep_meta.update(tap_meta)
            return rep_meta, full_payload

        if meta.get("prefill_only"):
            return (
                {
                    "session_id": session_id,
                    "sampled": False,
                    "prefill_only": True,
                    "tokens": [],
                    "cache_len": sess.seq_len,
                },
                b"",
            )

        assert self.model.lm_head is not None
        temperature = float(meta.get("temperature", 0.0))
        top_p = float(meta.get("top_p", 1.0))
        seed = meta.get("seed")
        draft_ids = meta.get("draft_ids")
        tree_tokens = meta.get("tree_tokens")

        is_spec_multi = (tree_tokens is not None and tree_parents is not None) or (draft_ids is not None)
        s_pos = int(meta.get("sample_pos", -1))
        if s_pos >= seq_len or s_pos < -seq_len:
            s_pos = -1
        eff_pos = s_pos if s_pos >= 0 else seq_len + s_pos

        # Speedup #2: on ordinary prefill / single-token decode (not speculative chain/tree verify),
        # slice ONLY the target hidden row BEFORE final mixer + RMSNorm + 248k-vocab lm_head!
        # (`captured_taps` already holds full `[1, seq_len, H]` pre-norm states for MTP / EAGLE-3.)
        h_for_head = hidden_states if is_spec_multi else hidden_states[:, eff_pos : eff_pos + 1, :]
        if self.model.hyper_connection_mixer is not None:
            h_for_head = self.model.hyper_connection_mixer(h_for_head)
        if self.model.norm is not None:
            h_for_head = self.model.norm(h_for_head)
        logits = self.model.lm_head(h_for_head)
        if self.model.final_logit_softcapping:
            cap = float(self.model.final_logit_softcapping)
            logits = torch.tanh(logits / cap) * cap

        if tree_tokens is not None and tree_parents is not None:
            result = verify_speculative_tree_gpu(
                logits[0],
                tree_tokens=tree_tokens,
                tree_parents=tree_parents,
                temperature=temperature,
                top_p=top_p,
                seed=seed,
                base_position=base_pos,
            )
            max_depth = max(tree_depths(tree_parents)) if tree_parents else 0
            sess.last_spec_missed = int(result.get("accepted_count", 0)) < max_depth
            rep_meta = {
                "session_id": session_id,
                "sampled": True,
                "cache_len": sess.seq_len,
                **result,
            }
            self._attach_eagle3_draft(
                rep_meta,
                session_id,
                meta,
                base_pos,
                seq_len,
                result["tokens"],
                up_tap_bytes,
                up_tap_entries,
                captured_taps,
                accepted_indices=result.get("accepted_indices"),
            )
            return rep_meta, b""

        if draft_ids is not None:
            result = verify_speculative_logits_gpu(
                logits[0],
                draft_ids=draft_ids,
                temperature=temperature,
                top_p=top_p,
                seed=seed,
                base_position=base_pos,
            )
            sess.last_spec_missed = int(result.get("accepted_count", 0)) < len(draft_ids)
            rep_meta = {
                "session_id": session_id,
                "sampled": True,
                "cache_len": sess.seq_len,
                **result,
            }
            self._attach_eagle3_draft(rep_meta, session_id, meta, base_pos, seq_len, result["tokens"], up_tap_bytes, up_tap_entries, captured_taps)
            return rep_meta, b""

        top_prob_val: Optional[float] = None
        alt_tok_val: Optional[int] = None
        if meta.get("return_top_prob"):
            lg_f = logits[0, 0, :].float()
            top2_v, top2_i = torch.topk(lg_f, k=min(2, int(lg_f.shape[-1])))
            lse = torch.logsumexp(lg_f, dim=-1)
            top_prob_val = float(torch.exp(top2_v[0] - lse).item())
            if int(top2_i.shape[0]) >= 2:
                alt_tok_val = int(top2_i[1].item())
        tok = sample_token_from_logits_gpu(
            logits[0, 0, :],
            temperature=temperature,
            top_p=top_p,
            seed=seed,
            position=base_pos + eff_pos,
        )
        sess.last_spec_missed = False
        rep_meta: dict[str, Any] = {
            "session_id": session_id,
            "sampled": True,
            "tokens": [tok],
            "accepted_count": 0,
            "cache_len": sess.seq_len,
        }
        if top_prob_val is not None:
            rep_meta["top_prob"] = top_prob_val
        if alt_tok_val is not None:
            rep_meta["alt_token"] = alt_tok_val
        self._attach_eagle3_draft(rep_meta, session_id, meta, base_pos, seq_len, [tok], up_tap_bytes, up_tap_entries, captured_taps)
        return rep_meta, b""

    @torch.inference_mode()
    def forward_batch(self, meta: dict[str, Any], payload: bytes) -> Tuple[dict[str, Any], bytes]:
        """True continuous GPU micro-batching on NVIDIA CUDA, AMD ROCm, MPS, and CPU.
        Stacks B StaticStageKVCache sessions into one [B, 1, D] forward pass so weights are read ONCE."""
        if self.model is None or self.config is None:
            raise RuntimeError("Stage model is not open")
        session_ids = [str(s) for s in meta["session_ids"]]
        B = len(session_ids)
        if B == 1:
            sm = {
                "session_id": session_ids[0],
                "seq_len": 1,
                "wire_dtype": meta.get("wire_dtype", "bf16"),
                "out_wire_dtype": meta.get("out_wire_dtype") or meta.get("wire_dtype") or "bf16",
                "temperature": (meta.get("temperatures") or [0.0])[0],
                "top_p": (meta.get("top_ps") or [1.0])[0],
                "seed": (meta.get("seeds") or [None])[0],
            }
            if self.model.is_first:
                sm["token_ids"] = [int(meta["token_ids"][0])]
            elif meta.get("token_ids") is not None:
                sm["token_ids"] = [int(meta["token_ids"][0])]
            rm, rp = self.forward(sm, payload)
            if not self.model.is_last:
                return ({"session_ids": session_ids, "batch_size": 1, "seq_len": 1, "hidden_size": self.hidden_size, "wire_dtype": rm["wire_dtype"]}, rp)
            return ({"session_ids": session_ids, "sampled": True, "tokens": rm["tokens"]}, b"")

        if self._cuda_graphs is not None:
            if self._cuda_graphs.can_handle_batch(meta):
                try:
                    return self._cuda_graphs.forward_batch(meta, payload)
                except ValueError:
                    raise
                except Exception:
                    self._cuda_graphs.eligible = False
                    self._cuda_graphs.flush_for_sessions(session_ids)
            else:
                self._cuda_graphs.flush_for_sessions(session_ids)

        batch_key = tuple(session_ids)
        if batch_key in self._hybrid_batch_pools:
            h_bcache, h_positions = self._hybrid_batch_pools[batch_key]
            return self._forward_batch_hybrid(meta, payload, session_ids, batch_key, h_bcache, h_positions)
        n_layers = len(self.model.layers)
        if batch_key in self._batch_pools:
            # HOT PATH: ZERO torch.cat allocations, ZERO copies — in-place write into persistent GPU batch KV!
            batch_k, batch_v, pool_positions = self._batch_pools[batch_key]
            base_positions = list(pool_positions)
        else:
            for existing_key in list(self._batch_pools.keys()):
                if any(sid in existing_key for sid in session_ids):
                    self._flush_pool_key(existing_key)
            while len(self._batch_pools) >= 16:
                self._flush_pool_key(next(iter(self._batch_pools.keys())))
            sessions = [self._get_session(sid) for sid in session_ids]
            can_batch = (
                self.use_static_cache
                and not self.model.has_linear_attention
                and self.kv_bits == 0
                and self.tp_size == 1
                and not self.model.uses_mrope
                and all(isinstance(s.cache, StaticStageKVCache) for s in sessions)
            )
            if not can_batch:
                # True vectorized batched decode for hybrid DynamicCache models (Qwen4 / Qwen3.8-Flash-Next)!
                if batch_key in self._hybrid_batch_pools:
                    h_bcache, h_positions = self._hybrid_batch_pools[batch_key]
                else:
                    for existing_key in list(self._hybrid_batch_pools.keys()):
                        if any(sid in existing_key for sid in session_ids):
                            self._flush_hybrid_pool_key(existing_key)
                    while len(self._hybrid_batch_pools) >= 16:
                        self._flush_hybrid_pool_key(next(iter(self._hybrid_batch_pools.keys())))
                    h_bcache = self._try_stack_hybrid_cache(sessions)
                    h_positions = [s.seq_len for s in sessions]
                    if h_bcache is not None:
                        self._hybrid_batch_pools[batch_key] = (h_bcache, h_positions)
                if h_bcache is not None:
                    return self._forward_batch_hybrid(meta, payload, session_ids, batch_key, h_bcache, h_positions)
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
                    if self.model.is_first or meta.get("token_ids") is not None:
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

            base_positions = [s.seq_len for s in sessions]
            head_dim = getattr(self.config, "head_dim", None) or (self.config.hidden_size // self.config.num_attention_heads)
            num_kv_heads = getattr(self.config, "num_key_value_heads", self.config.num_attention_heads)
            bdevs = getattr(self, "layer_devices", None) or [self.device] * n_layers
            batch_k = [torch.zeros((B, num_kv_heads, self.max_seq_len, head_dim), device=bdevs[l_idx], dtype=self.dtype) for l_idx in range(n_layers)]
            batch_v = [torch.zeros((B, num_kv_heads, self.max_seq_len, head_dim), device=bdevs[l_idx], dtype=self.dtype) for l_idx in range(n_layers)]
            for b_i, sess in enumerate(sessions):
                pos = sess.seq_len
                if pos > 0:
                    for l_idx in range(n_layers):
                        batch_k[l_idx][b_i, :, :pos, :] = sess.cache.k_cache[l_idx][0, :, :pos, :]
                        batch_v[l_idx][b_i, :, :pos, :] = sess.cache.v_cache[l_idx][0, :, :pos, :]
            self._batch_pools[batch_key] = (batch_k, batch_v, list(base_positions))

        max_end = max(p + 1 for p in base_positions)
        if max_end > self.max_seq_len:
            raise ValueError(f"Batched sequence length {max_end} exceeds max_seq_len {self.max_seq_len}")

        if self.model.is_first:
            ids_t = torch.tensor(meta["token_ids"], dtype=torch.long, device=self.device).unsqueeze(1)
            assert self.model.embed_tokens is not None
            hidden_states = self.model.embed_tokens(ids_t)
        else:
            in_dtype = str(meta.get("wire_dtype", "bf16"))
            hidden_states = _decode_hidden_torch(payload, (B, 1, self.hidden_size), in_dtype, self.device, self.dtype)

        pos_t = torch.tensor(base_positions, dtype=torch.long, device=self.device)
        position_ids = pos_t.unsqueeze(1)  # [B, 1]

        zero = self._zero_scalar if self._zero_scalar is not None else torch.zeros((), dtype=self.dtype, device=self.device)
        ninf = self._ninf_scalar if self._ninf_scalar is not None else torch.full((), torch.finfo(self.dtype).min, dtype=self.dtype, device=self.device)
        k_idx = self._pos_table[:max_end].unsqueeze(0)  # [1, max_end]
        keep = (k_idx <= position_ids).unsqueeze(1).unsqueeze(1)  # [B, 1, 1, max_end]
        causal_mask = torch.where(keep, zero, ninf)
        sw = getattr(self.config, "sliding_window", None)
        if sw:
            keep_sw = ((k_idx <= position_ids) & ((position_ids - k_idx) < sw)).unsqueeze(1).unsqueeze(1)
            sliding_mask = torch.where(keep_sw, zero, ninf)
        else:
            sliding_mask = causal_mask
        causal_mask_mapping = {"full_attention": causal_mask, "sliding_attention": sliding_mask}

        pos_emb_by_type: dict[str, Any] = {}
        if self.model.rotary_emb is not None:
            if self.model.rotary_takes_layer_type:
                for lt in self.model.distinct_layer_types:
                    pos_emb_by_type[lt] = self.model.rotary_emb(hidden_states, position_ids, layer_type=lt)
            else:
                global_emb = self.model.rotary_emb(hidden_states, position_ids)
                local_emb = self.model.rotary_emb_local(hidden_states, position_ids) if self.model.rotary_emb_local is not None else global_emb
                pos_emb_by_type["full_attention"] = global_emb
                pos_emb_by_type["sliding_attention"] = local_emb

        batch_idx = torch.arange(B, device=self.device, dtype=torch.long)

        class _PersistentBatchCacheView:
            def __init__(self, bk, bv, b_idx, p_t, width: int):
                self._bk = bk
                self._bv = bv
                self._bi_by_dev = {b_idx.device: b_idx}
                self._pt_by_dev = {p_t.device: p_t}
                self._bi = b_idx
                self._pt = p_t
                self._w = width

            def get_seq_length(self, layer_idx: int = 0) -> int:
                return self._w - 1

            def update(self, key_states: torch.Tensor, value_states: torch.Tensor, layer_idx: int, cache_kwargs=None, **extra):
                # Vectorized in-place GPU scatter — ZERO torch.cat, ZERO allocations!
                dev = self._bk[layer_idx].device
                bi = self._bi_by_dev.get(dev)
                if bi is None:
                    bi = self._bi.to(device=dev, non_blocking=True)
                    self._bi_by_dev[dev] = bi
                pt = self._pt_by_dev.get(dev)
                if pt is None:
                    pt = self._pt.to(device=dev, non_blocking=True)
                    self._pt_by_dev[dev] = pt
                self._bk[layer_idx][bi, :, pt, :] = key_states[:, :, 0, :]
                self._bv[layer_idx][bi, :, pt, :] = value_states[:, :, 0, :]
                return self._bk[layer_idx][:, :, : self._w, :], self._bv[layer_idx][:, :, : self._w, :]

        bcache = _PersistentBatchCacheView(batch_k, batch_v, batch_idx, pos_t, max_end)
        layer_devs = getattr(self, "layer_devices", None)
        for local_idx, layer in enumerate(self.model.layers):
            ldev = layer_devs[local_idx] if layer_devs else hidden_states.device
            if hidden_states.device != ldev:
                hidden_states = hidden_states.to(device=ldev, non_blocking=True)
            sig = self.model._layer_sig_info[local_idx]
            ltype = self.model.layer_types[local_idx]
            kwargs: dict[str, Any] = {"attention_mask": _move_to_device(causal_mask_mapping.get(ltype, causal_mask), ldev)}
            if sig["has_pos_emb"] and pos_emb_by_type:
                kwargs["position_embeddings"] = _move_to_device(
                    pos_emb_by_type.get(ltype) or next(iter(pos_emb_by_type.values())), ldev
                )
            if sig["has_pos_ids"]:
                kwargs["position_ids"] = _move_to_device(position_ids, ldev)
            if sig["has_use_cache"]:
                kwargs["use_cache"] = True
            if sig["has_cache"]:
                kwargs["cache"] = bcache
            elif sig["has_past_kv"]:
                kwargs["past_key_values"] = bcache
            with (torch.cuda.device(ldev) if ldev.type == "cuda" else contextlib.nullcontext()):
                layer_out = layer(hidden_states, **kwargs)
            hidden_states = layer_out[0] if isinstance(layer_out, tuple) else layer_out

        new_positions = [p + 1 for p in base_positions]
        self._batch_pools[batch_key] = (batch_k, batch_v, new_positions)

        if not self.model.is_last:
            out_dtype = str(meta.get("out_wire_dtype") or meta.get("wire_dtype") or "bf16")
            out_bytes = _encode_hidden_torch(hidden_states, out_dtype)
            return ({"session_ids": session_ids, "batch_size": B, "seq_len": 1, "hidden_size": self.hidden_size, "wire_dtype": out_dtype}, out_bytes)

        assert self.model.lm_head is not None
        if self.model.hyper_connection_mixer is not None:
            hidden_states = self.model.hyper_connection_mixer(hidden_states)
        if self.model.norm is not None:
            hidden_states = self.model.norm(hidden_states)
        logits = self.model.lm_head(hidden_states)
        if self.model.final_logit_softcapping:
            cap = float(self.model.final_logit_softcapping)
            logits = torch.tanh(logits / cap) * cap

        temps = [float(t) for t in (meta.get("temperatures") or [0.0] * B)]
        top_ps = [float(p) for p in (meta.get("top_ps") or [1.0] * B)]
        seeds = meta.get("seeds") or [None] * B
        if all(t <= 0.0 for t in temps):
            tok_list = [int(t) for t in logits[:, -1, :].argmax(dim=-1).tolist()]
        else:
            tok_list = _sample_rows_gpu(
                logits[:, -1, :],
                temperatures=temps,
                top_ps=top_ps,
                seeds=list(seeds),
                positions=[p - 1 for p in new_positions],
            )
        return ({"session_ids": session_ids, "sampled": True, "tokens": tok_list}, b"")

    @torch.inference_mode()
    def _forward_batch_hybrid(
        self,
        meta: dict[str, Any],
        payload: bytes,
        session_ids: List[str],
        batch_key: Tuple[str, ...],
        bcache: Any,
        base_positions: List[int],
    ) -> Tuple[dict[str, Any], bytes]:
        assert self.model is not None and self.config is not None
        B = len(session_ids)
        token_ids_list = meta.get("token_ids")
        ple_input_ids: Optional[torch.Tensor] = (
            torch.tensor([[int(t)] for t in token_ids_list], dtype=torch.long, device=self.device)
            if token_ids_list is not None
            else None
        )
        if self.model.is_first:
            assert self.model.embed_tokens is not None and ple_input_ids is not None
            base_embeds = self.model.embed_tokens(ple_input_ids)
            hidden_states = base_embeds.repeat(1, 1, self.model.hc_count) if self.model.hc_count > 1 else base_embeds
        else:
            in_dtype = str(meta.get("wire_dtype", "bf16"))
            hidden_states = _decode_hidden_torch(payload, (B, 1, self.hidden_size), in_dtype, self.device, self.dtype)
            base_embeds = hidden_states[..., : int(self.config.hidden_size)] if self.model.hc_count > 1 else hidden_states

        pos_t = torch.tensor(base_positions, dtype=torch.long, device=self.device)
        position_ids_2d = pos_t.unsqueeze(1)  # [B, 1]
        position_ids = position_ids_2d[None, ...].expand(3, B, 1) if self.model.uses_mrope else position_ids_2d
        cache_position = pos_t[:1]

        indexed_mask = None
        if self.model.has_indexed_attention and callable(self.model._create_compression_mask):
            indexed_mask = self.model._create_compression_mask(
                config=self.model.stage_config,
                inputs_embeds=base_embeds,
                attention_mask=None,
                cache=bcache,
            )
            if indexed_mask is not None:
                indexed_mask._uswarm_unpadded_causal = True  # type: ignore[attr-defined]
        elif self.model.has_qsa_indexer:
            max_end = int(max(base_positions)) + 1
            indexed_mask = torch.ones((B, 1, 1, max_end), dtype=torch.bool, device=self.device)

        rotary_pos_ids_b = position_ids
        if self.model.qsa_expects_full_rope:
            max_end = int(max(base_positions)) + 1
            full_p = (
                self._pos_table[:max_end]
                if max_end <= self._pos_table.shape[0]
                else torch.arange(0, max_end, device=self.device, dtype=torch.long)
            )
            full_p_2d = full_p.unsqueeze(0).expand(B, max_end)
            rotary_pos_ids_b = full_p_2d[None, ...].expand(3, B, max_end) if self.model.uses_mrope else full_p_2d
        pos_emb_by_type: dict[str, Any] = {}
        if self.model.rotary_emb is not None:
            if self.model.rotary_takes_layer_type:
                for lt in self.model.distinct_layer_types:
                    pos_emb_by_type[lt] = self.model.rotary_emb(base_embeds, rotary_pos_ids_b, layer_type=lt)
            else:
                global_emb = self.model.rotary_emb(base_embeds, rotary_pos_ids_b)
                pos_emb_by_type["full_attention"] = global_emb
                pos_emb_by_type["linear_attention"] = global_emb
                pos_emb_by_type["indexed_attention"] = global_emb

        layer_devs = getattr(self, "layer_devices", None)
        for local_idx, layer in enumerate(self.model.layers):
            ldev = layer_devs[local_idx] if layer_devs else hidden_states.device
            if hidden_states.device != ldev:
                hidden_states = hidden_states.to(device=ldev, non_blocking=True)
            sig = self.model._layer_sig_info[local_idx]
            ltype = self.model.layer_types[local_idx]
            attn_m = indexed_mask if sig["has_conv_mask"] else None
            kwargs: dict[str, Any] = {"attention_mask": _move_to_device(attn_m, ldev)}
            if sig["has_conv_mask"]:
                kwargs["conv_mask"] = None
            if sig["has_ple_ids"] and ple_input_ids is not None:
                kwargs["ple_input_ids"] = _move_to_device(ple_input_ids, ldev)
            if sig["has_pos_emb"] and pos_emb_by_type:
                kwargs["position_embeddings"] = _move_to_device(
                    pos_emb_by_type.get(ltype) or next(iter(pos_emb_by_type.values())), ldev
                )
            if sig["has_pos_ids"]:
                kwargs["position_ids"] = _move_to_device(position_ids, ldev)
            if sig["has_use_cache"]:
                kwargs["use_cache"] = True
            if sig["has_cache"]:
                kwargs["cache"] = bcache
            elif sig["has_past_kv"]:
                kwargs["past_key_values"] = bcache
            if sig["has_cache_pos"]:
                kwargs["cache_position"] = _move_to_device(cache_position, ldev)
            with (torch.cuda.device(ldev) if ldev.type == "cuda" else contextlib.nullcontext()):
                layer_out = layer(hidden_states, **kwargs)
            hidden_states = layer_out[0] if isinstance(layer_out, tuple) else layer_out

        new_positions = [p + 1 for p in base_positions]
        self._hybrid_batch_pools[batch_key] = (bcache, new_positions)

        if not self.model.is_last:
            out_dtype = str(meta.get("out_wire_dtype") or meta.get("wire_dtype") or "bf16")
            out_bytes = _encode_hidden_torch(hidden_states, out_dtype)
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

        assert self.model.lm_head is not None
        if self.model.hyper_connection_mixer is not None:
            hidden_states = self.model.hyper_connection_mixer(hidden_states)
        if self.model.norm is not None:
            hidden_states = self.model.norm(hidden_states)
        logits = self.model.lm_head(hidden_states)
        if self.model.final_logit_softcapping:
            cap = float(self.model.final_logit_softcapping)
            logits = torch.tanh(logits / cap) * cap

        temps = [float(t) for t in (meta.get("temperatures") or [0.0] * B)]
        top_ps = [float(p) for p in (meta.get("top_ps") or [1.0] * B)]
        seeds = meta.get("seeds") or [None] * B
        if all(t <= 0.0 for t in temps):
            tok_list = [int(t) for t in logits[:, -1, :].argmax(dim=-1).tolist()]
        else:
            tok_list = _sample_rows_gpu(
                logits[:, -1, :],
                temperatures=temps,
                top_ps=top_ps,
                seeds=list(seeds),
                positions=[p - 1 for p in new_positions],
            )
        return ({"session_ids": session_ids, "sampled": True, "tokens": tok_list}, b"")

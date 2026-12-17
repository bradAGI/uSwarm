"""Portable PyTorch + Triton Pipeline-Parallel Stage Backend for Mistral 5 (NemoChonk Nano & Flash).

Supports:
  - AMD ROCm (e.g. Radeon AI PRO R9700 gfx1201) — fused Triton MXFP4 MoE kernels
  - NVIDIA CUDA (RTX 3090 sm_86, 4090, 5090, H100) — fused Triton MXFP4 MoE kernels
  - Apple Silicon MPS & CPU — zero-sync batched `torch.bmm` MXFP4 MoE fallback

Key optimizations:
  - Fused Triton MXFP4 active-experts GEMV kernels read packed 4-bit uint8 weights + E8M0 scales
    directly into registers (even/odd nibble split, zero BF16 materialization, zero CPU↔GPU syncs).
  - Fused linear projections (`wqkv_gate`, `w_decay_beta`, `qkv_conv1d`, `wqkv`) cut GEMM launches 3x.
  - Pre-allocated growable KV & indexer caches avoid per-token `torch.cat` reallocations.
  - Direct matmul GDP recurrence (zero `einsum` dispatch overhead) with exact rollback checkpoints.
  - Automatic pinned CPU RAM offload for excess MXFP4 routed experts when VRAM is tight.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
from typing import Any, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from wire import (
    bf16_bytes_to_f32,
    decode_int8_numpy,
    decode_mxfp8_numpy,
    encode_int8_numpy,
    encode_mxfp8_numpy,
    f32_to_bf16_bytes,
    sample_token_from_logits,
    verify_speculative_logits,
)

# Optional Triton for fused MXFP4 MoE GEMV on both NVIDIA CUDA (sm_86+) and AMD ROCm (gfx1201+).
try:
    import triton  # type: ignore
    import triton.language as tl  # type: ignore

    _HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    _HAS_TRITON = False

# OCP FP4 E2M1 lookup table (4-bit index 0..15 -> float32).
_FP4_E2M1_TABLE = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)

_SUBLAYER_RE = re.compile(r"^layers\.(\d+)\.(.+)$")
_CONN_RE = re.compile(
    r"^(attention|ffn|shortcut_moe)"
    r"(?:_connection\.(?:reader\.|writer\.|writer\.discount\.)|_reader\.)"
    r"(read|write|retention)_logit$"
)


# ---------------------------------------------------------------------------
# Fused Triton MXFP4 Active-Experts GEMV Kernel (ROCm + CUDA portable)
# ---------------------------------------------------------------------------

if _HAS_TRITON:

    @triton.jit
    def _decode_e2m1(q):
        # Register-only FP4 E2M1 decode (0..15 -> float32), zero global memory loads.
        qi = q.to(tl.int32)
        s = (qi >> 3) & 1
        e = (qi >> 1) & 3
        m = qi & 1
        normal = (((e + 126) << 23) | (m << 22)).to(tl.float32, bitcast=True)
        mag = tl.where(e == 0, m.to(tl.float32) * 0.5, normal)
        return tl.where(s != 0, -mag, mag)

    @triton.jit
    def _mxfp4_active_gemv_kernel(
        x_ptr,          # [N_x, K] bf16
        wq_ptr,         # [E, N_out, K // 2] uint8
        ws_ptr,         # [E, N_out, K // 32] uint8 (E8M0)
        eids_ptr,       # [M] int64 expert id per (tok, slot)
        weights_ptr,    # [M] float32 routing weight (used when APPLY_WEIGHT=True)
        out_ptr,        # [M, N_out] bf16 (w1) or float32 (w2)
        N_out,
        K: tl.constexpr,
        K_HALF: tl.constexpr,
        K_SCALES: tl.constexpr,
        TOPK: tl.constexpr,
        X_PER_SLOT: tl.constexpr,
        APPLY_RELU2: tl.constexpr,
        CLAMP_SCALE: tl.constexpr,
        APPLY_WEIGHT: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_KS: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        m = tl.program_id(1)

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N_out

        eid = tl.load(eids_ptr + m).to(tl.int64)
        x_row = m if X_PER_SLOT else (m // TOPK)
        x_base = x_ptr + x_row * K
        wq_base = wq_ptr + eid * (N_out * K_HALF)
        ws_base = ws_ptr + eid * (N_out * K_SCALES)

        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        ks_inner = tl.arange(0, BLOCK_KS)
        b_inner = tl.arange(0, 16)

        for ks0 in range(0, K_SCALES, BLOCK_KS):
            ks = ks0 + ks_inner  # [BLOCK_KS]
            mask_ks = ks < K_SCALES

            # Load E8M0 scales: [BLOCK_N, BLOCK_KS]
            s_u8 = tl.load(
                ws_base + offs_n[:, None] * K_SCALES + ks[None, :],
                mask=mask_n[:, None] & mask_ks[None, :],
                other=0,
            )
            scale = (s_u8.to(tl.int32) << 23).to(tl.float32, bitcast=True)

            # Load packed bytes: [BLOCK_N, BLOCK_KS, 16] (each byte = 2 FP4 values: lo=even, hi=odd)
            byte_col = ks[:, None] * 16 + b_inner[None, :]  # [BLOCK_KS, 16]
            b_u8 = tl.load(
                wq_base + offs_n[:, None, None] * K_HALF + byte_col[None, :, :],
                mask=mask_n[:, None, None] & mask_ks[None, :, None],
                other=0,
            )
            lo_val = _decode_e2m1(b_u8 & 0x0F)
            hi_val = _decode_e2m1((b_u8 >> 4) & 0x0F)

            # Load matching even/odd x elements: [BLOCK_KS, 16]
            x_even = tl.load(
                x_base + byte_col * 2,
                mask=mask_ks[:, None],
                other=0.0,
            ).to(tl.float32)
            x_odd = tl.load(
                x_base + byte_col * 2 + 1,
                mask=mask_ks[:, None],
                other=0.0,
            ).to(tl.float32)

            # Dot per 32-element block, then apply E8M0 block scale.
            blk_dot = tl.sum(lo_val * x_even[None, :, :] + hi_val * x_odd[None, :, :], axis=2)
            acc += tl.sum(blk_dot * scale, axis=1)

        if APPLY_RELU2:
            # Portable tanh(z) = sign(z) * (1 - exp(-2|z|)) / (1 + exp(-2|z|))
            z = acc / CLAMP_SCALE
            ez = tl.exp(-2.0 * tl.abs(z))
            th = tl.where(z >= 0.0, (1.0 - ez) / (1.0 + ez), (ez - 1.0) / (1.0 + ez))
            clamped = (CLAMP_SCALE * th).to(tl.bfloat16).to(tl.float32)
            r = tl.maximum(clamped, 0.0)
            out_val = (r * r).to(tl.bfloat16)
            tl.store(out_ptr + m * N_out + offs_n, out_val, mask=mask_n)
        elif APPLY_WEIGHT:
            rw = tl.load(weights_ptr + m)
            tl.store(out_ptr + m * N_out + offs_n, acc * rw, mask=mask_n)
        else:
            tl.store(out_ptr + m * N_out + offs_n, acc.to(tl.bfloat16), mask=mask_n)

    @triton.jit
    def _gdp_recurrent_kernel(
        ssm_ptr,        # [B, H, V, K] float32 (in/out)
        q_ptr,          # [B, T, H, K] float32
        k_ptr,          # [B, T, H, NUM_H, K] float32
        v_ptr,          # [B, T, H, NUM_H, V] float32
        g_ptr,          # [B, T, H] float32
        beta_ptr,       # [B, T, H, NUM_H] float32
        out_ptr,        # [B, T, H, V] float32
        ckpt_ptr,       # [T-1, B, H, V, K] float32 (unused when SAVE_CKPTS=False)
        T,
        H_DIM: tl.constexpr,
        V_DIM: tl.constexpr,
        K_DIM: tl.constexpr,
        NUM_H: tl.constexpr,
        BLOCK_V: tl.constexpr,
        SAVE_CKPTS: tl.constexpr,
    ):
        bh = tl.program_id(0)
        pv = tl.program_id(1)
        b = bh // H_DIM
        head = bh % H_DIM

        offs_v = pv * BLOCK_V + tl.arange(0, BLOCK_V)
        offs_k = tl.arange(0, K_DIM)
        mask_v = offs_v < V_DIM

        ssm_base = ssm_ptr + bh * (V_DIM * K_DIM)
        S = tl.load(
            ssm_base + offs_v[:, None] * K_DIM + offs_k[None, :],
            mask=mask_v[:, None],
            other=0.0,
        )

        for t in range(0, T):
            bt_h = (b * T + t) * H_DIM + head
            g_val = tl.load(g_ptr + bt_h)
            S = S * g_val

            for h in tl.static_range(NUM_H):
                step_idx = bt_h * NUM_H + h
                kt = tl.load(k_ptr + step_idx * K_DIM + offs_k)
                vt = tl.load(v_ptr + step_idx * V_DIM + offs_v, mask=mask_v, other=0.0)
                bt = tl.load(beta_ptr + step_idx)
                pred = tl.sum(S * kt[None, :], axis=1)
                delta = (vt - pred) * bt
                S = S + delta[:, None] * kt[None, :]

            qt = tl.load(q_ptr + bt_h * K_DIM + offs_k)
            out_t = tl.sum(S * qt[None, :], axis=1)
            tl.store(out_ptr + bt_h * V_DIM + offs_v, out_t, mask=mask_v)

            if SAVE_CKPTS:
                if t < T - 1:
                    c_base = ckpt_ptr + (t * tl.num_programs(0) + bh) * (V_DIM * K_DIM)
                    tl.store(
                        c_base + offs_v[:, None] * K_DIM + offs_k[None, :],
                        S,
                        mask=mask_v[:, None],
                    )

        tl.store(
            ssm_base + offs_v[:, None] * K_DIM + offs_k[None, :],
            S,
            mask=mask_v[:, None],
        )

    @triton.jit
    def _gdp_recurrent_fused_kernel(
        ssm_ptr,        # [B, H, V, K] float32 (in/out)
        qkv_ptr,        # [B, T, QKV_TOTAL] bf16 (conv+silu output: [Q, K, V])
        db_ptr,         # [B, T, DB_TOTAL] bf16 ([decay_raw(H), beta_raw(H*NUM_H)])
        neg_exp_a_ptr,  # [H] float32 precomputed -exp(A_log)
        dt_bias_ptr,    # [H] float32
        out_ptr,        # [B, T, H, V] bf16
        ckpt_ptr,       # [T-1, B, H, V, K] float32 (unused when SAVE_CKPTS=False)
        T,
        H_DIM: tl.constexpr,
        QK_REP: tl.constexpr,
        Q_TOTAL: tl.constexpr,
        K_TOTAL: tl.constexpr,
        QKV_TOTAL: tl.constexpr,
        DB_TOTAL: tl.constexpr,
        V_DIM: tl.constexpr,
        K_DIM: tl.constexpr,
        NUM_H: tl.constexpr,
        Q_SCALE: tl.constexpr,
        HAS_DECAY_LB: tl.constexpr,
        DECAY_LB: tl.constexpr,
        BLOCK_V: tl.constexpr,
        SAVE_CKPTS: tl.constexpr,
    ):
        """Fused GDP gate + L2-norm + repeat_interleave + recurrent update + BF16 store.
        Eliminates ~14 tiny PyTorch elementwise/norm/cast kernels per GDP layer (448 kernels/step)."""
        bh = tl.program_id(0)
        pv = tl.program_id(1)
        b = bh // H_DIM
        head = bh % H_DIM
        h_qk = head // QK_REP

        offs_v = pv * BLOCK_V + tl.arange(0, BLOCK_V)
        offs_k = tl.arange(0, K_DIM)
        mask_v = offs_v < V_DIM

        neg_a = tl.load(neg_exp_a_ptr + head)
        dt_b = tl.load(dt_bias_ptr + head)

        ssm_base = ssm_ptr + bh * (V_DIM * K_DIM)
        S = tl.load(
            ssm_base + offs_v[:, None] * K_DIM + offs_k[None, :],
            mask=mask_v[:, None],
            other=0.0,
        )

        for t in range(0, T):
            bt = b * T + t
            qkv_t = qkv_ptr + bt * QKV_TOTAL
            db_t = db_ptr + bt * DB_TOTAL

            decay_raw = tl.load(db_t + head).to(tl.float32)
            x_sp = decay_raw + dt_b
            sp = tl.where(x_sp > 20.0, x_sp, tl.log(1.0 + tl.exp(x_sp)))
            log_g = neg_a * sp
            if HAS_DECAY_LB:
                log_g = tl.maximum(log_g, DECAY_LB)
            g_val = tl.exp(log_g)
            S = S * g_val

            for j in tl.static_range(NUM_H):
                k_raw = tl.load(qkv_t + Q_TOTAL + (h_qk * NUM_H + j) * K_DIM + offs_k).to(tl.float32)
                k_norm = tl.maximum(tl.sqrt(tl.sum(k_raw * k_raw, axis=0)), 1e-6)
                kt = k_raw / k_norm

                vt = tl.load(
                    qkv_t + Q_TOTAL + K_TOTAL + (head * NUM_H + j) * V_DIM + offs_v,
                    mask=mask_v,
                    other=0.0,
                ).to(tl.float32)

                beta_raw = tl.load(db_t + H_DIM + head * NUM_H + j).to(tl.float32)
                bt_val = tl.sigmoid(beta_raw)

                pred = tl.sum(S * kt[None, :], axis=1)
                delta = (vt - pred) * bt_val
                S = S + delta[:, None] * kt[None, :]

            q_raw = tl.load(qkv_t + h_qk * K_DIM + offs_k).to(tl.float32)
            q_norm = tl.maximum(tl.sqrt(tl.sum(q_raw * q_raw, axis=0)), 1e-6)
            qt = (q_raw / q_norm) * Q_SCALE
            out_t = tl.sum(S * qt[None, :], axis=1)
            tl.store(out_ptr + (bt * H_DIM + head) * V_DIM + offs_v, out_t.to(tl.bfloat16), mask=mask_v)

            if SAVE_CKPTS:
                if t < T - 1:
                    c_base = ckpt_ptr + (t * tl.num_programs(0) + bh) * (V_DIM * K_DIM)
                    tl.store(
                        c_base + offs_v[:, None] * K_DIM + offs_k[None, :],
                        S,
                        mask=mask_v[:, None],
                    )

        tl.store(
            ssm_base + offs_v[:, None] * K_DIM + offs_k[None, :],
            S,
            mask=mask_v[:, None],
        )

    @triton.jit
    def _rms_norm_kernel(
        x_ptr, w_ptr, out_ptr,
        D: tl.constexpr, EPS: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        x = tl.load(x_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        var = tl.sum(x * x, axis=0) / D
        y = x * tl.rsqrt(var + EPS) * w
        tl.store(out_ptr + row * D + offs, y.to(tl.bfloat16), mask=mask)

    @triton.jit
    def _wide_read_rms_norm_kernel(
        streams_ptr,    # [N, 3*D] bf16
        f_ptr,          # [3] float32 precomputed sigmoid(read_logit)
        w_ptr,          # [D] bf16 norm weight
        out_ptr,        # [N, D] bf16
        D: tl.constexpr, EPS: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        base = streams_ptr + row * (3 * D)
        f0 = tl.load(f_ptr + 0)
        f1 = tl.load(f_ptr + 1)
        f2 = tl.load(f_ptr + 2)
        s0 = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
        s1 = tl.load(base + D + offs, mask=mask, other=0.0).to(tl.float32)
        s2 = tl.load(base + 2 * D + offs, mask=mask, other=0.0).to(tl.float32)
        mix = (f0 * s0 + f1 * s1 + f2 * s2).to(tl.bfloat16).to(tl.float32)
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        var = tl.sum(mix * mix, axis=0) / D
        y = mix * tl.rsqrt(var + EPS) * w
        tl.store(out_ptr + row * D + offs, y.to(tl.bfloat16), mask=mask)

    @triton.jit
    def _wide_write_kernel(
        streams_ptr,    # [N, 3*D] bf16 (updated in-place)
        upd_ptr,        # [N, D] bf16
        wf_ptr,         # [3] float32 precomputed 2*sigmoid(write_logit)
        rf_ptr,         # [3] float32 precomputed 1 - max_forget*sigmoid(-retention_logit)
        D: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        base = streams_ptr + row * (3 * D)
        u = tl.load(upd_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
        w0 = tl.load(wf_ptr + 0)
        w1 = tl.load(wf_ptr + 1)
        w2 = tl.load(wf_ptr + 2)
        r0 = tl.load(rf_ptr + 0)
        r1 = tl.load(rf_ptr + 1)
        r2 = tl.load(rf_ptr + 2)
        s0 = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
        s1 = tl.load(base + D + offs, mask=mask, other=0.0).to(tl.float32)
        s2 = tl.load(base + 2 * D + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(base + offs, (s0 * r0 + u * w0).to(tl.bfloat16), mask=mask)
        tl.store(base + D + offs, (s1 * r1 + u * w1).to(tl.bfloat16), mask=mask)
        tl.store(base + 2 * D + offs, (s2 * r2 + u * w2).to(tl.bfloat16), mask=mask)

    @triton.jit
    def _rms_norm_gated_kernel(
        x_ptr, g_ptr, w_ptr, out_ptr,
        D: tl.constexpr, G: tl.constexpr, EPS: tl.constexpr,
    ):
        # Grid: (N, D // G) where each program handles one group of size G (e.g. 64).
        row = tl.program_id(0)
        grp = tl.program_id(1)
        offs = grp * G + tl.arange(0, G)
        base = row * D + offs
        x = tl.load(x_ptr + base).to(tl.float32)
        g = tl.load(g_ptr + base).to(tl.float32)
        w = tl.load(w_ptr + offs).to(tl.float32)
        gated = x * (g * tl.sigmoid(g))
        var = tl.sum(gated * gated, axis=0) / G
        y = gated * tl.rsqrt(var + EPS) * w
        tl.store(out_ptr + base, y.to(tl.bfloat16))

    @triton.jit
    def _gdp_conv_silu_kernel(
        x_ptr,          # [1, T, C] bf16
        state_ptr,      # [1, C, 3] bf16 (mutated in-place)
        w_ptr,          # [C, 4] bf16
        out_ptr,        # [1, T, C] bf16
        ckpt_ptr,       # [MAX_T-1, 1, C, 3] bf16 (written when SAVE_CKPTS=True)
        C: tl.constexpr,
        T: tl.constexpr,
        SAVE_CKPTS: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK_C + tl.arange(0, BLOCK_C)
        mask = offs < C
        s0 = tl.load(state_ptr + offs * 3 + 0, mask=mask, other=0.0).to(tl.float32)
        s1 = tl.load(state_ptr + offs * 3 + 1, mask=mask, other=0.0).to(tl.float32)
        s2 = tl.load(state_ptr + offs * 3 + 2, mask=mask, other=0.0).to(tl.float32)
        w0 = tl.load(w_ptr + offs * 4 + 0, mask=mask, other=0.0).to(tl.float32)
        w1 = tl.load(w_ptr + offs * 4 + 1, mask=mask, other=0.0).to(tl.float32)
        w2 = tl.load(w_ptr + offs * 4 + 2, mask=mask, other=0.0).to(tl.float32)
        w3 = tl.load(w_ptr + offs * 4 + 3, mask=mask, other=0.0).to(tl.float32)

        for t in tl.static_range(T):
            xt = tl.load(x_ptr + t * C + offs, mask=mask, other=0.0).to(tl.float32)
            y = s0 * w0 + s1 * w1 + s2 * w2 + xt * w3
            y = y * tl.sigmoid(y)
            tl.store(out_ptr + t * C + offs, y.to(tl.bfloat16), mask=mask)
            s0 = s1
            s1 = s2
            s2 = xt
            if SAVE_CKPTS:
                if t < T - 1:
                    cbase = ckpt_ptr + t * (C * 3)
                    tl.store(cbase + offs * 3 + 0, s0.to(tl.bfloat16), mask=mask)
                    tl.store(cbase + offs * 3 + 1, s1.to(tl.bfloat16), mask=mask)
                    tl.store(cbase + offs * 3 + 2, s2.to(tl.bfloat16), mask=mask)

        tl.store(state_ptr + offs * 3 + 0, s0.to(tl.bfloat16), mask=mask)
        tl.store(state_ptr + offs * 3 + 1, s1.to(tl.bfloat16), mask=mask)
        tl.store(state_ptr + offs * 3 + 2, s2.to(tl.bfloat16), mask=mask)

    @triton.jit
    def _kv_write_kernel(
        k_new_ptr, v_new_ptr,     # [1, 1, T, D] bf16
        k_buf_ptr, v_buf_ptr,     # [1, 1, MAX_SEQ, D] bf16
        idx_k_new_ptr,            # [1, T, D_IDX] bf16 (dummy if HAS_IDX=False)
        idx_k_buf_ptr,            # [1, MAX_SEQ, D_IDX] bf16
        pos_ptr,                  # [1] int32
        T: tl.constexpr,
        D: tl.constexpr,
        D_IDX: tl.constexpr,
        HAS_IDX: tl.constexpr,
        POS_OFFSET: tl.constexpr = 0,
    ):
        t = tl.program_id(0)
        pos = tl.load(pos_ptr) + POS_OFFSET
        offs_d = tl.arange(0, D)
        kn = tl.load(k_new_ptr + t * D + offs_d)
        vn = tl.load(v_new_ptr + t * D + offs_d)
        tl.store(k_buf_ptr + (pos + t) * D + offs_d, kn)
        tl.store(v_buf_ptr + (pos + t) * D + offs_d, vn)
        if HAS_IDX:
            offs_i = tl.arange(0, D_IDX)
            ik = tl.load(idx_k_new_ptr + t * D_IDX + offs_i)
            tl.store(idx_k_buf_ptr + (pos + t) * D_IDX + offs_i, ik)

    @triton.jit
    def _mqa_flash_attn_kernel(
        q_ptr,                    # [1, H, T, D] bf16
        k_buf_ptr, v_buf_ptr,     # [1, 1, MAX_SEQ, D] bf16
        pos_ptr,                  # [1] int32 (past_len before this T-token step)
        out_ptr,                  # [1, H, T, D] bf16
        SCALE: tl.constexpr,
        T: tl.constexpr,
        D: tl.constexpr,
        BLOCK_S: tl.constexpr,
        POS_OFFSET: tl.constexpr = 0,
    ):
        head = tl.program_id(0)
        t = tl.program_id(1)
        past_len = tl.load(pos_ptr) + POS_OFFSET
        limit = past_len + t + 1

        offs_d = tl.arange(0, D)
        q = tl.load(q_ptr + (head * T + t) * D + offs_d).to(tl.float32) * SCALE

        m_i = -1.0e9
        l_i = 0.0
        acc = tl.zeros((D,), dtype=tl.float32)

        s_inner = tl.arange(0, BLOCK_S)
        s0 = 0
        while s0 < limit:
            s = s0 + s_inner
            mask_s = s < limit
            k = tl.load(k_buf_ptr + s[:, None] * D + offs_d[None, :], mask=mask_s[:, None], other=0.0).to(tl.float32)
            v = tl.load(v_buf_ptr + s[:, None] * D + offs_d[None, :], mask=mask_s[:, None], other=0.0).to(tl.float32)
            qk = tl.sum(k * q[None, :], axis=1)
            qk = tl.where(mask_s, qk, -1.0e9)
            m_blk = tl.max(qk, axis=0)
            m_new = tl.maximum(m_i, m_blk)
            alpha = tl.exp(m_i - m_new)
            p = tl.where(mask_s, tl.exp(qk - m_new), 0.0)
            acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
            l_i = l_i * alpha + tl.sum(p, axis=0)
            m_i = m_new
            s0 += BLOCK_S

        out = (acc / l_i).to(tl.bfloat16)
        tl.store(out_ptr + (head * T + t) * D + offs_d, out)

    @triton.jit
    def _dsa_indexer_score_kernel(
        q_ptr,          # [T, H_IDX, D_IDX] float32
        w_ptr,          # [T, H_IDX] float32
        k_buf_ptr,      # [MAX_SEQ, D_IDX] bf16
        pos_ptr,        # [1] int32 (used when USE_POS_PTR=True)
        out_ptr,        # [T, SEQ_CAP] float32
        PAST_LEN_VAL,   # int32 (used when USE_POS_PTR=False)
        SEQ_CAP,        # int32 number of score columns (<= k_buf length)
        H_IDX: tl.constexpr,
        D_IDX: tl.constexpr,
        BLOCK_S: tl.constexpr,
        USE_POS_PTR: tl.constexpr,
        POS_OFFSET: tl.constexpr = 0,
    ):
        pid_s = tl.program_id(0)
        t = tl.program_id(1)
        if USE_POS_PTR:
            past_len = tl.load(pos_ptr) + POS_OFFSET
        else:
            past_len = PAST_LEN_VAL
        q_pos = past_len + t

        offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
        in_bounds = offs_s < SEQ_CAP
        if pid_s * BLOCK_S > q_pos:
            tl.store(out_ptr + t * SEQ_CAP + offs_s, tl.full((BLOCK_S,), -1.0e30, dtype=tl.float32), mask=in_bounds)
        else:
            mask_s = in_bounds & (offs_s <= q_pos)
            offs_d = tl.arange(0, D_IDX)
            k = tl.load(
                k_buf_ptr + offs_s[:, None] * D_IDX + offs_d[None, :],
                mask=mask_s[:, None],
                other=0.0,
            ).to(tl.float32)

            score = tl.zeros((BLOCK_S,), dtype=tl.float32)
            for h in tl.static_range(H_IDX):
                qh = tl.load(q_ptr + (t * H_IDX + h) * D_IDX + offs_d)
                wh = tl.load(w_ptr + t * H_IDX + h)
                dot = tl.sum(k * qh[None, :], axis=1)
                score += wh * tl.maximum(dot, 0.0)

            score = tl.where(mask_s, score, -1.0e30)
            tl.store(out_ptr + t * SEQ_CAP + offs_s, score, mask=in_bounds)

    @triton.jit
    def _mqa_sparse_flash_attn_kernel(
        q_ptr,                    # [1, H, T, D] bf16
        k_buf_ptr, v_buf_ptr,     # [1, 1, MAX_SEQ, D] bf16
        topk_idx_ptr,             # [T, K_TOP] int32
        pos_ptr,                  # [1] int32 (used when USE_POS_PTR=True)
        out_ptr,                  # [1, H, T, D] bf16
        T,                        # runtime int32 query length (no JIT recompile on prefill)
        PAST_LEN_VAL,             # runtime int32 (used when USE_POS_PTR=False)
        SCALE: tl.constexpr,
        D: tl.constexpr,
        K_TOP: tl.constexpr,
        BLOCK_S: tl.constexpr,
        USE_POS_PTR: tl.constexpr,
        POS_OFFSET: tl.constexpr = 0,
    ):
        head = tl.program_id(0)
        t = tl.program_id(1)
        if USE_POS_PTR:
            past_len = tl.load(pos_ptr) + POS_OFFSET
        else:
            past_len = PAST_LEN_VAL
        limit = past_len + t + 1

        offs_d = tl.arange(0, D)
        q = tl.load(q_ptr + (head * T + t) * D + offs_d).to(tl.float32) * SCALE

        m_i = -1.0e9
        l_i = 0.0
        acc = tl.zeros((D,), dtype=tl.float32)
        s_inner = tl.arange(0, BLOCK_S)

        if limit <= K_TOP:
            # Dense fast path when active sequence fits inside top-k budget.
            s0 = 0
            while s0 < limit:
                s = s0 + s_inner
                mask_s = s < limit
                k = tl.load(k_buf_ptr + s[:, None] * D + offs_d[None, :], mask=mask_s[:, None], other=0.0).to(tl.float32)
                v = tl.load(v_buf_ptr + s[:, None] * D + offs_d[None, :], mask=mask_s[:, None], other=0.0).to(tl.float32)
                qk = tl.sum(k * q[None, :], axis=1)
                qk = tl.where(mask_s, qk, -1.0e9)
                m_blk = tl.max(qk, axis=0)
                m_new = tl.maximum(m_i, m_blk)
                alpha = tl.exp(m_i - m_new)
                p = tl.where(mask_s, tl.exp(qk - m_new), 0.0)
                acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
                l_i = l_i * alpha + tl.sum(p, axis=0)
                m_i = m_new
                s0 += BLOCK_S
        else:
            # Sparse indexed attention over K_TOP selected KV positions.
            idx_base = topk_idx_ptr + t * K_TOP
            for j0 in range(0, K_TOP, BLOCK_S):
                j = j0 + s_inner
                mask_j = j < K_TOP
                s_idx = tl.load(idx_base + j, mask=mask_j, other=0)
                mask_s = mask_j & (s_idx >= 0) & (s_idx < limit)
                safe_idx = tl.where(mask_s, s_idx, 0)
                k = tl.load(k_buf_ptr + safe_idx[:, None] * D + offs_d[None, :], mask=mask_s[:, None], other=0.0).to(tl.float32)
                v = tl.load(v_buf_ptr + safe_idx[:, None] * D + offs_d[None, :], mask=mask_s[:, None], other=0.0).to(tl.float32)
                qk = tl.sum(k * q[None, :], axis=1)
                qk = tl.where(mask_s, qk, -1.0e9)
                m_blk = tl.max(qk, axis=0)
                m_new = tl.maximum(m_i, m_blk)
                alpha = tl.exp(m_i - m_new)
                p = tl.where(mask_s, tl.exp(qk - m_new), 0.0)
                acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
                l_i = l_i * alpha + tl.sum(p, axis=0)
                m_i = m_new

        out = (acc / tl.maximum(l_i, 1e-12)).to(tl.bfloat16)
        tl.store(out_ptr + (head * T + t) * D + offs_d, out)

    @triton.jit
    def _mxfp4_grouped_gemm_kernel(
        x_ptr,          # [N_x, K] bf16
        wq_ptr,         # [E, N_out, K // 2] uint8
        ws_ptr,         # [E, N_out, K // 32] uint8 (E8M0)
        order_ptr,      # [M] int64 sorted assignment -> original flat slot
        tile_eid_ptr,   # [num_tiles] int64 expert id per tile
        tile_start_ptr, # [num_tiles] int64 start index in `order`
        tile_len_ptr,   # [num_tiles] int64 valid rows in this tile (1..BLOCK_M)
        weights_ptr,    # [M] float32 routing weight indexed by orig_slot
        out_ptr,        # [M, N_out] bf16 (Pass 1, sorted order) or float32 (Pass 2, orig order)
        N_out,
        K: tl.constexpr,
        K_HALF: tl.constexpr,
        K_SCALES: tl.constexpr,
        TOPK: tl.constexpr,
        X_PER_SLOT: tl.constexpr,
        APPLY_RELU2: tl.constexpr,
        CLAMP_SCALE: tl.constexpr,
        APPLY_WEIGHT: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_t = tl.program_id(1)

        eid = tl.load(tile_eid_ptr + pid_t).to(tl.int64)
        t_start = tl.load(tile_start_ptr + pid_t).to(tl.int64)
        t_len = tl.load(tile_len_ptr + pid_t).to(tl.int64)

        offs_m = tl.arange(0, BLOCK_M)
        mask_m = offs_m < t_len
        sorted_slot = t_start + offs_m
        orig_slot = tl.load(order_ptr + sorted_slot, mask=mask_m, other=0).to(tl.int64)
        if X_PER_SLOT:
            x_rows = sorted_slot
        else:
            x_rows = orig_slot // TOPK
        safe_x_rows = tl.where(mask_m, x_rows, 0)

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N_out

        wq_base = wq_ptr + eid * (N_out * K_HALF)
        ws_base = ws_ptr + eid * (N_out * K_SCALES)

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        j = tl.arange(0, 32)  # 2 MXFP4 scale groups = 32 packed bytes = 32 even + 32 odd weights

        for ks0 in range(0, K_SCALES, 2):
            s0_u8 = tl.load(ws_base + offs_n * K_SCALES + ks0, mask=mask_n & (ks0 < K_SCALES), other=0)
            s1_u8 = tl.load(ws_base + offs_n * K_SCALES + (ks0 + 1), mask=mask_n & ((ks0 + 1) < K_SCALES), other=0)
            s0 = (s0_u8.to(tl.int32) << 23).to(tl.float32, bitcast=True)
            s1 = (s1_u8.to(tl.int32) << 23).to(tl.float32, bitcast=True)
            scale_2d = tl.where(j[None, :] < 16, s0[:, None], s1[:, None])

            byte_col = ks0 * 16 + j
            mask_b = byte_col < K_HALF
            b_u8 = tl.load(
                wq_base + offs_n[:, None] * K_HALF + byte_col[None, :],
                mask=mask_n[:, None] & mask_b[None, :],
                other=0,
            )
            # E2M1 (2-bit mantissa) * power-of-2 E8M0 scale is 100% bit-exact in BF16!
            w_even = (_decode_e2m1(b_u8 & 0x0F) * scale_2d).to(tl.bfloat16)
            w_odd = (_decode_e2m1((b_u8 >> 4) & 0x0F) * scale_2d).to(tl.bfloat16)

            x_even = tl.load(
                x_ptr + safe_x_rows[:, None] * K + (byte_col[None, :] * 2),
                mask=mask_m[:, None] & mask_b[None, :],
                other=0.0,
            ).to(tl.bfloat16)
            x_odd = tl.load(
                x_ptr + safe_x_rows[:, None] * K + (byte_col[None, :] * 2 + 1),
                mask=mask_m[:, None] & mask_b[None, :],
                other=0.0,
            ).to(tl.bfloat16)

            acc += tl.dot(x_even, tl.trans(w_even))
            acc += tl.dot(x_odd, tl.trans(w_odd))

        out_mask = mask_m[:, None] & mask_n[None, :]
        if APPLY_RELU2:
            z = acc / CLAMP_SCALE
            ez = tl.exp(-2.0 * tl.abs(z))
            th = tl.where(z >= 0.0, (1.0 - ez) / (1.0 + ez), (ez - 1.0) / (1.0 + ez))
            clamped = (CLAMP_SCALE * th).to(tl.bfloat16).to(tl.float32)
            r = tl.maximum(clamped, 0.0)
            out_val = (r * r).to(tl.bfloat16)
            safe_out_rows = tl.where(mask_m, sorted_slot, 0)
            tl.store(out_ptr + safe_out_rows[:, None] * N_out + offs_n[None, :], out_val, mask=out_mask)
        elif APPLY_WEIGHT:
            rw = tl.load(weights_ptr + orig_slot, mask=mask_m, other=0.0)
            safe_out_rows = tl.where(mask_m, orig_slot, 0)
            tl.store(out_ptr + safe_out_rows[:, None] * N_out + offs_n[None, :], acc * rw[:, None], mask=out_mask)
        else:
            safe_out_rows = tl.where(mask_m, orig_slot, 0)
            tl.store(out_ptr + safe_out_rows[:, None] * N_out + offs_n[None, :], acc.to(tl.bfloat16), mask=out_mask)

    @triton.jit
    def _int8_lm_head_gemv_kernel(
        x_ptr,          # [M, K] bf16
        wq_ptr,         # [N_out, K] int8
        ws_ptr,         # [N_out] float32 per-row scale
        out_ptr,        # [M, N_out] bf16
        N_out,
        K: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_m = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N_out
        x_base = x_ptr + pid_m * K

        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        k_inner = tl.arange(0, BLOCK_K)
        for k0 in range(0, K, BLOCK_K):
            offs_k = k0 + k_inner
            mask_k = offs_k < K
            x_tile = tl.load(x_base + offs_k, mask=mask_k, other=0.0).to(tl.float32)
            w_tile = tl.load(
                wq_ptr + offs_n[:, None] * K + offs_k[None, :],
                mask=mask_n[:, None] & mask_k[None, :],
                other=0,
            ).to(tl.float32)
            acc += tl.sum(w_tile * x_tile[None, :], axis=1)

        s = tl.load(ws_ptr + offs_n, mask=mask_n, other=1.0)
        tl.store(out_ptr + pid_m * N_out + offs_n, (acc * s).to(tl.bfloat16), mask=mask_n)

    @triton.jit
    def _vocab_gumbel_max_kernel(
        logits_ptr,     # [T, V_local] bf16 or fp32
        rkeys_ptr,      # [T] int64 per-row 32-bit hash key
        blk_val_ptr,    # [T, NUM_BLK] float32
        blk_idx_ptr,    # [T, NUM_BLK] int64
        V_local,
        VOCAB_START,
        INV_TEMP,       # float32 (1.0 / temperature)
        NUM_BLK,
        BLOCK_V: tl.constexpr,
    ):
        t = tl.program_id(0)
        pid_v = tl.program_id(1)
        offs_v = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
        mask_v = offs_v < V_local

        lg = tl.load(logits_ptr + t * V_local + offs_v, mask=mask_v, other=-1.0e30).to(tl.float32)
        rkey = tl.load(rkeys_ptr + t).to(tl.int64)
        v_global = (VOCAB_START + offs_v).to(tl.int64)

        # Stateless Wellons/Mueller 32-bit hash in non-negative int64 (no signed overflow, >> always logical).
        h = (rkey ^ ((v_global * 0x27D4EB2D) & 0xFFFFFFFF)) & 0xFFFFFFFF
        h = ((h >> 16) ^ h) & 0xFFFFFFFF
        h = (h * 0x45D9F3B) & 0xFFFFFFFF
        h = ((h >> 16) ^ h) & 0xFFFFFFFF
        h = (h * 0x45D9F3B) & 0xFFFFFFFF
        h = ((h >> 16) ^ h) & 0xFFFFFFFF
        # 23-bit mantissa uniform in [2^-24, 1 - 2^-24]: exact in fp32, never 0.0 or 1.0.
        u = ((h >> 9).to(tl.float32) + 0.5) * (1.0 / 8388608.0)
        gumbel = -tl.log(-tl.log(u))
        score = tl.where(mask_v, lg * INV_TEMP + gumbel, -1.0e30)

        max_val = tl.max(score, axis=0)
        arg_local = tl.argmax(score, axis=0)
        g_idx = (VOCAB_START + pid_v * BLOCK_V + arg_local).to(tl.int64)
        tl.store(blk_val_ptr + t * NUM_BLK + pid_v, max_val)
        tl.store(blk_idx_ptr + t * NUM_BLK + pid_v, g_idx)


def _triton_int8_lm_head(x: torch.Tensor, w_q: torch.Tensor, w_s: torch.Tensor) -> torch.Tensor:
    """Fast Triton per-row INT8 GEMV for MTP draft `lm_head` (`[..., K]` bf16 -> `[..., V_local]` bf16)."""
    orig_shape = x.shape
    K = orig_shape[-1]
    N_out = w_q.shape[0]
    x_2d = x.contiguous().view(-1, K)
    M = x_2d.shape[0]
    out = torch.empty((M, N_out), device=x.device, dtype=torch.bfloat16)
    block_n = 8 if K >= 512 else 16
    block_k = 512 if K >= 512 else 128
    nw = 8 if K >= 512 else 4
    grid = (triton.cdiv(N_out, block_n), M)
    with torch.cuda.device(x.device):
        _int8_lm_head_gemv_kernel[grid](
            x_2d, w_q, w_s, out,
            N_out, K=K, BLOCK_N=block_n, BLOCK_K=block_k, num_warps=nw,
        )
    return out.view(*orig_shape[:-1], N_out)


def _triton_mxfp4_moe_prefill_forward(
    latent: torch.Tensor,       # [N, D_lat] bf16
    w1_q: torch.Tensor,         # [E, H_exp, D_lat // 2] uint8
    w1_s: torch.Tensor,         # [E, H_exp, D_lat // 32] uint8
    w2_q: torch.Tensor,         # [E, D_lat, H_exp // 2] uint8
    w2_s: torch.Tensor,         # [E, D_lat, H_exp // 32] uint8
    topk_ids: torch.Tensor,     # [N, K] int64
    topk_w: torch.Tensor,       # [N, K] float32
    clamp_scale: float,
) -> torch.Tensor:
    """Grouped Triton MXFP4 MoE GEMM for prefill (N >= 8): sorts assignments by expert so each
    active expert weight tile is loaded ONCE per BLOCK_M=16 tokens and multiplied via `tl.dot`."""
    N, D_lat = latent.shape
    E, H_exp = w1_q.shape[0], w1_q.shape[1]
    K_top = topk_ids.shape[1]
    M = N * K_top
    dev = latent.device
    if M == 0:
        return torch.zeros((N, D_lat), device=dev, dtype=torch.float32)

    eids_flat = topk_ids.reshape(M).contiguous()
    w_flat = topk_w.reshape(M).contiguous()
    x_c = latent.contiguous()

    # Group assignments by expert on GPU and build per-expert BLOCK_M tiles.
    block_m = 16
    block_n = 32
    order = torch.argsort(eids_flat)
    counts = torch.bincount(eids_flat, minlength=E)
    starts = torch.cumsum(counts, dim=0) - counts
    num_tiles = (counts + (block_m - 1)) // block_m
    total_tiles = int(num_tiles.sum().item())
    if total_tiles == 0:
        return torch.zeros((N, D_lat), device=dev, dtype=torch.float32)

    all_e = torch.arange(E, device=dev, dtype=torch.int64)
    tile_eid = torch.repeat_interleave(all_e, num_tiles)
    tile_starts_base = torch.repeat_interleave(starts, num_tiles)
    tile_ends = torch.repeat_interleave(starts + counts, num_tiles)
    tile_cumsum = torch.cumsum(num_tiles, dim=0) - num_tiles
    local_tile_idx = torch.arange(total_tiles, device=dev, dtype=torch.int64) - torch.repeat_interleave(tile_cumsum, num_tiles)
    tile_start = tile_starts_base + local_tile_idx * block_m
    tile_len = (tile_ends - tile_start).clamp(max=block_m)

    with torch.cuda.device(dev):
        # Pass 1: grouped w1 GEMM + fused clamped_relu2 -> [M, H_exp] bf16 (in sorted slot order)
        h = torch.empty((M, H_exp), device=dev, dtype=torch.bfloat16)
        grid1 = (triton.cdiv(H_exp, block_n), total_tiles)
        _mxfp4_grouped_gemm_kernel[grid1](
            x_c, w1_q, w1_s, order, tile_eid, tile_start, tile_len, w_flat, h,
            H_exp,
            K=D_lat, K_HALF=D_lat // 2, K_SCALES=D_lat // 32,
            TOPK=K_top, X_PER_SLOT=False,
            APPLY_RELU2=True, CLAMP_SCALE=float(clamp_scale), APPLY_WEIGHT=False,
            BLOCK_M=block_m, BLOCK_N=block_n,
            num_warps=4,
        )

        # Pass 2: grouped w2 GEMM + fused routing weight -> [M, D_lat] fp32 (in orig slot order)
        out_slots = torch.empty((M, D_lat), device=dev, dtype=torch.float32)
        grid2 = (triton.cdiv(D_lat, block_n), total_tiles)
        _mxfp4_grouped_gemm_kernel[grid2](
            h, w2_q, w2_s, order, tile_eid, tile_start, tile_len, w_flat, out_slots,
            D_lat,
            K=H_exp, K_HALF=H_exp // 2, K_SCALES=H_exp // 32,
            TOPK=K_top, X_PER_SLOT=True,
            APPLY_RELU2=False, CLAMP_SCALE=float(clamp_scale), APPLY_WEIGHT=True,
            BLOCK_M=block_m, BLOCK_N=block_n,
            num_warps=4,
        )
    return out_slots.view(N, K_top, D_lat).sum(dim=1)


def _triton_mxfp4_moe_forward(
    latent: torch.Tensor,       # [N, D_lat] bf16
    w1_q: torch.Tensor,         # [E, H_exp, D_lat // 2] uint8
    w1_s: torch.Tensor,         # [E, H_exp, D_lat // 32] uint8
    w2_q: torch.Tensor,         # [E, D_lat, H_exp // 2] uint8
    w2_s: torch.Tensor,         # [E, D_lat, H_exp // 32] uint8
    topk_ids: torch.Tensor,     # [N, K] int64
    topk_w: torch.Tensor,       # [N, K] float32
    lut: torch.Tensor,          # unused (kept for signature stability)
    clamp_scale: float,
) -> torch.Tensor:
    del lut
    N, D_lat = latent.shape
    K_top = topk_ids.shape[1]
    H_exp = w1_q.shape[1]
    M = N * K_top
    eids_flat = topk_ids.reshape(M).contiguous()
    w_flat = topk_w.reshape(M).contiguous()
    x_c = latent.contiguous()

    # Bind Triton launch to the tensor's GPU (critical for multi-GPU stages like 2x R9700 / 2x 3090).
    with torch.cuda.device(latent.device):
        # Pass 1: w1 GEMV + fused clamped_relu2 -> [M, H_exp] bf16 (RDNA4-tuned tile when D_lat >= 128)
        h = torch.empty((M, H_exp), device=latent.device, dtype=torch.bfloat16)
        block_n1 = 32 if (H_exp >= 32 and (D_lat // 32) >= 4) else 16
        block_ks1 = 4 if (D_lat // 32) >= 4 else 1
        nw1 = 2 if block_n1 == 32 else 4
        grid1 = (triton.cdiv(H_exp, block_n1), M)
        _mxfp4_active_gemv_kernel[grid1](
            x_c, w1_q, w1_s, eids_flat, w_flat, h,
            H_exp,
            K=D_lat, K_HALF=D_lat // 2, K_SCALES=D_lat // 32,
            TOPK=K_top, X_PER_SLOT=False,
            APPLY_RELU2=True, CLAMP_SCALE=float(clamp_scale), APPLY_WEIGHT=False,
            BLOCK_N=block_n1, BLOCK_KS=block_ks1,
            num_warps=nw1,
        )

        # Pass 2: w2 GEMV + fused routing weight -> [N, K_top, D_lat] fp32 -> sum(dim=1)
        out_slots = torch.empty((M, D_lat), device=latent.device, dtype=torch.float32)
        block_n2 = 8 if (H_exp // 32) >= 16 else 16
        block_ks2 = 16 if (H_exp // 32) >= 16 else (8 if (H_exp // 32) >= 8 else (4 if (H_exp // 32) >= 4 else 1))
        nw2 = 2 if block_n2 == 8 else 4
        grid2 = (triton.cdiv(D_lat, block_n2), M)
        _mxfp4_active_gemv_kernel[grid2](
            h, w2_q, w2_s, eids_flat, w_flat, out_slots,
            D_lat,
            K=H_exp, K_HALF=H_exp // 2, K_SCALES=H_exp // 32,
            TOPK=K_top, X_PER_SLOT=True,
            APPLY_RELU2=False, CLAMP_SCALE=float(clamp_scale), APPLY_WEIGHT=True,
            BLOCK_N=block_n2, BLOCK_KS=block_ks2,
            num_warps=nw2,
        )
    return out_slots.view(N, K_top, D_lat).sum(dim=1)


def _triton_gdp_forward(
    S: torch.Tensor,            # [B, H, V, K] float32 (mutated in-place)
    q_h: torch.Tensor,          # [B, T, H, K] float32
    k_h: torch.Tensor,          # [B, T, H, NUM_H, K] float32
    v_h: torch.Tensor,          # [B, T, H, NUM_H, V] float32
    g_exp: torch.Tensor,        # [B, T, H] float32
    beta: torch.Tensor,         # [B, T, H, NUM_H] float32
    save_ckpts: bool,
    ckpt_out: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    B, T, H_dim, K_dim = q_h.shape
    num_h = k_h.shape[3]
    V_dim = v_h.shape[4]
    S_c = S if S.is_contiguous() else S.contiguous()
    q_c = q_h.contiguous()
    k_c = k_h.contiguous()
    v_c = v_h.contiguous()
    g_c = g_exp.contiguous()
    b_c = beta.contiguous()
    outs = torch.empty((B, T, H_dim, V_dim), device=S_c.device, dtype=torch.float32)
    want_ckpts = bool(save_ckpts and T > 1)
    if want_ckpts:
        ckpts = ckpt_out if ckpt_out is not None else torch.empty((T - 1, B, H_dim, V_dim, K_dim), device=S_c.device, dtype=torch.float32)
    else:
        ckpts = outs
    block_v = 32 if V_dim >= 32 else 16
    grid = (B * H_dim, triton.cdiv(V_dim, block_v))
    with torch.cuda.device(S_c.device):
        _gdp_recurrent_kernel[grid](
            S_c, q_c, k_c, v_c, g_c, b_c, outs, ckpts,
            T,
            H_DIM=H_dim, V_DIM=V_dim, K_DIM=K_dim, NUM_H=num_h,
            BLOCK_V=block_v, SAVE_CKPTS=want_ckpts,
            num_warps=4,
        )
    if S_c is not S:
        S.copy_(S_c)
    return outs, (ckpts if want_ckpts else None)


def _triton_gdp_fused_forward(
    S: torch.Tensor,            # [B, H, V, K] float32 (mutated in-place)
    qkv_conv: torch.Tensor,     # [B, T, QKV_TOTAL] bf16
    db: torch.Tensor,           # [B, T, H + H*NUM_H] bf16
    neg_exp_a: torch.Tensor,    # [H] float32
    dt_bias: torch.Tensor,      # [H] float32
    *,
    h_dim: int,
    qk_rep: int,
    q_total: int,
    k_total: int,
    v_dim: int,
    k_dim: int,
    num_h: int,
    q_scale: float,
    decay_lb: Optional[float],
    save_ckpts: bool,
    ckpt_out: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    B, T, qkv_total = qkv_conv.shape
    db_total = db.shape[-1]
    S_c = S if S.is_contiguous() else S.contiguous()
    qkv_c = qkv_conv if qkv_conv.is_contiguous() else qkv_conv.contiguous()
    db_c = db if db.is_contiguous() else db.contiguous()
    outs = torch.empty((B, T, h_dim, v_dim), device=S_c.device, dtype=torch.bfloat16)
    want_ckpts = bool(save_ckpts and T > 1)
    if want_ckpts:
        ckpts = ckpt_out if ckpt_out is not None else torch.empty((T - 1, B, h_dim, v_dim, k_dim), device=S_c.device, dtype=torch.float32)
    else:
        ckpts = S_c
    block_v = 32 if v_dim >= 32 else 16
    grid = (B * h_dim, triton.cdiv(v_dim, block_v))
    with torch.cuda.device(S_c.device):
        _gdp_recurrent_fused_kernel[grid](
            S_c, qkv_c, db_c, neg_exp_a, dt_bias, outs, ckpts,
            T,
            H_DIM=h_dim, QK_REP=qk_rep, Q_TOTAL=q_total, K_TOTAL=k_total,
            QKV_TOTAL=qkv_total, DB_TOTAL=db_total,
            V_DIM=v_dim, K_DIM=k_dim, NUM_H=num_h,
            Q_SCALE=float(q_scale),
            HAS_DECAY_LB=(decay_lb is not None),
            DECAY_LB=float(decay_lb) if decay_lb is not None else -1.0e9,
            BLOCK_V=block_v, SAVE_CKPTS=want_ckpts,
            num_warps=4,
        )
    if S_c is not S:
        S.copy_(S_c)
    return outs, (ckpts if want_ckpts else None)


# ---------------------------------------------------------------------------
# Config & hybrid layer pattern parsing (matches Mistral 5 params.json)
# ---------------------------------------------------------------------------

def is_mistral5_checkpoint(model_dir: str) -> bool:
    p = Path(model_dir) / "params.json"
    if not p.is_file():
        return False
    try:
        cfg = json.loads(p.read_text(encoding="utf-8"))
        return bool(cfg.get("hybrid_layer_pattern")) and bool(
            (cfg.get("residual") or {}).get("wide_residual")
        )
    except Exception:
        return False


def parse_hybrid_layer_pattern(pattern: str) -> Tuple[list[str], list[str]]:
    mixers: list[str] = []
    ffns: list[str] = []
    for i, sym in enumerate(pattern):
        if sym == "M":
            mixers.append("linear_attention")
            ffns.append("none")
        elif sym == "*":
            mixers.append("full_attention")
            ffns.append("none")
        elif sym == "-" and ffns and ffns[-1] == "none":
            ffns[-1] = "dense"
        elif sym == "E" and ffns and ffns[-1] == "none":
            ffns[-1] = "moe"
        else:
            raise ValueError(f"Unexpected {sym!r} at {i} in hybrid_layer_pattern={pattern!r}")
    return mixers, ffns


def blocks_of_sublayers(pattern: str) -> list[int]:
    blocks: list[int] = []
    block = -1
    for sym in pattern:
        if sym in ("M", "*"):
            block += 1
        blocks.append(block)
    return blocks


@dataclass(frozen=True)
class BlockSpec:
    block_idx: int
    mixer_type: str  # "linear_attention" or "full_attention"
    ffn_type: str    # "none", "dense", or "moe"
    use_sparse: bool
    has_indexer: bool


@dataclass
class Mistral5Config:
    dim: int
    hidden_dim: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    norm_eps: float
    vocab_size: int
    max_position_embeddings: int
    hybrid_layer_pattern: str
    num_residuals: int
    max_forget: float
    clamp_scale: float
    unemb_logits_in_fp32: bool
    # GDP
    gdp_qk_heads: int
    gdp_v_heads: int
    gdp_qk_head_dim: int
    gdp_v_head_dim: int
    gdp_conv_kernel: int
    gdp_num_householder: int
    gdp_decay_lower_bound: Optional[float]
    # DSA
    dsa_topk: int
    dsa_n_heads: int
    dsa_head_dim: int
    dsa_norm_eps: float
    # MoE
    num_experts: int
    num_experts_per_tok: int
    routed_scale: float
    expert_hidden_dim: int
    num_shared_experts: int
    expert_latent_dim: int
    router_bias_space: str  # "score" or "logit"
    use_load_balancing_bias: bool
    # MTP (Multi-Token Prediction native draft head)
    has_mtp: bool
    mtp_depth: int
    mtp_norm_strategy: str
    mtp_is_moe: bool
    mtp_shortcut_moe: bool
    mtp_has_dsa: bool
    # Derived
    sublayer_blocks: list[int]
    block_specs: list[BlockSpec]

    @property
    def num_blocks(self) -> int:
        return len(self.block_specs)

    @classmethod
    def from_params(cls, raw: dict[str, Any]) -> "Mistral5Config":
        pattern = str(raw["hybrid_layer_pattern"])
        mixers, ffns = parse_hybrid_layer_pattern(pattern)
        sub_blocks = blocks_of_sublayers(pattern)

        dsa = raw.get("dsa") or {}
        sharing_raw = dsa.get("sharing")
        sharing_by_sublayer = (
            [s.strip() for s in sharing_raw.split(",")]
            if isinstance(sharing_raw, str) and sharing_raw.strip()
            else None
        )
        block_dsa_mode: list[str] = ["off"] * len(mixers)
        if sharing_by_sublayer is not None:
            for sub_i, mode in enumerate(sharing_by_sublayer):
                if sub_i < len(sub_blocks) and mode in ("full", "shared"):
                    block_dsa_mode[sub_blocks[sub_i]] = mode

        specs: list[BlockSpec] = []
        use_dsa_global = dsa.get("topk") is not None
        for b_idx, (m, f) in enumerate(zip(mixers, ffns)):
            if not use_dsa_global or m != "full_attention":
                use_sparse, has_indexer = False, False
            elif sharing_by_sublayer is not None:
                mode = block_dsa_mode[b_idx]
                use_sparse = mode in ("full", "shared")
                has_indexer = mode == "full"
            else:
                use_sparse, has_indexer = True, True
            specs.append(BlockSpec(b_idx, m, f, use_sparse, has_indexer))

        gdp = raw.get("gdp") or {}
        decay_cfg = gdp.get("decay") or {}
        moe = raw.get("moe") or {}
        wr = (raw.get("residual") or {}).get("wide_residual") or {}
        ret = wr.get("retention") or {}

        mtp = raw.get("mtp") or {}
        has_mtp = bool(mtp and int(mtp.get("n_layers", 0)) >= 1)
        mtp_dsa = mtp.get("dsa") or {}

        lb = decay_cfg.get("lower_bound")
        return cls(
            dim=int(raw["dim"]),
            hidden_dim=int(raw["hidden_dim"]),
            n_heads=int(raw["n_heads"]),
            n_kv_heads=int(raw["n_kv_heads"]),
            head_dim=int(raw["head_dim"]),
            norm_eps=float(raw.get("norm_eps", 1e-5)),
            vocab_size=int(raw["vocab_size"]),
            max_position_embeddings=int(raw.get("max_position_embeddings", 1048576)),
            hybrid_layer_pattern=pattern,
            num_residuals=int(wr.get("num_residuals", 3)),
            max_forget=float(ret.get("max_forget", 0.1)),
            clamp_scale=float(raw.get("squared_relu_tanh_clamp_scale", 16.0)),
            unemb_logits_in_fp32=bool(raw.get("unemb_logits_in_fp32", True)),
            gdp_qk_heads=int(gdp["n_qk_heads"]),
            gdp_v_heads=int(gdp["n_v_heads"]),
            gdp_qk_head_dim=int(gdp["qk_head_dim"]),
            gdp_v_head_dim=int(gdp["v_head_dim"]),
            gdp_conv_kernel=int(gdp.get("conv_kernel_size", 4)),
            gdp_num_householder=int(gdp.get("num_householder", 3)),
            gdp_decay_lower_bound=float(lb) if lb is not None else None,
            dsa_topk=int(dsa.get("topk", 2048)),
            dsa_n_heads=int(dsa.get("n_heads", 4)),
            dsa_head_dim=int(dsa.get("head_dim", 128)),
            dsa_norm_eps=float(dsa.get("norm_eps", 1e-6)),
            num_experts=int(moe.get("num_experts", 512)),
            num_experts_per_tok=int(moe.get("num_experts_per_tok", 10)),
            routed_scale=float(moe.get("routed_scale", 1.0)),
            expert_hidden_dim=int(moe.get("expert_hidden_dim", 4096)),
            num_shared_experts=int(moe.get("num_shared_experts", 1)),
            expert_latent_dim=int(moe.get("expert_latent_dim", 768)),
            router_bias_space=str(moe.get("router_bias_space", "logit")),
            use_load_balancing_bias=bool(moe.get("use_load_balancing_bias", True)),
            has_mtp=has_mtp,
            mtp_depth=int(mtp.get("depth", 3)) if has_mtp else 0,
            mtp_norm_strategy=str(mtp.get("norm_strategy", "megatron")),
            mtp_is_moe=bool(mtp.get("is_moe", True)),
            mtp_shortcut_moe=bool(mtp.get("shortcut_moe", True)),
            mtp_has_dsa=bool(mtp_dsa.get("topk")),
            sublayer_blocks=sub_blocks,
            block_specs=specs,
        )


# ---------------------------------------------------------------------------
# Portable Tekken tokenizer adapter (`tekken.json`)
# ---------------------------------------------------------------------------

class TekkenTokenizerAdapter:
    """Loads Mistral's `tekken.json` for Stage 0 chat encoding and streaming detokenization."""

    def __init__(self, model_dir: str) -> None:
        tekken_path = Path(model_dir) / "tekken.json"
        if not tekken_path.is_file():
            raise FileNotFoundError(f"Missing tekken.json in {model_dir}")
        raw = json.loads(tekken_path.read_text(encoding="utf-8"))
        cfg = raw.get("config") or {}
        self.num_special = int(cfg.get("default_num_special_tokens", 1000))
        self.special_by_str: dict[str, int] = {}
        self.special_by_id: dict[int, str] = {}
        self.control_ids: set[int] = set()
        for entry in raw.get("special_tokens") or []:
            rank = int(entry["rank"])
            tok_str = str(entry["token_str"])
            self.special_by_str[tok_str] = rank
            self.special_by_id[rank] = tok_str
            if entry.get("is_control"):
                self.control_ids.add(rank)

        self.bos_token_id = self.special_by_str.get("<s>", 1)
        self.eos_token_id = self.special_by_str.get("</s>", 2)
        self.unk_token_id = self.special_by_str.get("<unk>", 0)
        self._inst_open = self.special_by_str.get("[INST]", 3)
        self._inst_close = self.special_by_str.get("[/INST]", 4)
        self._sys_open = self.special_by_str.get("[SYSTEM_PROMPT]", 17)
        self._sys_close = self.special_by_str.get("[/SYSTEM_PROMPT]", 18)
        self._think_open = self.special_by_str.get("[THINK]", 34)
        self._think_close = self.special_by_str.get("[/THINK]", 35)
        self.chat_template = "tekken-v15"

        vocab = raw.get("vocab") or []
        self._id_to_bytes: dict[int, bytes] = {}
        mergeable_ranks: dict[bytes, int] = {}
        max_vocab = int(cfg.get("default_vocab_size", 262144)) - self.num_special
        for item in vocab[:max_vocab]:
            r = int(item["rank"])
            b = base64.b64decode(item["token_bytes"])
            self._id_to_bytes[r + self.num_special] = b
            mergeable_ranks[b] = r

        self._tiktoken_enc = None
        try:
            import tiktoken  # type: ignore

            self._tiktoken_enc = tiktoken.Encoding(
                name="tekken",
                pat_str=str(cfg.get("pattern", r".+")),
                mergeable_ranks=mergeable_ranks,
                special_tokens={},
            )
        except Exception:
            self._tiktoken_enc = None
            self._merge_ranks = mergeable_ranks

    def convert_tokens_to_ids(self, token: str) -> int:
        return self.special_by_str.get(token, self.unk_token_id)

    def _encode_bpe(self, text: str) -> list[int]:
        if not text:
            return []
        if self._tiktoken_enc is not None:
            return [r + self.num_special for r in self._tiktoken_enc.encode(text, disallowed_special=())]
        data = text.encode("utf-8")
        tokens = [bytes([b]) for b in data]
        ranks = self._merge_ranks
        while len(tokens) > 1:
            best_rank = None
            best_idx = -1
            for i in range(len(tokens) - 1):
                r = ranks.get(tokens[i] + tokens[i + 1])
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank = r
                    best_idx = i
            if best_idx < 0:
                break
            tokens[best_idx : best_idx + 2] = [tokens[best_idx] + tokens[best_idx + 1]]
        return [ranks[t] + self.num_special for t in tokens if t in ranks]

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids = self._encode_bpe(text)
        return ([self.bos_token_id] + ids) if add_special_tokens else ids

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True, clean_up_tokenization_spaces: bool = False) -> str:
        out = bytearray()
        for tid in token_ids:
            tid = int(tid)
            if tid < self.num_special:
                if skip_special_tokens and tid in self.control_ids:
                    continue
                s = self.special_by_id.get(tid)
                if s and (not skip_special_tokens or tid not in self.control_ids):
                    out.extend(s.encode("utf-8"))
            else:
                b = self._id_to_bytes.get(tid)
                if b:
                    out.extend(b)
        return out.decode("utf-8", errors="replace")

    def apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        tokenize: bool = True,
        add_generation_prompt: bool = True,
        **kwargs: Any,
    ) -> list[int]:
        ids: list[int] = [self.bos_token_id]
        sys_parts: list[str] = []
        conv: list[dict[str, Any]] = []
        for m in messages:
            role = str(m.get("role", "user")).lower()
            content = m.get("content", "")
            if isinstance(content, list):
                content = "".join(
                    str(p.get("text", "")) for p in content if isinstance(p, dict) and p.get("type") == "text"
                )
            content = str(content)
            if role == "system":
                if content:
                    sys_parts.append(content)
            else:
                conv.append({"role": role, "content": content})
        if sys_parts:
            ids.append(self._sys_open)
            ids.extend(self._encode_bpe("\n\n".join(sys_parts)))
            ids.append(self._sys_close)
        for m in conv:
            if m["role"] == "user":
                ids.append(self._inst_open)
                ids.extend(self._encode_bpe(m["content"]))
                ids.append(self._inst_close)
            elif m["role"] == "assistant":
                ids.extend(self._encode_bpe(m["content"]))
                ids.append(self.eos_token_id)
        return ids


# ---------------------------------------------------------------------------
# Low-level primitives (RMSNorm, WideResidual, ClampedReLU2, MXFP4 dequant)
# ---------------------------------------------------------------------------

def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    if _HAS_TRITON and x.device.type == "cuda" and x.dtype == torch.bfloat16:
        D = x.shape[-1]
        if D <= 8192:
            x_c = x.contiguous()
            N = x_c.numel() // D
            out = torch.empty_like(x_c)
            block_d = 1 << (D - 1).bit_length()
            with torch.cuda.device(x_c.device):
                _rms_norm_kernel[(N,)](x_c, weight, out, D=D, EPS=eps, BLOCK_D=block_d, num_warps=4)
            return out
    orig = x.dtype
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (y * weight.float()).to(orig)


def _rms_norm_gated_mamba2(
    x: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    group_size: int,
    eps: float,
) -> torch.Tensor:
    if _HAS_TRITON and x.device.type == "cuda" and x.dtype == torch.bfloat16 and (group_size & (group_size - 1)) == 0:
        D = x.shape[-1]
        x_c = x.contiguous()
        g_c = gate.contiguous()
        N = x_c.numel() // D
        out = torch.empty_like(x_c)
        with torch.cuda.device(x_c.device):
            _rms_norm_gated_kernel[(N, D // group_size)](x_c, g_c, weight, out, D=D, G=group_size, EPS=eps, num_warps=2)
        return out
    orig = x.dtype
    gated = x.float() * F.silu(gate.float())
    grouped = gated.unflatten(-1, (-1, group_size))
    normed = (grouped * torch.rsqrt(grouped.pow(2).mean(dim=-1, keepdim=True) + eps)).flatten(-2)
    return (normed * weight.float()).to(orig)


def _clamped_relu2(x: torch.Tensor, clamp_scale: float) -> torch.Tensor:
    clamped = (clamp_scale * torch.tanh(x.float() / clamp_scale)).to(x.dtype)
    return F.relu(clamped).square()


def _dequant_fp8_block_to_bf16(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    if scale.dtype == torch.uint8:
        scale_f32 = (scale.to(torch.int32) << 23).view(torch.float32)
    else:
        scale_f32 = scale.float()
    if scale_f32.ndim == 0 or scale_f32.numel() == 1:
        return (weight.float() * scale_f32).to(torch.bfloat16)
    m, n = scale_f32.shape
    bm, bn = weight.shape[0] // m, weight.shape[1] // n
    deq = weight.float().view(m, bm, n, bn) * scale_f32.view(m, 1, n, 1)
    return deq.reshape_as(weight).to(torch.bfloat16)


def _dequant_mxfp4_batched(
    w_u8: torch.Tensor,
    s_u8: torch.Tensor,
    lut: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Vectorized MXFP4 dequant for `[..., N, K//2]` uint8 + `[..., N, K//32]` E8M0 -> `[..., N, K]`."""
    prefix = w_u8.shape[:-1]
    k_half = w_u8.shape[-1]
    lo = lut[(w_u8 & 0x0F).to(torch.int64)]
    hi = lut[((w_u8 >> 4) & 0x0F).to(torch.int64)]
    unpacked = torch.stack((lo, hi), dim=-1).reshape(*prefix, s_u8.shape[-1], 32)
    scales = (s_u8.to(torch.int32) << 23).view(torch.float32)
    return (unpacked * scales.unsqueeze(-1)).reshape(*prefix, k_half * 2).to(out_dtype)


class WideResidualReadout(nn.Module):
    def __init__(self, num_residuals: int) -> None:
        super().__init__()
        self.num_residuals = num_residuals
        self.read_logit = nn.Parameter(torch.zeros(num_residuals, dtype=torch.float32), requires_grad=False)
        self._read_f: Optional[torch.Tensor] = None

    def finalize_factors(self) -> None:
        self._read_f = torch.sigmoid(self.read_logit.float()).contiguous()

    def read(self, streams: torch.Tensor) -> torch.Tensor:
        r = streams.unflatten(-1, (self.num_residuals, -1))
        f = self._read_f if self._read_f is not None else torch.sigmoid(self.read_logit.float())
        return torch.matmul(f.to(r.dtype), r)

    def read_normed(self, streams: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        if (
            _HAS_TRITON
            and self.num_residuals == 3
            and self._read_f is not None
            and streams.device.type == "cuda"
            and streams.dtype == torch.bfloat16
        ):
            D = streams.shape[-1] // 3
            if D <= 8192:
                s_c = streams.contiguous()
                N = s_c.numel() // (3 * D)
                out = torch.empty((*streams.shape[:-1], D), device=s_c.device, dtype=torch.bfloat16)
                block_d = 1 << (D - 1).bit_length()
                with torch.cuda.device(s_c.device):
                    _wide_read_rms_norm_kernel[(N,)](s_c, self._read_f, weight, out, D=D, EPS=eps, BLOCK_D=block_d, num_warps=4)
                return out
        return _rms_norm(self.read(streams), weight, eps)


class WideResidualConnection(WideResidualReadout):
    def __init__(self, num_residuals: int, max_forget: float) -> None:
        super().__init__(num_residuals)
        self.max_forget = max_forget
        self.write_logit = nn.Parameter(torch.zeros(num_residuals, dtype=torch.float32), requires_grad=False)
        self.retention_logit = nn.Parameter(torch.zeros(num_residuals, dtype=torch.float32), requires_grad=False)
        self._write_f: Optional[torch.Tensor] = None
        self._ret_f: Optional[torch.Tensor] = None

    def finalize_factors(self) -> None:
        super().finalize_factors()
        self._write_f = (2.0 * torch.sigmoid(self.write_logit.float())).contiguous()
        self._ret_f = (1.0 - self.max_forget * torch.sigmoid(-self.retention_logit.float())).contiguous()

    def write(self, streams: torch.Tensor, update: torch.Tensor) -> torch.Tensor:
        if (
            _HAS_TRITON
            and self.num_residuals == 3
            and self._write_f is not None
            and self._ret_f is not None
            and streams.device.type == "cuda"
            and streams.dtype == torch.bfloat16
        ):
            D = streams.shape[-1] // 3
            if D <= 8192:
                s_c = streams.contiguous()
                u_c = update.contiguous()
                N = s_c.numel() // (3 * D)
                block_d = 1 << (D - 1).bit_length()
                with torch.cuda.device(s_c.device):
                    _wide_write_kernel[(N,)](s_c, u_c, self._write_f, self._ret_f, D=D, BLOCK_D=block_d, num_warps=4)
                return s_c
        r = streams.unflatten(-1, (self.num_residuals, -1))
        shape = (1,) * (r.ndim - 2) + (self.num_residuals, 1)
        w = (self._write_f if self._write_f is not None else 2.0 * torch.sigmoid(self.write_logit.float())).to(r.dtype).view(shape)
        ret = (self._ret_f if self._ret_f is not None else (1.0 - self.max_forget * torch.sigmoid(-self.retention_logit.float()))).to(r.dtype).view(shape)
        return torch.addcmul(r * ret, update.to(r.dtype).unsqueeze(-2), w).flatten(-2)


def _tp_slice(t: torch.Tensor, dim: int, tp_rank: int, tp_size: int) -> torch.Tensor:
    if tp_size <= 1:
        return t
    step = t.shape[dim] // tp_size
    return t.narrow(dim, tp_rank * step, step).contiguous()


def _vocab_parallel_embed(
    ids: torch.Tensor,
    embed_tokens: torch.Tensor,
    vocab_start: int,
    vocab_local: int,
    tp_size: int,
) -> torch.Tensor:
    """Graph-safe VocabParallel embedding lookup (halves 1.6 GB embed table per GPU under TP=2)."""
    if tp_size <= 1:
        return F.embedding(ids, embed_tokens)
    mask = (ids >= vocab_start) & (ids < vocab_start + vocab_local)
    local_ids = (ids - vocab_start).clamp(0, vocab_local - 1)
    out = F.embedding(local_ids, embed_tokens) * mask.unsqueeze(-1).to(embed_tokens.dtype)
    torch.distributed.all_reduce(out)
    return out


def _mix32_int(x: int) -> int:
    """Stateless 32-bit Wellons/Mueller bijection (unsigned 32-bit in Python int)."""
    h = x & 0xFFFFFFFF
    h = ((h >> 16) ^ h) & 0xFFFFFFFF
    h = (h * 0x45D9F3B) & 0xFFFFFFFF
    h = ((h >> 16) ^ h) & 0xFFFFFFFF
    h = (h * 0x45D9F3B) & 0xFFFFFFFF
    h = ((h >> 16) ^ h) & 0xFFFFFFFF
    return h


def _row_hash_keys(eff_seed: int, base_pos: int, count: int) -> list[int]:
    s_lo = eff_seed & 0xFFFFFFFF
    s_hi = _mix32_int((eff_seed >> 32) & 0xFFFFFFFF)
    s_mix = s_lo ^ s_hi
    return [_mix32_int(s_mix ^ (((base_pos + i) * 0x9E3779B9) & 0xFFFFFFFF)) for i in range(count)]


def _vocab_parallel_argmax_from_local(
    vals: torch.Tensor,
    g_idxs: torch.Tensor,
    tp_size: int,
) -> torch.Tensor:
    """Graph-safe single-collective global argmax from per-rank `(vals [T], g_idxs [T])`."""
    if tp_size <= 1:
        return g_idxs
    T = vals.shape[0]
    # Pack (fp32 value bits, int32 global token id) into [2, T] int32 for ONE collective instead of two.
    val_bits = vals.float().contiguous().view(torch.int32)
    idx_i32 = g_idxs.to(torch.int32).contiguous()
    packed = torch.stack((val_bits, idx_i32), dim=0)  # [2, T] contiguous int32
    gathered = torch.empty((tp_size, 2, T), device=vals.device, dtype=torch.int32)
    torch.distributed.all_gather_into_tensor(gathered, packed)
    all_vals = gathered.view(torch.float32)[:, 0, :]  # [tp_size, T] zero-copy fp32 view
    all_idxs = gathered[:, 1, :].to(torch.int64)      # [tp_size, T]
    best_r = all_vals.argmax(dim=0)
    return all_idxs.gather(0, best_r.unsqueeze(0)).squeeze(0)


def _vocab_parallel_argmax(logits_local: torch.Tensor, vocab_start: int, tp_size: int) -> torch.Tensor:
    """Graph-safe exact global argmax across VocabParallel `lm_head` shards (`[T, V_local]` -> `[T]` int64)."""
    vals, idxs = logits_local.max(dim=-1)
    g_idxs = idxs + vocab_start
    return _vocab_parallel_argmax_from_local(vals, g_idxs, tp_size)


def _vocab_parallel_sample(
    local_logits_2d: torch.Tensor,
    vocab_start: int,
    tp_size: int,
    temperature: float,
    top_p: float = 1.0,
    seed: Optional[int] = None,
    base_pos: int = 0,
) -> torch.Tensor:
    """100% GPU-resident VocabParallel sampler (`[T, V_local]` -> `[T]` int64 global token IDs).

    - `temperature <= 0`: exact single-collective argmax.
    - `top_p >= 1.0` (or `<= 0.0`): exact softmax categorical draw via deterministic position-seeded
      Gumbel-max per rank + single-collective argmax (zero 262k logits gather or CPU transfer).
    - `0 < top_p < 1.0`: per-rank GPU `topk(k=1024)` + single packed `all_gather_into_tensor`
      (~8 KB/row instead of 2 MB/row) + exact GPU softmax, nucleus cutoff, and seeded inverse-CDF draw.
    """
    if temperature <= 0.0:
        return _vocab_parallel_argmax(local_logits_2d, vocab_start, tp_size)

    dev = local_logits_2d.device
    T, V_local = local_logits_2d.shape
    inv_temp = 1.0 / max(float(temperature), 1e-6)

    if seed is not None:
        eff_seed = int(seed) & 0x7FFFFFFFFFFFFFFF
    else:
        eff_seed = int.from_bytes(os.urandom(8), "little") & 0x7FFFFFFFFFFFFFFF
        if tp_size > 1:
            seed_t = torch.tensor([eff_seed], device=dev, dtype=torch.int64)
            torch.distributed.broadcast(seed_t, src=0)
            eff_seed = int(seed_t.item())

    rkeys = _row_hash_keys(eff_seed, base_pos, T)

    if top_p >= 1.0 or top_p <= 0.0:
        # Exact categorical draw via per-rank Gumbel-max + single-collective argmax.
        if _HAS_TRITON and dev.type == "cuda":
            block_v = 1024
            num_blk = triton.cdiv(V_local, block_v)
            logits_c = local_logits_2d.contiguous()
            rkeys_t = torch.tensor(rkeys, device=dev, dtype=torch.int64)
            blk_vals = torch.empty((T, num_blk), device=dev, dtype=torch.float32)
            blk_idxs = torch.empty((T, num_blk), device=dev, dtype=torch.int64)
            with torch.cuda.device(dev):
                _vocab_gumbel_max_kernel[(T, num_blk)](
                    logits_c, rkeys_t, blk_vals, blk_idxs,
                    V_local, vocab_start, float(inv_temp), num_blk,
                    BLOCK_V=block_v, num_warps=4,
                )
            best_vals, best_b = blk_vals.max(dim=-1)
            best_gidxs = blk_idxs.gather(-1, best_b.unsqueeze(-1)).squeeze(-1)
            return _vocab_parallel_argmax_from_local(best_vals, best_gidxs, tp_size)

        # Portable PyTorch fallback (MPS / CPU) using identical hash + Gumbel math.
        rkeys_t = torch.tensor(rkeys, device=dev, dtype=torch.int64).unsqueeze(1)  # [T, 1]
        v_global = torch.arange(vocab_start, vocab_start + V_local, device=dev, dtype=torch.int64).unsqueeze(0)
        h = (rkeys_t ^ ((v_global * 0x27D4EB2D) & 0xFFFFFFFF)) & 0xFFFFFFFF
        h = ((h >> 16) ^ h) & 0xFFFFFFFF
        h = (h * 0x45D9F3B) & 0xFFFFFFFF
        h = ((h >> 16) ^ h) & 0xFFFFFFFF
        h = (h * 0x45D9F3B) & 0xFFFFFFFF
        h = ((h >> 16) ^ h) & 0xFFFFFFFF
        u = ((h >> 9).to(torch.float32) + 0.5) * (1.0 / 8388608.0)
        gumbel = -torch.log(-torch.log(u))
        perturbed = local_logits_2d.float() * inv_temp + gumbel
        vals, idxs = perturbed.max(dim=-1)
        return _vocab_parallel_argmax_from_local(vals, idxs + vocab_start, tp_size)

    # Nucleus top-p < 1.0: run top-k directly on BF16 (1.8x faster than pre-casting 131k logits to FP32),
    # then cast only the k_local winners to FP32 and gather across ranks (~8 KB/row).
    k_local = min(1024, V_local)
    top_vals_raw, top_local_idx = torch.topk(local_logits_2d, k=k_local, dim=-1, largest=True, sorted=True)
    top_vals = top_vals_raw.float()
    top_global_idx = top_local_idx + vocab_start

    if tp_size > 1:
        val_bits = top_vals.contiguous().view(torch.int32)
        idx_i32 = top_global_idx.to(torch.int32).contiguous()
        packed = torch.stack((val_bits, idx_i32), dim=0)  # [2, T, k_local] int32
        gathered = torch.empty((tp_size, 2, T, k_local), device=dev, dtype=torch.int32)
        torch.distributed.all_gather_into_tensor(gathered, packed)
        cand_vals = gathered.view(torch.float32)[:, 0, :, :].transpose(0, 1).reshape(T, tp_size * k_local)
        cand_ids = gathered[:, 1, :, :].transpose(0, 1).reshape(T, tp_size * k_local).to(torch.int64)
        sorted_vals, order = torch.sort(cand_vals, dim=-1, descending=True)
        sorted_ids = cand_ids.gather(-1, order)
    else:
        sorted_vals = top_vals
        sorted_ids = top_global_idx

    scaled = sorted_vals * inv_temp
    scaled = scaled - scaled.max(dim=-1, keepdim=True).values
    probs = torch.softmax(scaled, dim=-1)
    cum = torch.cumsum(probs, dim=-1)
    keep = (cum - probs) < float(top_p)
    keep[:, 0] = True
    masked_probs = torch.where(keep, probs, torch.zeros_like(probs))
    masked_probs = masked_probs / masked_probs.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    cdf = torch.cumsum(masked_probs, dim=-1)
    cdf[:, -1] = 1.0

    u_vals = [((_mix32_int(rk ^ 0xA5A55A5A) >> 9) + 0.5) / 8388608.0 for rk in rkeys]
    u_row = torch.tensor(u_vals, device=dev, dtype=torch.float32).unsqueeze(-1)  # [T, 1]
    pick = (cdf <= u_row).sum(dim=-1, keepdim=True).clamp(max=cdf.shape[-1] - 1)
    return sorted_ids.gather(-1, pick).squeeze(-1)


def _vocab_parallel_gather_logits(logits_local: torch.Tensor, tp_size: int) -> torch.Tensor:
    """Gather `[1, T, V_local]` shards into full `[1, T, V]` FP32 logits (debug/fallback utility)."""
    if tp_size <= 1:
        return logits_local.float()
    _, T, v_local = logits_local.shape
    gathered = torch.empty((tp_size, T, v_local), device=logits_local.device, dtype=logits_local.dtype)
    torch.distributed.all_gather_into_tensor(gathered, logits_local[0].contiguous())
    return gathered.transpose(0, 1).reshape(1, T, tp_size * v_local).float()


# ---------------------------------------------------------------------------
# Mixers: GDP (Gated Delta Product) & Sparse MQA (DSA)
# ---------------------------------------------------------------------------

class Mistral5GDPAttention(nn.Module):
    def __init__(self, cfg: Mistral5Config, tp_rank: int = 0, tp_size: int = 1) -> None:
        super().__init__()
        self.tp_rank = tp_rank
        self.tp_size = tp_size
        self.dim = cfg.dim
        self.n_qk_heads = cfg.gdp_qk_heads // tp_size
        self.n_v_heads = cfg.gdp_v_heads // tp_size
        self.qk_dim = cfg.gdp_qk_head_dim
        self.v_dim = cfg.gdp_v_head_dim
        self.conv_k = cfg.gdp_conv_kernel
        self.num_h = cfg.gdp_num_householder
        self.decay_lb = cfg.gdp_decay_lower_bound
        self.eps = cfg.norm_eps
        self.q_scale = self.qk_dim ** -0.5

        self.q_total = self.n_qk_heads * self.qk_dim
        self.k_total = self.n_qk_heads * self.num_h * self.qk_dim
        self.v_total = self.n_v_heads * self.num_h * self.v_dim
        self.qkv_total = self.q_total + self.k_total + self.v_total
        self.out_dim = self.n_v_heads * self.v_dim

        # Raw weights populated during load, then fused by `finalize_weights()`.
        self.wq: Optional[torch.Tensor] = None
        self.wk: Optional[torch.Tensor] = None
        self.wv: Optional[torch.Tensor] = None
        self.wo_gate: Optional[torch.Tensor] = None
        self.wo: Optional[torch.Tensor] = None
        self.w_decay: Optional[torch.Tensor] = None
        self.w_beta: Optional[torch.Tensor] = None
        self.q_conv1d: Optional[torch.Tensor] = None
        self.k_conv1d: Optional[torch.Tensor] = None
        self.v_conv1d: Optional[torch.Tensor] = None
        self.A_log: Optional[torch.Tensor] = None
        self.dt_bias: Optional[torch.Tensor] = None
        self.o_norm: Optional[torch.Tensor] = None

        # Fused projections (cut 6 GEMMs -> 1 GEMM and 3 conv1ds -> 1 conv1d).
        self.wqkv_gate_db: Optional[torch.Tensor] = None
        self.db_total: int = self.n_v_heads + self.n_v_heads * self.num_h
        self.qkv_conv1d: Optional[torch.Tensor] = None
        self.qkv_conv1d_2d: Optional[torch.Tensor] = None
        self.neg_exp_A: Optional[torch.Tensor] = None
        self.dt_bias_f32: Optional[torch.Tensor] = None

    def finalize_weights(self) -> None:
        assert self.wq is not None and self.wk is not None and self.wv is not None and self.wo_gate is not None
        assert self.w_decay is not None and self.w_beta is not None
        self.wqkv_gate_db = torch.cat(
            [self.wq, self.wk, self.wv, self.wo_gate, self.w_decay, self.w_beta], dim=0
        ).contiguous()
        self.wq = self.wk = self.wv = self.wo_gate = None
        self.w_decay = self.w_beta = None

        assert self.q_conv1d is not None and self.k_conv1d is not None and self.v_conv1d is not None
        self.qkv_conv1d_2d = torch.cat([self.q_conv1d, self.k_conv1d, self.v_conv1d], dim=0).contiguous()
        self.qkv_conv1d = self.qkv_conv1d_2d.unsqueeze(1).contiguous()
        self.q_conv1d = self.k_conv1d = self.v_conv1d = None

        assert self.A_log is not None and self.dt_bias is not None
        self.neg_exp_A = -torch.exp(self.A_log.float()).contiguous()
        self.dt_bias_f32 = self.dt_bias.float().contiguous()

    def forward(self, x: torch.Tensor, state_slot: dict[str, Any], past_len: int = 0, graph_mode: bool = False) -> torch.Tensor:
        B, T, _ = x.shape
        dev = x.device
        dtype = x.dtype
        K_prev = self.conv_k - 1

        # 1 fused GEMM instead of 6 (reads x once!).
        qkv_gate_db = F.linear(x, self.wqkv_gate_db)
        qkv_raw, gate, db = qkv_gate_db.split([self.qkv_total, self.out_dim, self.db_total], dim=-1)

        if "conv_qkv" not in state_slot:
            state_slot["conv_qkv"] = torch.zeros(B, self.qkv_total, K_prev, device=dev, dtype=dtype)
            state_slot["ssm"] = torch.zeros(B, self.n_v_heads, self.v_dim, self.qk_dim, device=dev, dtype=torch.float32)

        prev_conv = state_slot["conv_qkv"]
        save_ckpts = (1 < T <= 16)

        if graph_mode and _HAS_TRITON and B == 1 and self.conv_k == 4 and dtype == torch.bfloat16:
            # Graph-safe in-place fused conv1d + SiLU + static checkpoint write (zero allocations).
            qkv_raw_c = qkv_raw.contiguous()
            qkv_conv = torch.empty_like(qkv_raw_c)
            ckpt_conv_buf = state_slot.get("ckpt_conv_buf") if T > 1 else qkv_conv
            with torch.cuda.device(dev):
                _gdp_conv_silu_kernel[(triton.cdiv(self.qkv_total, 256),)](
                    qkv_raw_c, prev_conv, self.qkv_conv1d_2d, qkv_conv, ckpt_conv_buf,
                    C=self.qkv_total, T=T, SAVE_CKPTS=bool(T > 1), BLOCK_C=256, num_warps=4,
                )
            full = None
        else:
            # Single fused causal depthwise conv1d + SiLU across all of Q, K, V.
            x_ct = qkv_raw.transpose(1, 2)  # [B, C, T]
            full = torch.cat([prev_conv, x_ct], dim=-1)  # [B, C, K_prev + T]
            if "ckpt_conv_buf" in state_slot:
                # Preserve static tensor identity for CUDA/HIP Graph capture buffers!
                prev_conv.copy_(full[:, :, -K_prev:])
            else:
                state_slot["conv_qkv"] = full[:, :, -K_prev:].contiguous()
            if T == 1:
                y = (full * self.qkv_conv1d_2d).sum(dim=-1, keepdim=True)
                qkv_conv = F.silu(y.transpose(1, 2))
            else:
                qkv_conv = F.silu(F.conv1d(full, self.qkv_conv1d, groups=self.qkv_total).transpose(1, 2))

        S = state_slot["ssm"]  # [B, H, V, K] float32

        if _HAS_TRITON and dev.type == "cuda" and dtype == torch.bfloat16 and (self.qk_dim & (self.qk_dim - 1)) == 0:
            qk_rep = self.n_v_heads // self.n_qk_heads
            assert self.neg_exp_A is not None and self.dt_bias_f32 is not None
            if graph_mode:
                ckpt_ssm_buf = state_slot.get("ckpt_ssm_buf") if T > 1 else None
                outs, _ = _triton_gdp_fused_forward(
                    S, qkv_conv, db, self.neg_exp_A, self.dt_bias_f32,
                    h_dim=self.n_v_heads, qk_rep=qk_rep, q_total=self.q_total, k_total=self.k_total,
                    v_dim=self.v_dim, k_dim=self.qk_dim, num_h=self.num_h, q_scale=self.q_scale,
                    decay_lb=self.decay_lb, save_ckpts=(T > 1), ckpt_out=ckpt_ssm_buf,
                )
                out_flat = outs.reshape(B, T, self.out_dim)
            else:
                outs, ckpt_ssm = _triton_gdp_fused_forward(
                    S, qkv_conv, db, self.neg_exp_A, self.dt_bias_f32,
                    h_dim=self.n_v_heads, qk_rep=qk_rep, q_total=self.q_total, k_total=self.k_total,
                    v_dim=self.v_dim, k_dim=self.qk_dim, num_h=self.num_h, q_scale=self.q_scale,
                    decay_lb=self.decay_lb, save_ckpts=save_ckpts,
                )
                state_slot["ssm"] = S
                if ckpt_ssm is not None and full is not None:
                    ckpts: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
                    for t in range(T - 1):
                        end_col = K_prev + t + 1
                        ckpts[past_len + t + 1] = (full[:, :, end_col - K_prev : end_col].clone(), ckpt_ssm[t])
                    state_slot["ckpts"] = ckpts
                else:
                    state_slot.pop("ckpts", None)
                out_flat = outs.reshape(B, T, self.out_dim)
        else:
            q, k, v = qkv_conv.split([self.q_total, self.k_total, self.v_total], dim=-1)
            decay_raw, beta_raw = db.float().split([self.n_v_heads, self.n_v_heads * self.num_h], dim=-1)
            # Decay & beta in FP32.
            log_g = self.neg_exp_A * F.softplus(decay_raw + self.dt_bias)
            if self.decay_lb is not None:
                log_g = torch.clamp(log_g, min=self.decay_lb)
            g_exp = torch.exp(log_g)  # [B, T, H_v]
            beta = torch.sigmoid(beta_raw).view(B, T, self.n_v_heads, self.num_h)

            q_h = F.normalize(q.float().view(B, T, self.n_qk_heads, self.qk_dim), p=2, dim=-1, eps=1e-6) * self.q_scale
            k_h = F.normalize(k.float().view(B, T, self.n_qk_heads, self.num_h, self.qk_dim), p=2, dim=-1, eps=1e-6)
            v_h = v.float().view(B, T, self.n_v_heads, self.num_h, self.v_dim)

            if self.n_qk_heads != self.n_v_heads:
                rep = self.n_v_heads // self.n_qk_heads
                q_h = q_h.repeat_interleave(rep, dim=2)
                k_h = k_h.repeat_interleave(rep, dim=2)

            if _HAS_TRITON and dev.type == "cuda" and (self.qk_dim & (self.qk_dim - 1)) == 0:
                if graph_mode:
                    ckpt_ssm_buf = state_slot.get("ckpt_ssm_buf") if T > 1 else None
                    outs, _ = _triton_gdp_forward(S, q_h, k_h, v_h, g_exp, beta, save_ckpts=(T > 1), ckpt_out=ckpt_ssm_buf)
                    out_flat = outs.to(dtype).reshape(B, T, self.out_dim)
                else:
                    outs, ckpt_ssm = _triton_gdp_forward(S, q_h, k_h, v_h, g_exp, beta, save_ckpts)
                    state_slot["ssm"] = S
                    if ckpt_ssm is not None and full is not None:
                        ckpts = {}
                        for t in range(T - 1):
                            end_col = K_prev + t + 1
                            ckpts[past_len + t + 1] = (full[:, :, end_col - K_prev : end_col].clone(), ckpt_ssm[t])
                        state_slot["ckpts"] = ckpts
                    else:
                        state_slot.pop("ckpts", None)
                    out_flat = outs.to(dtype).reshape(B, T, self.out_dim)
            elif T == 1:
                # Fast T=1 decode path using direct batched matmul (no einsum overhead).
                S = S * g_exp[:, 0, :, None, None]
                for h in range(self.num_h):
                    kt = k_h[:, 0, :, h, :]  # [B, H, K]
                    vt = v_h[:, 0, :, h, :]  # [B, H, V]
                    bt = beta[:, 0, :, h].unsqueeze(-1)  # [B, H, 1]
                    pred = torch.matmul(S, kt.unsqueeze(-1)).squeeze(-1)
                    delta = (vt - pred) * bt
                    S = S + delta.unsqueeze(-1) * kt.unsqueeze(-2)
                out_step = torch.matmul(S, q_h[:, 0].unsqueeze(-1)).squeeze(-1)  # [B, H, V]
                state_slot["ssm"] = S
                state_slot.pop("ckpts", None)
                out_flat = out_step.to(dtype).reshape(B, 1, self.out_dim)
            else:
                outs = torch.empty(B, T, self.n_v_heads, self.v_dim, device=dev, dtype=torch.float32)
                ckpts = {} if save_ckpts else None
                for t in range(T):
                    S = S * g_exp[:, t, :, None, None]
                    for h in range(self.num_h):
                        kt = k_h[:, t, :, h, :]
                        vt = v_h[:, t, :, h, :]
                        bt = beta[:, t, :, h].unsqueeze(-1)
                        pred = torch.matmul(S, kt.unsqueeze(-1)).squeeze(-1)
                        delta = (vt - pred) * bt
                        S = S + delta.unsqueeze(-1) * kt.unsqueeze(-2)
                    outs[:, t] = torch.matmul(S, q_h[:, t].unsqueeze(-1)).squeeze(-1)
                    if ckpts is not None and t < T - 1:
                        end_col = K_prev + t + 1
                        ckpts[past_len + t + 1] = (full[:, :, end_col - K_prev : end_col].clone(), S.clone())
                state_slot["ssm"] = S
                if ckpts is not None:
                    state_slot["ckpts"] = ckpts
                else:
                    state_slot.pop("ckpts", None)
                out_flat = outs.to(dtype).reshape(B, T, self.out_dim)

        normed = _rms_norm_gated_mamba2(out_flat, gate, self.o_norm, self.v_dim, self.eps)
        out = F.linear(normed, self.wo)
        if self.tp_size > 1:
            torch.distributed.all_reduce(out)
        return out


class Mistral5Indexer(nn.Module):
    """Exact DSA Lightning Indexer for selecting top-k KV positions when seq_len > topk."""

    def __init__(self, cfg: Mistral5Config) -> None:
        super().__init__()
        self.n_heads = cfg.dsa_n_heads
        self.head_dim = cfg.dsa_head_dim
        self.topk = cfg.dsa_topk
        self.eps = cfg.dsa_norm_eps
        self.weights_scale = (self.head_dim ** -0.5) * (self.n_heads ** -0.5)

        self.q_input_norm_w: Optional[torch.Tensor] = None
        self.q_input_norm_b: Optional[torch.Tensor] = None
        self.wq_b: Optional[torch.Tensor] = None
        self.wk: Optional[torch.Tensor] = None
        self.weights_proj: Optional[torch.Tensor] = None
        self.k_norm_w: Optional[torch.Tensor] = None
        self.k_norm_b: Optional[torch.Tensor] = None

    def score_and_select_graph(
        self,
        x: torch.Tensor,
        ik_buf: torch.Tensor,
        graph_pos: torch.Tensor,
        graph_pos_offset: int = 0,
    ) -> torch.Tensor:
        """Graph-safe Triton DSA indexer scoring over static BF16 `ik_buf` (`[1, max_seq, D_idx]`)."""
        _, T, D = x.shape
        max_seq = int(ik_buf.shape[1])
        q_in = F.layer_norm(x.float(), (D,), self.q_input_norm_w.float(), self.q_input_norm_b.float(), self.eps).to(x.dtype)
        q = F.linear(q_in, self.wq_b).view(T, self.n_heads, self.head_dim).float().contiguous()
        w = (F.linear(x, self.weights_proj).float() * self.weights_scale).view(T, self.n_heads).contiguous()
        scores = torch.empty((T, max_seq), device=x.device, dtype=torch.float32)
        with torch.cuda.device(x.device):
            _dsa_indexer_score_kernel[(triton.cdiv(max_seq, 64), T)](
                q, w, ik_buf[0], graph_pos, scores,
                0, max_seq,
                H_IDX=self.n_heads, D_IDX=self.head_dim, BLOCK_S=64,
                USE_POS_PTR=True, POS_OFFSET=graph_pos_offset, num_warps=4,
            )
        _, topk_idx = torch.topk(scores, k=self.topk, dim=-1, sorted=False)
        return topk_idx.to(torch.int32).contiguous()

    def score_and_select(
        self,
        x: torch.Tensor,
        state_slot: dict[str, Any],
        past_len: int,
    ) -> Optional[torch.Tensor]:
        B, T, D = x.shape
        total_len = past_len + T
        k_raw = F.linear(x, self.wk)
        k = F.layer_norm(k_raw.float(), (self.head_dim,), self.k_norm_w.float(), self.k_norm_b.float(), self.eps).to(x.dtype)

        # Pre-allocated growable indexer K-cache (no per-token torch.cat).
        buf = state_slot.get("idx_k_buf")
        if buf is None or buf.shape[1] < total_len:
            new_cap = max(total_len, 256 if buf is None else buf.shape[1] * 2)
            new_buf = torch.empty(B, new_cap, self.head_dim, device=x.device, dtype=x.dtype)
            if buf is not None and past_len > 0:
                new_buf[:, :past_len].copy_(buf[:, :past_len])
            buf = new_buf
            state_slot["idx_k_buf"] = buf
        buf[:, past_len:total_len].copy_(k)
        state_slot["idx_k_len"] = total_len

        if total_len <= self.topk:
            return None

        q_in = F.layer_norm(x.float(), (D,), self.q_input_norm_w.float(), self.q_input_norm_b.float(), self.eps).to(x.dtype)
        q = F.linear(q_in, self.wq_b).view(B, T, self.n_heads, self.head_dim).float()
        w = F.linear(x, self.weights_proj).float() * self.weights_scale

        # Fast Triton path on CUDA/ROCm: reads BF16 `buf` directly (zero full-cache FP32 copy!).
        if (
            _HAS_TRITON
            and x.device.type == "cuda"
            and x.dtype == torch.bfloat16
            and B == 1
            and (self.head_dim & (self.head_dim - 1)) == 0
        ):
            q_c = q[0].contiguous()
            w_c = w[0].contiguous()
            out_i32 = torch.empty((1, T, self.topk), device=x.device, dtype=torch.int32)
            chunk = 64
            with torch.cuda.device(x.device):
                for start in range(0, T, chunk):
                    end = min(T, start + chunk)
                    tc = end - start
                    scores = torch.empty((tc, total_len), device=x.device, dtype=torch.float32)
                    _dsa_indexer_score_kernel[(triton.cdiv(total_len, 64), tc)](
                        q_c[start:end], w_c[start:end], buf[0], buf, scores,
                        past_len + start, total_len,
                        H_IDX=self.n_heads, D_IDX=self.head_dim, BLOCK_S=64,
                        USE_POS_PTR=False, num_warps=4,
                    )
                    _, topk_idx = torch.topk(scores, k=self.topk, dim=-1, sorted=False)
                    out_i32[0, start:end] = topk_idx.to(torch.int32)
            return out_i32

        # Portable tiled fallback (MPS / CPU / B > 1) avoiding full-cache FP32 materialization.
        out_indices = torch.empty(B, T, self.topk, device=x.device, dtype=torch.long)
        chunk = 64
        k_chunk = 2048
        k_pos = torch.arange(total_len, device=x.device)
        for start in range(0, T, chunk):
            end = min(T, start + chunk)
            qc = q[:, start:end]
            wc = w[:, start:end]
            scores = torch.empty(B, end - start, total_len, device=x.device, dtype=torch.float32)
            for s0 in range(0, total_len, k_chunk):
                s1 = min(total_len, s0 + k_chunk)
                kf = buf[:, s0:s1].float()
                dots = torch.einsum("bchd,bsd->bchs", qc, kf)
                scores[:, :, s0:s1] = torch.einsum("bch,bchs->bcs", wc, F.relu(dots))
            q_pos = torch.arange(past_len + start, past_len + end, device=x.device)
            scores = scores.masked_fill(~(k_pos[None, :] <= q_pos[:, None])[None, :, :], float("-inf"))
            _, topk_idx = torch.topk(scores, k=self.topk, dim=-1, sorted=False)
            out_indices[:, start:end] = topk_idx
        return out_indices


class Mistral5SparseMQA(nn.Module):
    """Mistral 5 NoPE Multi-Query Attention (`n_kv_heads=1`) + optional DSA sparse topk=2048."""

    def __init__(self, cfg: Mistral5Config, has_indexer: bool, tp_rank: int = 0, tp_size: int = 1) -> None:
        super().__init__()
        self.tp_rank = tp_rank
        self.tp_size = tp_size
        self.n_heads = cfg.n_heads // tp_size
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.q_size = self.n_heads * self.head_dim
        self.kv_size = self.n_kv_heads * self.head_dim
        self.scale = self.head_dim ** -0.5
        self.indexer = Mistral5Indexer(cfg) if has_indexer else None

        self.wq: Optional[torch.Tensor] = None
        self.wk: Optional[torch.Tensor] = None
        self.wv: Optional[torch.Tensor] = None
        self.wo: Optional[torch.Tensor] = None
        self.wqkv: Optional[torch.Tensor] = None

    def finalize_weights(self) -> None:
        assert self.wq is not None and self.wk is not None and self.wv is not None
        self.wqkv = torch.cat([self.wq, self.wk, self.wv], dim=0).contiguous()
        self.wq = self.wk = self.wv = None

    def forward(
        self,
        x: torch.Tensor,
        state_slot: dict[str, Any],
        graph_pos: Optional[torch.Tensor] = None,
        graph_pos_offset: int = 0,
        graph_sparse: bool = False,
    ) -> torch.Tensor:
        B, T, _ = x.shape
        qkv = F.linear(x, self.wqkv)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        if graph_pos is not None and _HAS_TRITON and B == 1 and self.n_kv_heads == 1 and x.dtype == torch.bfloat16:
            # Graph-safe static KV/indexer write + Triton FlashMQA (dense <= topk or sparse > topk).
            q_c = q.contiguous()
            k_c = k.contiguous()
            v_c = v.contiguous()
            k_buf = state_slot["k_buf"]
            v_buf = state_slot["v_buf"]
            has_idx = self.indexer is not None and "idx_k_buf" in state_slot
            if has_idx:
                idx = self.indexer
                assert idx is not None
                k_raw = F.linear(x, idx.wk)
                ik_new = F.layer_norm(k_raw.float(), (idx.head_dim,), idx.k_norm_w.float(), idx.k_norm_b.float(), idx.eps).to(x.dtype).contiguous()
                ik_buf = state_slot["idx_k_buf"]
                d_idx = idx.head_dim
            else:
                ik_new = k_c
                ik_buf = k_buf
                d_idx = 1
            out = torch.empty_like(q_c)
            with torch.cuda.device(x.device):
                _kv_write_kernel[(T,)](
                    k_c, v_c, k_buf, v_buf, ik_new, ik_buf, graph_pos,
                    T=T, D=self.head_dim, D_IDX=d_idx, HAS_IDX=has_idx, POS_OFFSET=graph_pos_offset,
                )
                if (
                    graph_sparse
                    and has_idx
                    and self.indexer is not None
                    and (self.indexer.head_dim & (self.indexer.head_dim - 1)) == 0
                ):
                    topk_i32 = self.indexer.score_and_select_graph(x, ik_buf, graph_pos, graph_pos_offset=graph_pos_offset)
                    _mqa_sparse_flash_attn_kernel[(self.n_heads, T)](
                        q_c, k_buf, v_buf, topk_i32, graph_pos, out,
                        T, 0,
                        SCALE=self.scale, D=self.head_dim, K_TOP=self.indexer.topk,
                        BLOCK_S=64, USE_POS_PTR=True, POS_OFFSET=graph_pos_offset, num_warps=4,
                    )
                else:
                    _mqa_flash_attn_kernel[(self.n_heads, T)](
                        q_c, k_buf, v_buf, graph_pos, out,
                        SCALE=self.scale, T=T, D=self.head_dim, BLOCK_S=64, POS_OFFSET=graph_pos_offset, num_warps=4,
                    )
            out = out.transpose(1, 2).reshape(B, T, self.q_size)
            proj = F.linear(out, self.wo)
            if self.tp_size > 1:
                torch.distributed.all_reduce(proj)
            return proj

        past_len = int(state_slot.get("kv_len", 0))
        total_len = past_len + T

        # Pre-allocated growable KV cache (eliminates per-token torch.cat copies).
        k_buf = state_slot.get("k_buf")
        if k_buf is None or k_buf.shape[2] < total_len:
            new_cap = max(total_len, 256 if k_buf is None else k_buf.shape[2] * 2)
            new_k = torch.empty(B, self.n_kv_heads, new_cap, self.head_dim, device=x.device, dtype=x.dtype)
            new_v = torch.empty(B, self.n_kv_heads, new_cap, self.head_dim, device=x.device, dtype=x.dtype)
            if k_buf is not None and past_len > 0:
                new_k[:, :, :past_len].copy_(k_buf[:, :, :past_len])
                new_v[:, :, :past_len].copy_(state_slot["v_buf"][:, :, :past_len])
            k_buf = new_k
            state_slot["k_buf"] = k_buf
            state_slot["v_buf"] = new_v
        k_buf[:, :, past_len:total_len].copy_(k)
        state_slot["v_buf"][:, :, past_len:total_len].copy_(v)
        state_slot["kv_len"] = total_len

        k_all = k_buf[:, :, :total_len]
        v_all = state_slot["v_buf"][:, :, :total_len]

        topk_idx = self.indexer.score_and_select(x, state_slot, past_len) if self.indexer is not None else None

        if topk_idx is None:
            k_exp = k_all.expand(B, self.n_heads, total_len, self.head_dim)
            v_exp = v_all.expand(B, self.n_heads, total_len, self.head_dim)
            if T == 1:
                out = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=False, scale=self.scale)
            elif past_len == 0:
                out = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=True, scale=self.scale)
            else:
                q_pos = torch.arange(past_len, total_len, device=x.device)
                k_pos = torch.arange(total_len, device=x.device)
                out = F.scaled_dot_product_attention(q, k_exp, v_exp, attn_mask=(k_pos[None, :] <= q_pos[:, None]), scale=self.scale)
        elif _HAS_TRITON and x.device.type == "cuda" and x.dtype == torch.bfloat16 and B == 1 and self.n_kv_heads == 1:
            # Fast Triton sparse FlashMQA (eliminates per-token Python loop during eager sparse prefill/decode).
            q_c = q.contiguous()
            topk_i32 = topk_idx[0].to(torch.int32).contiguous()
            out = torch.empty_like(q_c)
            with torch.cuda.device(x.device):
                _mqa_sparse_flash_attn_kernel[(self.n_heads, T)](
                    q_c, k_buf, state_slot["v_buf"], topk_i32, k_buf, out,
                    T, past_len,
                    SCALE=self.scale, D=self.head_dim, K_TOP=int(topk_i32.shape[-1]),
                    BLOCK_S=64, USE_POS_PTR=False, num_warps=4,
                )
        else:
            # Vectorized chunked fallback (MPS / CPU / B > 1).
            k_flat = k_all[:, 0]  # [B, total_len, D]
            v_flat = v_all[:, 0]
            out = torch.empty(B, self.n_heads, T, self.head_dim, device=x.device, dtype=q.dtype)
            t_chunk = 16
            for b in range(B):
                kb = k_flat[b]
                vb = v_flat[b]
                for t0 in range(0, T, t_chunk):
                    t1 = min(T, t0 + t_chunk)
                    idx_c = topk_idx[b, t0:t1].long()  # [tc, K]
                    ks = kb[idx_c]  # [tc, K, D]
                    vs = vb[idx_c]  # [tc, K, D]
                    qt = q[b, :, t0:t1, :].transpose(0, 1)  # [tc, H, D]
                    logits = torch.matmul(qt.float(), ks.float().transpose(-1, -2)) * self.scale  # [tc, H, K]
                    q_pos_c = torch.arange(past_len + t0, past_len + t1, device=x.device).view(-1, 1, 1)
                    logits = logits.masked_fill(idx_c.unsqueeze(1) > q_pos_c, float("-inf"))
                    probs = F.softmax(logits, dim=-1).to(vs.dtype)
                    out[b, :, t0:t1, :] = torch.matmul(probs, vs).transpose(0, 1)

        out = out.transpose(1, 2).reshape(B, T, self.q_size)
        proj = F.linear(out, self.wo)
        if self.tp_size > 1:
            torch.distributed.all_reduce(proj)
        return proj


# ---------------------------------------------------------------------------
# FFNs: Dense ClampedReLU2 & Shortcut Latent MXFP4 MoE
# ---------------------------------------------------------------------------

class Mistral5DenseFFN(nn.Module):
    def __init__(self, clamp_scale: float, tp_rank: int = 0, tp_size: int = 1) -> None:
        super().__init__()
        self.tp_rank = tp_rank
        self.tp_size = tp_size
        self.clamp_scale = clamp_scale
        self.w1: Optional[torch.Tensor] = None
        self.w2: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.linear(_clamped_relu2(F.linear(x, self.w1), self.clamp_scale), self.w2)
        if self.tp_size > 1:
            torch.distributed.all_reduce(out)
        return out


_PREFETCH_STREAMS: dict[int, Any] = {}
_PREFETCH_STAGING: dict[tuple[int, int, int], dict[str, Any]] = {}


def _get_prefetch_stream(dev: torch.device) -> Any:
    idx = int(dev.index or 0)
    s = _PREFETCH_STREAMS.get(idx)
    if s is None:
        s = torch.cuda.Stream(device=dev)
        _PREFETCH_STREAMS[idx] = s
    return s


def _get_prefetch_staging(dev: torch.device, h_exp: int, d_lat: int, needed: int, max_experts: int) -> dict[str, Any]:
    key = (int(dev.index or 0), h_exp, d_lat)
    st = _PREFETCH_STAGING.get(key)
    if st is not None and st["event"] is not None:
        st["event"].synchronize()
        st["event"] = None
    if st is None or st["cap"] < needed:
        cap = min(max_experts, max(needed, 64 if st is None else st["cap"] * 2))
        st = {
            "cap": cap,
            "w1_q": torch.empty((cap, h_exp, d_lat // 2), dtype=torch.uint8, pin_memory=True),
            "w1_s": torch.empty((cap, h_exp, d_lat // 32), dtype=torch.uint8, pin_memory=True),
            "w2_q": torch.empty((cap, d_lat, h_exp // 2), dtype=torch.uint8, pin_memory=True),
            "w2_s": torch.empty((cap, d_lat, h_exp // 32), dtype=torch.uint8, pin_memory=True),
            "event": None,
        }
        _PREFETCH_STAGING[key] = st
    return st


class Mistral5LatentMoE(nn.Module):
    """Shortcut Latent MoE with fused Triton MXFP4 decode GEMV, grouped prefill GEMM,
    async TP collective overlap, and early shortcut-routing H2D offload prefetch."""

    def __init__(self, cfg: Mistral5Config, tp_rank: int = 0, tp_size: int = 1) -> None:
        super().__init__()
        self.tp_rank = tp_rank
        self.tp_size = tp_size
        self.num_experts = cfg.num_experts
        self.top_k = cfg.num_experts_per_tok
        self.routed_scale = cfg.routed_scale
        self.bias_space = cfg.router_bias_space
        self.clamp_scale = cfg.clamp_scale
        self.eps = cfg.norm_eps
        self.latent_dim = cfg.expert_latent_dim
        self.expert_hidden_dim = cfg.expert_hidden_dim // tp_size
        self._async_tp = os.environ.get("USWARM_MISTRAL5_ASYNC_TP", "0").strip().lower() not in ("0", "false", "no")

        self.shortcut_wide_residual = WideResidualReadout(cfg.num_residuals)
        self.shortcut_norm: Optional[torch.Tensor] = None
        self.gate: Optional[torch.Tensor] = None
        self.router_biases: Optional[torch.Tensor] = None
        self.down_proj: Optional[torch.Tensor] = None
        self.routed_norm: Optional[torch.Tensor] = None
        self.up_proj: Optional[torch.Tensor] = None
        self.shared_w1: Optional[torch.Tensor] = None
        self.shared_w2: Optional[torch.Tensor] = None

        self.w1_q: Optional[torch.Tensor] = None  # [E, H_exp, D_lat // 2] uint8
        self.w1_s: Optional[torch.Tensor] = None  # [E, H_exp, D_lat // 32] uint8
        self.w2_q: Optional[torch.Tensor] = None  # [E, D_lat, H_exp // 2] uint8
        self.w2_s: Optional[torch.Tensor] = None  # [E, D_lat, H_exp // 32] uint8
        self.experts_offloaded: bool = False

    def route_shortcut(self, shortcut_in: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        sc_flat = shortcut_in.reshape(-1, shortcut_in.shape[-1])  # [N, D]
        logits = F.linear(sc_flat.float(), self.gate.float())  # [N, E] FP32
        scores = torch.sigmoid(logits)
        if self.router_biases is not None:
            bias = self.router_biases.float()
            keys = (logits + bias) if self.bias_space == "logit" else (scores + bias)
        else:
            keys = scores
        topk_ids = torch.topk(keys, k=self.top_k, dim=-1).indices  # [N, K]
        topk_w = scores.gather(1, topk_ids)
        topk_w = (topk_w / topk_w.sum(dim=-1, keepdim=True)) * self.routed_scale  # [N, K]
        return sc_flat, topk_ids, topk_w

    def prefetch_routed(self, shortcut_in: torch.Tensor) -> Optional[Tuple[Any, ...]]:
        """Early shortcut routing + async H2D transfer on dedicated prefetch stream so PCIe transfers
        of offloaded MXFP4 experts overlap with attention + shared FFN + down_proj."""
        dev = shortcut_in.device
        if not self.experts_offloaded or dev.type != "cuda" or self.w1_q is None:
            return None
        sc_flat, topk_ids, topk_w = self.route_shortcut(shortcut_in)
        unique_experts, inv_ids = torch.unique(topk_ids, return_inverse=True)
        u_cnt = int(unique_experts.numel())
        if u_cnt == 0:
            return None
        idx_cpu = unique_experts.to("cpu")
        st = _get_prefetch_staging(dev, self.expert_hidden_dim, self.latent_dim, u_cnt, self.num_experts)
        torch.index_select(self.w1_q, 0, idx_cpu, out=st["w1_q"][:u_cnt])
        torch.index_select(self.w1_s, 0, idx_cpu, out=st["w1_s"][:u_cnt])
        torch.index_select(self.w2_q, 0, idx_cpu, out=st["w2_q"][:u_cnt])
        torch.index_select(self.w2_s, 0, idx_cpu, out=st["w2_s"][:u_cnt])
        pstream = _get_prefetch_stream(dev)
        with torch.cuda.device(dev), torch.cuda.stream(pstream):
            w1_q_g = st["w1_q"][:u_cnt].to(dev, non_blocking=True)
            w1_s_g = st["w1_s"][:u_cnt].to(dev, non_blocking=True)
            w2_q_g = st["w2_q"][:u_cnt].to(dev, non_blocking=True)
            w2_s_g = st["w2_s"][:u_cnt].to(dev, non_blocking=True)
            ev = pstream.record_event()
        st["event"] = ev
        return (sc_flat, topk_ids, topk_w, inv_ids, w1_q_g, w1_s_g, w2_q_g, w2_s_g, ev)

    def _run_active_experts(
        self,
        latent: torch.Tensor,
        w1_q: torch.Tensor,
        w1_s: torch.Tensor,
        w2_q: torch.Tensor,
        w2_s: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_w: torch.Tensor,
        fp4_lut: torch.Tensor,
    ) -> torch.Tensor:
        N = latent.shape[0]
        dev = latent.device
        dtype = latent.dtype
        if _HAS_TRITON and dev.type == "cuda" and dtype == torch.bfloat16:
            if N >= 8:
                return _triton_mxfp4_moe_prefill_forward(
                    latent, w1_q, w1_s, w2_q, w2_s,
                    topk_ids, topk_w, self.clamp_scale,
                )
            return _triton_mxfp4_moe_forward(
                latent, w1_q, w1_s, w2_q, w2_s,
                topk_ids, topk_w, fp4_lut, self.clamp_scale,
            )
        if N <= 4:
            # Zero-sync vectorized batched bmm (MPS / CPU / non-Triton GPUs).
            e_flat = topk_ids.reshape(-1)
            w1 = _dequant_mxfp4_batched(w1_q[e_flat], w1_s[e_flat], fp4_lut, dtype)
            w2 = _dequant_mxfp4_batched(w2_q[e_flat], w2_s[e_flat], fp4_lut, dtype)
            x_exp = latent.unsqueeze(1).expand(N, self.top_k, self.latent_dim).reshape(N * self.top_k, 1, self.latent_dim)
            h = _clamped_relu2(torch.bmm(x_exp, w1.transpose(1, 2)), self.clamp_scale)
            out_e = torch.bmm(h, w2.transpose(1, 2)).reshape(N, self.top_k, self.latent_dim).float()
            return (out_e * topk_w.unsqueeze(-1)).sum(dim=1)
        routed_acc = torch.zeros(N, self.latent_dim, device=dev, dtype=torch.float32)
        unique_experts = torch.unique(topk_ids)
        for e_id in unique_experts.tolist():
            tok_idx, slot_idx = torch.where(topk_ids == e_id)
            w1 = _dequant_mxfp4_batched(w1_q[e_id], w1_s[e_id], fp4_lut, dtype)
            w2 = _dequant_mxfp4_batched(w2_q[e_id], w2_s[e_id], fp4_lut, dtype)
            h = _clamped_relu2(F.linear(latent[tok_idx], w1), self.clamp_scale)
            out_e = F.linear(h, w2).float()
            routed_acc.index_add_(0, tok_idx, out_e * topk_w[tok_idx, slot_idx].unsqueeze(-1))
        return routed_acc

    def forward(
        self,
        ffn_in: torch.Tensor,
        shortcut_in: torch.Tensor,
        fp4_lut: torch.Tensor,
        prefetched: Optional[Tuple[Any, ...]] = None,
    ) -> torch.Tensor:
        orig_shape = ffn_in.shape
        dev = ffn_in.device
        dtype = ffn_in.dtype

        # 1. Shared expert on post-attention FFN input (TP reduction packed with routed_acc below!).
        shared_out = F.linear(_clamped_relu2(F.linear(ffn_in, self.shared_w1), self.clamp_scale), self.shared_w2)
        shared_work = None
        if self.tp_size > 1 and self._async_tp:
            shared_work = torch.distributed.all_reduce(shared_out, async_op=True)

        # 2. Router + latent down-projection on pre-attention shortcut input.
        if prefetched is not None:
            sc_flat, topk_ids, topk_w, inv_ids, w1_q_sub, w1_s_sub, w2_q_sub, w2_s_sub, h2d_ev = prefetched
            latent = F.linear(sc_flat, self.down_proj)  # [N, D_lat] — still overlapping H2D!
            cur_stream = torch.cuda.current_stream(dev)
            cur_stream.wait_event(h2d_ev)
            w1_q_sub.record_stream(cur_stream)
            w1_s_sub.record_stream(cur_stream)
            w2_q_sub.record_stream(cur_stream)
            w2_s_sub.record_stream(cur_stream)
            routed_acc = self._run_active_experts(
                latent, w1_q_sub, w1_s_sub, w2_q_sub, w2_s_sub,
                inv_ids, topk_w, fp4_lut,
            )
        else:
            sc_flat, topk_ids, topk_w = self.route_shortcut(shortcut_in)
            latent = F.linear(sc_flat, self.down_proj)  # [N, D_lat]

            # 3. Active experts dispatch (GPU-resident or synchronous CPU offload fallback).
            if not self.experts_offloaded:
                routed_acc = self._run_active_experts(
                    latent, self.w1_q, self.w1_s, self.w2_q, self.w2_s,
                    topk_ids, topk_w, fp4_lut,
                )
            else:
                unique_experts, inv_ids = torch.unique(topk_ids, return_inverse=True)
                idx_cpu = unique_experts.to("cpu")
                w1_q_sub = self.w1_q.index_select(0, idx_cpu).to(dev, non_blocking=True)
                w1_s_sub = self.w1_s.index_select(0, idx_cpu).to(dev, non_blocking=True)
                w2_q_sub = self.w2_q.index_select(0, idx_cpu).to(dev, non_blocking=True)
                w2_s_sub = self.w2_s.index_select(0, idx_cpu).to(dev, non_blocking=True)
                routed_acc = self._run_active_experts(
                    latent, w1_q_sub, w1_s_sub, w2_q_sub, w2_s_sub,
                    inv_ids, topk_w, fp4_lut,
                )

        # 4. Single packed TP all-reduce for BOTH shared_out and routed_acc (-35 RCCL collectives/step,
        #    100% HIP-Graph safe with zero async cross-stream stalls!).
        if self.tp_size > 1:
            if shared_work is not None:
                shared_work.wait()
                torch.distributed.all_reduce(routed_acc)
                routed_in = routed_acc.to(dtype)
            else:
                N_rows = routed_acc.shape[0]
                D_dim = orig_shape[-1]
                packed = torch.cat([shared_out.reshape(N_rows, D_dim), routed_acc.to(dtype)], dim=-1)
                torch.distributed.all_reduce(packed)
                shared_out = packed[:, :D_dim].reshape(orig_shape)
                routed_in = packed[:, D_dim:]
        else:
            routed_in = routed_acc.to(dtype)
        routed_normed = _rms_norm(routed_in, self.routed_norm, self.eps)
        routed_out = F.linear(routed_normed, self.up_proj).reshape(orig_shape)
        return shared_out + routed_out


# ---------------------------------------------------------------------------
# Decoder block & pipeline stage model
# ---------------------------------------------------------------------------

class Mistral5DecoderBlock(nn.Module):
    def __init__(self, cfg: Mistral5Config, spec: BlockSpec, tp_rank: int = 0, tp_size: int = 1) -> None:
        super().__init__()
        self.spec = spec
        self.eps = cfg.norm_eps
        self.device_obj = torch.device("cpu")

        self.input_layernorm: Optional[torch.Tensor] = None
        self.attn_wr = WideResidualConnection(cfg.num_residuals, cfg.max_forget)
        if spec.mixer_type == "linear_attention":
            self.mixer: nn.Module = Mistral5GDPAttention(cfg, tp_rank=tp_rank, tp_size=tp_size)
        else:
            self.mixer = Mistral5SparseMQA(cfg, has_indexer=spec.has_indexer, tp_rank=tp_rank, tp_size=tp_size)

        self.post_attn_layernorm: Optional[torch.Tensor] = None
        self.ffn_wr: Optional[WideResidualConnection] = None
        self.mlp: Optional[nn.Module] = None
        if spec.ffn_type != "none":
            self.ffn_wr = WideResidualConnection(cfg.num_residuals, cfg.max_forget)
            if spec.ffn_type == "moe":
                self.mlp = Mistral5LatentMoE(cfg, tp_rank=tp_rank, tp_size=tp_size)
            else:
                self.mlp = Mistral5DenseFFN(cfg.clamp_scale, tp_rank=tp_rank, tp_size=tp_size)

    def finalize_weights(self) -> None:
        self.attn_wr.finalize_factors()
        if self.ffn_wr is not None:
            self.ffn_wr.finalize_factors()
        if isinstance(self.mlp, Mistral5LatentMoE):
            self.mlp.shortcut_wide_residual.finalize_factors()
        if isinstance(self.mixer, (Mistral5GDPAttention, Mistral5SparseMQA)):
            self.mixer.finalize_weights()

    def forward(
        self,
        streams: torch.Tensor,
        state_slot: dict[str, Any],
        fp4_lut: torch.Tensor,
        past_len: int = 0,
        graph_pos: Optional[torch.Tensor] = None,
        graph_sparse: bool = False,
    ) -> torch.Tensor:
        # 1. Pre-mixer wide reads (Shortcut MoE reads streams BEFORE mixer writes!).
        attn_in = self.attn_wr.read_normed(streams, self.input_layernorm, self.eps)
        shortcut_in = None
        prefetched = None
        if isinstance(self.mlp, Mistral5LatentMoE):
            shortcut_in = self.mlp.shortcut_wide_residual.read_normed(streams, self.mlp.shortcut_norm, self.eps)
            if self.mlp.experts_offloaded and graph_pos is None:
                prefetched = self.mlp.prefetch_routed(shortcut_in)

        # 2. Mixer + write back to wide residual streams (overlaps offloaded MoE H2D prefetch!).
        if isinstance(self.mixer, Mistral5GDPAttention):
            mixer_out = self.mixer(attn_in, state_slot, past_len=past_len, graph_mode=(graph_pos is not None))
        else:
            mixer_out = self.mixer(attn_in, state_slot, graph_pos=graph_pos, graph_sparse=graph_sparse)
        streams = self.attn_wr.write(streams, mixer_out)

        # 3. FFN / Shortcut MoE + write back.
        if self.mlp is not None:
            assert self.ffn_wr is not None
            ffn_in = self.ffn_wr.read_normed(streams, self.post_attn_layernorm, self.eps)
            if isinstance(self.mlp, Mistral5LatentMoE):
                assert shortcut_in is not None
                ffn_out = self.mlp(ffn_in, shortcut_in, fp4_lut, prefetched=prefetched)
            else:
                ffn_out = self.mlp(ffn_in)
            streams = self.ffn_wr.write(streams, ffn_out)
        return streams


def _map_subname(rest: str) -> str:
    m = _CONN_RE.match(rest)
    if m is not None:
        branch, kind = m.groups()
        if branch == "attention":
            return f"attn_wr.{kind}_logit"
        if branch == "ffn":
            return f"ffn_wr.{kind}_logit"
        return f"mlp.shortcut_wide_residual.{kind}_logit"
    if rest.startswith("attention_norm."):
        return "input_layernorm." + rest.removeprefix("attention_norm.")
    if rest.startswith("ffn_norm."):
        return "post_attn_layernorm." + rest.removeprefix("ffn_norm.")
    if rest.startswith("shortcut_moe_pre_norm."):
        return "mlp.shortcut_norm." + rest.removeprefix("shortcut_moe_pre_norm.")
    if rest == "attention.decay.A_log":
        return "mixer.A_log"
    if rest == "attention.decay.dt_bias":
        return "mixer.dt_bias"
    if rest.startswith("attention."):
        return "mixer." + rest.removeprefix("attention.")
    if rest.startswith("ffn.ffn."):
        return "mlp." + rest.removeprefix("ffn.ffn.")
    if rest.startswith("feed_forward."):
        return "mlp." + rest.removeprefix("feed_forward.")
    if rest.startswith(("gate.", "router_biases", "routed_expert_", "shared_experts.", "experts.")):
        return f"mlp.{rest}"
    return rest


class Mistral5MTPHead(nn.Module):
    """Mistral 5 native 1-layer sequential MTP draft head (SparseMQA + Shortcut Latent MXFP4 MoE).

    Lives on the last stage, shares target `embed_tokens` and `lm_head`, and drafts `k` tokens
    autoregressively with clean KV/indexer rollback so target verification accepts 2-3+ tokens/step.
    """

    def __init__(self, cfg: Mistral5Config, device: torch.device, tp_rank: int = 0, tp_size: int = 1) -> None:
        super().__init__()
        self.cfg = cfg
        self.tp_rank = tp_rank
        self.tp_size = tp_size
        self.vocab_local = cfg.vocab_size // tp_size
        self.vocab_start = tp_rank * self.vocab_local
        self.eps = cfg.norm_eps
        self.depth = max(1, cfg.mtp_depth)
        self.device_obj = device
        self.norm_strategy = cfg.mtp_norm_strategy

        self.norm_e: Optional[torch.Tensor] = None
        self.norm_h: Optional[torch.Tensor] = None
        self.eh_proj: Optional[torch.Tensor] = None
        self.input_layernorm: Optional[torch.Tensor] = None
        self.post_attn_layernorm: Optional[torch.Tensor] = None
        self.final_norm: Optional[torch.Tensor] = None
        self.mixer = Mistral5SparseMQA(cfg, has_indexer=cfg.mtp_has_dsa, tp_rank=tp_rank, tp_size=tp_size)
        self.mlp: nn.Module = (
            Mistral5LatentMoE(cfg, tp_rank=tp_rank, tp_size=tp_size)
            if cfg.mtp_is_moe
            else Mistral5DenseFFN(cfg.clamp_scale, tp_rank=tp_rank, tp_size=tp_size)
        )
        self.sessions: dict[str, dict[str, Any]] = {}
        # Optional per-row INT8 draft lm_head (halves 3x draft lm_head bandwidth; verify stays exact BF16).
        self._draft_lm_head_q: Optional[torch.Tensor] = None
        self._draft_lm_head_s: Optional[torch.Tensor] = None
        # Optional CUDA/HIP Graph capture state for L in (1, 2, 3, 4) (dense <= topk + sparse > topk).
        self._graph_slot: Optional[dict[str, Any]] = None
        self._graph_sid: Optional[str] = None
        self._graphs: dict[int, dict[str, Any]] = {}
        self._graphs_k3: dict[int, dict[str, Any]] = {}
        self._graphs_sparse: dict[int, dict[str, Any]] = {}
        self._graphs_k3_sparse: dict[int, dict[str, Any]] = {}
        self.max_graph_seq: int = 0

    @property
    def has_int8_draft_head(self) -> bool:
        return self._draft_lm_head_q is not None and self._draft_lm_head_s is not None

    @torch.no_grad()
    def prepare_int8_draft_head(self, lm_head: torch.Tensor) -> bool:
        """Optionally build a lightweight per-row INT8 quantized draft `lm_head` when VRAM headroom
        is safely >= 900 MiB (and free >= 1.0 GiB), halving 3x MTP draft bandwidth while keeping
        target verification `lm_head` 100% exact BF16."""
        self._draft_lm_head_q = None
        self._draft_lm_head_s = None
        if (
            not _HAS_TRITON
            or self.device_obj.type != "cuda"
            or lm_head.device != self.device_obj
            or lm_head.dtype != torch.bfloat16
            or os.environ.get("USWARM_MISTRAL5_INT8_DRAFT_HEAD", "1").strip().lower() in ("0", "false", "no")
        ):
            return False

        v_local, d_in = int(lm_head.shape[0]), int(lm_head.shape[1])
        int8_bytes = v_local * d_in + v_local * 4
        min_free = max(1024 * 1024 * 1024, int8_bytes + 900 * 1024 * 1024)
        free_b, _ = torch.cuda.mem_get_info(self.device_obj)
        can_quant = 1 if int(free_b) >= min_free else 0
        if self.tp_size > 1:
            flag_t = torch.tensor([can_quant], device=self.device_obj, dtype=torch.int64)
            torch.distributed.all_reduce(flag_t, op=torch.distributed.ReduceOp.MIN)
            can_quant = int(flag_t.item())
        if not can_quant:
            return False

        # Quantize in 8,192-row chunks (~100 MB peak temp) so we never spike VRAM on 32 GB GPUs.
        w_q = torch.empty((v_local, d_in), device=self.device_obj, dtype=torch.int8)
        w_s = torch.empty((v_local,), device=self.device_obj, dtype=torch.float32)
        chunk = 8192
        for r0 in range(0, v_local, chunk):
            r1 = min(v_local, r0 + chunk)
            wf = lm_head[r0:r1].float()
            s = (wf.abs().amax(dim=-1) / 127.0).clamp(min=1e-8)
            w_q[r0:r1] = torch.clamp(torch.round(wf / s.unsqueeze(-1)), -127.0, 127.0).to(torch.int8)
            w_s[r0:r1] = s
        self._draft_lm_head_q = w_q.contiguous()
        self._draft_lm_head_s = w_s.contiguous()
        return True

    def _project_draft_logits(self, h_last: torch.Tensor, lm_head: torch.Tensor) -> torch.Tensor:
        if (
            self._draft_lm_head_q is not None
            and self._draft_lm_head_s is not None
            and _HAS_TRITON
            and h_last.device.type == "cuda"
            and h_last.dtype == torch.bfloat16
        ):
            return _triton_int8_lm_head(h_last, self._draft_lm_head_q, self._draft_lm_head_s)
        return F.linear(h_last, lm_head)

    def finalize_weights(self) -> None:
        self.mixer.finalize_weights()

    def is_ready(self) -> bool:
        return (
            self.eh_proj is not None
            and self.input_layernorm is not None
            and self.post_attn_layernorm is not None
            and self.final_norm is not None
            and self.mixer.wqkv is not None
        )

    def _get_sess(self, sid: str) -> dict[str, Any]:
        s = self.sessions.get(sid)
        if s is None:
            if self._graph_slot is not None and self._graph_sid is None:
                self._graph_sid = sid
                self._graph_slot["kv_len"] = 0
                if "idx_k_len" in self._graph_slot:
                    self._graph_slot["idx_k_len"] = 0
                s = self._graph_slot
            else:
                s = {}
            self.sessions[sid] = s
        return s

    @torch.no_grad()
    def truncate(self, sid: str, length: int) -> None:
        if length <= 0:
            self.close_session(sid)
            return
        s = self.sessions.get(sid)
        if s is None:
            return
        if "kv_len" in s and s["kv_len"] > length:
            s["kv_len"] = length
        if "idx_k_len" in s and s["idx_k_len"] > length:
            s["idx_k_len"] = length

    def close_session(self, sid: str) -> None:
        self.sessions.pop(sid, None)
        if sid == self._graph_sid:
            self._graph_sid = None

    def clear(self) -> None:
        self.sessions.clear()
        self._graph_sid = None

    @torch.inference_mode()
    def _run_with_emb(
        self,
        emb: torch.Tensor,              # [1, L, D] bf16 on self.device_obj
        h_in: torch.Tensor,             # [1, L, D] bf16 on self.device_obj
        state_slot: dict[str, Any],
        fp4_lut: torch.Tensor,
        lm_head: torch.Tensor,
        graph_pos: Optional[torch.Tensor] = None,
        graph_pos_offset: int = 0,
        graph_sparse: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.norm_e is not None:
            emb = _rms_norm(emb, self.norm_e, self.eps)
        if self.norm_h is not None:
            h_in = _rms_norm(h_in, self.norm_h, self.eps)
        x = F.linear(torch.cat((emb, h_in), dim=-1), self.eh_proj)
        residual = x
        attn_in = _rms_norm(x, self.input_layernorm, self.eps)
        shortcut_in = None
        prefetched = None
        if isinstance(self.mlp, Mistral5LatentMoE) and self.mlp.shortcut_norm is not None:
            shortcut_in = _rms_norm(residual, self.mlp.shortcut_norm, self.eps)
            if self.mlp.experts_offloaded and graph_pos is None:
                prefetched = self.mlp.prefetch_routed(shortcut_in)
        attn_out = self.mixer(
            attn_in,
            state_slot,
            graph_pos=graph_pos,
            graph_pos_offset=graph_pos_offset,
            graph_sparse=graph_sparse,
        )
        residual = residual + attn_out
        ffn_in = _rms_norm(residual, self.post_attn_layernorm, self.eps)
        if isinstance(self.mlp, Mistral5LatentMoE):
            ffn_out = self.mlp(ffn_in, shortcut_in if shortcut_in is not None else ffn_in, fp4_lut, prefetched=prefetched)
        else:
            ffn_out = self.mlp(ffn_in)
        h_out = _rms_norm(residual + ffn_out, self.final_norm, self.eps)
        logits = self._project_draft_logits(h_out[:, -1:, :], lm_head)
        return h_out, logits

    @torch.no_grad()
    def capture_graphs(
        self,
        max_seq: int,
        fp4_lut: torch.Tensor,
        lm_head: torch.Tensor,
        embed_tokens: Optional[torch.Tensor] = None,
        graph_pool: Optional[Any] = None,
    ) -> bool:
        if not _HAS_TRITON or self.device_obj.type != "cuda":
            return False
        if isinstance(self.mlp, Mistral5LatentMoE) and self.mlp.experts_offloaded:
            return False
        dev = self.device_obj
        self.max_graph_seq = max_seq
        slot: dict[str, Any] = {
            "k_buf": torch.empty((1, 1, max_seq, self.cfg.head_dim), device=dev, dtype=torch.bfloat16),
            "v_buf": torch.empty((1, 1, max_seq, self.cfg.head_dim), device=dev, dtype=torch.bfloat16),
            "kv_len": 0,
        }
        if self.mixer.indexer is not None:
            slot["idx_k_buf"] = torch.empty((1, max_seq, self.cfg.dsa_head_dim), device=dev, dtype=torch.bfloat16)
            slot["idx_k_len"] = 0
        self._graph_slot = slot
        self._graphs.clear()
        self._graphs_k3.clear()
        self._graphs_sparse.clear()
        self._graphs_k3_sparse.clear()
        same_embed = embed_tokens is not None and embed_tokens.device == dev
        need_sparse = self.mixer.indexer is not None and max_seq > self.cfg.dsa_topk
        modes = (False, True) if need_sparse else (False,)
        with torch.cuda.device(dev):
            cap_stream = torch.cuda.Stream(device=dev)
            pool = graph_pool if graph_pool is not None else torch.cuda.graph_pool_handle()
            shared_logits_out = torch.empty((1, self.vocab_local), device=dev, dtype=torch.bfloat16)
            for L in (1, 2, 3, 4):
                emb_buf = torch.zeros((1, L, self.cfg.dim), device=dev, dtype=torch.bfloat16)
                h_buf = torch.zeros((1, L, self.cfg.dim), device=dev, dtype=torch.bfloat16)
                pos_buf = torch.zeros((1,), device=dev, dtype=torch.int32)
                h_last_out = torch.empty((1, 1, self.cfg.dim), device=dev, dtype=torch.bfloat16)
                tok_out = torch.empty((1,), device=dev, dtype=torch.int64)

                tok_in_buf = torch.ones((1, L), device=dev, dtype=torch.long) if (same_embed and self.depth >= 3) else None
                h_k3_buf = torch.zeros((1, L, self.cfg.dim), device=dev, dtype=torch.bfloat16) if (same_embed and self.depth >= 3) else None
                pos_k3_buf = torch.zeros((1,), device=dev, dtype=torch.int32) if (same_embed and self.depth >= 3) else None
                drafts_out = torch.empty((3,), device=dev, dtype=torch.int64) if (same_embed and self.depth >= 3) else None

                for is_sparse in modes:
                    def _run_1step(sp: bool = is_sparse) -> None:
                        ho, lg = self._run_with_emb(emb_buf, h_buf, slot, fp4_lut, lm_head, graph_pos=pos_buf, graph_sparse=sp)
                        h_last_out.copy_(ho[:, -1:, :])
                        shared_logits_out.copy_(lg[0])
                        tok_out.copy_(_vocab_parallel_argmax(lg[0], self.vocab_start, self.tp_size))

                    cap_stream.wait_stream(torch.cuda.current_stream(dev))
                    with torch.cuda.stream(cap_stream):
                        pos_buf.zero_()
                        _run_1step()
                        if is_sparse:
                            pos_buf.fill_(min(max_seq - L, self.cfg.dsa_topk + 2))
                            _run_1step()
                            pos_buf.zero_()
                        else:
                            _run_1step()
                    torch.cuda.current_stream(dev).wait_stream(cap_stream)
                    torch.cuda.synchronize(dev)
                    if self.tp_size > 1:
                        torch.distributed.barrier()
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, pool=pool, stream=cap_stream):
                        _run_1step()
                    torch.cuda.synchronize(dev)
                    entry = {
                        "graph": g,
                        "emb_buf": emb_buf,
                        "h_buf": h_buf,
                        "pos_buf": pos_buf,
                        "h_last_out": h_last_out,
                        "logits_out": shared_logits_out,
                        "tok_out": tok_out,
                    }
                    if is_sparse:
                        self._graphs_sparse[L] = entry
                    else:
                        self._graphs[L] = entry

                    # 1-shot fused 3-step MTP graph when `embed_tokens` lives on this GPU (TP=2 or 1-GPU).
                    if same_embed and self.depth >= 3:
                        assert embed_tokens is not None and tok_in_buf is not None and h_k3_buf is not None and pos_k3_buf is not None and drafts_out is not None

                        def _run_k3(sp: bool = is_sparse) -> None:
                            e0 = _vocab_parallel_embed(tok_in_buf, embed_tokens, self.vocab_start, self.vocab_local, self.tp_size)
                            h0, lg0 = self._run_with_emb(e0, h_k3_buf, slot, fp4_lut, lm_head, graph_pos=pos_k3_buf, graph_pos_offset=0, graph_sparse=sp)
                            d0 = _vocab_parallel_argmax(lg0[0], self.vocab_start, self.tp_size)
                            e1 = _vocab_parallel_embed(d0.view(1, 1), embed_tokens, self.vocab_start, self.vocab_local, self.tp_size)
                            h1, lg1 = self._run_with_emb(e1, h0[:, -1:, :], slot, fp4_lut, lm_head, graph_pos=pos_k3_buf, graph_pos_offset=L, graph_sparse=sp)
                            d1 = _vocab_parallel_argmax(lg1[0], self.vocab_start, self.tp_size)
                            e2 = _vocab_parallel_embed(d1.view(1, 1), embed_tokens, self.vocab_start, self.vocab_local, self.tp_size)
                            _, lg2 = self._run_with_emb(e2, h1[:, -1:, :], slot, fp4_lut, lm_head, graph_pos=pos_k3_buf, graph_pos_offset=L + 1, graph_sparse=sp)
                            d2 = _vocab_parallel_argmax(lg2[0], self.vocab_start, self.tp_size)
                            drafts_out[0:1].copy_(d0)
                            drafts_out[1:2].copy_(d1)
                            drafts_out[2:3].copy_(d2)

                        cap_stream.wait_stream(torch.cuda.current_stream(dev))
                        with torch.cuda.stream(cap_stream):
                            pos_k3_buf.zero_()
                            _run_k3()
                            if is_sparse:
                                pos_k3_buf.fill_(min(max_seq - L - 3, self.cfg.dsa_topk + 2))
                                _run_k3()
                                pos_k3_buf.zero_()
                            else:
                                _run_k3()
                        torch.cuda.current_stream(dev).wait_stream(cap_stream)
                        torch.cuda.synchronize(dev)
                        if self.tp_size > 1:
                            torch.distributed.barrier()
                        gk3 = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(gk3, pool=pool, stream=cap_stream):
                            _run_k3()
                        torch.cuda.synchronize(dev)
                        k3_entry = {
                            "graph": gk3,
                            "tok_buf": tok_in_buf,
                            "h_buf": h_k3_buf,
                            "pos_buf": pos_k3_buf,
                            "drafts_out": drafts_out,
                        }
                        if is_sparse:
                            self._graphs_k3_sparse[L] = k3_entry
                        else:
                            self._graphs_k3[L] = k3_entry
        return True

    @torch.inference_mode()
    def _run_one(
        self,
        tok_ids: torch.Tensor,          # [1, L] long
        h_in: torch.Tensor,             # [1, L, D] bf16 on self.device_obj
        state_slot: dict[str, Any],
        fp4_lut: torch.Tensor,
        embed_tokens: torch.Tensor,
        lm_head: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if embed_tokens.device != self.device_obj:
            emb = _vocab_parallel_embed(tok_ids.to(embed_tokens.device), embed_tokens, self.vocab_start, self.vocab_local, self.tp_size).to(self.device_obj, non_blocking=True)
        else:
            emb = _vocab_parallel_embed(tok_ids, embed_tokens, self.vocab_start, self.vocab_local, self.tp_size)
        return self._run_with_emb(emb, h_in, state_slot, fp4_lut, lm_head)

    @torch.inference_mode()
    def ingest_and_draft(
        self,
        sid: str,
        h_normed: torch.Tensor,         # [1, L, D] bf16 on self.device_obj
        shifted_token_ids: list[int],
        k: int,
        fp4_lut: torch.Tensor,
        embed_tokens: torch.Tensor,
        lm_head: torch.Tensor,
        eos_token_ids: Optional[set[int]] = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: Optional[int] = None,
        draft_base_pos: int = 0,
    ) -> list[int]:
        if k <= 0 or h_normed.shape[1] == 0 or not shifted_token_ids:
            return []
        sess = self._get_sess(sid)
        L_in = min(int(h_normed.shape[1]), len(shifted_token_ids))
        base_pos = int(sess.get("kv_len", 0))
        use_sampled = (
            temperature > 0.0
            and seed is not None
            and os.environ.get("USWARM_MISTRAL5_SAMPLED_MTP", "0").strip().lower() not in ("0", "false", "no")
        )

        # 1-shot fused 3-step MTP CUDA/HIP Graph replay (zero CPU loop across all 3 draft tokens!).
        need_sp_k3 = bool(self._graphs_k3_sparse) and (base_pos + L_in + 3 > self.cfg.dsa_topk)
        k3_map = self._graphs_k3_sparse if need_sp_k3 else self._graphs_k3
        if (
            not use_sampled
            and k3_map
            and sid == self._graph_sid
            and L_in in k3_map
            and 1 <= k <= 3
            and (base_pos + L_in + 3) <= self.max_graph_seq
        ):
            gk3 = k3_map[L_in]
            gk3["tok_buf"].copy_(torch.tensor([shifted_token_ids[:L_in]], device=self.device_obj, dtype=torch.long), non_blocking=True)
            gk3["h_buf"].copy_(h_normed[:, :L_in, :])
            gk3["pos_buf"].fill_(base_pos)
            with torch.cuda.device(self.device_obj):
                gk3["graph"].replay()
            committed_len = base_pos + L_in
            sess["kv_len"] = committed_len
            if "idx_k_len" in sess:
                sess["idx_k_len"] = committed_len
            raw_drafts = [int(x) for x in gk3["drafts_out"].tolist()][:k]
            if eos_token_ids:
                out_d: list[int] = []
                for t_id in raw_drafts:
                    out_d.append(t_id)
                    if t_id in eos_token_ids:
                        break
                return out_d
            return raw_drafts

        # Fast per-step CUDA/HIP Graph path for decode/verify ingest (L_in in 1..4) and rollout
        # (supports both greedy and GPU-resident coupled seeded sampling at temperature > 0!).
        need_sp = bool(self._graphs_sparse) and (base_pos + L_in + k > self.cfg.dsa_topk)
        g_map = self._graphs_sparse if need_sp else self._graphs
        if (
            g_map
            and sid == self._graph_sid
            and L_in in g_map
            and (base_pos + L_in + k) <= self.max_graph_seq
        ):
            g_in = g_map[L_in]
            t_in = torch.tensor([shifted_token_ids[:L_in]], device=embed_tokens.device, dtype=torch.long)
            emb_in = _vocab_parallel_embed(t_in, embed_tokens, self.vocab_start, self.vocab_local, self.tp_size)
            g_in["emb_buf"].copy_(emb_in, non_blocking=True)
            g_in["h_buf"].copy_(h_normed[:, :L_in, :])
            g_in["pos_buf"].fill_(base_pos)
            with torch.cuda.device(self.device_obj):
                g_in["graph"].replay()
            committed_len = base_pos + L_in
            sess["kv_len"] = committed_len
            if "idx_k_len" in sess:
                sess["idx_k_len"] = committed_len

            if use_sampled:
                first_tok = int(_vocab_parallel_sample(
                    g_in["logits_out"], self.vocab_start, self.tp_size,
                    temperature, top_p, seed, base_pos=draft_base_pos,
                ).item())
            else:
                first_tok = int(g_in["tok_out"].item())
            drafts = [first_tok]
            if k == 1 or (eos_token_ids and first_tok in eos_token_ids):
                return drafts

            g1 = g_map[1]
            cur_h = g_in["h_last_out"]
            cur_tok = first_tok
            for step_i in range(1, k):
                t_i = torch.tensor([[cur_tok]], device=embed_tokens.device, dtype=torch.long)
                g1["emb_buf"].copy_(_vocab_parallel_embed(t_i, embed_tokens, self.vocab_start, self.vocab_local, self.tp_size), non_blocking=True)
                g1["h_buf"].copy_(cur_h)
                g1["pos_buf"].fill_(committed_len + step_i - 1)
                with torch.cuda.device(self.device_obj):
                    g1["graph"].replay()
                if use_sampled:
                    nxt = int(_vocab_parallel_sample(
                        g1["logits_out"], self.vocab_start, self.tp_size,
                        temperature, top_p, seed, base_pos=draft_base_pos + step_i,
                    ).item())
                else:
                    nxt = int(g1["tok_out"].item())
                drafts.append(nxt)
                cur_h = g1["h_last_out"]
                cur_tok = nxt
                if eos_token_ids and nxt in eos_token_ids:
                    break
            return drafts

        tok_t = torch.tensor([shifted_token_ids[:L_in]], device=self.device_obj, dtype=torch.long)
        h_out, logits = self._run_one(tok_t, h_normed[:, :L_in, :], sess, fp4_lut, embed_tokens, lm_head)
        committed_len = int(sess.get("kv_len", 0))

        if use_sampled:
            first_tok = int(_vocab_parallel_sample(
                logits[0], self.vocab_start, self.tp_size,
                temperature, top_p, seed, base_pos=draft_base_pos,
            ).item())
        else:
            first_tok = int(_vocab_parallel_argmax(logits[0], self.vocab_start, self.tp_size).item())
        drafts = [first_tok]
        if k == 1 or (eos_token_ids and first_tok in eos_token_ids):
            return drafts

        cur_h = h_out[:, -1:, :]
        cur_tok = first_tok
        for step_i in range(1, k):
            t_i = torch.tensor([[cur_tok]], device=self.device_obj, dtype=torch.long)
            cur_h, logits_i = self._run_one(t_i, cur_h, sess, fp4_lut, embed_tokens, lm_head)
            if use_sampled:
                nxt = int(_vocab_parallel_sample(
                    logits_i[0], self.vocab_start, self.tp_size,
                    temperature, top_p, seed, base_pos=draft_base_pos + step_i,
                ).item())
            else:
                nxt = int(_vocab_parallel_argmax(logits_i[0], self.vocab_start, self.tp_size).item())
            drafts.append(nxt)
            cur_tok = nxt
            if eos_token_ids and nxt in eos_token_ids:
                break

        # Roll back speculative rollout entries so MTP KV/indexer stays aligned with target.
        sess["kv_len"] = committed_len
        if "idx_k_len" in sess:
            sess["idx_k_len"] = committed_len
        return drafts

    def info(self) -> dict[str, Any]:
        return {
            "kind": "native_mtp",
            "layout": "mistral5_mtp",
            "depth": self.depth,
            "int8_draft_head": self.has_int8_draft_head,
        }


class Mistral5StageModel(nn.Module):
    def __init__(
        self,
        cfg: Mistral5Config,
        start_layer: int,
        end_layer: int,
        devices: list[torch.device],
        ram_offload: bool = True,
        tp_rank: int = 0,
        tp_size: int = 1,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.tp_rank = tp_rank
        self.tp_size = tp_size
        self.vocab_local = cfg.vocab_size // tp_size
        self.vocab_start = tp_rank * self.vocab_local
        self.start_layer = start_layer
        self.end_layer = end_layer
        self.is_first = start_layer == 0
        self.is_last = end_layer >= cfg.num_blocks
        self.devices = devices
        self.primary_device = devices[0]
        self.ram_offload = ram_offload

        self.embed_tokens: Optional[torch.Tensor] = None
        self.wide_readout = WideResidualReadout(cfg.num_residuals) if self.is_last else None
        self.final_norm: Optional[torch.Tensor] = None
        self.lm_head: Optional[torch.Tensor] = None
        self.mtp_head: Optional[Mistral5MTPHead] = (
            Mistral5MTPHead(cfg, devices[-1], tp_rank=tp_rank, tp_size=tp_size) if (self.is_last and cfg.has_mtp) else None
        )
        self.blocks = nn.ModuleList(
            [Mistral5DecoderBlock(cfg, cfg.block_specs[i], tp_rank=tp_rank, tp_size=tp_size) for i in range(start_layer, end_layer)]
        )
        self._fp4_luts: dict[torch.device, torch.Tensor] = {}
        self.offloaded_moe_blocks = 0
        # Full CUDA/HIP Graph state for T in (1, 2, 3, 4) across all local GPU device segments.
        self.graphs_ready: bool = False
        self.max_graph_seq: int = 0
        self._graph_states: list[dict[str, Any]] = []
        self._graph_segments: list[dict[str, Any]] = []

    def _lut_for(self, device: torch.device) -> torch.Tensor:
        lut = self._fp4_luts.get(device)
        if lut is None:
            lut = torch.tensor(_FP4_E2M1_TABLE, dtype=torch.float32, device=device)
            self._fp4_luts[device] = lut
        return lut

    def _plan_block_devices(self) -> list[torch.device]:
        n = len(self.blocks)
        if n == 0 or len(self.devices) == 1:
            return [self.primary_device] * n
        frees: list[int] = []
        for d in self.devices:
            if d.type == "cuda":
                free_b, _ = torch.cuda.mem_get_info(d)
                frees.append(max(1, int(free_b)))
            else:
                frees.append(1)
        total_free = sum(frees)
        out: list[torch.device] = []
        assigned = 0
        for idx, d in enumerate(self.devices):
            if idx == len(self.devices) - 1:
                cnt = n - assigned
            else:
                cnt = max(1, round(n * frees[idx] / total_free))
                cnt = min(cnt, n - assigned - (len(self.devices) - 1 - idx))
            out.extend([d] * cnt)
            assigned += cnt
        return out

    def load_weights(self, model_dir: str) -> None:
        from safetensors import safe_open  # type: ignore

        root = Path(model_dir)
        sliced = root / f"stage-{self.start_layer}-{self.end_layer}.safetensors"
        shard_files: list[Path] = []
        if sliced.is_file():
            shard_files = [sliced]
        else:
            idx_path = root / "consolidated.safetensors.index.json"
            if not idx_path.is_file():
                idx_path = root / "model.safetensors.index.json"
            if idx_path.is_file():
                wm = json.loads(idx_path.read_text(encoding="utf-8")).get("weight_map") or {}
                touched: set[str] = set()
                for k, shard in wm.items():
                    if self._want_raw_key(k):
                        touched.add(shard)
                shard_files = [root / s for s in sorted(touched) if (root / s).is_file()]
            else:
                shard_files = sorted(root.glob("*.safetensors"))
        if not shard_files:
            raise FileNotFoundError(f"No safetensors shards found in {model_dir} for blocks [{self.start_layer}, {self.end_layer})")

        block_devices = self._plan_block_devices()
        for blk, dev in zip(self.blocks, block_devices):
            blk.device_obj = dev

        E = self.cfg.num_experts
        H = self.cfg.expert_hidden_dim // self.tp_size
        D_lat = self.cfg.expert_latent_dim
        per_moe_bytes = E * (H * (D_lat // 2) + H * (D_lat // 32) + D_lat * (H // 2) + D_lat * (H // 32))

        # Allocate MoE buffers in CPU RAM during single-pass load, then place onto GPU based on
        # exact remaining VRAM after all dense/attention weights are finalized.
        moe_buffers: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.device]] = {}
        for local_i, blk in enumerate(self.blocks):
            if isinstance(blk.mlp, Mistral5LatentMoE):
                dev = blk.device_obj
                w1_q = torch.empty((E, H, D_lat // 2), dtype=torch.uint8)
                w1_s = torch.empty((E, H, D_lat // 32), dtype=torch.uint8)
                w2_q = torch.empty((E, D_lat, H // 2), dtype=torch.uint8)
                w2_s = torch.empty((E, D_lat, H // 32), dtype=torch.uint8)
                moe_buffers[local_i] = (w1_q, w1_s, w2_q, w2_s, dev)
        if self.mtp_head is not None and isinstance(self.mtp_head.mlp, Mistral5LatentMoE):
            dev = self.mtp_head.device_obj
            moe_buffers[-1] = (
                torch.empty((E, H, D_lat // 2), dtype=torch.uint8),
                torch.empty((E, H, D_lat // 32), dtype=torch.uint8),
                torch.empty((E, D_lat, H // 2), dtype=torch.uint8),
                torch.empty((E, D_lat, H // 32), dtype=torch.uint8),
                dev,
            )

        pending_fp8: dict[tuple[int, str], torch.Tensor] = {}
        pending_scale: dict[tuple[int, str], torch.Tensor] = {}
        fp8_dtype = getattr(torch, "float8_e4m3fn", None)
        saw_mtp_weights = False

        for shard_path in shard_files:
            with safe_open(str(shard_path), framework="pt", device="cpu") as f:
                for raw_key in f.keys():
                    if not self._want_raw_key(raw_key):
                        continue
                    if raw_key in ("tok_embeddings.weight", "mm_embeddings.tok_embeddings.weight"):
                        w_emb = _tp_slice(f.get_tensor(raw_key), 0, self.tp_rank, self.tp_size)
                        if self.is_first:
                            self.embed_tokens = w_emb.to(device=self.devices[0], dtype=torch.bfloat16)
                        elif self.mtp_head is not None:
                            self.embed_tokens = w_emb.to(device=self.devices[-1], dtype=torch.bfloat16)
                        continue
                    if raw_key == "norm.weight":
                        if self.is_last:
                            self.final_norm = f.get_tensor(raw_key).to(device=self.devices[-1], dtype=torch.bfloat16)
                        continue
                    if raw_key == "output.weight":
                        if self.is_last:
                            w_lm = _tp_slice(f.get_tensor(raw_key), 0, self.tp_rank, self.tp_size)
                            self.lm_head = w_lm.to(device=self.devices[-1], dtype=torch.bfloat16)
                        continue
                    if raw_key == "wide_residual_readout.read_logit":
                        if self.is_last and self.wide_readout is not None:
                            self.wide_readout.read_logit.data = f.get_tensor(raw_key).to(device=self.devices[-1], dtype=torch.float32)
                        continue

                    if raw_key.startswith("mtp_") and self.mtp_head is not None:
                        saw_mtp_weights = True
                        mdev = self.mtp_head.device_obj
                        if raw_key == "mtp_norm.weight":
                            self.mtp_head.final_norm = f.get_tensor(raw_key).to(device=mdev, dtype=torch.bfloat16)
                            continue
                        if raw_key == "mtp_norm_e.weight":
                            self.mtp_head.norm_e = f.get_tensor(raw_key).to(device=mdev, dtype=torch.bfloat16)
                            continue
                        if raw_key == "mtp_norm_h.weight":
                            self.mtp_head.norm_h = f.get_tensor(raw_key).to(device=mdev, dtype=torch.bfloat16)
                            continue
                        if raw_key == "mtp_linear.qscale_act":
                            continue
                        if raw_key == "mtp_linear.qscale_weight":
                            pk = (-1, "mtp_linear")
                            if pk in pending_fp8:
                                w = _dequant_fp8_block_to_bf16(pending_fp8.pop(pk), f.get_tensor(raw_key))
                                self.mtp_head.eh_proj = w.to(device=mdev, dtype=torch.bfloat16)
                            else:
                                pending_scale[pk] = f.get_tensor(raw_key)
                            continue
                        if raw_key == "mtp_linear.weight":
                            t = f.get_tensor(raw_key)
                            pk = (-1, "mtp_linear")
                            if fp8_dtype is not None and t.dtype == fp8_dtype:
                                if pk in pending_scale:
                                    w = _dequant_fp8_block_to_bf16(t, pending_scale.pop(pk))
                                    self.mtp_head.eh_proj = w.to(device=mdev, dtype=torch.bfloat16)
                                else:
                                    pending_fp8[pk] = t
                            else:
                                pending_scale.pop(pk, None)
                                self.mtp_head.eh_proj = t.to(device=mdev, dtype=torch.bfloat16)
                            continue
                        if raw_key.startswith("mtp_layers.0."):
                            mapped = _map_subname(raw_key[len("mtp_layers.0.") :])
                            if mapped.startswith("mlp.experts."):
                                parts = mapped.split(".")
                                if len(parts) == 5 and -1 in moe_buffers:
                                    eid = int(parts[2])
                                    proj = parts[3]
                                    leaf = parts[4]
                                    w1_q, w1_s, w2_q, w2_s, _ = moe_buffers[-1]
                                    t = f.get_tensor(raw_key)
                                    if proj == "w1" and leaf == "weight":
                                        w1_q[eid].copy_(_tp_slice(t, 0, self.tp_rank, self.tp_size))
                                    elif proj == "w1" and leaf == "weight_scale":
                                        w1_s[eid].copy_(_tp_slice(t, 0, self.tp_rank, self.tp_size))
                                    elif proj == "w2" and leaf == "weight":
                                        w2_q[eid].copy_(_tp_slice(t, 1, self.tp_rank, self.tp_size))
                                    elif proj == "w2" and leaf == "weight_scale":
                                        w2_s[eid].copy_(_tp_slice(t, 1, self.tp_rank, self.tp_size))
                                continue
                            if mapped.endswith(".qscale_act"):
                                continue
                            if mapped.endswith(".qscale_weight"):
                                stem = mapped[: -len(".qscale_weight")]
                                pk = (-1, stem)
                                if pk in pending_fp8:
                                    w = _dequant_fp8_block_to_bf16(pending_fp8.pop(pk), f.get_tensor(raw_key))
                                    self._assign_block_tensor(self.mtp_head, f"{stem}.weight", w.to(device=mdev, dtype=torch.bfloat16))
                                else:
                                    pending_scale[pk] = f.get_tensor(raw_key)
                                continue
                            t = f.get_tensor(raw_key)
                            if mapped.endswith(".weight") and fp8_dtype is not None and t.dtype == fp8_dtype:
                                stem = mapped[: -len(".weight")]
                                pk = (-1, stem)
                                if pk in pending_scale:
                                    w = _dequant_fp8_block_to_bf16(t, pending_scale.pop(pk))
                                    self._assign_block_tensor(self.mtp_head, mapped, w.to(device=mdev, dtype=torch.bfloat16))
                                else:
                                    pending_fp8[pk] = t
                                continue
                            if mapped.endswith(".weight"):
                                pending_scale.pop((-1, mapped[: -len(".weight")]), None)
                            self._assign_block_tensor(self.mtp_head, mapped, t)
                        continue

                    m = _SUBLAYER_RE.match(raw_key)
                    if m is None:
                        continue
                    sub_idx = int(m.group(1))
                    if sub_idx >= len(self.cfg.sublayer_blocks):
                        continue
                    blk_idx = self.cfg.sublayer_blocks[sub_idx]
                    if not (self.start_layer <= blk_idx < self.end_layer):
                        continue
                    local_i = blk_idx - self.start_layer
                    blk = self.blocks[local_i]
                    dev = blk.device_obj
                    mapped = _map_subname(m.group(2))

                    if mapped.startswith("mlp.experts."):
                        parts = mapped.split(".")
                        if len(parts) == 5 and local_i in moe_buffers:
                            eid = int(parts[2])
                            proj = parts[3]
                            leaf = parts[4]
                            w1_q, w1_s, w2_q, w2_s, _ = moe_buffers[local_i]
                            t = f.get_tensor(raw_key)
                            if proj == "w1" and leaf == "weight":
                                w1_q[eid].copy_(_tp_slice(t, 0, self.tp_rank, self.tp_size))
                            elif proj == "w1" and leaf == "weight_scale":
                                w1_s[eid].copy_(_tp_slice(t, 0, self.tp_rank, self.tp_size))
                            elif proj == "w2" and leaf == "weight":
                                w2_q[eid].copy_(_tp_slice(t, 1, self.tp_rank, self.tp_size))
                            elif proj == "w2" and leaf == "weight_scale":
                                w2_s[eid].copy_(_tp_slice(t, 1, self.tp_rank, self.tp_size))
                        continue

                    if mapped.endswith(".qscale_act"):
                        continue

                    if mapped.endswith(".qscale_weight"):
                        stem = mapped[: -len(".qscale_weight")]
                        pk = (local_i, stem)
                        if pk in pending_fp8:
                            w = _dequant_fp8_block_to_bf16(pending_fp8.pop(pk), f.get_tensor(raw_key))
                            self._assign_block_tensor(blk, f"{stem}.weight", w.to(device=dev, dtype=torch.bfloat16))
                        else:
                            pending_scale[pk] = f.get_tensor(raw_key)
                        continue

                    t = f.get_tensor(raw_key)
                    if mapped.endswith(".weight") and fp8_dtype is not None and t.dtype == fp8_dtype:
                        stem = mapped[: -len(".weight")]
                        pk = (local_i, stem)
                        if pk in pending_scale:
                            w = _dequant_fp8_block_to_bf16(t, pending_scale.pop(pk))
                            self._assign_block_tensor(blk, mapped, w.to(device=dev, dtype=torch.bfloat16))
                        else:
                            pending_fp8[pk] = t
                        continue

                    if mapped.endswith(".weight"):
                        pending_scale.pop((local_i, mapped[: -len(".weight")]), None)
                    self._assign_block_tensor(blk, mapped, t)

        # Fuse QKV/GDP/conv1d projections first, then place MXFP4 experts onto GPU using exact free VRAM.
        for blk in self.blocks:
            blk.finalize_weights()
        if self.wide_readout is not None:
            self.wide_readout.finalize_factors()
        if self.mtp_head is not None:
            if saw_mtp_weights and self.mtp_head.mixer.wq is not None and self.embed_tokens is not None:
                self.mtp_head.finalize_weights()
                if not self.mtp_head.is_ready():
                    self.mtp_head = None
                    moe_buffers.pop(-1, None)
            else:
                self.mtp_head = None
                moe_buffers.pop(-1, None)

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        vram_free: dict[torch.device, int] = {}
        kv_reserve = int((0.65 if self.tp_size > 1 else 1.2) * (1024 ** 3))
        for d in self.devices:
            if d.type == "cuda":
                free_b, _ = torch.cuda.mem_get_info(d)
                vram_free[d] = max(0, int(free_b) - kv_reserve)
            else:
                vram_free[d] = 1 << 50

        # Place main decoder blocks first, then MTP head experts if headroom allows.
        ordered_keys = sorted(k for k in moe_buffers if k >= 0) + ([-1] if -1 in moe_buffers else [])
        for local_i in ordered_keys:
            w1_q, w1_s, w2_q, w2_s, dev = moe_buffers[local_i]
            mlp = self.mtp_head.mlp if local_i == -1 else self.blocks[local_i].mlp
            assert isinstance(mlp, Mistral5LatentMoE)
            can_gpu = dev.type != "cuda" or vram_free[dev] >= per_moe_bytes
            offload = (not can_gpu) and self.ram_offload
            if can_gpu and dev.type == "cuda":
                vram_free[dev] -= per_moe_bytes
            elif offload:
                self.offloaded_moe_blocks += 1
            mlp.experts_offloaded = offload
            if offload:
                if torch.cuda.is_available():
                    mlp.w1_q, mlp.w1_s = w1_q.pin_memory(), w1_s.pin_memory()
                    mlp.w2_q, mlp.w2_s = w2_q.pin_memory(), w2_s.pin_memory()
                else:
                    mlp.w1_q, mlp.w1_s, mlp.w2_q, mlp.w2_s = w1_q, w1_s, w2_q, w2_s
            else:
                mlp.w1_q = w1_q.to(dev)
                mlp.w1_s = w1_s.to(dev)
                mlp.w2_q = w2_q.to(dev)
                mlp.w2_s = w2_s.to(dev)

    def _want_raw_key(self, raw_key: str) -> bool:
        if ".image_tokens_fake_quantizer" in raw_key:
            return False
        if raw_key.startswith(("vision_encoder.", "patch_merger.", "pre_mm_projector_norm.", "mm_embeddings.vision_encoder.", "mm_embeddings.patch_merger.", "mm_embeddings.pre_mm_projector_norm.", "mm_embeddings.vision_language_projection.")):
            return False
        if raw_key.startswith("mtp_"):
            return self.mtp_head is not None
        if raw_key in ("tok_embeddings.weight", "mm_embeddings.tok_embeddings.weight"):
            return self.is_first or self.mtp_head is not None
        if raw_key in ("norm.weight", "output.weight", "wide_residual_readout.read_logit"):
            return self.is_last
        m = _SUBLAYER_RE.match(raw_key)
        if m is None:
            return False
        sub_idx = int(m.group(1))
        if sub_idx >= len(self.cfg.sublayer_blocks):
            return False
        blk_idx = self.cfg.sublayer_blocks[sub_idx]
        return self.start_layer <= blk_idx < self.end_layer

    def _assign_block_tensor(self, blk: Mistral5DecoderBlock, mapped: str, t: torch.Tensor) -> None:
        dev = blk.device_obj
        if mapped == "attn_wr.read_logit":
            blk.attn_wr.read_logit.data = t.to(dev, dtype=torch.float32)
        elif mapped == "attn_wr.write_logit":
            blk.attn_wr.write_logit.data = t.to(dev, dtype=torch.float32)
        elif mapped == "attn_wr.retention_logit":
            blk.attn_wr.retention_logit.data = t.to(dev, dtype=torch.float32)
        elif mapped == "ffn_wr.read_logit" and blk.ffn_wr is not None:
            blk.ffn_wr.read_logit.data = t.to(dev, dtype=torch.float32)
        elif mapped == "ffn_wr.write_logit" and blk.ffn_wr is not None:
            blk.ffn_wr.write_logit.data = t.to(dev, dtype=torch.float32)
        elif mapped == "ffn_wr.retention_logit" and blk.ffn_wr is not None:
            blk.ffn_wr.retention_logit.data = t.to(dev, dtype=torch.float32)
        elif mapped == "mlp.shortcut_wide_residual.read_logit" and isinstance(blk.mlp, Mistral5LatentMoE):
            blk.mlp.shortcut_wide_residual.read_logit.data = t.to(dev, dtype=torch.float32)
        elif mapped == "input_layernorm.weight":
            blk.input_layernorm = t.to(dev, dtype=torch.bfloat16)
        elif mapped == "post_attn_layernorm.weight":
            blk.post_attn_layernorm = t.to(dev, dtype=torch.bfloat16)
        elif mapped == "mlp.shortcut_norm.weight" and isinstance(blk.mlp, Mistral5LatentMoE):
            blk.mlp.shortcut_norm = t.to(dev, dtype=torch.bfloat16)
        elif isinstance(blk.mixer, Mistral5GDPAttention) and mapped.startswith("mixer."):
            sub = mapped.removeprefix("mixer.")
            gdp = blk.mixer
            r, s = self.tp_rank, self.tp_size
            if sub == "wq.weight":
                gdp.wq = _tp_slice(t, 0, r, s).to(dev, dtype=torch.bfloat16)
            elif sub == "wk.weight":
                gdp.wk = _tp_slice(t, 0, r, s).to(dev, dtype=torch.bfloat16)
            elif sub == "wv.weight":
                gdp.wv = _tp_slice(t, 0, r, s).to(dev, dtype=torch.bfloat16)
            elif sub == "wo_gate.weight":
                gdp.wo_gate = _tp_slice(t, 0, r, s).to(dev, dtype=torch.bfloat16)
            elif sub == "wo.weight":
                gdp.wo = _tp_slice(t, 1, r, s).to(dev, dtype=torch.bfloat16)
            elif sub == "w_decay.weight":
                gdp.w_decay = _tp_slice(t, 0, r, s).to(dev, dtype=torch.bfloat16)
            elif sub == "w_beta.weight":
                gdp.w_beta = _tp_slice(t, 0, r, s).to(dev, dtype=torch.bfloat16)
            elif sub == "q_conv1d.weight":
                gdp.q_conv1d = _tp_slice(t, 0, r, s).to(dev, dtype=torch.bfloat16)
            elif sub == "k_conv1d.weight":
                gdp.k_conv1d = _tp_slice(t, 0, r, s).to(dev, dtype=torch.bfloat16)
            elif sub == "v_conv1d.weight":
                gdp.v_conv1d = _tp_slice(t, 0, r, s).to(dev, dtype=torch.bfloat16)
            elif sub == "A_log":
                gdp.A_log = _tp_slice(t, 0, r, s).to(dev, dtype=torch.float32)
            elif sub == "dt_bias":
                gdp.dt_bias = _tp_slice(t, 0, r, s).to(dev, dtype=torch.float32)
            elif sub == "o_norm.weight":
                gdp.o_norm = _tp_slice(t, 0, r, s).to(dev, dtype=torch.bfloat16)
        elif isinstance(blk.mixer, Mistral5SparseMQA) and mapped.startswith("mixer."):
            sub = mapped.removeprefix("mixer.")
            mqa = blk.mixer
            r, s = self.tp_rank, self.tp_size
            if sub == "wq.weight":
                mqa.wq = _tp_slice(t, 0, r, s).to(dev, dtype=torch.bfloat16)
            elif sub == "wk.weight":
                mqa.wk = t.to(dev, dtype=torch.bfloat16)
            elif sub == "wv.weight":
                mqa.wv = t.to(dev, dtype=torch.bfloat16)
            elif sub == "wo.weight":
                mqa.wo = _tp_slice(t, 1, r, s).to(dev, dtype=torch.bfloat16)
            elif mqa.indexer is not None and sub.startswith("indexer."):
                isub = sub.removeprefix("indexer.")
                idx = mqa.indexer
                if isub == "q_input_norm.weight":
                    idx.q_input_norm_w = t.to(dev, dtype=torch.bfloat16)
                elif isub == "q_input_norm.bias":
                    idx.q_input_norm_b = t.to(dev, dtype=torch.bfloat16)
                elif isub == "wq_b.weight":
                    idx.wq_b = t.to(dev, dtype=torch.bfloat16)
                elif isub == "wk.weight":
                    idx.wk = t.to(dev, dtype=torch.bfloat16)
                elif isub == "weights_proj.weight":
                    idx.weights_proj = t.to(dev, dtype=torch.bfloat16)
                elif isub == "k_norm.weight":
                    idx.k_norm_w = t.to(dev, dtype=torch.bfloat16)
                elif isub == "k_norm.bias":
                    idx.k_norm_b = t.to(dev, dtype=torch.bfloat16)
        elif isinstance(blk.mlp, Mistral5DenseFFN) and mapped.startswith("mlp."):
            sub = mapped.removeprefix("mlp.")
            r, s = self.tp_rank, self.tp_size
            if sub == "w1.weight":
                blk.mlp.w1 = _tp_slice(t, 0, r, s).to(dev, dtype=torch.bfloat16)
            elif sub == "w2.weight":
                blk.mlp.w2 = _tp_slice(t, 1, r, s).to(dev, dtype=torch.bfloat16)
        elif isinstance(blk.mlp, Mistral5LatentMoE) and mapped.startswith("mlp."):
            sub = mapped.removeprefix("mlp.")
            moe = blk.mlp
            r, s = self.tp_rank, self.tp_size
            if sub == "gate.weight":
                moe.gate = t.to(dev, dtype=torch.float32)
            elif sub == "router_biases":
                moe.router_biases = t.to(dev, dtype=torch.float32)
            elif sub == "routed_expert_down_proj.weight":
                moe.down_proj = t.to(dev, dtype=torch.bfloat16)
            elif sub == "routed_expert_norm.weight":
                moe.routed_norm = t.to(dev, dtype=torch.bfloat16)
            elif sub == "routed_expert_up_proj.weight":
                moe.up_proj = t.to(dev, dtype=torch.bfloat16)
            elif sub == "shared_experts.w1.weight":
                moe.shared_w1 = _tp_slice(t, 0, r, s).to(dev, dtype=torch.bfloat16)
            elif sub == "shared_experts.w2.weight":
                moe.shared_w2 = _tp_slice(t, 1, r, s).to(dev, dtype=torch.bfloat16)

    @torch.inference_mode()
    def forward_stage(
        self,
        *,
        token_ids: Optional[list[int]] = None,
        streams: Optional[torch.Tensor] = None,
        session_states: list[dict[str, Any]],
        past_len: int = 0,
        all_logits: bool = False,
        sample_pos: Optional[int] = None,
        return_hidden: bool = False,
    ) -> Any:
        if self.is_first:
            assert token_ids is not None and self.embed_tokens is not None
            ids = torch.tensor([token_ids], dtype=torch.long, device=self.devices[0])
            emb = _vocab_parallel_embed(ids, self.embed_tokens, self.vocab_start, self.vocab_local, self.tp_size)
            streams = emb.repeat(1, 1, self.cfg.num_residuals)
        else:
            assert streams is not None

        for i, blk in enumerate(self.blocks):
            if streams.device != blk.device_obj:
                streams = streams.to(blk.device_obj, non_blocking=True)
            streams = blk(streams, session_states[i], self._lut_for(blk.device_obj), past_len=past_len)

        if self.is_last:
            assert self.wide_readout is not None and self.final_norm is not None and self.lm_head is not None
            out_dev = self.devices[-1]
            if streams.device != out_dev:
                streams = streams.to(out_dev)
            if return_hidden:
                h_full = self.wide_readout.read_normed(streams, self.final_norm, self.cfg.norm_eps)
                if all_logits:
                    logits = F.linear(h_full, self.lm_head)
                else:
                    pos = sample_pos if sample_pos is not None else (h_full.shape[1] - 1)
                    logits = F.linear(h_full[:, pos : pos + 1, :], self.lm_head)
                return logits, h_full
            if not all_logits:
                pos = sample_pos if sample_pos is not None else (streams.shape[1] - 1)
                streams = streams[:, pos : pos + 1, :]
            x = self.wide_readout.read_normed(streams, self.final_norm, self.cfg.norm_eps)
            return F.linear(x, self.lm_head)
        return streams

    @torch.no_grad()
    def capture_graphs(self) -> bool:
        """Capture full per-device CUDA/HIP Graphs for T in (1, 2, 3, 4) + MTP head graphs.

        Supports `max_seq` up to 8192 (dynamically sized to available VRAM headroom across TP ranks)
        by capturing zero-overhead dense graphs for `pos <= dsa_topk` AND graph-safe Triton DSA
        sparse graphs for `dsa_topk < pos <= max_seq` sharing a single CUDA/HIP graph memory pool.
        """
        if (
            not _HAS_TRITON
            or not self.blocks
            or self.devices[0].type != "cuda"
            or self.offloaded_moe_blocks > 0
            or os.environ.get("USWARM_MISTRAL5_GRAPHS", "1").strip().lower() in ("0", "false", "no")
        ):
            return False

        dsa_topk = int(self.cfg.dsa_topk or 2048)
        req_max = int(os.environ.get("USWARM_MISTRAL5_MAX_GRAPH_SEQ", "8192") or 8192)
        req_max = max(min(dsa_topk, 2048), min(req_max, int(self.cfg.max_position_embeddings or 8192)))

        # Calculate exact static KV + indexer bytes per token on every device before allocating.
        bytes_per_tok_by_dev: dict[torch.device, int] = {}
        for blk in self.blocks:
            if isinstance(blk.mixer, Mistral5SparseMQA):
                bpt = 2 * blk.mixer.n_kv_heads * blk.mixer.head_dim * 2  # k_buf + v_buf (bf16)
                if blk.mixer.indexer is not None:
                    bpt += blk.mixer.indexer.head_dim * 2  # idx_k_buf (bf16)
                bytes_per_tok_by_dev[blk.device_obj] = bytes_per_tok_by_dev.get(blk.device_obj, 0) + bpt
        if self.mtp_head is not None:
            mdev = self.mtp_head.device_obj
            mbpt = 2 * self.mtp_head.mixer.n_kv_heads * self.mtp_head.mixer.head_dim * 2
            if self.mtp_head.mixer.indexer is not None:
                mbpt += self.mtp_head.mixer.indexer.head_dim * 2
            bytes_per_tok_by_dev[mdev] = bytes_per_tok_by_dev.get(mdev, 0) + mbpt

        # Reserve >= 512 MiB per GPU for shared graph pool + workspace + RCCL/NCCL buffers.
        safety_reserve = 512 * 1024 * 1024
        min_seq = min(dsa_topk, 2048)
        max_seq = req_max
        for d, bpt in bytes_per_tok_by_dev.items():
            if d.type == "cuda" and bpt > 0:
                free_b, _ = torch.cuda.mem_get_info(d)
                avail = max(0, int(free_b) - safety_reserve)
                eff_bpt = bpt + 16  # + sparse score buffer margin (4 * fp32 per token)
                cap_for_dev = avail // eff_bpt
                if cap_for_dev < min_seq:
                    max_seq = min(max_seq, min_seq)
                else:
                    max_seq = min(max_seq, max(min_seq, (cap_for_dev // 1024) * 1024))
        max_seq = max(min_seq, max_seq)
        # Synchronize `max_seq` across all TP ranks so every rank captures identical graphs.
        if self.tp_size > 1:
            ms_t = torch.tensor([max_seq], device=self.devices[0], dtype=torch.int64)
            torch.distributed.all_reduce(ms_t, op=torch.distributed.ReduceOp.MIN)
            max_seq = int(ms_t.item())

        self.max_graph_seq = max_seq
        self._graph_states = []
        for blk in self.blocks:
            dev = blk.device_obj
            slot: dict[str, Any] = {}
            if isinstance(blk.mixer, Mistral5GDPAttention):
                k_prev = blk.mixer.conv_k - 1
                slot["conv_qkv"] = torch.zeros((1, blk.mixer.qkv_total, k_prev), device=dev, dtype=torch.bfloat16)
                slot["ssm"] = torch.zeros((1, blk.mixer.n_v_heads, blk.mixer.v_dim, blk.mixer.qk_dim), device=dev, dtype=torch.float32)
                slot["ckpt_conv_buf"] = torch.empty((3, 1, blk.mixer.qkv_total, k_prev), device=dev, dtype=torch.bfloat16)
                slot["ckpt_ssm_buf"] = torch.empty((3, 1, blk.mixer.n_v_heads, blk.mixer.v_dim, blk.mixer.qk_dim), device=dev, dtype=torch.float32)
            elif isinstance(blk.mixer, Mistral5SparseMQA):
                slot["k_buf"] = torch.empty((1, 1, max_seq, blk.mixer.head_dim), device=dev, dtype=torch.bfloat16)
                slot["v_buf"] = torch.empty((1, 1, max_seq, blk.mixer.head_dim), device=dev, dtype=torch.bfloat16)
                slot["kv_len"] = 0
                if blk.mixer.indexer is not None:
                    slot["idx_k_buf"] = torch.empty((1, max_seq, blk.mixer.indexer.head_dim), device=dev, dtype=torch.bfloat16)
                    slot["idx_k_len"] = 0
            self._graph_states.append(slot)

        # Group contiguous blocks by GPU device (e.g. [cuda:0 -> 0..19, cuda:1 -> 20..39]).
        seg_defs: list[tuple[torch.device, list[int]]] = []
        for idx, blk in enumerate(self.blocks):
            if not seg_defs or seg_defs[-1][0] != blk.device_obj:
                seg_defs.append((blk.device_obj, [idx]))
            else:
                seg_defs[-1][1].append(idx)

        wire_dim = self.cfg.dim * self.cfg.num_residuals
        self._graph_segments = []
        seg_pools: dict[torch.device, Any] = {}
        for seg_i, (dev, blk_indices) in enumerate(seg_defs):
            is_first_seg = (seg_i == 0) and self.is_first
            is_last_seg = (seg_i == len(seg_defs) - 1) and self.is_last
            lut = self._lut_for(dev)
            has_indexed_mqa = any(
                isinstance(self.blocks[bi].mixer, Mistral5SparseMQA) and self.blocks[bi].mixer.indexer is not None
                for bi in blk_indices
            )
            need_sparse = has_indexed_mqa and max_seq > dsa_topk
            modes = (False, True) if need_sparse else (False,)
            seg_graphs: dict[int, dict[str, Any]] = {}
            seg_graphs_sparse: dict[int, dict[str, Any]] = {}
            with torch.cuda.device(dev):
                cap_stream = torch.cuda.Stream(device=dev)
                pool = seg_pools.get(dev)
                if pool is None:
                    pool = torch.cuda.graph_pool_handle()
                    seg_pools[dev] = pool
                for T in (1, 2, 3, 4):
                    pos_buf = torch.zeros((1,), device=dev, dtype=torch.int32)
                    tok_buf = torch.ones((1, T), device=dev, dtype=torch.long) if is_first_seg else None
                    in_buf = None if is_first_seg else torch.zeros((1, T, wire_dim), device=dev, dtype=torch.bfloat16)
                    out_buf = None if is_last_seg else torch.empty((1, T, wire_dim), device=dev, dtype=torch.bfloat16)
                    h_out_buf = torch.empty((1, T, self.cfg.dim), device=dev, dtype=torch.bfloat16) if is_last_seg else None
                    logits_buf = torch.empty((1, T, self.vocab_local), device=dev, dtype=torch.bfloat16) if is_last_seg else None
                    preds_buf = torch.empty((T,), device=dev, dtype=torch.int64) if is_last_seg else None

                    for is_sparse in modes:
                        def _run_seg(sp: bool = is_sparse) -> None:
                            if is_first_seg:
                                assert tok_buf is not None and self.embed_tokens is not None
                                st = _vocab_parallel_embed(tok_buf, self.embed_tokens, self.vocab_start, self.vocab_local, self.tp_size).repeat(1, 1, self.cfg.num_residuals)
                            else:
                                assert in_buf is not None
                                st = in_buf
                            for bi in blk_indices:
                                st = self.blocks[bi](st, self._graph_states[bi], lut, graph_pos=pos_buf, graph_sparse=sp)
                            if is_last_seg:
                                assert self.wide_readout is not None and self.final_norm is not None and self.lm_head is not None
                                assert h_out_buf is not None and logits_buf is not None and preds_buf is not None
                                hf = self.wide_readout.read_normed(st, self.final_norm, self.cfg.norm_eps)
                                torch.matmul(hf, self.lm_head.t(), out=logits_buf)
                                h_out_buf.copy_(hf)
                                preds_buf.copy_(_vocab_parallel_argmax(logits_buf[0], self.vocab_start, self.tp_size))
                            else:
                                assert out_buf is not None
                                out_buf.copy_(st)

                        cap_stream.wait_stream(torch.cuda.current_stream(dev))
                        with torch.cuda.stream(cap_stream):
                            pos_buf.zero_()
                            _run_seg()
                            if is_sparse:
                                pos_buf.fill_(min(max_seq - T, dsa_topk + 2))
                                _run_seg()
                                pos_buf.zero_()
                            else:
                                _run_seg()
                        torch.cuda.current_stream(dev).wait_stream(cap_stream)
                        torch.cuda.synchronize(dev)
                        if self.tp_size > 1:
                            torch.distributed.barrier()

                        g = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(g, pool=pool, stream=cap_stream):
                            _run_seg()
                        torch.cuda.synchronize(dev)

                        g_entry = {
                            "graph": g,
                            "pos_buf": pos_buf,
                            "tok_buf": tok_buf,
                            "in_buf": in_buf,
                            "out_buf": out_buf,
                            "h_out_buf": h_out_buf,
                            "logits_buf": logits_buf,
                            "preds_buf": preds_buf,
                        }
                        if is_sparse:
                            seg_graphs_sparse[T] = g_entry
                        else:
                            seg_graphs[T] = g_entry
            self._graph_segments.append({
                "device": dev,
                "is_first": is_first_seg,
                "is_last": is_last_seg,
                "graphs": seg_graphs,
                "graphs_sparse": seg_graphs_sparse,
            })

        # Capture MTP head graphs too (on last device, sharing its graph memory pool).
        if self.mtp_head is not None and self.lm_head is not None:
            self.mtp_head.capture_graphs(
                max_seq,
                self._lut_for(self.mtp_head.device_obj),
                self.lm_head,
                embed_tokens=self.embed_tokens,
                graph_pool=seg_pools.get(self.mtp_head.device_obj),
            )

        # Reset graph states to zero after warmup/capture.
        self.reset_graph_states()
        self.graphs_ready = True
        return True

    @torch.no_grad()
    def reset_graph_states(self) -> None:
        for slot in self._graph_states:
            if "conv_qkv" in slot:
                slot["conv_qkv"].zero_()
                slot["ssm"].zero_()
                slot.pop("ckpts", None)
                slot.pop("ckpt_base", None)
                slot.pop("ckpt_len", None)
            if "kv_len" in slot:
                slot["kv_len"] = 0
            if "idx_k_len" in slot:
                slot["idx_k_len"] = 0

    @torch.inference_mode()
    def forward_graph(
        self,
        *,
        token_ids: Optional[list[int]] = None,
        streams: Optional[torch.Tensor] = None,
        past_len: int = 0,
    ) -> Any:
        T = len(token_ids) if token_ids is not None else int(streams.shape[1])  # type: ignore[union-attr]
        dsa_topk = int(self.cfg.dsa_topk or 2048)
        want_sparse = (past_len + T) > dsa_topk
        prev_out: Optional[torch.Tensor] = streams
        last_entry: Optional[dict[str, Any]] = None
        for seg in self._graph_segments:
            dev = seg["device"]
            sp_map = seg.get("graphs_sparse")
            entry = sp_map[T] if (want_sparse and sp_map) else seg["graphs"][T]
            entry["pos_buf"].fill_(past_len)
            if seg["is_first"]:
                assert token_ids is not None
                entry["tok_buf"].copy_(torch.tensor([token_ids], dtype=torch.long, device=dev), non_blocking=True)
            else:
                assert prev_out is not None
                entry["in_buf"].copy_(prev_out, non_blocking=True)
            with torch.cuda.device(dev):
                entry["graph"].replay()
            if seg["is_last"]:
                last_entry = entry
            else:
                prev_out = entry["out_buf"]

        # Update metadata on graph slots (zero GPU work) so truncate/eager-interop stay exact.
        new_len = past_len + T
        for slot in self._graph_states:
            if "kv_len" in slot:
                slot["kv_len"] = new_len
            if "idx_k_len" in slot:
                slot["idx_k_len"] = new_len
            if "ckpt_conv_buf" in slot:
                slot.pop("ckpts", None)
                if T > 1:
                    slot["ckpt_base"] = past_len
                    slot["ckpt_len"] = T - 1
                else:
                    slot.pop("ckpt_base", None)
                    slot.pop("ckpt_len", None)

        if self.is_last:
            assert last_entry is not None
            return last_entry["logits_buf"], last_entry["h_out_buf"], last_entry["preds_buf"]
        assert prev_out is not None
        return prev_out


# ---------------------------------------------------------------------------
# StageServer-compatible Backend
# ---------------------------------------------------------------------------

def _resolve_devices(requested: str) -> list[torch.device]:
    if requested != "auto":
        return [torch.device(requested)]
    if torch.cuda.is_available():
        count = torch.cuda.device_count()
        return [torch.device(f"cuda:{i}") for i in range(max(1, count))]
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return [torch.device("mps")]
    return [torch.device("cpu")]


class Mistral5StageBackend:
    """Drop-in StageServer backend for Mistral 5 (NemoChonk Nano & Flash)."""

    backend_name = "torch"

    def __init__(self, device: str = "auto") -> None:
        self.requested_device = device
        dist = getattr(torch, "distributed", None)
        if dist is not None and dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
            self.tp_rank = int(dist.get_rank())
            self.tp_size = int(dist.get_world_size())
            local_rank = int(os.environ.get("LOCAL_RANK", str(self.tp_rank)) or self.tp_rank)
            self.devices = [torch.device(f"cuda:{local_rank}")]
        else:
            self.tp_rank = 0
            self.tp_size = 1
            self.devices = _resolve_devices(device)
        self.model: Optional[Mistral5StageModel] = None
        self.cfg: Optional[Mistral5Config] = None
        self.model_dir: str = ""
        self.num_layers: int = 0
        self.hidden_size: int = 0
        self.wire_hidden_size: int = 0
        self.sessions: dict[str, list[dict[str, Any]]] = {}
        self.session_lens: dict[str, int] = {}
        self._graph_sid: Optional[str] = None

    def info(self) -> dict[str, Any]:
        mtp_info = self.model.mtp_head.info() if (self.model and self.model.mtp_head is not None) else None
        return {
            "backend": self.backend_name,
            "architecture": "mistral_large5",
            "device": str(self.devices[0]),
            "devices": [str(d) for d in self.devices],
            "num_layers": self.num_layers,
            "hidden_size": self.hidden_size,
            "wire_hidden_size": self.wire_hidden_size,
            "start_layer": self.model.start_layer if self.model else 0,
            "end_layer": self.model.end_layer if self.model else 0,
            "offloaded_moe_blocks": self.model.offloaded_moe_blocks if self.model else 0,
            "triton_mxfp4": bool(_HAS_TRITON and self.devices[0].type == "cuda"),
            "cuda_graphs": bool(self.model and self.model.graphs_ready),
            "max_graph_seq": self.model.max_graph_seq if self.model else 0,
            "supports_batch": True,
            "tp_size": self.tp_size,
            "mtp_head": mtp_info,
        }

    def open(self, model_dir: str, start_layer: int, end_layer: int, **extra: Any) -> dict[str, Any]:
        params = json.loads((Path(model_dir) / "params.json").read_text(encoding="utf-8"))
        cfg = Mistral5Config.from_params(params)
        if start_layer < 0 or end_layer > cfg.num_blocks or start_layer >= end_layer:
            raise ValueError(f"Invalid Mistral 5 block range [{start_layer}, {end_layer}) for {cfg.num_blocks} blocks")
        if self.tp_size > 1:
            if (
                cfg.gdp_qk_heads % self.tp_size != 0
                or cfg.gdp_v_heads % self.tp_size != 0
                or cfg.n_heads % self.tp_size != 0
                or cfg.hidden_dim % self.tp_size != 0
                or cfg.expert_hidden_dim % self.tp_size != 0
                or (cfg.expert_hidden_dim // self.tp_size) % 32 != 0
                or cfg.vocab_size % self.tp_size != 0
            ):
                raise ValueError(f"Mistral 5 dimensions are not divisible by tp_size={self.tp_size}")
        ram_offload = os.environ.get("USWARM_RAM_OFFLOAD", "1").strip().lower() not in ("0", "false", "no")
        model = Mistral5StageModel(
            cfg,
            start_layer,
            end_layer,
            self.devices,
            ram_offload=ram_offload,
            tp_rank=self.tp_rank,
            tp_size=self.tp_size,
        )
        model.load_weights(model_dir)
        # Prepare lightweight per-row INT8 draft lm_head BEFORE graph capture (if VRAM headroom >= 900 MiB).
        if model.mtp_head is not None and model.lm_head is not None:
            try:
                model.mtp_head.prepare_int8_draft_head(model.lm_head)
            except Exception:
                model.mtp_head._draft_lm_head_q = None
                model.mtp_head._draft_lm_head_s = None
        self.cfg = cfg
        self.model = model
        self.model_dir = model_dir
        self.num_layers = cfg.num_blocks
        self.hidden_size = cfg.dim
        self.wire_hidden_size = cfg.dim * cfg.num_residuals
        self.sessions.clear()
        self.session_lens.clear()
        self._graph_sid = None
        # Capture CUDA/HIP Graphs for T in (1..4) + MTP head (also warms up all Triton kernels).
        if self.devices[0].type == "cuda":
            captured = False
            try:
                captured = model.capture_graphs()
            except Exception as exc:
                import sys as _sys
                print(f"[mistral5] CUDA/HIP graph capture skipped: {exc}", file=_sys.stderr, flush=True)
                model.graphs_ready = False
            if self.tp_rank == 0:
                import sys as _sys
                print(
                    f"[mistral5] ready tp={self.tp_size} offloaded={model.offloaded_moe_blocks} "
                    f"graphs={model.graphs_ready} max_graph_seq={model.max_graph_seq} "
                    f"mtp_k3={bool(model.mtp_head and model.mtp_head._graphs_k3)} "
                    f"int8_draft={bool(model.mtp_head and model.mtp_head.has_int8_draft_head)}",
                    file=_sys.stderr,
                    flush=True,
                )
            if not captured:
                try:
                    dummy_states = [{} for _ in range(len(model.blocks))]
                    if model.is_first:
                        res_w = model.forward_stage(token_ids=[1], session_states=dummy_states, past_len=0, return_hidden=(model.mtp_head is not None))
                    else:
                        dummy_in = torch.zeros((1, 1, self.wire_hidden_size), device=self.devices[0], dtype=torch.bfloat16)
                        res_w = model.forward_stage(streams=dummy_in, session_states=dummy_states, past_len=0, return_hidden=(model.mtp_head is not None))
                    if model.mtp_head is not None and isinstance(res_w, tuple) and model.embed_tokens is not None and model.lm_head is not None:
                        _, h_w = res_w
                        model.mtp_head.ingest_and_draft(
                            "__warmup__",
                            h_w,
                            [1],
                            k=1,
                            fp4_lut=model._lut_for(model.mtp_head.device_obj),
                            embed_tokens=model.embed_tokens,
                            lm_head=model.lm_head,
                        )
                        model.mtp_head.close_session("__warmup__")
                    torch.cuda.synchronize()
                except Exception:
                    pass
        return self.info()

    def _get_session(self, sid: str) -> list[dict[str, Any]]:
        assert self.model is not None
        st = self.sessions.get(sid)
        if st is None:
            if self.model.graphs_ready and self._graph_sid is None:
                self.model.reset_graph_states()
                self._graph_sid = sid
                st = self.model._graph_states
            else:
                st = [{} for _ in range(len(self.model.blocks))]
            self.sessions[sid] = st
            self.session_lens[sid] = 0
        return st

    @torch.no_grad()
    def truncate(self, sid: str, length: int) -> None:
        st = self.sessions.get(sid)
        if st is None:
            return
        if length <= 0:
            self.close_session(sid)
            return
        for slot in st:
            if "kv_len" in slot and slot["kv_len"] > length:
                slot["kv_len"] = length
            if "idx_k_len" in slot and slot["idx_k_len"] > length:
                slot["idx_k_len"] = length
            cbase = slot.get("ckpt_base")
            clen = int(slot.get("ckpt_len") or 0)
            if cbase is not None and cbase < length <= cbase + clen:
                idx = length - cbase - 1
                slot["conv_qkv"].copy_(slot["ckpt_conv_buf"][idx])
                slot["ssm"].copy_(slot["ckpt_ssm_buf"][idx])
                slot.pop("ckpt_base", None)
                slot.pop("ckpt_len", None)
                continue
            ckpts = slot.get("ckpts")
            if isinstance(ckpts, dict) and length in ckpts:
                cqkv, ssm = ckpts[length]
                if "ckpt_conv_buf" in slot:
                    slot["conv_qkv"].copy_(cqkv)
                    slot["ssm"].copy_(ssm)
                else:
                    slot["conv_qkv"] = cqkv
                    slot["ssm"] = ssm
                slot.pop("ckpts", None)
        self.session_lens[sid] = min(self.session_lens.get(sid, 0), length)
        if self.model is not None and self.model.mtp_head is not None:
            self.model.mtp_head.truncate(sid, length)

    def close_session(self, sid: str) -> None:
        self.sessions.pop(sid, None)
        self.session_lens.pop(sid, None)
        if sid == self._graph_sid:
            self._graph_sid = None
        if self.model is not None and self.model.mtp_head is not None:
            self.model.mtp_head.close_session(sid)

    def close(self, sid: Optional[str] = None, save_prefix_id: Optional[str] = None) -> dict[str, Any]:
        del save_prefix_id
        if sid is not None:
            self.close_session(str(sid))
            return {"closed": True, "session_id": str(sid)}
        self.sessions.clear()
        self.session_lens.clear()
        self._graph_sid = None
        if self.model is not None and self.model.mtp_head is not None:
            self.model.mtp_head.clear()
        self.model = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return {"closed": True}

    def _decode_payload(self, payload: bytes, seq_len: int, wire_dtype: str, batch_size: int = 1) -> torch.Tensor:
        shape = (batch_size, seq_len, self.wire_hidden_size)
        if wire_dtype == "mxfp8":
            arr = decode_mxfp8_numpy(payload, shape)
        elif wire_dtype == "int8":
            arr = decode_int8_numpy(payload, shape)
        elif wire_dtype == "fp32":
            arr = np.frombuffer(payload, dtype=np.float32).reshape(shape).copy()
        else:
            arr = bf16_bytes_to_f32(payload, shape)
        return torch.from_numpy(np.ascontiguousarray(arr)).to(device=self.devices[0], dtype=torch.bfloat16)

    def _encode_payload(self, tensor: torch.Tensor, wire_dtype: str) -> Tuple[bytes, str]:
        arr = tensor.detach().to("cpu", dtype=torch.float32).numpy()
        if wire_dtype == "mxfp8":
            return encode_mxfp8_numpy(arr), "mxfp8"
        if wire_dtype == "int8":
            return encode_int8_numpy(arr), "int8"
        if wire_dtype == "fp32":
            return np.ascontiguousarray(arr, dtype=np.float32).tobytes(), "fp32"
        return f32_to_bf16_bytes(arr), "bf16"

    def _forward_core(
        self,
        meta: dict[str, Any],
        streams_in: Optional[torch.Tensor],
        token_ids: Optional[list[int]],
        seq_len: int,
    ) -> Tuple[dict[str, Any], Optional[torch.Tensor]]:
        assert self.model is not None and self.cfg is not None
        sid = str(meta["session_id"])
        if meta.get("truncate_to") is not None:
            self.truncate(sid, int(meta["truncate_to"]))

        states = self._get_session(sid)
        past_len = self.session_lens.get(sid, 0)

        draft_ids = meta.get("draft_ids")
        need_all_logits = isinstance(draft_ids, list) and len(draft_ids) > 0
        raw_sample_pos = meta.get("sample_pos")
        sample_pos = int(raw_sample_pos) if raw_sample_pos is not None else None
        eagle_k = int(meta.get("eagle3_k") or 0)
        lookahead_k = max(0, min(4, int(meta.get("eagle3_lookahead_k") or 0)))
        want_mtp = (
            self.model.is_last
            and self.model.mtp_head is not None
            and eagle_k > 0
            and not bool(meta.get("prefill_only"))
        )

        use_graph = (
            self.model.graphs_ready
            and sid == self._graph_sid
            and seq_len in (1, 2, 3, 4)
            and (past_len + seq_len) <= self.model.max_graph_seq
            and sample_pos is None
        )
        preds_gpu: Optional[torch.Tensor] = None
        h_full: Optional[torch.Tensor] = None
        if use_graph:
            g_out = self.model.forward_graph(token_ids=token_ids, streams=streams_in, past_len=past_len)
            if self.model.is_last:
                out, h_full, preds_gpu = g_out
            else:
                out = g_out
        else:
            out = self.model.forward_stage(
                token_ids=token_ids,
                streams=streams_in,
                session_states=states,
                past_len=past_len,
                all_logits=need_all_logits,
                sample_pos=sample_pos,
                return_hidden=want_mtp,
            )
            if self.model.is_last and want_mtp and isinstance(out, tuple):
                out, h_full = out

        self.session_lens[sid] = past_len + seq_len

        if self.model.is_last:
            temperature = float(meta.get("temperature") or 0.0)
            top_p = float(meta.get("top_p") if meta.get("top_p") is not None else 1.0)
            seed = meta.get("seed")
            if need_all_logits:
                draft_ints = [int(x) for x in draft_ids]
                if temperature <= 0.0:
                    if preds_gpu is not None:
                        preds = [int(x) for x in preds_gpu.tolist()]
                    else:
                        preds = [int(x) for x in _vocab_parallel_argmax(out[0], self.model.vocab_start, self.tp_size).tolist()]
                else:
                    # 100% GPU-resident VocabParallel verification (transfers ONLY winning token IDs to CPU!).
                    preds_t = _vocab_parallel_sample(
                        out[0],
                        self.model.vocab_start,
                        self.tp_size,
                        temperature=temperature,
                        top_p=top_p,
                        seed=seed,
                        base_pos=past_len,
                    )
                    preds = [int(x) for x in preds_t.tolist()]
                accepted = 0
                emitted: list[int] = []
                n_rows = len(preds)
                for i, d_id in enumerate(draft_ints):
                    if i >= n_rows:
                        break
                    if preds[i] == d_id:
                        emitted.append(d_id)
                        accepted += 1
                    else:
                        emitted.append(preds[i])
                        break
                else:
                    if n_rows > len(draft_ints):
                        emitted.append(preds[len(draft_ints)])
                rep: dict[str, Any] = {
                    "accepted_count": accepted,
                    "tokens": emitted,
                    "seq_len": seq_len,
                }
            else:
                if temperature <= 0.0:
                    if preds_gpu is not None:
                        tok = int(preds_gpu[-1].item())
                    else:
                        tok = int(_vocab_parallel_argmax(out[0, -1:], self.model.vocab_start, self.tp_size).item())
                else:
                    sample_abs_pos = (past_len + sample_pos) if sample_pos is not None else (past_len + seq_len - 1)
                    tok = int(_vocab_parallel_sample(
                        out[0, -1:],
                        self.model.vocab_start,
                        self.tp_size,
                        temperature=temperature,
                        top_p=top_p,
                        seed=seed,
                        base_pos=sample_abs_pos,
                    ).item())
                emitted = [tok]
                rep = {"tokens": emitted, "seq_len": seq_len}

            if want_mtp and h_full is not None and emitted and self.model.mtp_head is not None and self.model.embed_tokens is not None and self.model.lm_head is not None:
                if past_len == 0 and meta.get("eagle3_prompt_tail") is not None:
                    shifted = [int(x) for x in meta["eagle3_prompt_tail"]] + [int(emitted[0])]
                else:
                    shifted = [int(x) for x in emitted]
                eos_raw = meta.get("eos_token_ids")
                eos_set = set(int(x) for x in eos_raw) if eos_raw else None
                eff_k = min(eagle_k, self.model.mtp_head.depth)
                total_k = eff_k + lookahead_k
                draft_base_pos = (past_len + len(emitted)) if need_all_logits else (past_len + seq_len)
                drafts = self.model.mtp_head.ingest_and_draft(
                    sid,
                    h_full[:, : len(shifted), :],
                    shifted,
                    k=total_k,
                    fp4_lut=self.model._lut_for(self.model.mtp_head.device_obj),
                    embed_tokens=self.model.embed_tokens,
                    lm_head=self.model.lm_head,
                    eos_token_ids=eos_set,
                    temperature=temperature,
                    top_p=top_p,
                    seed=seed,
                    draft_base_pos=draft_base_pos,
                )
                if drafts:
                    if lookahead_k > 0 and len(drafts) > eff_k:
                        rep["next_draft_ids"] = drafts[:eff_k]
                        rep["next_lookahead_ids"] = drafts[eff_k:]
                    else:
                        rep["next_draft_ids"] = drafts
            return rep, None

        return {"seq_len": seq_len, "hidden_size": self.wire_hidden_size}, out

    def forward(self, meta: dict[str, Any], payload: bytes) -> Tuple[dict[str, Any], bytes]:
        assert self.model is not None and self.cfg is not None
        if self.model.is_first:
            token_ids: Optional[list[int]] = [int(x) for x in meta["token_ids"]]
            seq_len = len(token_ids)
            streams_in = None
        else:
            token_ids = None
            seq_len = int(meta["seq_len"])
            wire_dtype = str(meta.get("wire_dtype", "bf16"))
            streams_in = self._decode_payload(payload, seq_len, wire_dtype)

        rep, out_tensor = self._forward_core(meta, streams_in, token_ids, seq_len)
        if self.model.is_last:
            return rep, b""

        assert out_tensor is not None
        out_wire = str(meta.get("out_wire_dtype", meta.get("wire_dtype", "bf16")))
        out_bytes, actual_wire = self._encode_payload(out_tensor, out_wire)
        return {
            "seq_len": seq_len,
            "wire_dtype": actual_wire,
            "hidden_size": self.wire_hidden_size,
        }, out_bytes

    def forward_batch(self, meta: dict[str, Any], payload: bytes) -> Tuple[dict[str, Any], bytes]:
        assert self.model is not None and self.cfg is not None

        # Primary StageForwarder / StageServer contract: `session_ids` + `token_ids` + per-session sampling params.
        if "session_ids" in meta:
            session_ids = [str(s) for s in (meta.get("session_ids") or [])]
            B = len(session_ids)
            in_dtype = str(meta.get("wire_dtype", "bf16"))
            out_dtype = str(meta.get("out_wire_dtype") or in_dtype or "bf16")
            seq_len = int(meta.get("seq_len") or 1)
            if B == 0:
                if self.model.is_last:
                    return {"session_ids": [], "sampled": True, "tokens": []}, b""
                return {
                    "session_ids": [],
                    "batch_size": 0,
                    "seq_len": seq_len,
                    "hidden_size": self.wire_hidden_size,
                    "wire_dtype": out_dtype,
                }, b""

            temps = meta.get("temperatures") or []
            top_ps = meta.get("top_ps") or []
            seeds = meta.get("seeds") or []
            raw_toks = meta.get("token_ids")

            streams_batch: Optional[torch.Tensor] = None
            if not self.model.is_first:
                streams_batch = self._decode_payload(payload, seq_len, in_dtype, batch_size=B)

            out_tokens: list[int] = []
            out_tensors: list[torch.Tensor] = []
            for i, sid in enumerate(session_ids):
                temp_i = float(temps[i]) if (i < len(temps) and temps[i] is not None) else 0.0
                top_p_i = float(top_ps[i]) if (i < len(top_ps) and top_ps[i] is not None) else 1.0
                seed_i = seeds[i] if i < len(seeds) else None
                item_meta: dict[str, Any] = {
                    "session_id": sid,
                    "seq_len": seq_len,
                    "wire_dtype": in_dtype,
                    "out_wire_dtype": out_dtype,
                    "temperature": temp_i,
                    "top_p": top_p_i,
                    "seed": seed_i,
                }
                if self.model.is_first:
                    assert raw_toks is not None
                    t_item = raw_toks[i]
                    tok_list: Optional[list[int]] = [int(x) for x in t_item] if isinstance(t_item, list) else [int(t_item)]
                    item_seq = len(tok_list)
                    item_streams = None
                else:
                    assert streams_batch is not None
                    tok_list = None
                    item_seq = seq_len
                    item_streams = streams_batch[i : i + 1]

                rm, out_t = self._forward_core(item_meta, item_streams, tok_list, item_seq)
                if self.model.is_last:
                    toks_i = rm.get("tokens") or []
                    out_tokens.append(int(toks_i[0]))
                else:
                    assert out_t is not None
                    # Clone so static graph `out_buf` cannot be aliased across sessions.
                    out_tensors.append(out_t.clone())

            if self.model.is_last:
                return {"session_ids": session_ids, "sampled": True, "tokens": out_tokens}, b""

            stacked = torch.cat(out_tensors, dim=0)
            out_bytes, actual_wire = self._encode_payload(stacked, out_dtype)
            return {
                "session_ids": session_ids,
                "batch_size": B,
                "seq_len": seq_len,
                "hidden_size": self.wire_hidden_size,
                "wire_dtype": actual_wire,
            }, out_bytes

        # Legacy `items` batch contract (retained for backwards compatibility).
        items = meta.get("items") or []
        results: list[dict[str, Any]] = []
        out_chunks: list[bytes] = []
        offset = 0
        for item in items:
            plen = int(item.get("payload_len", 0))
            sub_payload = payload[offset : offset + plen]
            offset += plen
            rm, rp = self.forward(item, sub_payload)
            rm["payload_len"] = len(rp)
            results.append(rm)
            if rp:
                out_chunks.append(rp)
        return {"items": results}, b"".join(out_chunks)

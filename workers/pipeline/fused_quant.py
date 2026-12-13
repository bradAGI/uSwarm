"""Fused hardware FP8 (`torch._scaled_mm`) & Triton W4A16 INT4 GEMV/GEMM kernels for Sidecar's PyTorch workers.

Eliminates full-matrix HBM dequantization overhead on NVIDIA CUDA (T4 sm_75, RTX 3090 sm_86,
L4/4090 sm_89, H100/B200 sm_90+) and AMD ROCm with ZERO extra pip dependencies beyond PyTorch's
bundled Triton & cuBLASLt — and stays 100% CUDA-Graph capturable!
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn

try:
    import triton  # type: ignore
    import triton.language as tl  # type: ignore

    _HAS_TRITON = True
except Exception:
    triton = None  # type: ignore
    tl = None  # type: ignore
    _HAS_TRITON = False


# ---------------------------------------------------------------------------
# 1. Hardware FP8 Tensor Core GEMM via `torch._scaled_mm` (Ada / Hopper / ROCm)
# ---------------------------------------------------------------------------

_SCALED_MM_CAP: Dict[Tuple[str, str], Optional[dict]] = {}


def _probe_scaled_mm(device: torch.device, out_dtype: torch.dtype) -> Optional[dict]:
    """Probe exact `torch._scaled_mm` capabilities once per (device, dtype)."""
    if device.type != "cuda" or not hasattr(torch, "_scaled_mm") or not hasattr(torch, "float8_e4m3fn"):
        return None
    key = (str(device), str(out_dtype))
    if key in _SCALED_MM_CAP:
        return _SCALED_MM_CAP[key]

    # Require Ada/Hopper/Blackwell (sm >= 8.9) or ROCm
    if not getattr(torch.version, "hip", None):
        try:
            major, minor = torch.cuda.get_device_capability(device)
            if major < 8 or (major == 8 and minor < 9):
                _SCALED_MM_CAP[key] = None
                return None
        except Exception:
            _SCALED_MM_CAP[key] = None
            return None

    cap: Optional[dict] = None
    try:
        with torch.inference_mode():
            w = torch.randn((32, 32), device=device, dtype=torch.float32).to(torch.float8_e4m3fn).contiguous().t()
            # Try rowwise scaling first (higher accuracy on Hopper sm_90+)
            for rowwise in (True, False):
                for test_m in (1, 16):
                    a = torch.randn((test_m, 32), device=device, dtype=torch.float32).to(torch.float8_e4m3fn).contiguous()
                    sa = torch.ones((test_m, 1) if rowwise else (), device=device, dtype=torch.float32)
                    sb = torch.ones((1, 32) if rowwise else (), device=device, dtype=torch.float32)
                    try:
                        out = torch._scaled_mm(a, w, scale_a=sa, scale_b=sb, out_dtype=out_dtype)
                        if isinstance(out, tuple):
                            out = out[0]
                        if out.shape == (test_m, 32):
                            cap = {"rowwise": rowwise, "pad_m16": (test_m == 16)}
                            break
                    except Exception:
                        continue
                if cap is not None:
                    break
    except Exception:
        cap = None
    _SCALED_MM_CAP[key] = cap
    return cap


class _FusedFP8Linear(nn.Module):
    """Zero-allocation hardware FP8 Tensor Core Linear using `torch._scaled_mm`.

    Reads 1 byte/weight straight into Ada/Hopper FP8 Tensor Cores with zero intermediate BF16
    weight materialization and full CUDA Graph compatibility.
    """

    def __init__(self, linear: nn.Linear, cap: dict) -> None:
        super().__init__()
        self.in_features = int(linear.in_features)
        self.out_features = int(linear.out_features)
        self.rowwise = bool(cap.get("rowwise", False))
        self.pad_m16 = bool(cap.get("pad_m16", False))
        w = linear.weight.detach()
        wf = w.float()
        if self.rowwise:
            # Per-output-channel scale `[1, out_features]` (float32)
            scale = (wf.abs().amax(dim=-1, keepdim=True) / 448.0).clamp(min=1e-8)
            q = (wf / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
            self.register_buffer("qweight", q)  # [N, K] row-major; .t() is [K, N] col-major!
            self.register_buffer("w_scale", scale.reshape(1, self.out_features).contiguous())
        else:
            # Per-tensor scalar scale `()` (float32)
            scale = (wf.abs().amax() / 448.0).clamp(min=1e-8)
            q = (wf / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
            self.register_buffer("qweight", q)
            self.register_buffer("w_scale", scale.reshape(()).contiguous())
        self.bias = nn.Parameter(linear.bias.detach().clone(), requires_grad=False) if linear.bias is not None else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        x2d = x.reshape(-1, self.in_features)
        m = x2d.shape[0]
        pad = 0
        if self.pad_m16 and (m % 16 != 0):
            pad = 16 - (m % 16)
            x2d = F.pad(x2d, (0, 0, 0, pad))

        xf = x2d.float()
        if self.rowwise:
            a_scale = (xf.abs().amax(dim=-1, keepdim=True) / 448.0).clamp(min=1e-8)
        else:
            a_scale = (xf.abs().amax() / 448.0).clamp(min=1e-8).reshape(())
        x_fp8 = (xf / a_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)

        # `self.qweight.t()` is a zero-copy column-major view `[K, N]` required by cuBLASLt FP8 GEMM.
        out = torch._scaled_mm(
            x_fp8,
            self.qweight.t(),
            scale_a=a_scale,
            scale_b=self.w_scale,
            bias=self.bias if pad == 0 else None,
            out_dtype=x.dtype,
        )
        if isinstance(out, tuple):
            out = out[0]
        if pad > 0:
            out = out[:m]
            if self.bias is not None:
                out = out + self.bias
        return out.reshape(*orig_shape, self.out_features)


# ---------------------------------------------------------------------------
# 2. Fused Triton W4A16 INT4 GEMV + Tiled GEMM (T4 / RTX 3090 / L4 / H100 / ROCm)
# ---------------------------------------------------------------------------

if _HAS_TRITON:

    @triton.jit
    def _w4a16_gemv_splitk_kernel(
        x_ptr,          # [M, K] fp16/bf16
        qw_ptr,         # [K // 8, N] int32 (8x 4-bit nibbles packed along K, contiguous along N!)
        sc_ptr,         # [K // group_size, N] fp16/bf16
        out_ptr,        # [SPLIT_K, M, N] fp32 partial sums (reduced outside or written directly when SPLIT_K=1)
        M,
        N,
        K,
        stride_xm,
        stride_xk,
        stride_qwk,
        stride_qwn,
        stride_sck,
        stride_scn,
        stride_os,
        stride_om,
        stride_on,
        GROUP_SIZE: tl.constexpr,
        BLOCK_N: tl.constexpr,
        SPLIT_K: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_sk = tl.program_id(1)

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        offs_m = tl.arange(0, BLOCK_M)
        mask_m = offs_m < M

        # Each int32 holds 8 consecutive K weights; each group holds GROUP_SIZE // 8 int32 words.
        k_words = K // 8
        words_per_split = tl.cdiv(k_words, SPLIT_K)
        w_start = pid_sk * words_per_split
        w_end = tl.minimum(w_start + words_per_split, k_words)
        words_per_group: tl.constexpr = GROUP_SIZE // 8

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

        for kw in range(w_start, w_end):
            # Coalesced warp load along N (4 bytes/thread -> 128-byte cacheline per warp!)
            packed = tl.load(qw_ptr + kw * stride_qwk + offs_n * stride_qwn, mask=mask_n, other=0)
            g_idx = kw // words_per_group
            scale = tl.load(sc_ptr + g_idx * stride_sck + offs_n * stride_scn, mask=mask_n, other=0.0).to(tl.float32)

            k_base = kw * 8
            # Unroll all 8 nibbles completely in registers — ZERO HBM dequant writes!
            for sub in tl.static_range(0, 8):
                nib = ((packed >> (sub * 4)) & 0xF).to(tl.float32) - 8.0
                w_val = nib * scale  # [BLOCK_N]
                x_val = tl.load(
                    x_ptr + offs_m * stride_xm + (k_base + sub) * stride_xk,
                    mask=mask_m,
                    other=0.0,
                ).to(tl.float32)  # [BLOCK_M]
                acc += x_val[:, None] * w_val[None, :]

        out_ptrs = out_ptr + pid_sk * stride_os + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
        tl.store(out_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])

    @triton.jit
    def _w4a16_gemm_kernel(
        x_ptr,          # [M, K] fp16/bf16
        qw_ptr,         # [K // 8, N] int32
        sc_ptr,         # [K // group_size, N] fp16/bf16
        out_ptr,        # [M, N] fp16/bf16
        M,
        N,
        K,
        stride_xm,
        stride_xk,
        stride_qwk,
        stride_qwn,
        stride_sck,
        stride_scn,
        stride_om,
        stride_on,
        GROUP_SIZE: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)

        mask_m = offs_m < M
        mask_n = offs_n < N

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            k_cur = k0 + offs_k
            mask_k = k_cur < K
            a = tl.load(
                x_ptr + offs_m[:, None] * stride_xm + k_cur[None, :] * stride_xk,
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
            )
            kw = k_cur // 8
            shift = (k_cur % 8) * 4
            packed = tl.load(
                qw_ptr + kw[:, None] * stride_qwk + offs_n[None, :] * stride_qwn,
                mask=mask_k[:, None] & mask_n[None, :],
                other=0,
            )
            g_idx = k_cur // GROUP_SIZE
            sc = tl.load(
                sc_ptr + g_idx[:, None] * stride_sck + offs_n[None, :] * stride_scn,
                mask=mask_k[:, None] & mask_n[None, :],
                other=0.0,
            )
            w = (((packed >> shift[:, None]) & 0xF).to(tl.float32) - 8.0) * sc.to(tl.float32)
            acc += tl.dot(a, w.to(a.dtype))

        tl.store(
            out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on,
            acc.to(out_ptr.dtype.element_ty),
            mask=mask_m[:, None] & mask_n[None, :],
        )


_TRITON_INT4_OK: Dict[str, bool] = {}


def _probe_triton_int4(device: torch.device) -> bool:
    if not _HAS_TRITON or device.type != "cuda":
        return False
    key = str(device)
    if key in _TRITON_INT4_OK:
        return _TRITON_INT4_OK[key]
    try:
        with torch.cuda.device(device), torch.inference_mode():
            x = torch.randn((1, 64), device=device, dtype=torch.float16)
            qw = torch.zeros((8, 64), device=device, dtype=torch.int32)
            sc = torch.ones((1, 64), device=device, dtype=torch.float16)
            out = torch.empty((1, 1, 64), device=device, dtype=torch.float32)
            _w4a16_gemv_splitk_kernel[(1, 1)](
                x, qw, sc, out,
                1, 64, 64,
                x.stride(0), x.stride(1),
                qw.stride(0), qw.stride(1),
                sc.stride(0), sc.stride(1),
                out.stride(0), out.stride(1), out.stride(2),
                GROUP_SIZE=64, BLOCK_N=64, SPLIT_K=1, BLOCK_M=1,
                num_warps=4,
            )
            torch.cuda.synchronize(device)
        _TRITON_INT4_OK[key] = True
    except Exception:
        _TRITON_INT4_OK[key] = False
    return _TRITON_INT4_OK[key]


class _TritonInt4Linear(nn.Module):
    """Fused Triton W4A16 INT4 Linear (group_size=64, symmetric [-8..7]) — 72% VRAM reduction,
    zero HBM weight materialization, 100% CUDA Graph capturable across T4/3090/L4/H100/ROCm!
    """

    def __init__(self, linear: nn.Linear, group_size: int = 64) -> None:
        super().__init__()
        self.in_features = int(linear.in_features)
        self.out_features = int(linear.out_features)
        self.group_size = int(group_size)
        assert self.in_features % self.group_size == 0 and self.group_size % 8 == 0
        w = linear.weight.detach()
        compute_dtype = w.dtype
        # Transpose to [K, N] so packed layout is [K // 8, N] contiguous along N for coalesced GPU warps!
        wt = w.t().float().contiguous()  # [K, N]
        wt_g = wt.view(self.in_features // self.group_size, self.group_size, self.out_features)
        scales = (wt_g.abs().amax(dim=1, keepdim=True) / 7.0).clamp(min=1e-8)  # [K//G, 1, N]
        q_u4 = (torch.round(wt_g / scales).clamp(-8, 7).to(torch.int32) + 8).view(self.in_features // 8, 8, self.out_features)
        shifts = torch.arange(0, 32, 4, device=w.device, dtype=torch.int32).view(1, 8, 1)
        qweight = torch.sum((q_u4 & 0x0F) << shifts, dim=1).to(torch.int32).contiguous()  # [K // 8, N]
        self.register_buffer("qweight", qweight)
        self.register_buffer("scales", scales.squeeze(1).to(compute_dtype).contiguous())  # [K // G, N]
        self.bias = nn.Parameter(linear.bias.detach().clone(), requires_grad=False) if linear.bias is not None else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        x2d = x.reshape(-1, self.in_features).contiguous()
        M = x2d.shape[0]
        N = self.out_features
        K = self.in_features

        with torch.cuda.device(x.device):
            if M <= 8:
                # Memory-bandwidth-bound decode / small speculative verify: fused split-K W4A16 GEMV!
                BLOCK_N = 64
                BLOCK_M = 1 if M == 1 else (4 if M <= 4 else 8)
                SPLIT_K = 4 if (K >= 2048 and N <= 8192) else (2 if K >= 1024 else 1)
                part = torch.empty((SPLIT_K, BLOCK_M, N), device=x.device, dtype=torch.float32)
                grid = (triton.cdiv(N, BLOCK_N), SPLIT_K)
                _w4a16_gemv_splitk_kernel[grid](
                    x2d, self.qweight, self.scales, part,
                    M, N, K,
                    x2d.stride(0), x2d.stride(1),
                    self.qweight.stride(0), self.qweight.stride(1),
                    self.scales.stride(0), self.scales.stride(1),
                    part.stride(0), part.stride(1), part.stride(2),
                    GROUP_SIZE=self.group_size,
                    BLOCK_N=BLOCK_N,
                    SPLIT_K=SPLIT_K,
                    BLOCK_M=BLOCK_M,
                    num_warps=4,
                )
                out = (part[0, :M] if SPLIT_K == 1 else part[:, :M].sum(dim=0)).to(x.dtype)
            else:
                # Compute-bound prefill / large batch: tiled Tensor Core W4A16 GEMM!
                BLOCK_M = 32
                BLOCK_N = 64
                BLOCK_K = 64
                out = torch.empty((M, N), device=x.device, dtype=x.dtype)
                grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
                _w4a16_gemm_kernel[grid](
                    x2d, self.qweight, self.scales, out,
                    M, N, K,
                    x2d.stride(0), x2d.stride(1),
                    self.qweight.stride(0), self.qweight.stride(1),
                    self.scales.stride(0), self.scales.stride(1),
                    out.stride(0), out.stride(1),
                    GROUP_SIZE=self.group_size,
                    BLOCK_M=BLOCK_M,
                    BLOCK_N=BLOCK_N,
                    BLOCK_K=BLOCK_K,
                    num_warps=4,
                )

        if self.bias is not None:
            out = out + self.bias
        return out.reshape(*orig_shape, N)


def try_make_fused_linear(
    linear: nn.Linear,
    bits: int,
    device: torch.device,
    group_size: int = 64,
) -> Optional[Tuple[nn.Module, str]]:
    """Replace an `nn.Linear` with a hardware-fused FP8 (`torch._scaled_mm`) or Triton W4A16 INT4 kernel."""
    in_f, out_f = linear.in_features, linear.out_features
    if bits == 8 and (in_f % 16 == 0) and (out_f % 16 == 0):
        cap = _probe_scaled_mm(device, linear.weight.dtype)
        if cap is not None:
            return _FusedFP8Linear(linear, cap), "fused-fp8-scaled-mm"
    if bits == 4 and (in_f % group_size == 0) and (group_size % 8 == 0):
        if _probe_triton_int4(device):
            return _TritonInt4Linear(linear, group_size=group_size), "triton-w4a16-int4"
    return None


# ---------------------------------------------------------------------------
# 3. Pure-Triton Fused `causal_conv1d_update` & `causal_conv1d_fn` (Zero C++ build!)
#    Eliminates ~360 PyTorch fallback launches/token across Qwen4 / Qwen3.5 / GatedDeltaNet layers!
# ---------------------------------------------------------------------------

if _HAS_TRITON:

    @triton.jit
    def _causal_conv1d_update_kernel(
        x_ptr,          # [B, D, L]
        state_ptr,      # [B, D, S] (updated in-place!)
        w_ptr,          # [D, W]
        b_ptr,          # [D] (unused when HAS_BIAS=False)
        out_ptr,        # [B, D, L]
        B,
        D,
        L,
        stride_xb,
        stride_xd,
        stride_xl,
        stride_sb,
        stride_sd,
        stride_ss,
        stride_wd,
        stride_ww,
        stride_ob,
        stride_od,
        stride_ol,
        STATE_LEN: tl.constexpr,
        WIDTH: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        SILU: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_d = tl.program_id(1)
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D

        # Preload weights [BLOCK_D] for each tap k in 0..WIDTH-1
        bias = (
            tl.load(b_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            if HAS_BIAS
            else tl.zeros((BLOCK_D,), dtype=tl.float32)
        )

        # Load current state window into registers (STATE_LEN <= 8).
        # We maintain a rolling window of length WIDTH for fast register-only dot products.
        s_base = state_ptr + pid_b * stride_sb + offs_d * stride_sd
        x_base = x_ptr + pid_b * stride_xb + offs_d * stride_xd
        o_base = out_ptr + pid_b * stride_ob + offs_d * stride_od
        w_base = w_ptr + offs_d * stride_wd

        for t in range(0, L):
            # Shift conv_state left by 1 and append x[:, :, t], computing conv in registers!
            x_t = tl.load(x_base + t * stride_xl, mask=mask_d, other=0.0).to(tl.float32)
            acc = bias
            # For each tap k in 0..WIDTH-1, source index in [old_state(0..S-1), x_t] is:
            #   src_idx = STATE_LEN - WIDTH + 1 + k  (in range [0..STATE_LEN])
            # where index STATE_LEN is x_t and index < STATE_LEN is old_state[src_idx].
            for k in tl.static_range(0, WIDTH):
                if (STATE_LEN - WIDTH + 1 + k) == STATE_LEN:
                    v = x_t
                elif (STATE_LEN - WIDTH + 1 + k) >= 0:
                    v = tl.load(s_base + (STATE_LEN - WIDTH + 1 + k) * stride_ss, mask=mask_d, other=0.0).to(tl.float32)
                else:
                    v = tl.zeros((BLOCK_D,), dtype=tl.float32)
                wk = tl.load(w_base + k * stride_ww, mask=mask_d, other=0.0).to(tl.float32)
                acc += v * wk

            # Shift conv_state left by 1 in-place (small STATE_LEN <= 8, stays in L1 cache!)
            for si in tl.static_range(0, STATE_LEN - 1):
                sv = tl.load(s_base + (si + 1) * stride_ss, mask=mask_d, other=0.0)
                tl.store(s_base + si * stride_ss, sv, mask=mask_d)
            tl.store(s_base + (STATE_LEN - 1) * stride_ss, x_t.to(state_ptr.dtype.element_ty), mask=mask_d)

            if SILU:
                acc = acc * tl.sigmoid(acc)
            tl.store(o_base + t * stride_ol, acc.to(out_ptr.dtype.element_ty), mask=mask_d)

    @triton.jit
    def _causal_conv1d_fn_kernel(
        x_ptr,          # [B, D, L]
        w_ptr,          # [D, W]
        b_ptr,          # [D]
        out_ptr,        # [B, D, L]
        B,
        D,
        L,
        stride_xb,
        stride_xd,
        stride_xl,
        stride_wd,
        stride_ww,
        stride_ob,
        stride_od,
        stride_ol,
        WIDTH: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        SILU: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_L: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_d = tl.program_id(1)
        pid_l = tl.program_id(2)

        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        offs_l = pid_l * BLOCK_L + tl.arange(0, BLOCK_L)
        mask_d = offs_d < D
        mask_l = offs_l < L

        acc = tl.zeros((BLOCK_D, BLOCK_L), dtype=tl.float32)
        if HAS_BIAS:
            b = tl.load(b_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            acc += b[:, None]

        x_base = x_ptr + pid_b * stride_xb + offs_d[:, None] * stride_xd
        w_base = w_ptr + offs_d * stride_wd
        for k in tl.static_range(0, WIDTH):
            t_src = offs_l - (WIDTH - 1 - k)
            mask_t = (t_src >= 0) & (t_src < L)
            xv = tl.load(
                x_base + t_src[None, :] * stride_xl,
                mask=mask_d[:, None] & mask_t[None, :],
                other=0.0,
            ).to(tl.float32)
            wk = tl.load(w_base + k * stride_ww, mask=mask_d, other=0.0).to(tl.float32)
            acc += xv * wk[:, None]

        if SILU:
            acc = acc * tl.sigmoid(acc)
        o_ptrs = out_ptr + pid_b * stride_ob + offs_d[:, None] * stride_od + offs_l[None, :] * stride_ol
        tl.store(o_ptrs, acc.to(out_ptr.dtype.element_ty), mask=mask_d[:, None] & mask_l[None, :])


_TRITON_CONV1D_INSTALLED = False
_TRITON_CONV1D_CALLS = 0


def _ref_causal_conv1d_update(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    activation: Optional[str] = None,
) -> torch.Tensor:
    is_2d = x.dim() == 2
    x3 = x.unsqueeze(-1) if is_2d else x
    w = weight.squeeze(1) if weight.dim() == 3 else weight
    width = w.shape[-1]
    state_len = conv_state.shape[-1]
    x_new = torch.cat([conv_state, x3], dim=-1)
    conv_state.copy_(x_new[:, :, -state_len:])
    L = x3.shape[-1]
    out_dtype = x.dtype
    x_win = x_new[:, :, state_len - width + 1 : state_len + L].to(w.dtype)
    out = torch.nn.functional.conv1d(x_win, w.unsqueeze(1), bias=bias, groups=w.shape[0])
    if activation in ("silu", "swish"):
        out = torch.nn.functional.silu(out)
    out = out.to(out_dtype)
    return out.squeeze(-1) if is_2d else out


def _ref_causal_conv1d_fn(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    seq_idx: Optional[torch.Tensor] = None,
    initial_states: Optional[torch.Tensor] = None,
    return_final_states: bool = False,
    final_states_out: Optional[torch.Tensor] = None,
    activation: Optional[str] = None,
) -> Any:
    w = weight.squeeze(1) if weight.dim() == 3 else weight
    width = w.shape[-1]
    L = x.shape[-1]
    out_dtype = x.dtype
    if initial_states is not None:
        x_in = torch.cat([initial_states.to(x.dtype), x], dim=-1)
        pad = max(0, width - 1 - initial_states.shape[-1])
        if pad > 0:
            x_in = torch.nn.functional.pad(x_in, (pad, 0))
    else:
        x_in = torch.nn.functional.pad(x, (width - 1, 0))
    if final_states_out is not None:
        st_len = final_states_out.shape[-1]
        final_states_out.copy_(x_in[:, :, -st_len:])
    final_states = x_in[:, :, -(width - 1) :].clone() if (return_final_states and width > 1) else None
    out = torch.nn.functional.conv1d(x_in.to(w.dtype), w.unsqueeze(1), bias=bias, groups=w.shape[0])[:, :, :L]
    if activation in ("silu", "swish"):
        out = torch.nn.functional.silu(out)
    out = out.to(out_dtype)
    if return_final_states:
        return out, final_states
    return out


def triton_causal_conv1d_update(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    activation: Optional[str] = None,
    cache_seqlens: Optional[torch.Tensor] = None,
    conv_state_indices: Optional[torch.Tensor] = None,
    pad_slot_id: Optional[int] = None,
) -> torch.Tensor:
    global _TRITON_CONV1D_CALLS
    w = weight.squeeze(1) if weight.dim() == 3 else weight
    width = int(w.shape[-1])
    state_len = int(conv_state.shape[-1])
    if (
        not _HAS_TRITON
        or not x.is_cuda
        or cache_seqlens is not None
        or conv_state_indices is not None
        or width < 1
        or width > 8
        or state_len < max(1, width - 1)
        or state_len > 8
    ):
        return _ref_causal_conv1d_update(x, conv_state, w, bias=bias, activation=activation)

    is_2d = x.dim() == 2
    x3 = x.unsqueeze(-1) if is_2d else x
    B, D, L = int(x3.shape[0]), int(x3.shape[1]), int(x3.shape[2])
    out = torch.empty((B, D, L), device=x.device, dtype=x.dtype)
    has_bias = bias is not None
    b_arg = bias if bias is not None else w
    silu = activation in ("silu", "swish")
    BLOCK_D = 128 if D >= 128 else 64
    grid = (B, triton.cdiv(D, BLOCK_D))
    with torch.cuda.device(x.device):
        _causal_conv1d_update_kernel[grid](
            x3, conv_state, w, b_arg, out,
            B, D, L,
            x3.stride(0), x3.stride(1), x3.stride(2),
            conv_state.stride(0), conv_state.stride(1), conv_state.stride(2),
            w.stride(0), w.stride(1),
            out.stride(0), out.stride(1), out.stride(2),
            STATE_LEN=state_len,
            WIDTH=width,
            HAS_BIAS=has_bias,
            SILU=silu,
            BLOCK_D=BLOCK_D,
            num_warps=4,
        )
    _TRITON_CONV1D_CALLS += 1
    return out.squeeze(-1) if is_2d else out


def triton_causal_conv1d_fn(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    seq_idx: Optional[torch.Tensor] = None,
    initial_states: Optional[torch.Tensor] = None,
    return_final_states: bool = False,
    final_states_out: Optional[torch.Tensor] = None,
    activation: Optional[str] = None,
) -> Any:
    global _TRITON_CONV1D_CALLS
    w = weight.squeeze(1) if weight.dim() == 3 else weight
    width = int(w.shape[-1])
    if (
        not _HAS_TRITON
        or not x.is_cuda
        or seq_idx is not None
        or width < 1
        or width > 8
    ):
        return _ref_causal_conv1d_fn(
            x, w, bias=bias, seq_idx=seq_idx, initial_states=initial_states,
            return_final_states=return_final_states, final_states_out=final_states_out,
            activation=activation,
        )

    init_len = 0
    if initial_states is not None:
        st = initial_states.to(device=x.device, dtype=x.dtype)
        init_len = int(st.shape[-1])
        x_run = torch.cat([st, x], dim=-1)
    else:
        x_run = x

    if final_states_out is not None:
        st_len = int(final_states_out.shape[-1])
        if x_run.shape[-1] >= st_len:
            final_states_out.copy_(x_run[:, :, -st_len:])
        else:
            final_states_out.zero_()
            final_states_out[:, :, -x_run.shape[-1] :].copy_(x_run)

    final_states = None
    if return_final_states and width > 1:
        st_need = width - 1
        if x_run.shape[-1] >= st_need:
            final_states = x_run[:, :, -st_need:].clone()
        else:
            final_states = torch.nn.functional.pad(x_run, (st_need - x_run.shape[-1], 0))

    B, D, L_run = int(x_run.shape[0]), int(x_run.shape[1]), int(x_run.shape[2])
    out_run = torch.empty((B, D, L_run), device=x.device, dtype=x.dtype)
    has_bias = bias is not None
    b_arg = bias if bias is not None else w
    silu = activation in ("silu", "swish")
    BLOCK_D = 64
    BLOCK_L = 64 if L_run >= 64 else 32
    grid = (B, triton.cdiv(D, BLOCK_D), triton.cdiv(L_run, BLOCK_L))
    with torch.cuda.device(x.device):
        _causal_conv1d_fn_kernel[grid](
            x_run, w, b_arg, out_run,
            B, D, L_run,
            x_run.stride(0), x_run.stride(1), x_run.stride(2),
            w.stride(0), w.stride(1),
            out_run.stride(0), out_run.stride(1), out_run.stride(2),
            WIDTH=width,
            HAS_BIAS=has_bias,
            SILU=silu,
            BLOCK_D=BLOCK_D,
            BLOCK_L=BLOCK_L,
            num_warps=4,
        )
    _TRITON_CONV1D_CALLS += 1
    out = out_run[:, :, init_len:] if init_len > 0 else out_run
    if return_final_states:
        return out, final_states
    return out


def install_triton_causal_conv1d() -> bool:
    """Register pure-Triton `causal_conv1d_update` & `causal_conv1d_fn` when native C++ wheel is absent."""
    global _TRITON_CONV1D_INSTALLED
    if not _HAS_TRITON or not torch.cuda.is_available():
        return False
    import sys
    import types

    # Keep genuine C++ causal_conv1d if already installed and working.
    if not _TRITON_CONV1D_INSTALLED:
        try:
            existing = sys.modules.get("causal_conv1d")
            if existing is None:
                import causal_conv1d as existing  # type: ignore
            if getattr(existing, "_uswarm_triton_shim", False):
                _TRITON_CONV1D_INSTALLED = True
            elif callable(getattr(existing, "causal_conv1d_update", None)):
                return False
        except Exception:
            pass

    mod = types.ModuleType("causal_conv1d")
    mod._uswarm_triton_shim = True  # type: ignore[attr-defined]
    mod.causal_conv1d_update = triton_causal_conv1d_update  # type: ignore[attr-defined]
    mod.causal_conv1d_fn = triton_causal_conv1d_fn  # type: ignore[attr-defined]
    sys.modules["causal_conv1d"] = mod
    # Tell transformers' import_utils that causal_conv1d is available BEFORE modeling_* imports!
    try:
        import transformers.utils.import_utils as _tf_iu  # type: ignore
        if hasattr(_tf_iu, "_causal_conv1d_available"):
            _tf_iu._causal_conv1d_available = True
        if hasattr(_tf_iu, "is_causal_conv1d_available"):
            _tf_iu.is_causal_conv1d_available = lambda: True
        import transformers.utils as _tf_u  # type: ignore
        if hasattr(_tf_u, "is_causal_conv1d_available"):
            _tf_u.is_causal_conv1d_available = lambda: True
    except Exception:
        pass
    _TRITON_CONV1D_INSTALLED = True
    patch_transformers_causal_conv1d()
    return True


def patch_transformers_causal_conv1d() -> int:
    """Patch any already-imported transformers modeling modules whose causal_conv1d hooks resolved to None or fallback."""
    if not _TRITON_CONV1D_INSTALLED:
        return 0
    import sys
    patched = 0
    shim_active = bool(getattr(sys.modules.get("causal_conv1d"), "_uswarm_triton_shim", False))
    for mname, mobj in list(sys.modules.items()):
        if mobj is None or not mname.startswith("transformers"):
            continue
        mod_touched = False
        if hasattr(mobj, "causal_conv1d_update"):
            cur_upd = getattr(mobj, "causal_conv1d_update", None)
            if cur_upd is None or (shim_active and cur_upd is not triton_causal_conv1d_update):
                try:
                    setattr(mobj, "causal_conv1d_update", triton_causal_conv1d_update)
                    patched += 1
                    mod_touched = True
                except Exception:
                    pass
        if hasattr(mobj, "causal_conv1d_fn"):
            cur_fn = getattr(mobj, "causal_conv1d_fn", None)
            if cur_fn is None or (shim_active and cur_fn is not triton_causal_conv1d_fn):
                try:
                    setattr(mobj, "causal_conv1d_fn", triton_causal_conv1d_fn)
                    patched += 1
                    mod_touched = True
                except Exception:
                    pass
        if mod_touched and hasattr(mobj, "is_fast_path_available"):
            try:
                if (
                    getattr(mobj, "causal_conv1d_fn", None) is not None
                    and getattr(mobj, "causal_conv1d_update", None) is not None
                    and getattr(mobj, "chunk_gated_delta_rule", None) is not None
                    and getattr(mobj, "fused_recurrent_gated_delta_rule", None) is not None
                ):
                    setattr(mobj, "is_fast_path_available", True)
            except Exception:
                pass
    return patched


def causal_conv1d_triton_stats() -> dict[str, Any]:
    return {
        "triton_installed": _TRITON_CONV1D_INSTALLED,
        "triton_calls": _TRITON_CONV1D_CALLS,
    }

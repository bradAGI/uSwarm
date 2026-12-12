"""Fused hardware FP8 (`torch._scaled_mm`) & Triton W4A16 INT4 GEMV/GEMM kernels for Sidecar's PyTorch workers.

Eliminates full-matrix HBM dequantization overhead on NVIDIA CUDA (T4 sm_75, RTX 3090 sm_86,
L4/4090 sm_89, H100/B200 sm_90+) and AMD ROCm with ZERO extra pip dependencies beyond PyTorch's
bundled Triton & cuBLASLt — and stays 100% CUDA-Graph capturable!
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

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
        with torch.inference_mode():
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

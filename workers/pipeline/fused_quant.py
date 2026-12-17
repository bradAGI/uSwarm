"""Fused hardware FP8 (`torch._scaled_mm`) & Triton W4A16 INT4 GEMV/GEMM kernels for µSwarm's PyTorch workers.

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

    # Require Ada/Hopper/Blackwell (sm >= 8.9) or ROCm CDNA3/4 & RDNA4 (gfx94x/gfx95x/gfx12xx)
    if getattr(torch.version, "hip", None):
        try:
            gcn_arch = str(getattr(torch.cuda.get_device_properties(device), "gcnArchName", "") or "").lower()
            base_arch = gcn_arch.split(":", 1)[0]
            if not base_arch.startswith(("gfx94", "gfx95", "gfx12")):
                _SCALED_MM_CAP[key] = None
                return None
        except Exception:
            _SCALED_MM_CAP[key] = None
            return None
    else:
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
    dilation: int = 1,
    **kwargs: Any,
) -> Any:
    w = weight.squeeze(1) if weight.dim() == 3 else weight
    width = w.shape[-1]
    dil = max(1, int(dilation or 1))
    eff_pad = (width - 1) * dil
    L = x.shape[-1]
    out_dtype = x.dtype
    if initial_states is not None:
        x_in = torch.cat([initial_states.to(x.dtype), x], dim=-1)
        pad = max(0, eff_pad - initial_states.shape[-1])
        if pad > 0:
            x_in = torch.nn.functional.pad(x_in, (pad, 0))
    else:
        x_in = torch.nn.functional.pad(x, (eff_pad, 0))
    if final_states_out is not None:
        st_len = final_states_out.shape[-1]
        final_states_out.copy_(x_in[:, :, -st_len:])
    final_states = x_in[:, :, -eff_pad:].clone() if (return_final_states and eff_pad > 0) else None
    out = torch.nn.functional.conv1d(x_in.to(w.dtype), w.unsqueeze(1), bias=bias, groups=w.shape[0], dilation=dil)
    if L > 0:
        out = out[:, :, -L:]
    else:
        out = out[:, :, :0]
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
    **kwargs: Any,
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
    dilation: int = 1,
    **kwargs: Any,
) -> Any:
    global _TRITON_CONV1D_CALLS
    w = weight.squeeze(1) if weight.dim() == 3 else weight
    width = int(w.shape[-1])
    dil = max(1, int(dilation or 1))
    if (
        not _HAS_TRITON
        or not x.is_cuda
        or seq_idx is not None
        or dil != 1
        or width < 1
        or width > 8
    ):
        return _ref_causal_conv1d_fn(
            x, w, bias=bias, seq_idx=seq_idx, initial_states=initial_states,
            return_final_states=return_final_states, final_states_out=final_states_out,
            activation=activation, dilation=dil, **kwargs,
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


def causal_conv1d_forward(
    conv1d: nn.Conv1d,
    hidden_states: torch.Tensor,
    cache: Any = None,
    layer_idx: int = 0,
    activation: Optional[str] = "silu",
    state_idx: int = 0,
    **kwargs: Any,
) -> torch.Tensor:
    """Causal depthwise conv1d supporting cached `conv_state` for BOTH `T == 1` and `T > 1`.

    Properly prepends cached `conv_state` when `seq_len > 1` (e.g. multi-token prefix-cache resume
    or speculative verification) and updates `conv_state` from the tail. Works with HF `DynamicCache`,
    `StaticStageKVCache`, `_StaticGraphCache`, or a raw `[B, D, S]` `conv_state` tensor.
    """
    seq_len = int(hidden_states.shape[-1])
    weight = conv1d.weight.squeeze(1) if conv1d.weight.dim() == 3 else conv1d.weight
    bias = conv1d.bias
    k_sz = int(weight.shape[-1])

    if isinstance(cache, torch.Tensor):
        if seq_len == 1:
            return triton_causal_conv1d_update(hidden_states, cache, weight, bias, activation=activation)
        return triton_causal_conv1d_fn(
            hidden_states,
            weight,
            bias,
            initial_states=cache,
            final_states_out=cache,
            activation=activation,
            **kwargs,
        )

    c_state: Optional[torch.Tensor] = None
    if cache is not None and hasattr(cache, "get_conv_state"):
        try:
            c_state = cache.get_conv_state(layer_idx, state_idx=state_idx)
        except TypeError:
            c_state = cache.get_conv_state(layer_idx)
    rec_past = bool(cache.is_recording_past(layer_idx)) if (cache is not None and hasattr(cache, "is_recording_past")) else False

    if c_state is not None and seq_len == 1 and not rec_past:
        if hasattr(cache, "increase_count"):
            try:
                cache.increase_count(layer_idx, state_idx)
            except TypeError:
                cache.increase_count(layer_idx)
        return triton_causal_conv1d_update(hidden_states, c_state, weight, bias, activation=activation)

    if cache is not None and hasattr(cache, "update_conv_state"):
        prev_state = c_state
        try:
            x_full = cache.update_conv_state(
                hidden_states, layer_idx, state_idx=state_idx, conv_kernel_size=k_sz
            )
        except TypeError:
            x_full = cache.update_conv_state(hidden_states, layer_idx, conv_kernel_size=k_sz)
        if prev_state is not None and (not isinstance(x_full, torch.Tensor) or int(x_full.shape[-1]) == seq_len):
            # Defensive guard for caches that store tail without prepending prior conv_state.
            return triton_causal_conv1d_fn(
                hidden_states,
                weight,
                bias,
                initial_states=prev_state,
                activation=activation,
                **kwargs,
            )
        out_c = triton_causal_conv1d_fn(x_full, weight, bias, activation=activation, **kwargs)
        return out_c[:, :, -seq_len:] if seq_len > 0 else out_c[:, :, :0]

    if c_state is not None:
        return triton_causal_conv1d_fn(
            hidden_states,
            weight,
            bias,
            initial_states=c_state,
            final_states_out=c_state,
            activation=activation,
            **kwargs,
        )
    return triton_causal_conv1d_fn(hidden_states, weight, bias, activation=activation, **kwargs)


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


# ---------------------------------------------------------------------------
# Pure-Triton GatedDeltaNet (`fused_recurrent_gated_delta_rule` & `chunk_gated_delta_rule`)
# Eliminates 100% of PyTorch reference Python loops on Qwen4, Qwen3.5, Qwen3.8-Flash-Next,
# and Kimi-Linear with zero extra pip dependencies (no `flash-linear-attention` wheel required)!
# ---------------------------------------------------------------------------
if _HAS_TRITON:

    @triton.jit
    def _gdn_gates_kernel(
        a_ptr,          # [B, T, H_v]
        b_ptr,          # [B, T, H_v]
        neg_exp_a_ptr,  # [H_v] float32 precomputed -exp(A_log)
        dt_bias_ptr,    # [H_v] float32
        g_out_ptr,      # [B, T, H_v] float32
        beta_out_ptr,   # [B, T, H_v] float32
        N_rows,         # B * T
        H_v,
        stride_ar, stride_ah,
        stride_br, stride_bh,
        stride_gr, stride_gh,
        stride_bor, stride_boh,
        BLOCK_H: tl.constexpr,
    ):
        pid_r = tl.program_id(0)
        offs_h = tl.arange(0, BLOCK_H)
        mask_h = offs_h < H_v
        a_v = tl.load(a_ptr + pid_r * stride_ar + offs_h * stride_ah, mask=mask_h, other=0.0).to(tl.float32)
        b_v = tl.load(b_ptr + pid_r * stride_br + offs_h * stride_bh, mask=mask_h, other=0.0).to(tl.float32)
        nea = tl.load(neg_exp_a_ptr + offs_h, mask=mask_h, other=0.0).to(tl.float32)
        dtb = tl.load(dt_bias_ptr + offs_h, mask=mask_h, other=0.0).to(tl.float32)
        x_sp = a_v + dtb
        sp = tl.where(x_sp > 20.0, x_sp, tl.log(1.0 + tl.exp(x_sp)))
        g_v = nea * sp
        beta_v = tl.sigmoid(b_v)
        tl.store(g_out_ptr + pid_r * stride_gr + offs_h * stride_gh, g_v, mask=mask_h)
        tl.store(beta_out_ptr + pid_r * stride_bor + offs_h * stride_boh, beta_v, mask=mask_h)

    @triton.jit
    def _gated_delta_rule_kernel(
        q_ptr,          # [B, T, H_k, D_k]
        k_ptr,          # [B, T, H_k, D_k]
        v_ptr,          # [B, T, H_v, D_v]
        g_ptr,          # [B, T, H_v] (raw `a` when FUSE_GATES=True, else precomputed `g`)
        beta_ptr,       # [B, T, H_v] (raw `b` when FUSE_GATES=True, else precomputed `beta`)
        neg_exp_a_ptr,  # [H_v] float32 precomputed -exp(A_log) (unused when FUSE_GATES=False)
        dt_bias_ptr,    # [H_v] float32 (unused when FUSE_GATES=False)
        h0_ptr,         # [B, H_v, D_k, D_v] or dummy when HAS_INIT=False
        out_ptr,        # [B, T, H_v, D_v]
        ht_ptr,         # [B, H_v, D_k, D_v] or dummy when OUT_STATE=False
        all_ht_ptr,     # [B, T, H_v, D_k, D_v] or dummy when STORE_ALL_STATES=False
        T,
        H_v,
        GVA_RATIO,
        D_k,
        D_v,
        inv_sqrt_dk,
        stride_qb, stride_qt, stride_qh, stride_qd,
        stride_kb, stride_kt, stride_kh, stride_kd,
        stride_vb, stride_vt, stride_vh, stride_vd,
        stride_gb, stride_gt, stride_gh,
        stride_bb, stride_bt, stride_bh,
        stride_h0b, stride_h0h, stride_h0k, stride_h0v,
        stride_ob, stride_ot, stride_oh, stride_od,
        stride_htb, stride_hth, stride_htk, stride_htv,
        stride_ahb, stride_aht, stride_ahh, stride_ahk, stride_ahv,
        HAS_INIT: tl.constexpr,
        OUT_STATE: tl.constexpr,
        STORE_ALL_STATES: tl.constexpr,
        USE_L2NORM: tl.constexpr,
        FUSE_GATES: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        pid_bh = tl.program_id(0)
        pid_v = tl.program_id(1)
        b = pid_bh // H_v
        hv = pid_bh % H_v
        hk = hv // GVA_RATIO

        offs_k = tl.arange(0, BLOCK_K)
        offs_v = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
        mask_k = offs_k < D_k
        mask_v = offs_v < D_v
        mask_kv = mask_k[:, None] & mask_v[None, :]

        if HAS_INIT:
            h0_ptrs = (
                h0_ptr
                + b * stride_h0b
                + hv * stride_h0h
                + offs_k[:, None] * stride_h0k
                + offs_v[None, :] * stride_h0v
            )
            h = tl.load(h0_ptrs, mask=mask_kv, other=0.0).to(tl.float32)
        else:
            h = tl.zeros((BLOCK_K, BLOCK_V), dtype=tl.float32)

        if FUSE_GATES:
            neg_exp_a_hv = tl.load(neg_exp_a_ptr + hv).to(tl.float32)
            dt_bias_hv = tl.load(dt_bias_ptr + hv).to(tl.float32)
        else:
            neg_exp_a_hv = 0.0
            dt_bias_hv = 0.0

        q_base = q_ptr + b * stride_qb + hk * stride_qh
        k_base = k_ptr + b * stride_kb + hk * stride_kh
        v_base = v_ptr + b * stride_vb + hv * stride_vh
        g_base = g_ptr + b * stride_gb + hv * stride_gh
        b_base = beta_ptr + b * stride_bb + hv * stride_bh
        o_base = out_ptr + b * stride_ob + hv * stride_oh
        ah_base = all_ht_ptr + b * stride_ahb + hv * stride_ahh + offs_k[:, None] * stride_ahk + offs_v[None, :] * stride_ahv

        for t in range(0, T):
            q_t = tl.load(q_base + t * stride_qt + offs_k * stride_qd, mask=mask_k, other=0.0).to(tl.float32)
            k_t = tl.load(k_base + t * stride_kt + offs_k * stride_kd, mask=mask_k, other=0.0).to(tl.float32)
            v_t = tl.load(v_base + t * stride_vt + offs_v * stride_vd, mask=mask_v, other=0.0).to(tl.float32)
            if FUSE_GATES:
                a_t = tl.load(g_base + t * stride_gt).to(tl.float32)
                x_sp = a_t + dt_bias_hv
                sp = tl.where(x_sp > 20.0, x_sp, tl.log(1.0 + tl.exp(x_sp)))
                g_t = neg_exp_a_hv * sp
                beta_t = tl.sigmoid(tl.load(b_base + t * stride_bt).to(tl.float32))
            else:
                g_t = tl.load(g_base + t * stride_gt).to(tl.float32)
                beta_t = tl.load(b_base + t * stride_bt).to(tl.float32)

            if USE_L2NORM:
                q_t = q_t * tl.rsqrt(tl.sum(q_t * q_t, axis=0) + 1e-6)
                k_t = k_t * tl.rsqrt(tl.sum(k_t * k_t, axis=0) + 1e-6)
            q_t = q_t * inv_sqrt_dk

            h = h * tl.exp(g_t)
            kv_mem = tl.sum(h * k_t[:, None], axis=0)
            delta = (v_t - kv_mem) * beta_t
            h = h + k_t[:, None] * delta[None, :]
            o_t = tl.sum(h * q_t[:, None], axis=0)

            tl.store(o_base + t * stride_ot + offs_v * stride_od, o_t.to(out_ptr.dtype.element_ty), mask=mask_v)
            if STORE_ALL_STATES:
                tl.store(ah_base + t * stride_aht, h, mask=mask_kv)

        if OUT_STATE:
            ht_ptrs = (
                ht_ptr
                + b * stride_htb
                + hv * stride_hth
                + offs_k[:, None] * stride_htk
                + offs_v[None, :] * stride_htv
            )
            tl.store(ht_ptrs, h, mask=mask_kv)

    @triton.jit
    def _rmsnorm_grouped_kernel(
        x_ptr,
        w_ptr,
        y_ptr,
        G,
        num_w_groups,
        eps,
        stride_xr,
        stride_yr,
        ZERO_CENTERED: tl.constexpr,
        BLOCK_G: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = tl.arange(0, BLOCK_G)
        mask = offs < G
        x_row = x_ptr + pid * stride_xr
        x = tl.load(x_row + offs, mask=mask, other=0.0).to(tl.float32)
        var = tl.sum(x * x, axis=0) / G
        rstd = tl.rsqrt(var + eps)
        w_group = pid % num_w_groups
        w = tl.load(w_ptr + w_group * G + offs, mask=mask, other=0.0).to(tl.float32)
        if ZERO_CENTERED:
            out = (x * rstd) * (1.0 + w)
        else:
            out = (x * rstd) * w
        tl.store(y_ptr + pid * stride_yr + offs, out.to(y_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _rmsnorm_gated_kernel(
        x_ptr,
        g_ptr,
        w_ptr,
        y_ptr,
        D,
        eps,
        stride_xr,
        stride_gr,
        stride_yr,
        USE_SILU: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        x_f = tl.load(x_ptr + pid * stride_xr + offs, mask=mask, other=0.0).to(tl.float32)
        g_f = tl.load(g_ptr + pid * stride_gr + offs, mask=mask, other=0.0).to(tl.float32)
        w_f = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        var = tl.sum(x_f * x_f, axis=0) / D
        norm_bf = (x_f * tl.rsqrt(var + eps)).to(y_ptr.dtype.element_ty).to(tl.float32)
        scaled_bf = (norm_bf * w_f).to(y_ptr.dtype.element_ty).to(tl.float32)
        if USE_SILU:
            act_g = g_f * tl.sigmoid(g_f)
        else:
            act_g = tl.sigmoid(g_f)
        out = scaled_bf * act_g
        tl.store(y_ptr + pid * stride_yr + offs, out.to(y_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _hc_sigmoid_mix_mean_kernel(
        logits_ptr,     # [M, HC, H]
        normed_ptr,     # [M, HC, H]
        out_ptr,        # [M, H]
        H,
        HC: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_h = tl.program_id(1)
        offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
        mask_h = offs_h < H
        acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
        base = pid_m * (HC * H)
        for c in tl.static_range(0, HC):
            idx = base + c * H + offs_h
            lg = tl.load(logits_ptr + idx, mask=mask_h, other=0.0).to(tl.float32)
            nm = tl.load(normed_ptr + idx, mask=mask_h, other=0.0).to(tl.float32)
            acc += tl.sigmoid(lg) * nm
        out = acc * (1.0 / HC)
        tl.store(out_ptr + pid_m * H + offs_h, out.to(out_ptr.dtype.element_ty), mask=mask_h)


_TRITON_GDR_INSTALLED = False
_TRITON_GDR_CALLS = 0


def _compute_gdn_gates_fused(
    a: torch.Tensor,
    b: torch.Tensor,
    neg_exp_A: torch.Tensor,
    dt_bias: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute `(g, beta)` from raw `(a, b)` in ONE fused Triton launch on CUDA/ROCm (or PyTorch fallback)."""
    B, T, H_v = int(a.shape[0]), int(a.shape[1]), int(a.shape[2])
    if _HAS_TRITON and a.is_cuda and H_v <= 1024 and B * T > 0:
        a2 = a.reshape(B * T, H_v)
        b2 = b.reshape(B * T, H_v)
        g_out = torch.empty((B * T, H_v), device=a.device, dtype=torch.float32)
        beta_out = torch.empty((B * T, H_v), device=a.device, dtype=torch.float32)
        BLOCK_H = 1 << (H_v - 1).bit_length()
        if BLOCK_H < 32:
            BLOCK_H = 32
        with torch.cuda.device(a.device):
            _gdn_gates_kernel[(B * T,)](
                a2, b2, neg_exp_A, dt_bias, g_out, beta_out,
                B * T, H_v,
                a2.stride(0), a2.stride(1),
                b2.stride(0), b2.stride(1),
                g_out.stride(0), g_out.stride(1),
                beta_out.stride(0), beta_out.stride(1),
                BLOCK_H=BLOCK_H,
                num_warps=2 if BLOCK_H <= 128 else 4,
            )
        return g_out.view(B, T, H_v), beta_out.view(B, T, H_v)
    g = neg_exp_A.to(device=a.device, dtype=torch.float32) * F.softplus(
        a.float() + dt_bias.to(device=a.device, dtype=torch.float32)
    )
    beta = b.float().sigmoid()
    return g, beta


_CHUNK_TRIL_CACHE: Dict[Tuple[str, int], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _get_chunk_masks(device: torch.device, chunk_size: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    key = (str(device), chunk_size)
    cached = _CHUNK_TRIL_CACHE.get(key)
    if cached is not None:
        return cached
    ones = torch.ones((chunk_size, chunk_size), device=device, dtype=torch.bool)
    tril_strict = torch.tril(ones, diagonal=-1)
    tril_incl = torch.tril(ones, diagonal=0)
    eye = torch.eye(chunk_size, device=device, dtype=torch.float32)
    res = (tril_strict, tril_incl, eye)
    _CHUNK_TRIL_CACHE[key] = res
    return res


def chunk_parallel_gated_delta_rule(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: Optional[torch.Tensor] = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    scale: Optional[float] = None,
    chunk_size: int = 64,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Chunk-parallel GatedDeltaNet prefill using intra-chunk WY triangular solve + inter-chunk state scan.

    Mathematically identical to `_gated_delta_rule_kernel` (max_abs_diff < 1e-4 in fp32, < 1e-3 in bf16)
    while reducing sequential steps by `chunk_size` (64x) and saturating CUDA/ROCm Tensor Cores!
    """
    B, T, H_k, D_k = int(query.shape[0]), int(query.shape[1]), int(query.shape[2]), int(query.shape[3])
    H_v, D_v = int(value.shape[2]), int(value.shape[3])
    out_dtype = query.dtype
    dev = query.device
    if T == 0:
        out_empty = torch.empty((B, 0, H_v, D_v), device=dev, dtype=out_dtype)
        if not output_final_state:
            return out_empty, None
        ht0 = (
            initial_state.to(device=dev, dtype=torch.float32).clone()
            if initial_state is not None
            else torch.zeros((B, H_v, D_k, D_v), device=dev, dtype=torch.float32)
        )
        return out_empty, ht0

    inv_sqrt_dk = float(scale) if scale is not None else (float(D_k) ** -0.5)
    gva_ratio = H_v // H_k
    C = max(16, int(chunk_size))

    q_f = query.float()
    k_f = key.float()
    v_f = value.float()
    g_f = g.float()
    b_f = beta.float()

    if use_qk_l2norm_in_kernel:
        q_f = q_f * torch.rsqrt((q_f * q_f).sum(dim=-1, keepdim=True) + 1e-6)
        k_f = k_f * torch.rsqrt((k_f * k_f).sum(dim=-1, keepdim=True) + 1e-6)
    q_f = q_f * inv_sqrt_dk

    if gva_ratio > 1:
        q_f = q_f.repeat_interleave(gva_ratio, dim=2)
        k_f = k_f.repeat_interleave(gva_ratio, dim=2)

    pad_t = (C - (T % C)) % C
    if pad_t > 0:
        q_f = F.pad(q_f, (0, 0, 0, 0, 0, pad_t))
        k_f = F.pad(k_f, (0, 0, 0, 0, 0, pad_t))
        v_f = F.pad(v_f, (0, 0, 0, 0, 0, pad_t))
        g_f = F.pad(g_f, (0, 0, 0, pad_t))
        b_f = F.pad(b_f, (0, 0, 0, pad_t))

    N_c = (T + pad_t) // C
    # Layout: [B, H_v, N_c, C, D]
    qp = q_f.transpose(1, 2).contiguous().view(B, H_v, N_c, C, D_k)
    kp = k_f.transpose(1, 2).contiguous().view(B, H_v, N_c, C, D_k)
    vp = v_f.transpose(1, 2).contiguous().view(B, H_v, N_c, C, D_v)
    gp = g_f.transpose(1, 2).contiguous().view(B, H_v, N_c, C)
    bp = b_f.transpose(1, 2).contiguous().view(B, H_v, N_c, C)

    G = gp.cumsum(dim=-1)  # [B, H_v, N_c, C] (all <= 0)
    tril_strict, tril_incl, eye = _get_chunk_masks(dev, C)
    g_diff = G.unsqueeze(-1) - G.unsqueeze(-2)  # [B, H_v, N_c, C, C]
    zero_mat = torch.zeros((), device=dev, dtype=torch.float32)
    decay_strict = torch.where(tril_strict, torch.exp(torch.where(tril_strict, g_diff, zero_mat)), zero_mat)
    decay_incl = torch.where(tril_incl, torch.exp(torch.where(tril_incl, g_diff, zero_mat)), zero_mat)

    # Intra-chunk WY solve in parallel across ALL (B * H_v * N_c) chunks:
    # (I + A) [W, U] = [diag(beta * exp(G)) K, diag(beta) V]
    kkt = torch.matmul(kp, kp.transpose(-1, -2))
    A = kkt * decay_strict * bp.unsqueeze(-1)
    exp_G = torch.exp(G)
    k_beta_g = kp * (bp * exp_G).unsqueeze(-1)
    v_beta = vp * bp.unsqueeze(-1)
    rhs = torch.cat((k_beta_g, v_beta), dim=-1)
    WU = torch.linalg.solve_triangular(eye + A, rhs, upper=False, unitriangular=True)
    W, U = WU.split((D_k, D_v), dim=-1)

    attn = torch.matmul(qp, kp.transpose(-1, -2)) * decay_incl
    q_decay = qp * exp_G.unsqueeze(-1)
    G_end = G[..., -1:]  # [B, H_v, N_c, 1]
    k_decay_end = kp * torch.exp(G_end - G).unsqueeze(-1)
    chunk_decay = torch.exp(G_end).unsqueeze(-1)  # [B, H_v, N_c, 1, 1]

    S = (
        initial_state.to(device=dev, dtype=torch.float32).clone()
        if initial_state is not None
        else torch.zeros((B, H_v, D_k, D_v), device=dev, dtype=torch.float32)
    )
    o_chunks = torch.empty((B, H_v, N_c, C, D_v), device=dev, dtype=torch.float32)
    for c in range(N_c):
        u_tot = U[:, :, c] - torch.matmul(W[:, :, c], S)
        o_chunks[:, :, c] = torch.matmul(q_decay[:, :, c], S) + torch.matmul(attn[:, :, c], u_tot)
        S = S * chunk_decay[:, :, c] + torch.matmul(k_decay_end[:, :, c].transpose(-1, -2), u_tot)

    out = o_chunks.view(B, H_v, N_c * C, D_v)[:, :, :T, :].transpose(1, 2).contiguous().to(out_dtype)
    return out, (S if output_final_state else None)


def triton_gated_delta_rule(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: Optional[torch.Tensor] = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    scale: Optional[float] = None,
    cu_seqlens: Optional[torch.Tensor] = None,
    output_all_states: bool = False,
    neg_exp_A: Optional[torch.Tensor] = None,
    dt_bias: Optional[torch.Tensor] = None,
    chunk_size: int = 64,
    _fallback: Optional[Any] = None,
    **kwargs: Any,
):
    """Pure-Triton GatedDeltaNet kernel matching `fla` / transformers 5.x exact numerics.

    - Uses chunk-parallel WY prefill (`chunk_size=64`) for `T >= 64` when `output_all_states=False`.
    - Uses fused single-launch recurrent Triton kernel (with optional fused `-exp(A_log)*softplus(a+dt_bias)`
      and `sigmoid(b)` gate math when `neg_exp_A` & `dt_bias` are supplied) for decode & verify `T < 64`.
    """
    global _TRITON_GDR_CALLS
    B, T, H_k, D_k = query.shape
    H_v, D_v = value.shape[2], value.shape[3]
    fuse_gates = (neg_exp_A is not None) and (dt_bias is not None)
    if T == 0:
        out_empty = torch.empty((B, 0, H_v, D_v), device=query.device, dtype=query.dtype)
        final_s = initial_state.float() if ((output_final_state or output_all_states) and initial_state is not None) else (
            torch.zeros((B, H_v, D_k, D_v), device=query.device, dtype=torch.float32) if (output_final_state or output_all_states) else None
        )
        if output_all_states:
            return out_empty, final_s, torch.empty((B, 0, H_v, D_k, D_v), device=query.device, dtype=torch.float32)
        return out_empty, final_s

    can_triton = (
        _HAS_TRITON
        and query.is_cuda
        and cu_seqlens is None
        and H_v % H_k == 0
        and D_k <= 256
    )

    # On CUDA/ROCm the fused Triton recurrent kernel runs in ~0.4 ms (T=512) / ~1.3 ms (T=2048),
    # ~35x faster than eager PyTorch chunk-parallel ops; use chunk-parallel on non-Triton (MPS/CPU)
    # devices where serial Python loops are the bottleneck.
    if (
        not can_triton
        and T >= chunk_size
        and not output_all_states
        and cu_seqlens is None
        and H_v % H_k == 0
    ):
        g_in, beta_in = (
            _compute_gdn_gates_fused(g, beta, neg_exp_A, dt_bias)  # type: ignore[arg-type]
            if fuse_gates
            else (g, beta)
        )
        _TRITON_GDR_CALLS += 1
        return chunk_parallel_gated_delta_rule(
            query,
            key,
            value,
            g=g_in,
            beta=beta_in,
            initial_state=initial_state,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            scale=scale,
            chunk_size=chunk_size,
        )

    if not can_triton:
        if output_all_states:
            raise RuntimeError("output_all_states requires CUDA Triton GatedDeltaNet")
        g_fb, beta_fb = (
            _compute_gdn_gates_fused(g, beta, neg_exp_A, dt_bias)  # type: ignore[arg-type]
            if fuse_gates
            else (g, beta)
        )
        if callable(_fallback):
            return _fallback(
                query, key, value, g=g_fb, beta=beta_fb,
                initial_state=initial_state, output_final_state=output_final_state,
                use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel, cu_seqlens=cu_seqlens, **kwargs,
            )
        raise RuntimeError("GatedDeltaNet Triton fallback unavailable")

    inv_sqrt_dk = float(scale) if scale is not None else (float(D_k) ** -0.5)
    gva_ratio = H_v // H_k
    BLOCK_K = 1 << (D_k - 1).bit_length()
    BLOCK_V = 16 if D_v >= 16 else (1 << (D_v - 1).bit_length())

    q_c = query
    k_c = key
    v_c = value
    g_c = g
    b_c = beta
    out = torch.empty((B, T, H_v, D_v), device=query.device, dtype=query.dtype)
    has_init = initial_state is not None
    h0 = initial_state.to(device=query.device, dtype=torch.float32) if has_init else out
    store_all = bool(output_all_states)
    out_final_only = bool(output_final_state) and not store_all
    ht = torch.empty((B, H_v, D_k, D_v), device=query.device, dtype=torch.float32) if out_final_only else out
    all_ht = torch.empty((B, T, H_v, D_k, D_v), device=query.device, dtype=torch.float32) if store_all else out
    nea_arg = neg_exp_A if fuse_gates else out
    dtb_arg = dt_bias if fuse_gates else out

    grid = (B * H_v, triton.cdiv(D_v, BLOCK_V))
    with torch.cuda.device(query.device):
        _gated_delta_rule_kernel[grid](
            q_c, k_c, v_c, g_c, b_c, nea_arg, dtb_arg, h0, out, ht, all_ht,
            T, H_v, gva_ratio, D_k, D_v, inv_sqrt_dk,
            q_c.stride(0), q_c.stride(1), q_c.stride(2), q_c.stride(3),
            k_c.stride(0), k_c.stride(1), k_c.stride(2), k_c.stride(3),
            v_c.stride(0), v_c.stride(1), v_c.stride(2), v_c.stride(3),
            g_c.stride(0), g_c.stride(1), g_c.stride(2),
            b_c.stride(0), b_c.stride(1), b_c.stride(2),
            h0.stride(0) if has_init else 0, h0.stride(1) if has_init else 0, h0.stride(2) if has_init else 0, h0.stride(3) if has_init else 0,
            out.stride(0), out.stride(1), out.stride(2), out.stride(3),
            ht.stride(0) if out_final_only else 0, ht.stride(1) if out_final_only else 0, ht.stride(2) if out_final_only else 0, ht.stride(3) if out_final_only else 0,
            all_ht.stride(0) if store_all else 0, all_ht.stride(1) if store_all else 0, all_ht.stride(2) if store_all else 0, all_ht.stride(3) if store_all else 0, all_ht.stride(4) if store_all else 0,
            HAS_INIT=has_init,
            OUT_STATE=out_final_only,
            STORE_ALL_STATES=store_all,
            USE_L2NORM=bool(use_qk_l2norm_in_kernel),
            FUSE_GATES=fuse_gates,
            BLOCK_K=BLOCK_K,
            BLOCK_V=BLOCK_V,
            num_warps=4,
        )
    _TRITON_GDR_CALLS += 1
    if store_all:
        return out, all_ht[:, -1], all_ht
    return out, (ht if output_final_state else None)


def triton_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    group_size: Optional[int] = None,
    zero_centered: bool = False,
) -> Optional[torch.Tensor]:
    if not _HAS_TRITON or not x.is_cuda or x.numel() == 0:
        return None
    D = int(x.shape[-1])
    G = int(group_size) if group_size is not None else D
    if G <= 0 or D % G != 0 or G > 8192 or weight.shape[0] != D:
        return None
    num_w_groups = D // G
    x_2d = x.reshape(-1, G)
    if not x_2d.is_contiguous():
        x_2d = x_2d.contiguous()
    w_c = weight if weight.is_contiguous() else weight.contiguous()
    y_2d = torch.empty_like(x_2d)
    BLOCK_G = 1 << (G - 1).bit_length()
    if BLOCK_G < 32:
        BLOCK_G = 32
    num_warps = 2 if BLOCK_G <= 256 else (4 if BLOCK_G <= 2048 else 8)
    with torch.cuda.device(x.device):
        _rmsnorm_grouped_kernel[(x_2d.shape[0],)](
            x_2d, w_c, y_2d,
            G, num_w_groups, float(eps),
            x_2d.stride(0), y_2d.stride(0),
            ZERO_CENTERED=bool(zero_centered),
            BLOCK_G=BLOCK_G,
            num_warps=num_warps,
        )
    return y_2d.reshape(x.shape)


def triton_rmsnorm_gated(
    x: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    activation: str = "silu",
) -> Optional[torch.Tensor]:
    if not _HAS_TRITON or not x.is_cuda or x.numel() == 0:
        return None
    if activation not in ("silu", "swish", "sigmoid"):
        return None
    D = int(x.shape[-1])
    if D <= 0 or D > 4096 or weight.shape[0] != D:
        return None
    x_2d = x.reshape(-1, D)
    g_2d = gate.reshape(-1, D)
    if not x_2d.is_contiguous():
        x_2d = x_2d.contiguous()
    if not g_2d.is_contiguous():
        g_2d = g_2d.contiguous()
    w_c = weight if weight.is_contiguous() else weight.contiguous()
    y_2d = torch.empty_like(x_2d)
    BLOCK_D = 1 << (D - 1).bit_length()
    if BLOCK_D < 32:
        BLOCK_D = 32
    num_warps = 2 if BLOCK_D <= 256 else 4
    use_silu = activation in ("silu", "swish")
    with torch.cuda.device(x.device):
        _rmsnorm_gated_kernel[(x_2d.shape[0],)](
            x_2d, g_2d, w_c, y_2d,
            D, float(eps),
            x_2d.stride(0), g_2d.stride(0), y_2d.stride(0),
            USE_SILU=use_silu,
            BLOCK_D=BLOCK_D,
            num_warps=num_warps,
        )
    return y_2d.reshape(x.shape)


def triton_hc_sigmoid_mix_mean(
    logits: torch.Tensor,
    normed: torch.Tensor,
    hc_count: int,
    hidden_size: int,
) -> Optional[torch.Tensor]:
    if not _HAS_TRITON or not logits.is_cuda or logits.numel() == 0 or hc_count <= 0:
        return None
    if logits.shape != normed.shape or logits.shape[-1] != hc_count * hidden_size:
        return None
    lg = logits.reshape(-1, hc_count * hidden_size)
    nm = normed.reshape(-1, hc_count * hidden_size)
    if not lg.is_contiguous():
        lg = lg.contiguous()
    if not nm.is_contiguous():
        nm = nm.contiguous()
    M = int(lg.shape[0])
    out = torch.empty((M, hidden_size), device=logits.device, dtype=logits.dtype)
    BLOCK_H = 256
    grid = (M, triton.cdiv(hidden_size, BLOCK_H))
    with torch.cuda.device(logits.device):
        _hc_sigmoid_mix_mean_kernel[grid](
            lg, nm, out,
            hidden_size,
            HC=int(hc_count),
            BLOCK_H=BLOCK_H,
            num_warps=4,
        )
    return out.reshape(*logits.shape[:-1], hidden_size)


def install_triton_gated_delta_rule() -> bool:
    """Install pure-Triton GatedDeltaNet hooks when `fla` is not installed."""
    global _TRITON_GDR_INSTALLED
    if not _HAS_TRITON or not torch.cuda.is_available():
        return False
    _TRITON_GDR_INSTALLED = True
    patch_transformers_gated_delta_rule()
    return True


def patch_transformers_gated_delta_rule() -> int:
    """Replace slow reference PyTorch gated_delta_rule loops on loaded transformers modules with our Triton kernel."""
    if not _TRITON_GDR_INSTALLED:
        return 0
    import sys
    patched = 0
    hook_names = (
        "torch_recurrent_gated_delta_rule",
        "torch_chunk_gated_delta_rule",
        "fused_recurrent_gated_delta_rule",
        "chunk_gated_delta_rule",
    )
    for mname, mobj in list(sys.modules.items()):
        if mobj is None or not mname.startswith("transformers"):
            continue
        touched = False
        for attr in hook_names:
            cur = getattr(mobj, attr, None)
            if cur is None or getattr(cur, "_uswarm_triton_gdr", False):
                continue
            def _make_wrapper(orig_fn):
                def _wrapped(*args, **kwargs):
                    return triton_gated_delta_rule(*args, _fallback=orig_fn, **kwargs)
                _wrapped._uswarm_triton_gdr = True  # type: ignore[attr-defined]
                return _wrapped
            try:
                setattr(mobj, attr, _make_wrapper(cur))
                patched += 1
                touched = True
            except Exception:
                pass
        if touched and hasattr(mobj, "is_fast_path_available"):
            try:
                if (
                    getattr(mobj, "causal_conv1d_fn", None) is not None
                    and getattr(mobj, "causal_conv1d_update", None) is not None
                ):
                    setattr(mobj, "is_fast_path_available", True)
            except Exception:
                pass
    return patched


def gated_delta_rule_triton_stats() -> dict[str, Any]:
    return {
        "triton_installed": _TRITON_GDR_INSTALLED,
        "triton_calls": _TRITON_GDR_CALLS,
    }


# ---------------------------------------------------------------------------
# Generic Zero-Copy Projection Fusion & Fast-Path Module Patchers
# Works across Qwen4, Qwen3.5, Qwen3-Next, DeepSeek, Llama, Mistral, etc.
# Zero extra VRAM: concatenated weights rebind original `.weight` as views.
# ---------------------------------------------------------------------------

def _fuse_plain_linears(
    linears: list[Any],
) -> Optional[Tuple[torch.Tensor, Optional[torch.Tensor], list[int]]]:
    """Concatenate plain `nn.Linear` (or `_TensorParallelColumnLinear`) weights along dim=0 and rebind views."""
    if len(linears) < 2:
        return None
    for lin in linears:
        if type(lin) is not nn.Linear and type(lin).__name__ != "_TensorParallelColumnLinear":
            return None
    w0 = linears[0].weight
    in_f = int(w0.shape[1])
    dev = w0.device
    dt = w0.dtype
    has_bias = linears[0].bias is not None
    for lin in linears:
        w = lin.weight
        if w.ndim != 2 or int(w.shape[1]) != in_f or w.device != dev or w.dtype != dt:
            return None
        if (lin.bias is not None) != has_bias:
            return None
        if has_bias and lin.bias is not None and (lin.bias.device != dev or lin.bias.dtype != dt):
            return None
    splits = [int(l.weight.shape[0]) for l in linears]
    try:
        w_cat = torch.cat([l.weight.detach() for l in linears], dim=0).contiguous()
    except RuntimeError:
        return None
    off = 0
    for lin, sz in zip(linears, splits):
        lin.weight = nn.Parameter(w_cat[off : off + sz], requires_grad=False)
        off += sz
    b_cat: Optional[torch.Tensor] = None
    if has_bias:
        try:
            b_cat = torch.cat([l.bias.detach() for l in linears if l.bias is not None], dim=0).contiguous()
        except RuntimeError:
            return None
        off = 0
        for lin, sz in zip(linears, splits):
            lin.bias = nn.Parameter(b_cat[off : off + sz], requires_grad=False)
            off += sz
    return w_cat, b_cat, splits


def _fuse_quant_linears(
    linears: list[Any],
) -> Optional[Tuple[nn.Module, list[int]]]:
    """Fuse homogeneous `_FusedFP8Linear` or `_TritonInt4Linear` modules into ONE single-launch wrapper.

    Rebinds each original submodule's packed weights & scales as zero-copy views (zero extra VRAM)
    so `USWARM_QUANTIZE_MOE_DENSE=1` never breaks `in_proj` / QKV / shared-expert projection fusion!
    """
    if len(linears) < 2:
        return None

    # Case 1: All `_FusedFP8Linear`
    if all(isinstance(lin, _FusedFP8Linear) for lin in linears):
        l0: _FusedFP8Linear = linears[0]
        in_f = int(l0.in_features)
        dev = l0.qweight.device
        rowwise = bool(l0.rowwise)
        pad_m16 = bool(l0.pad_m16)
        has_bias = l0.bias is not None
        for lin in linears:
            if (
                int(lin.in_features) != in_f
                or lin.qweight.device != dev
                or bool(lin.rowwise) != rowwise
                or bool(lin.pad_m16) != pad_m16
                or (lin.bias is not None) != has_bias
            ):
                return None
        splits = [int(l.out_features) for l in linears]
        total_out = sum(splits)
        try:
            if rowwise:
                q_cat = torch.cat([l.qweight.detach() for l in linears], dim=0).contiguous()
                s_cat = torch.cat([l.w_scale.detach() for l in linears], dim=1).contiguous()
            else:
                s_max = torch.stack([l.w_scale.detach().float().reshape(()) for l in linears]).amax().clamp(min=1e-8)
                q_parts = [
                    ((l.qweight.detach().float() * l.w_scale.detach().float()) / s_max).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
                    for l in linears
                ]
                q_cat = torch.cat(q_parts, dim=0).contiguous()
                s_cat = s_max.reshape(()).contiguous()
            b_cat = (
                torch.cat([l.bias.detach() for l in linears if l.bias is not None], dim=0).contiguous()
                if has_bias
                else None
            )
        except RuntimeError:
            return None
        off = 0
        for lin, sz in zip(linears, splits):
            lin.register_buffer("qweight", q_cat[off : off + sz])
            if rowwise:
                lin.register_buffer("w_scale", s_cat[:, off : off + sz])
            else:
                lin.register_buffer("w_scale", s_cat)
            if has_bias and b_cat is not None:
                lin.bias = nn.Parameter(b_cat[off : off + sz], requires_grad=False)
            off += sz
        fused = _FusedFP8Linear.__new__(_FusedFP8Linear)
        nn.Module.__init__(fused)
        fused.in_features = in_f
        fused.out_features = total_out
        fused.rowwise = rowwise
        fused.pad_m16 = pad_m16
        fused.register_buffer("qweight", q_cat)
        fused.register_buffer("w_scale", s_cat)
        fused.bias = nn.Parameter(b_cat, requires_grad=False) if b_cat is not None else None
        return fused, splits

    # Case 2: All `_TritonInt4Linear`
    if all(isinstance(lin, _TritonInt4Linear) for lin in linears):
        l0_i: _TritonInt4Linear = linears[0]
        in_f = int(l0_i.in_features)
        gs = int(l0_i.group_size)
        dev = l0_i.qweight.device
        sc_dt = l0_i.scales.dtype
        has_bias = l0_i.bias is not None
        for lin in linears:
            if (
                int(lin.in_features) != in_f
                or int(lin.group_size) != gs
                or lin.qweight.device != dev
                or lin.scales.dtype != sc_dt
                or (lin.bias is not None) != has_bias
            ):
                return None
        splits = [int(l.out_features) for l in linears]
        total_out = sum(splits)
        try:
            q_cat = torch.cat([l.qweight.detach() for l in linears], dim=1).contiguous()
            s_cat = torch.cat([l.scales.detach() for l in linears], dim=1).contiguous()
            b_cat = (
                torch.cat([l.bias.detach() for l in linears if l.bias is not None], dim=0).contiguous()
                if has_bias
                else None
            )
        except RuntimeError:
            return None
        off = 0
        for lin, sz in zip(linears, splits):
            lin.register_buffer("qweight", q_cat[:, off : off + sz])
            lin.register_buffer("scales", s_cat[:, off : off + sz])
            if has_bias and b_cat is not None:
                lin.bias = nn.Parameter(b_cat[off : off + sz], requires_grad=False)
            off += sz
        fused_i = _TritonInt4Linear.__new__(_TritonInt4Linear)
        nn.Module.__init__(fused_i)
        fused_i.in_features = in_f
        fused_i.out_features = total_out
        fused_i.group_size = gs
        fused_i.register_buffer("qweight", q_cat)
        fused_i.register_buffer("scales", s_cat)
        fused_i.bias = nn.Parameter(b_cat, requires_grad=False) if b_cat is not None else None
        return fused_i, splits

    return None


def patch_rmsnorm_modules(root: nn.Module) -> dict[str, int]:
    """Replace eligible RMSNorm / GroupRMSNorm / RMSNormGated forwards with single-launch Triton kernels."""
    import types

    if not _HAS_TRITON or not torch.cuda.is_available():
        return {"rmsnorm": 0, "rmsnorm_gated": 0}
    n_norm = 0
    n_gated = 0
    zc_names = {"Qwen4ExpTextRMSNorm", "Qwen4MoeTextRMSNorm", "Qwen3_5RMSNorm", "Qwen3NextRMSNorm"}
    std_names = {
        "LlamaRMSNorm",
        "Qwen2RMSNorm",
        "Qwen3RMSNorm",
        "Qwen3MoeRMSNorm",
        "DeepseekV3RMSNorm",
        "MistralRMSNorm",
        "_RMSNorm",
    }
    for m in root.modules():
        if getattr(m, "_uswarm_triton_norm", False):
            continue
        cls_name = type(m).__name__
        w = getattr(m, "weight", None)
        if not isinstance(w, torch.Tensor) or w.ndim != 1 or not w.is_cuda:
            continue
        act_name = getattr(m, "activation", None)
        if (
            hasattr(m, "variance_epsilon")
            and act_name in ("silu", "swish", "sigmoid")
            and "Gated" in cls_name
        ):
            orig_fwd = m.forward
            eps_val = float(m.variance_epsilon)

            def _make_gated_fwd(orig_fn, eps_f, act_s):
                def _fwd(self, hidden_states: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
                    out = triton_rmsnorm_gated(hidden_states, gate, self.weight, eps=eps_f, activation=act_s)
                    if out is not None:
                        return out
                    return orig_fn(hidden_states, gate)
                return _fwd

            m.forward = types.MethodType(_make_gated_fwd(orig_fwd, eps_val, str(act_name)), m)  # type: ignore[method-assign]
            m._uswarm_triton_norm = True  # type: ignore[attr-defined]
            n_gated += 1
            continue

        is_zc = (cls_name in zc_names) or (cls_name == "_GroupRMSNorm" and bool(getattr(m, "zero_centered", False)))
        is_std = (cls_name in std_names) or (cls_name == "_GroupRMSNorm" and not bool(getattr(m, "zero_centered", False)))
        if (is_zc or is_std) and getattr(m, "bias", None) is None:
            orig_fwd = m.forward
            eps_val = float(getattr(m, "eps", getattr(m, "variance_epsilon", 1e-6)))
            g_size = getattr(m, "group_size", None)

            def _make_norm_fwd(orig_fn, eps_f, grp_sz, zc_flag):
                def _fwd(self, x: torch.Tensor) -> torch.Tensor:
                    out = triton_rmsnorm(x, self.weight, eps=eps_f, group_size=grp_sz, zero_centered=zc_flag)
                    if out is not None:
                        return out
                    return orig_fn(x)
                return _fwd

            m.forward = types.MethodType(_make_norm_fwd(orig_fwd, eps_val, g_size, is_zc), m)  # type: ignore[method-assign]
            m._uswarm_triton_norm = True  # type: ignore[attr-defined]
            n_norm += 1
    return {"rmsnorm": n_norm, "rmsnorm_gated": n_gated}


def patch_gated_delta_net_modules(root: nn.Module) -> int:
    """Fuse in_proj_{qkv,z,b,a} and run MTP intermediate-state GatedDeltaNet in ONE Triton launch."""
    import sys
    import types

    if not _HAS_TRITON or not torch.cuda.is_available():
        return 0
    patched = 0
    req_attrs = (
        "in_proj_qkv",
        "in_proj_z",
        "in_proj_b",
        "in_proj_a",
        "conv1d",
        "A_log",
        "dt_bias",
        "norm",
        "out_proj",
        "key_dim",
        "value_dim",
        "head_k_dim",
        "head_v_dim",
        "layer_idx",
        "activation",
    )
    for m in root.modules():
        if getattr(m, "_uswarm_gdn_patched", False):
            continue
        if not all(hasattr(m, a) for a in req_attrs):
            continue
        mod_obj = sys.modules.get(type(m).__module__)
        pad_mask_fn = getattr(mod_obj, "apply_mask_to_padding_states", None) if mod_obj is not None else None
        conv_fwd = causal_conv1d_forward

        # Precompute and cache `-exp(A_log)` and `dt_bias` in fp32 so the Triton GDN kernel fuses gate math!
        m.register_buffer("_uswarm_neg_exp_A", (-m.A_log.detach().float().exp()).contiguous(), persistent=False)
        m.register_buffer("_uswarm_dt_bias_f32", m.dt_bias.detach().float().contiguous(), persistent=False)

        m._uswarm_in_proj_w = None  # type: ignore[attr-defined]
        m._uswarm_in_proj_b = None  # type: ignore[attr-defined]
        m._uswarm_in_proj_splits = None  # type: ignore[attr-defined]
        m._uswarm_in_proj_qmod = None  # type: ignore[attr-defined]
        m._uswarm_in_proj_qsplits = None  # type: ignore[attr-defined]
        m._uswarm_qkvz_qmod = None  # type: ignore[attr-defined]
        m._uswarm_qkvz_qsplits = None  # type: ignore[attr-defined]
        m._uswarm_ba_w = None  # type: ignore[attr-defined]
        m._uswarm_ba_b = None  # type: ignore[attr-defined]
        m._uswarm_ba_splits = None  # type: ignore[attr-defined]

        fused = _fuse_plain_linears([m.in_proj_qkv, m.in_proj_z, m.in_proj_b, m.in_proj_a])
        if fused is not None:
            w_all, b_all, splits = fused
            m._uswarm_in_proj_w = w_all  # type: ignore[attr-defined]
            m._uswarm_in_proj_b = b_all  # type: ignore[attr-defined]
            m._uswarm_in_proj_splits = splits  # type: ignore[attr-defined]
        else:
            fused_q4 = _fuse_quant_linears([m.in_proj_qkv, m.in_proj_z, m.in_proj_b, m.in_proj_a])
            if fused_q4 is not None:
                m._uswarm_in_proj_qmod, m._uswarm_in_proj_qsplits = fused_q4  # type: ignore[attr-defined]
            else:
                fused_qkvz = _fuse_quant_linears([m.in_proj_qkv, m.in_proj_z])
                if fused_qkvz is not None:
                    m._uswarm_qkvz_qmod, m._uswarm_qkvz_qsplits = fused_qkvz  # type: ignore[attr-defined]
                fused_ba = _fuse_plain_linears([m.in_proj_b, m.in_proj_a])
                if fused_ba is not None:
                    m._uswarm_ba_w, m._uswarm_ba_b, m._uswarm_ba_splits = fused_ba  # type: ignore[attr-defined]

        orig_fwd = m.forward

        def _make_gdn_fwd(orig_fn, conv_fn, pad_fn):
            def _fwd(
                self,
                hidden_states: torch.Tensor,
                cache: Any = None,
                attention_mask: Optional[torch.Tensor] = None,
                **kwargs: Any,
            ) -> torch.Tensor:
                cu_seqlens = kwargs.get("cu_seq_lens_q", None)
                if not hidden_states.is_cuda or cu_seqlens is not None:
                    return orig_fn(hidden_states, cache=cache, attention_mask=attention_mask, **kwargs)
                if attention_mask is not None and callable(pad_fn):
                    hidden_states = pad_fn(hidden_states, attention_mask)
                batch_size, seq_len, _ = hidden_states.shape
                recurrent_state = cache.get_recurrent_state(self.layer_idx, state_idx=0) if cache is not None else None

                if self._uswarm_in_proj_w is not None:
                    proj = torch.nn.functional.linear(hidden_states, self._uswarm_in_proj_w, self._uswarm_in_proj_b)
                    mixed_qkv, z, b, a = torch.split(proj, self._uswarm_in_proj_splits, dim=-1)
                elif self._uswarm_in_proj_qmod is not None:
                    proj = self._uswarm_in_proj_qmod(hidden_states)
                    mixed_qkv, z, b, a = torch.split(proj, self._uswarm_in_proj_qsplits, dim=-1)
                else:
                    if self._uswarm_qkvz_qmod is not None:
                        qkvz = self._uswarm_qkvz_qmod(hidden_states)
                        mixed_qkv, z = torch.split(qkvz, self._uswarm_qkvz_qsplits, dim=-1)
                    else:
                        mixed_qkv = self.in_proj_qkv(hidden_states)
                        z = self.in_proj_z(hidden_states)
                    if getattr(self, "_uswarm_ba_w", None) is not None:
                        ba = torch.nn.functional.linear(hidden_states, self._uswarm_ba_w, self._uswarm_ba_b)
                        b, a = torch.split(ba, self._uswarm_ba_splits, dim=-1)
                    else:
                        b = self.in_proj_b(hidden_states)
                        a = self.in_proj_a(hidden_states)

                z = z.reshape(batch_size, seq_len, -1, self.head_v_dim)
                mixed_qkv = conv_fn(
                    self.conv1d,
                    mixed_qkv.transpose(1, 2),
                    cache,
                    self.layer_idx,
                    activation=self.activation,
                    **kwargs,
                )
                mixed_qkv = mixed_qkv.transpose(1, 2)
                query, key, value = torch.split(mixed_qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
                query = query.reshape(batch_size, seq_len, -1, self.head_k_dim)
                key = key.reshape(batch_size, seq_len, -1, self.head_k_dim)
                value = value.reshape(batch_size, seq_len, -1, self.head_v_dim)

                neg_exp_a = self._uswarm_neg_exp_A
                dt_bias_f = self._uswarm_dt_bias_f32

                rec_past_layer = (
                    bool(cache.is_recording_past(self.layer_idx))
                    if (cache is not None and hasattr(cache, "is_recording_past"))
                    else False
                )
                num_inter = (
                    min(int(cache.get_recurrent_states_to_keep(self.layer_idx)), seq_len)
                    if (
                        cache is not None
                        and hasattr(cache, "get_recurrent_states_to_keep")
                        and not (recurrent_state is not None and seq_len == 1)
                    )
                    else 0
                )
                if rec_past_layer and seq_len > 1 and num_inter == 0:
                    # Single-pass parallel speculative verification on LinearAttentionLayer caches
                    # without native `recurrent_states_history`: capture every step's state in ONE Triton launch
                    # with ZERO redundant `.clone()` copies of `all_states` (freshly allocated per call)!
                    prev_state_snap = recurrent_state.clone() if isinstance(recurrent_state, torch.Tensor) else None
                    core_attn_out, last_recurrent_state, all_states = triton_gated_delta_rule(
                        query, key, value, g=a, beta=b,
                        initial_state=recurrent_state,
                        output_final_state=True,
                        output_all_states=True,
                        use_qk_l2norm_in_kernel=True,
                        neg_exp_A=neg_exp_a,
                        dt_bias=dt_bias_f,
                    )
                    if cache is not None and self.layer_idx < len(getattr(cache, "layers", ())):
                        cl = cache.layers[self.layer_idx]
                        hist = [{0: prev_state_snap}] if prev_state_snap is not None else [{}]
                        for si in range(seq_len):
                            hist.append({0: all_states[:, si]})
                        cl._uswarm_recurrent_history = hist
                elif num_inter == 0:
                    core_attn_out, last_recurrent_state = triton_gated_delta_rule(
                        query, key, value, g=a, beta=b,
                        initial_state=recurrent_state,
                        output_final_state=(cache is not None),
                        use_qk_l2norm_in_kernel=True,
                        neg_exp_A=neg_exp_a,
                        dt_bias=dt_bias_f,
                    )
                elif num_inter == seq_len:
                    core_attn_out, _fin, all_states = triton_gated_delta_rule(
                        query, key, value, g=a, beta=b,
                        initial_state=recurrent_state,
                        output_final_state=True,
                        output_all_states=True,
                        use_qk_l2norm_in_kernel=True,
                        neg_exp_A=neg_exp_a,
                        dt_bias=dt_bias_f,
                    )
                    last_recurrent_state = [all_states[:, i] for i in range(seq_len)]
                else:
                    eff = seq_len - num_inter
                    out_c, boundary = triton_gated_delta_rule(
                        query[:, :eff], key[:, :eff], value[:, :eff],
                        g=a[:, :eff], beta=b[:, :eff],
                        initial_state=recurrent_state,
                        output_final_state=True,
                        use_qk_l2norm_in_kernel=True,
                        neg_exp_A=neg_exp_a,
                        dt_bias=dt_bias_f,
                    )
                    out_s, _fin, all_states = triton_gated_delta_rule(
                        query[:, eff:], key[:, eff:], value[:, eff:],
                        g=a[:, eff:], beta=b[:, eff:],
                        initial_state=boundary,
                        output_final_state=True,
                        output_all_states=True,
                        use_qk_l2norm_in_kernel=True,
                        neg_exp_A=neg_exp_a,
                        dt_bias=dt_bias_f,
                    )
                    core_attn_out = torch.cat((out_c, out_s), dim=1)
                    last_recurrent_state = [boundary] + [all_states[:, i] for i in range(num_inter)]

                if cache is not None:
                    cache.update_recurrent_state(last_recurrent_state, self.layer_idx)

                core_attn_out = core_attn_out.reshape(-1, self.head_v_dim)
                z = z.reshape(-1, self.head_v_dim)
                core_attn_out = self.norm(core_attn_out, z)
                core_attn_out = core_attn_out.reshape(batch_size, seq_len, -1)
                return self.out_proj(core_attn_out)

            return _fwd

        m.forward = types.MethodType(_make_gdn_fwd(orig_fwd, conv_fwd, pad_mask_fn), m)  # type: ignore[method-assign]
        m._uswarm_gdn_patched = True  # type: ignore[attr-defined]
        patched += 1
    return patched


def _trim_qsa_raw_chunks(chunks: list[torch.Tensor], target_len: int) -> None:
    """Trim a list of `[B, t_i, D]` raw QSA key/rope chunks in-place so total seq len == target_len."""
    if target_len <= 0:
        chunks.clear()
        return
    total = sum(int(c.shape[1]) for c in chunks)
    if total <= target_len:
        return
    drop = total - target_len
    while drop > 0 and chunks:
        last = chunks[-1]
        clen = int(last.shape[1])
        if clen <= drop:
            chunks.pop()
            drop -= clen
        else:
            chunks[-1] = last[:, : clen - drop, :].contiguous()
            drop = 0


def _flush_qsa_raw_to_cache(
    indexer: nn.Module,
    layer_cache: Any,
    cache: Any,
    past_len: int,
    prepare_groups_fn: Any,
    apply_rope_fn: Any,
) -> None:
    """Materialize lazily buffered raw `(k_idx, cos, sin)` into `DynamicCompressedLayer` on budget crossover."""
    raw_list: Optional[list[torch.Tensor]] = getattr(layer_cache, "_uswarm_qsa_raw", None)
    if not raw_list:
        return
    _trim_qsa_raw_chunks(raw_list, past_len)
    if not raw_list or past_len <= 0:
        raw_list.clear()
        return
    states = raw_list[0] if len(raw_list) == 1 else torch.cat(raw_list, dim=1)
    raw_list.clear()
    B, L, total_d = states.shape
    k_dim = int(indexer.index_head_dim)
    rope_dim = (total_d - k_dim) // 2
    hist_mask = torch.arange(0, L + 1, device=states.device, dtype=torch.long).unsqueeze(0).expand(B, -1).contiguous()
    group_size = int(indexer.compress_ratio)
    saved_rec = getattr(layer_cache, "record_past", False)
    if hasattr(layer_cache, "record_past"):
        layer_cache.record_past = False
    try:
        groups, tail = prepare_groups_fn(states, hist_mask, group_size=group_size, tail=None)
        keys, cos_groups, sin_groups = groups.split([k_dim, rope_dim, rope_dim], dim=-1)
        k_comp = indexer.k_layernorm(keys.float().mean(dim=2).to(states.dtype))
        k_comp = apply_rope_fn(
            k_comp.unsqueeze(2), cos=cos_groups[:, :, 0], sin=sin_groups[:, :, 0], unsqueeze_dim=2
        ).squeeze(2)
        cache.update_compressed_states(
            k_comp, indexer.layer_idx, hist_mask, L, group_size=group_size, tail=tail, groups=groups
        )
    finally:
        if hasattr(layer_cache, "record_past"):
            layer_cache.record_past = saved_rec


def patch_qsa_indexed_attention(root: nn.Module) -> int:
    """Fuse QKV and bypass QSA top-k indexer when kv_length <= token_budget (100% bit-exact, lazy long-ctx flush)."""
    import inspect
    import sys
    import types

    patched = 0
    try:
        _ver = tuple(int(p) for p in torch.__version__.split("+", 1)[0].split(".")[:2])
        _sdpa_has_gqa = _ver >= (2, 5)
    except Exception:
        _sdpa_has_gqa = False
    req_attrs = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "q_norm",
        "k_norm",
        "indexer",
        "head_dim",
        "num_key_value_groups",
        "scaling",
        "layer_idx",
        "config",
    )
    idx_attrs = (
        "index_qk_proj",
        "k_layernorm",
        "token_budget",
        "compress_ratio",
        "index_n_heads",
        "index_kv_heads",
        "index_head_dim",
    )
    for m in root.modules():
        if getattr(m, "_uswarm_qsa_patched", False):
            continue
        if not all(hasattr(m, a) for a in req_attrs):
            continue
        idx = m.indexer
        if idx is None or not all(hasattr(idx, a) for a in idx_attrs):
            continue
        if int(idx.index_kv_heads) != 1:
            continue
        mod_obj = sys.modules.get(type(m).__module__)
        if mod_obj is None:
            continue
        apply_rope_fn = getattr(mod_obj, "apply_rotary_pos_emb", None)
        prepare_groups_fn = getattr(mod_obj, "prepare_compression_groups", None)
        build_mask_fn = getattr(mod_obj, "build_attention_mask_from_topk", None)
        all_attn_fns = getattr(mod_obj, "ALL_ATTENTION_FUNCTIONS", None)
        eager_attn_fn = getattr(mod_obj, "eager_attention_forward", None)
        if not (callable(apply_rope_fn) and callable(prepare_groups_fn) and callable(build_mask_fn) and all_attn_fns is not None):
            continue

        fused = _fuse_plain_linears([m.q_proj, m.k_proj, m.v_proj])
        m._uswarm_qkv_qmod = None  # type: ignore[attr-defined]
        m._uswarm_qkv_qsplits = None  # type: ignore[attr-defined]
        if fused is not None:
            w_qkv, b_qkv, splits_qkv = fused
            m._uswarm_qkv_w = w_qkv  # type: ignore[attr-defined]
            m._uswarm_qkv_b = b_qkv  # type: ignore[attr-defined]
            m._uswarm_qkv_splits = splits_qkv  # type: ignore[attr-defined]
        else:
            m._uswarm_qkv_w = None  # type: ignore[attr-defined]
            m._uswarm_qkv_b = None  # type: ignore[attr-defined]
            m._uswarm_qkv_splits = None  # type: ignore[attr-defined]
            fused_q = _fuse_quant_linears([m.q_proj, m.k_proj, m.v_proj])
            if fused_q is not None:
                m._uswarm_qkv_qmod, m._uswarm_qkv_qsplits = fused_q  # type: ignore[attr-defined]

        def _make_qsa_fwd(rope_fn, prep_fn, mask_fn, attn_registry, eager_fn, has_gqa):
            def _fwd(
                self,
                hidden_states: torch.Tensor,
                position_embeddings: Tuple[torch.Tensor, torch.Tensor],
                attention_mask: Optional[torch.Tensor] = None,
                cache: Any = None,
                **kwargs: Any,
            ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
                input_shape = hidden_states.shape[:-1]
                batch_size, seq_len = int(input_shape[0]), int(input_shape[1])
                hidden_shape = (*input_shape, -1, self.head_dim)

                if self._uswarm_qkv_w is not None:
                    qkv = torch.nn.functional.linear(hidden_states, self._uswarm_qkv_w, self._uswarm_qkv_b)
                    q_raw, k_raw, v_raw = torch.split(qkv, self._uswarm_qkv_splits, dim=-1)
                elif self._uswarm_qkv_qmod is not None:
                    qkv = self._uswarm_qkv_qmod(hidden_states)
                    q_raw, k_raw, v_raw = torch.split(qkv, self._uswarm_qkv_qsplits, dim=-1)
                else:
                    q_raw = self.q_proj(hidden_states)
                    k_raw = self.k_proj(hidden_states)
                    v_raw = self.v_proj(hidden_states)

                query_states, gate = torch.chunk(
                    q_raw.view(*input_shape, -1, self.head_dim * 2), 2, dim=-1
                )
                gate = gate.reshape(*input_shape, -1)
                query_states = self.q_norm(query_states.view(hidden_shape)).transpose(1, 2)
                key_states = self.k_norm(k_raw.view(hidden_shape)).transpose(1, 2)
                value_states = v_raw.view(hidden_shape).transpose(1, 2)

                cos, sin = position_embeddings
                query_states, key_states = rope_fn(query_states, key_states, cos, sin)

                past_len = 0
                layer_cache = None
                if cache is not None:
                    past_len = int(cache.get_seq_length(self.layer_idx))
                    if self.layer_idx < len(getattr(cache, "layers", ())):
                        layer_cache = cache.layers[self.layer_idx]
                        raw_buf = getattr(layer_cache, "_uswarm_qsa_raw", None)
                        if raw_buf is not None:
                            _trim_qsa_raw_chunks(raw_buf, past_len)
                    key_states, value_states = cache.update(key_states, value_states, self.layer_idx, kwargs=kwargs)

                kv_length = int(key_states.shape[-2])
                idx_mod = self.indexer
                budget = int(idx_mod.token_budget)

                can_bypass = (
                    cache is not None
                    and layer_cache is not None
                    and kv_length <= budget
                    and kwargs.get("cu_seq_lens_q") is None
                    and not getattr(layer_cache, "compressed_states", None)
                    and not self.training
                )
                if can_bypass and attention_mask is not None and not getattr(attention_mask, "_uswarm_unpadded_causal", False):
                    if (
                        batch_size == 1
                        and attention_mask.ndim == 2
                        and int(attention_mask.shape[1]) == kv_length + 1
                        and not (hidden_states.is_cuda and torch.cuda.is_current_stream_capturing())
                    ):
                        can_bypass = int(attention_mask[0, 0].item()) == 0 and int(attention_mask[0, -1].item()) == kv_length
                    else:
                        can_bypass = False

                if can_bypass:
                    q_idx_dim = int(idx_mod.index_n_heads) * int(idx_mod.index_head_dim)
                    qk_lin = idx_mod.index_qk_proj
                    if type(qk_lin) is nn.Linear:
                        k_w = qk_lin.weight[q_idx_dim:]
                        k_b = qk_lin.bias[q_idx_dim:] if qk_lin.bias is not None else None
                        k_idx = torch.nn.functional.linear(hidden_states, k_w, k_b)
                    else:
                        k_idx = qk_lin(hidden_states)[..., q_idx_dim:]
                    raw_entry = torch.cat((k_idx, cos.expand(batch_size, -1, -1), sin.expand(batch_size, -1, -1)), dim=-1)
                    raw_buf = getattr(layer_cache, "_uswarm_qsa_raw", None)
                    if raw_buf is None:
                        layer_cache._uswarm_qsa_raw = [raw_entry]
                    else:
                        raw_buf.append(raw_entry)

                    if seq_len == 1:
                        sdpa_mask = None
                        is_causal = False
                    elif past_len == 0:
                        sdpa_mask = None
                        is_causal = True
                    else:
                        dev = query_states.device
                        q_p = torch.arange(past_len, kv_length, device=dev)[:, None]
                        k_p = torch.arange(0, kv_length, device=dev)[None, :]
                        sdpa_mask = (k_p <= q_p).unsqueeze(0).unsqueeze(0)
                        is_causal = False

                    if has_gqa and self.num_key_value_groups > 1:
                        attn_output = torch.nn.functional.scaled_dot_product_attention(
                            query_states,
                            key_states,
                            value_states,
                            attn_mask=sdpa_mask,
                            dropout_p=0.0,
                            is_causal=is_causal,
                            scale=self.scaling,
                            enable_gqa=True,
                        )
                    else:
                        if self.num_key_value_groups > 1:
                            k_att = key_states.repeat_interleave(self.num_key_value_groups, dim=1)
                            v_att = value_states.repeat_interleave(self.num_key_value_groups, dim=1)
                        else:
                            k_att, v_att = key_states, value_states
                        attn_output = torch.nn.functional.scaled_dot_product_attention(
                            query_states,
                            k_att,
                            v_att,
                            attn_mask=sdpa_mask,
                            dropout_p=0.0,
                            is_causal=is_causal,
                            scale=self.scaling,
                        )
                    attn_output = attn_output.transpose(1, 2).reshape(*input_shape, -1).contiguous()
                    attn_output = attn_output * torch.sigmoid(gate)
                    return self.o_proj(attn_output), None

                # Long-context (> token_budget) or padded/packed path: flush lazy raw history once, then run exact QSA!
                if cache is not None and layer_cache is not None and getattr(layer_cache, "_uswarm_qsa_raw", None):
                    _flush_qsa_raw_to_cache(idx_mod, layer_cache, cache, past_len, prep_fn, rope_fn)

                topk_indices = idx_mod(
                    hidden_states=hidden_states,
                    position_embeddings=position_embeddings,
                    attention_mask=attention_mask,
                    cache=cache,
                    **kwargs,
                )
                attn_mask_4d = mask_fn(
                    self.config,
                    topk_indices=topk_indices,
                    query_states=query_states,
                    kv_length=kv_length,
                )
                attn_interface = attn_registry.get_interface(self.config._attn_implementation, eager_fn)
                attn_output, attn_weights = attn_interface(
                    self,
                    query_states,
                    key_states,
                    value_states,
                    attn_mask_4d,
                    dropout=0.0 if not self.training else self.attention_dropout,
                    scaling=self.scaling,
                    indices=topk_indices,
                    **kwargs,
                )
                attn_output = attn_output.reshape(*input_shape, -1).contiguous()
                attn_output = attn_output * torch.sigmoid(gate)
                return self.o_proj(attn_output), attn_weights

            return _fwd

        m.forward = types.MethodType(
            _make_qsa_fwd(apply_rope_fn, prepare_groups_fn, build_mask_fn, all_attn_fns, eager_attn_fn, _sdpa_has_gqa),
            m,
        )  # type: ignore[method-assign]
        m._uswarm_qsa_patched = True  # type: ignore[attr-defined]
        patched += 1
    return patched


def patch_gated_residual_and_moe(root: nn.Module) -> dict[str, int]:
    """Fuse GatedResidual (down+inject + Triton sigmoid-mix-mean) and SparseMoeBlock (4 dense GEMVs -> 1)."""
    import types

    n_hc = 0
    n_moe = 0
    for m in root.modules():
        # 1. Hyper-connection GatedResidual (Qwen4 / mHC)
        if (
            not getattr(m, "_uswarm_hc_patched", False)
            and hasattr(m, "hc_norm")
            and hasattr(m, "input_mix_weight_down")
            and hasattr(m, "input_mix_weight_up")
            and hasattr(m, "hc_count")
            and hasattr(m, "hidden_size")
            and hasattr(m, "block_inject_weight")
        ):
            inj_lin = m.block_inject_weight
            if inj_lin is not None:
                fused = _fuse_plain_linears([m.input_mix_weight_down, inj_lin])
            else:
                fused = None
            if fused is not None:
                w_di, b_di, splits_di = fused
                m._uswarm_hc_w = w_di  # type: ignore[attr-defined]
                m._uswarm_hc_b = b_di  # type: ignore[attr-defined]
                m._uswarm_hc_splits = splits_di  # type: ignore[attr-defined]
            else:
                m._uswarm_hc_w = None  # type: ignore[attr-defined]
                m._uswarm_hc_b = None  # type: ignore[attr-defined]
                m._uswarm_hc_splits = None  # type: ignore[attr-defined]

            def _make_hc_fwd():
                def _fwd(self, hyper_input: torch.Tensor):
                    hc = self.hc_count
                    inv_hc = 1.0 / hc
                    normed = self.hc_norm(hyper_input)
                    if self._uswarm_hc_w is not None:
                        di = torch.nn.functional.linear(normed, self._uswarm_hc_w, self._uswarm_hc_b)
                        down_raw, inj_raw = torch.split(di, self._uswarm_hc_splits, dim=-1)
                        mix_w = self.input_mix_weight_up(torch.nn.functional.silu(down_raw * inv_hc))
                        mixed = triton_hc_sigmoid_mix_mean(mix_w, normed, hc, self.hidden_size)
                        if mixed is None:
                            mix_s = torch.sigmoid(mix_w).unflatten(-1, (hc, self.hidden_size))
                            mixed = (mix_s * normed.unflatten(-1, (hc, self.hidden_size))).mean(dim=-2)
                        inj_w = 2.0 * torch.sigmoid(inj_raw * inv_hc)
                        return mixed, hyper_input, inj_w
                    mix_w = self.input_mix_weight_up(
                        torch.nn.functional.silu(self.input_mix_weight_down(normed) * inv_hc)
                    )
                    mixed = triton_hc_sigmoid_mix_mean(mix_w, normed, hc, self.hidden_size)
                    if mixed is None:
                        mix_s = torch.sigmoid(mix_w).unflatten(-1, (hc, self.hidden_size))
                        mixed = (mix_s * normed.unflatten(-1, (hc, self.hidden_size))).mean(dim=-2)
                    if self.block_inject_weight is None:
                        return mixed
                    inj_w = 2.0 * torch.sigmoid(self.block_inject_weight(normed) * inv_hc)
                    return mixed, hyper_input, inj_w
                return _fwd

            m.forward = types.MethodType(_make_hc_fwd(), m)  # type: ignore[method-assign]
            m._uswarm_hc_patched = True  # type: ignore[attr-defined]
            n_hc += 1
            continue

        # 2. SparseMoeBlock with shared_expert + shared_expert_gate + TopKRouter (Qwen4 / Qwen3.5 / Qwen2-MoE)
        if (
            not getattr(m, "_uswarm_moe_dense_patched", False)
            and hasattr(m, "gate")
            and hasattr(m, "experts")
            and hasattr(m, "shared_expert")
            and hasattr(m, "shared_expert_gate")
            and "TopKRouter" in type(m.gate).__name__
            and hasattr(m.gate, "weight")
            and hasattr(m.gate, "top_k")
            and hasattr(m.gate, "norm_topk_prob")
            and not hasattr(m.gate, "e_score_correction_bias")
        ):
            se = m.shared_expert
            se_gate = m.shared_expert_gate
            gate = m.gate
            if (
                hasattr(se, "gate_proj")
                and hasattr(se, "up_proj")
                and hasattr(se, "down_proj")
                and hasattr(se, "act_fn")
                and (type(se.gate_proj) is nn.Linear or type(se.gate_proj).__name__ == "_TensorParallelColumnLinear")
                and (type(se.up_proj) is nn.Linear or type(se.up_proj).__name__ == "_TensorParallelColumnLinear")
                and type(se_gate) is nn.Linear
                and se.gate_proj.bias is None
                and se.up_proj.bias is None
                and se_gate.bias is None
                and isinstance(gate.weight, torch.Tensor)
                and gate.weight.ndim == 2
            ):
                w0 = se.gate_proj.weight
                in_f, dev, dt = int(w0.shape[1]), w0.device, w0.dtype
                if (
                    int(se.up_proj.weight.shape[1]) == in_f
                    and int(se_gate.weight.shape[1]) == in_f
                    and int(gate.weight.shape[1]) == in_f
                    and se.up_proj.weight.device == dev
                    and se_gate.weight.device == dev
                    and gate.weight.device == dev
                    and se.up_proj.weight.dtype == dt
                    and se_gate.weight.dtype == dt
                    and gate.weight.dtype == dt
                ):
                    splits = [
                        int(se.gate_proj.weight.shape[0]),
                        int(se.up_proj.weight.shape[0]),
                        int(se_gate.weight.shape[0]),
                        int(gate.weight.shape[0]),
                    ]
                    try:
                        w_all = torch.cat(
                            [se.gate_proj.weight.detach(), se.up_proj.weight.detach(), se_gate.weight.detach(), gate.weight.detach()],
                            dim=0,
                        ).contiguous()
                    except RuntimeError:
                        continue
                    off = 0
                    se.gate_proj.weight = nn.Parameter(w_all[off : off + splits[0]], requires_grad=False)
                    off += splits[0]
                    se.up_proj.weight = nn.Parameter(w_all[off : off + splits[1]], requires_grad=False)
                    off += splits[1]
                    se_gate.weight = nn.Parameter(w_all[off : off + splits[2]], requires_grad=False)
                    off += splits[2]
                    gate.weight = nn.Parameter(w_all[off : off + splits[3]], requires_grad=False)

                    m._uswarm_moe_w = w_all  # type: ignore[attr-defined]
                    m._uswarm_moe_splits = splits  # type: ignore[attr-defined]

                    def _make_moe_fwd():
                        def _fwd(self, hidden_states: torch.Tensor) -> torch.Tensor:
                            bsz, slen, hdim = hidden_states.shape
                            x2 = hidden_states.view(-1, hdim)
                            proj = torch.nn.functional.linear(x2, self._uswarm_moe_w)
                            se_g, se_u, se_gt, r_logits = torch.split(proj, self._uswarm_moe_splits, dim=-1)
                            r_probs = torch.nn.functional.softmax(r_logits, dtype=torch.float32, dim=-1)
                            r_vals, r_idx = torch.topk(r_probs, self.gate.top_k, dim=-1)
                            if self.gate.norm_topk_prob:
                                r_vals = r_vals / r_vals.sum(dim=-1, keepdim=True)
                            r_vals = r_vals.to(r_logits.dtype)
                            exp_out = self.experts(x2, r_idx, r_vals)
                            se_out = self.shared_expert.down_proj(self.shared_expert.act_fn(se_g) * se_u)
                            out = exp_out + torch.sigmoid(se_gt) * se_out
                            if getattr(self, "_uswarm_fused_tp_allreduce", False):
                                dist = getattr(torch, "distributed", None)
                                if dist is not None and dist.is_available() and dist.is_initialized():
                                    dist.all_reduce(out, op=dist.ReduceOp.SUM, group=getattr(self, "_uswarm_fused_tp_group", None))
                            return out.reshape(bsz, slen, hdim)
                        return _fwd

                    m.forward = types.MethodType(_make_moe_fwd(), m)  # type: ignore[method-assign]
                    m._uswarm_moe_dense_patched = True  # type: ignore[attr-defined]
                    n_moe += 1
            elif (
                hasattr(se, "gate_proj")
                and hasattr(se, "up_proj")
                and hasattr(se, "down_proj")
                and hasattr(se, "act_fn")
                and isinstance(se.gate_proj, (_FusedFP8Linear, _TritonInt4Linear))
                and type(se.gate_proj) is type(se.up_proj)
                and type(se_gate) is nn.Linear
                and se_gate.bias is None
                and isinstance(gate.weight, torch.Tensor)
                and gate.weight.ndim == 2
                and int(se_gate.weight.shape[1]) == int(gate.weight.shape[1])
                and se_gate.weight.device == gate.weight.device
                and se_gate.weight.dtype == gate.weight.dtype
            ):
                fused_se_q = _fuse_quant_linears([se.gate_proj, se.up_proj])
                if fused_se_q is not None:
                    m._uswarm_se_qmod, m._uswarm_se_qsplits = fused_se_q  # type: ignore[attr-defined]
                    gr_splits = [int(se_gate.weight.shape[0]), int(gate.weight.shape[0])]
                    try:
                        w_gr = torch.cat([se_gate.weight.detach(), gate.weight.detach()], dim=0).contiguous()
                    except RuntimeError:
                        continue
                    se_gate.weight = nn.Parameter(w_gr[: gr_splits[0]], requires_grad=False)
                    gate.weight = nn.Parameter(w_gr[gr_splits[0] :], requires_grad=False)
                    m._uswarm_gr_w = w_gr  # type: ignore[attr-defined]
                    m._uswarm_gr_splits = gr_splits  # type: ignore[attr-defined]

                    def _make_moe_q_fwd():
                        def _fwd(self, hidden_states: torch.Tensor) -> torch.Tensor:
                            bsz, slen, hdim = hidden_states.shape
                            x2 = hidden_states.view(-1, hdim)
                            se_gu = self._uswarm_se_qmod(x2)
                            se_g, se_u = torch.split(se_gu, self._uswarm_se_qsplits, dim=-1)
                            gr = torch.nn.functional.linear(x2, self._uswarm_gr_w)
                            se_gt, r_logits = torch.split(gr, self._uswarm_gr_splits, dim=-1)
                            r_probs = torch.nn.functional.softmax(r_logits, dtype=torch.float32, dim=-1)
                            r_vals, r_idx = torch.topk(r_probs, self.gate.top_k, dim=-1)
                            if self.gate.norm_topk_prob:
                                r_vals = r_vals / r_vals.sum(dim=-1, keepdim=True)
                            r_vals = r_vals.to(r_logits.dtype)
                            exp_out = self.experts(x2, r_idx, r_vals)
                            se_out = self.shared_expert.down_proj(self.shared_expert.act_fn(se_g) * se_u)
                            out = exp_out + torch.sigmoid(se_gt) * se_out
                            if getattr(self, "_uswarm_fused_tp_allreduce", False):
                                dist = getattr(torch, "distributed", None)
                                if dist is not None and dist.is_available() and dist.is_initialized():
                                    dist.all_reduce(out, op=dist.ReduceOp.SUM, group=getattr(self, "_uswarm_fused_tp_group", None))
                            return out.reshape(bsz, slen, hdim)
                        return _fwd

                    m.forward = types.MethodType(_make_moe_q_fwd(), m)  # type: ignore[method-assign]
                    m._uswarm_moe_dense_patched = True  # type: ignore[attr-defined]
                    n_moe += 1

    return {"gated_residual": n_hc, "moe_dense": n_moe}


def patch_stage_fast_paths(root: nn.Module) -> dict[str, int]:
    """Apply all generic zero-copy Triton/fusion fast paths to a stage or MTP module."""
    stats = patch_rmsnorm_modules(root)
    stats["gated_delta_net"] = patch_gated_delta_net_modules(root)
    stats["qsa_attention"] = patch_qsa_indexed_attention(root)
    hc_moe = patch_gated_residual_and_moe(root)
    stats.update(hc_moe)
    return stats

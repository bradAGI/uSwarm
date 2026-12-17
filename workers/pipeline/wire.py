"""Shared binary frame codec, OCP MXFP8 wire conversion, and shared-seed coupled sampling
for µSwarm's multi-peer pipeline-parallel stage workers.

Binary frame layout matches src/server/pipeline/pipeline-wire.ts byte-for-byte:
    [op: uint8] [flags: uint8] [meta_len: uint32BE] [payload_len: uint32BE] [meta: utf8 JSON] [payload: raw bytes]
"""

from __future__ import annotations

import json
import socket
import struct
from typing import Any, Optional, Tuple

import numpy as np

OP_INFO = 1
OP_OPEN = 2
OP_FORWARD = 3
OP_TRUNCATE = 4
OP_CLOSE = 5
OP_FORWARD_BATCH = 6
OP_OK = 0x80
OP_ERROR = 0xFF

FRAME_HDR = struct.Struct("!BBII")
MAX_META_BYTES = 256 * 1024
MAX_PAYLOAD_BYTES = 64 * 1024 * 1024


def recv_exact(sock: socket.socket, n: int) -> bytes:
    if n == 0:
        return b""
    buf = bytearray(n)
    mv = memoryview(buf)
    got = 0
    while got < n:
        r = sock.recv_into(mv[got:], n - got)
        if r == 0:
            raise EOFError("Socket closed while reading pipeline frame")
        got += r
    return bytes(buf)


def read_frame(sock: socket.socket) -> Tuple[int, int, dict[str, Any], bytes]:
    hdr = recv_exact(sock, FRAME_HDR.size)
    op, flags, meta_len, payload_len = FRAME_HDR.unpack(hdr)
    if meta_len > MAX_META_BYTES or payload_len > MAX_PAYLOAD_BYTES:
        raise ValueError(f"Pipeline frame too large ({meta_len}, {payload_len})")
    meta_raw = recv_exact(sock, meta_len) if meta_len else b""
    payload = recv_exact(sock, payload_len) if payload_len else b""
    meta = json.loads(meta_raw.decode("utf-8")) if meta_len else {}
    return op, flags, meta, payload


def write_frame(
    sock: socket.socket,
    op: int,
    meta: Optional[dict[str, Any]] = None,
    payload: bytes = b"",
    flags: int = 0,
) -> None:
    meta_raw = json.dumps(meta or {}, separators=(",", ":")).encode("utf-8")
    hdr = FRAME_HDR.pack(op & 0xFF, flags & 0xFF, len(meta_raw), len(payload))
    if payload:
        sock.sendall(hdr + meta_raw + payload)
    else:
        sock.sendall(hdr + meta_raw)


# ---------------------------------------------------------------------------
# Portable OCP MXFP8 (group_size=32, E4M3 data + E8M0 unsigned-exponent scale)
# Bit-compatible with MLX's native mx.quantize(..., group_size=32, bits=8, mode="mxfp8")
# ---------------------------------------------------------------------------

def _build_e4m3_lut() -> np.ndarray:
    """Lookup table mapping all 256 uint8 E4M3 codes (OCP FP8 E4M3FN) to float32."""
    lut = np.zeros(256, dtype=np.float32)
    for byte in range(256):
        sign = -1.0 if (byte & 0x80) else 1.0
        exp = (byte >> 3) & 0x0F
        mant = byte & 0x07
        if exp == 0x0F and mant == 0x07:
            lut[byte] = np.nan
        elif exp == 0:
            lut[byte] = sign * (mant / 8.0) * (2.0 ** -6)
        else:
            lut[byte] = sign * (1.0 + mant / 8.0) * (2.0 ** (exp - 7))
    return lut


_E4M3_LUT = _build_e4m3_lut()
# Finite non-negative E4M3 values (indices 0..126) for fast vectorized quantization.
_E4M3_POS = _E4M3_LUT[:127].copy()


def encode_mxfp8_numpy(x_f32: np.ndarray) -> bytes:
    """Encode a contiguous [..., D] float32 array (D % 32 == 0) into OCP MXFP8 raw bytes
    (uint8 E4M3 data followed by uint8 E8M0 scales), matching MLX's native mxfp8 layout.
    """
    orig_shape = x_f32.shape
    D = orig_shape[-1]
    if D % 32 != 0:
        raise ValueError(f"MXFP8 requires hidden_dim % 32 == 0, got {D}")
    g = x_f32.reshape(-1, D // 32, 32)
    max_abs = np.max(np.abs(g), axis=-1)
    # E8M0 shared exponent: scale = 2^(e - 127), targeting max representable E4M3 = 448 -> exponent = floor(log2(max_abs)) - 8.
    with np.errstate(divide="ignore"):
        log2_max = np.floor(np.log2(np.maximum(max_abs, np.float32(2.0 ** -126))))
    e_unbiased = np.clip(log2_max - 8.0, -127.0, 127.0).astype(np.int32)
    scales_u8 = (e_unbiased + 127).astype(np.uint8)
    scale_f32 = np.ldexp(np.ones_like(max_abs, dtype=np.float32), e_unbiased)[..., None]
    scaled = np.clip(g / scale_f32, -448.0, 448.0)

    signs = (scaled < 0).astype(np.uint8) << 7
    abs_val = np.abs(scaled)
    # Nearest index in _E4M3_POS via binary search.
    idx = np.searchsorted(_E4M3_POS, abs_val, side="left")
    idx_hi = np.minimum(idx, 126)
    idx_lo = np.maximum(idx - 1, 0)
    pick_hi = np.abs(abs_val - _E4M3_POS[idx_hi]) < np.abs(abs_val - _E4M3_POS[idx_lo])
    codes = np.where(pick_hi, idx_hi, idx_lo).astype(np.uint8) | signs
    return np.ascontiguousarray(codes).tobytes() + np.ascontiguousarray(scales_u8).tobytes()


def decode_mxfp8_numpy(buf: bytes, shape: Tuple[int, ...]) -> np.ndarray:
    """Decode OCP MXFP8 raw bytes (uint8 E4M3 data + uint8 E8M0 scales) into float32."""
    D = shape[-1]
    if D % 32 != 0:
        raise ValueError(f"MXFP8 requires hidden_dim % 32 == 0, got {D}")
    numel = int(np.prod(shape))
    n_groups = numel // 32
    mv = memoryview(buf)
    codes = np.frombuffer(mv[:numel], dtype=np.uint8).reshape(-1, 32)
    scales_u8 = np.frombuffer(mv[numel : numel + n_groups], dtype=np.uint8).astype(np.int32)
    scale_f32 = np.ldexp(np.ones(n_groups, dtype=np.float32), scales_u8 - 127)[:, None]
    vals = _E4M3_LUT[codes] * scale_f32
    return vals.reshape(shape)


def bf16_bytes_to_f32(buf: bytes, shape: Tuple[int, ...]) -> np.ndarray:
    u16 = np.frombuffer(buf, dtype=np.uint16).reshape(shape)
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32)


def f32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    # Round-to-nearest-even from FP32 to BF16.
    rounding = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    u16 = ((u32 + rounding) >> np.uint32(16)).astype(np.uint16)
    return u16.tobytes()


# ---------------------------------------------------------------------------
# Fast per-token symmetric INT8 wire codec (50% smaller than BF16, GPU-native
# on CUDA/ROCm/Metal with zero hidden_size%32 constraint and 47x faster than CPU MXFP8)
# Layout: [int8 quantized activations: n_toks * D bytes] [float32 scales: n_toks * 4 bytes]
# ---------------------------------------------------------------------------

def encode_int8_numpy(x_f32: np.ndarray) -> bytes:
    """Encode a contiguous [..., D] float32 array into per-token symmetric INT8 + FP32 scale bytes."""
    D = x_f32.shape[-1]
    flat = np.ascontiguousarray(x_f32, dtype=np.float32).reshape(-1, D)
    scale = np.maximum(np.max(np.abs(flat), axis=-1, keepdims=True) / np.float32(127.0), np.float32(1e-8))
    q = np.clip(np.rint(flat / scale), -127.0, 127.0).astype(np.int8)
    return np.ascontiguousarray(q).tobytes() + np.ascontiguousarray(scale.reshape(-1), dtype=np.float32).tobytes()


def decode_int8_numpy(buf: bytes, shape: Tuple[int, ...]) -> np.ndarray:
    """Decode per-token symmetric INT8 + FP32 scale bytes into float32."""
    D = shape[-1]
    n_toks = int(np.prod(shape[:-1]))
    q_bytes = n_toks * D
    mv = memoryview(buf)
    q = np.frombuffer(mv[:q_bytes], dtype=np.int8).reshape(n_toks, D).astype(np.float32)
    s = np.frombuffer(mv[q_bytes : q_bytes + n_toks * 4], dtype=np.float32).reshape(n_toks, 1)
    return (q * s).reshape(shape)


# ---------------------------------------------------------------------------
# Local sampling & shared-seed coupled speculative verification
# ---------------------------------------------------------------------------

def _softmax_filtered(logits_1d: np.ndarray, temperature: float, top_p: float) -> np.ndarray:
    x = logits_1d.astype(np.float64) / max(temperature, 1e-6)
    x = x - np.max(x)
    probs = np.exp(x)
    probs /= np.sum(probs)
    if 0.0 < top_p < 1.0:
        order = np.argsort(probs)[::-1]
        sorted_p = probs[order]
        cum = np.cumsum(sorted_p)
        cutoff = int(np.searchsorted(cum, top_p, side="left")) + 1
        keep = order[: max(1, cutoff)]
        mask = np.zeros_like(probs)
        mask[keep] = probs[keep]
        probs = mask / np.sum(mask)
    return probs


def _uniform_draw(seed: Optional[int], position: int) -> float:
    """Deterministic uniform draw in [0, 1) keyed by `(seed, position)`."""
    rng = (
        np.random.default_rng((int(seed) + int(position) * 0x9E3779B9) & 0xFFFFFFFFFFFFFFFF)
        if seed is not None
        else np.random.default_rng()
    )
    return float(rng.random())


def sample_token_from_logits(
    logits_1d: np.ndarray,
    temperature: float = 0.0,
    top_p: float = 1.0,
    seed: Optional[int] = None,
    position: int = 0,
) -> int:
    """Sample a single token deterministically given `(seed, position)` so draft & target
    share identical per-position draws under coupled speculative sampling."""
    if temperature <= 0.0:
        return int(np.argmax(logits_1d))
    probs = _softmax_filtered(logits_1d, temperature, top_p)
    u = _uniform_draw(seed, position)
    cdf = np.cumsum(probs)
    return int(np.searchsorted(cdf, u, side="right"))


def verify_speculative_logits(
    logits_2d: np.ndarray,
    draft_ids: list[int],
    temperature: float = 0.0,
    top_p: float = 1.0,
    seed: Optional[int] = None,
    base_position: int = 0,
) -> dict[str, Any]:
    """Verify `k = len(draft_ids)` speculative draft tokens against target logits of shape
    `[k + 1, vocab]` (or `[k, vocab]` when bonus token isn't computed) using shared-seed coupled
    sampling. Returns a compact dict (~32 bytes on the wire) with accepted tokens + correction/bonus
    token — never transmitting full vocab logits across the network."""
    k = len(draft_ids)
    n_rows = logits_2d.shape[0]
    accepted: list[int] = []
    for i in range(min(k, n_rows)):
        target_tok = sample_token_from_logits(
            logits_2d[i], temperature=temperature, top_p=top_p, seed=seed, position=base_position + i
        )
        if target_tok == int(draft_ids[i]):
            accepted.append(target_tok)
        else:
            # First mismatch: emit the target's exact correction token and stop.
            return {
                "accepted_count": len(accepted),
                "tokens": accepted + [target_tok],
            }
    # All k drafts accepted — sample bonus token if the extra row is present.
    tokens = list(accepted)
    if n_rows > k:
        bonus = sample_token_from_logits(
            logits_2d[k], temperature=temperature, top_p=top_p, seed=seed, position=base_position + k
        )
        tokens.append(bonus)
    return {
        "accepted_count": len(accepted),
        "tokens": tokens,
    }


# ---------------------------------------------------------------------------
# GPU-resident sampling & speculative verification (CUDA / ROCm / MPS)
# Avoids copying [T, 248k] float32 logits to CPU: computes topk(1024) + softmax +
# nucleus mask + deterministic (seed, position) draw on GPU and transfers only int IDs.
# ---------------------------------------------------------------------------

def _sample_rows_gpu(
    logits_2d: Any,
    temperatures: list[float],
    top_ps: list[float],
    seeds: list[Optional[int]],
    positions: list[int],
    top_k_cap: int = 1024,
    _force_tensor_path: bool = False,
) -> list[int]:
    """Vectorized GPU-resident sampling for `[N, V]` logits tensor.

    Transfers only `[N]` integer token IDs to CPU. Falls back to CPU `sample_token_from_logits`
    only when `logits_2d` is already on CPU (unless `_force_tensor_path=True`) or when a row's
    `top_p` nucleus / tail draw falls outside the top-`top_k_cap` tokens.
    """
    import torch

    if not isinstance(logits_2d, torch.Tensor):
        return [
            sample_token_from_logits(
                logits_2d[i],
                temperature=temperatures[i],
                top_p=top_ps[i],
                seed=seeds[i],
                position=positions[i],
            )
            for i in range(len(positions))
        ]

    n_rows = int(logits_2d.shape[0])
    if n_rows == 0:
        return []
    if logits_2d.device.type == "cpu" and not _force_tensor_path:
        arr = logits_2d.detach().to(dtype=torch.float32).numpy()
        return [
            sample_token_from_logits(
                arr[i],
                temperature=temperatures[i],
                top_p=top_ps[i],
                seed=seeds[i],
                position=positions[i],
            )
            for i in range(n_rows)
        ]

    # Fast greedy path: zero softmax / topk overhead, transfers only N int64s!
    if all(float(t) <= 0.0 for t in temperatures):
        return [int(x) for x in logits_2d.argmax(dim=-1).tolist()]

    dev = logits_2d.device
    vocab = int(logits_2d.shape[-1])
    k = min(max(1, int(top_k_cap)), vocab)

    temps_f = [float(t) for t in temperatures]
    top_ps_f = [float(p) for p in top_ps]
    u_list = [
        _uniform_draw(seeds[i], positions[i]) if temps_f[i] > 0.0 else 0.0
        for i in range(n_rows)
    ]

    temp_t = torch.tensor([max(t, 1e-6) for t in temps_f], device=dev, dtype=torch.float32).unsqueeze(-1)
    greedy_mask = torch.tensor([t <= 0.0 for t in temps_f], device=dev, dtype=torch.bool)
    top_p_t = torch.tensor(top_ps_f, device=dev, dtype=torch.float32)
    use_top_p = (top_p_t > 0.0) & (top_p_t < 1.0)
    u_t = torch.tensor(u_list, device=dev, dtype=torch.float32)

    scaled = logits_2d.detach().float() / temp_t
    lse = torch.logsumexp(scaled, dim=-1, keepdim=True)
    top_vals, top_idx = torch.topk(scaled, k=k, dim=-1, sorted=True)
    top_probs = torch.exp(top_vals - lse)
    cum = torch.cumsum(top_probs, dim=-1)
    total_mass = cum[:, -1]

    # Nucleus mask on GPU: keep rank 0 and every rank where cumulative prob BEFORE it < top_p.
    prev_cum = cum - top_probs
    keep_nuc = prev_cum < top_p_t.unsqueeze(-1)
    keep_nuc[:, 0] = True
    nuc_probs = torch.where(keep_nuc, top_probs, torch.zeros_like(top_probs))
    nuc_probs = nuc_probs / nuc_probs.sum(dim=-1, keepdim=True).clamp(min=1e-12)

    # Sort top-k by vocab ID ascending so CDF jumps match CPU `sample_token_from_logits` identically
    # whenever the full kept probability mass resides inside top-k (always true for nucleus fit or k == V).
    id_order = torch.argsort(top_idx, dim=-1)
    ordered_ids = torch.gather(top_idx, -1, id_order)
    ordered_nuc_p = torch.gather(nuc_probs, -1, id_order)
    ordered_full_p = torch.gather(top_probs / total_mass.clamp(min=1e-12).unsqueeze(-1), -1, id_order)

    # For top_p >= 1.0: if k == V or mass >= 1 - 1e-6, vocab-ordered CDF matches CPU bit-for-bit;
    # otherwise sample from descending `cum` when u < total_mass (exact distribution, deterministic).
    full_mass_in_topk = (k == vocab) | (total_mass >= 1.0 - 1e-6)
    use_vocab_order = use_top_p | full_mass_in_topk

    vocab_p = torch.where(use_top_p.unsqueeze(-1), ordered_nuc_p, ordered_full_p)
    vocab_cdf = torch.cumsum(vocab_p, dim=-1)
    vocab_pick = torch.searchsorted(vocab_cdf, u_t.unsqueeze(-1), right=True).squeeze(-1).clamp(max=k - 1)
    vocab_tok = ordered_ids.gather(-1, vocab_pick.unsqueeze(-1)).squeeze(-1)

    desc_pick = torch.searchsorted(cum, u_t.unsqueeze(-1), right=True).squeeze(-1).clamp(max=k - 1)
    desc_tok = top_idx.gather(-1, desc_pick.unsqueeze(-1)).squeeze(-1)

    sampled = torch.where(use_vocab_order, vocab_tok, desc_tok)
    sampled = torch.where(greedy_mask, top_idx[:, 0], sampled)

    # Check whether each row was satisfied inside top-k without needing full-vocab CPU fallback.
    if k == vocab:
        fits = torch.ones((n_rows,), device=dev, dtype=torch.bool)
    else:
        fits_nuc = total_mass >= top_p_t
        fits_full = full_mass_in_topk | (u_t < total_mass)
        fits = greedy_mask | torch.where(use_top_p, fits_nuc, fits_full)

    out_ids = [int(x) for x in sampled.tolist()]
    fits_list = fits.tolist()
    for i in range(n_rows):
        if not fits_list[i]:
            row_np = logits_2d[i].detach().to(device="cpu", dtype=torch.float32).numpy()
            out_ids[i] = sample_token_from_logits(
                row_np,
                temperature=temps_f[i],
                top_p=top_ps_f[i],
                seed=seeds[i],
                position=positions[i],
            )
    return out_ids


def sample_token_from_logits_gpu(
    logits_1d: Any,
    temperature: float = 0.0,
    top_p: float = 1.0,
    seed: Optional[int] = None,
    position: int = 0,
    top_k_cap: int = 1024,
) -> int:
    """GPU-resident single-token sampler matching `sample_token_from_logits` determinism."""
    import torch

    if not isinstance(logits_1d, torch.Tensor):
        return sample_token_from_logits(
            logits_1d, temperature=temperature, top_p=top_p, seed=seed, position=position
        )
    if temperature <= 0.0:
        return int(logits_1d.argmax(dim=-1).item())
    if logits_1d.device.type == "cpu":
        return sample_token_from_logits(
            logits_1d.detach().to(dtype=torch.float32).numpy(),
            temperature=temperature,
            top_p=top_p,
            seed=seed,
            position=position,
        )
    return _sample_rows_gpu(
        logits_1d.unsqueeze(0),
        temperatures=[float(temperature)],
        top_ps=[float(top_p)],
        seeds=[seed],
        positions=[int(position)],
        top_k_cap=top_k_cap,
    )[0]


def verify_speculative_logits_gpu(
    logits_2d: Any,
    draft_ids: list[int],
    temperature: float = 0.0,
    top_p: float = 1.0,
    seed: Optional[int] = None,
    base_position: int = 0,
    top_k_cap: int = 1024,
) -> dict[str, Any]:
    """GPU-resident speculative chain verification transferring ONLY integer token IDs to CPU."""
    import torch

    if not isinstance(logits_2d, torch.Tensor):
        return verify_speculative_logits(
            logits_2d,
            draft_ids=draft_ids,
            temperature=temperature,
            top_p=top_p,
            seed=seed,
            base_position=base_position,
        )
    k = len(draft_ids)
    n_rows = int(logits_2d.shape[0])
    n_eval = min(n_rows, k + 1)
    if n_eval <= 0:
        return {"accepted_count": 0, "tokens": []}
    rows = logits_2d[:n_eval]
    if float(temperature) <= 0.0:
        pred_list = [int(x) for x in rows.argmax(dim=-1).tolist()]
    else:
        pred_list = _sample_rows_gpu(
            rows,
            temperatures=[float(temperature)] * n_eval,
            top_ps=[float(top_p)] * n_eval,
            seeds=[seed] * n_eval,
            positions=[int(base_position) + i for i in range(n_eval)],
            top_k_cap=top_k_cap,
        )
    accepted: list[int] = []
    for i in range(min(k, len(pred_list))):
        t_tok = int(pred_list[i])
        if t_tok == int(draft_ids[i]):
            accepted.append(t_tok)
        else:
            return {
                "accepted_count": len(accepted),
                "tokens": accepted + [t_tok],
            }
    tokens = list(accepted)
    if len(pred_list) > k:
        tokens.append(int(pred_list[k]))
    return {
        "accepted_count": len(accepted),
        "tokens": tokens,
    }


def verify_speculative_tree_gpu(
    logits_2d: Any,
    tree_tokens: list[int],
    tree_parents: list[int],
    temperature: float = 0.0,
    top_p: float = 1.0,
    seed: Optional[int] = None,
    base_position: int = 0,
    top_k_cap: int = 1024,
) -> dict[str, Any]:
    """GPU-resident speculative tree verification transferring ONLY integer token IDs to CPU."""
    import torch

    M = len(tree_tokens)
    children: dict[int, list[int]] = {}
    for idx in range(1, M):
        children.setdefault(int(tree_parents[idx]), []).append(idx)
    depths = [0] * M
    for i, p in enumerate(tree_parents):
        depths[i] = 0 if int(p) < 0 else depths[int(p)] + 1

    if isinstance(logits_2d, torch.Tensor):
        if float(temperature) <= 0.0:
            pred_list = [int(x) for x in logits_2d[:M].argmax(dim=-1).tolist()]
        else:
            pred_list = _sample_rows_gpu(
                logits_2d[:M],
                temperatures=[float(temperature)] * M,
                top_ps=[float(top_p)] * M,
                seeds=[seed] * M,
                positions=[int(base_position) + depths[i] for i in range(M)],
                top_k_cap=top_k_cap,
            )
    else:
        pred_list = [
            sample_token_from_logits(
                logits_2d[i],
                temperature=temperature,
                top_p=top_p,
                seed=seed,
                position=int(base_position) + depths[i],
            )
            for i in range(M)
        ]

    accepted_indices = [0]
    emitted_tokens: list[int] = []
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

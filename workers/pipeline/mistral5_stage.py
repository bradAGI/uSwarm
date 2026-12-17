"""Portable PyTorch Pipeline-Parallel Stage Backend for Mistral 5 (NemoChonk Nano & Flash).

Supports:
  - AMD ROCm (e.g. Radeon AI PRO R9700 gfx1201)
  - NVIDIA CUDA (Ampere RTX 3090 sm_86, Ada 4090, Hopper H100, Blackwell 5090/B200)
  - Apple Silicon MPS & CPU

Key properties for multi-peer GPU Pool deployment (including Flash 422B across mixed GPUs):
  - Keeps 512 routed MoE experts packed in 4-bit OCP MXFP4 (uint8 E2M1 + uint8 E8M0 scales)
    and dequantizes ONLY the 10 active experts per token (~1.95% of weights) on the fly.
  - Supports multi-GPU local splitting (e.g. 2x R9700) AND automatic pinned CPU RAM offload
    for excess MXFP4 routed experts when a stage's blocks exceed available VRAM.
  - Passes `[B, T, 3 * D]` wide-residual streams seamlessly across µSwarm's QUIC/TLS wire
    (supporting bf16, int8, and mxfp8 wire compression).
  - Loads either a local Range-sliced `stage-{start}-{end}.safetensors` bundle or full
    `consolidated-*.safetensors` shards (reading only tensors belonging to `[start, end)`).
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
import json
import math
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
        # Map per-sublayer DSA sharing mode to per-block mode.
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

        # Build vocab bytes table (id = rank + num_special).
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
            # Build byte-level merge table for pure-Python BPE fallback.
            self._merge_ranks = mergeable_ranks

    def convert_tokens_to_ids(self, token: str) -> int:
        return self.special_by_str.get(token, self.unk_token_id)

    def _encode_bpe(self, text: str) -> list[int]:
        if not text:
            return []
        if self._tiktoken_enc is not None:
            return [r + self.num_special for r in self._tiktoken_enc.encode(text, disallowed_special=())]
        # Pure-Python byte-pair fallback (works with zero external deps).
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
    orig = x.dtype
    xf = x.float()
    var = xf.pow(2).mean(dim=-1, keepdim=True)
    y = xf * torch.rsqrt(var + eps)
    return (y * weight.float()).to(orig)


def _rms_norm_gated_mamba2(
    x: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    group_size: int,
    eps: float,
) -> torch.Tensor:
    """Matches vLLM `RMSNormGated(group_size=head_v_dim, norm_before_gate=False, activation='silu')`."""
    orig = x.dtype
    gated = x.float() * F.silu(gate.float())
    grouped = gated.unflatten(-1, (-1, group_size))
    var = grouped.pow(2).mean(dim=-1, keepdim=True)
    normed = (grouped * torch.rsqrt(var + eps)).flatten(-2)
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


def _dequant_mxfp4_2d(
    w_u8: torch.Tensor,
    s_u8: torch.Tensor,
    lut: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Dequantize one MXFP4 weight matrix `w_u8: [N, K//2]` + E8M0 `s_u8: [N, K//32]` -> `[N, K]`."""
    n, k_half = w_u8.shape
    # Unpack low nibble (even index) and high nibble (odd index).
    lo = (w_u8 & 0x0F).to(torch.int64)
    hi = ((w_u8 >> 4) & 0x0F).to(torch.int64)
    unpacked = torch.stack((lut[lo], lut[hi]), dim=-1).reshape(n, k_half * 2)
    # E8M0 unsigned exponent: value = 2^(e - 127) (exact bit-shift into FP32 exponent field).
    scales = (s_u8.to(torch.int32) << 23).view(torch.float32)
    deq = unpacked.view(n, s_u8.shape[1], 32) * scales.unsqueeze(-1)
    return deq.reshape(n, k_half * 2).to(out_dtype)


class WideResidualReadout(nn.Module):
    def __init__(self, num_residuals: int) -> None:
        super().__init__()
        self.num_residuals = num_residuals
        self.read_logit = nn.Parameter(torch.zeros(num_residuals, dtype=torch.float32), requires_grad=False)

    def read(self, streams: torch.Tensor) -> torch.Tensor:
        # streams: [..., num_residuals * D]
        r = streams.unflatten(-1, (self.num_residuals, -1))
        factors = torch.sigmoid(self.read_logit.float()).to(r.dtype)
        return torch.matmul(factors, r)


class WideResidualConnection(WideResidualReadout):
    def __init__(self, num_residuals: int, max_forget: float) -> None:
        super().__init__(num_residuals)
        self.max_forget = max_forget
        self.write_logit = nn.Parameter(torch.zeros(num_residuals, dtype=torch.float32), requires_grad=False)
        self.retention_logit = nn.Parameter(torch.zeros(num_residuals, dtype=torch.float32), requires_grad=False)

    def write(self, streams: torch.Tensor, update: torch.Tensor) -> torch.Tensor:
        r = streams.unflatten(-1, (self.num_residuals, -1))
        shape = (1,) * (r.ndim - 2) + (self.num_residuals, 1)
        w = (2.0 * torch.sigmoid(self.write_logit.float())).to(r.dtype).view(shape)
        ret = (1.0 - self.max_forget * torch.sigmoid(-self.retention_logit.float())).to(r.dtype).view(shape)
        return torch.addcmul(r * ret, update.to(r.dtype).unsqueeze(-2), w).flatten(-2)


# ---------------------------------------------------------------------------
# Mixers: GDP (Gated Delta Product) & Sparse MQA (DSA)
# ---------------------------------------------------------------------------

class Mistral5GDPAttention(nn.Module):
    def __init__(self, cfg: Mistral5Config) -> None:
        super().__init__()
        self.dim = cfg.dim
        self.n_qk_heads = cfg.gdp_qk_heads
        self.n_v_heads = cfg.gdp_v_heads
        self.qk_dim = cfg.gdp_qk_head_dim
        self.v_dim = cfg.gdp_v_head_dim
        self.conv_k = cfg.gdp_conv_kernel
        self.num_h = cfg.gdp_num_householder
        self.decay_lb = cfg.gdp_decay_lower_bound
        self.eps = cfg.norm_eps

        self.q_total = self.n_qk_heads * self.qk_dim
        self.k_total = self.n_qk_heads * self.num_h * self.qk_dim
        self.v_total = self.n_v_heads * self.num_h * self.v_dim
        self.out_dim = self.n_v_heads * self.v_dim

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

    def _conv1d_step(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        state: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Causal depthwise conv1d + SiLU on `[B, T, C]` with rolling `state: [B, C, K-1]`."""
        B, T, C = x.shape
        K = self.conv_k
        x_ct = x.transpose(1, 2)  # [B, C, T]
        full = torch.cat([state, x_ct], dim=-1)  # [B, C, K-1+T]
        new_state = full[:, :, -(K - 1) :].contiguous()
        y = F.conv1d(full, weight.unsqueeze(1), groups=C)  # [B, C, T]
        return F.silu(y.transpose(1, 2)), new_state

    def forward(self, x: torch.Tensor, state_slot: dict[str, Any], past_len: int = 0) -> torch.Tensor:
        """x: `[B, T, D]`. Updates `state_slot` in-place with conv & FP32 recurrent states.
        When `1 < T <= 16` (speculative verification window), saves exact per-token state
        checkpoints so `truncate(sid, accepted_len)` rolls GDP recurrent state back cleanly.
        """
        B, T, _ = x.shape
        dev = x.device
        dtype = x.dtype

        q = F.linear(x, self.wq)
        k = F.linear(x, self.wk)
        v = F.linear(x, self.wv)
        gate = F.linear(x, self.wo_gate)

        # Lazy state allocation per session.
        if "conv_q" not in state_slot:
            state_slot["conv_q"] = torch.zeros(B, self.q_total, self.conv_k - 1, device=dev, dtype=dtype)
            state_slot["conv_k"] = torch.zeros(B, self.k_total, self.conv_k - 1, device=dev, dtype=dtype)
            state_slot["conv_v"] = torch.zeros(B, self.v_total, self.conv_k - 1, device=dev, dtype=dtype)
            state_slot["ssm"] = torch.zeros(B, self.n_v_heads, self.v_dim, self.qk_dim, device=dev, dtype=torch.float32)

        save_ckpts = (1 < T <= 16)
        prev_cq = state_slot["conv_q"]
        prev_ck = state_slot["conv_k"]
        prev_cv = state_slot["conv_v"]
        full_q = torch.cat([prev_cq, q.transpose(1, 2)], dim=-1) if save_ckpts else None
        full_k = torch.cat([prev_ck, k.transpose(1, 2)], dim=-1) if save_ckpts else None
        full_v = torch.cat([prev_cv, v.transpose(1, 2)], dim=-1) if save_ckpts else None

        q, state_slot["conv_q"] = self._conv1d_step(q, self.q_conv1d, prev_cq)
        k, state_slot["conv_k"] = self._conv1d_step(k, self.k_conv1d, prev_ck)
        v, state_slot["conv_v"] = self._conv1d_step(v, self.v_conv1d, prev_cv)

        # Decay & beta logits (float32).
        decay_raw = F.linear(x, self.w_decay).float()  # [B, T, H_v]
        beta_raw = F.linear(x, self.w_beta).float()    # [B, T, H_v * num_h]
        sp = F.softplus(decay_raw + self.dt_bias.float())
        log_g = -torch.exp(self.A_log.float()) * sp
        if self.decay_lb is not None:
            log_g = torch.clamp(log_g, min=self.decay_lb)
        g_exp = torch.exp(log_g)  # [B, T, H_v]
        beta = torch.sigmoid(beta_raw).view(B, T, self.n_v_heads, self.num_h)

        # Reshape & L2-normalize Q, K (matching FLA `use_qk_l2norm_in_kernel=True`, scale = qk_dim^-0.5).
        q_h = q.float().view(B, T, self.n_qk_heads, self.qk_dim)
        k_h = k.float().view(B, T, self.n_qk_heads, self.num_h, self.qk_dim)
        v_h = v.float().view(B, T, self.n_v_heads, self.num_h, self.v_dim)

        q_h = F.normalize(q_h, p=2, dim=-1, eps=1e-6) * (self.qk_dim ** -0.5)
        k_h = F.normalize(k_h, p=2, dim=-1, eps=1e-6)

        if self.n_qk_heads != self.n_v_heads:
            rep = self.n_v_heads // self.n_qk_heads
            q_h = q_h.repeat_interleave(rep, dim=2)
            k_h = k_h.repeat_interleave(rep, dim=2)

        S = state_slot["ssm"]  # [B, H_v, V, K] float32
        outs = torch.empty(B, T, self.n_v_heads, self.v_dim, device=dev, dtype=torch.float32)
        ckpts: Optional[dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]] = {} if save_ckpts else None
        K_prev = self.conv_k - 1

        # Exact recurrent Gated Delta Product (num_householder rank-1 updates per token).
        for t in range(T):
            S = S * g_exp[:, t, :, None, None]
            for h in range(self.num_h):
                kt = k_h[:, t, :, h, :]  # [B, H, K]
                vt = v_h[:, t, :, h, :]  # [B, H, V]
                bt = beta[:, t, :, h]    # [B, H]
                pred = torch.einsum("bhvk,bhk->bhv", S, kt)
                delta = (vt - pred) * bt.unsqueeze(-1)
                S = S + torch.einsum("bhv,bhk->bhvk", delta, kt)
            outs[:, t] = torch.einsum("bhvk,bhk->bhv", S, q_h[:, t])
            if ckpts is not None and t < T - 1:
                assert full_q is not None and full_k is not None and full_v is not None
                end_col = K_prev + t + 1
                ckpts[past_len + t + 1] = (
                    full_q[:, :, end_col - K_prev : end_col].clone(),
                    full_k[:, :, end_col - K_prev : end_col].clone(),
                    full_v[:, :, end_col - K_prev : end_col].clone(),
                    S.clone(),
                )

        state_slot["ssm"] = S
        if ckpts is not None:
            state_slot["ckpts"] = ckpts
        else:
            state_slot.pop("ckpts", None)
        out_flat = outs.to(dtype).reshape(B, T, self.out_dim)
        normed = _rms_norm_gated_mamba2(out_flat, gate, self.o_norm, self.v_dim, self.eps)
        return F.linear(normed, self.wo)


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

    def score_and_select(
        self,
        x: torch.Tensor,
        state_slot: dict[str, Any],
        past_len: int,
    ) -> Optional[torch.Tensor]:
        """Updates indexer K-cache and returns top-k indices `[B, T, topk]` when total_len > topk, else None."""
        B, T, D = x.shape
        q_in = F.layer_norm(x.float(), (D,), self.q_input_norm_w.float(), self.q_input_norm_b.float(), self.eps).to(x.dtype)
        q = F.linear(q_in, self.wq_b).view(B, T, self.n_heads, self.head_dim).float()
        k_raw = F.linear(x, self.wk)
        k = F.layer_norm(k_raw.float(), (self.head_dim,), self.k_norm_w.float(), self.k_norm_b.float(), self.eps).to(x.dtype)
        w = F.linear(x, self.weights_proj).float() * self.weights_scale  # [B, T, H_idx]

        prev_k = state_slot.get("idx_k")
        k_all = k if prev_k is None else torch.cat([prev_k, k], dim=1)
        state_slot["idx_k"] = k_all
        total_len = k_all.shape[1]
        if total_len <= self.topk:
            return None

        # Lightning indexer score: sum_h w_{t,h} * ReLU(q_{t,h} . k_j) with causal mask.
        # Compute in chunks of queries if T is large to bound memory.
        k_f = k_all.float()  # [B, S, H_d]
        out_indices = torch.empty(B, T, self.topk, device=x.device, dtype=torch.long)
        chunk = 64
        for start in range(0, T, chunk):
            end = min(T, start + chunk)
            qc = q[:, start:end]  # [B, C, H, D]
            wc = w[:, start:end]  # [B, C, H]
            dots = torch.einsum("bchd,bsd->bchs", qc, k_f)
            scores = torch.einsum("bch,bchs->bcs", wc, F.relu(dots))
            q_pos = torch.arange(past_len + start, past_len + end, device=x.device)
            k_pos = torch.arange(total_len, device=x.device)
            causal = k_pos[None, :] <= q_pos[:, None]
            scores = scores.masked_fill(~causal[None, :, :], float("-inf"))
            _, topk_idx = torch.topk(scores, k=self.topk, dim=-1)
            out_indices[:, start:end] = topk_idx
        return out_indices


class Mistral5SparseMQA(nn.Module):
    """Mistral 5 NoPE Multi-Query Attention (`n_kv_heads=1`) + optional DSA sparse topk=2048."""

    def __init__(self, cfg: Mistral5Config, has_indexer: bool) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.scale = self.head_dim ** -0.5
        self.indexer = Mistral5Indexer(cfg) if has_indexer else None

        self.wq: Optional[torch.Tensor] = None
        self.wk: Optional[torch.Tensor] = None
        self.wv: Optional[torch.Tensor] = None
        self.wo: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor, state_slot: dict[str, Any]) -> torch.Tensor:
        B, T, _ = x.shape
        q = F.linear(x, self.wq).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)  # [B, H, T, D]
        k = F.linear(x, self.wk).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = F.linear(x, self.wv).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        prev_k = state_slot.get("k")
        past_len = 0 if prev_k is None else prev_k.shape[2]
        k_all = k if prev_k is None else torch.cat([prev_k, k], dim=2)
        v_all = v if prev_k is None else torch.cat([state_slot["v"], v], dim=2)
        state_slot["k"] = k_all
        state_slot["v"] = v_all

        topk_idx = self.indexer.score_and_select(x, state_slot, past_len) if self.indexer is not None else None
        total_len = k_all.shape[2]

        if topk_idx is None:
            # Dense causal MQA (exact when total_len <= topk=2048).
            k_exp = k_all.expand(B, self.n_heads, total_len, self.head_dim)
            v_exp = v_all.expand(B, self.n_heads, total_len, self.head_dim)
            if T == 1:
                out = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=False, scale=self.scale)
            elif past_len == 0:
                out = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=True, scale=self.scale)
            else:
                q_pos = torch.arange(past_len, past_len + T, device=x.device)
                k_pos = torch.arange(total_len, device=x.device)
                mask = k_pos[None, :] <= q_pos[:, None]
                out = F.scaled_dot_product_attention(q, k_exp, v_exp, attn_mask=mask, scale=self.scale)
        else:
            # Sparse top-k MQA (`n_kv_heads == 1`): gather top-k KV rows per query token.
            k_flat = k_all[:, 0]  # [B, S, D]
            v_flat = v_all[:, 0]  # [B, S, D]
            out = torch.empty(B, self.n_heads, T, self.head_dim, device=x.device, dtype=q.dtype)
            for b in range(B):
                for t in range(T):
                    idx = topk_idx[b, t]  # [topk]
                    ks = k_flat[b, idx]   # [topk, D]
                    vs = v_flat[b, idx]   # [topk, D]
                    qt = q[b, :, t, :]    # [H, D]
                    logits = torch.matmul(qt.float(), ks.float().T) * self.scale
                    # Mask any out-of-causal-range indices just in case.
                    logits = logits.masked_fill(idx[None, :] > (past_len + t), float("-inf"))
                    probs = F.softmax(logits, dim=-1).to(vs.dtype)
                    out[b, :, t, :] = torch.matmul(probs, vs)

        out = out.transpose(1, 2).reshape(B, T, self.n_heads * self.head_dim)
        return F.linear(out, self.wo)


# ---------------------------------------------------------------------------
# FFNs: Dense ClampedReLU2 & Shortcut Latent MXFP4 MoE
# ---------------------------------------------------------------------------

class Mistral5DenseFFN(nn.Module):
    def __init__(self, clamp_scale: float) -> None:
        super().__init__()
        self.clamp_scale = clamp_scale
        self.w1: Optional[torch.Tensor] = None
        self.w2: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(_clamped_relu2(F.linear(x, self.w1), self.clamp_scale), self.w2)


class Mistral5LatentMoE(nn.Module):
    """Shortcut Latent MoE with packed 4-bit MXFP4 routed experts (GPU or pinned CPU offload)."""

    def __init__(self, cfg: Mistral5Config) -> None:
        super().__init__()
        self.num_experts = cfg.num_experts
        self.top_k = cfg.num_experts_per_tok
        self.routed_scale = cfg.routed_scale
        self.bias_space = cfg.router_bias_space
        self.clamp_scale = cfg.clamp_scale
        self.eps = cfg.norm_eps
        self.latent_dim = cfg.expert_latent_dim
        self.expert_hidden_dim = cfg.expert_hidden_dim

        self.shortcut_wide_residual = WideResidualReadout(cfg.num_residuals)
        self.shortcut_norm: Optional[torch.Tensor] = None
        self.gate: Optional[torch.Tensor] = None
        self.router_biases: Optional[torch.Tensor] = None
        self.down_proj: Optional[torch.Tensor] = None
        self.routed_norm: Optional[torch.Tensor] = None
        self.up_proj: Optional[torch.Tensor] = None
        self.shared_w1: Optional[torch.Tensor] = None
        self.shared_w2: Optional[torch.Tensor] = None

        # Stacked packed MXFP4 tensors (either on GPU or pinned CPU RAM if offloaded).
        self.w1_q: Optional[torch.Tensor] = None  # [E, H_exp, D_lat // 2] uint8
        self.w1_s: Optional[torch.Tensor] = None  # [E, H_exp, D_lat // 32] uint8
        self.w2_q: Optional[torch.Tensor] = None  # [E, D_lat, H_exp // 2] uint8
        self.w2_s: Optional[torch.Tensor] = None  # [E, D_lat, H_exp // 32] uint8
        self.experts_offloaded: bool = False

    def forward(self, ffn_in: torch.Tensor, shortcut_in: torch.Tensor, fp4_lut: torch.Tensor) -> torch.Tensor:
        orig_shape = ffn_in.shape
        dev = ffn_in.device
        dtype = ffn_in.dtype

        # 1. Shared expert on post-attention FFN input.
        shared_out = F.linear(_clamped_relu2(F.linear(ffn_in, self.shared_w1), self.clamp_scale), self.shared_w2)

        # 2. Router + latent down-projection on pre-attention shortcut input.
        sc_flat = shortcut_in.reshape(-1, orig_shape[-1])  # [N, D]
        N = sc_flat.shape[0]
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

        latent = F.linear(sc_flat, self.down_proj)  # [N, D_lat]
        routed_acc = torch.zeros(N, self.latent_dim, device=dev, dtype=torch.float32)

        # 3. Run ONLY the unique active experts (at most N * 10 out of 512).
        unique_experts = torch.unique(topk_ids)
        exp_indices = unique_experts.tolist()

        if self.experts_offloaded:
            idx_cpu = unique_experts.to("cpu")
            w1_q_sub = self.w1_q.index_select(0, idx_cpu).to(dev, non_blocking=True)
            w1_s_sub = self.w1_s.index_select(0, idx_cpu).to(dev, non_blocking=True)
            w2_q_sub = self.w2_q.index_select(0, idx_cpu).to(dev, non_blocking=True)
            w2_s_sub = self.w2_s.index_select(0, idx_cpu).to(dev, non_blocking=True)
            for pos, e_id in enumerate(exp_indices):
                tok_idx, slot_idx = torch.where(topk_ids == e_id)
                w1 = _dequant_mxfp4_2d(w1_q_sub[pos], w1_s_sub[pos], fp4_lut, dtype)
                w2 = _dequant_mxfp4_2d(w2_q_sub[pos], w2_s_sub[pos], fp4_lut, dtype)
                h = _clamped_relu2(F.linear(latent[tok_idx], w1), self.clamp_scale)
                out_e = F.linear(h, w2).float()
                routed_acc.index_add_(0, tok_idx, out_e * topk_w[tok_idx, slot_idx].unsqueeze(-1))
        else:
            for e_id in exp_indices:
                tok_idx, slot_idx = torch.where(topk_ids == e_id)
                w1 = _dequant_mxfp4_2d(self.w1_q[e_id], self.w1_s[e_id], fp4_lut, dtype)
                w2 = _dequant_mxfp4_2d(self.w2_q[e_id], self.w2_s[e_id], fp4_lut, dtype)
                h = _clamped_relu2(F.linear(latent[tok_idx], w1), self.clamp_scale)
                out_e = F.linear(h, w2).float()
                routed_acc.index_add_(0, tok_idx, out_e * topk_w[tok_idx, slot_idx].unsqueeze(-1))

        # 4. Latent RMSNorm + up-projection back to hidden_size.
        routed_normed = _rms_norm(routed_acc.to(dtype), self.routed_norm, self.eps)
        routed_out = F.linear(routed_normed, self.up_proj).reshape(orig_shape)
        return shared_out + routed_out


# ---------------------------------------------------------------------------
# Decoder block & pipeline stage model
# ---------------------------------------------------------------------------

class Mistral5DecoderBlock(nn.Module):
    def __init__(self, cfg: Mistral5Config, spec: BlockSpec) -> None:
        super().__init__()
        self.spec = spec
        self.eps = cfg.norm_eps
        self.device_obj = torch.device("cpu")

        self.input_layernorm: Optional[torch.Tensor] = None
        self.attn_wr = WideResidualConnection(cfg.num_residuals, cfg.max_forget)
        if spec.mixer_type == "linear_attention":
            self.mixer: nn.Module = Mistral5GDPAttention(cfg)
        else:
            self.mixer = Mistral5SparseMQA(cfg, has_indexer=spec.has_indexer)

        self.post_attn_layernorm: Optional[torch.Tensor] = None
        self.ffn_wr: Optional[WideResidualConnection] = None
        self.mlp: Optional[nn.Module] = None
        if spec.ffn_type != "none":
            self.ffn_wr = WideResidualConnection(cfg.num_residuals, cfg.max_forget)
            if spec.ffn_type == "moe":
                self.mlp = Mistral5LatentMoE(cfg)
            else:
                self.mlp = Mistral5DenseFFN(cfg.clamp_scale)

    def forward(
        self,
        streams: torch.Tensor,
        state_slot: dict[str, Any],
        fp4_lut: torch.Tensor,
        past_len: int = 0,
    ) -> torch.Tensor:
        # 1. Pre-mixer wide reads (Shortcut MoE reads streams BEFORE mixer writes!).
        attn_in = _rms_norm(self.attn_wr.read(streams), self.input_layernorm, self.eps)
        shortcut_in = None
        if isinstance(self.mlp, Mistral5LatentMoE):
            shortcut_in = _rms_norm(self.mlp.shortcut_wide_residual.read(streams), self.mlp.shortcut_norm, self.eps)

        # 2. Mixer + write back to wide residual streams.
        if isinstance(self.mixer, Mistral5GDPAttention):
            mixer_out = self.mixer(attn_in, state_slot, past_len=past_len)
        else:
            mixer_out = self.mixer(attn_in, state_slot)
        streams = self.attn_wr.write(streams, mixer_out)

        # 3. FFN / Shortcut MoE + write back.
        if self.mlp is not None:
            assert self.ffn_wr is not None
            ffn_in = _rms_norm(self.ffn_wr.read(streams), self.post_attn_layernorm, self.eps)
            if isinstance(self.mlp, Mistral5LatentMoE):
                assert shortcut_in is not None
                ffn_out = self.mlp(ffn_in, shortcut_in, fp4_lut)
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


class Mistral5StageModel(nn.Module):
    def __init__(
        self,
        cfg: Mistral5Config,
        start_layer: int,
        end_layer: int,
        devices: list[torch.device],
        ram_offload: bool = True,
    ) -> None:
        super().__init__()
        self.cfg = cfg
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
        self.blocks = nn.ModuleList(
            [Mistral5DecoderBlock(cfg, cfg.block_specs[i]) for i in range(start_layer, end_layer)]
        )
        self._fp4_luts: dict[torch.device, torch.Tensor] = {}
        self.offloaded_moe_blocks = 0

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
        # Split blocks proportionally to each local GPU's free VRAM.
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

        # Pre-allocate stacked MXFP4 buffers on CPU (pinned if offload needed) before moving to GPU.
        # Each MoE block has E * H_exp * D_lat bytes for packed w1+w2 + scales.
        E = self.cfg.num_experts
        H = self.cfg.expert_hidden_dim
        D_lat = self.cfg.expert_latent_dim
        per_moe_bytes = E * (H * (D_lat // 2) + H * (D_lat // 32) + D_lat * (H // 2) + D_lat * (H // 32))

        # Track remaining free VRAM per local GPU (reserving ~2.5 GiB headroom for activations/KV/workspace).
        vram_free: dict[torch.device, int] = {}
        for d in self.devices:
            if d.type == "cuda":
                free_b, _ = torch.cuda.mem_get_info(d)
                # Reserve non-expert weights (~0.45 GB per block on device) + 2.5 GB workspace.
                n_on_d = sum(1 for bd in block_devices if bd == d)
                reserve = int(2.5 * (1024 ** 3)) + n_on_d * int(0.45 * (1024 ** 3))
                if self.is_first and d == self.devices[0]:
                    reserve += self.cfg.vocab_size * self.cfg.dim * 2
                if self.is_last and d == self.devices[-1]:
                    reserve += self.cfg.vocab_size * self.cfg.dim * 2
                vram_free[d] = max(0, int(free_b) - reserve)
            else:
                vram_free[d] = 1 << 50

        moe_buffers: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, bool, torch.device]] = {}
        for local_i, blk in enumerate(self.blocks):
            if isinstance(blk.mlp, Mistral5LatentMoE):
                dev = blk.device_obj
                can_gpu = dev.type != "cuda" or vram_free[dev] >= per_moe_bytes
                offload = (not can_gpu) and self.ram_offload
                if can_gpu and dev.type == "cuda":
                    vram_free[dev] -= per_moe_bytes
                elif offload:
                    self.offloaded_moe_blocks += 1
                pin = offload and torch.cuda.is_available()
                w1_q = torch.empty((E, H, D_lat // 2), dtype=torch.uint8, pin_memory=pin)
                w1_s = torch.empty((E, H, D_lat // 32), dtype=torch.uint8, pin_memory=pin)
                w2_q = torch.empty((E, D_lat, H // 2), dtype=torch.uint8, pin_memory=pin)
                w2_s = torch.empty((E, D_lat, H // 32), dtype=torch.uint8, pin_memory=pin)
                moe_buffers[local_i] = (w1_q, w1_s, w2_q, w2_s, offload, dev)

        # Pair FP8 weights with `.qscale_weight` if any non-expert weight is stored in float8_e4m3fn.
        pending_fp8: dict[tuple[int, str], torch.Tensor] = {}
        pending_scale: dict[tuple[int, str], torch.Tensor] = {}
        fp8_dtype = getattr(torch, "float8_e4m3fn", None)

        for shard_path in shard_files:
            with safe_open(str(shard_path), framework="pt", device="cpu") as f:
                for raw_key in f.keys():
                    if not self._want_raw_key(raw_key):
                        continue
                    if raw_key in ("tok_embeddings.weight", "mm_embeddings.tok_embeddings.weight"):
                        if self.is_first:
                            self.embed_tokens = f.get_tensor(raw_key).to(device=self.devices[0], dtype=torch.bfloat16)
                        continue
                    if raw_key == "norm.weight":
                        if self.is_last:
                            self.final_norm = f.get_tensor(raw_key).to(device=self.devices[-1], dtype=torch.bfloat16)
                        continue
                    if raw_key == "output.weight":
                        if self.is_last:
                            self.lm_head = f.get_tensor(raw_key).to(device=self.devices[-1], dtype=torch.bfloat16)
                        continue
                    if raw_key == "wide_residual_readout.read_logit":
                        if self.is_last and self.wide_readout is not None:
                            self.wide_readout.read_logit.data = f.get_tensor(raw_key).to(device=self.devices[-1], dtype=torch.float32)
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

                    # Routed MXFP4 experts -> copy straight into pre-allocated stacked uint8 buffer.
                    if mapped.startswith("mlp.experts."):
                        parts = mapped.split(".")
                        # mlp.experts.<eid>.<w1|w2>.<weight|weight_scale>
                        if len(parts) == 5 and local_i in moe_buffers:
                            eid = int(parts[2])
                            proj = parts[3]
                            leaf = parts[4]
                            w1_q, w1_s, w2_q, w2_s, _, _ = moe_buffers[local_i]
                            t = f.get_tensor(raw_key)
                            if proj == "w1" and leaf == "weight":
                                w1_q[eid].copy_(t)
                            elif proj == "w1" and leaf == "weight_scale":
                                w1_s[eid].copy_(t)
                            elif proj == "w2" and leaf == "weight":
                                w2_q[eid].copy_(t)
                            elif proj == "w2" and leaf == "weight_scale":
                                w2_s[eid].copy_(t)
                        continue

                    # Ignore runtime activation scale metadata.
                    if mapped.endswith(".qscale_act"):
                        continue

                    # Handle FP8 weights + paired qscale_weight vs already-BF16 weights.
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

                    # Non-FP8 weight (already BF16 or FP32): discard any unused qscale_weight and assign.
                    if mapped.endswith(".weight"):
                        pending_scale.pop((local_i, mapped[: -len(".weight")]), None)
                    self._assign_block_tensor(blk, mapped, t)

        # Move non-offloaded MXFP4 expert buffers onto their target GPU.
        for local_i, (w1_q, w1_s, w2_q, w2_s, offload, dev) in moe_buffers.items():
            mlp = self.blocks[local_i].mlp
            assert isinstance(mlp, Mistral5LatentMoE)
            mlp.experts_offloaded = offload
            if offload:
                mlp.w1_q, mlp.w1_s, mlp.w2_q, mlp.w2_s = w1_q, w1_s, w2_q, w2_s
            else:
                mlp.w1_q = w1_q.to(dev)
                mlp.w1_s = w1_s.to(dev)
                mlp.w2_q = w2_q.to(dev)
                mlp.w2_s = w2_s.to(dev)

    def _want_raw_key(self, raw_key: str) -> bool:
        if raw_key.startswith("mtp_") or ".image_tokens_fake_quantizer" in raw_key:
            return False
        if raw_key.startswith(("vision_encoder.", "patch_merger.", "pre_mm_projector_norm.", "mm_embeddings.vision_encoder.", "mm_embeddings.patch_merger.", "mm_embeddings.pre_mm_projector_norm.", "mm_embeddings.vision_language_projection.")):
            return False
        if raw_key in ("tok_embeddings.weight", "mm_embeddings.tok_embeddings.weight"):
            return self.is_first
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
        # Wide residual logits & router biases stay in FP32.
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
        # GDP mixer weights
        elif isinstance(blk.mixer, Mistral5GDPAttention) and mapped.startswith("mixer."):
            sub = mapped.removeprefix("mixer.")
            gdp = blk.mixer
            if sub == "wq.weight":
                gdp.wq = t.to(dev, dtype=torch.bfloat16)
            elif sub == "wk.weight":
                gdp.wk = t.to(dev, dtype=torch.bfloat16)
            elif sub == "wv.weight":
                gdp.wv = t.to(dev, dtype=torch.bfloat16)
            elif sub == "wo_gate.weight":
                gdp.wo_gate = t.to(dev, dtype=torch.bfloat16)
            elif sub == "wo.weight":
                gdp.wo = t.to(dev, dtype=torch.bfloat16)
            elif sub == "w_decay.weight":
                gdp.w_decay = t.to(dev, dtype=torch.bfloat16)
            elif sub == "w_beta.weight":
                gdp.w_beta = t.to(dev, dtype=torch.bfloat16)
            elif sub == "q_conv1d.weight":
                gdp.q_conv1d = t.to(dev, dtype=torch.bfloat16)
            elif sub == "k_conv1d.weight":
                gdp.k_conv1d = t.to(dev, dtype=torch.bfloat16)
            elif sub == "v_conv1d.weight":
                gdp.v_conv1d = t.to(dev, dtype=torch.bfloat16)
            elif sub == "A_log":
                gdp.A_log = t.to(dev, dtype=torch.float32)
            elif sub == "dt_bias":
                gdp.dt_bias = t.to(dev, dtype=torch.float32)
            elif sub == "o_norm.weight":
                gdp.o_norm = t.to(dev, dtype=torch.bfloat16)
        # Sparse MQA + Indexer weights
        elif isinstance(blk.mixer, Mistral5SparseMQA) and mapped.startswith("mixer."):
            sub = mapped.removeprefix("mixer.")
            mqa = blk.mixer
            if sub == "wq.weight":
                mqa.wq = t.to(dev, dtype=torch.bfloat16)
            elif sub == "wk.weight":
                mqa.wk = t.to(dev, dtype=torch.bfloat16)
            elif sub == "wv.weight":
                mqa.wv = t.to(dev, dtype=torch.bfloat16)
            elif sub == "wo.weight":
                mqa.wo = t.to(dev, dtype=torch.bfloat16)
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
        # Dense FFN
        elif isinstance(blk.mlp, Mistral5DenseFFN) and mapped.startswith("mlp."):
            sub = mapped.removeprefix("mlp.")
            if sub == "w1.weight":
                blk.mlp.w1 = t.to(dev, dtype=torch.bfloat16)
            elif sub == "w2.weight":
                blk.mlp.w2 = t.to(dev, dtype=torch.bfloat16)
        # Latent MoE non-expert weights
        elif isinstance(blk.mlp, Mistral5LatentMoE) and mapped.startswith("mlp."):
            sub = mapped.removeprefix("mlp.")
            moe = blk.mlp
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
                moe.shared_w1 = t.to(dev, dtype=torch.bfloat16)
            elif sub == "shared_experts.w2.weight":
                moe.shared_w2 = t.to(dev, dtype=torch.bfloat16)

    @torch.inference_mode()
    def forward_stage(
        self,
        *,
        token_ids: Optional[list[int]] = None,
        streams: Optional[torch.Tensor] = None,
        session_states: list[dict[str, Any]],
        past_len: int = 0,
    ) -> torch.Tensor:
        if self.is_first:
            assert token_ids is not None and self.embed_tokens is not None
            ids = torch.tensor([token_ids], dtype=torch.long, device=self.devices[0])
            emb = F.embedding(ids, self.embed_tokens)  # [1, T, D]
            streams = emb.repeat(1, 1, self.cfg.num_residuals)  # [1, T, 3*D]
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
            x = _rms_norm(self.wide_readout.read(streams), self.final_norm, self.cfg.norm_eps)
            if self.cfg.unemb_logits_in_fp32:
                return F.linear(x.float(), self.lm_head.float())
            return F.linear(x, self.lm_head).float()
        return streams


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
        self.devices = _resolve_devices(device)
        self.model: Optional[Mistral5StageModel] = None
        self.cfg: Optional[Mistral5Config] = None
        self.model_dir: str = ""
        self.num_layers: int = 0
        self.hidden_size: int = 0
        self.wire_hidden_size: int = 0
        self.sessions: dict[str, list[dict[str, Any]]] = {}
        self.session_lens: dict[str, int] = {}

    def info(self) -> dict[str, Any]:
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
        }

    def open(self, model_dir: str, start_layer: int, end_layer: int, **extra: Any) -> dict[str, Any]:
        params = json.loads((Path(model_dir) / "params.json").read_text(encoding="utf-8"))
        cfg = Mistral5Config.from_params(params)
        if start_layer < 0 or end_layer > cfg.num_blocks or start_layer >= end_layer:
            raise ValueError(f"Invalid Mistral 5 block range [{start_layer}, {end_layer}) for {cfg.num_blocks} blocks")
        ram_offload = os.environ.get("USWARM_RAM_OFFLOAD", "1").strip().lower() not in ("0", "false", "no")
        model = Mistral5StageModel(cfg, start_layer, end_layer, self.devices, ram_offload=ram_offload)
        model.load_weights(model_dir)
        self.cfg = cfg
        self.model = model
        self.model_dir = model_dir
        self.num_layers = cfg.num_blocks
        self.hidden_size = cfg.dim
        self.wire_hidden_size = cfg.dim * cfg.num_residuals
        self.sessions.clear()
        self.session_lens.clear()
        return self.info()

    def _get_session(self, sid: str) -> list[dict[str, Any]]:
        assert self.model is not None
        st = self.sessions.get(sid)
        if st is None:
            st = [{} for _ in range(len(self.model.blocks))]
            self.sessions[sid] = st
            self.session_lens[sid] = 0
        return st

    def truncate(self, sid: str, length: int) -> None:
        st = self.sessions.get(sid)
        if st is None:
            return
        if length <= 0:
            self.close_session(sid)
            return
        for slot in st:
            if "k" in slot and slot["k"].shape[2] > length:
                slot["k"] = slot["k"][:, :, :length, :].contiguous()
                slot["v"] = slot["v"][:, :, :length, :].contiguous()
            if "idx_k" in slot and slot["idx_k"].shape[1] > length:
                slot["idx_k"] = slot["idx_k"][:, :length, :].contiguous()
            ckpts = slot.get("ckpts")
            if isinstance(ckpts, dict) and length in ckpts:
                cq, ck, cv, ssm = ckpts[length]
                slot["conv_q"] = cq
                slot["conv_k"] = ck
                slot["conv_v"] = cv
                slot["ssm"] = ssm
                slot.pop("ckpts", None)
        self.session_lens[sid] = min(self.session_lens.get(sid, 0), length)

    def close_session(self, sid: str) -> None:
        self.sessions.pop(sid, None)
        self.session_lens.pop(sid, None)

    def close(self) -> None:
        self.sessions.clear()
        self.session_lens.clear()
        self.model = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _decode_payload(self, payload: bytes, seq_len: int, wire_dtype: str) -> torch.Tensor:
        shape = (1, seq_len, self.wire_hidden_size)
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

    def forward(self, meta: dict[str, Any], payload: bytes) -> Tuple[dict[str, Any], bytes]:
        assert self.model is not None and self.cfg is not None
        sid = str(meta["session_id"])
        if meta.get("truncate_to") is not None:
            self.truncate(sid, int(meta["truncate_to"]))

        states = self._get_session(sid)
        past_len = self.session_lens.get(sid, 0)

        if self.model.is_first:
            token_ids = [int(x) for x in meta["token_ids"]]
            seq_len = len(token_ids)
            out = self.model.forward_stage(token_ids=token_ids, session_states=states, past_len=past_len)
        else:
            seq_len = int(meta["seq_len"])
            wire_dtype = str(meta.get("wire_dtype", "bf16"))
            streams = self._decode_payload(payload, seq_len, wire_dtype)
            out = self.model.forward_stage(streams=streams, session_states=states, past_len=past_len)

        self.session_lens[sid] = past_len + seq_len

        if self.model.is_last:
            logits_np = out[0].detach().to("cpu", dtype=torch.float32).numpy()  # [T, V]
            temperature = float(meta.get("temperature", 0.0))
            top_p = float(meta.get("top_p", 1.0))
            seed = meta.get("seed")
            draft_ids = meta.get("draft_ids")
            if isinstance(draft_ids, list) and len(draft_ids) > 0:
                res = verify_speculative_logits(
                    logits_np,
                    [int(x) for x in draft_ids],
                    temperature=temperature,
                    top_p=top_p,
                    seed=seed,
                    base_position=past_len,
                )
                return {
                    "accepted_count": res["accepted_count"],
                    "tokens": res["tokens"],
                    "seq_len": seq_len,
                }, b""
            tok = sample_token_from_logits(
                logits_np[-1],
                temperature=temperature,
                top_p=top_p,
                seed=seed,
                position=past_len + seq_len - 1,
            )
            return {"tokens": [tok], "seq_len": seq_len}, b""

        out_wire = str(meta.get("out_wire_dtype", meta.get("wire_dtype", "bf16")))
        out_bytes, actual_wire = self._encode_payload(out, out_wire)
        return {
            "seq_len": seq_len,
            "wire_dtype": actual_wire,
            "hidden_size": self.wire_hidden_size,
        }, out_bytes

    def forward_batch(self, meta: dict[str, Any], payload: bytes) -> Tuple[dict[str, Any], bytes]:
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

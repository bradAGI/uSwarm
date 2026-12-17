#!/usr/bin/env python3
"""Unified µSwarm Pipeline Stage Worker Server (Apple MLX / NVIDIA CUDA / AMD ROCm / CPU).

Listens on a private Unix domain socket and speaks µSwarm's binary pipeline frame protocol
(`wire.py` / `src/server/pipeline/pipeline-wire.ts`). Also handles tokenizer chat-template encoding/decoding
on Stage 0 (and optional local draft-model speculation) so Node.js requires zero tokenizer deps.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hmac
import json
import os
import signal
import socket
import sys
import threading
import traceback
from pathlib import Path
from typing import Any, Optional

# Ensure sibling modules (`wire.py`, `stage_mlx.py`, `stage_torch.py`, `direct_transport.py`, `speculative.py`) resolve regardless of CWD.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from direct_transport import DirectTensorClient, DirectTensorServer  # noqa: E402
from speculative import PromptLookupDrafter  # noqa: E402
from wire import (  # noqa: E402
    OP_CLOSE,
    OP_ERROR,
    OP_FORWARD,
    OP_FORWARD_BATCH,
    OP_INFO,
    OP_OK,
    OP_OPEN,
    OP_TRUNCATE,
    read_frame,
    recv_exact,
    write_frame,
)


def _mlx_cuda_available() -> bool:
    if sys.platform != "linux":
        return False
    try:
        import mlx.core as mx  # type: ignore
        if hasattr(mx, "cuda") and callable(getattr(mx.cuda, "is_available", None)):
            return bool(mx.cuda.is_available())
        return mx.default_device().type == mx.DeviceType.gpu
    except Exception:
        return False


def _is_mlx_quantized_checkpoint(model_dir: str) -> bool:
    try:
        cfg = json.loads((Path(model_dir) / "config.json").read_text())
        q = cfg.get("quantization") or cfg.get("quantization_config")
        return isinstance(q, dict) and "bits" in q and "group_size" in q and "quant_method" not in q
    except Exception:
        return False


def _create_backend(name: str, device: str = "auto"):
    if name == "auto":
        if sys.platform == "darwin":
            try:
                from stage_mlx import MLXStageBackend

                return MLXStageBackend()
            except ImportError:
                pass
        if sys.platform == "linux" and os.environ.get("USWARM_PREFER_MLX_CUDA", "0").strip().lower() in ("1", "true", "yes"):
            if _mlx_cuda_available():
                from stage_mlx import MLXStageBackend

                return MLXStageBackend()
        try:
            from stage_torch import TorchStageBackend

            return TorchStageBackend(device=device)
        except ImportError:
            if _mlx_cuda_available():
                from stage_mlx import MLXStageBackend

                return MLXStageBackend()
            raise
    if name in ("mlx", "mlx-cuda"):
        from stage_mlx import MLXStageBackend

        return MLXStageBackend()
    if name == "torch":
        from stage_torch import TorchStageBackend

        return TorchStageBackend(device=device)
    raise ValueError(f"Unknown backend: {name!r}")


class StageServer:
    def __init__(self, backend_name: str = "auto", device: str = "auto") -> None:
        self.requested_backend = backend_name
        self.device = device
        self.backend = _create_backend(backend_name, device=device)
        # Optional local Tail stage on Head for Head-and-Tail Shielded Privacy Mode
        # (remote peers only run middle layers and NEVER see prompt or output tokens!).
        self.tail_backend: Optional[Any] = None
        self.tokenizer: Optional[Any] = None
        self.eos_token_ids: set[int] = set()
        self._think_open_ids: set[int] = set()
        self._think_close_ids: set[int] = set()
        self.draft_backend: Optional[Any] = None
        self._draft_sessions: dict[str, int] = {}
        # Per-session incremental detokenizer state: sid -> (last_tokens_list, emitted_text_len)
        self._detok_state: dict[str, tuple[list[int], str]] = {}
        # Zero-VRAM prompt-lookup (n-gram + tree) drafter
        self.ngram_drafter = PromptLookupDrafter()
        # Zero-copy pinned-TLS 1.3 direct tensor transport (server for inbound, client for next stage)
        # Dedicated 1-thread GPU executor ensures Apple MLX Metal Stream(gpu, 0) always runs on ONE
        # consistent thread while 2-4 network threads overlap WAN TLS 1.3 transit in parallel!
        self._gpu_exec = ThreadPoolExecutor(max_workers=1, thread_name_prefix="uswarm-gpu")
        self._lock = threading.RLock()
        self.direct_server: Optional[DirectTensorServer] = None
        self.direct_next: Optional[DirectTensorClient] = None
        self._direct_needs_ple_ids = False

    def _run_on_gpu(self, fn):
        if threading.current_thread().name.startswith("uswarm-gpu"):
            return fn()
        return self._gpu_exec.submit(fn).result()

    def _load_tokenizer(self, model_dir: str) -> None:
        tekken_path = Path(model_dir) / "tekken.json"
        if tekken_path.is_file() and not (Path(model_dir) / "tokenizer.json").is_file():
            from mistral5_stage import TekkenTokenizerAdapter

            tok: Any = TekkenTokenizerAdapter(model_dir)
        else:
            from transformers import AutoTokenizer, PreTrainedTokenizerFast

            try:
                tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
            except ValueError:
                # Brand-new model types (e.g. `qwen4_moe` on stock transformers) can fail AutoTokenizer's
                # architecture lookup or ask for `trust_remote_code`; load the fast tokenizer directly instead.
                tok = PreTrainedTokenizerFast.from_pretrained(model_dir, local_files_only=True)
            if not getattr(tok, "chat_template", None):
                for rel in ("chat_template.jinja", "tokenizer-compat/chat_template.jinja"):
                    tpl_path = Path(model_dir) / rel
                    if tpl_path.is_file():
                        try:
                            tpl = tpl_path.read_text(encoding="utf-8")
                            if tpl.strip():
                                tok.chat_template = tpl
                                break
                        except Exception:
                            pass
        self.tokenizer = tok
        eos = set()
        if tok.eos_token_id is not None:
            if isinstance(tok.eos_token_id, list):
                eos.update(int(x) for x in tok.eos_token_id)
            else:
                eos.add(int(tok.eos_token_id))
        cfg_path = Path(model_dir) / "config.json"
        if cfg_path.exists():
            cfg = json.loads(cfg_path.read_text())
            ceos = cfg.get("eos_token_id")
            if isinstance(ceos, list):
                eos.update(int(x) for x in ceos)
            elif ceos is not None:
                eos.add(int(ceos))
        self.eos_token_ids = eos
        # Track special thinking boundary token IDs (e.g. Qwen3/Qwen4/DeepSeek-R1 <think> / </think>,
        # Mistral 5 [THINK] / [/THINK]) so skip_special_tokens=True preserves reasoning boundaries.
        unk_id = getattr(tok, "unk_token_id", None)
        open_ids: set[int] = set()
        close_ids: set[int] = set()
        for open_tok, close_tok in (("<think>", "</think>"), ("<|thought|>", "</|thought|>"), ("[THINK]", "[/THINK]")):
            try:
                oid = tok.convert_tokens_to_ids(open_tok)
                if isinstance(oid, int) and oid >= 0 and oid != unk_id:
                    open_ids.add(oid)
            except Exception:
                pass
            try:
                cid = tok.convert_tokens_to_ids(close_tok)
                if isinstance(cid, int) and cid >= 0 and cid != unk_id:
                    close_ids.add(cid)
            except Exception:
                pass
        self._think_open_ids = open_ids
        self._think_close_ids = close_ids

    def _tokenize_messages(self, messages: list[dict[str, Any]], thinking: Optional[bool] = None) -> list[int]:
        if self.tokenizer is None:
            detail = getattr(self, "_tokenizer_error", None)
            raise RuntimeError(f"Tokenizer failed to load: {detail}" if detail else "Tokenizer is not loaded on this stage")
        if hasattr(self.tokenizer, "apply_chat_template") and getattr(self.tokenizer, "chat_template", None):
            kwargs: dict[str, Any] = {"tokenize": True, "add_generation_prompt": True}
            if thinking is False:
                kwargs["enable_thinking"] = False
            try:
                ids = self.tokenizer.apply_chat_template(messages, **kwargs)
            except TypeError:
                kwargs.pop("enable_thinking", None)
                ids = self.tokenizer.apply_chat_template(messages, **kwargs)
            # transformers 5.x may return BatchEncoding or list[int]
            if hasattr(ids, "input_ids"):
                ids = ids.input_ids
            if ids and isinstance(ids[0], list):
                ids = ids[0]
            return [int(x) for x in ids]
        # Fallback plain prompt concatenation
        text = "\n".join(f"{m.get('role', 'user')}: {m.get('content', '')}" for m in messages) + "\nassistant:"
        return [int(x) for x in self.tokenizer.encode(text)]

    def _decode_preserving_think(self, token_ids: list[int]) -> str:
        if self.tokenizer is None or not token_ids:
            return ""
        if not self._think_open_ids and not self._think_close_ids:
            return self.tokenizer.decode(token_ids, skip_special_tokens=True)
        parts: list[str] = []
        run: list[int] = []
        for tid in token_ids:
            if tid in self._think_open_ids:
                if run:
                    parts.append(self.tokenizer.decode(run, skip_special_tokens=True))
                    run = []
                parts.append("<think>")
            elif tid in self._think_close_ids:
                if run:
                    parts.append(self.tokenizer.decode(run, skip_special_tokens=True))
                    run = []
                parts.append("</think>")
            else:
                run.append(tid)
        if run:
            parts.append(self.tokenizer.decode(run, skip_special_tokens=True))
        return "".join(parts)

    def _prompt_starts_in_thinking(self, prompt_ids: list[int], thinking: Optional[bool] = None) -> bool:
        if thinking is False or self.tokenizer is None or not prompt_ids:
            return False
        tail = prompt_ids[-16:]
        try:
            text = self.tokenizer.decode(tail, skip_special_tokens=False)
        except Exception:
            text = self._decode_preserving_think(tail)
        last_open = max(text.rfind("<think>"), text.rfind("<|thought|>"))
        last_close = max(text.rfind("</think>"), text.rfind("</|thought|>"))
        return last_open >= 0 and last_open > last_close

    def _decode_tokens(self, token_ids: list[int]) -> str:
        return self._decode_preserving_think(token_ids)

    def _decode_delta(self, session_id: str, new_ids: list[int]) -> str:
        """O(1) incremental UTF-8/SentencePiece-safe detokenizer piggybacked on Stage 0 forward."""
        if self.tokenizer is None or not new_ids:
            return ""
        prev_ids, prev_text = self._detok_state.get(session_id, ([], ""))
        # Keep a small sliding window (last 12 tokens) so subword spaces & multi-byte UTF-8 join cleanly.
        if len(prev_ids) > 12:
            prev_ids = prev_ids[-8:]
            prev_text = self._decode_preserving_think(prev_ids)
        merged = prev_ids + [int(x) for x in new_ids]
        full = self._decode_preserving_think(merged)
        # Hold back trailing replacement char (incomplete multi-byte UTF-8 sequence) until next token.
        if full.endswith("\ufffd"):
            self._detok_state[session_id] = (merged, prev_text)
            return ""
        delta = full[len(prev_text) :] if full.startswith(prev_text) else self._decode_preserving_think(new_ids)
        self._detok_state[session_id] = (merged, full)
        return delta

    def _forward_next_direct(self, op: int, meta: dict[str, Any], payload: bytes):
        assert self.direct_next is not None
        return self.direct_next.request(op, meta, payload)

    def handle(self, op: int, meta: dict[str, Any], payload: bytes):
        # Fast-path pipelined overlap for OP_FORWARD_BATCH over Direct TLS 1.3:
        # Runs local GPU compute on our dedicated 1-thread GPU executor (preserving MLX Metal stream
        # affinity!), then RELEASES the GPU thread during remote TLS 1.3 transit & downstream GPU
        # execution so Stage 0 computes Micro-Batch B/C while Stage 1 runs Micro-Batch A!
        if op == OP_FORWARD_BATCH and not meta.get("tail_stage"):
            def _stage0_batch():
                decode_prev_map = meta.get("decode_prev_map")
                decoded_deltas: dict[str, str] = {}
                if isinstance(decode_prev_map, dict):
                    for sid, ids in decode_prev_map.items():
                        d = self._decode_delta(str(sid), ids)
                        if d:
                            decoded_deltas[str(sid)] = d
                om, opay = self.backend.forward_batch(meta, payload)
                return om, opay, decoded_deltas, self.direct_next, self.backend.model.is_last, (self.tail_backend is not None), self._direct_needs_ple_ids

            out_meta, out_payload, decoded_deltas, direct_next, is_last, shielded, needs_ple = self._run_on_gpu(_stage0_batch)

            if direct_next is not None and not is_last and meta.get("chain_direct", True):
                next_meta: dict[str, Any] = {
                    "session_ids": meta["session_ids"],
                    "batch_size": len(meta["session_ids"]),
                    "seq_len": 1,
                    "wire_dtype": out_meta["wire_dtype"],
                    "out_wire_dtype": meta.get("out_wire_dtype", out_meta["wire_dtype"]),
                    "chain_direct": True,
                }
                if not shielded:
                    if needs_ple and meta.get("token_ids") is not None:
                        next_meta["token_ids"] = meta["token_ids"]
                    for sk in ("temperatures", "top_ps", "seeds"):
                        if sk in meta and meta[sk] is not None:
                            next_meta[sk] = meta[sk]
                # GPU executor is FREE during network/remote GPU compute — Stage 0 runs Micro-Batch B/C!
                out_meta, out_payload = direct_next.request(OP_FORWARD_BATCH, next_meta, out_payload)
                if shielded:
                    def _tail_batch():
                        assert self.tail_backend is not None
                        tail_meta: dict[str, Any] = {
                            "session_ids": meta["session_ids"],
                            "batch_size": len(meta["session_ids"]),
                            "seq_len": 1,
                            "wire_dtype": out_meta["wire_dtype"],
                        }
                        for sk in ("temperatures", "top_ps", "seeds"):
                            if sk in meta and meta[sk] is not None:
                                tail_meta[sk] = meta[sk]
                        return self.tail_backend.forward_batch(tail_meta, out_payload)
                    out_meta, out_payload = self._run_on_gpu(_tail_batch)
                out_meta["direct_chained"] = True

            if decoded_deltas:
                out_meta["decoded_deltas"] = decoded_deltas
            return OP_OK, out_meta, out_payload

        # Fast-path pipelined overlap for plain / MTP / EAGLE-3 / Async-Lookahead OP_FORWARD over Direct TLS 1.3:
        # Runs local Stage GPU compute on our dedicated 1-thread GPU executor, then RELEASES the GPU thread
        # during downstream Direct TLS 1.3 transit so double-buffered WAN lookahead Frame B runs immediately
        # on Stage 0 while Frame A is flying across the WAN!
        if op == OP_FORWARD and not meta.get("helper"):
            def _stage0_fwd():
                dec_delta = ""
                if meta.get("decode_prev_ids"):
                    dec_delta = self._decode_delta(str(meta["session_id"]), meta["decode_prev_ids"])
                om, opay = self.backend.forward(meta, payload)
                return om, opay, dec_delta, self.direct_next, self.backend.model.is_last, (self.tail_backend is not None), self._direct_needs_ple_ids

            out_meta, out_payload, decoded_delta, direct_next, is_last, shielded, needs_ple = self._run_on_gpu(_stage0_fwd)

            if not out_meta.get("skipped_lookahead") and not out_meta.get("prefix_miss") and direct_next is not None and not is_last and meta.get("chain_direct", True):
                next_meta: dict[str, Any] = {
                    "session_id": str(meta["session_id"]),
                    "seq_len": out_meta["seq_len"],
                    "wire_dtype": out_meta["wire_dtype"],
                    "out_wire_dtype": meta.get("out_wire_dtype", out_meta["wire_dtype"]),
                    "chain_direct": True,
                }
                if "main_bytes" in out_meta:
                    next_meta["main_bytes"] = out_meta["main_bytes"]
                    next_meta["aux_taps"] = out_meta["aux_taps"]
                if not shielded and needs_ple and meta.get("token_ids") is not None:
                    next_meta["token_ids"] = meta["token_ids"]
                safe_keys = (
                    ("truncate_to", "compact_tree", "tree_parents", "spec_verify", "lookahead", "expect_kv_len", "prefix_restore", "save_prefix_id", "prefill_only")
                    if shielded
                    else (
                        "truncate_to", "compact_tree", "tree_parents", "tree_tokens", "draft_ids", "spec_verify",
                        "temperature", "top_p", "seed", "sample_pos", "eagle3_k", "eagle3_lookahead_k", "eagle3_tree",
                        "eagle3_prompt_tail", "eagle3_adaptive", "eagle3_min_prob", "eagle3_max_k",
                        "eos_token_ids", "lookahead", "expect_kv_len",
                        "prefix_restore", "save_prefix_id", "prefill_only",
                    )
                )
                for passthrough in safe_keys:
                    if passthrough in meta and meta[passthrough] is not None:
                        next_meta[passthrough] = meta[passthrough]
                out_meta, out_payload = direct_next.request(OP_FORWARD, next_meta, out_payload)
                if shielded and not out_meta.get("skipped_lookahead") and not out_meta.get("prefix_miss"):
                    def _tail_fwd():
                        assert self.tail_backend is not None
                        tail_meta: dict[str, Any] = {
                            "session_id": str(meta["session_id"]),
                            "seq_len": out_meta["seq_len"],
                            "wire_dtype": out_meta["wire_dtype"],
                        }
                        if "main_bytes" in out_meta:
                            tail_meta["main_bytes"] = out_meta["main_bytes"]
                            tail_meta["aux_taps"] = out_meta["aux_taps"]
                        for passthrough in (
                            "truncate_to", "compact_tree", "tree_parents", "tree_tokens", "draft_ids",
                            "temperature", "top_p", "seed", "sample_pos", "eagle3_k", "eagle3_lookahead_k", "eagle3_tree",
                            "eagle3_prompt_tail", "eagle3_adaptive", "eagle3_min_prob", "eagle3_max_k",
                            "eos_token_ids", "lookahead", "expect_kv_len",
                            "prefix_restore", "save_prefix_id", "prefill_only",
                        ):
                            if passthrough in meta and meta[passthrough] is not None:
                                tail_meta[passthrough] = meta[passthrough]
                        return self.tail_backend.forward(tail_meta, out_payload)
                    out_meta, out_payload = self._run_on_gpu(_tail_fwd)
                out_meta["direct_chained"] = True

            if decoded_delta:
                out_meta["decoded_delta"] = decoded_delta
            return OP_OK, out_meta, out_payload

        return self._run_on_gpu(lambda: self._handle_locked(op, meta, payload))

    def _handle_locked(self, op: int, meta: dict[str, Any], payload: bytes):
        if op == OP_INFO:
            info = self.backend.info()
            info["eos_token_ids"] = sorted(self.eos_token_ids)
            info["has_draft"] = self.draft_backend is not None
            info["direct_connected"] = self.direct_next is not None
            if self.direct_server is not None:
                info.update(self.direct_server.info())
            return OP_OK, info, b""

        if op == OP_OPEN:
            model_dir = str(meta["model_dir"])
            start_layer = int(meta["start_layer"])
            end_layer = int(meta["end_layer"])
            if self.direct_next is not None:
                self.direct_next.close()
                self.direct_next = None
            self.tail_backend = None
            from mistral5_stage import Mistral5StageBackend, is_mistral5_checkpoint

            use_mistral5 = is_mistral5_checkpoint(model_dir)
            if use_mistral5:
                self.backend = Mistral5StageBackend(device=self.device)
            # Auto-upgrade Linux NVIDIA workers to native `mlx-cuda` when opening pre-quantized MLX checkpoints
            # (e.g. `mlx-community/Qwen3.5-35B-A3B-4bit`) — delivers ~3x faster GPU decode & cross-vendor Mac<->CUDA pooling!
            elif (
                self.requested_backend == "auto"
                and self.backend.backend_name == "torch"
                and _is_mlx_quantized_checkpoint(model_dir)
                and _mlx_cuda_available()
            ):
                try:
                    self.backend = _create_backend("mlx", device=self.device)
                except Exception:
                    pass
            extra: dict[str, Any] = {}
            if self.backend.backend_name == "torch" and "max_seq_len" in meta:
                extra["max_seq_len"] = int(meta["max_seq_len"])
            if "eagle3_tap_layers" in meta and meta["eagle3_tap_layers"] is not None:
                extra["eagle3_tap_layers"] = meta["eagle3_tap_layers"]
            if self.backend.backend_name == "torch":
                for ek in ("eagle3_dir", "eagle3_repo"):
                    if ek in meta and meta[ek] is not None:
                        extra[ek] = meta[ek]
            if "quantize_bits" in meta:
                extra["quantize_bits"] = int(meta["quantize_bits"])
            if "tp_size" in meta:
                extra["tp_size"] = int(meta["tp_size"])
            try:
                info = self.backend.open(model_dir, start_layer, end_layer, **extra)
            except Exception:
                # Unified pool resilience: in --backend auto mode on Apple Silicon, if MLX does not
                # support an exotic HF architecture yet, seamlessly fall back to PyTorch MPS/CPU!
                if self.requested_backend == "auto" and self.backend.backend_name == "mlx":
                    try:
                        self.backend = _create_backend("torch", device=self.device)
                        t_extra: dict[str, Any] = {}
                        if "max_seq_len" in meta:
                            t_extra["max_seq_len"] = int(meta["max_seq_len"])
                        if "quantize_bits" in meta:
                            t_extra["quantize_bits"] = int(meta["quantize_bits"])
                        if "tp_size" in meta:
                            t_extra["tp_size"] = int(meta["tp_size"])
                        info = self.backend.open(model_dir, start_layer, end_layer, **t_extra)
                    except Exception:
                        raise
                else:
                    raise
            if start_layer == 0:
                try:
                    self._load_tokenizer(model_dir)
                    self._tokenizer_error = None
                except Exception as tok_err:
                    self.tokenizer = None
                    self._tokenizer_error = str(tok_err)
                    print(f"[stage_server] tokenizer load failed for {model_dir}: {tok_err}", file=sys.stderr, flush=True)
                draft_dir = meta.get("draft_dir")
                draft_repo = meta.get("draft_repo")
                if not draft_dir and not draft_repo and (meta.get("auto_draft") or os.environ.get("USWARM_AUTO_DRAFT", "0").strip() == "1"):
                    try:
                        from draft_discovery import discover_auto_draft_repo

                        found_d = discover_auto_draft_repo(
                            model_dir,
                            repo_id=meta.get("repo_id"),
                            prefer_mlx=(self.backend.backend_name == "mlx"),
                        )
                        if isinstance(found_d, dict):
                            draft_dir = found_d.get("local_dir")
                            draft_repo = found_d.get("repo_id")
                    except Exception:
                        pass
                if not draft_dir and draft_repo:
                    try:
                        from draft_discovery import download_auto_draft_repo

                        draft_dir = download_auto_draft_repo(str(draft_repo))
                    except Exception:
                        draft_dir = None
                if draft_dir:
                    try:
                        dcfg_raw = json.loads((Path(draft_dir) / "config.json").read_text())
                        dcfg = dcfg_raw.get("text_config") or dcfg_raw
                        d_layers = int(dcfg["num_hidden_layers"])
                        self.draft_backend = _create_backend(self.backend.backend_name)
                        # MLX 4-bit draft is hardware-accelerated on Metal; Torch CUDA draft runs fastest in BF16 + CUDA Graphs.
                        d_extra = {"quantize_bits": 4} if self.draft_backend.backend_name == "mlx" else {}
                        self.draft_backend.open(str(draft_dir), 0, d_layers, **d_extra)
                        if draft_repo:
                            info["draft_repo"] = str(draft_repo)
                    except Exception:
                        # Auto-downloaded draft is best-effort; explicit local draft folder raises cleanly.
                        self.draft_backend = None
                        if not draft_repo:
                            raise
                # Head-and-Tail Shielded Privacy Mode: also load the final layers + lm_head locally on Head!
                if meta.get("tail_start_layer") is not None and meta.get("tail_end_layer") is not None:
                    t_start = int(meta["tail_start_layer"])
                    t_end = int(meta["tail_end_layer"])
                    self.tail_backend = (
                        Mistral5StageBackend(device=self.device)
                        if use_mistral5
                        else _create_backend(self.backend.backend_name, device=self.device)
                    )
                    t_extra = dict(extra)
                    tail_info = self.tail_backend.open(model_dir, t_start, t_end, **t_extra)
                    info["tail_info"] = tail_info
                    info["shielded"] = True
            # Start an ephemeral pinned-TLS 1.3 direct tensor listener on remote stages (start_layer > 0)
            # so upstream Python workers can stream tensors directly at 10+ Gbps with zero Node/iroh copies!
            if meta.get("enable_direct", start_layer > 0):
                if self.direct_server is None:
                    try:
                        self.direct_server = DirectTensorServer(self.handle)
                    except Exception:
                        self.direct_server = None
                if self.direct_server is not None:
                    info.update(self.direct_server.info())
            info["eos_token_ids"] = sorted(self.eos_token_ids)
            info["has_draft"] = self.draft_backend is not None
            return OP_OK, info, b""

        if op == OP_FORWARD:
            # Optional tokenizer / transport / speculative helpers on Stage 0 so Node.js stays zero-dep.
            helper = meta.get("helper")
            if helper == "connect_direct":
                if self.direct_next is not None:
                    self.direct_next.close()
                    self.direct_next = None
                try:
                    client = DirectTensorClient(
                        host=str(meta.get("host") or ""),
                        hosts=[str(h) for h in (meta.get("hosts") or [])],
                        port=int(meta["port"]),
                        cert_sha256=str(meta["cert_sha256"]),
                        auth_token=str(meta["auth_token"]),
                        timeout_s=float(meta.get("timeout_s", 0.6)),
                    )
                    self.direct_next = client
                    self._direct_needs_ple_ids = bool(meta.get("needs_ple_ids", False))
                    return OP_OK, {"direct_connected": True, "direct_rtt_ms": client.rtt_ms}, b""
                except Exception as err:
                    return OP_OK, {"direct_connected": False, "error": str(err)}, b""
            if helper == "disconnect_direct":
                if self.direct_next is not None:
                    self.direct_next.close()
                    self.direct_next = None
                return OP_OK, {"direct_connected": False}, b""
            if helper == "tail_forward":
                if self.tail_backend is None:
                    raise RuntimeError("Tail backend is not open on this stage")
                out_meta, out_payload = self.tail_backend.forward(meta, payload)
                return OP_OK, out_meta, out_payload
            if helper == "discover_eagle3":
                from eagle3 import default_eagle3_tap_layers, discover_eagle3_repo

                found = discover_eagle3_repo(str(meta.get("model_dir") or ""), repo_id=meta.get("repo_id"))
                if found is None:
                    return OP_OK, {"found": False}, b""
                n_layers = int(meta.get("num_layers") or self.backend.num_layers or 0)
                taps = default_eagle3_tap_layers(n_layers, found.get("config")) if n_layers > 0 else []
                return OP_OK, {"found": True, "repo_id": found["repo_id"], "verifier": found.get("verifier"), "tap_layers": taps}, b""
            if helper == "discover_auto_draft":
                from draft_discovery import discover_auto_draft_repo

                found = discover_auto_draft_repo(str(meta.get("model_dir") or ""), repo_id=meta.get("repo_id"))
                if found is None:
                    return OP_OK, {"found": False}, b""
                return OP_OK, {"found": True, "repo_id": found["repo_id"], "vocab_size": found.get("vocab_size")}, b""
            if helper == "tokenize":
                ids = self._tokenize_messages(meta["messages"], thinking=meta.get("thinking"))
                starts_in_thinking = self._prompt_starts_in_thinking(ids, thinking=meta.get("thinking"))
                return OP_OK, {"token_ids": ids, "eos_token_ids": sorted(self.eos_token_ids), "starts_in_thinking": starts_in_thinking}, b""
            if helper == "decode":
                text = self._decode_tokens([int(x) for x in meta.get("token_ids", [])])
                return OP_OK, {"text": text}, b""
            if helper == "draft":
                if self.draft_backend is None:
                    return OP_OK, {"draft_ids": []}, b""
                sid = str(meta["session_id"])
                k = int(meta.get("k", 5))
                truncate_to = meta.get("truncate_to")
                if truncate_to is not None:
                    self.draft_backend.truncate(sid, int(truncate_to))
                seed_tokens = [int(x) for x in meta.get("token_ids", [])]
                temperature = float(meta.get("temperature", 0.0))
                top_p = float(meta.get("top_p", 1.0))
                seed = meta.get("seed")
                draft_ids: list[int] = []
                cur = seed_tokens
                for _ in range(k):
                    d_meta, _ = self.draft_backend.forward(
                        {
                            "session_id": sid,
                            "token_ids": cur,
                            "temperature": temperature,
                            "top_p": top_p,
                            "seed": seed,
                        },
                        b"",
                    )
                    nxt = int(d_meta["tokens"][0])
                    draft_ids.append(nxt)
                    if nxt in self.eos_token_ids:
                        break
                    cur = [nxt]
                return OP_OK, {"draft_ids": draft_ids}, b""

            if helper == "ngram_and_forward":
                sid = str(meta["session_id"])
                decoded_delta = ""
                if meta.get("decode_prev_ids"):
                    decoded_delta = self._decode_delta(sid, meta["decode_prev_ids"])
                history = [int(x) for x in meta.get("history", [])]
                next_tok = int(meta["next_token"])
                use_tree = bool(meta.get("use_tree", False))
                k = int(meta.get("k", 5))
                if use_tree:
                    tree_tokens, tree_parents, _ = self.ngram_drafter.propose_tree(
                        next_tok, history, max_nodes=max(2, k + 2), max_branches=3, branch_len=k
                    )
                    draft_ids = tree_tokens[1:]
                else:
                    draft_ids = self.ngram_drafter.propose(history, k=k)
                    tree_tokens = None
                    tree_parents = None

                fwd_tokens = tree_tokens if (use_tree and tree_tokens and len(tree_tokens) > 1) else ([next_tok] + draft_ids)
                fwd_meta: dict[str, Any] = {
                    "session_id": sid,
                    "token_ids": fwd_tokens,
                    "out_wire_dtype": meta.get("out_wire_dtype", "mxfp8" if len(fwd_tokens) > 1 else "bf16"),
                }
                if meta.get("truncate_to") is not None:
                    fwd_meta["truncate_to"] = meta["truncate_to"]
                if meta.get("compact_tree") is not None:
                    fwd_meta["compact_tree"] = meta["compact_tree"]
                if meta.get("privacy_noise_std") is not None:
                    fwd_meta["privacy_noise_std"] = meta["privacy_noise_std"]
                if use_tree and tree_parents and len(tree_parents) > 1:
                    fwd_meta["tree_parents"] = tree_parents
                    if self.backend.model.is_last:
                        fwd_meta["tree_tokens"] = tree_tokens
                elif draft_ids and self.backend.model.is_last:
                    fwd_meta["draft_ids"] = draft_ids
                if self.backend.model.is_last:
                    for sk in ("temperature", "top_p", "seed"):
                        if sk in meta and meta[sk] is not None:
                            fwd_meta[sk] = meta[sk]
                out_meta, out_payload = self.backend.forward(fwd_meta, b"")

                if self.direct_next is not None and not self.backend.model.is_last and meta.get("chain_direct", True):
                    shielded = self.tail_backend is not None
                    next_meta: dict[str, Any] = {
                        "session_id": sid,
                        "seq_len": out_meta["seq_len"],
                        "wire_dtype": out_meta["wire_dtype"],
                        "out_wire_dtype": meta.get("out_wire_dtype", out_meta["wire_dtype"]),
                        "chain_direct": True,
                    }
                    if not shielded and self._direct_needs_ple_ids:
                        next_meta["token_ids"] = fwd_tokens
                    if meta.get("truncate_to") is not None:
                        next_meta["truncate_to"] = meta["truncate_to"]
                    if meta.get("compact_tree") is not None:
                        next_meta["compact_tree"] = meta["compact_tree"]
                    if use_tree and tree_parents and len(tree_parents) > 1:
                        next_meta["tree_parents"] = tree_parents
                        if not shielded:
                            next_meta["tree_tokens"] = tree_tokens
                    elif draft_ids and not shielded:
                        next_meta["draft_ids"] = draft_ids
                    if not shielded:
                        for sk in ("temperature", "top_p", "seed"):
                            if sk in meta and meta[sk] is not None:
                                next_meta[sk] = meta[sk]
                    out_meta, out_payload = self._forward_next_direct(OP_FORWARD, next_meta, out_payload)
                    if shielded:
                        assert self.tail_backend is not None
                        tail_meta: dict[str, Any] = {
                            "session_id": sid,
                            "seq_len": out_meta["seq_len"],
                            "wire_dtype": out_meta["wire_dtype"],
                        }
                        if meta.get("truncate_to") is not None:
                            tail_meta["truncate_to"] = meta["truncate_to"]
                        if meta.get("compact_tree") is not None:
                            tail_meta["compact_tree"] = meta["compact_tree"]
                        if use_tree and tree_parents and len(tree_parents) > 1:
                            tail_meta["tree_parents"] = tree_parents
                            tail_meta["tree_tokens"] = tree_tokens
                        elif draft_ids:
                            tail_meta["draft_ids"] = draft_ids
                        for sk in ("temperature", "top_p", "seed"):
                            if sk in meta and meta[sk] is not None:
                                tail_meta[sk] = meta[sk]
                        out_meta, out_payload = self.tail_backend.forward(tail_meta, out_payload)
                    out_meta["direct_chained"] = True

                out_meta["draft_ids"] = draft_ids
                if use_tree and tree_parents and len(tree_parents) > 1:
                    out_meta["tree_tokens"] = tree_tokens
                    out_meta["tree_parents"] = tree_parents
                if decoded_delta:
                    out_meta["decoded_delta"] = decoded_delta
                return OP_OK, out_meta, out_payload

            if helper == "draft_and_forward":
                sid = str(meta["session_id"])
                decoded_delta = ""
                if meta.get("decode_prev_ids"):
                    decoded_delta = self._decode_delta(sid, meta["decode_prev_ids"])
                draft_ids = []
                draft_top_prob = 1.0
                draft_alt_tok: Optional[int] = None
                if self.draft_backend is not None:
                    k = int(meta.get("k", 5))
                    adaptive = bool(meta.get("draft_adaptive", os.environ.get("USWARM_ADAPTIVE_DRAFT", "1").strip().lower() not in ("0", "false", "no", "off")))
                    min_prob = float(meta.get("draft_min_prob", 0.25)) if adaptive else 0.0
                    max_k = min(10, int(meta.get("draft_max_k", k + 4))) if adaptive else k
                    truncate_to = meta.get("truncate_to")
                    if truncate_to is not None:
                        try:
                            d_cur = self.draft_backend.truncate(sid, int(truncate_to))
                        except ValueError:
                            # Draft cache can be 1 token shorter than target cache right after a 100%-accepted step.
                            pass
                    cur = [int(x) for x in meta.get("draft_seed_tokens", [])]
                    temperature = float(meta.get("temperature", 0.0))
                    top_p = float(meta.get("top_p", 1.0))
                    seed = meta.get("seed")
                    for step_i in range(max_k):
                        d_meta, _ = self.draft_backend.forward(
                            {
                                "session_id": sid,
                                "token_ids": cur,
                                "temperature": temperature,
                                "top_p": top_p,
                                "seed": seed,
                                "return_top_prob": adaptive,
                            },
                            b"",
                        )
                        nxt = int(d_meta["tokens"][0])
                        draft_ids.append(nxt)
                        tp = d_meta.get("top_prob")
                        if tp is not None:
                            draft_top_prob = min(draft_top_prob, float(tp))
                        if d_meta.get("alt_token") is not None:
                            draft_alt_tok = int(d_meta["alt_token"])
                        if nxt in self.eos_token_ids:
                            break
                        # Confidence-gated adaptive stop: stop early on low confidence, extend up to max_k on high confidence!
                        if adaptive and tp is not None and float(tp) < min_prob:
                            break
                        if adaptive and step_i + 1 >= k and (tp is None or float(tp) < max(0.65, min_prob)):
                            break
                        cur = [nxt]
                next_tok = int(meta["next_token"])
                fwd_tokens = [next_tok] + draft_ids
                fwd_meta = {
                    "session_id": sid,
                    "token_ids": fwd_tokens,
                    "out_wire_dtype": meta.get("out_wire_dtype", "mxfp8"),
                }
                if meta.get("truncate_to") is not None:
                    fwd_meta["truncate_to"] = meta["truncate_to"]
                if meta.get("privacy_noise_std") is not None:
                    fwd_meta["privacy_noise_std"] = meta["privacy_noise_std"]
                if self.backend.model.is_last:
                    if draft_ids:
                        fwd_meta["draft_ids"] = draft_ids
                    for sk in ("temperature", "top_p", "seed"):
                        if sk in meta and meta[sk] is not None:
                            fwd_meta[sk] = meta[sk]
                out_meta, out_payload = self.backend.forward(fwd_meta, b"")

                if self.direct_next is not None and not self.backend.model.is_last and meta.get("chain_direct", True):
                    shielded = self.tail_backend is not None
                    next_meta = {
                        "session_id": sid,
                        "seq_len": out_meta["seq_len"],
                        "wire_dtype": out_meta["wire_dtype"],
                        "out_wire_dtype": meta.get("out_wire_dtype", out_meta["wire_dtype"]),
                        "chain_direct": True,
                    }
                    if not shielded:
                        next_meta["draft_ids"] = draft_ids
                        if self._direct_needs_ple_ids:
                            next_meta["token_ids"] = fwd_tokens
                        for sk in ("temperature", "top_p", "seed"):
                            if sk in meta and meta[sk] is not None:
                                next_meta[sk] = meta[sk]
                    if meta.get("truncate_to") is not None:
                        next_meta["truncate_to"] = meta["truncate_to"]
                    out_meta, out_payload = self._forward_next_direct(OP_FORWARD, next_meta, out_payload)
                    if shielded:
                        assert self.tail_backend is not None
                        tail_meta = {
                            "session_id": sid,
                            "seq_len": out_meta["seq_len"],
                            "wire_dtype": out_meta["wire_dtype"],
                            "draft_ids": draft_ids,
                        }
                        if meta.get("truncate_to") is not None:
                            tail_meta["truncate_to"] = meta["truncate_to"]
                        for sk in ("temperature", "top_p", "seed"):
                            if sk in meta and meta[sk] is not None:
                                tail_meta[sk] = meta[sk]
                        out_meta, out_payload = self.tail_backend.forward(tail_meta, out_payload)
                    out_meta["direct_chained"] = True

                out_meta["draft_ids"] = draft_ids
                out_meta["draft_top_prob"] = round(float(draft_top_prob), 4)
                if draft_alt_tok is not None:
                    out_meta["draft_alt_token"] = draft_alt_tok
                if decoded_delta:
                    out_meta["decoded_delta"] = decoded_delta
                return OP_OK, out_meta, out_payload

            decoded_delta = ""
            if meta.get("decode_prev_ids"):
                decoded_delta = self._decode_delta(str(meta["session_id"]), meta["decode_prev_ids"])
            out_meta, out_payload = self.backend.forward(meta, payload)

            # Zero-copy direct TLS 1.3 hop: pass raw hidden-state bytes straight to next stage's Python worker!
            # In Shielded mode, remote peers NEVER see token_ids, draft_ids, tree_tokens, or sampling params;
            # they return hidden states straight back to our local tail_backend for local sampling!
            if self.direct_next is not None and not self.backend.model.is_last and meta.get("chain_direct", True):
                shielded = self.tail_backend is not None
                next_meta = {
                    "session_id": str(meta["session_id"]),
                    "seq_len": out_meta["seq_len"],
                    "wire_dtype": out_meta["wire_dtype"],
                    "out_wire_dtype": meta.get("out_wire_dtype", out_meta["wire_dtype"]),
                    "chain_direct": True,
                }
                if "main_bytes" in out_meta:
                    next_meta["main_bytes"] = out_meta["main_bytes"]
                    next_meta["aux_taps"] = out_meta["aux_taps"]
                if not shielded and self._direct_needs_ple_ids and meta.get("token_ids") is not None:
                    next_meta["token_ids"] = meta["token_ids"]
                safe_keys = ("truncate_to", "compact_tree", "tree_parents") if shielded else ("truncate_to", "compact_tree", "tree_parents", "tree_tokens", "draft_ids", "temperature", "top_p", "seed", "eagle3_k", "eagle3_prompt_tail", "eos_token_ids")
                for passthrough in safe_keys:
                    if passthrough in meta and meta[passthrough] is not None:
                        next_meta[passthrough] = meta[passthrough]
                out_meta, out_payload = self._forward_next_direct(OP_FORWARD, next_meta, out_payload)
                if shielded:
                    assert self.tail_backend is not None
                    tail_meta = {
                        "session_id": str(meta["session_id"]),
                        "seq_len": out_meta["seq_len"],
                        "wire_dtype": out_meta["wire_dtype"],
                    }
                    if "main_bytes" in out_meta:
                        tail_meta["main_bytes"] = out_meta["main_bytes"]
                        tail_meta["aux_taps"] = out_meta["aux_taps"]
                    for passthrough in ("truncate_to", "compact_tree", "tree_parents", "tree_tokens", "draft_ids", "temperature", "top_p", "seed", "eagle3_k", "eagle3_prompt_tail", "eos_token_ids"):
                        if passthrough in meta and meta[passthrough] is not None:
                            tail_meta[passthrough] = meta[passthrough]
                    out_meta, out_payload = self.tail_backend.forward(tail_meta, out_payload)
                out_meta["direct_chained"] = True

            if decoded_delta:
                out_meta["decoded_delta"] = decoded_delta
            return OP_OK, out_meta, out_payload

        if op == OP_FORWARD_BATCH:
            if meta.get("tail_stage"):
                if self.tail_backend is None:
                    raise RuntimeError("Tail backend is not open on this stage")
                out_meta, out_payload = self.tail_backend.forward_batch(meta, payload)
                return OP_OK, out_meta, out_payload
            decode_prev_map = meta.get("decode_prev_map")
            decoded_deltas: dict[str, str] = {}
            if isinstance(decode_prev_map, dict):
                for sid, ids in decode_prev_map.items():
                    d = self._decode_delta(str(sid), ids)
                    if d:
                        decoded_deltas[str(sid)] = d
            out_meta, out_payload = self.backend.forward_batch(meta, payload)

            if self.direct_next is not None and not self.backend.model.is_last and meta.get("chain_direct", True):
                shielded = self.tail_backend is not None
                next_meta = {
                    "session_ids": meta["session_ids"],
                    "batch_size": len(meta["session_ids"]),
                    "seq_len": 1,
                    "wire_dtype": out_meta["wire_dtype"],
                    "out_wire_dtype": meta.get("out_wire_dtype", out_meta["wire_dtype"]),
                    "chain_direct": True,
                }
                if not shielded:
                    if self._direct_needs_ple_ids and meta.get("token_ids") is not None:
                        next_meta["token_ids"] = meta["token_ids"]
                    for sk in ("temperatures", "top_ps", "seeds"):
                        if sk in meta and meta[sk] is not None:
                            next_meta[sk] = meta[sk]
                out_meta, out_payload = self._forward_next_direct(OP_FORWARD_BATCH, next_meta, out_payload)
                if shielded:
                    assert self.tail_backend is not None
                    tail_meta = {
                        "session_ids": meta["session_ids"],
                        "batch_size": len(meta["session_ids"]),
                        "seq_len": 1,
                        "wire_dtype": out_meta["wire_dtype"],
                    }
                    for sk in ("temperatures", "top_ps", "seeds"):
                        if sk in meta and meta[sk] is not None:
                            tail_meta[sk] = meta[sk]
                    out_meta, out_payload = self.tail_backend.forward_batch(tail_meta, out_payload)
                out_meta["direct_chained"] = True

            if decoded_deltas:
                out_meta["decoded_deltas"] = decoded_deltas
            return OP_OK, out_meta, out_payload

        if op == OP_TRUNCATE:
            res = self.backend.truncate(str(meta["session_id"]), int(meta["new_len"]))
            if self.tail_backend is not None:
                self.tail_backend.truncate(str(meta["session_id"]), int(meta["new_len"]))
            if self.draft_backend is not None and meta.get("include_draft", True):
                try:
                    self.draft_backend.truncate(str(meta["session_id"]), int(meta["new_len"]))
                except Exception:
                    pass
            if self.direct_next is not None and meta.get("chain_direct", True):
                try:
                    self._forward_next_direct(OP_TRUNCATE, meta, b"")
                except Exception:
                    pass
            return OP_OK, res, b""

        if op == OP_CLOSE:
            sid = str(meta["session_id"])
            save_pid = meta.get("save_prefix_id")
            self._detok_state.pop(sid, None)
            try:
                res = self.backend.close(sid, save_prefix_id=save_pid) if save_pid else self.backend.close(sid)
            except TypeError:
                res = self.backend.close(sid)
            if self.tail_backend is not None:
                try:
                    self.tail_backend.close(sid, save_prefix_id=save_pid) if save_pid else self.tail_backend.close(sid)
                except TypeError:
                    self.tail_backend.close(sid)
            if self.draft_backend is not None:
                self.draft_backend.close(sid)
            if self.direct_next is not None and meta.get("chain_direct", True):
                try:
                    self._forward_next_direct(OP_CLOSE, meta, b"")
                except Exception:
                    pass
            return OP_OK, res, b""

        raise ValueError(f"Unknown pipeline op: {op}")


def _init_distributed_tp(device: str) -> tuple[Any, int, int, str]:
    """Initialize PyTorch distributed process group when launched under `torchrun` (`WORLD_SIZE > 1`)."""
    world_size = int(os.environ.get("WORLD_SIZE", "1") or "1")
    if world_size <= 1:
        return None, 0, 1, device
    import torch  # type: ignore

    dist = getattr(torch, "distributed", None)
    if dist is None or not dist.is_available():
        return None, 0, 1, device
    local_rank = int(os.environ.get("LOCAL_RANK", "0") or "0")
    effective_device = device
    if torch.cuda.is_available() and (device in ("auto", "cuda") or device.startswith("cuda:")):
        torch.cuda.set_device(local_rank)
        effective_device = f"cuda:{local_rank}"
    if not dist.is_initialized():
        backend = "nccl" if (torch.cuda.is_available() and dist.is_nccl_available()) else "gloo"
        dist.init_process_group(backend=backend)
    return dist, int(dist.get_rank()), int(dist.get_world_size()), effective_device


def serve(sock_path: Optional[str], backend_name: str, device: str, tcp_port: Optional[int] = None) -> None:
    dist, dist_rank, dist_world, effective_device = _init_distributed_tp(device)
    server = StageServer(backend_name=backend_name, device=effective_device)

    # Worker ranks (rank > 0 under `torchrun`) execute frames broadcast by rank 0 in lockstep.
    if dist is not None and dist_world > 1 and dist_rank > 0:
        try:
            while True:
                box: list[Any] = [None]
                dist.broadcast_object_list(box, src=0)
                cmd = box[0]
                if cmd is None:
                    break
                f_op, f_meta, f_payload = cmd
                try:
                    server.handle(f_op, f_meta, f_payload)
                except Exception:
                    traceback.print_exc(file=sys.stderr)
        finally:
            try:
                dist.destroy_process_group()
            except Exception:
                pass
        return

    ipc_token_hex = os.environ.get("USWARM_IPC_TOKEN", "").strip()
    ipc_token = bytes.fromhex(ipc_token_hex) if ipc_token_hex else None

    use_tcp = tcp_port is not None
    actual_tcp_port: Optional[int] = None
    if use_tcp:
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", int(tcp_port)))
        actual_tcp_port = int(srv.getsockname()[1])
        srv.listen(4)
    else:
        assert sock_path, "Either --socket or --tcp-port must be specified"
        if os.path.exists(sock_path):
            os.unlink(sock_path)
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(sock_path)
        if os.name != "nt":
            os.chmod(sock_path, 0o600)
        srv.listen(4)

    stop = False
    active_conn: list[socket.socket] = []

    def _on_signal(_signum, _frame):
        nonlocal stop
        stop = True
        for s in list(active_conn):
            try:
                s.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                s.close()
            except OSError:
                pass
        try:
            srv.close()
        except OSError:
            pass

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)

    # Announce readiness on stdout as one JSON line (matches OwnedProgram contract in µSwarm).
    banner: dict[str, Any] = {"ready": True, **server.backend.info()}
    if use_tcp:
        banner["tcp_port"] = actual_tcp_port
    else:
        banner["socket"] = sock_path
    print(json.dumps(banner), flush=True)

    try:
        while not stop:
            try:
                conn, _ = srv.accept()
            except OSError:
                break
            if use_tcp:
                try:
                    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                except OSError:
                    pass
                if ipc_token is not None:
                    try:
                        conn.settimeout(5.0)
                        got = recv_exact(conn, len(ipc_token))
                        conn.settimeout(None)
                        if not hmac.compare_digest(got, ipc_token):
                            conn.close()
                            continue
                    except Exception:
                        try:
                            conn.close()
                        except OSError:
                            pass
                        continue
            active_conn.append(conn)
            try:
                with conn:
                    # Ordered concurrent pipeline dispatcher: allows 2-4 OP_FORWARD_BATCH frames
                    # to overlap Stage 0 GPU with Stage 1 remote execution while writing replies back
                    # to Node's SocketFrameClient in strict FIFO sequence order!
                    pool = ThreadPoolExecutor(max_workers=4)
                    out_cond = threading.Condition()
                    ready_replies: dict[int, tuple[int, dict[str, Any], bytes]] = {}
                    next_write_seq = 0
                    conn_broken = False

                    def _run_and_emit(seq_id: int, f_op: int, f_meta: dict[str, Any], f_payload: bytes) -> None:
                        nonlocal next_write_seq, conn_broken
                        if dist is not None and dist_world > 1:
                            try:
                                dist.broadcast_object_list([(f_op, f_meta, f_payload)], src=0)
                            except Exception:
                                pass
                        try:
                            res = server.handle(f_op, f_meta, f_payload)
                        except Exception as exc:
                            traceback.print_exc(file=sys.stderr)
                            last_tb = traceback.extract_tb(exc.__traceback__)[-1] if exc.__traceback__ else None
                            loc = f" [{os.path.basename(last_tb.filename)}:{last_tb.lineno} in {last_tb.name}]" if last_tb else ""
                            res = (OP_ERROR, {"error": f"{exc}{loc}"}, b"")
                        with out_cond:
                            ready_replies[seq_id] = res
                            while next_write_seq in ready_replies:
                                o_op, o_meta, o_pay = ready_replies.pop(next_write_seq)
                                next_write_seq += 1
                                if not conn_broken:
                                    try:
                                        write_frame(conn, o_op, o_meta, o_pay)
                                    except OSError:
                                        conn_broken = True
                            out_cond.notify_all()

                    seq = 0
                    try:
                        while not stop and not conn_broken:
                            try:
                                op, _flags, meta, payload = read_frame(conn)
                            except (EOFError, OSError):
                                break
                            except Exception as exc:
                                try:
                                    write_frame(conn, OP_ERROR, {"error": str(exc)})
                                except OSError:
                                    pass
                                break
                            cur_seq = seq
                            seq += 1
                            if op == OP_FORWARD_BATCH and server.direct_next is not None and dist_world <= 1:
                                pool.submit(_run_and_emit, cur_seq, op, meta, payload)
                            else:
                                # Wait for any earlier pipelined batches to flush before running control/single-step ops.
                                with out_cond:
                                    while next_write_seq < cur_seq and not conn_broken:
                                        out_cond.wait(timeout=0.002)
                                _run_and_emit(cur_seq, op, meta, payload)
                    finally:
                        pool.shutdown(wait=True)
            finally:
                if conn in active_conn:
                    active_conn.remove(conn)
    finally:
        if dist is not None and dist_world > 1:
            try:
                dist.broadcast_object_list([None], src=0)
            except Exception:
                pass
            try:
                dist.destroy_process_group()
            except Exception:
                pass
        try:
            srv.close()
        except OSError:
            pass
        if sock_path and not use_tcp and os.path.exists(sock_path):
            try:
                os.unlink(sock_path)
            except OSError:
                pass


def main() -> None:
    parser = argparse.ArgumentParser(description="µSwarm Pipeline Stage Worker")
    parser.add_argument("--socket", default=None, help="Unix domain socket path (POSIX)")
    parser.add_argument("--tcp-port", type=int, default=None, help="Loopback 127.0.0.1 TCP port (0 = ephemeral, used on Windows)")
    parser.add_argument("--backend", default="auto", choices=["auto", "mlx", "torch"])
    parser.add_argument("--device", default="auto", help="PyTorch device (auto, cuda, mps, cpu)")
    args = parser.parse_args()
    if not args.socket and args.tcp_port is None:
        parser.error("Either --socket or --tcp-port is required")
    serve(args.socket, args.backend, args.device, tcp_port=args.tcp_port)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Unified Sidecar Pipeline Stage Worker Server (Apple MLX / NVIDIA CUDA / AMD ROCm / CPU).

Listens on a private Unix domain socket and speaks Sidecar's binary pipeline frame protocol
(`wire.py` / `server/pipeline-wire.js`). Also handles tokenizer chat-template encoding/decoding
on Stage 0 (and optional local draft-model speculation) so Node.js requires zero tokenizer deps.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import sys
import traceback
from pathlib import Path
from typing import Any, Optional

# Ensure sibling modules (`wire.py`, `stage_mlx.py`, `stage_torch.py`) resolve regardless of CWD.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from wire import (  # noqa: E402
    OP_CLOSE,
    OP_ERROR,
    OP_FORWARD,
    OP_INFO,
    OP_OK,
    OP_OPEN,
    OP_TRUNCATE,
    read_frame,
    write_frame,
)


def _create_backend(name: str, device: str = "auto"):
    if name == "auto":
        if sys.platform == "darwin":
            try:
                from stage_mlx import MLXStageBackend

                return MLXStageBackend()
            except ImportError:
                pass
        from stage_torch import TorchStageBackend

        return TorchStageBackend(device=device)
    if name == "mlx":
        from stage_mlx import MLXStageBackend

        return MLXStageBackend()
    if name == "torch":
        from stage_torch import TorchStageBackend

        return TorchStageBackend(device=device)
    raise ValueError(f"Unknown backend: {name!r}")


class StageServer:
    def __init__(self, backend_name: str = "auto", device: str = "auto") -> None:
        self.backend = _create_backend(backend_name, device=device)
        self.tokenizer: Optional[Any] = None
        self.eos_token_ids: set[int] = set()
        self.draft_backend: Optional[Any] = None
        self._draft_sessions: dict[str, int] = {}

    def _load_tokenizer(self, model_dir: str) -> None:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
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

    def _tokenize_messages(self, messages: list[dict[str, Any]], thinking: Optional[bool] = None) -> list[int]:
        if self.tokenizer is None:
            raise RuntimeError("Tokenizer is not loaded on this stage")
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

    def _decode_tokens(self, token_ids: list[int]) -> str:
        if self.tokenizer is None:
            return ""
        return self.tokenizer.decode(token_ids, skip_special_tokens=True)

    def handle(self, op: int, meta: dict[str, Any], payload: bytes):
        if op == OP_INFO:
            info = self.backend.info()
            info["eos_token_ids"] = sorted(self.eos_token_ids)
            info["has_draft"] = self.draft_backend is not None
            return OP_OK, info, b""

        if op == OP_OPEN:
            model_dir = str(meta["model_dir"])
            start_layer = int(meta["start_layer"])
            end_layer = int(meta["end_layer"])
            extra = {}
            if self.backend.backend_name == "torch" and "max_seq_len" in meta:
                extra["max_seq_len"] = int(meta["max_seq_len"])
            if self.backend.backend_name == "mlx" and "quantize_bits" in meta:
                extra["quantize_bits"] = int(meta["quantize_bits"])
            info = self.backend.open(model_dir, start_layer, end_layer, **extra)
            if start_layer == 0:
                self._load_tokenizer(model_dir)
                draft_dir = meta.get("draft_dir")
                if draft_dir:
                    dcfg = json.loads((Path(draft_dir) / "config.json").read_text())
                    d_layers = int(dcfg["num_hidden_layers"])
                    self.draft_backend = _create_backend(self.backend.backend_name)
                    self.draft_backend.open(str(draft_dir), 0, d_layers)
            info["eos_token_ids"] = sorted(self.eos_token_ids)
            info["has_draft"] = self.draft_backend is not None
            return OP_OK, info, b""

        if op == OP_FORWARD:
            # Optional tokenizer helpers on Stage 0 so Node.js stays zero-dep.
            helper = meta.get("helper")
            if helper == "tokenize":
                ids = self._tokenize_messages(meta["messages"], thinking=meta.get("thinking"))
                return OP_OK, {"token_ids": ids, "eos_token_ids": sorted(self.eos_token_ids)}, b""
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

            out_meta, out_payload = self.backend.forward(meta, payload)
            return OP_OK, out_meta, out_payload

        if op == OP_TRUNCATE:
            res = self.backend.truncate(str(meta["session_id"]), int(meta["new_len"]))
            if self.draft_backend is not None and meta.get("include_draft", True):
                try:
                    self.draft_backend.truncate(str(meta["session_id"]), int(meta["new_len"]))
                except Exception:
                    pass
            return OP_OK, res, b""

        if op == OP_CLOSE:
            sid = str(meta["session_id"])
            res = self.backend.close(sid)
            if self.draft_backend is not None:
                self.draft_backend.close(sid)
            return OP_OK, res, b""

        raise ValueError(f"Unknown pipeline op: {op}")


def serve(sock_path: str, backend_name: str, device: str) -> None:
    server = StageServer(backend_name=backend_name, device=device)
    if os.path.exists(sock_path):
        os.unlink(sock_path)
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(sock_path)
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

    # Announce readiness on stdout as one JSON line (matches OwnedProgram contract in Sidecar).
    print(json.dumps({"ready": True, "socket": sock_path, **server.backend.info()}), flush=True)

    try:
        while not stop:
            try:
                conn, _ = srv.accept()
            except OSError:
                break
            active_conn.append(conn)
            try:
                with conn:
                    while not stop:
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
                        try:
                            out_op, out_meta, out_payload = server.handle(op, meta, payload)
                            write_frame(conn, out_op, out_meta, out_payload)
                        except Exception as exc:
                            traceback.print_exc(file=sys.stderr)
                            try:
                                write_frame(conn, OP_ERROR, {"error": str(exc)})
                            except OSError:
                                pass
            finally:
                if conn in active_conn:
                    active_conn.remove(conn)
    finally:
        try:
            srv.close()
        except OSError:
            pass
        if os.path.exists(sock_path):
            try:
                os.unlink(sock_path)
            except OSError:
                pass


def main() -> None:
    parser = argparse.ArgumentParser(description="Sidecar Pipeline Stage Worker")
    parser.add_argument("--socket", required=True, help="Unix domain socket path")
    parser.add_argument("--backend", default="auto", choices=["auto", "mlx", "torch"])
    parser.add_argument("--device", default="auto", help="PyTorch device (auto, cuda, mps, cpu)")
    args = parser.parse_args()
    serve(args.socket, args.backend, args.device)


if __name__ == "__main__":
    main()

"""Zero-copy encrypted Python-to-Python direct tensor transport (TLS 1.3 + cert pinning).

Eliminates Node.js IPC and @number0/iroh JS Array<number> serialization overhead on LAN,
Thunderbolt, and direct-IP WAN links while maintaining full end-to-end encryption:
  - Each stage generates a fresh ephemeral ECDSA P-256 X.509 certificate and 256-bit
    authentication token, returning `(port, cert_sha256, auth_token)` over Sidecar's
    already-authenticated P-256 iroh QUIC control channel.
  - Upstream stage connects directly over TCP (`TCP_NODELAY`, 4 MB buffers) wrapped in
    OpenSSL TLS 1.3 / 1.2, strictly pins the peer's exact DER SHA-256 fingerprint, and
    verifies the constant-time HMAC auth token before forwarding any binary frames.
  - If direct TCP is blocked (NAT / relay / missing openssl), connection fails fast
    (400 ms) and Sidecar transparently falls back to its iroh QUIC tensor stream.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import socket
import ssl
import struct
import subprocess
import tempfile
import threading
import time
from typing import Any, Callable, Optional, Tuple

from wire import (
    FRAME_HDR,
    OP_ERROR,
    OP_OK,
    write_frame,
)

DIRECT_MAGIC = b"SD01"
SOCKET_BUF_BYTES = 4 * 1024 * 1024
MAX_DIRECT_FRAME = 128 * 1024 * 1024


def _tune_socket(sock: socket.socket) -> None:
    try:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    except OSError:
        pass
    for opt in (socket.SO_SNDBUF, socket.SO_RCVBUF):
        try:
            sock.setsockopt(socket.SOL_SOCKET, opt, SOCKET_BUF_BYTES)
        except OSError:
            pass


def _recv_exact(sock: ssl.SSLSocket, n: int) -> Optional[bytes]:
    if n == 0:
        return b""
    buf = bytearray(n)
    mv = memoryview(buf)
    got = 0
    while got < n:
        chunk_len = sock.recv_into(mv[got:], n - got)
        if chunk_len <= 0:
            if got == 0:
                return None
            raise EOFError(f"Direct tensor stream closed after {got}/{n} bytes")
        got += chunk_len
    return bytes(buf)


def read_direct_frame(sock: ssl.SSLSocket) -> Optional[Tuple[int, dict[str, Any], bytes]]:
    hdr = _recv_exact(sock, FRAME_HDR.size)
    if hdr is None:
        return None
    op, flags, meta_len, payload_len = FRAME_HDR.unpack(hdr)
    if meta_len + payload_len > MAX_DIRECT_FRAME:
        raise ValueError(f"Direct frame too large: {meta_len + payload_len}")
    # Coalesce meta + payload into one recv_exact when possible.
    body = _recv_exact(sock, meta_len + payload_len)
    if body is None:
        raise EOFError("Direct stream closed mid-frame")
    meta = json.loads(body[:meta_len].decode("utf-8")) if meta_len else {}
    payload = body[meta_len:] if payload_len else b""
    return op, meta, payload


def write_direct_frame(sock: ssl.SSLSocket, op: int, meta: dict[str, Any], payload: bytes = b"") -> None:
    write_frame(sock, op, meta, payload)


def generate_ephemeral_tls_context() -> Tuple[ssl.SSLContext, str]:
    """Generate an in-memory ephemeral ECDSA P-256 TLS server context and its DER SHA-256 hex digest."""
    with tempfile.TemporaryDirectory(prefix="sidecar-tls-") as td:
        key_path = os.path.join(td, "key.pem")
        cert_path = os.path.join(td, "cert.pem")
        proc = subprocess.run(
            [
                "openssl",
                "req",
                "-x509",
                "-newkey",
                "ec",
                "-pkeyopt",
                "ec_paramgen_curve:prime256v1",
                "-nodes",
                "-days",
                "1",
                "-subj",
                "/CN=sidecar-tensor",
                "-keyout",
                key_path,
                "-out",
                cert_path,
            ],
            capture_output=True,
            timeout=5,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"openssl cert generation failed: {proc.stderr.decode('utf-8', 'replace')[:200]}")

        # Compute exact DER SHA-256 fingerprint of the generated cert.
        pem_text = open(cert_path, "r", encoding="utf-8").read()
        der_bytes = ssl.PEM_cert_to_DER_cert(pem_text)
        cert_sha256 = hashlib.sha256(der_bytes).hexdigest()

        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.minimum_version = ssl.TLSVersion.TLSv1_2
        ctx.load_cert_chain(certfile=cert_path, keyfile=key_path)
        return ctx, cert_sha256


class DirectTensorServer:
    """Listens on an ephemeral TLS-pinned TCP port and dispatches binary stage frames directly."""

    def __init__(self, handler: Callable[[int, dict[str, Any], bytes], Tuple[int, dict[str, Any], bytes]]) -> None:
        self._handler = handler
        self._ctx, self.cert_sha256 = generate_ephemeral_tls_context()
        self.auth_token = secrets.token_hex(32)
        self._sock = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
        try:
            self._sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
            self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self._sock.bind(("::", 0))
        except OSError:
            self._sock.close()
            self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self._sock.bind(("0.0.0.0", 0))
        self._sock.listen(16)
        self.port = int(self._sock.getsockname()[1])
        self._closed = False
        self._thread = threading.Thread(target=self._accept_loop, name="sidecar-direct-accept", daemon=True)
        self._thread.start()

    def info(self) -> dict[str, Any]:
        return {
            "direct_port": self.port,
            "direct_cert_sha256": self.cert_sha256,
            "direct_auth_token": self.auth_token,
        }

    def _accept_loop(self) -> None:
        while not self._closed:
            try:
                raw_conn, _ = self._sock.accept()
            except OSError:
                break
            _tune_socket(raw_conn)
            t = threading.Thread(target=self._serve_conn, args=(raw_conn,), daemon=True)
            t.start()

    def _serve_conn(self, raw_conn: socket.socket) -> None:
        tls_conn: Optional[ssl.SSLSocket] = None
        try:
            raw_conn.settimeout(5.0)
            tls_conn = self._ctx.wrap_socket(raw_conn, server_side=True)
            # Verify 4-byte magic + 64-byte hex auth token.
            hello = _recv_exact(tls_conn, 4 + 64)
            if not hello or hello[:4] != DIRECT_MAGIC:
                return
            if not hmac.compare_digest(hello[4:].decode("ascii", "ignore"), self.auth_token):
                return
            tls_conn.sendall(b"OK")
            tls_conn.settimeout(None)
            while not self._closed:
                frame = read_direct_frame(tls_conn)
                if frame is None:
                    break
                op, meta, payload = frame
                try:
                    out_op, out_meta, out_payload = self._handler(op, meta, payload)
                except Exception as err:
                    out_op, out_meta, out_payload = OP_ERROR, {"error": str(err)}, b""
                write_direct_frame(tls_conn, out_op, out_meta, out_payload)
        except Exception:
            pass
        finally:
            try:
                (tls_conn or raw_conn).close()
            except Exception:
                pass

    def close(self) -> None:
        self._closed = True
        try:
            self._sock.close()
        except Exception:
            pass


def extract_direct_hosts(primary_host: str, hosts: Optional[list[str]] = None) -> list[str]:
    seen: list[str] = []
    for h in ([primary_host] if primary_host else []) + (hosts or []):
        h = str(h).strip()
        if not h or h in seen:
            continue
        # Skip unscoped IPv6 link-local (fe80:: without %iface fails connect on macOS/Linux).
        if h.lower().startswith("fe80:") and "%" not in h:
            continue
        seen.append(h)
    # Prefer IPv4 / loopback addresses first for lowest-latency direct TCP connect.
    seen.sort(key=lambda h: (0 if h in ("127.0.0.1", "::1") else (1 if ":" not in h else 2)))
    return seen


class DirectTensorClient:
    """Thread-safe pinned-TLS client connecting one stage directly to the next stage's Python worker."""

    def __init__(
        self,
        host: str,
        port: int,
        cert_sha256: str,
        auth_token: str,
        timeout_s: float = 0.6,
        hosts: Optional[list[str]] = None,
    ) -> None:
        self.port = int(port)
        self._lock = threading.Lock()
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        ctx.minimum_version = ssl.TLSVersion.TLSv1_2
        ctx.check_hostname = False
        # Strict cryptographic verification is performed via exact DER SHA-256 pinning below.
        ctx.verify_mode = ssl.CERT_NONE

        candidates = extract_direct_hosts(host, hosts)
        if not candidates:
            raise RuntimeError("No routable direct IP candidates")
        last_err: Optional[Exception] = None
        tls_sock: Optional[ssl.SSLSocket] = None
        connected_host = candidates[0]
        t0 = time.perf_counter()
        for cand in candidates:
            try:
                t_conn0 = time.perf_counter()
                raw = socket.create_connection((cand, self.port), timeout=timeout_s)
                tcp_rtt_ms = (time.perf_counter() - t_conn0) * 1000.0
                _tune_socket(raw)
                raw.settimeout(timeout_s)
                sock_try = ctx.wrap_socket(raw, server_hostname="sidecar-tensor")
                peer_der = sock_try.getpeercert(binary_form=True)
                if not peer_der:
                    sock_try.close()
                    raise RuntimeError("Direct peer presented no TLS certificate")
                got_sha = hashlib.sha256(peer_der).hexdigest()
                if not hmac.compare_digest(got_sha, cert_sha256.lower()):
                    sock_try.close()
                    raise RuntimeError("Direct peer TLS certificate fingerprint mismatch")
                sock_try.sendall(DIRECT_MAGIC + auth_token.encode("ascii"))
                ack = _recv_exact(sock_try, 2)
                if ack != b"OK":
                    sock_try.close()
                    raise RuntimeError("Direct peer auth token rejected")
                sock_try.settimeout(None)
                tls_sock = sock_try
                connected_host = cand
                t0 = tcp_rtt_ms
                break
            except Exception as err:
                last_err = err
        if tls_sock is None:
            raise RuntimeError(f"Direct TLS connect failed across {candidates}: {last_err}")
        self.host = connected_host
        self._sock = tls_sock
        self.rtt_ms = round(t0, 2)
        self._closed = False

    def request(self, op: int, meta: dict[str, Any], payload: bytes = b"") -> Tuple[dict[str, Any], bytes]:
        with self._lock:
            if self._closed:
                raise RuntimeError("Direct tensor link is closed")
            write_direct_frame(self._sock, op, meta, payload)
            frame = read_direct_frame(self._sock)
            if frame is None:
                self.close()
                raise EOFError("Direct tensor peer disconnected")
            rep_op, rep_meta, rep_payload = frame
            if rep_op == OP_ERROR:
                raise RuntimeError(rep_meta.get("error") or "Direct downstream stage error")
            return rep_meta, rep_payload

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._sock.close()
        except Exception:
            pass

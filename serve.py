"""Local server for Sidecar.

Serves the app with the cross-origin isolation headers multi-threaded WASM
needs, and exposes an OpenAI-compatible endpoint. Inference itself runs in the
browser tab: /v1/chat/completions queues a job, the tab takes it from
/api/pending (a long poll) and posts the outcome to /api/result.
"""
import argparse
import functools
import http.server
import json
import os
import platform
import posixpath
import queue
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass, field
from http import HTTPStatus
from pathlib import Path
from urllib.parse import unquote, urlsplit

APP_DIR = Path(__file__).resolve().parent

# The only paths served from the repository; everything else (.git, tests, this file) is a 404.
PUBLIC_FILES = {"/": "/index.html", "/index.html": "/index.html", "/manifest.json": "/manifest.json",
                "/icon.svg": "/icon.svg", "/sw.js": "/sw.js", "/sidecar.png": "/sidecar.png"}
PUBLIC_DIRS = ("/lib/", "/wllama/esm/")

# Requests must name this machine in the Host header, which defeats DNS rebinding.
LOCAL_HOSTNAMES = {"localhost", "127.0.0.1", "[::1]"}

CHAT_ROLES = {"system", "user", "assistant"}
ROUTING_MODES = {"auto", "p2p", "local"}
DEFAULT_MAX_TOKENS = 256
MAX_BODY_BYTES = 4 * 1024 * 1024


class JobTimeout(Exception):
    """No browser tab delivered a result in time."""


@dataclass
class _Job:
    request: dict
    done: threading.Event = field(default_factory=threading.Event)
    result: dict | None = None


class JobBroker:
    """Hands each submitted job to exactly one browser poll and returns its result to the submitter."""

    def __init__(self):
        self._jobs: dict[str, _Job] = {}
        self._lock = threading.Lock()
        self._unclaimed: queue.Queue[str] = queue.Queue()

    def submit(self, request: dict, timeout: float) -> dict:
        """Block until a browser completes the job. Raises JobTimeout."""
        job_id = uuid.uuid4().hex
        job = _Job(request)
        with self._lock:
            self._jobs[job_id] = job
        self._unclaimed.put(job_id)
        finished = job.done.wait(timeout)
        with self._lock:
            del self._jobs[job_id]
        if not finished:
            raise JobTimeout
        return job.result

    def claim(self, wait: float) -> dict | None:
        """Block up to `wait` seconds for the next job nobody has taken yet."""
        deadline = time.monotonic() + wait
        while True:
            try:
                job_id = self._unclaimed.get(timeout=max(0.0, deadline - time.monotonic()))
            except queue.Empty:
                return None
            with self._lock:
                job = self._jobs.get(job_id)
            # A job whose submitter already timed out is skipped.
            if job is not None:
                return {"job_id": job_id, **job.request}

    def complete(self, job_id: str, result: dict) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
        if job is None:
            return False
        job.result = result
        job.done.set()
        return True


@dataclass(frozen=True)
class BridgeConfig:
    job_timeout: float = 120.0  # how long an API caller waits for the browser
    poll_wait: float = 25.0     # how long /api/pending is held open


class BadRequest(Exception):
    def __init__(self, status: HTTPStatus, message: str):
        super().__init__(message)
        self.status = status


def parse_completion_request(body: dict) -> dict:
    """Validate an OpenAI chat completion request into a job for the browser."""
    if body.get("stream"):
        raise BadRequest(HTTPStatus.BAD_REQUEST, "Streaming is not supported; send stream=false")
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise BadRequest(HTTPStatus.BAD_REQUEST, "messages must be a non-empty array")
    for message in messages:
        if (not isinstance(message, dict) or message.get("role") not in CHAT_ROLES
                or not isinstance(message.get("content"), str)):
            raise BadRequest(HTTPStatus.BAD_REQUEST,
                             "each message needs a role of system, user or assistant and a string content")
    max_tokens = body.get("max_tokens", DEFAULT_MAX_TOKENS)
    if type(max_tokens) is not int or max_tokens <= 0:
        raise BadRequest(HTTPStatus.BAD_REQUEST, "max_tokens must be a positive integer")
    mode = body.get("mode", "auto")
    if mode not in ROUTING_MODES:
        raise BadRequest(HTTPStatus.BAD_REQUEST, "mode must be auto, p2p or local")
    model = body.get("model", "")
    if not isinstance(model, str):
        raise BadRequest(HTTPStatus.BAD_REQUEST, "model must be a string")
    return {
        "messages": [{"role": m["role"], "content": m["content"]} for m in messages],
        "max_tokens": max_tokens,
        "model": model,
        "mode": mode,
    }


class Handler(http.server.SimpleHTTPRequestHandler):
    broker: JobBroker
    config: BridgeConfig

    def end_headers(self):
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "credentialless")
        super().end_headers()

    def do_GET(self):
        if not self._host_is_local():
            return
        path = urlsplit(self.path).path
        if path == "/api/pending":
            self._handle_pending()
        elif path == "/api/system":
            self._send_json(HTTPStatus.OK, get_system_stats())
        elif self._rewrite_to_public_path(path):
            super().do_GET()
        else:
            self.send_error(HTTPStatus.NOT_FOUND)

    def do_HEAD(self):
        if not self._host_is_local():
            return
        if self._rewrite_to_public_path(urlsplit(self.path).path):
            super().do_HEAD()
        else:
            self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self):
        if not self._host_is_local():
            return
        handlers = {"/v1/chat/completions": self._handle_chat_completions, "/api/result": self._handle_result}
        handler = handlers.get(urlsplit(self.path).path)
        if handler is None:
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        try:
            handler(self._read_json())
        except BadRequest as e:
            self._send_error_json(e.status, str(e), "invalid_request_error")

    def _host_is_local(self) -> bool:
        host = self.headers.get("Host", "")
        hostname = host.rsplit(":", 1)[0] if not host.endswith("]") else host
        if hostname in LOCAL_HOSTNAMES:
            return True
        self.send_error(HTTPStatus.FORBIDDEN, "This server only answers requests addressed to localhost")
        return False

    def _rewrite_to_public_path(self, path: str) -> bool:
        """Point self.path at the allowlisted file for `path`; False if there is none."""
        normalized = posixpath.normpath(unquote(path))
        if path.endswith("/") and normalized != "/":
            normalized += "/"
        if normalized in PUBLIC_FILES:
            self.path = PUBLIC_FILES[normalized]
            return True
        if normalized.startswith(PUBLIC_DIRS) and not normalized.endswith("/"):
            self.path = normalized
            return True
        return False

    def _read_json(self) -> dict:
        # Requiring JSON forces a CORS preflight, which this server never approves,
        # so pages on other origins cannot submit jobs or results.
        if self.headers.get_content_type() != "application/json":
            raise BadRequest(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "Content-Type must be application/json")
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            raise BadRequest(HTTPStatus.LENGTH_REQUIRED, "Content-Length is required") from None
        if not 0 < length <= MAX_BODY_BYTES:
            raise BadRequest(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, f"Body must be 1 to {MAX_BODY_BYTES} bytes")
        try:
            body = json.loads(self.rfile.read(length))
        except (json.JSONDecodeError, UnicodeDecodeError):
            raise BadRequest(HTTPStatus.BAD_REQUEST, "Body is not valid JSON") from None
        if not isinstance(body, dict):
            raise BadRequest(HTTPStatus.BAD_REQUEST, "Body must be a JSON object")
        return body

    def _send_json(self, status: HTTPStatus, data: dict):
        body = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_error_json(self, status: HTTPStatus, message: str, kind: str):
        self._send_json(status, {"error": {"message": message, "type": kind}})

    def _handle_chat_completions(self, body: dict):
        job = parse_completion_request(body)
        try:
            result = self.broker.submit(job, self.config.job_timeout)
        except JobTimeout:
            self._send_error_json(HTTPStatus.GATEWAY_TIMEOUT,
                                  "No result from the browser in time. Is the Sidecar tab open?", "timeout")
            return
        if "error" in result:
            self._send_error_json(HTTPStatus.SERVICE_UNAVAILABLE, result["error"], "inference_error")
            return
        usage = result["usage"]
        self._send_json(HTTPStatus.OK, {
            "id": f"chatcmpl-{uuid.uuid4().hex}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": job["model"] or "local",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": result["text"]},
                "finish_reason": "stop",
            }],
            "usage": {**usage, "total_tokens": usage["prompt_tokens"] + usage["completion_tokens"]},
            "sidecar": result["route"],
        })

    def _handle_pending(self):
        job = self.broker.claim(self.config.poll_wait)
        if job is None:
            self.send_response(HTTPStatus.NO_CONTENT)
            self.end_headers()
        else:
            self._send_json(HTTPStatus.OK, job)

    def _handle_result(self, body: dict):
        job_id = body.get("job_id")
        if not isinstance(job_id, str):
            raise BadRequest(HTTPStatus.BAD_REQUEST, "job_id must be a string")
        if not self.broker.complete(job_id, parse_job_result(body)):
            raise BadRequest(HTTPStatus.NOT_FOUND, "Job not found; it may have timed out")
        self._send_json(HTTPStatus.OK, {"ok": True})


def _is_token_count(value) -> bool:
    return type(value) is int and value >= 0


def parse_job_result(body: dict) -> dict:
    """Validate what the browser posts to /api/result."""
    if isinstance(body.get("error"), str):
        return {"error": body["error"]}
    usage, route = body.get("usage"), body.get("route")
    valid = (
        isinstance(body.get("text"), str)
        and isinstance(usage, dict)
        and _is_token_count(usage.get("prompt_tokens"))
        and _is_token_count(usage.get("completion_tokens"))
        and isinstance(route, dict)
    )
    if not valid:
        raise BadRequest(HTTPStatus.BAD_REQUEST, "result needs text, usage token counts and route, or an error")
    return {
        "text": body["text"],
        "usage": {"prompt_tokens": usage["prompt_tokens"], "completion_tokens": usage["completion_tokens"]},
        "route": route,
    }


# ---- System stats for the Metrics view ----
_cpu_lock = threading.Lock()
_prev_cpu: tuple[int, int] | None = None


def _read_proc_stat() -> tuple[int, int] | None:
    """Aggregate (idle, total) CPU times; None where /proc is unavailable (macOS, Windows)."""
    try:
        with open("/proc/stat") as f:
            times = [int(x) for x in f.readline().split()[1:]]
    except FileNotFoundError:
        return None
    return times[3] + (times[4] if len(times) > 4 else 0), sum(times)  # idle + iowait


def _cpu_percent() -> float | None:
    """CPU usage since the previous call; None on the first call or without /proc."""
    global _prev_cpu
    sample = _read_proc_stat()
    with _cpu_lock:
        previous, _prev_cpu = _prev_cpu, sample
    if sample is None or previous is None:
        return None
    d_idle, d_total = sample[0] - previous[0], sample[1] - previous[1]
    return round((1.0 - d_idle / d_total) * 100, 1) if d_total else 0.0


def _mem_info() -> dict | None:
    try:
        with open("/proc/meminfo") as f:
            info = {name.rstrip(":"): int(value) * 1024  # kB -> bytes
                    for name, value, *_ in (line.split() for line in f)}
    except FileNotFoundError:
        return None
    total = info["MemTotal"]
    available = info.get("MemAvailable", info["MemFree"])
    used = total - available
    return {"total": total, "used": used, "available": available, "percent": round(used / total * 100, 1)}


def _gpu_info() -> list[dict] | None:
    """NVIDIA GPU stats; None when nvidia-smi is missing or fails."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu",
             "--format=csv,noheader,nounits"],
            timeout=3, stderr=subprocess.DEVNULL, text=True,
        )
    except (FileNotFoundError, subprocess.SubprocessError):
        return None
    gpus = []
    for line in out.strip().splitlines():
        name, utilization, used, total, temperature = (part.strip() for part in line.split(","))
        gpus.append({
            "name": name,
            "utilization_percent": float(utilization),
            "memory_used_mb": float(used),
            "memory_total_mb": float(total),
            "memory_percent": round(float(used) / float(total) * 100, 1) if float(total) else 0,
            "temperature_c": float(temperature),
        })
    return gpus


def get_system_stats() -> dict:
    stats = {
        "platform": platform.platform(),
        "cpu_cores": os.cpu_count(),
        "cpu_percent": _cpu_percent(),
        "load_avg": [round(x, 2) for x in os.getloadavg()] if hasattr(os, "getloadavg") else None,
    }
    if (mem := _mem_info()) is not None:
        stats["memory"] = mem
    if gpu := _gpu_info():
        stats["gpu"] = gpu
    return stats


def create_server(host: str, port: int, config: BridgeConfig = BridgeConfig()) -> http.server.ThreadingHTTPServer:
    handler = type("SidecarHandler", (Handler,), {"broker": JobBroker(), "config": config})
    return http.server.ThreadingHTTPServer((host, port), functools.partial(handler, directory=str(APP_DIR)))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("port", nargs="?", type=int, default=8000)
    parser.add_argument("--host", default="127.0.0.1",
                        help="interface to bind (default: loopback only; containers need 0.0.0.0)")
    args = parser.parse_args()
    server = create_server(args.host, args.port)
    url = f"http://localhost:{args.port}"
    print(f"""
  Sidecar server on {url}
  ─────────────────────────────────────────
  App:  {url}
  API:  POST {url}/v1/chat/completions

  The browser tab must be open with a model loaded for
  the API to work (it routes requests to the browser).

  curl {url}/v1/chat/completions \\
    -H "Content-Type: application/json" \\
    -d '{{"messages":[{{"role":"user","content":"Hello!"}}]}}'
""")
    server.serve_forever()


if __name__ == "__main__":
    main()

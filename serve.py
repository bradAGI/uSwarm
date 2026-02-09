"""Dev server with COOP/COEP headers and OpenAI-compatible API bridge.

The /v1/chat/completions endpoint queues requests for the browser's wllama
inference engine. The browser polls /api/pending and posts results to /api/result.
"""
import http.server
import json
import os
import platform
import subprocess
import threading
import time
import uuid

# Thread-safe request queue: job_id -> {request, event, result}
jobs = {}
jobs_lock = threading.Lock()
JOB_TIMEOUT = 120  # seconds

# Download progress tracking: download_id -> {loaded, total, status, error}
downloads = {}
downloads_lock = threading.Lock()


class Handler(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "credentialless")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        super().end_headers()

    def do_OPTIONS(self):
        self.send_response(204)
        self.end_headers()

    def do_POST(self):
        if self.path == "/v1/chat/completions":
            self._handle_chat_completions()
        elif self.path == "/api/result":
            self._handle_result()
        elif self.path == "/api/import":
            self._handle_import()
        elif self.path == "/api/import-path":
            self._handle_import_path()
        elif self.path == "/api/download":
            self._handle_download()
        else:
            self.send_response(404)
            self.end_headers()

    def do_GET(self):
        if self.path == "/api/pending":
            self._handle_pending()
        elif self.path == "/api/system":
            self._handle_system()
        elif self.path.startswith("/api/file/"):
            self._handle_serve_file()
        elif self.path.startswith("/api/download-progress/"):
            self._handle_download_progress()
        else:
            super().do_GET()

    def _handle_import(self):
        """Accept file upload, hash it, save to _imports/, return metadata."""
        import hashlib
        length = int(self.headers.get("Content-Length", 0))
        filename = self.headers.get("X-Filename", "model.gguf")
        if length == 0:
            self._json_response(400, {"error": "Empty upload"})
            return
        imports_dir = os.path.join(os.getcwd(), "_imports")
        os.makedirs(imports_dir, exist_ok=True)
        sha1 = hashlib.sha1()
        tmp_path = os.path.join(imports_dir, f"tmp_{uuid.uuid4().hex}")
        try:
            remaining = length
            with open(tmp_path, "wb") as f:
                while remaining > 0:
                    chunk = self.rfile.read(min(remaining, 1024 * 1024))
                    if not chunk:
                        break
                    sha1.update(chunk)
                    f.write(chunk)
                    remaining -= len(chunk)
            infohash = sha1.hexdigest()
            final_path = os.path.join(imports_dir, infohash)
            os.replace(tmp_path, final_path)
            self._json_response(200, {
                "infohash": infohash,
                "name": filename,
                "size": length,
            })
        except Exception as e:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            self._json_response(500, {"error": str(e)})

    def _handle_import_path(self):
        """Read a file by path on the server, hash it, save to _imports/."""
        import hashlib
        try:
            body = self._read_body()
        except Exception:
            self._json_response(400, {"error": "Invalid JSON"})
            return
        file_path = body.get("path", "").strip()
        if not file_path:
            self._json_response(400, {"error": "No path provided"})
            return
        # Convert Windows paths to WSL paths if needed
        if len(file_path) >= 2 and file_path[1] == ':':
            drive = file_path[0].lower()
            file_path = f"/mnt/{drive}" + file_path[2:].replace("\\", "/")
        if not os.path.isfile(file_path):
            self._json_response(404, {"error": f"File not found: {file_path}"})
            return
        filename = os.path.basename(file_path)
        file_size = os.path.getsize(file_path)
        imports_dir = os.path.join(os.getcwd(), "_imports")
        os.makedirs(imports_dir, exist_ok=True)
        sha1 = hashlib.sha1()
        try:
            with open(file_path, "rb") as f:
                while True:
                    chunk = f.read(1024 * 1024)
                    if not chunk:
                        break
                    sha1.update(chunk)
            infohash = sha1.hexdigest()
            # Symlink instead of copy to save space
            link_path = os.path.join(imports_dir, infohash)
            if not os.path.exists(link_path):
                try:
                    os.symlink(os.path.abspath(file_path), link_path)
                except OSError:
                    import shutil
                    shutil.copy2(file_path, link_path)
            self._json_response(200, {
                "infohash": infohash,
                "name": filename,
                "size": file_size,
            })
        except Exception as e:
            self._json_response(500, {"error": str(e)})

    def _handle_download(self):
        """Start async download, return download_id for progress polling."""
        try:
            body = self._read_body()
        except Exception:
            self._json_response(400, {"error": "Invalid JSON"})
            return
        url = body.get("url", "").strip()
        if not url:
            self._json_response(400, {"error": "No URL provided"})
            return
        filename = body.get("filename") or url.split("/")[-1].split("?")[0] or "model.gguf"
        dl_id = str(uuid.uuid4())[:8]
        with downloads_lock:
            downloads[dl_id] = {"loaded": 0, "total": 0, "status": "downloading", "error": None, "infohash": None, "name": filename, "size": 0}
        t = threading.Thread(target=self._do_download, args=(dl_id, url, filename), daemon=True)
        t.start()
        self._json_response(200, {"download_id": dl_id})

    @staticmethod
    def _do_download(dl_id, url, filename):
        import hashlib
        import urllib.request
        imports_dir = os.path.join(os.getcwd(), "_imports")
        os.makedirs(imports_dir, exist_ok=True)
        sha1 = hashlib.sha1()
        tmp_path = os.path.join(imports_dir, f"tmp_{dl_id}")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "ModelTorrent/2.0"})
            with urllib.request.urlopen(req, timeout=600) as resp:
                total = int(resp.headers.get("Content-Length", 0))
                with downloads_lock:
                    downloads[dl_id]["total"] = total
                loaded = 0
                with open(tmp_path, "wb") as f:
                    while True:
                        chunk = resp.read(1024 * 1024)
                        if not chunk:
                            break
                        sha1.update(chunk)
                        f.write(chunk)
                        loaded += len(chunk)
                        with downloads_lock:
                            downloads[dl_id]["loaded"] = loaded
            infohash = sha1.hexdigest()
            actual_size = os.path.getsize(tmp_path)
            final_path = os.path.join(imports_dir, infohash)
            os.replace(tmp_path, final_path)
            with downloads_lock:
                downloads[dl_id].update({"status": "done", "infohash": infohash, "name": filename, "size": actual_size})
        except Exception as e:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            with downloads_lock:
                downloads[dl_id].update({"status": "error", "error": str(e)})

    def _handle_download_progress(self):
        dl_id = self.path.split("/api/download-progress/")[-1].split("?")[0]
        with downloads_lock:
            info = downloads.get(dl_id)
        if not info:
            self._json_response(404, {"error": "Unknown download"})
            return
        self._json_response(200, info)

    def _handle_serve_file(self):
        """Serve an imported file: GET /api/file/<infohash>"""
        infohash = self.path.split("/api/file/")[-1].split("?")[0].split("/")[0]
        filepath = os.path.join(os.getcwd(), "_imports", infohash)
        if not os.path.isfile(filepath):
            self.send_response(404)
            self.end_headers()
            return
        size = os.path.getsize(filepath)
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(size))
        self.end_headers()
        with open(filepath, "rb") as f:
            while True:
                chunk = f.read(1024 * 1024)
                if not chunk:
                    break
                self.wfile.write(chunk)

    def _read_body(self):
        length = int(self.headers.get("Content-Length", 0))
        return json.loads(self.rfile.read(length)) if length else {}

    def _json_response(self, code, data):
        body = json.dumps(data).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body)

    def _handle_chat_completions(self):
        """OpenAI-compatible endpoint — queues for browser inference."""
        try:
            req = self._read_body()
        except Exception:
            self._json_response(400, {"error": "Invalid JSON"})
            return

        messages = req.get("messages", [])
        prompt = "\n".join(
            f"{m.get('role', 'user')}: {m.get('content', '')}" for m in messages
        )
        if not prompt:
            self._json_response(400, {"error": "No messages provided"})
            return

        job_id = str(uuid.uuid4())
        event = threading.Event()
        job = {
            "prompt": prompt,
            "max_tokens": req.get("max_tokens", 256),
            "model": req.get("model", ""),
            "mode": req.get("mode", "auto"),
            "event": event,
            "result": None,
            "created": time.time(),
        }

        with jobs_lock:
            jobs[job_id] = job

        self.log_message("Queued job %s, waiting for browser...", job_id[:8])

        # Block until browser returns result or timeout
        if not event.wait(timeout=JOB_TIMEOUT):
            with jobs_lock:
                jobs.pop(job_id, None)
            self._json_response(504, {"error": "Inference timeout — is the browser running?"})
            return

        result = job["result"]
        with jobs_lock:
            jobs.pop(job_id, None)

        if "error" in result:
            self._json_response(500, {"error": result["error"]})
            return

        # OpenAI-compatible response
        self._json_response(200, {
            "id": f"chatcmpl-{job_id[:8]}",
            "object": "chat.completion",
            "model": req.get("model", "local"),
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": result.get("text", "")},
                "finish_reason": "stop",
            }],
            "usage": result.get("usage", {}),
        })

    def _handle_pending(self):
        """Browser polls this to get queued inference requests."""
        with jobs_lock:
            # Clean up expired jobs
            now = time.time()
            expired = [k for k, v in jobs.items() if now - v["created"] > JOB_TIMEOUT]
            for k in expired:
                jobs[k]["event"].set()
                jobs.pop(k)

            # Return first pending job
            for job_id, job in jobs.items():
                if job["result"] is None:
                    self._json_response(200, {
                        "job_id": job_id,
                        "prompt": job["prompt"],
                        "max_tokens": job["max_tokens"],
                        "model": job["model"],
                        "mode": job["mode"],
                    })
                    return

        self._json_response(200, {})

    def _handle_result(self):
        """Browser posts inference results here."""
        try:
            data = self._read_body()
        except Exception:
            self._json_response(400, {"error": "Invalid JSON"})
            return

        job_id = data.get("job_id")
        with jobs_lock:
            job = jobs.get(job_id)
        if not job:
            self._json_response(404, {"error": "Job not found"})
            return

        job["result"] = data
        job["event"].set()
        self._json_response(200, {"ok": True})

    def _handle_system(self):
        self._json_response(200, get_system_stats())


# ---- CPU tracking (needs two samples to compute %) ----
_prev_cpu = None


def _read_proc_stat():
    """Read aggregate CPU times from /proc/stat."""
    try:
        with open("/proc/stat") as f:
            parts = f.readline().split()
        times = list(map(int, parts[1:]))
        idle = times[3] + (times[4] if len(times) > 4 else 0)  # idle + iowait
        total = sum(times)
        return idle, total
    except Exception:
        return None, None


def _cpu_percent():
    """Return CPU usage % since last call (or None on first call / unsupported OS)."""
    global _prev_cpu
    idle, total = _read_proc_stat()
    if idle is None:
        return None
    if _prev_cpu is None:
        _prev_cpu = (idle, total)
        return None
    prev_idle, prev_total = _prev_cpu
    _prev_cpu = (idle, total)
    d_total = total - prev_total
    d_idle = idle - prev_idle
    if d_total == 0:
        return 0.0
    return round((1.0 - d_idle / d_total) * 100, 1)


def _mem_info():
    """Read memory stats from /proc/meminfo."""
    try:
        info = {}
        with open("/proc/meminfo") as f:
            for line in f:
                parts = line.split()
                if parts[0].rstrip(":") in ("MemTotal", "MemAvailable", "MemFree"):
                    info[parts[0].rstrip(":")] = int(parts[1]) * 1024  # kB -> bytes
        total = info.get("MemTotal", 0)
        avail = info.get("MemAvailable", info.get("MemFree", 0))
        used = total - avail
        pct = round(used / total * 100, 1) if total else 0
        return {"total": total, "used": used, "available": avail, "percent": pct}
    except Exception:
        return None


def _gpu_info():
    """Try nvidia-smi for GPU stats."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu",
             "--format=csv,noheader,nounits"],
            timeout=3, stderr=subprocess.DEVNULL,
        ).decode().strip()
        gpus = []
        for line in out.split("\n"):
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 5:
                gpus.append({
                    "name": parts[0],
                    "utilization_percent": float(parts[1]),
                    "memory_used_mb": float(parts[2]),
                    "memory_total_mb": float(parts[3]),
                    "memory_percent": round(float(parts[2]) / float(parts[3]) * 100, 1) if float(parts[3]) else 0,
                    "temperature_c": float(parts[4]),
                })
        return gpus
    except Exception:
        return None


def get_system_stats():
    stats = {
        "platform": platform.platform(),
        "cpu_cores": os.cpu_count(),
        "cpu_percent": _cpu_percent(),
    }
    try:
        load = os.getloadavg()
        stats["load_avg"] = [round(x, 2) for x in load]
    except (OSError, AttributeError):
        stats["load_avg"] = None
    mem = _mem_info()
    if mem:
        stats["memory"] = mem
    gpu = _gpu_info()
    if gpu:
        stats["gpu"] = gpu
    return stats


class ThreadedServer(http.server.HTTPServer):
    """Handle each request in a new thread so /v1/chat/completions can block."""
    def process_request(self, request, client_address):
        t = threading.Thread(target=self.process_request_thread, args=(request, client_address))
        t.daemon = True
        t.start()

    def process_request_thread(self, request, client_address):
        try:
            self.finish_request(request, client_address)
        except Exception:
            self.handle_error(request, client_address)
        finally:
            self.shutdown_request(request)


if __name__ == "__main__":
    import sys
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    print(f"\n  Sidecar server on http://localhost:{port}")
    print(f"  ─────────────────────────────────────────")
    print(f"  App:  http://localhost:{port}")
    print(f"  API:  POST http://localhost:{port}/v1/chat/completions")
    print(f"")
    print(f"  The browser tab must be open with a model loaded for")
    print(f"  the API to work (it routes requests to the browser).")
    print(f"")
    print(f"  Tip: Install the PWA from the browser for offline use.")
    print(f"       The API bridge only needs this server running.")
    print(f"")
    print(f'  curl http://localhost:{port}/v1/chat/completions \\')
    print(f'    -H "Content-Type: application/json" \\')
    print(f'    -d \'{{"messages":[{{"role":"user","content":"Hello!"}}]}}\'\n')
    ThreadedServer(("", port), Handler).serve_forever()

"""serve.py: the job broker on its own, then the real server over HTTP."""
import http.client
import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from serve import BadRequest, BridgeConfig, JobBroker, JobTimeout, parse_job_result

NO_WAIT = BridgeConfig(job_timeout=30, poll_wait=0)
CHAT = {"messages": [{"role": "user", "content": "Hello"}]}
RESULT = {"text": "Hi there", "usage": {"prompt_tokens": 3, "completion_tokens": 2},
          "route": {"mode": "local", "peer": None, "latency_ms": 12}}


def call(address, method, path, body=None, headers=None):
    connection = http.client.HTTPConnection(*address, timeout=30)
    payload = json.dumps(body) if body is not None else None
    default = {"Content-Type": "application/json"} if body is not None else {}
    connection.request(method, path, payload, {**default, **(headers or {})})
    response = connection.getresponse()
    raw = response.read()
    connection.close()
    is_json = response.headers.get_content_type() == "application/json"
    return response.status, (json.loads(raw) if is_json else raw), response.headers


def take_job(address):
    """Play the browser tab: poll until a job arrives."""
    while True:
        status, job, _ = call(address, "GET", "/api/pending")
        if status == 200:
            return job


# ---- JobBroker ----

def test_broker_gives_each_job_to_one_claimer_and_returns_its_result():
    broker = JobBroker()
    with ThreadPoolExecutor() as pool:
        submitted = pool.submit(broker.submit, {"n": 1}, 30)
        job = broker.claim(wait=30)
        assert job["n"] == 1
        assert broker.claim(wait=0) is None
        assert broker.complete(job["job_id"], {"text": "done"})
        assert submitted.result(timeout=30) == {"text": "done"}


def test_broker_times_out_and_never_hands_out_the_abandoned_job():
    broker = JobBroker()
    with pytest.raises(JobTimeout):
        broker.submit({"n": 1}, timeout=0)
    assert broker.claim(wait=0) is None
    assert not broker.complete("no-such-job", {"text": "late"})


@pytest.mark.parametrize("body", [
    {},
    {"text": "hi"},
    {"text": "hi", "usage": {"prompt_tokens": 1, "completion_tokens": 1}},
    {"text": 5, "usage": {"prompt_tokens": 1, "completion_tokens": 1}, "route": {}},
    {"text": "hi", "usage": {"prompt_tokens": -1, "completion_tokens": 1}, "route": {}},
    {"text": "hi", "usage": {"prompt_tokens": 1.5, "completion_tokens": 1}, "route": {}},
    {"error": 404},
])
def test_malformed_browser_results_are_rejected(body):
    with pytest.raises(BadRequest):
        parse_job_result(body)


# ---- HTTP ----

@pytest.mark.parametrize("path", ["/", "/index.html", "/sw.js", "/lib/protocol.js", "/vendor/wllama/index.js"])
def test_app_files_are_served_cross_origin_isolated_and_without_cors(start_server, path):
    status, _, headers = call(start_server(), "GET", path)
    assert status == 200
    # SharedArrayBuffer (multi-threaded WASM) needs both headers.
    assert headers["Cross-Origin-Opener-Policy"] == "same-origin"
    assert headers["Cross-Origin-Embedder-Policy"] == "credentialless"
    assert "Access-Control-Allow-Origin" not in headers


@pytest.mark.parametrize("path", [
    "/.git/HEAD", "/.gitignore", "/serve.py", "/pyproject.toml", "/tests/test_server.py",
    "/wllama/esm/index.js", "/wllama/package.json", "/lib/", "/lib/../serve.py", "/lib/%2e%2e/serve.py", "/lib/..%2fserve.py",
    "//serve.py", "/index.html/../serve.py",
])
def test_nothing_outside_the_app_is_served(start_server, path):
    status, _, _ = call(start_server(), "GET", path)
    assert status == 404


@pytest.mark.parametrize("method,path,body", [("GET", "/", None), ("GET", "/api/pending", None),
                                              ("POST", "/v1/chat/completions", CHAT)])
def test_requests_not_addressed_to_localhost_are_refused(start_server, method, path, body):
    status, _, _ = call(start_server(NO_WAIT), method, path, body, {"Host": "attacker.example"})
    assert status == 403


def test_completion_round_trip_through_the_browser_bridge(start_server):
    address = start_server(BridgeConfig(job_timeout=30, poll_wait=30))
    request = {**CHAT, "model": "tiny", "max_tokens": 16, "mode": "local"}
    with ThreadPoolExecutor() as pool:
        completion = pool.submit(call, address, "POST", "/v1/chat/completions", request)
        job = take_job(address)
        assert {k: job[k] for k in request} == request
        assert call(address, "POST", "/api/result", {"job_id": job["job_id"], **RESULT})[0] == 200
        status, body, _ = completion.result(timeout=30)

    assert status == 200
    assert body["choices"][0]["message"] == {"role": "assistant", "content": "Hi there"}
    assert body["usage"] == {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}
    assert body["model"] == "tiny"
    assert body["sidecar"] == RESULT["route"]


def test_a_job_is_handed_to_only_one_poll(start_server):
    address = start_server(NO_WAIT)
    with ThreadPoolExecutor() as pool:
        completion = pool.submit(call, address, "POST", "/v1/chat/completions", CHAT)
        job = take_job(address)
        assert call(address, "GET", "/api/pending")[0] == 204
        call(address, "POST", "/api/result", {"job_id": job["job_id"], **RESULT})
        assert completion.result(timeout=30)[0] == 200


def test_browser_side_failure_reaches_the_api_caller(start_server):
    address = start_server(NO_WAIT)
    with ThreadPoolExecutor() as pool:
        completion = pool.submit(call, address, "POST", "/v1/chat/completions", CHAT)
        job = take_job(address)
        call(address, "POST", "/api/result", {"job_id": job["job_id"], "error": "No model loaded"})
        status, body, _ = completion.result(timeout=30)
    assert status == 503
    assert body["error"]["message"] == "No model loaded"


def test_completion_times_out_without_a_browser_and_rejects_the_late_result(start_server):
    address = start_server(BridgeConfig(job_timeout=0, poll_wait=0))
    status, body, _ = call(address, "POST", "/v1/chat/completions", CHAT)
    assert status == 504
    assert body["error"]["type"] == "timeout"
    assert call(address, "GET", "/api/pending")[0] == 204
    assert call(address, "POST", "/api/result", {"job_id": "0" * 32, **RESULT})[0] == 404


@pytest.mark.parametrize("body", [
    {},
    {"messages": []},
    {"messages": "Hello"},
    {"messages": [{"role": "user"}]},
    {"messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]},
    {"messages": [{"role": "tool", "content": "hi"}]},
    {**CHAT, "max_tokens": 0},
    {**CHAT, "max_tokens": "many"},
    {**CHAT, "max_tokens": True},
    {**CHAT, "mode": "remote"},
    {**CHAT, "model": 7},
    {**CHAT, "stream": True},
])
def test_invalid_completion_requests_are_rejected_before_queuing(start_server, body):
    address = start_server(NO_WAIT)
    status, response, _ = call(address, "POST", "/v1/chat/completions", body)
    assert status == 400
    assert response["error"]["type"] == "invalid_request_error"
    assert call(address, "GET", "/api/pending")[0] == 204


def test_cross_site_form_posts_cannot_queue_jobs(start_server):
    """A page on another origin can only send 'simple' content types without a preflight."""
    address = start_server(NO_WAIT)
    for content_type in ["text/plain", "application/x-www-form-urlencoded"]:
        status, _, _ = call(address, "POST", "/v1/chat/completions", CHAT, {"Content-Type": content_type})
        assert status == 415
    assert call(address, "GET", "/api/pending")[0] == 204
    assert call(address, "OPTIONS", "/v1/chat/completions")[0] == 501


def test_system_stats_report_the_host(start_server):
    status, stats, _ = call(start_server(), "GET", "/api/system")
    assert status == 200
    assert stats["cpu_cores"] >= 1

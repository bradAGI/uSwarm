"""The headless node: a real inference server behind it, a real browser peer in front of it."""
import hashlib
import json
import platform
import re
import socket
import subprocess
import sys

import pytest
from playwright.sync_api import Page, expect
from test_ui import BALANCES, LOAD_TIMEOUT_MS, MODEL, STORED_MODELS, open_app, open_view

ROOT = MODEL.parent.parent.parent


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


MLX_MODEL = "mlx-community/SmolLM-135M-Instruct-4bit"
needs_apple_silicon = pytest.mark.skipif(
    (sys.platform, platform.machine()) != ("darwin", "arm64"), reason="MLX runs only on Apple Silicon")


def serve_until_ready(command, ready_text):
    """Start an inference server and block until its log says it accepts requests."""
    server = subprocess.Popen(command, stderr=subprocess.PIPE, stdout=subprocess.DEVNULL, text=True)
    for line in server.stderr:
        if ready_text in line:
            return server
    raise RuntimeError(f"{command[0]} exited before it was ready")


ENGINES = {
    "llama-server": lambda port: (
        ["llama-server", "-m", str(MODEL), "--host", "127.0.0.1", "--port", str(port)], "listening on", str(MODEL)),
    "mlx": lambda port: (
        ["mlx_lm.server", "--model", MLX_MODEL, "--host", "127.0.0.1", "--port", str(port)], "Starting httpd", MLX_MODEL),
}


@pytest.fixture(params=["llama-server", pytest.param("mlx", marks=needs_apple_silicon)])
def engine(request):
    """An OpenAI-compatible engine a user might run; yields (base URL, model name)."""
    port = free_port()
    command, ready_text, model = ENGINES[request.param](port)
    server = serve_until_ready(command, ready_text)
    yield f"http://127.0.0.1:{port}/v1", model
    server.terminate()
    server.wait()


@pytest.fixture
def inference_server():
    port = free_port()
    command, ready_text, _ = ENGINES["llama-server"](port)
    server = serve_until_ready(command, ready_text)
    yield f"http://127.0.0.1:{port}/v1"
    server.terminate()
    server.wait()


def start_node(tmp_path, tracker_url, upstream, model, *extra):
    return subprocess.Popen(
        ["node", "server/node.js", "--upstream", upstream, "--model", model, "--trackers", tracker_url,
         "--data-dir", str(tmp_path), "--nickname", "headless", *extra],
        cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


def test_browser_peer_gets_an_answer_from_a_headless_node(page: Page, start_server, tracker_url, engine, tmp_path):
    upstream, model = engine
    node = start_node(tmp_path, tracker_url, upstream, model)
    try:
        ready = json.loads(node.stdout.readline())
        assert ready["event"] == "ready"

        _, port = start_server()
        tracker_setting = json.dumps(json.dumps({"trackers": tracker_url}))
        page.add_init_script(f"localStorage.setItem('mt_settings', {tracker_setting})")
        open_app(page, f"http://localhost:{port}")
        open_view(page, "chat")
        option = page.locator(f'#chat-model option[value="{ready["model_id"]}"]')
        expect(option).to_be_attached(timeout=LOAD_TIMEOUT_MS)
        page.locator("#chat-model").select_option(ready["model_id"])
        page.locator("#chat-max-tokens").fill("12")
        page.locator("#chat-prompt").fill("Once upon a time")
        page.locator("#chat-prompt").press("Enter")

        served = json.loads(node.stdout.readline())
        expect(page.locator("#ratio")).to_contain_text(re.compile(r"↓[1-9]"), timeout=LOAD_TIMEOUT_MS)
        [owed] = page.evaluate(BALANCES)
    finally:
        node.terminate()
        node.wait()

    # The browser and the node book the same credits against each other's key-derived id.
    assert served["event"] == "served"
    assert owed["peer_id"] == ready["peer_id"]
    assert owed["served_tokens"] == served["credits"] > 0
    assert json.loads((tmp_path / "ledger.json").read_text()) == {served["peer_id"]: served["credits"]}
    history = page.evaluate("JSON.parse(localStorage.getItem('mt_chat_history'))")
    assert [m["role"] for m in history] == ["user", "assistant"]


def test_node_refuses_to_start_for_a_model_the_engine_does_not_serve(tracker_url, inference_server, tmp_path):
    node = start_node(tmp_path, tracker_url, inference_server, "not-a-model")
    _, errors = node.communicate(timeout=60)
    assert node.returncode == 1
    assert "does not serve" in errors


def test_browser_peer_downloads_a_model_file_the_node_seeds_from_disk(page: Page, start_server, tracker_url, inference_server, tmp_path):
    node = start_node(tmp_path, tracker_url, inference_server, str(MODEL), "--seed", str(MODEL))
    try:
        [shared] = json.loads(node.stdout.readline())["shared"]

        _, port = start_server()
        tracker_setting = json.dumps(json.dumps({"trackers": tracker_url}))
        page.add_init_script(f"localStorage.setItem('mt_settings', {tracker_setting})")
        open_app(page, f"http://localhost:{port}")
        open_view(page, "models")
        page.locator(f'#discover-list [data-model-id="{shared["model_id"]}"] [data-action="download"]').click(timeout=LOAD_TIMEOUT_MS)
        expect(page.locator('#models-list [data-action="load"]')).to_be_enabled(timeout=LOAD_TIMEOUT_MS)
        stored = page.evaluate(STORED_MODELS)
    finally:
        node.terminate()
        node.wait()

    # The node and the browser derive the same id from the same bytes.
    assert hashlib.sha1(MODEL.read_bytes()).hexdigest() == shared["model_id"]
    assert [(m["model_id"], m["state"]) for m in stored["rows"]] == [(shared["model_id"], "READY")]
    assert stored["files"] == [shared["model_id"]]

"""The headless node: a real inference server behind it, a real browser peer in front of it."""
import json
import re
import socket
import subprocess

import pytest
from playwright.sync_api import Page, expect
from test_ui import BALANCES, LOAD_TIMEOUT_MS, MODEL, open_app, open_view

ROOT = MODEL.parent.parent.parent


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def inference_server():
    """llama-server standing in for whichever OpenAI-compatible engine a user runs."""
    port = free_port()
    server = subprocess.Popen(["llama-server", "-m", str(MODEL), "--host", "127.0.0.1", "--port", str(port)],
                              stderr=subprocess.PIPE, stdout=subprocess.DEVNULL, text=True)
    for line in server.stderr:
        if "listening on" in line:
            break
    yield f"http://127.0.0.1:{port}/v1"
    server.terminate()
    server.wait()


def start_node(tmp_path, tracker_url, upstream, model, *extra):
    return subprocess.Popen(
        ["node", "server/node.js", "--upstream", upstream, "--model", model, "--trackers", tracker_url,
         "--data-dir", str(tmp_path), "--nickname", "headless", *extra],
        cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


def test_browser_peer_gets_an_answer_from_a_headless_node(page: Page, start_server, tracker_url, inference_server, tmp_path):
    node = start_node(tmp_path, tracker_url, inference_server, str(MODEL))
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
        expect(page.locator("#sidebar-ratio")).to_contain_text(re.compile(r"↓[1-9]"), timeout=LOAD_TIMEOUT_MS)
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

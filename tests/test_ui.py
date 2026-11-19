"""Drives the real app in a browser against the real server, with a real (tiny) model."""
import json
import re
from pathlib import Path

import pytest
from playwright.sync_api import Browser, Page, expect

MODEL = Path(__file__).parent / "fixtures" / "stories260K.gguf"
CHAT = {"messages": [{"role": "user", "content": "Once upon a time"}], "max_tokens": 12}
LOAD_TIMEOUT_MS = 180_000

STORED_MODELS = """async () => {
  const open = indexedDB.open('Sidecar');
  const db = await new Promise((resolve, reject) => { open.onsuccess = () => resolve(open.result); open.onerror = () => reject(open.error); });
  const all = db.transaction('models').objectStore('models').getAll();
  const rows = await new Promise((resolve, reject) => { all.onsuccess = () => resolve(all.result); all.onerror = () => reject(all.error); });
  const root = await navigator.storage.getDirectory();
  const dir = await root.getDirectoryHandle('models', { create: true });
  const files = [];
  for await (const [name] of dir) files.push(name);
  return { rows, files };
}"""


BALANCES = """async () => {
  const open = indexedDB.open('Sidecar');
  const db = await new Promise((resolve, reject) => { open.onsuccess = () => resolve(open.result); open.onerror = () => reject(open.error); });
  const all = db.transaction('balances').objectStore('balances').getAll();
  return new Promise((resolve, reject) => { all.onsuccess = () => resolve(all.result); all.onerror = () => reject(all.error); });
}"""


def open_app(page: Page, base_url: str):
    page.goto(base_url)
    page.locator("#disclaimer-accept-btn").click()


@pytest.fixture
def app(page: Page, start_server):
    _, port = start_server()
    base_url = f"http://localhost:{port}"
    open_app(page, base_url)
    return base_url


def open_view(page: Page, view: str):
    page.locator(f'#nav button[data-view="{view}"]').click()


def import_model(page: Page) -> str:
    open_view(page, "models")
    page.locator("#gguf-file").set_input_files(MODEL)
    expect(page.locator("#models-list [data-model-id]")).to_have_count(1)
    return page.evaluate(STORED_MODELS)["rows"][0]["model_id"]


def import_and_load_model(page: Page):
    import_model(page)
    page.locator('#models-list [data-action="load"]').click()
    # The click handler switches the status to "info" synchronously; "ok" then means the load finished.
    expect(page.locator("#dl-status")).to_have_class("status-msg ok", timeout=LOAD_TIMEOUT_MS)
    assert page.evaluate(STORED_MODELS)["rows"][0]["state"] == "LOADED"


def model_choice(page: Page, model_id: str):
    return page.locator(f'#model-menu [data-model-id="{model_id}"]')


def send_chat(page: Page, model_id: str):
    open_view(page, "chat")
    expect(model_choice(page, model_id)).to_be_attached(timeout=LOAD_TIMEOUT_MS)
    page.locator("#chat-model").click()
    model_choice(page, model_id).click()
    page.locator("#chat-max-tokens").fill("12")
    page.locator("#chat-prompt").fill("Once upon a time")
    page.locator("#chat-prompt").press("Enter")


def new_peer(browser: Browser, base_url: str, **settings):
    """A page with its own storage, and so its own identity, started with the given settings."""
    page = browser.new_context().new_page()
    page.add_init_script(f"localStorage.setItem('mt_settings', {json.dumps(json.dumps(settings))})")
    open_app(page, base_url)
    return page


def test_api_reports_that_no_model_is_loaded(page: Page, app):
    response = page.request.post(f"{app}/v1/chat/completions", data=CHAT)
    assert response.status == 503
    assert "No model loaded" in response.json()["error"]["message"]


def test_imported_model_serves_chat_and_the_api_then_deletes_cleanly(page: Page, app):
    import_and_load_model(page)
    stored = page.evaluate(STORED_MODELS)
    model_id = stored["rows"][0]["model_id"]
    assert stored["rows"][0]["size_bytes"] == MODEL.stat().st_size
    assert stored["files"] == [model_id]

    # Two chat messages sent back to back and an API call all share one engine.
    open_view(page, "chat")
    page.locator("#chat-max-tokens").fill("12")
    for prompt in ["Once upon a time", "The little dog"]:
        page.locator("#chat-prompt").fill(prompt)
        page.locator("#chat-prompt").press("Enter")
    response = page.request.post(f"{app}/v1/chat/completions", data={**CHAT, "model": model_id})

    assert response.status == 200, response.text()
    completion = response.json()
    assert completion["usage"]["completion_tokens"] > 0
    assert completion["usage"]["prompt_tokens"] > 0
    assert completion["sidecar"]["mode"] == "local"
    assert isinstance(completion["choices"][0]["message"]["content"], str)

    page.wait_for_function(
        """() => {
          const history = JSON.parse(localStorage.getItem('mt_chat_history') || '[]');
          const replies = history.filter(m => m.role === 'assistant');
          return replies.length === 2 && replies.every(m => !/^(Thinking|Generating)/.test(m.content));
        }""", timeout=LOAD_TIMEOUT_MS)
    history = page.evaluate("JSON.parse(localStorage.getItem('mt_chat_history'))")
    assert [m["role"] for m in history] == ["user", "assistant", "user", "assistant"]

    open_view(page, "models")
    page.locator('#models-list [data-action="delete"]').click()
    page.locator("#confirm-yes-btn").click()
    expect(page.locator("#models-list [data-model-id]")).to_have_count(0)
    assert page.evaluate(STORED_MODELS) == {"rows": [], "files": []}


def test_a_file_that_is_not_a_model_is_refused(page: Page, app):
    open_view(page, "models")
    page.locator("#gguf-file").set_input_files(
        {"name": "notes.gguf", "mimeType": "application/octet-stream", "buffer": b"this is not a model"})
    expect(page.locator("#dl-status")).to_have_class("status-msg err")
    assert page.evaluate(STORED_MODELS) == {"rows": [], "files": []}


def test_invalid_settings_are_not_saved(page: Page, app):
    open_view(page, "settings")
    page.locator("[id='s-wllama.ctx_size']").fill("4096")
    page.locator('button[onclick="saveSettings()"]').click()
    assert page.evaluate("JSON.parse(localStorage.getItem('mt_settings'))['wllama.ctx_size']") == 4096

    page.locator("#s-refuse_threshold").fill("5")
    page.locator("[id='s-wllama.ctx_size']").fill("8192")
    page.locator('button[onclick="saveSettings()"]').click()
    expect(page.locator("#settings-status")).to_have_class("status-msg err")
    saved = page.evaluate("JSON.parse(localStorage.getItem('mt_settings'))")
    assert saved["wllama.ctx_size"] == 4096
    assert saved["refuse_threshold"] < 0


def test_a_peer_without_the_model_gets_an_answer_from_one_that_has_it(browser: Browser, start_server, tracker_url):
    _, port = start_server()
    base_url = f"http://localhost:{port}"
    provider, consumer = (new_peer(browser, base_url, trackers=tracker_url) for _ in range(2))

    import_and_load_model(provider)
    model_id = provider.evaluate(STORED_MODELS)["rows"][0]["model_id"]
    send_chat(consumer, model_id)

    # The credit summary is redrawn from the balance table once each side has booked the exchange.
    expect(consumer.locator("#ratio")).to_contain_text(re.compile(r"↓[1-9]"), timeout=LOAD_TIMEOUT_MS)
    expect(provider.locator("#ratio")).to_contain_text(re.compile(r"↑[1-9]"), timeout=LOAD_TIMEOUT_MS)
    [owed] = consumer.evaluate(BALANCES)
    [earned] = provider.evaluate(BALANCES)

    # Both sides book the same tokens against each other's key-derived id.
    assert owed["served_tokens"] > 0
    assert earned["received_tokens"] == owed["served_tokens"]
    assert owed["peer_id"] != earned["peer_id"]
    assert consumer.evaluate(STORED_MODELS) == {"rows": [], "files": []}
    history = consumer.evaluate("JSON.parse(localStorage.getItem('mt_chat_history'))")
    assert [m["role"] for m in history] == ["user", "assistant"]


def test_a_startup_failure_is_reported_instead_of_hanging(page: Page, start_server):
    _, port = start_server()
    page.add_init_script("indexedDB.open = () => { throw new DOMException('storage is blocked', 'SecurityError'); }")
    page.goto(f"http://localhost:{port}")
    expect(page.locator("#startup-error")).to_contain_text("storage is blocked")


def test_the_network_status_says_when_peer_to_peer_is_unavailable(page: Page, start_server):
    _, port = start_server()
    page.add_init_script("delete window.RTCPeerConnection")
    open_app(page, f"http://localhost:{port}")
    expect(page.locator("#peer-count")).to_have_attribute("data-state", "offline")


def test_a_model_file_travels_peer_to_peer_and_is_shared_onward(browser: Browser, start_server, tracker_url):
    _, port = start_server()
    base_url = f"http://localhost:{port}"
    use_private_tracker = f"localStorage.setItem('mt_settings', {json.dumps(json.dumps({'trackers': tracker_url}))})"

    def new_peer():
        page = browser.new_context().new_page()
        page.add_init_script(use_private_tracker)
        open_app(page, base_url)
        open_view(page, "models")
        return page

    def download_from_peers(page):
        page.locator('#discover-list [data-action="download"]').click(timeout=LOAD_TIMEOUT_MS)
        expect(page.locator('#models-list [data-action="load"]')).to_be_enabled(timeout=LOAD_TIMEOUT_MS)
        return page.evaluate(STORED_MODELS)

    first = new_peer()
    first.locator("#gguf-file").set_input_files(MODEL)
    expect(first.locator("#models-list [data-model-id]")).to_have_count(1)
    [original] = first.evaluate(STORED_MODELS)["rows"]

    second = new_peer()
    received = download_from_peers(second)
    assert [(m["model_id"], m["size_bytes"], m["state"]) for m in received["rows"]] == [
        (original["model_id"], MODEL.stat().st_size, "READY")]
    assert received["files"] == [original["model_id"]]

    # The copy is intact enough to run, not just the right size.
    second.locator('#models-list [data-action="load"]').click()
    expect(second.locator("#dl-status")).to_have_class("status-msg ok", timeout=LOAD_TIMEOUT_MS)
    assert second.evaluate(STORED_MODELS)["rows"][0]["state"] == "LOADED"

    # With the original holder gone, the second peer is the only source left.
    first.context.close()
    third = new_peer()
    assert download_from_peers(third)["rows"][0]["model_id"] == original["model_id"]


def test_peers_are_not_offered_a_download_when_sharing_is_off(browser: Browser, start_server, tracker_url):
    _, port = start_server()
    base_url = f"http://localhost:{port}"

    def new_peer(**settings):
        page = browser.new_context().new_page()
        stored = json.dumps(json.dumps({"trackers": tracker_url, **settings}))
        page.add_init_script(f"localStorage.setItem('mt_settings', {stored})")
        open_app(page, base_url)
        open_view(page, "models")
        return page

    holder = new_peer(share_models=False)
    holder.locator("#gguf-file").set_input_files(MODEL)
    expect(holder.locator("#models-list [data-model-id]")).to_have_count(1)

    other = new_peer()
    expect(other.locator("#discover-list [data-model-id]")).to_have_count(1, timeout=LOAD_TIMEOUT_MS)
    expect(other.locator('#discover-list [data-action="download"]')).to_have_count(0)


def test_chatting_with_a_stored_model_loads_it(page: Page, app):
    model_id = import_model(page)
    send_chat(page, model_id)

    page.wait_for_function(
        """() => JSON.parse(localStorage.getItem('mt_chat_history') || '[]')
          .some(m => m.role === 'assistant' && !/^(Thinking|Loading|Generating)/.test(m.content))""",
        timeout=LOAD_TIMEOUT_MS)
    assert page.evaluate(STORED_MODELS)["rows"][0]["state"] == "LOADED"
    history = page.evaluate("JSON.parse(localStorage.getItem('mt_chat_history'))")
    assert [m["role"] for m in history] == ["user", "assistant"]


def test_a_peer_loads_a_stored_model_when_another_peer_asks_for_it(browser: Browser, start_server, tracker_url):
    _, port = start_server()
    base_url = f"http://localhost:{port}"
    holder, consumer = (new_peer(browser, base_url, trackers=tracker_url) for _ in range(2))

    model_id = import_model(holder)
    assert holder.evaluate(STORED_MODELS)["rows"][0]["state"] == "READY"
    send_chat(consumer, model_id)

    expect(consumer.locator("#ratio")).to_contain_text(re.compile(r"↓[1-9]"), timeout=LOAD_TIMEOUT_MS)
    expect(holder.locator("#ratio")).to_contain_text(re.compile(r"↑[1-9]"), timeout=LOAD_TIMEOUT_MS)
    assert holder.evaluate(STORED_MODELS)["rows"][0]["state"] == "LOADED"
    [owed] = consumer.evaluate(BALANCES)
    [earned] = holder.evaluate(BALANCES)
    assert earned["received_tokens"] == owed["served_tokens"] > 0
    assert consumer.evaluate(STORED_MODELS) == {"rows": [], "files": []}


@pytest.mark.parametrize("limits", [{"serve_memory_gb": 1e-7}, {"serve_on_demand": False}])
def test_a_model_its_holder_will_not_load_is_not_offered_for_chat(browser: Browser, start_server, tracker_url, limits):
    _, port = start_server()
    base_url = f"http://localhost:{port}"
    holder = new_peer(browser, base_url, trackers=tracker_url, **limits)
    model_id = import_model(holder)

    consumer = new_peer(browser, base_url, trackers=tracker_url)
    open_view(consumer, "models")
    expect(consumer.locator(f'#discover-list [data-model-id="{model_id}"]')).to_be_attached(timeout=LOAD_TIMEOUT_MS)
    expect(consumer.locator('#discover-list [data-action="chat"]')).to_have_count(0)
    expect(model_choice(consumer, model_id)).to_have_count(0)

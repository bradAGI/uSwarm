"""Drives the real app in a browser against the real server, with a real (tiny) model."""
from pathlib import Path

import pytest
from playwright.sync_api import Page, expect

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


@pytest.fixture
def app(page: Page, start_server):
    _, port = start_server()
    base_url = f"http://localhost:{port}"
    page.goto(base_url)
    page.locator("#disclaimer-accept-btn").click()
    return base_url


def open_view(page: Page, view: str):
    page.locator(f'#nav button[data-view="{view}"]').click()


def import_and_load_model(page: Page):
    open_view(page, "models")
    page.locator("#gguf-file").set_input_files(MODEL)
    row = page.locator("#models-tbody tr")
    expect(row).to_have_count(1)
    row.click()
    page.locator('button[onclick="loadForInference()"]').click()
    # The click handler switches the status to "info" synchronously; "ok" then means the load finished.
    expect(page.locator("#dl-status")).to_have_class("status-msg ok", timeout=LOAD_TIMEOUT_MS)
    assert page.evaluate(STORED_MODELS)["rows"][0]["state"] == "LOADED"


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
    page.locator("#models-tbody tr").click()
    page.locator('button[onclick="deleteModel()"]').click()
    page.locator("#confirm-yes-btn").click()
    expect(page.locator("#models-tbody tr")).to_have_count(0)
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

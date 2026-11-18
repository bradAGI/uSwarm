import subprocess
import sys
import threading
from pathlib import Path

import pytest

TESTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS_DIR.parent))

from serve import BridgeConfig, create_server


@pytest.fixture(scope="session")
def browser_type_launch_args(browser_type_launch_args):
    # The engine build needs a WebGPU adapter, which the default headless shell does not provide.
    return {**browser_type_launch_args, "channel": "chromium"}


@pytest.fixture
def start_server():
    """Start the real server on a free port; returns (host, port)."""
    servers = []

    def start(config: BridgeConfig | None = None):
        server = create_server("127.0.0.1", 0, config or BridgeConfig())
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        return server.server_address

    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


@pytest.fixture
def tracker_url():
    """A private WebSocket tracker for peers under test to find each other."""
    tracker = subprocess.Popen(["node", str(TESTS_DIR / "tracker.js")], stdout=subprocess.PIPE, text=True)
    port = tracker.stdout.readline().strip()
    yield f"ws://127.0.0.1:{port}"
    tracker.terminate()
    tracker.wait()

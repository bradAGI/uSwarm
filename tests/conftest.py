import sys
import threading
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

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

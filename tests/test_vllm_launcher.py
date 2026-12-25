from __future__ import annotations

import os
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest


@pytest.mark.parametrize("api_key", ["", "test-local-key"])
def test_readiness_and_status_use_server_auth(tmp_path: Path, api_key: str) -> None:
    received_headers: list[str | None] = []

    class ModelsHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            auth = self.headers.get("Authorization")
            received_headers.append(auth)
            authorized = auth == (f"Bearer {api_key}" if api_key else None)
            self.send_response(200 if authorized else 401)
            self.end_headers()
            self.wfile.write(b'{"data": []}')

        def log_message(self, *_args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), ModelsHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    launcher = Path(__file__).resolve().parents[1] / "scripts/start_vllm_gpu2.sh"
    # Exercise the real readiness and status functions without loading a GPU model.
    definitions = tmp_path / "launcher_functions.sh"
    definitions.write_text(launcher.read_text().split('action="${1:-start}"')[0])
    env = os.environ.copy()
    env.pop("VLLM_API_KEY", None)
    if api_key:
        env["VLLM_API_KEY"] = api_key
    env.update(STATE_DIR=str(tmp_path), STARTUP_TIMEOUT_SECONDS="1")
    try:
        result = subprocess.run(
            [
                "bash", "-c",
                'source "$1"; wait_for_api child "$2"; show_server child "$2"',
                "bash", str(definitions), str(server.server_port),
            ],
            env=env, capture_output=True, text=True, timeout=10,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        assert result.stdout.count("child: API ready") == 2
        assert received_headers == [f"Bearer {api_key}" if api_key else None] * 2
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)

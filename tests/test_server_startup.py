"""What a real server process loads and contacts before it answers its client.

An MCP client gives up on a server that does not answer within about 30 seconds. These tests check what is loaded, not
how long it takes: a time would depend on the computer. The time limits only end a process that hangs.
"""

from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from providers import litellm_adapter as adapter
from tests import fake_chatgpt
from utils.subscription_auth import claude, session, store

ROOT = Path(__file__).resolve().parent.parent
HANG_SECONDS = 240

#: Client libraries, and packages that take long to load. Nothing may load them before the first request.
LATE = ("litellm", "openai", "anthropic", "google.genai", "tiktoken")
LOCAL_HOSTS = {"127.0.0.1", "::1", "localhost"}

# Runs server.py as the user's client does, and writes a report when the file "asked" appears.
SPY = """
import json, os, runpy, sys, threading, time
folder, root, live_url = sys.argv[1:4]
contacted = []
def watch(event, arguments):
    if event == "socket.connect":
        address = arguments[1]
        contacted.append(str(address[0]) if isinstance(address, tuple) else "localhost")
    elif event == "socket.getaddrinfo":
        contacted.append(str(arguments[0]))
sys.addaudithook(watch)
def report():
    while not os.path.exists(os.path.join(folder, "asked")):
        time.sleep(0.02)
    text = json.dumps({"modules": sorted(sys.modules), "contacted": contacted})
    with open(os.path.join(folder, "report.tmp"), "w") as file:
        file.write(text)
    os.replace(os.path.join(folder, "report.tmp"), os.path.join(folder, "report.json"))
threading.Thread(target=report, daemon=True).start()
sys.path.insert(0, root)
sys.path.insert(0, os.path.join(folder, "packages"))
import dotenv
dotenv.load_dotenv = lambda *a, **k: False  # the settings in this computer's .env must not reach the server
dotenv.dotenv_values = lambda *a, **k: {}
if live_url:
    import providers.litellm_adapter
    providers.litellm_adapter.LITELLM_URL = live_url
    providers.litellm_adapter.LIVE_LIST_SECONDS = 120.0  # a busy computer must not decide this test
sys.argv = [os.path.join(root, "server.py")]
runpy.run_path(sys.argv[0], run_name="__main__")
"""


class Server:
    """A server process, spoken to over its standard input and output."""

    def __init__(self, folder: Path, settings: dict[str, str], live_url: str = "") -> None:
        self.folder = folder
        (folder / "packages").mkdir(exist_ok=True)
        self.errors = open(folder / "errors.txt", "w+", encoding="utf-8")
        kept = ("PATH", "HOME", "USERPROFILE", "SYSTEMROOT", "TEMP", "TMP", "TMPDIR", "APPDATA", "LOCALAPPDATA")
        kept += ("UNISON_LOG_DIR", "UNISON_AUTH_DIR", "BATCH_STORE_PATH")  # never the developer's own files
        env = {name: os.environ[name] for name in kept if name in os.environ}
        env |= {"UNISON_AUTH_DIR": str(folder / "auth"), "BATCH_STORE_PATH": str(folder / "batches" / "batches.db")}
        self.process = subprocess.Popen(
            [sys.executable, "-c", SPY, str(folder), str(ROOT), live_url],
            cwd=ROOT,
            env=env | settings,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.errors,
            encoding="utf-8",
        )
        self.lines: queue.Queue[str] = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()
        self.number = 0

    def _read(self) -> None:
        for line in self.process.stdout:
            self.lines.put(line)
        self.lines.put("")

    def send(self, method: str, **params) -> int:
        self.number += 1
        self._write({"jsonrpc": "2.0", "id": self.number, "method": method, "params": params})
        return self.number

    def _write(self, message: dict) -> None:
        self.process.stdin.write(json.dumps(message) + "\n")
        self.process.stdin.flush()

    def answer(self) -> dict:
        """The next answer, whichever request it belongs to."""
        while True:
            try:
                line = self.lines.get(timeout=HANG_SECONDS)
            except queue.Empty:
                line = ""
            assert line, "no answer: " + self.log()[-3000:]
            message = json.loads(line)
            if "id" in message and "method" not in message:
                return message

    def log(self) -> str:
        self.errors.flush()
        return (self.folder / "errors.txt").read_text(encoding="utf-8", errors="replace")

    def initialize(self) -> None:
        self.send(
            "initialize",
            protocolVersion="2024-11-05",
            capabilities={},
            clientInfo={"name": "test", "version": "1"},
        )
        assert "result" in self.answer()
        self._write({"jsonrpc": "2.0", "method": "notifications/initialized"})

    def call(self, tool: str, **arguments) -> int:
        return self.send("tools/call", name=tool, arguments=arguments)

    def report(self) -> dict:
        """The loaded modules and the contacted hosts at this moment."""
        (self.folder / "asked").touch()
        wait_for(self.folder / "report.json", self)
        return json.loads((self.folder / "report.json").read_text(encoding="utf-8"))

    def stop(self) -> None:
        self.process.kill()
        self.process.wait()
        self.process.stdin.close()
        self.errors.close()


def wait_for(path: Path, server: Server) -> None:
    deadline = time.monotonic() + HANG_SECONDS
    while not path.exists():
        assert time.monotonic() < deadline and server.process.poll() is None, server.log()[-3000:]
        time.sleep(0.02)


@pytest.fixture
def start(tmp_path):
    servers = []

    def begin(settings: dict[str, str], live_url: str = "") -> Server:
        servers.append(Server(tmp_path, settings, live_url))
        return servers[-1]

    yield begin
    for server in servers:
        server.stop()


@pytest.fixture
def everything(tmp_path, monkeypatch) -> dict[str, str]:
    """Settings that configure every provider, choose models automatically and restrict some of them."""
    monkeypatch.setenv("UNISON_AUTH_DIR", str(tmp_path / "auth"))
    fake_chatgpt.save()
    models = tuple(session._shown_models([fake_chatgpt.listed("gpt-6-luna")]))
    store.save_chatgpt_models(store.ModelList(fake_chatgpt.CLIENT_ID, time.time(), models))
    settings = {}
    if os.name != "nt":
        store.save_claude_acceptance(claude.WARNING_VERSION)
        program = tmp_path / "bin" / "claude"
        program.parent.mkdir()
        program.write_text("#!/bin/sh\nexit 1\n")
        program.chmod(0o755)
        settings["PATH"] = f"{program.parent}{os.pathsep}{os.environ['PATH']}"

    azure = {
        "model_name": "gpt-4o",
        "deployment": "gpt-4o",
        "context_window": 128000,
        "max_output_tokens": 16384,
    }
    (tmp_path / "azure.json").write_text(json.dumps({"models": [azure]}), encoding="utf-8")
    keys = ("GEMINI", "OPENAI", "ANTHROPIC", "XAI", "DIAL", "OPENROUTER", "AZURE_OPENAI")
    return settings | {
        **{f"{name}_API_KEY": "test-key" for name in keys},
        "AZURE_OPENAI_ENDPOINT": "https://example.invalid/",
        "AZURE_MODELS_CONFIG_PATH": str(tmp_path / "azure.json"),
        "CUSTOM_API_URL": "http://127.0.0.1:9",
        "DEFAULT_MODEL": "auto",
    }


RESTRICTIONS = {
    "OPENAI_ALLOWED_MODELS": "gpt-5.2,gpt-5",
    "GOOGLE_ALLOWED_MODELS": "flash",
    "ANTHROPIC_ALLOWED_MODELS": "opus",
    "XAI_ALLOWED_MODELS": "grok-4",
    "OPENROUTER_ALLOWED_MODELS": "opus,sonnet",
    "AZURE_OPENAI_ALLOWED_MODELS": "gpt-4o",
}


def test_the_client_is_answered_before_any_provider_library_loads(start, everything):
    server = start(everything | RESTRICTIONS)
    server.initialize()
    server.send("tools/list")
    tools = {tool["name"] for tool in server.answer()["result"]["tools"]}
    seen = server.report()

    assert {"chat", "consensus", "listmodels"} <= tools
    registered = next((line for line in server.log().splitlines() if "Registered providers:" in line), "")
    assert registered, server.log()[-3000:]
    expected = {"google", "openai", "azure", "anthropic", "xai", "dial", "custom", "openrouter", "chatgpt"}
    expected |= {"claude_cli"} if os.name != "nt" else set()
    assert expected <= set(registered.split("Registered providers: ")[1].split(", "))

    loaded = [name for name in LATE if name in seen["modules"]]
    assert not loaded, f"{loaded} loaded at start: load it on first use (docs/adding_providers.md)"
    assert set(seen["contacted"]) <= LOCAL_HOSTS


def test_the_server_keeps_answering_while_a_library_loads(start, tmp_path):
    """The library waits until the test lets it go on, so the order of the answers does not depend on speed."""
    (tmp_path / "packages").mkdir()
    (tmp_path / "packages" / "openai.py").write_text(
        "import os, time\n"
        "folder = os.path.dirname(os.path.dirname(__file__))\n"
        "open(os.path.join(folder, 'loading'), 'w').close()\n"
        "while not os.path.exists(os.path.join(folder, 'go-on')):\n"
        "    time.sleep(0.02)\n"
        "raise ImportError('the stand-in ends here')\n",
        encoding="utf-8",
    )
    server = start({"OPENAI_API_KEY": "test-key", "DEFAULT_MODEL": "gpt-5.2"})
    server.initialize()
    chat = server.call("chat", prompt="Hello", model="gpt-5.2", working_directory_absolute_path=str(tmp_path))
    wait_for(tmp_path / "loading", server)
    listing = server.send("tools/list")
    first = server.answer()
    assert first["id"] == listing and first["result"]["tools"]
    (tmp_path / "go-on").touch()
    second = server.answer()
    assert second["id"] == chat
    assert "library 'openai' could not be loaded" in json.dumps(second)


def test_models_of_the_live_list_reach_every_provider_that_has_discovered_models(start, everything):
    chat = {"mode": "chat", "max_input_tokens": 5000, "max_output_tokens": 500}
    new = {
        "openai/live-openai": "openai",
        "gemini/live-gemini": "gemini",
        "xai/live-xai": "xai",
        "azure/live-azure": "azure",
        "openrouter/some/live-openrouter": "openrouter",
        "ollama/live-custom": "ollama",
    }
    shipped = {
        key: {**entry, "mode": "chat", "litellm_provider": entry["provider"]}
        for key, entry in adapter.discovered_list().entries.items()
    }
    body = json.dumps(shipped | {key: {**chat, "litellm_provider": name} for key, name in new.items()}).encode()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    published = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=published.serve_forever, daemon=True).start()
    try:
        address = f"http://127.0.0.1:{published.server_port}/list.json"
        server = start(everything | {"UNISON_LIVE_MODEL_LIST": "true"}, address)
        server.initialize()
    finally:
        published.shutdown()
        published.server_close()
    server.call("listmodels")
    text = json.loads(server.answer()["result"]["content"][0]["text"])["content"]
    assert "live list" in text
    offered = {key for key in new if key.rsplit("/", 1)[1] in text}
    assert offered == new.keys() - {"azure/live-azure"}, text
    marked = [line for line in text.splitlines() if "live-openrouter" in line]
    assert marked and all("auto-discovered)" in line for line in marked), marked
    reviewed = [line for line in text.splitlines() if line.startswith("- `anthropic/claude-opus-4.5`")]
    assert reviewed and not any("auto-discovered" in line for line in reviewed), reviewed
    # Azure gets the list too, but offers only models with a deployment name, which the list cannot have.
    assert "Azure model 'live-azure' missing deployment" in server.log()

"""A stand-in for the ``claude`` program. It follows a scenario file and records what it was given.

The provider passes on only a few environment variables, so both files lie next to the program itself.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

PLAN = {
    "email": "person@example.com",
    "organization": "Org",
    "subscriptionType": "Claude Max",
    "apiProvider": "firstParty",
}
INIT = {"type": "system", "subtype": "init", "tools": [], "mcp_servers": [], "apiKeySource": "none"}

_PROGRAM = """#!{python} -I
import json, os, signal, subprocess, sys, time
from pathlib import Path
here = Path(__file__).parent
plan = json.loads((here / "scenario.json").read_text())
seen = {{"arguments": sys.argv[1:], "environment": dict(os.environ), "folder": os.getcwd(), "pid": os.getpid(), "input": []}}
option = sys.argv.index("--system-prompt-file") + 1
seen["system"] = Path(sys.argv[option]).read_text(encoding="utf-8")
seen["modes"] = [oct(os.stat(p).st_mode & 0o777) for p in (".", os.environ["ANTHROPIC_CONFIG_DIR"])]
seen["profiles"] = os.listdir(os.environ["ANTHROPIC_CONFIG_DIR"])
def record():
    target = here / f"seen-{{os.getpid()}}.json"
    target.with_suffix(".tmp").write_text(json.dumps(seen))
    os.replace(target.with_suffix(".tmp"), target)
def say(event):
    print(event if isinstance(event, str) else json.dumps(event), flush=True)
sys.stderr.write(plan["errors"]); sys.stderr.flush()
if plan["ignore_stop"]:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
if plan["child"]:
    child = subprocess.Popen([sys.executable, "-c", "import signal, time; signal.signal(15, signal.SIG_IGN); time.sleep(60)"])
    seen["child"] = child.pid
record()
question = json.loads(sys.stdin.readline())
for event in plan["before_login"]:
    say(event)
if plan["login"] == "silent":
    time.sleep(60)
if plan["login"] is None:
    sys.exit(3)
body = {{"claude_code_version": plan["version"], "account": plan["login"]}}
say({{"type": "control_response", "response": {{"subtype": "success", "request_id": question["request_id"], "response": body}}}})
line = sys.stdin.readline()
if not line:
    sys.exit(0)
seen["input"].append(json.loads(line)); seen["rest"] = sys.stdin.read()
record()
for event in plan["events"]:
    say(event)
if plan["hang"]:
    time.sleep(60)
sys.exit(plan["exit"])
"""


def said(text: str, message_id: str = "m1", **changes: object) -> dict:
    content = [{"type": "text", "text": text}]
    message = {"id": message_id, "model": "claude-opus-5-6", "content": content}
    return {"type": "assistant", "message": message, "parent_tool_use_id": None, **changes}


def result(text: str | None = "The answer", **changes: object) -> dict:
    usage = {"input_tokens": 10, "cache_creation_input_tokens": 5, "cache_read_input_tokens": 3, "output_tokens": 4}
    done = {"type": "result", "subtype": "success", "is_error": False, "result": text, "stop_reason": "end_turn"}
    return {**done, "usage": usage, **changes}


def limits(**info: object) -> dict:
    return {"type": "rate_limit_event", "rate_limit_info": {"status": "allowed", "isUsingOverage": False, **info}}


class FakeClaude:
    def __init__(self, folder: Path) -> None:
        self.folder = folder
        folder.mkdir(parents=True, exist_ok=True)
        program = folder / "claude"
        program.write_text(_PROGRAM.format(python=sys.executable))
        program.chmod(0o755)
        self.will()

    def will(self, *events: dict | str, **changes: object) -> None:
        plan = {
            "version": "2.1.354",
            "login": PLAN,
            "before_login": [],
            "events": list(events) or [INIT, said("The answer"), limits(), result()],
            "errors": "",
            "exit": 0,
            "hang": False,
            "child": False,
            "ignore_stop": False,
        }
        (self.folder / "scenario.json").write_text(json.dumps({**plan, **changes}))

    @property
    def runs(self) -> list[dict]:
        files = sorted(self.folder.glob("seen-*.json"), key=os.path.getmtime)
        return [json.loads(file.read_text()) for file in files]

    @property
    def prompts(self) -> list[dict]:
        return [event for run in self.runs for event in run["input"]]


def is_running(pid: int) -> bool:
    """Whether a process does any work. One that ended but was not collected yet does not count."""

    import subprocess

    state = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True, check=False).stdout
    return bool(state.strip()) and not state.strip().startswith("Z")

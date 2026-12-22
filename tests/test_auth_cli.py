"""The ``auth`` commands and the console script (auth_cli.py)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import auth_cli
from tests.fake_chatgpt import CLIENT_ID, NO_PLAN_SCOPE, FakeOpenAI, account, listed, save
from tests.fake_claude import FakeClaude
from utils.subscription_auth import chatgpt, claude, session, store

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def openai(monkeypatch):
    fake = FakeOpenAI()
    server = fake.start()
    monkeypatch.setattr(session, "ENDPOINTS", fake.endpoints())
    monkeypatch.setattr(session.time, "sleep", lambda seconds: None)
    yield fake
    server.shutdown()
    server.server_close()


SOL = tuple(session._shown_models([listed("gpt-6-sol")]))


# ---- status -------------------------------------------------------------------
@pytest.mark.parametrize(
    "saved, shown, code",
    [
        (None, ["not signed in", "auth login chatgpt"], 1),
        ({}, ["person@example.com", "Plan use: on (1 models)", session.USAGE_SETTINGS], 0),
        ({"scopes": tuple(NO_PLAN_SCOPE.split())}, ["person@example.com", "Plan use: off", "auth login chatgpt"], 1),
        ({"access_token": "", "refresh_token": ""}, ["has ended", "auth login chatgpt"], 1),
    ],
)
def test_status(capsys, saved, shown, code):
    if saved is not None:
        save(**saved)
        store.save_chatgpt_models(store.ModelList(CLIENT_ID, 1.0, SOL))
    assert auth_cli.run_auth(["status"]) == 0
    text = capsys.readouterr().out
    assert all(part in text for part in shown) and "Claude: not enabled" in text
    assert "SECRET" not in text
    assert auth_cli.run_auth(["status", "--quiet"]) == code
    printed = capsys.readouterr()
    assert printed.out == printed.err == ""


@pytest.mark.skipif(os.name != "posix", reason="Unix permissions")
def test_status_explains_loosened_permissions(capsys):
    save()
    (store.auth_dir() / store.CHATGPT_FILE).chmod(0o644)
    assert auth_cli.run_auth(["status"]) == 0
    assert "chmod 600" in capsys.readouterr().out
    assert auth_cli.run_auth(["status", "--quiet"]) == 1


@pytest.mark.skipif(os.name != "posix", reason="Unix permissions")
@pytest.mark.parametrize("problem", ["loosened", "missing"])
def test_status_with_an_unusable_model_list(capsys, problem):
    save()
    if problem == "loosened":
        store.save_chatgpt_models(store.ModelList(CLIENT_ID, 1.0, SOL))
        (store.auth_dir() / store.CHATGPT_MODELS_FILE).chmod(0o644)
    assert auth_cli.run_auth(["status"]) == 0
    text = capsys.readouterr().out
    assert "Plan use: on (0 models)" in text and "Claude: not enabled" in text
    assert ("chmod 600" if problem == "loosened" else "auth login chatgpt") in text
    assert auth_cli.run_auth(["status", "--quiet"]) == 1


# ---- login and logout ------------------------------------------------------------
def result(**changes):
    return chatgpt.SignInResult(account(**changes))


def test_login_says_who_pays(monkeypatch, capsys):
    monkeypatch.setattr(chatgpt, "sign_in", lambda port: result())
    assert auth_cli.run_auth(["login", "chatgpt"]) == 0
    text = capsys.readouterr().out
    assert "person@example.com" in text and "plan use is ON" in text
    assert "ChatGPT credits if you allow that" in text and session.USAGE_SETTINGS in text and "SECRET" not in text


def test_login_without_plan_use_gives_both_ways_forward(monkeypatch, capsys):
    monkeypatch.setattr(chatgpt, "sign_in", lambda port: result(scopes=tuple(NO_PLAN_SCOPE.split())))
    assert auth_cli.run_auth(["login", "chatgpt"]) == 0
    text = capsys.readouterr().out
    assert "plan use is OFF" in text and "auth login chatgpt" in text and "OPENAI_API_KEY" in text


@pytest.mark.parametrize("kept", [True, False])
def test_login_when_the_model_list_does_not_load(monkeypatch, capsys, kept):
    if kept:
        store.save_chatgpt_models(store.ModelList(CLIENT_ID, 1.0, SOL))
    monkeypatch.setattr(chatgpt, "sign_in", lambda port: chatgpt.SignInResult(account(), "It could not be loaded."))
    assert auth_cli.run_auth(["login", "chatgpt"]) == 0
    text = capsys.readouterr().out
    assert ("last known list is used" in text) is kept and ("No chatgpt/ model is offered" in text) is not kept


def test_login_passes_the_port_and_reports_failures(monkeypatch, capsys):
    ports = []

    def fail(port):
        ports.append(port)
        raise session.AuthError("what to do")

    monkeypatch.setattr(chatgpt, "sign_in", fail)
    assert auth_cli.run_auth(["login", "chatgpt", "--port", "1455"]) == 1
    assert ports == [1455] and "what to do" in capsys.readouterr().err


def test_ctrl_c_stops_quietly(monkeypatch, capsys):
    def stop(port):
        raise KeyboardInterrupt

    monkeypatch.setattr(chatgpt, "sign_in", stop)
    assert auth_cli.run_auth(["login", "chatgpt"]) == 130
    assert "Traceback" not in capsys.readouterr().err


def test_logout(openai, capsys):
    save()
    assert auth_cli.run_auth(["logout", "chatgpt"]) == 0
    assert "Signed out" in capsys.readouterr().out and store.load_chatgpt().client_id == CLIENT_ID
    assert auth_cli.run_auth(["logout", "chatgpt", "--forget"]) == 0
    assert "no active ChatGPT sign-in. No account is saved now" in capsys.readouterr().out
    assert store.load_chatgpt() is None


def test_logout_without_confirmation_says_where_to_disconnect(openai, capsys):
    save()
    openai.revoke_status = 500
    assert auth_cli.run_auth(["logout", "chatgpt"]) == 0
    text = capsys.readouterr().out
    assert "did not confirm" in text and "Security and login" in text and store.load_chatgpt().state == "signed_out"


# ---- entry points ------------------------------------------------------------------
def test_the_console_script_starts_the_server_without_arguments(monkeypatch):
    import server

    started = []
    monkeypatch.setattr(server, "run", lambda: started.append(True))
    monkeypatch.setattr(sys, "argv", ["unison-mcp-server"])
    auth_cli.main()
    assert started == [True]


def test_the_address_appears_at_once_when_the_output_is_captured():
    command = [sys.executable, str(ROOT / "server.py"), "auth", "login", "chatgpt"]
    with subprocess.Popen(command, stdout=subprocess.PIPE, text=True, env={**os.environ, "BROWSER": "true"}) as login:
        try:
            lines = iter(login.stdout.readline, "")
            address = next(line for line in lines if line.startswith("https://auth.openai.com/"))
        finally:
            login.kill()
    assert "client_id=dynamic_agent_client" in address


SPY = """
import sys, runpy
import atexit
atexit.register(lambda: print("LOADED", sorted(m for m in sys.modules if m in ("tools.registry", "mcp", "utils.logging_setup"))))
sys.argv = [sys.argv[1], "auth", "status"]
if sys.argv[0] == "server.py":
    runpy.run_path("server.py", run_name="__main__")
else:
    import auth_cli; auth_cli.main()
"""


@pytest.mark.parametrize("program", ["server.py", "unison-mcp-server"])
def test_auth_commands_load_no_plugin_and_open_no_server_log(program):
    done = subprocess.run([sys.executable, "-c", SPY, program], cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    assert "ChatGPT: not signed in" in done.stdout and "LOADED []" in done.stdout


def test_running_the_server_file_directly_still_serves_mcp():
    request = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}},
    }
    done = subprocess.run(
        [sys.executable, str(ROOT / "server.py")],
        input=json.dumps(request) + "\n",
        capture_output=True,
        text=True,
        timeout=300,  # a busy computer can need more than a minute to load the server
        env={**os.environ, "GEMINI_API_KEY": "dummy"},
    )
    assert json.loads(done.stdout.splitlines()[0])["id"] == 1, done.stderr[-2000:]


# ---- Claude: a person must accept the warning --------------------------------------------------
def at_terminal(monkeypatch, stdin=True, stdout=True):
    """Tell only the commands that a person is there; pytest replaces the real streams while a test runs."""

    class Streams:
        def __getattr__(self, name):
            answer = {"stdin": stdin, "stdout": stdout}.get(name)
            return getattr(sys, name) if answer is None else SimpleNamespace(isatty=lambda: answer)

    monkeypatch.setattr(auth_cli, "sys", Streams())


needs_unix = pytest.mark.skipif(os.name != "posix", reason="the stand-in program needs a Unix shell")


@pytest.fixture
def person(monkeypatch, tmp_path):
    """A person at a terminal with a stand-in for Claude Code. Set ``answer`` to what they type."""

    program = FakeClaude(tmp_path / "bin")
    monkeypatch.setenv("PATH", f"{program.folder}{os.pathsep}{os.environ['PATH']}")
    at_terminal(monkeypatch)
    program.answer, program.asked = claude.ACCEPTANCE, []
    monkeypatch.setattr("builtins.input", lambda text="": program.asked.append(text) or program.answer)
    return program


@needs_unix
def test_enabling_claude(person, capsys):
    assert auth_cli.run_auth(["enable", "claude"]) == 0
    shown = capsys.readouterr().out
    assert claude.WARNING in shown and "Claude Max" in shown and "person@example.com" not in shown
    assert claude.ACCEPTANCE in person.asked[0]
    assert claude.plan_problem() is None and person.prompts == []
    assert auth_cli.run_auth(["status", "--quiet"]) == 0

    assert auth_cli.run_auth(["status"]) == 0
    shown = capsys.readouterr().out
    assert "Claude: enabled" in shown and claude.short_warning() in shown and "Claude Max" in shown
    person.will(login={"apiProvider": "firstParty", "tokenSource": "none"})
    assert auth_cli.run_auth(["status"]) == 0
    assert "claude auth login" in capsys.readouterr().out

    assert auth_cli.run_auth(["disable", "claude"]) == 0
    assert "sign-in was not changed" in capsys.readouterr().out
    assert claude.plan_problem() and auth_cli.run_auth(["status", "--quiet"]) == 1
    assert person.prompts == []


@needs_unix
@pytest.mark.parametrize("answer", ["", "y", "yes", "i accept", "I accept."])
def test_anything_but_the_words_changes_nothing(person, answer):
    person.answer = answer
    assert auth_cli.run_auth(["enable", "claude"]) == 1
    assert store.load_claude_acceptance() is None


@needs_unix
@pytest.mark.parametrize("stream", ["stdin", "stdout"])
def test_enabling_needs_a_terminal(monkeypatch, person, capsys, stream):
    at_terminal(monkeypatch, **{stream: False})
    for name in ("CI", "UNISON_ACCEPT", "UNISON_YES"):
        monkeypatch.setenv(name, "I accept")
    assert auth_cli.run_auth(["enable", "claude"]) == 1
    assert "a person must run this" in capsys.readouterr().err
    assert store.load_claude_acceptance() is None and not person.asked and not person.runs


@pytest.mark.parametrize("option", ["--yes", "-y", "--force", "--accept"])
def test_no_option_skips_the_warning(option):
    with pytest.raises(SystemExit):
        auth_cli.run_auth(["enable", "claude", option])
    assert store.load_claude_acceptance() is None


@needs_unix
@pytest.mark.parametrize(
    "changes, reason",
    [
        ({"login": {"apiProvider": "firstParty", "tokenSource": "none"}}, "claude auth login"),
        ({"login": {"apiProvider": "firstParty", "apiKeySource": "ANTHROPIC_API_KEY"}}, "API key"),
        ({"version": "2.1.0"}, "claude update"),
    ],
)
def test_enabling_needs_a_plan_login(person, capsys, changes, reason):
    person.will(**changes)
    assert auth_cli.run_auth(["enable", "claude"]) == 1
    printed = capsys.readouterr()
    assert claude.WARNING in printed.out and reason in printed.err
    assert store.load_claude_acceptance() is None and not person.asked


@needs_unix
def test_a_changed_warning_must_be_accepted_again(monkeypatch, person, capsys):
    assert auth_cli.run_auth(["enable", "claude"]) == 0
    monkeypatch.setattr(claude, "WARNING_VERSION", claude.WARNING_VERSION + 1)
    capsys.readouterr()
    assert auth_cli.run_auth(["status"]) == 0
    assert "auth enable claude" in capsys.readouterr().out
    assert auth_cli.run_auth(["enable", "claude"]) == 0 and claude.plan_problem() is None


def test_enabling_without_the_program(monkeypatch, tmp_path, capsys):
    at_terminal(monkeypatch)
    monkeypatch.setattr(claude, "find_program", lambda: None)
    assert auth_cli.run_auth(["enable", "claude"]) == 1
    assert "not found" in capsys.readouterr().err and store.load_claude_acceptance() is None

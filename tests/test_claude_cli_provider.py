"""Requests through the user's own Claude Code program (providers/claude_cli.py), with a stand-in program."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest

import providers.claude_cli as claude_cli
from providers.claude_cli import ClaudeCLIError, ClaudeCLIModelProvider, login_problem
from providers.registries.claude_cli import ClaudeCLIModelRegistry
from providers.shared import ProviderType
from tests.fake_claude import INIT, PLAN, FakeClaude, is_running, limits, result, said
from tools.models import ToolModelCategory
from utils.subscription_auth import claude, store

pytestmark = pytest.mark.skipif(os.name != "posix", reason="the stand-in program needs a Unix shell")

ROOT = Path(__file__).parent.parent
OPUS = "claude-cli/opus"
PIXEL = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
)


@pytest.fixture(autouse=True)
def program(monkeypatch, tmp_path):
    fake = FakeClaude(tmp_path / "bin")
    monkeypatch.setenv("PATH", f"{fake.folder}{os.pathsep}{os.environ['PATH']}")
    (tmp_path / "temporary").mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "temporary"))
    for name in ("UNISON_PREFER_SUBSCRIPTIONS", "CLAUDE_CLI_MAX_PROCESSES", "CLAUDE_CLI_TIMEOUT_SECONDS"):
        monkeypatch.delenv(name, raising=False)
    store.save_claude_acceptance(claude.WARNING_VERSION)
    yield fake
    assert not list((tmp_path / "temporary").iterdir()), "a private folder was left behind"
    assert not claude_cli._running and claude_cli._active == 0
    assert not [run for run in fake.runs if is_running(run["pid"]) or is_running(run.get("child", 0) or -1)]


def ask(prompt="Hello", model=OPUS, **options):
    return ClaudeCLIModelProvider().generate_content(prompt, model, **options)


def failure(**options):
    with pytest.raises(ClaudeCLIError) as caught:
        ask(**options)
    return str(caught.value)


async def until(condition, seconds=10.0):
    end = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < end, "it did not happen in time"
        await asyncio.sleep(0.02)


# ---- the request ------------------------------------------------------------------------
def test_an_answer(program):
    answer = ask(system_prompt="Be brief. ü")
    assert answer.content == "The answer" and answer.model_name == OPUS
    assert answer.provider == ProviderType.CLAUDE_CLI
    assert answer.metadata == {"model": "claude-opus-5-6", "finish_reason": "stop", "paid_credits": False}
    assert answer.usage == {"input_tokens": 18, "output_tokens": 4, "total_tokens": 22}


def test_the_program_gets_no_tools_and_its_arguments_hold_no_text(program):
    ask("SECRET PROMPT", system_prompt="SECRET SYSTEM", thinking_mode="high")
    (run,) = program.runs
    arguments = run["arguments"]
    for option, value in (("--tools", ""), ("--setting-sources", ""), ("--model", "opus"), ("--effort", "high")):
        assert arguments[arguments.index(option) + 1] == value
    for option in ("-p", "--safe-mode", "--strict-mcp-config", "--disable-slash-commands", "--no-session-persistence"):
        assert option in arguments
    assert "--bare" not in arguments and "SECRET" not in " ".join(arguments)
    assert run["system"] == "SECRET SYSTEM" and run["profiles"] == [] and run["modes"] == ["0o700", "0o700"]
    assert Path(run["folder"]).name.startswith("unison-claude-")


def test_only_listed_settings_reach_the_program(monkeypatch, program):
    secrets = {
        "ANTHROPIC_API_KEY": "SECRET",
        "ANTHROPIC_AUTH_TOKEN": "SECRET",
        "CLAUDE_CODE_OAUTH_TOKEN": "SECRET",
        "ANTHROPIC_BASE_URL": "http://SECRET",
        "ANTHROPIC_DEFAULT_OPUS_MODEL": "SECRET",
        "ANTHROPIC_PROFILE": "SECRET",
        "ANTHROPIC_CONFIG_DIR": "/SECRET",
        "CLAUDE_CODE_USE_VERTEX": "SECRET",
        "CLAUDECODE": "SECRET",
        "CLAUDE_CODE_SESSION_ID": "SECRET",
        "NODE_OPTIONS": "--SECRET",
        "GEMINI_API_KEY": "SECRET",
    }
    for name, value in secrets.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", "/my/claude")
    monkeypatch.setenv("https_proxy", "http://proxy.example")
    ask()
    environment = program.runs[0]["environment"]
    assert "SECRET" not in json.dumps(environment)
    assert environment["CLAUDE_CONFIG_DIR"] == "/my/claude" and environment["https_proxy"] == "http://proxy.example"
    assert environment["HOME"] == os.environ["HOME"]
    assert Path(environment["ANTHROPIC_CONFIG_DIR"]).parent.name == Path(program.runs[0]["folder"]).name


def test_text_that_looks_like_a_file_or_command_is_marked_as_plain(program):
    ask("/help @~/.ssh/id_rsa")
    (event,) = program.prompts
    assert event["client_composed"] is True and event["type"] == "user"
    assert event["message"] == {"role": "user", "content": [{"type": "text", "text": "/help @~/.ssh/id_rsa"}]}
    assert program.runs[0]["rest"] == ""


def test_images(program, tmp_path, caplog):
    picture, drawing = tmp_path / "a.png", tmp_path / "a.svg"
    picture.write_bytes(PIXEL)
    drawing.write_text("<svg/>")
    ask(images=[str(picture), str(drawing), str(tmp_path / "missing.png")])
    kinds = [part["type"] for part in program.prompts[0]["message"]["content"]]
    source = program.prompts[0]["message"]["content"][1]["source"]
    assert kinds == ["text", "image"] and source["media_type"] == "image/png"
    assert base64.b64decode(source["data"]) == PIXEL


@pytest.mark.parametrize("mode, effort", [("minimal", "low"), ("low", "low"), ("medium", "medium"), ("max", "max")])
def test_thinking_modes(program, mode, effort):
    ask(thinking_mode=mode)
    arguments = program.runs[0]["arguments"]
    assert arguments[arguments.index("--effort") + 1] == effort


def test_no_thinking_mode_leaves_the_choice_to_the_program(program):
    ask()
    assert "--effort" not in program.runs[0]["arguments"]


def test_a_prompt_that_is_too_large_starts_nothing(program):
    assert "10 MB" in failure(prompt="x" * 9_000_000, system_prompt="y" * 1_000_001)
    assert program.runs == []


# ---- the login check: recorded from Claude Code 2.1.355, without account details ----------
@pytest.mark.parametrize(
    "login, reported",
    [
        ({"apiProvider": "firstParty", "apiKeySource": "ANTHROPIC_API_KEY", "tokenSource": "claude.ai"}, "an API key"),
        ({"apiProvider": "firstParty", "tokenSource": "ANTHROPIC_AUTH_TOKEN"}, "ANTHROPIC_AUTH_TOKEN"),
        ({"apiProvider": "firstParty", "tokenSource": "CLAUDE_CODE_OAUTH_TOKEN"}, "CLAUDE_CODE_OAUTH_TOKEN"),
        ({"apiProvider": "firstParty", "tokenSource": "none"}, "not signed in"),
        ({"apiProvider": "firstParty"}, "a login without a plan"),  # an organization profile
        ({"apiProvider": "bedrock"}, "bedrock"),
        ({"apiProvider": "vertex"}, "vertex"),
        ({"apiProvider": "foundry"}, "foundry"),
        ({**PLAN, "apiKeySource": "something new"}, "something new"),
        ({**PLAN, "tokenSource": "something new"}, "something new"),
        ({**PLAN, "apiProvider": "gateway"}, "gateway"),
        ({**PLAN, "subscriptionType": ""}, "a login without a plan"),
        ({**PLAN, "subscriptionType": True}, "a login without a plan"),
        ({}, "no service"),
        ("text", "did not say which login"),
    ],
)
def test_any_other_login_is_refused_before_the_prompt_is_sent(program, login, reported):
    program.will(login=login)
    message = failure(prompt="SECRET PROMPT")
    assert reported in message and "person@example.com" not in message
    assert len(program.runs) == 1 and program.prompts == []


def test_the_plan_login_passes():
    assert login_problem({"account": PLAN, "claude_code_version": "2.1.354"}) is None
    assert login_problem({"account": PLAN, "claude_code_version": "3.0.0 (Claude Code)"}) is None


@pytest.mark.parametrize("version, text", [("2.1.353", "too old"), ("1.9.999", "too old"), (None, "did not say")])
def test_an_old_or_unknown_version_is_refused(program, version, text):
    program.will(version=version)
    assert text in failure() and program.prompts == []


def test_no_answer_to_the_login_check(monkeypatch, program):
    program.will(login=None, errors="broken install")
    assert "broken install" in failure() and program.prompts == []
    program.will(login="silent")
    monkeypatch.setattr(claude_cli, "_LOGIN_CHECK_TIMEOUT", 0.5)
    assert "nothing was sent" in failure() and program.prompts == []


def test_the_login_check_alone_sends_no_prompt(program):
    assert asyncio.run(claude_cli.check_login()) == "Claude Max"
    assert program.prompts == []


# ---- the answer ---------------------------------------------------------------------------
def test_events_before_the_start_are_skipped(program):
    hook = {"type": "system", "subtype": "hook_started", "hook_name": "managed"}
    program.will(hook, INIT, said("The answer"), result(), before_login=[hook])
    assert ask().content == "The answer"


@pytest.mark.parametrize(
    "events, text",
    [
        ([{**INIT, "tools": ["Bash"]}, said("x"), result()], "tools or MCP servers"),
        ([{**INIT, "mcp_servers": [{"name": "unison"}]}, said("x"), result()], "tools or MCP servers"),
        ([{"type": "system", "subtype": "init", "apiKeySource": "none"}, result()], "tools or MCP servers"),
        ([{**INIT, "apiKeySource": "ANTHROPIC_API_KEY"}, said("x"), result()], "ANTHROPIC_API_KEY"),
        ([said("x"), result()], "before saying how it started"),
        ([result()], "did not say how it started"),
        ([INIT, {"type": "control_request", "request": {"subtype": "can_use_tool"}}, result()], "asked for"),
        ([INIT, {"type": "assistant", "message": {"content": [{"type": "tool_use"}]}}, result()], "use a tool"),
        ([INIT, said("half an answer")], "without a complete answer"),
        ([INIT, said("x"), '{"type": "result", "is_er'], "not readable"),
        ([INIT, said("x"), "plain text", result()], "not readable"),
        ([INIT, said("x"), "[1]", result()], "not readable"),
        ([INIT, said(""), result("  ")], "no text"),
        ([INIT, said("x"), result(None)], "no text"),
        ([INIT, said("x"), result("it broke", is_error=True)], "it broke"),  # still labelled "success"
        ([INIT, said("x"), result("it broke", is_error=None)], "it broke"),
        ([INIT, said("x"), result(None, subtype="error_during_execution", errors=["it broke"])], "it broke"),
    ],
)
def test_anything_but_a_complete_answer_fails(program, events, text):
    program.will(*events)
    assert text in failure()


def test_the_exit_status_alone_decides_nothing(program):
    program.will(INIT, said("The answer"), result(), exit=1)
    assert ask().content == "The answer"


def test_a_long_answer_is_joined_from_its_parts(program):
    go_on = {"type": "user", "message": {"role": "user", "content": "Output token limit hit. Resume directly"}}
    program.will(INIT, said("One, ", "m1"), said("two, ", "m1"), go_on, said("three", "m2"), result("three"))
    assert ask().content == "One, two, three"


def test_an_attempt_that_was_replaced_is_not_joined(program):
    go_on = {"type": "user", "message": {"role": "user", "content": "Resume directly"}}
    program.will(INIT, said("dropped", "m1"), said("One, ", "m2"), go_on, said("two", "m3"), result("two"))
    assert ask().content == "One, two"


def test_error_output_is_short_and_holds_no_secret(program):
    program.will(INIT, errors="x" * 5000 + " api_key=sk-ant-api03-abcdefghijklmnopqrstuvwxyz0123456789")
    message = failure()
    assert "abcdefghijklmnop" not in message and len(message) < 450


def test_error_output_shows_the_reason_not_the_code_around_it(program):
    places = "\n".join(f"    at step{number} (file:///cli.js:1:{number})" for number in range(12))
    program.will(INIT, errors=f"{'a=b;' * 900}\n\nError: Cannot find module 'needed'\n{places}\n\nNode.js v26.0.0\n")
    assert "Cannot find module 'needed'" in failure()


def test_the_plan_limit(program):
    reached = said("You've hit your 5-hour limit", error="rate_limit", api_error="usage_limit_reached")
    program.will(
        INIT,
        limits(status="rejected"),
        reached,
        result("You've hit your 5-hour limit · resets 3pm", is_error=True, api_error_status=429),
        exit=1,
    )
    message = failure()
    assert "Claude plan limit was reached" in message and "resets 3pm" in message
    assert len(program.runs) == 1


def test_a_refused_sign_in_names_the_command(program):
    program.will(INIT, said("no", error="authentication_failed"), result("no", is_error=True, api_error_status=401))
    assert "claude auth login" in failure()


def test_paid_credits_are_reported(program):
    program.will(INIT, said("x"), limits(status="rejected", isUsingOverage=True), limits(), result())
    assert ask().metadata["paid_credits"] is True


@pytest.mark.parametrize("status, opens", [(529, True), (400, False), (429, False)])
def test_only_service_failures_pause_the_provider(program, status, opens):
    program.will(INIT, result("failed", is_error=True, api_error_status=status))
    provider = ClaudeCLIModelProvider()
    for _ in range(5):
        with pytest.raises(ClaudeCLIError):
            provider.generate_content("x", OPUS)
    assert (provider._circuit_breaker.state.value == "open") is opens


# ---- limits and cleaning up: the fixture checks that nothing stays behind --------------------
@pytest.mark.parametrize("ignore_stop", [False, True])
async def test_cancelling_stops_the_program_and_its_children(monkeypatch, program, ignore_stop):
    monkeypatch.setattr(claude_cli, "_STOP_WAIT", 0.5)
    program.will(INIT, hang=True, child=True, ignore_stop=ignore_stop)
    task = asyncio.create_task(ClaudeCLIModelProvider().async_generate_content("x", OPUS))
    await until(lambda: program.prompts)
    assert is_running(program.runs[0]["child"])
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await until(lambda: not is_running(program.runs[0]["child"]))


def test_a_request_that_takes_too_long(monkeypatch, program):
    monkeypatch.setenv("CLAUDE_CLI_TIMEOUT_SECONDS", "1")
    program.will(INIT, hang=True)
    assert "within 1 seconds" in failure()


async def test_no_more_than_the_allowed_number_run_at_once(monkeypatch, program):
    monkeypatch.setenv("CLAUDE_CLI_MAX_PROCESSES", "1")
    program.will(INIT, hang=True)
    provider = ClaudeCLIModelProvider()
    first = asyncio.create_task(provider.async_generate_content("first", OPUS))
    await until(lambda: program.prompts)
    second = asyncio.create_task(provider.async_generate_content("second", OPUS))
    await asyncio.sleep(0.5)
    assert len(program.runs) == 1
    program.will()
    first.cancel()
    assert (await second).content == "The answer"
    await asyncio.gather(first, return_exceptions=True)


@pytest.mark.parametrize("value", ["none", "0", "-1", "inf", "nan"])
def test_an_unusable_setting_is_announced_and_ignored(monkeypatch, caplog, value):
    monkeypatch.setenv("CLAUDE_CLI_TIMEOUT_SECONDS", value)
    assert claude_cli._setting("CLAUDE_CLI_TIMEOUT_SECONDS", 600.0) == 600.0
    assert "CLAUDE_CLI_TIMEOUT_SECONDS" in caplog.text


async def test_the_end_of_the_server_stops_every_program(program):
    program.will(INIT, hang=True)
    task = asyncio.create_task(ClaudeCLIModelProvider().async_generate_content("x", OPUS))
    await until(lambda: program.prompts)
    claude_cli.stop_all()
    with pytest.raises(ClaudeCLIError, match="without a complete answer"):
        await task


def test_a_terminated_server_leaves_no_program(program, tmp_path):
    program.will(INIT, hang=True)
    code = (
        "import asyncio; from providers.claude_cli import ClaudeCLIModelProvider as P\n"
        f"asyncio.run(P().async_generate_content('x', {OPUS!r}))"
    )
    environment = {**os.environ, "TMPDIR": str(tmp_path / "killed"), "UNISON_AUTH_DIR": str(store.auth_dir())}
    (tmp_path / "killed").mkdir()
    server = subprocess.Popen([sys.executable, "-c", code], cwd=ROOT, env=environment, stderr=subprocess.DEVNULL)
    try:
        asyncio.run(until(lambda: program.prompts, 60))
        server.send_signal(signal.SIGTERM)
        assert server.wait(10) == -signal.SIGTERM
    finally:
        server.kill()
    asyncio.run(until(lambda: not is_running(program.runs[0]["pid"])))
    assert not list((tmp_path / "killed").iterdir()), "the system prompt was left behind"


def saves_when_stopped(program):
    """Let the program need a moment when it is asked to stop, like Claude Code while it saves a renewed sign-in."""

    seen = program.folder / "saved"
    source = (program.folder / "claude").read_text()
    save = f"(time.sleep(0.3), open({str(seen)!r}, 'w').close(), os._exit(0))"
    handler = f"import signal\nsignal.signal(15, lambda *_: {save})\nrecord()"
    (program.folder / "claude").write_text(source.replace("record()\nquestion", f"{handler}\nquestion"))
    program.will(INIT, hang=True)
    return seen


def test_the_end_of_the_server_lets_a_program_finish_first(program):
    seen = saves_when_stopped(program)

    async def run():
        task = asyncio.create_task(ClaudeCLIModelProvider().async_generate_content("x", OPUS))
        await until(lambda: program.prompts)
        claude_cli.stop_all()
        await asyncio.gather(task, return_exceptions=True)

    asyncio.run(run())
    assert seen.exists()


def test_a_program_that_cannot_start(program):
    (program.folder / "claude").write_text("#!/no/such/interpreter\n")
    assert "could not be started" in failure()


# ---- models and the acceptance ------------------------------------------------------------
def test_nothing_is_offered_without_the_current_acceptance(program):
    provider = ClaudeCLIModelProvider()
    assert set(provider.list_models()) == {OPUS, "claude-cli/sonnet", "claude-cli/haiku", "claude-cli/fable"}
    for prepare, reason in (
        (store.remove_claude_acceptance, "is off"),
        (lambda: store.save_claude_acceptance(claude.WARNING_VERSION - 1), "has changed"),
        (lambda: store.save_claude_acceptance(claude.WARNING_VERSION + 1), "has changed"),
    ):
        prepare()
        assert provider.list_models() == [] and provider.get_capabilities_by_rank() == []
        with pytest.raises(ValueError, match=reason) as caught:
            provider.generate_content("x", OPUS)
        assert "auth enable claude" in str(caught.value)
    assert program.runs == []


def test_an_unreadable_acceptance_sends_nothing_and_keeps_its_names(monkeypatch, program):
    monkeypatch.setenv("UNISON_PREFER_SUBSCRIPTIONS", "true")
    provider = ClaudeCLIModelProvider()
    assert provider.validate_model_name("opus")
    (store.auth_dir() / store.CLAUDE_FILE).write_text("{")
    assert provider.validate_model_name("opus")
    with pytest.raises(ClaudeCLIError, match="auth enable claude"):
        provider.generate_content("x", "opus")
    assert not ClaudeCLIModelProvider().list_models() and program.runs == []


def test_a_missing_program(monkeypatch, tmp_path, program):
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    folder = tmp_path / "home" / ".local" / "bin"
    assert {"~/.local/bin", "/opt/homebrew/bin"} < set(claude._INSTALL_FOLDERS)
    monkeypatch.setattr(claude, "_INSTALL_FOLDERS", ("~/.local/bin",))  # not where the developer installed it
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    provider = ClaudeCLIModelProvider()
    assert "was not found" in (provider.availability_problem() or "")
    with pytest.raises(ValueError, match="was not found"):
        provider.generate_content("x", OPUS)
    folder.mkdir(parents=True)
    (folder / "claude").symlink_to(program.folder / "claude")
    assert claude.find_program() == str(folder / "claude") and OPUS in provider.list_models()
    assert claude_cli._environment(tmp_path, str(folder / "claude"))["PATH"] == f"/usr/bin:/bin{os.pathsep}{folder}"


def test_ordinary_names_only_with_the_preference_and_never_for_fable(monkeypatch):
    provider = ClaudeCLIModelProvider()
    assert not any(provider.validate_model_name(name) for name in ("opus", "sonnet", "claude", "haiku", "fable"))
    monkeypatch.setenv("UNISON_PREFER_SUBSCRIPTIONS", "true")
    assert provider.get_capabilities("opus").model_name == OPUS
    assert provider.get_capabilities("claude").model_name == "claude-cli/sonnet"
    assert not provider.validate_model_name("fable") and provider.validate_model_name("claude-cli/fable")


@pytest.mark.parametrize("category", list(ToolModelCategory))
def test_fable_is_never_chosen_automatically(category):
    provider = ClaudeCLIModelProvider()
    assert provider.get_preferred_model(category, provider.list_models()) in (
        OPUS,
        "claude-cli/sonnet",
        "claude-cli/haiku",
    )
    assert provider.get_preferred_model(category, ["claude-cli/fable"]) is None


def test_batches_are_refused():
    provider = ClaudeCLIModelProvider()
    assert not provider.can_batch_model(OPUS) and provider.explain_batch_refusal("gpt-5") is None
    assert "batch" in provider.explain_batch_refusal(OPUS)
    with pytest.raises(ValueError, match="batch"):
        provider.submit_batch(OPUS, [])


@pytest.mark.parametrize(
    "change",
    [
        {"upstream_model": "--settings"},
        {"upstream_model": ""},
        {"model_name": "opus"},
        {"aliases": ["opus"]},
        {"model_name": "claude-cli/fable", "upstream_model": "fable", "preferred_aliases": ["fable"]},
    ],
)
def test_a_custom_catalog_cannot_add_options_or_ordinary_names_for_fable(monkeypatch, tmp_path, caplog, change):
    entry = {"model_name": OPUS, "upstream_model": "opus", "context_window": 1000, "max_output_tokens": 100, **change}
    catalog = tmp_path / "catalog.json"
    catalog.write_text(json.dumps({"models": [entry]}))
    with pytest.raises(ValueError):
        ClaudeCLIModelRegistry(str(catalog))
    monkeypatch.setenv("CLAUDE_CLI_MODELS_CONFIG_PATH", str(catalog))
    with caplog.at_level(logging.WARNING):
        assert ClaudeCLIModelProvider().list_models() == []
    assert "catalog" in caplog.text


# ---- the warning ----------------------------------------------------------------------------
def test_the_warning_says_what_it_must():
    text = " ".join(claude.WARNING.split())
    for part in (
        "does not permit third-party applications to offer Claude login",
        "route requests through plan credentials on behalf of their users",
        "ordinary use of its own applications",
        "routing third-party traffic against plan limits",
        "has not said whether",
        "It may.",
        "without notice, which can affect your account",
        "charged to those credits without asking",
        "Fable",
        "Turning credits off",
        "preferred route for third-party tools",
        "monthly API credits",
        "only for your own requests, on your own machine",
        claude.LEGAL_PAGE,
        claude.HELP_ARTICLE,
    ):
        assert part in text


def test_the_documented_warning_is_the_same_and_comes_first():
    page = (ROOT / "docs" / "subscriptions.md").read_text(encoding="utf-8")
    quoted = " ".join(line.removeprefix(">").strip() for line in page.splitlines() if line.startswith(">"))
    assert " ".join(claude.WARNING.split()) in " ".join(quoted.split())
    section = page.split("## Claude plan", 1)[1]
    assert section.index("> ") < section.index("auth enable claude")

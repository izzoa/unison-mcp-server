"""The Claude plan inside the server: who serves a name, what is said about it, and that cancelling stops the program."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import threading

import anyio
import pytest

import handlers.tool_handlers as tool_handlers
from providers.shared import ModelResponse, ProviderType
from providers.shared.plan_names import PAID_CREDITS
from tests.fake_claude import INIT, is_running, limits, result, said
from tests.test_claude_cli_provider import OPUS, ROOT, program, saves_when_stopped, until  # noqa: F401  (a fixture)
from tests.test_plan_routing import call, clean, error_of, served_by, sign_in, start, step  # noqa: F401  (a fixture)
from tools.registry import ToolRegistry
from utils.subscription_auth import claude, store

pytestmark = pytest.mark.skipif(os.name != "posix", reason="the stand-in program needs a Unix shell")

ENABLE = "auth enable claude"
PREFER = {"UNISON_PREFER_SUBSCRIPTIONS": "true"}
CONSENSUS = {"step": "Tea?", "step_number": 1, "total_steps": 2, "next_step_required": True, "findings": "none"}


@pytest.fixture
def no_update_check(monkeypatch):
    monkeypatch.setattr("tools.version.fetch_github_version", lambda: None)


# ---- starting -----------------------------------------------------------------------------
def test_an_acceptance_alone_is_enough_to_start_and_is_announced(monkeypatch, caplog, program):  # noqa: F811
    registry = start(monkeypatch)
    assert served_by(registry, OPUS) == ProviderType.CLAUDE_CLI
    assert claude.short_warning() in caplog.text
    assert program.runs == [], "a start runs no program"


def test_a_start_with_nothing_names_the_command(monkeypatch):
    store.remove_claude_acceptance()
    with pytest.raises(ValueError, match=ENABLE):
        start(monkeypatch)


def test_a_start_without_an_acceptance_says_nothing(monkeypatch, caplog):
    store.remove_claude_acceptance()
    start(monkeypatch, "GEMINI_API_KEY")
    assert "Claude plan" not in caplog.text and "Claude Code" not in caplog.text


def test_an_acceptance_that_no_longer_counts_is_announced(monkeypatch, caplog):
    store.save_claude_acceptance(claude.WARNING_VERSION + 1)
    start(monkeypatch, "GEMINI_API_KEY")
    assert "Claude plan models cannot be used" in caplog.text and ENABLE in caplog.text


@pytest.mark.parametrize("own_list, warned", [("", True), ("haiku", False)])
def test_an_anthropic_allowlist_that_does_not_cover_the_plan_is_announced(monkeypatch, caplog, own_list, warned):
    settings = {"ANTHROPIC_ALLOWED_MODELS": "opus", "CLAUDE_CLI_ALLOWED_MODELS": own_list}
    start(monkeypatch, "ANTHROPIC_API_KEY", **settings)
    assert ("Set CLAUDE_CLI_ALLOWED_MODELS" in caplog.text) is warned


# ---- who serves a name ----------------------------------------------------------------------
@pytest.mark.parametrize("name", [OPUS, "CLAUDE-CLI/Opus", "claude-cli/unknown"])
async def test_a_plan_name_that_is_off_reaches_nobody(monkeypatch, tmp_path, name, program):  # noqa: F811
    store.remove_claude_acceptance()
    registry = start(monkeypatch, "OPENROUTER_API_KEY", "ANTHROPIC_API_KEY", "CUSTOM_API_URL")
    assert served_by(registry, name) in (None, ProviderType.CLAUDE_CLI)
    text = await error_of("chat", prompt="x", model=name, working_directory_absolute_path=str(tmp_path))
    assert ENABLE in text and program.runs == []


def test_ordinary_names_keep_their_provider_without_the_preference(monkeypatch):
    registry = start(monkeypatch, "ANTHROPIC_API_KEY")
    for name in ("opus", "sonnet", "haiku"):
        assert served_by(registry, name) == ProviderType.ANTHROPIC


def test_a_preferred_plan_takes_family_names_but_not_fable_or_full_names(monkeypatch):
    registry = start(monkeypatch, "ANTHROPIC_API_KEY", "OPENROUTER_API_KEY", **PREFER)
    for name in ("opus", "sonnet", "haiku", "claude"):
        assert served_by(registry, name) == ProviderType.CLAUDE_CLI, name
    for name in ("fable", "claude-opus-4-1"):
        assert served_by(registry, name) != ProviderType.CLAUDE_CLI, name


@pytest.mark.parametrize("missing_at_start", [True, False])
async def test_a_preferred_plan_whose_program_is_missing(monkeypatch, caplog, tmp_path, missing_at_start):
    """Missing at the start: other providers serve the ordinary names. Later: the names fail, and nobody else is paid."""

    def remove():
        monkeypatch.setattr(claude, "find_program", lambda: None)

    if missing_at_start:
        remove()
    registry = start(monkeypatch, "ANTHROPIC_API_KEY", **PREFER)
    assert ("ordinary Claude names now use other providers" in caplog.text) is missing_at_start
    remove()
    expected = ProviderType.ANTHROPIC if missing_at_start else ProviderType.CLAUDE_CLI
    assert served_by(registry, "opus") == expected
    assert registry.get_preferred_fallback_model().startswith("claude-cli/") is not missing_at_start
    text = await error_of("chat", prompt="x", model=OPUS, working_directory_absolute_path=str(tmp_path))
    assert "was not found" in text


def test_the_allowlist(monkeypatch):
    registry = start(monkeypatch, CLAUDE_CLI_ALLOWED_MODELS="haiku")
    assert served_by(registry, "claude-cli/haiku") == ProviderType.CLAUDE_CLI
    assert set(registry.get_available_models(respect_restrictions=True)) == {"claude-cli/haiku"}
    with pytest.raises(ValueError, match="not allowed"):
        registry.get_provider(ProviderType.CLAUDE_CLI).generate_content("x", OPUS)


# ---- Fable is used only by name ---------------------------------------------------------------
@pytest.mark.parametrize("prefer", [{}, PREFER])
def test_automatic_choice_never_gives_fable(monkeypatch, prefer):
    registry = start(monkeypatch, **prefer)
    assert registry.get_preferred_fallback_model().startswith("claude-cli/")
    assert registry.get_preferred_fallback_model() != "claude-cli/fable"
    registry = start(monkeypatch, CLAUDE_CLI_ALLOWED_MODELS="fable", **prefer)
    with pytest.raises(ValueError, match="only when you name it: claude-cli/fable$"):
        registry.get_preferred_fallback_model()
    registry = start(monkeypatch, "GEMINI_API_KEY", CLAUDE_CLI_ALLOWED_MODELS="fable", **prefer)
    assert "fable" not in registry.get_preferred_fallback_model()


@pytest.mark.parametrize("prefer, named", [({}, True), (PREFER, False)])
async def test_descriptions_never_recommend_fable_as_the_preferred_plan(monkeypatch, prefer, named):
    monkeypatch.setattr("tools.shared.base_tool.BaseTool.is_effective_auto_mode", lambda self: True)
    start(monkeypatch, "GEMINI_API_KEY", **prefer)
    schema = ToolRegistry().get_tool_instance("chat").get_input_schema()["properties"]["model"]["description"]
    assert "claude-cli/opus" in schema
    assert ("claude-cli/fable" in schema) is named


# ---- what responses and listings say ------------------------------------------------------------
@pytest.mark.parametrize("credits, payer", [(False, "Claude plan login"), (True, PAID_CREDITS)])
async def test_chat_says_who_paid(monkeypatch, tmp_path, program, credits, payer):  # noqa: F811
    program.will(INIT, said("The answer"), limits(isUsingOverage=credits), result())
    start(monkeypatch)
    answer = await call("chat", prompt="x", model=OPUS, working_directory_absolute_path=str(tmp_path))
    metadata = answer["metadata"]
    assert "The answer" in answer["content"] and metadata["charged_to"] == payer
    assert (metadata["model_requested"], metadata["model_resolved"]) == (OPUS, "claude-opus-5-6")


async def test_consensus_asks_both_plans(monkeypatch, program):  # noqa: F811
    start(monkeypatch)
    models = [{"model": OPUS}, {"model": "claude-cli/haiku"}]
    answers = (await call("consensus", **CONSENSUS, models=models))["accumulated_responses"]
    assert [entry["metadata"]["charged_to"] for entry in answers] == ["Claude plan login"] * 2
    assert len(program.prompts) == 2


@pytest.mark.parametrize("name, settings", [(OPUS, {}), ("opus", PREFER)])
async def test_waiting_for_a_program_does_not_use_up_a_models_time(monkeypatch, program, name, settings):  # noqa: F811
    monkeypatch.setenv("CLAUDE_CLI_MAX_PROCESSES", "1")
    start(monkeypatch, **settings)
    running, most, limits_seen, wait_for = 0, 0, [], asyncio.wait_for

    async def counted(call, timeout):
        nonlocal running, most
        if timeout != 120.0:
            return await wait_for(call, timeout)
        running, limits_seen[:] = running + 1, [*limits_seen, timeout]
        most = max(most, running)
        try:
            return await wait_for(call, timeout)
        finally:
            running -= 1

    monkeypatch.setattr("tools.consensus.asyncio.wait_for", counted)
    models = [{"model": name, "stance": stance} for stance in ("for", "against")]
    both = await asyncio.gather(*(call("consensus", **CONSENSUS, models=models) for _ in range(2)))
    answers = [answer for result in both for answer in result["accumulated_responses"]]
    assert [answer["status"] for answer in answers] == ["success"] * 4
    assert len(limits_seen) == 4 and most == 1, "a model's time started before its program could"


@pytest.mark.parametrize("tool", ["chat", "thinkdeep", "consensus"])
async def test_a_reached_limit_is_sent_to_nobody_else(monkeypatch, tmp_path, program, tool):  # noqa: F811
    reached = said("limit", error="rate_limit", api_error="usage_limit_reached")
    program.will(INIT, reached, result("resets 3pm", is_error=True, api_error_status=429))
    registry = start(monkeypatch, "ANTHROPIC_API_KEY", "OPENROUTER_API_KEY", **PREFER)
    for kind in (ProviderType.ANTHROPIC, ProviderType.OPENROUTER):
        for method in ("generate_content", "async_generate_content", "generate_content_stream"):
            monkeypatch.setattr(
                registry.get_provider(kind), method, lambda *a, **k: pytest.fail("another provider was called")
            )
    if tool == "chat":
        text = await error_of("chat", prompt="x", model="opus", working_directory_absolute_path=str(tmp_path))
    elif tool == "thinkdeep":
        text = json.dumps(await call(tool, **step(tool, last=True, model="opus")))
    else:
        try:
            models = [{"model": "opus"}, {"model": "opus", "stance": "for"}]
            text = json.dumps(await call(tool, **CONSENSUS, models=models))
        except Exception as exc:
            text = str(exc)
    assert "Claude plan limit was reached" in text and "another provider was called" not in text


async def test_listings(monkeypatch, no_update_check, program):  # noqa: F811
    start(monkeypatch, "GEMINI_API_KEY")
    listing, version = (await call("listmodels"))["content"], (await call("version"))["content"]
    assert f"`{OPUS}`" in listing
    for text in (listing, version):
        assert claude.short_warning() in text
    store.remove_claude_acceptance()
    listing, version = (await call("listmodels"))["content"], (await call("version"))["content"]
    for text in (listing, version):
        assert ENABLE in text and "Claude plan use is off" in text
    assert f"`{OPUS}`" not in listing and program.runs == [], "a listing runs no program"


async def test_a_restricted_listing(monkeypatch):
    start(monkeypatch, "GEMINI_API_KEY", CLAUDE_CLI_ALLOWED_MODELS="haiku")
    listing = (await call("listmodels"))["content"]
    assert "`claude-cli/haiku`" in listing and f"`{OPUS}`" not in listing


# ---- cancelling. The fixture checks that no program, child or folder stays behind ------------------
@pytest.mark.parametrize("tool", ["chat", "thinkdeep", "debug", "consensus"])
async def test_cancelling_a_tool_stops_its_programs(monkeypatch, tmp_path, program, tool):  # noqa: F811
    start(monkeypatch)
    handlers = tool_handlers.build_handlers(ToolRegistry())
    if tool == "chat":
        arguments = {"prompt": "x", "model": OPUS, "working_directory_absolute_path": str(tmp_path)}
    elif tool == "consensus":
        arguments = {**CONSENSUS, "models": [{"model": OPUS}, {"model": "claude-cli/haiku"}]}
    else:
        first = await call(tool, handlers, **step(tool, last=False, model=OPUS))
        more = {"step_number": 2, "total_steps": 2, "continuation_id": first["continuation_id"], "model": OPUS}
        arguments = step(tool, last=True, **more)
    program.will(INIT, hang=True, child=True)
    task = asyncio.create_task(call(tool, handlers, **arguments))
    await until(lambda: len(program.prompts) == (2 if tool == "consensus" else 1))
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await until(lambda: not any(is_running(run["child"]) for run in program.runs))


@pytest.mark.parametrize("tool", ["chat", "consensus"])
async def test_a_cancelled_request_lets_the_program_finish_first(monkeypatch, tmp_path, program, tool):  # noqa: F811
    """The MCP library cancels through a scope, which repeats the cancellation until the request has ended."""

    seen = saves_when_stopped(program)
    start(monkeypatch)
    arguments = {"prompt": "x", "model": OPUS, "working_directory_absolute_path": str(tmp_path)}
    if tool == "consensus":
        arguments = {**CONSENSUS, "models": [{"model": OPUS}, {"model": "claude-cli/haiku"}]}
    async with anyio.create_task_group() as group:
        group.start_soon(lambda: call(tool, **arguments))
        await until(lambda: len(program.prompts) == (2 if tool == "consensus" else 1))
        group.cancel_scope.cancel()
    # Before Python 3.12, asyncio.wait_for lets consensus return while the programs are still ending in the background
    await until(seen.exists)


async def test_a_time_limit_reaches_the_user(monkeypatch, tmp_path, program):  # noqa: F811
    monkeypatch.setenv("CLAUDE_CLI_TIMEOUT_SECONDS", "1")
    program.will(INIT, hang=True)
    start(monkeypatch)
    text = await error_of("chat", prompt="x", model=OPUS, working_directory_absolute_path=str(tmp_path))
    assert "CLAUDE_CLI_TIMEOUT_SECONDS" in text


def test_a_client_that_disconnects_leaves_no_program(tmp_path, program):  # noqa: F811
    program.will(INIT, hang=True, child=True)
    (tmp_path / "server").mkdir()
    environment = {**os.environ, "TMPDIR": str(tmp_path / "server"), "UNISON_AUTH_DIR": str(store.auth_dir())}
    arguments = {"prompt": "x", "model": OPUS, "working_directory_absolute_path": str(tmp_path)}
    about = {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "test", "version": "1"}}
    messages = [
        {"id": 1, "method": "initialize", "params": about},
        {"method": "notifications/initialized"},
        {"id": 2, "method": "tools/call", "params": {"name": "chat", "arguments": arguments}},
    ]
    server = subprocess.Popen(
        [sys.executable, "server.py"],
        cwd=ROOT,
        env=environment,
        text=True,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        for message in messages:
            server.stdin.write(json.dumps({"jsonrpc": "2.0", **message}) + "\n")
        server.stdin.flush()
        asyncio.run(until(lambda: program.prompts, 90))
        server.stdin.close()
        server.wait(30)
    finally:
        server.kill()
    asyncio.run(until(lambda: not any(is_running(run["pid"]) or is_running(run["child"]) for run in program.runs)))
    assert not list((tmp_path / "server").glob("unison-claude-*"))


@pytest.mark.parametrize("tool", ["chat", "thinkdeep"])
async def test_other_providers_still_run_in_a_thread(monkeypatch, tmp_path, tool):
    threads = []

    def generate(*_, **__):
        threads.append(threading.current_thread())
        return ModelResponse(content="{}", usage={}, model_name="gemini-2.5-flash", provider=ProviderType.GOOGLE)

    registry = start(monkeypatch, "GEMINI_API_KEY")
    monkeypatch.setattr(registry.get_provider(ProviderType.GOOGLE), "generate_content", generate)
    if tool == "chat":
        await call(tool, prompt="x", model="flash", working_directory_absolute_path=str(tmp_path))
    else:
        monkeypatch.setattr("tools.thinkdeep.ThinkDeepTool.supports_streaming", False)
        await call(tool, **step(tool, last=True, model="flash"))
    assert threads and threading.main_thread() not in threads


async def test_both_plans_together(monkeypatch, tmp_path):
    sign_in()
    registry = start(monkeypatch, **PREFER)
    assert served_by(registry, "gpt-6-luna") == ProviderType.CHATGPT
    assert served_by(registry, "opus") == ProviderType.CLAUDE_CLI
    assert registry.get_preferred_fallback_model().startswith("chatgpt/")


# ---- setup ------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "name", ["CLAUDE_CLI_ALLOWED_MODELS", "CLAUDE_CLI_MAX_PROCESSES", "CLAUDE_CLI_TIMEOUT_SECONDS"]
)
def test_settings_are_documented_and_passed_on_by_the_setup_scripts(name):
    for path in (
        ".env.example",
        "docs/configuration.md",
        "docs/subscriptions.md",
        "run-server.sh",
        "run-server.ps1",
    ):
        assert name in (ROOT / path).read_text(encoding="utf-8"), path


def test_the_catalog_setting_is_documented_and_the_catalog_is_shipped():
    assert "CLAUDE_CLI_MODELS_CONFIG_PATH" in (ROOT / "docs/configuration.md").read_text(encoding="utf-8")
    assert '"conf/claude_cli_models.json"' in (ROOT / "pyproject.toml").read_text(encoding="utf-8")

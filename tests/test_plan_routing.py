"""Which provider serves a plan model, what is said about it, and that nothing changes for everyone else."""

from __future__ import annotations

import asyncio
import json
import logging
import shutil
import subprocess
import threading
import time
from pathlib import Path

import pytest
from mcp.types import TextContent

import handlers.tool_handlers as tool_handlers
import providers.chatgpt as chatgpt_module
import utils.model_restrictions as restrictions
from providers.configure import configure_providers
from providers.registry import ModelProviderRegistry, get_default_registry, set_default_registry
from providers.shared import ModelResponse, ProviderType
from tests.fake_chatgpt import CLIENT_ID, NO_PLAN_SCOPE, FakeOpenAI, account, answer_events, listed, save, sse
from tools.models import ToolModelCategory
from tools.registry import ToolRegistry
from tools.shared.batch_support import BatchRequestRejected, select_batch_provider
from tools.shared.exceptions import ToolExecutionError
from utils.model_context import ModelContext
from utils.subscription_auth import session, store

ROOT = Path(__file__).parent.parent
PLAN = "chatgpt/gpt-6-luna"
LOGIN = "auth login chatgpt"
KEYS = {
    "GEMINI_API_KEY": "k",
    "OPENAI_API_KEY": "k",
    "OPENROUTER_API_KEY": "k",
    "ANTHROPIC_API_KEY": "k",
    "CUSTOM_API_URL": "http://localhost:9/v1",
    "DIAL_API_KEY": "k",
}
OTHER_SETTINGS = ("XAI_API_KEY", "AZURE_OPENAI_API_KEY", "AZURE_OPENAI_ENDPOINT", "CUSTOM_API_KEY")


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    for name in (*KEYS, *OTHER_SETTINGS, "UNISON_PREFER_SUBSCRIPTIONS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(restrictions, "_restriction_service", None)
    monkeypatch.setattr("atexit.register", lambda *_: None)  # every start would add a clean-up for the exit


@pytest.fixture
def openai(monkeypatch):
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.setenv(name, "127.0.0.1")
    fake = FakeOpenAI()
    server = fake.start()
    monkeypatch.setattr(session, "ENDPOINTS", fake.endpoints())
    monkeypatch.setattr(chatgpt_module, "_RETRY_DELAYS", [0.0])
    chatgpt_module._limit_pause.clear()
    yield fake
    chatgpt_module._limit_pause.clear()
    server.shutdown()
    server.server_close()


def sign_in(*slugs, **changes):
    save(**changes)
    entries = tuple(session._shown_models([listed(slug) for slug in slugs or ("gpt-6-luna", "gpt-6-sol")]))
    store.save_chatgpt_models(store.ModelList(CLIENT_ID, time.time(), entries))


def start(monkeypatch, *keys, **settings):
    """Configure providers like a server start with only these keys and settings."""

    for name in keys:
        monkeypatch.setenv(name, KEYS[name])
    for name, value in settings.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(restrictions, "_restriction_service", None)
    registry = ModelProviderRegistry(config={})
    set_default_registry(registry)
    configure_providers(registry)
    return registry


def served_by(registry, name, **options):
    provider = registry.get_provider_for_model(name, **options)
    return provider and provider.get_provider_type()


async def call(tool, handlers=None, **arguments):
    handlers = handlers or tool_handlers.build_handlers(ToolRegistry())
    result = await handlers.handle_call_tool(tool, arguments)
    return json.loads(result[0].text)


async def error_of(tool, **arguments):
    with pytest.raises(ToolExecutionError) as caught:
        await call(tool, **arguments)
    return str(caught.value)


# ---- starting -------------------------------------------------------------------------
def test_a_sign_in_alone_is_enough_to_start(monkeypatch):
    sign_in()
    monkeypatch.setattr(session, "new_client", lambda *_: pytest.fail("the start used the network"))
    registry = start(monkeypatch)
    assert served_by(registry, PLAN) == ProviderType.CHATGPT


@pytest.mark.parametrize(
    "prepare, reason",
    [
        (lambda: None, "not signed in"),
        (lambda: sign_in(scopes=tuple(NO_PLAN_SCOPE.split())), "plan use is off"),
        (lambda: sign_in(access_token="", refresh_token=""), "has ended"),
        (lambda: save(), "list of your ChatGPT models is missing"),
        (lambda: store.save_chatgpt(account().signed_out()), "not signed in"),
    ],
)
def test_starting_with_nothing_usable_names_the_sign_in_command(monkeypatch, prepare, reason):
    store._ensure_dir()
    prepare()
    with pytest.raises(ValueError, match="At least one API configuration") as caught:
        start(monkeypatch)
    assert reason in str(caught.value) and LOGIN in str(caught.value) and "OPENAI_API_KEY" in str(caught.value)


def test_signing_in_later_needs_no_restart(monkeypatch):
    registry = start(monkeypatch, "GEMINI_API_KEY")
    assert served_by(registry, PLAN) is None
    sign_in()
    assert served_by(registry, PLAN) == ProviderType.CHATGPT


# ---- reserved names -------------------------------------------------------------------
@pytest.mark.parametrize(
    "name", [PLAN, "ChatGPT/GPT-6-Luna", "CHATGPT/x", "claude-cli/opus", "Claude-CLI/opus", f" {PLAN}"]
)
@pytest.mark.parametrize("batch", [False, True])
def test_an_unavailable_plan_name_reaches_no_other_provider(monkeypatch, name, batch):
    registry = start(monkeypatch, *KEYS)
    assert served_by(registry, name, require_batch=batch) is None
    assert "not available" in registry.explain_unavailable(name) and name in registry.explain_unavailable(name)


def test_other_names_with_a_slash_still_reach_openrouter(monkeypatch):
    registry = start(monkeypatch, "OPENROUTER_API_KEY")
    assert served_by(registry, "openai/gpt-6-luna") == ProviderType.OPENROUTER
    assert registry.explain_unavailable("openai/gpt-6-luna") is None


async def test_every_message_names_the_command_and_suggests_no_other_model(monkeypatch):
    start(monkeypatch, "GEMINI_API_KEY", "OPENROUTER_API_KEY")
    messages = [await error_of("chat", prompt="x", model=PLAN, working_directory_absolute_path="/tmp")]
    with pytest.raises(BatchRequestRejected) as rejected:
        select_batch_provider(PLAN, get_default_registry())
    messages.append(str(rejected.value))
    with pytest.raises(ValueError) as caught:
        _ = ModelContext(PLAN).provider
    messages.append(str(caught.value))
    messages.append(ToolRegistry().get_tool_instance("chat")._build_model_unavailable_message(PLAN))
    for message in messages:
        assert PLAN in message and LOGIN in message and "gemini" not in message.lower(), message


async def test_an_unknown_plan_model_lists_the_offered_ones(monkeypatch):
    sign_in()
    start(monkeypatch, "OPENROUTER_API_KEY")
    message = await error_of("chat", prompt="x", model="chatgpt/gpt-77", working_directory_absolute_path="/tmp")
    assert "chatgpt/gpt-77" in message and PLAN in message and "chatgpt/gpt-6-sol" in message


async def test_tools_are_listed_when_the_default_model_is_an_unavailable_plan_model(monkeypatch):
    start(monkeypatch, "GEMINI_API_KEY")
    before = await tool_handlers.build_handlers(ToolRegistry()).handle_list_tools()
    monkeypatch.setattr("config.DEFAULT_MODEL", PLAN)
    monkeypatch.setattr(tool_handlers, "DEFAULT_MODEL", PLAN)
    after = await tool_handlers.build_handlers(ToolRegistry()).handle_list_tools()
    assert [tool.name for tool in after] == [tool.name for tool in before]
    assert (await call("listmodels"))["status"] == "success"


def test_a_reserved_name_of_another_provider_is_not_listed(monkeypatch, tmp_path):
    catalog = {"models": [{"model_name": "local", "aliases": ["chatgpt/x"], "context_window": 1000}]}
    (tmp_path / "custom.json").write_text(json.dumps(catalog))
    monkeypatch.setenv("CUSTOM_MODELS_CONFIG_PATH", str(tmp_path / "custom.json"))
    monkeypatch.setattr("providers.custom.CustomProvider._registry", None)  # and put the loaded catalog back afterwards
    monkeypatch.setattr("tools.shared.base_tool.BaseTool._custom_registry_cache", None)
    registry = start(monkeypatch, "OPENROUTER_API_KEY", "CUSTOM_API_URL", OPENROUTER_ALLOWED_MODELS="chatgpt/foo")
    names = [*registry.get_available_models(), *ToolRegistry().get_tool_instance("chat")._get_available_models()]
    assert names and not [name for name in names if name.startswith("chatgpt/")]
    assert not registry.get_preferred_fallback_model().startswith("chatgpt/")


async def test_a_broken_custom_catalog_hides_nothing(monkeypatch, tmp_path):
    (tmp_path / "broken.json").write_text(json.dumps({"models": [{"model_name": "gpt-6-luna", "upstream_model": "x"}]}))
    registry = start(monkeypatch, "GEMINI_API_KEY", CHATGPT_MODELS_CONFIG_PATH=str(tmp_path / "broken.json"))
    assert served_by(registry, "no-such-model") is None
    assert await tool_handlers.build_handlers(ToolRegistry()).handle_list_tools()
    sign_in()
    assert served_by(registry, PLAN) == ProviderType.CHATGPT


@pytest.mark.parametrize("tool", ["planner", "consensus"])
async def test_a_tool_without_a_model_continues_after_a_sign_out(monkeypatch, openai, tmp_path, tool):
    sign_in()
    start(monkeypatch)
    monkeypatch.setattr("config.DEFAULT_MODEL", PLAN)
    chat = {"prompt": "x", "model": PLAN, "working_directory_absolute_path": str(tmp_path)}
    thread = (await call("chat", **chat))["continuation_offer"]["continuation_id"]
    store.save_chatgpt(account().signed_out())
    more = {"step": "Next", "step_number": 1, "total_steps": 3, "next_step_required": True, "continuation_id": thread}
    if tool == "planner":
        assert (await call("planner", **more))["status"] == "pause_for_planning"
    else:
        models = [{"model": PLAN}, {"model": "chatgpt/gpt-6-sol"}]
        text = json.dumps(await call("consensus", **more, findings="x", models=models))
        assert LOGIN in text and "No fallback model" not in text
    with pytest.raises(ValueError, match=LOGIN):
        await call("chat", **{**chat, "continuation_id": thread})


# ---- the preference is off ------------------------------------------------------------
@pytest.mark.parametrize(
    "keys",
    [
        ("GEMINI_API_KEY", "OPENAI_API_KEY"),
        ("OPENROUTER_API_KEY",),
        ("CUSTOM_API_URL",),
        ("DIAL_API_KEY",),
        ("ANTHROPIC_API_KEY", "OPENROUTER_API_KEY"),
        "azure",
    ],
)
def test_a_sign_in_changes_nothing_for_existing_providers(monkeypatch, tmp_path, keys):
    settings = {}
    if keys == "azure":
        catalog = {"models": [{"model_name": "gpt-6-luna", "deployment": "d", "friendly_name": "A", "aliases": []}]}
        (tmp_path / "azure.json").write_text(json.dumps(catalog))
        settings = {
            "AZURE_OPENAI_API_KEY": "k",
            "AZURE_OPENAI_ENDPOINT": "https://x.example",
            "AZURE_MODELS_CONFIG_PATH": str(tmp_path / "azure.json"),
        }
        keys = ()

    def observe():
        registry = start(monkeypatch, *keys, **settings)
        models = registry.get_available_models()
        names = [*models, "gpt-6-luna", "gpt-6-sol", "openai/gpt-6-luna", "nothing-like-this"]
        summaries = ToolRegistry().get_tool_instance("chat")._model_schema_builder._get_ranked_model_summaries()
        return (
            {name: kind for name, kind in models.items() if kind != ProviderType.CHATGPT},
            {name: served_by(registry, name) for name in names if not name.startswith("chatgpt/")},
            [registry.get_preferred_fallback_model(category) for category in ToolModelCategory],
            summaries,
        )

    before = observe()
    sign_in()
    assert observe() == before
    assert before[0], "the setup offers no model, so it proves nothing"
    assert list(get_default_registry().get_available_models())[-1].startswith("chatgpt/")


@pytest.mark.parametrize("auto_mode", [False, True])
def test_descriptions_shown_to_clients_only_gain_a_sentence(monkeypatch, auto_mode):
    monkeypatch.setattr("tools.shared.base_tool.BaseTool.is_effective_auto_mode", lambda self: auto_mode)

    def describe():
        start(monkeypatch, "OPENAI_API_KEY", "GEMINI_API_KEY")
        builder = ToolRegistry().get_tool_instance("chat")._model_schema_builder
        consensus = ToolRegistry().get_tool_instance("consensus").get_input_schema()
        return (
            builder.get_model_field_schema()["description"],
            builder._format_available_models_list(),
            consensus["properties"]["models"]["description"],
        )

    before = describe()
    sign_in("gpt-6.3-astra", "gpt-6-luna", "gpt-6-sol", "gpt-6-astra", "gpt-6.1-sol", "gpt-6.1-terra")
    for old, new in zip(before, describe(), strict=True):
        assert new.startswith(old), new
        added = new.removeprefix(old)
        assert "only when the user asks" in added and "chatgpt/gpt-6.3-astra" in added and "+1 more" in added


def test_an_allowlist_for_the_plan_does_not_hide_other_models(monkeypatch):
    sign_in()
    start(monkeypatch, "GEMINI_API_KEY", CHATGPT_ALLOWED_MODELS="gpt-6-luna")
    builder = ToolRegistry().get_tool_instance("chat")._model_schema_builder
    summaries, _, restricted = builder._get_ranked_model_summaries()
    assert any("gemini" in summary for summary in summaries) and not restricted
    assert "gpt-6-sol" not in builder._plan_models_note(summaries)


def test_a_plan_is_chosen_automatically_when_it_is_the_only_provider(monkeypatch):
    sign_in()
    registry = start(monkeypatch)
    for category in ToolModelCategory:
        assert registry.get_preferred_fallback_model(category).startswith("chatgpt/")
    builder = ToolRegistry().get_tool_instance("chat")._model_schema_builder
    summaries = builder._get_ranked_model_summaries()[0]
    assert summaries[0].startswith("chatgpt/") and builder._plan_models_note(summaries) == ""


def test_no_model_left_explains_the_plan(monkeypatch):
    sign_in()
    registry = start(monkeypatch)
    store.save_chatgpt(account().signed_out())
    with pytest.raises(ValueError, match=f"No models available.*not signed in.*{LOGIN}"):
        registry.get_preferred_fallback_model()


# ---- the preference is on -------------------------------------------------------------
PREFER = {"UNISON_PREFER_SUBSCRIPTIONS": "true"}


def test_a_preferred_plan_answers_ordinary_names_first(monkeypatch):
    sign_in("gpt-6-luna", "gpt-99-new")
    registry = start(monkeypatch, "OPENAI_API_KEY", "OPENROUTER_API_KEY", **PREFER)
    for name in ("gpt-6-luna", "GPT-6-LUNA", "gpt-99-new", PLAN):
        assert served_by(registry, name) == ProviderType.CHATGPT
    assert served_by(registry, "gpt-5.2") == ProviderType.OPENAI
    assert registry.get_preferred_fallback_model(ToolModelCategory.FAST_RESPONSE).startswith("chatgpt/")
    models = registry.get_available_models()
    assert models == {**models, "gpt-6-luna": ProviderType.CHATGPT, PLAN: ProviderType.CHATGPT}
    for name, kind in models.items():
        assert served_by(registry, name) == kind, name


def test_a_preferred_plan_also_answers_the_short_spelling(monkeypatch):
    sign_in("gpt-6-luna", "gpt-99-new")
    registry = start(monkeypatch, "OPENAI_API_KEY", "OPENROUTER_API_KEY", **PREFER)
    assert served_by(registry, "gpt6-luna") == served_by(registry, "gpt99-new") == ProviderType.CHATGPT


@pytest.mark.parametrize("damage", ["missing", "damaged"])
def test_a_lost_model_list_does_not_hand_names_to_an_api_key(monkeypatch, damage):
    sign_in("gpt-6-luna")
    registry = start(monkeypatch, "OPENROUTER_API_KEY", **PREFER)
    assert served_by(registry, "gpt-6-luna") == ProviderType.CHATGPT
    path = store.auth_dir() / store.CHATGPT_MODELS_FILE
    path.unlink() if damage == "missing" else path.write_text("damaged")
    assert served_by(registry, "gpt-6-luna") == ProviderType.CHATGPT


def test_models_of_the_previous_account_are_not_kept(monkeypatch):
    sign_in("gpt-6-luna")
    registry = start(monkeypatch, "OPENROUTER_API_KEY", **PREFER)
    assert served_by(registry, PLAN) == ProviderType.CHATGPT
    save(client_id="another-registration")  # its list has not been loaded yet
    assert served_by(registry, PLAN) is None and served_by(registry, "gpt-6-luna") != ProviderType.CHATGPT


async def test_a_batch_by_ordinary_name_uses_the_limits_of_the_provider_that_runs_it(monkeypatch, tmp_path):
    sign_in("gpt-5.2")
    registry = start(monkeypatch, "OPENROUTER_API_KEY", **PREFER)
    openrouter = type(registry.get_provider(ProviderType.OPENROUTER))
    monkeypatch.setattr(openrouter, "can_batch_model", lambda self, name: name == "gpt-5.2")
    monkeypatch.setattr("tools.chat.ChatTool.execute", lambda self, arguments: _echo_model(arguments))
    (tmp_path / "large.txt").write_text("some words\n" * 14_000)
    chat = {"prompt": "x", "model": "gpt-5.2", "working_directory_absolute_path": str(tmp_path)}
    chat["absolute_file_paths"] = [str(tmp_path / "large.txt")]
    assert "code_too_large" in await error_of("chat", **chat)
    assert (await call("chat", **chat, execution_mode="batch"))["model"] == "gpt-5.2"


def test_descriptions_say_that_the_plan_is_preferred(monkeypatch):
    sign_in("gpt-6-luna")
    start(monkeypatch, "OPENAI_API_KEY", "GEMINI_API_KEY", **PREFER)
    description = ToolRegistry().get_tool_instance("chat")._model_schema_builder.get_model_field_schema()["description"]
    assert PLAN in description and "only when the user asks" not in description


async def test_a_restricted_provider_still_lists_a_name_the_plan_took(monkeypatch):
    sign_in("gpt-5.2")
    start(monkeypatch, "OPENAI_API_KEY", OPENAI_ALLOWED_MODELS="gpt-5.2", **PREFER)
    section = (await call("listmodels"))["content"].split("## OpenAI")[1].split("\n## ")[0]
    assert "`gpt-5.2`" in section and "No models are currently allowed" not in section
    summaries = ToolRegistry().get_tool_instance("chat")._model_schema_builder._get_ranked_model_summaries()[0]
    assert not [
        summary for summary in summaries if summary.startswith("gpt-5.2 ")
    ], "the plan serves it with other limits"


def test_automatic_choice_for_a_batch_considers_the_plan_last(monkeypatch):
    sign_in()
    registry = start(monkeypatch, "OPENROUTER_API_KEY", **PREFER)
    assert registry.get_preferred_fallback_model().startswith("chatgpt/")
    assert not registry.get_preferred_fallback_model(for_batch=True).startswith("chatgpt/")


async def test_a_batch_in_auto_mode_goes_to_a_provider_that_can_run_it(monkeypatch, tmp_path):
    sign_in()
    start(monkeypatch, "GEMINI_API_KEY", **PREFER)
    monkeypatch.setattr("tools.chat.ChatTool.execute", lambda self, arguments: _echo_model(arguments))
    chat = {"prompt": "x", "model": "auto", "working_directory_absolute_path": str(tmp_path)}
    assert (await call("chat", **chat))["model"].startswith("chatgpt/")
    assert "gemini" in (await call("chat", **chat, execution_mode="batch"))["model"]


async def _echo_model(arguments):
    return [TextContent(type="text", text=json.dumps({"model": arguments["model"]}))]


def test_the_preference_changes_nothing_without_a_plan(monkeypatch):
    def observe(**settings):
        registry = start(monkeypatch, "OPENAI_API_KEY", "GEMINI_API_KEY", **settings)
        return registry.get_available_models(), [registry.get_preferred_fallback_model(c) for c in ToolModelCategory]

    assert observe() == observe(**PREFER)


async def test_an_ended_sign_in_keeps_its_ordinary_names(monkeypatch, openai):
    sign_in(access_token="", refresh_token="")
    registry = start(monkeypatch, "OPENAI_API_KEY", **PREFER)
    message = await error_of("chat", prompt="x", model="gpt-6-luna", working_directory_absolute_path="/tmp")
    assert "has ended" in message and LOGIN in message and not openai.sent("/v1/responses")
    store.save_chatgpt(account().signed_out())
    assert served_by(registry, "gpt-6-luna") != ProviderType.CHATGPT


def test_an_unreadable_sign_in_does_not_hand_names_to_an_api_key(monkeypatch):
    sign_in()
    registry = start(monkeypatch, "OPENAI_API_KEY", **PREFER)
    assert served_by(registry, "gpt-6-luna") == ProviderType.CHATGPT
    (store.auth_dir() / store.CHATGPT_FILE).write_text("damaged")
    assert served_by(registry, "gpt-6-luna") == ProviderType.CHATGPT
    with pytest.raises(session.AuthError, match=LOGIN):
        registry.get_provider_for_model("gpt-6-luna").generate_content("x", "gpt-6-luna")


@pytest.mark.parametrize(
    "changes, expected",
    [
        ({"access_token": "", "refresh_token": ""}, "ordinary names of these models fail"),
        ({"scopes": tuple(NO_PLAN_SCOPE.split())}, "ordinary model names now use other providers"),
    ],
)
def test_a_preferred_plan_that_cannot_be_used_is_announced_at_the_start(monkeypatch, caplog, changes, expected):
    sign_in(**changes)
    start(monkeypatch, "OPENAI_API_KEY", **PREFER)
    assert expected in caplog.text and LOGIN in caplog.text


def test_batch_by_ordinary_name_passes_the_plan_over(monkeypatch):
    sign_in("gpt-6-luna")
    registry = start(monkeypatch, "OPENROUTER_API_KEY", **PREFER)
    monkeypatch.setattr(
        type(registry.get_provider(ProviderType.OPENROUTER)), "can_batch_model", lambda self, name: name == "gpt-6-luna"
    )
    assert served_by(registry, "gpt-6-luna", require_batch=True) == ProviderType.OPENROUTER
    assert served_by(registry, PLAN, require_batch=True) is None
    assert "cannot run as a batch" in registry.explain_batch_refusal(PLAN)


# ---- allowlists -----------------------------------------------------------------------
@pytest.mark.parametrize("entry", ["gpt-6-luna", PLAN, " ChatGPT/GPT-6-Luna "])
async def test_the_plan_allowlist_covers_calls_listings_and_automatic_choice(monkeypatch, entry):
    sign_in()
    registry = start(monkeypatch, CHATGPT_ALLOWED_MODELS=entry)
    assert list(registry.get_available_models()) == [PLAN]
    assert {registry.get_preferred_fallback_model(category) for category in ToolModelCategory} == {PLAN}
    message = await error_of("chat", prompt="x", model="chatgpt/gpt-6-sol", working_directory_absolute_path="/tmp")
    assert "not allowed by restriction policy" in message
    assert "chatgpt/gpt-6-sol" not in (await call("listmodels"))["content"]


def test_a_restricted_plan_lists_the_ordinary_names_it_serves(monkeypatch):
    sign_in()
    registry = start(monkeypatch, "OPENAI_API_KEY", CHATGPT_ALLOWED_MODELS="gpt-6-luna", **PREFER)
    models = registry.get_available_models()
    assert models["gpt-6-luna"] == ProviderType.CHATGPT and "gpt-6-sol" not in models


@pytest.mark.parametrize(
    "signed_in, plan_list, warned", [(True, "", True), (True, "gpt-6-luna", False), (False, "", False)]
)
def test_an_openai_allowlist_that_does_not_cover_the_plan_is_announced(
    monkeypatch, caplog, signed_in, plan_list, warned
):
    if signed_in:
        sign_in()
    start(monkeypatch, "OPENAI_API_KEY", OPENAI_ALLOWED_MODELS="o3", CHATGPT_ALLOWED_MODELS=plan_list)
    assert ("Set CHATGPT_ALLOWED_MODELS" in caplog.text) is warned


# ---- what responses say ---------------------------------------------------------------
async def test_chat_says_who_paid(monkeypatch, openai, tmp_path):
    sign_in()
    start(monkeypatch, "OPENAI_API_KEY")
    result = await call("chat", prompt="x", model=PLAN, working_directory_absolute_path=str(tmp_path))
    metadata = result["metadata"]
    assert metadata["provider_used"] == "chatgpt" and metadata["charged_to"] == "ChatGPT account"
    assert "model_resolved" not in metadata

    openai.responses = [(200, sse(*answer_events(model="gpt-6-luna-0101")), {})]
    metadata = (await call("chat", prompt="x", model=PLAN, working_directory_absolute_path=str(tmp_path)))["metadata"]
    assert (metadata["model_requested"], metadata["model_resolved"]) == (PLAN, "gpt-6-luna-0101")


async def test_a_preferred_name_reports_the_plan_model(monkeypatch, openai, tmp_path):
    sign_in()
    start(monkeypatch, "OPENAI_API_KEY", **PREFER)
    result = await call("chat", prompt="x", model="gpt-6-luna", working_directory_absolute_path=str(tmp_path))
    metadata = result["metadata"]
    assert metadata["charged_to"] == "ChatGPT account"
    assert (metadata["model_requested"], metadata["model_resolved"]) == ("gpt-6-luna", PLAN)


async def test_overlapping_chats_report_their_own_model(monkeypatch, openai, tmp_path):
    sign_in()
    registry = start(monkeypatch, "GEMINI_API_KEY")
    answer = ModelResponse(content="ok", usage={}, model_name="gemini-3.8-flash", provider=ProviderType.GOOGLE)
    running, release = threading.Event(), threading.Event()

    def slow(*_, **__):
        running.set()
        assert release.wait(30)
        return answer

    monkeypatch.setattr(registry.get_provider(ProviderType.GOOGLE), "generate_content", slow)
    handlers = tool_handlers.build_handlers(ToolRegistry())  # one server: both calls share the tool object
    folder = {"prompt": "x", "working_directory_absolute_path": str(tmp_path)}
    first = asyncio.create_task(call("chat", handlers, model="gemini-3.8-flash", **folder))
    assert await asyncio.to_thread(running.wait, 30)
    try:
        second = await call("chat", handlers, model=PLAN, **folder)
    finally:
        release.set()
    metadata = (await first)["metadata"]
    assert metadata["model_used"] == "gemini-3.8-flash" and "charged_to" not in metadata
    assert second["metadata"]["model_used"] == PLAN and second["metadata"]["charged_to"] == "ChatGPT account"


def step(tool, *, last, **more):
    arguments = {"step": "Look", "step_number": 1, "total_steps": 1 if last else 2, "next_step_required": not last}
    arguments |= {"findings": "none", "model": PLAN, "confidence": "low"}
    return {**arguments, **({"hypothesis": "h"} if tool == "debug" else {}), **more}


@pytest.mark.parametrize("tool", ["thinkdeep", "debug"])
async def test_a_workflow_step_names_the_plan_only_when_it_used_it(monkeypatch, openai, tool):
    sign_in()
    start(monkeypatch, "OPENAI_API_KEY")
    handlers = tool_handlers.build_handlers(ToolRegistry())
    first = await call(tool, handlers, **step(tool, last=False))
    assert not openai.bodies()
    assert not {"provider_used", "model_used", "charged_to"} & set(first["metadata"]), first["metadata"]

    openai.responses = [(200, sse(*answer_events(model="gpt-6-luna-0101")), {})]
    # The second step of the same investigation: debug calls no model on a single finding.
    more = {"step_number": 2, "total_steps": 2, "continuation_id": first["continuation_id"]}
    last = await call(tool, handlers, **step(tool, last=True, **more))
    assert len(openai.bodies()) == 1
    assert last["metadata"]["charged_to"] == "ChatGPT account" and last["metadata"]["model_used"] == PLAN
    assert last["metadata"]["model_resolved"] == "gpt-6-luna-0101"


async def test_consensus_says_who_paid_for_each_model(monkeypatch, openai):
    sign_in()
    start(monkeypatch)
    openai.responses = [(200, sse(*answer_events(model="gpt-6-luna-0101")), {})] * 2
    arguments = {"step": "Tea?", "step_number": 1, "total_steps": 2, "next_step_required": True, "findings": "none"}
    result = await call("consensus", **arguments, models=[{"model": PLAN}, {"model": "chatgpt/gpt-6-sol"}])
    paid = [entry["metadata"].get("charged_to") for entry in result["accumulated_responses"]]
    assert paid == ["ChatGPT account"] * 2
    luna = next(entry["metadata"] for entry in result["accumulated_responses"] if entry["model"] == PLAN)
    assert (luna["model_requested"], luna["model_resolved"]) == (PLAN, "gpt-6-luna-0101")


@pytest.mark.parametrize("tool", ["chat", "thinkdeep", "consensus"])
async def test_a_failed_plan_request_is_sent_to_nobody_else(monkeypatch, openai, tmp_path, tool):
    sign_in()
    registry = start(monkeypatch, "OPENAI_API_KEY", "GEMINI_API_KEY", "OPENROUTER_API_KEY", **PREFER)
    for kind in (ProviderType.OPENAI, ProviderType.GOOGLE, ProviderType.OPENROUTER):
        for method in ("generate_content", "async_generate_content", "generate_content_stream"):
            monkeypatch.setattr(
                registry.get_provider(kind), method, lambda *a, **k: pytest.fail("another provider was called")
            )
    limit = {"error": {"code": "subscription_sharing_usage_limit_exceeded", "message": "limit"}}
    openai.responses = [(429, limit, {})] * 3
    if tool == "chat":
        text = await error_of("chat", prompt="x", model="gpt-6-luna", working_directory_absolute_path=str(tmp_path))
    elif tool == "thinkdeep":
        text = json.dumps(await call(tool, **step(tool, last=True, model="gpt-6-luna")))
    else:
        arguments = {"step": "Tea?", "step_number": 1, "total_steps": 2, "next_step_required": True, "findings": "x"}
        models = [{"model": "gpt-6-luna"}, {"model": PLAN, "stance": "for"}]
        try:
            text = json.dumps(await call(tool, **arguments, models=models))
        except ToolExecutionError as exc:
            text = str(exc)
    assert "usage limit was reached" in text and "another provider was called" not in text


# ---- listmodels and version -----------------------------------------------------------
@pytest.fixture
def no_update_check(monkeypatch):
    monkeypatch.setattr("tools.version.fetch_github_version", lambda: None)


async def test_listings_show_an_available_plan(monkeypatch, no_update_check):
    sign_in()
    start(monkeypatch)
    listing, version = await call("listmodels"), (await call("version"))["content"]
    assert "## ChatGPT plan ✅" in listing["content"] and f"`{PLAN}`" in listing["content"]
    assert "Also answers to" not in listing["content"] and listing["metadata"]["configured_providers"] == 1
    assert "**ChatGPT plan**: ✅" in version
    assert session.USAGE_SETTINGS in listing["content"] and session.USAGE_SETTINGS in version


async def test_listings_show_how_to_get_an_unavailable_plan(monkeypatch, no_update_check, caplog):
    start(monkeypatch, "GEMINI_API_KEY")
    assert "ChatGPT" not in caplog.text, "a start without a sign-in says nothing"
    assert (await call("listmodels"))["metadata"]["configured_providers"] == 1
    for text in ((await call("listmodels"))["content"], (await call("version"))["content"]):
        line = next(line for line in text.splitlines() if "ChatGPT" in line and "❌" in line)
        assert LOGIN in text[text.index(line) :]


async def test_the_listing_names_what_a_preferred_plan_takes_over(monkeypatch):
    sign_in("gpt-6-luna")
    start(monkeypatch, "OPENAI_API_KEY", **PREFER)
    assert "Also answers to `gpt-6-luna`" in (await call("listmodels"))["content"]


# ---- setup script and docs ------------------------------------------------------------
@pytest.mark.parametrize("plan_exit, key, warned", [(1, "", True), (0, "", False), (1, "real", False)])
def test_the_setup_script_accepts_a_plan_instead_of_a_key(tmp_path, plan_exit, key, warned):
    text = (ROOT / "run-server.sh").read_text()
    function = text[text.index("check_api_keys() {") : text.index("# Environment Variable Parsing Function")]
    python = tmp_path / "python with space"
    python.write_text(f'#!/bin/bash\n[[ "$*" == *"server.py auth status --quiet" ]] || exit 9\nexit {plan_exit}\n')
    python.chmod(0o755)
    script = 'print_success() { echo "$1"; }; print_warning() { echo "$1"; }; print_info() { echo "$1"; }\n'
    script += "get_script_dir() { echo /nowhere; }\n" + function + '\ncheck_api_keys "$1"\n'
    run = subprocess.run(
        ["/bin/bash", "-c", script, "x", str(python)],
        env={"GEMINI_API_KEY": key, "PATH": "/usr/bin:/bin"},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert run.returncode == 0, run.stderr
    assert ("No API keys found" in run.stdout) is warned


@pytest.mark.skipif(shutil.which("pwsh") is None, reason="PowerShell is not installed")
@pytest.mark.parametrize("folder", ["/some/where   # a comment", '"/some/where"  # a comment', "/some/where"])
@pytest.mark.parametrize("plan_exit, warned", [(1, True), (0, False)])
def test_the_windows_setup_script_accepts_a_plan_instead_of_a_key(tmp_path, plan_exit, warned, folder):
    (tmp_path / ".env").write_text(f"GEMINI_API_KEY=\nCUSTOM_API_KEY=#own\nUNISON_AUTH_DIR={folder}\n")
    python = tmp_path / "python with space"
    python.write_text(
        '#!/bin/bash\n[[ "$*" == *"server.py auth status --quiet" && "$UNISON_AUTH_DIR" == /some/where ]] || exit 9\n'
        f"exit {plan_exit}\n"
    )
    python.chmod(0o755)
    script = f"""
    $tree = [System.Management.Automation.Language.Parser]::ParseFile('{ROOT / "run-server.ps1"}', [ref]$null, [ref]$null)
    $kind = [System.Management.Automation.Language.FunctionDefinitionAst]
    $tree.FindAll({{ $args[0] -is $kind }}, $false) | ForEach-Object {{ . ([scriptblock]::Create($_.Extent.Text)) }}
    Import-EnvFile
    $ok = Test-ApiKeys -PythonPath '{python}'
    Write-Host "result=$ok key=$env:CUSTOM_API_KEY"
    """
    run = subprocess.run(
        ["pwsh", "-NoProfile", "-Command", script], cwd=tmp_path, capture_output=True, text=True, timeout=120
    )
    assert ("No valid API keys found" in run.stdout) is warned, run.stdout + run.stderr
    assert f"result={not warned} key=#own" in run.stdout


def test_both_setup_scripts_check_after_installing():
    shell = (ROOT / "run-server.sh").read_text()
    main = shell[shell.index("\nmain() {") :]
    assert main.index("install_dependencies ") < main.index("check_api_keys ")
    windows = (ROOT / "run-server.ps1").read_text()
    workflow = windows[windows.index("function Invoke-PythonWorkflow") :]
    assert workflow.index("Install-Dependencies ") < workflow.index("Test-ApiKeys -PythonPath $pythonPath")


@pytest.mark.parametrize("name", ["UNISON_PREFER_SUBSCRIPTIONS", "CHATGPT_ALLOWED_MODELS", "UNISON_AUTH_DIR"])
def test_settings_are_documented(name):
    for path in (".env.example", "docs/configuration.md", "docs/subscriptions.md"):
        assert name in (ROOT / path).read_text(), path


def test_logs_at_startup_hold_no_account_details(monkeypatch, caplog):
    caplog.set_level(logging.DEBUG)
    sign_in()
    start(monkeypatch)
    assert "SECRET" not in caplog.text and "person@example.com" not in caplog.text

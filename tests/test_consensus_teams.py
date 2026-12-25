"""Consensus teams (OpenSpec change ``consensus-model-teams``).

The real tool classes, registry and server tool handler; only the model calls and OpenRouter's HTTP edge are faked.
No network, no API keys.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
from pathlib import Path

import pytest
from mcp.types import CallToolRequestParams

import utils.consensus_teams as consensus_teams
import utils.model_restrictions as model_restrictions
from providers.base import ModelProvider
from providers.openrouter import OpenRouterProvider
from providers.registry import ModelProviderRegistry, set_default_registry
from providers.shared import ModelCapabilities, ModelResponse, ProviderType
from tests.batch_test_helpers import OpenRouterBatchService, batch_world_factory
from tests.test_claude_cli_provider import program  # noqa: F401  (a fixture)
from tests.test_plan_routing import start
from tools.consensus import ConsensusTool
from tools.listmodels import ListModelsTool
from tools.registry import ToolRegistry
from tools.shared.exceptions import ToolExecutionError
from utils import batch_store as bs
from utils.consensus_batch import PAYLOAD_KEYS, parse_payload
from utils.consensus_teams import load_teams

ROOT = Path(__file__).parent.parent
ENV = "CONSENSUS_TEAMS_CONFIG_PATH"
FLASH, PRO, THIRD = "gemini-3.8-flash", "gemini-4-carbon", "fake-third"
LUNA = "chatgpt/gpt-6-luna"
SECRET = "SECRET-INSTRUCTIONS look for ways this can fail"

REVIEW = [
    {"model": FLASH, "stance": "for"},
    {"model": PRO, "stance": "against", "stance_prompt": SECRET},
    {"model": THIRD},
]
PAIR = [{"model": FLASH, "stance": "for"}, {"model": FLASH, "stance": "against"}]
REVIEW_LABELS = [f"{FLASH}:for", f"{PRO}:against", f"{THIRD}:neutral"]


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv("DISABLED_TOOLS", raising=False)
    monkeypatch.delenv("UNISON_PREFER_SUBSCRIPTIONS", raising=False)
    monkeypatch.setattr(model_restrictions, "_restriction_service", None)
    monkeypatch.setattr(consensus_teams, "_logged", ())


@pytest.fixture
def teams_file(tmp_path, monkeypatch):
    path = tmp_path / "teams.json"
    monkeypatch.setenv(ENV, str(path))

    def write(teams=None, *, text=None):
        if text is None:
            text = json.dumps({"teams": teams or {}})
        path.write_text(text, encoding="utf-8")
        return path

    write({})
    write.path = path
    return write


def team(*members, **extra):
    return {"models": list(members), **extra}


class Fakes:
    """A fake Gemini provider in a real registry, recording every model request."""

    def __init__(self):
        self.requests: list[tuple[str, str, str]] = []
        self.fail: set[str] = set()
        self.registry = ModelProviderRegistry(config={})
        fakes = self

        class Provider(ModelProvider):
            MODEL_CAPABILITIES = {
                name: ModelCapabilities(
                    provider=ProviderType.GOOGLE,
                    model_name=name,
                    friendly_name=name,
                    context_window=200_000,
                    max_output_tokens=8_000,
                    aliases=aliases,
                )
                for name, aliases in {FLASH: ["flash"], PRO: ["pro"], THIRD: []}.items()
            }

            def get_provider_type(self):
                return ProviderType.GOOGLE

            def generate_content(self, prompt, model_name, system_prompt=None, **kwargs):
                fakes.requests.append((model_name, system_prompt, prompt))
                if model_name in fakes.fail:
                    raise RuntimeError("boom")
                return ModelResponse(
                    content=f"verdict of {model_name}", model_name=model_name, provider=ProviderType.GOOGLE
                )

        self.registry.register_provider(ProviderType.GOOGLE, Provider)

    @property
    def models(self):
        return sorted(model for model, _, _ in self.requests)


@pytest.fixture
def fakes(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "dummy-key-for-tests")
    fake = Fakes()
    set_default_registry(fake.registry)
    return fake


def server():
    # ToolRegistry instances share nothing that a team could be kept in; a new one per server
    import handlers.tool_handlers as tool_handlers

    return tool_handlers.build_handlers(ToolRegistry())


def arguments(**extra):
    return {
        "step": "Should we ship it?",
        "step_number": 1,
        "total_steps": 1,
        "next_step_required": False,
        "findings": "my own notes",
        **extra,
    }


async def consensus(handlers=None, **extra):
    result = await (handlers or server()).handle_call_tool("consensus", arguments(**extra))
    return json.loads(result[0].text)


async def refusal(handlers=None, **extra):
    with pytest.raises(ToolExecutionError) as caught:
        await consensus(handlers, **extra)
    return json.loads(str(caught.value))


async def through_mcp(handlers, **extra):
    """A call as a client makes it, checked against the published schema."""

    return await handlers.on_call_tool(None, CallToolRequestParams(name="consensus", arguments=arguments(**extra)))


def answered(response):
    return [(entry["model"], entry["stance"], entry["status"]) for entry in response["accumulated_responses"]]


def schema():
    return ConsensusTool().get_input_schema()


async def listing():
    result = await ListModelsTool().execute({})
    return json.loads(result[0].text)["content"]


def team_section(text):
    assert "## Consensus Teams" in text
    return text.split("## Consensus Teams")[1].split("\n## ")[0]


# ---------------------------------------------------------------------------
# 1.1 reading the file
# ---------------------------------------------------------------------------


class TestFileChoice:
    def test_the_default_location(self, tmp_path, monkeypatch):
        monkeypatch.delenv(ENV, raising=False)
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.setenv("USERPROFILE", str(tmp_path))
        (tmp_path / ".unison").mkdir()
        (tmp_path / ".unison" / "consensus_teams.json").write_text(json.dumps({"teams": {"review": team(*PAIR)}}))
        assert load_teams().names() == ["review"]

    @pytest.mark.parametrize("value", [None, "", "   "])
    def test_a_missing_default_file_is_no_problem_and_an_empty_setting_is_not_set(self, tmp_path, monkeypatch, value):
        if value is None:
            monkeypatch.delenv(ENV, raising=False)
        else:
            monkeypatch.setenv(ENV, value)
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.setenv("USERPROFILE", str(tmp_path))
        result = load_teams()
        assert (result.names(), result.problems) == ([], [])
        assert result.path == str(tmp_path / ".unison" / "consensus_teams.json")
        assert not (tmp_path / ".unison").exists(), "Unison never creates the file"

    def test_the_other_location_replaces_the_default(self, tmp_path, monkeypatch, teams_file):
        monkeypatch.setenv("HOME", str(tmp_path))
        (tmp_path / ".unison").mkdir()
        (tmp_path / ".unison" / "consensus_teams.json").write_text(json.dumps({"teams": {"mine": team(*PAIR)}}))
        teams_file({"other": team(*PAIR)})
        assert load_teams().names() == ["other"]

    def test_a_tilde_is_expanded(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.setenv("USERPROFILE", str(tmp_path))
        monkeypatch.setenv(ENV, "~/t.json")
        (tmp_path / "t.json").write_text(json.dumps({"teams": {"review": team(*PAIR)}}))
        assert load_teams().names() == ["review"]

    @pytest.mark.parametrize("value, reason", [("teams.json", "full path"), ("/nonexistent/x.json", "does not exist")])
    def test_a_relative_path_or_a_missing_override_is_a_problem(self, monkeypatch, value, reason):
        monkeypatch.setenv(ENV, value)
        result = load_teams()
        assert result.names() == [] and reason in " ".join(result.problems)

    def test_a_byte_order_mark_is_accepted(self, teams_file):
        teams_file.path.write_bytes(b"\xef\xbb\xbf" + json.dumps({"teams": {"review": team(*PAIR)}}).encode())
        assert load_teams().names() == ["review"] and load_teams().problems == []

    def test_reading_never_changes_the_file(self, teams_file):
        path = teams_file(text='{"teams": {"review": {"models": [}')
        before = path.read_bytes()
        load_teams()
        assert path.read_bytes() == before


class TestInvalidDefinitions:
    @pytest.mark.parametrize(
        "broken, words",
        [
            (team({"model": FLASH}), ["two"]),
            (team(), ["two"]),
            (team({"model": FLASH}, {"stance": "for"}), ["member 2", "model"]),
            (team({"model": FLASH}, {"model": "  "}), ["member 2", "model"]),
            (team({"model": FLASH}, {"model": FLASH.upper(), "stance": "neutral"}), ["member 2", "twice"]),
            (team({"model": FLASH}, {"model": PRO, "stance_promt": SECRET}), ["member 2", "stance_promt"]),
            (
                team({"model": FLASH}, {"model": PRO, "stance": "supportive", "stance_prompt": SECRET}),
                ["member 2", "stance"],
            ),
            (team({"model": FLASH}, {"model": PRO, "execution_mode": "later"}), ["member 2", "execution_mode"]),
            (team({"model": FLASH}, {"model": PRO, "stance_prompt": [SECRET]}), ["member 2", "stance_prompt"]),
            (team({"model": FLASH}, {"model": 5}), ["member 2", "model"]),
            (team({"model": FLASH}, PRO), ["member 2", "object"]),
            (team(*PAIR, description=3), ["description"]),
            (team(*PAIR, default=True), ["default"]),
            ([SECRET], ["object"]),
        ],
    )
    def test_the_whole_team_is_invalid_and_the_others_stay(self, teams_file, broken, words, caplog):
        path = teams_file({"bad": broken, "good": team(*PAIR)})
        with caplog.at_level("WARNING"):
            result = load_teams()
        assert result.names() == ["good"]
        (problem,) = result.problems
        assert "bad" in problem and all(word in problem for word in words), problem
        assert str(path) in caplog.text and problem in caplog.text
        message = result.explain_missing("bad")
        assert str(path) in message and problem.split(": ", 1)[1] in message and "good" in message
        assert "SECRET" not in problem + message + caplog.text

    @pytest.mark.parametrize("names", [("review", "Review"), ("review", "review")])
    def test_two_teams_with_one_name(self, teams_file, names):
        body = json.dumps(team(*PAIR))
        first, second = (json.dumps(name) for name in names)
        teams_file(text=f'{{"teams": {{{first}: {body}, {second}: {body}, "ok": {body}}}}}')
        result = load_teams()
        assert result.names() == ["ok"] and "two teams have this name" in " ".join(result.problems)
        assert result.find("review") is None

    def test_a_duplicate_key_inside_a_member(self, teams_file):
        member = f'{{"model": "{FLASH}", "stance": "for", "stance": "against"}}'
        teams_file(text=f'{{"teams": {{"bad": {{"models": [{member}, {{"model": "{PRO}"}}]}}}}}}')
        result = load_teams()
        assert result.names() == [] and "stance" in result.problems[0] and "twice" in result.problems[0]

    @pytest.mark.parametrize("name", ["chatgpt/review", "a:b", "", "-x", "a" * 41, "my team"])
    def test_names_with_other_characters(self, teams_file, name):
        teams_file({name: team(*PAIR)})
        result = load_teams()
        assert result.names() == [] and result.problems

    def test_comment_keys_are_ignored(self, teams_file):
        document = {
            "_README": "x",
            "teams": {"_note": "y", "review": {"_why": 1, "models": [dict(PAIR[0], _c=1), PAIR[1]]}},
        }
        teams_file(text=json.dumps(document))
        result = load_teams()
        assert result.names() == ["review"] and result.problems == []

    @pytest.mark.parametrize("text", ["{not json", "[]", '{"teams": []}', '{"teems": {}}', "[" * 100_000])
    def test_a_file_that_cannot_be_used_never_raises(self, teams_file, text):
        teams_file(text=text)
        result = load_teams()
        assert result.names() == [] and result.problems

    @pytest.mark.parametrize("name", ["nobody", "broken0"])
    def test_many_problems_give_a_short_message(self, teams_file, name):
        teams_file({f"broken{i}": {"x" * 250: 1} for i in range(3000)})
        result = load_teams()
        assert len(result.problems) == 3000
        message = result.explain_missing(name)
        assert len(message) < 4000 and "broken0" in message
        if name == "nobody":
            assert "2990 more problems" in message

    @pytest.mark.parametrize("broken", [False, True], ids=["unknown team", "broken team"])
    def test_many_usable_teams_give_a_short_message(self, teams_file, broken):
        members = [{"model": "flash"}, {"model": "pro"}]
        teams = {f"team-with-a-fairly-long-name-{i}": {"models": members} for i in range(3000)}
        teams["bad"] = {}
        teams_file(teams)

        message = load_teams().explain_missing("bad" if broken else "nobody")

        assert len(message) < 4000 and "team-with-a-fairly-long-name-0," in message
        assert "and 2950 more (`listmodels` shows all)" in message

    def test_a_folder_instead_of_a_file(self, tmp_path, monkeypatch):
        monkeypatch.setenv(ENV, str(tmp_path))
        assert load_teams().problems

    def test_a_huge_file_is_not_read(self, teams_file, monkeypatch):
        teams_file({"review": team(*PAIR, description="x" * consensus_teams.MAX_FILE_BYTES)})

        def read(*args, **kwargs):
            raise AssertionError("the file was read")

        monkeypatch.setattr(Path, "read_text", read)
        result = load_teams()
        assert result.names() == [] and "larger than 1024 KiB" in result.problems[0]

    @pytest.mark.parametrize("second", ["review", "other"])
    def test_teams_given_twice_gives_no_team(self, teams_file, second):
        body = json.dumps(team(*PAIR))
        teams_file(text=f'{{"teams": {{"review": {body}}}, "teams": {{"{second}": {body}}}}}')
        result = load_teams()
        assert result.names() == [] and "'teams' is given twice" in result.problems[0]

    @pytest.mark.parametrize(
        "broken",
        [
            team(*PAIR, description="x \ud800"),
            team({"model": FLASH}, {"model": "x\ud800"}),
            team({"model": FLASH}, {"model": PRO, "x\ud800": 1}),
        ],
    )
    async def test_half_a_surrogate_pair_breaks_neither_the_listing_nor_the_error(self, fakes, teams_file, broken):
        teams_file({"review": broken})
        assert "cannot be read" in team_section(await listing())
        error = await refusal(team="review")
        assert "surrogates" in error["content"] and fakes.requests == []


# ---------------------------------------------------------------------------
# 1.2 and 1.4
# ---------------------------------------------------------------------------


def test_the_suite_cannot_resolve_the_developers_own_file():
    result = load_teams()
    assert result.path != os.path.expanduser(os.path.join("~", ".unison", "consensus_teams.json"))
    assert (result.names(), result.problems) == ([], [])


@pytest.mark.parametrize(
    "name", [".env.example", "docs/configuration.md", "docker-compose.yml", "run-server.sh", "run-server.ps1"]
)
def test_the_setting_is_documented_and_passed_through(name):
    assert ENV in (ROOT / name).read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# 2.1 using a team
# ---------------------------------------------------------------------------


class TestUsingATeam:
    async def test_a_team_and_the_same_list_make_the_same_requests(self, fakes, teams_file):
        teams_file({"review": team(*REVIEW)})
        by_team = await consensus(team="review")
        first, fakes.requests = fakes.requests, []
        by_list = await consensus(models=[dict(m) for m in REVIEW])
        assert sorted(first) == sorted(fakes.requests) and len(first) == 3
        assert answered(by_team) == answered(by_list)
        assert [(m, s) for m, s, _ in answered(by_team)] == [(FLASH, "for"), (PRO, "against"), (THIRD, "neutral")]
        systems = {model: system for model, system, _ in first}
        assert "SUPPORTIVE PERSPECTIVE" in systems[FLASH] and SECRET in systems[PRO]
        assert "BALANCED PERSPECTIVE" in systems[THIRD]

    async def test_one_model_with_two_stances(self, fakes, teams_file):
        teams_file({"pair": team(*PAIR)})
        response = await consensus(team="pair")
        assert answered(response) == [(FLASH, "for", "success"), (FLASH, "against", "success")]
        assert len(fakes.requests) == 2

    @pytest.mark.parametrize("name", ["Review", "  review ", "REVIEW"])
    async def test_letter_case_and_spaces(self, fakes, teams_file, name):
        teams_file({"review": team(*PAIR)})
        response = await consensus(team=name)
        assert response["team"]["name"] == "review" and len(fakes.requests) == 2

    async def test_a_team_named_like_a_model(self, fakes, teams_file):
        teams_file({"pro": team(*PAIR)})
        await consensus(team="pro")
        assert fakes.models == [FLASH, FLASH]
        fakes.requests.clear()
        response = await consensus(models=[{"model": "pro"}, {"model": THIRD}])
        assert "team" not in response
        assert [(m, status) for m, _, status in answered(response)] == [("pro", "success"), (THIRD, "success")]
        assert len(fakes.requests) == 2 and FLASH not in fakes.models

    async def test_a_change_applies_to_the_next_call(self, fakes, teams_file):
        teams_file({"review": team(*PAIR)})
        handlers = server()
        await consensus(handlers, team="review")
        teams_file({"review": team({"model": PRO}, {"model": THIRD})})
        fakes.requests.clear()
        await consensus(handlers, team="review")
        assert fakes.models == sorted([PRO, THIRD])

    async def test_both_given(self, fakes, teams_file):
        teams_file({"review": team(*PAIR)})
        error = await refusal(team="review", models=[{"model": PRO}, {"model": THIRD}])
        assert error["metadata"]["team_error"] == "team_and_models"
        assert "team" in error["content"] and "models" in error["content"] and fakes.requests == []

    async def test_a_misspelled_team(self, fakes, teams_file):
        teams_file({"review": team(*PAIR)})
        error = await refusal(team="reveiw")
        assert error["metadata"]["team_error"] == "unknown_team"
        assert "review" in error["content"] and str(teams_file.path) in error["content"] and fakes.requests == []

    async def test_a_broken_team_is_refused_while_a_valid_one_works(self, fakes, teams_file):
        bad = team({"model": FLASH}, {"model": PRO, "stance": "maybe"})
        teams_file({"bad": bad, "good": team(*PAIR)})
        error = await refusal(team="bad")
        assert "member 2" in error["content"] and "stance" in error["content"] and fakes.requests == []
        assert (await consensus(team="good"))["team"]["name"] == "good"

    async def test_neither_a_team_nor_models(self, fakes, teams_file):
        teams_file({"review": team(*PAIR)})
        with pytest.raises(Exception, match="models.*team"):
            await consensus()
        assert fakes.requests == []

    async def test_a_later_step_ignores_the_team(self, fakes, teams_file):
        teams_file({})
        response = await consensus(
            step_number=2, total_steps=2, team="nobody", models=[{"model": FLASH}, {"model": PRO}]
        )
        assert response["status"] != "error" and "team" not in response and fakes.requests == []

    async def test_a_batch_handle_call_ignores_the_team(self, fakes, teams_file):
        with pytest.raises(ToolExecutionError) as caught:
            await ConsensusTool().execute({"batch_handle": "batch_nothing", "team": "nobody", "step_number": 1})
        assert "team_error" not in str(caught.value) and fakes.requests == []

    async def test_the_shared_tool_instance_keeps_no_team(self, fakes, teams_file):
        teams_file({"review": team(*PAIR)})
        handlers = server()
        await consensus(handlers, team="review")
        response = await consensus(handlers, models=[{"model": PRO}, {"model": THIRD}])
        assert "team" not in response and "team" not in json.dumps(response["metadata"])


# ---------------------------------------------------------------------------
# 2.2 the published field
# ---------------------------------------------------------------------------


class TestPublishedSchema:
    async def test_without_a_team_there_is_no_field(self, fakes, teams_file):
        assert "team" not in schema()["properties"]
        with pytest.raises(Exception) as caught:
            await consensus()
        assert "models" in str(caught.value) and "'team'" not in str(caught.value)
        assert "## Consensus Teams" not in await listing()

    def test_a_team_only_adds_its_field(self, teams_file):
        before = schema()
        teams_file({"review": team(*REVIEW, description="SECRET-DESCRIPTION")})
        after = schema()
        field = after["properties"].pop("team")
        assert after == before
        assert field["type"] == "string" and "enum" not in field
        text = field["description"]
        assert "review" in text and "listmodels" in text and "asks" in text and "not both" in text
        assert "SECRET" not in text and FLASH not in text and len(text) <= 800

    @pytest.mark.parametrize("length", [2, 40])
    def test_twelve_teams(self, teams_file, length):
        names = [f"t{n:02d}".ljust(length, "x") for n in range(12)]
        teams_file({name: team(*REVIEW) for name in names})
        text = schema()["properties"]["team"]["description"]
        assert [name for name in names if name in text] == names[:10]
        assert "2 more in `listmodels`" in text and SECRET not in text
        assert len(text) <= 800

    def test_twelve_long_teams_and_a_problem_stay_short(self, teams_file):
        names = [f"t{n:02d}".ljust(40, "x") for n in range(12)]
        teams_file({**{name: team(*PAIR) for name in names}, "bad": team()})
        assert len(schema()["properties"]["team"]["description"]) <= 800

    @pytest.mark.parametrize("how", ["json", "missing", "relative"])
    async def test_a_broken_file_leaves_every_tool_listed(self, fakes, teams_file, monkeypatch, how):
        names = {tool.name for tool in (await server().on_list_tools(None, None)).tools}
        if how == "json":
            teams_file(text="{broken")
        else:
            value = "teams.json" if how == "relative" else str(teams_file.path.parent / "none.json")
            monkeypatch.setenv(ENV, value)
        handlers = server()
        assert {tool.name for tool in (await handlers.on_list_tools(None, None)).tools} == names
        ok = await through_mcp(handlers, models=[{"model": FLASH}, {"model": PRO}])
        assert not ok.is_error and len(fakes.requests) == 2
        fakes.requests.clear()
        refused = await through_mcp(handlers, team="review")
        assert refused.is_error and fakes.requests == []
        assert load_teams().path in refused.content[0].text
        assert {"json": "cannot be read", "missing": "does not exist", "relative": "full path"}[how] in (
            refused.content[0].text
        )

    async def test_the_first_team_needs_a_new_tool_list(self, fakes, teams_file):
        handlers = server()
        await handlers.on_list_tools(None, None)
        teams_file({"review": team(*PAIR)})
        assert (await through_mcp(handlers, team="review")).is_error and fakes.requests == []
        await handlers.on_list_tools(None, None)
        assert not (await through_mcp(handlers, team="review")).is_error and len(fakes.requests) == 2

    async def test_a_new_team_needs_no_new_tool_list_after_the_first(self, fakes, teams_file):
        teams_file({"review": team(*PAIR)})
        handlers = server()
        await handlers.on_list_tools(None, None)
        teams_file({"later": team(*PAIR)})
        assert not (await through_mcp(handlers, team="later")).is_error


# ---------------------------------------------------------------------------
# 2.3 members that cannot run
# ---------------------------------------------------------------------------


@pytest.fixture
def wire(monkeypatch):
    """Real providers and registry; record who would have been asked instead of asking."""

    asked: list[tuple[ProviderType, str]] = []

    async def generate(provider, *, model_name, **kwargs):
        asked.append((provider.get_provider_type(), model_name))
        return ModelResponse(content="ok", model_name=model_name, provider=provider.get_provider_type())

    monkeypatch.setattr("utils.observability.instrumented_async_generate", generate)
    monkeypatch.setattr("atexit.register", lambda *_: None)
    for name in ("GEMINI_API_KEY", "OPENAI_API_KEY", "OPENROUTER_API_KEY", "ANTHROPIC_API_KEY", "XAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    for name in ("CUSTOM_API_URL", "DIAL_API_KEY", "AZURE_OPENAI_API_KEY", "AZURE_OPENAI_ENDPOINT"):
        monkeypatch.delenv(name, raising=False)
    return asked


class TestMembersThatCannotRun:
    async def test_a_member_without_a_provider(self, monkeypatch, wire, teams_file):
        start(monkeypatch, "GEMINI_API_KEY")
        teams_file({"review": team({"model": "flash"}, {"model": "gpt5"}, {"model": "pro"})})
        response = await consensus(team="review")
        assert [status for _, _, status in answered(response)] == ["success", "error", "success"]
        assert response["accumulated_responses"][1]["model"] == "gpt5"
        assert sorted(model for _, model in wire) == ["flash", "pro"]
        assert response["team"]["not_answered"] == ["gpt5:neutral"]

    async def test_a_restricted_member(self, monkeypatch, wire, teams_file):
        start(monkeypatch, "GEMINI_API_KEY", "OPENAI_API_KEY", OPENAI_ALLOWED_MODELS="o4-mini")
        teams_file({"review": team({"model": "flash"}, {"model": "gpt5"})})
        response = await consensus(team="review")
        assert [status for _, _, status in answered(response)] == ["success", "error"]
        assert wire == [(ProviderType.GOOGLE, "flash")]
        section = team_section(await listing())
        assert re.search(r"`gpt5`.*❌", section) and re.search(r"`flash`.*✅", section)

    async def test_a_signed_out_plan_member(self, monkeypatch, wire, teams_file):
        start(monkeypatch, "GEMINI_API_KEY", "OPENROUTER_API_KEY")
        teams_file({"review": team({"model": "flash"}, {"model": LUNA})})
        response = await consensus(team="review")
        failed = response["accumulated_responses"][1]
        assert failed["status"] == "error" and "auth login chatgpt" in json.dumps(failed)
        assert wire == [(ProviderType.GOOGLE, "flash")], "nothing for the plan name goes anywhere else"
        section = team_section(await listing())
        assert re.search(rf"`{LUNA}`.*❌.*auth login chatgpt", section)

    async def test_fable_named_in_a_team_runs_on_the_claude_plan(self, monkeypatch, teams_file, program):  # noqa: F811
        monkeypatch.setattr("atexit.register", lambda *_: None)
        start(monkeypatch)
        teams_file({"review": team({"model": "claude-cli/fable"}, {"model": "claude-cli/haiku"})})
        response = await consensus(team="review")
        assert [(m, status) for m, _, status in answered(response)] == [
            ("claude-cli/fable", "success"),
            ("claude-cli/haiku", "success"),
        ], response
        assert [r["metadata"]["charged_to"] for r in response["accumulated_responses"]] == ["Claude plan login"] * 2
        assert len(program.prompts) == 2
        section = team_section(await listing())
        assert re.search(r"`claude-cli/fable`.*may use paid usage credits.*✅", section)
        assert not re.search(r"`claude-cli/haiku`.*paid usage", section)


# ---------------------------------------------------------------------------
# 2.4 the answer
# ---------------------------------------------------------------------------


class TestAnswer:
    @pytest.mark.parametrize("failing", [set(), {PRO}, {FLASH, PRO, THIRD}])
    async def test_who_took_part(self, fakes, teams_file, failing):
        fakes.fail = failing
        teams_file({"review": team(*REVIEW)})
        response = await consensus(team="review")
        missing = [label for label in REVIEW_LABELS if label.split(":")[0] in failing]
        assert response["team"] == {"name": "review", "members": REVIEW_LABELS, "not_answered": missing}
        note = "gave no answer"
        assert (note in response["next_steps"]) is bool(missing)
        if missing:
            assert ", ".join(missing) in response["next_steps"] and "Tell the user" in response["next_steps"]

    async def test_one_stance_of_a_model_missing(self, fakes, teams_file, monkeypatch):
        teams_file({"pair": team(*PAIR)})

        async def consult(self, config, request):
            status = "error" if config["stance"] == "against" else "success"
            return {"model": config["model"], "stance": config["stance"], "status": status}

        monkeypatch.setattr(ConsensusTool, "_consult_model", consult)
        assert (await consensus(team="pair"))["team"]["not_answered"] == [f"{FLASH}:against"]

    async def test_a_call_made_while_another_waits_does_not_change_its_report(self, fakes, teams_file, monkeypatch):
        teams_file({"pair": team(*PAIR)})
        started, release = asyncio.Event(), asyncio.Event()

        async def consult(self, config, request):
            if config["model"] == FLASH:
                started.set()
                await release.wait()
            return {"model": config["model"], "stance": config.get("stance", "neutral"), "status": "success"}

        monkeypatch.setattr(ConsensusTool, "_consult_model", consult)
        handlers = server()
        waiting = asyncio.create_task(consensus(handlers, team="pair"))
        await started.wait()
        await consensus(handlers, models=[{"model": PRO}, {"model": THIRD}])
        release.set()
        response = await waiting
        labels = [f"{FLASH}:for", f"{FLASH}:against"]
        assert response["team"] == {"name": "pair", "members": labels, "not_answered": []}
        assert response["metadata"]["models_consulted"] == labels

    async def test_a_call_with_models_has_the_same_fields_as_before(self, fakes, teams_file):
        without = await consensus(models=[{"model": FLASH}, {"model": PRO}])
        teams_file({"review": team(*PAIR)})
        with_teams = await consensus(models=[{"model": FLASH}, {"model": PRO}])
        by_team = await consensus(team="review")
        assert set(with_teams) == set(without) and "team" not in with_teams
        assert with_teams["next_steps"] == without["next_steps"]
        assert set(by_team) == set(without) | {"team"}


# ---------------------------------------------------------------------------
# 2.5 continued conversations, through the server's tool handler
# ---------------------------------------------------------------------------


class TestContinuation:
    async def test_from_a_team_to_models(self, fakes, teams_file):
        teams_file({"review": team(*PAIR)})
        handlers = server()
        first = await consensus(handlers, team="review")
        thread = first["continuation_offer"]["continuation_id"]
        fakes.requests.clear()
        response = await consensus(handlers, continuation_id=thread, models=[{"model": PRO}, {"model": THIRD}])
        assert fakes.models == sorted([PRO, THIRD]) and "team" not in response

    async def test_from_models_to_a_team(self, fakes, teams_file):
        teams_file({"review": team(*PAIR)})
        handlers = server()
        first = await consensus(handlers, models=[{"model": PRO}, {"model": THIRD}])
        fakes.requests.clear()
        response = await consensus(
            handlers, continuation_id=first["continuation_offer"]["continuation_id"], team="review"
        )
        assert fakes.models == [FLASH, FLASH] and response["team"]["name"] == "review"

    async def test_nothing_named_uses_the_teams_current_definition(self, fakes, teams_file):
        teams_file({"review": team(*PAIR)})
        handlers = server()
        first = await consensus(handlers, team="Review")
        thread = first["continuation_offer"]["continuation_id"]
        teams_file({"review": team({"model": PRO}, {"model": THIRD})})
        fakes.requests.clear()
        response = await consensus(handlers, continuation_id=thread)
        assert fakes.models == sorted([PRO, THIRD])
        assert response["team"]["members"] == [f"{PRO}:neutral", f"{THIRD}:neutral"]

    async def test_a_deleted_team_is_refused(self, fakes, teams_file):
        teams_file({"review": team(*PAIR)})
        handlers = server()
        first = await consensus(handlers, team="review")
        teams_file({"other": team(*PAIR)})
        fakes.requests.clear()
        error = await refusal(handlers, continuation_id=first["continuation_offer"]["continuation_id"])
        assert error["metadata"]["team_error"] == "unknown_team" and "other" in error["content"]
        assert fakes.requests == []

    async def test_a_conversation_that_chat_started(self, fakes, teams_file, tmp_path):
        teams_file({"review": team(*PAIR)})
        handlers = server()
        chat = {"prompt": "hello", "model": "pro", "working_directory_absolute_path": str(tmp_path)}
        first = json.loads((await handlers.handle_call_tool("chat", chat))[0].text)
        fakes.requests.clear()
        response = await consensus(
            handlers, continuation_id=first["continuation_offer"]["continuation_id"], team="review"
        )
        assert fakes.models == [FLASH, FLASH] and response["team"]["name"] == "review"

    async def test_chat_can_continue_a_team_conversation(self, fakes, teams_file, tmp_path):
        teams_file({"review": team(*PAIR)})
        handlers = server()
        first = await consensus(handlers, team="review")
        fakes.requests.clear()
        chat = {
            "prompt": "and then?",
            "model": "pro",
            "working_directory_absolute_path": str(tmp_path),
            "continuation_id": first["continuation_offer"]["continuation_id"],
        }
        await handlers.handle_call_tool("chat", chat)
        assert fakes.models == ["pro"]

    async def test_nothing_named_after_models_still_repeats_the_models(self, fakes, teams_file):
        handlers = server()
        first = await consensus(handlers, models=[{"model": PRO}, {"model": THIRD}])
        fakes.requests.clear()
        await consensus(handlers, continuation_id=first["continuation_offer"]["continuation_id"])
        assert fakes.models == sorted([PRO, THIRD])


# ---------------------------------------------------------------------------
# 3.1 and 3.2 batch
# ---------------------------------------------------------------------------

OPUS, SONNET = "opus", "sonnet"


@pytest.fixture
def service(monkeypatch):
    for name in ("BATCH_STORE_PATH", "BATCH_RETENTION_DAYS", "OPENROUTER_ALLOWED_MODELS"):
        monkeypatch.delenv(name, raising=False)

    def boom(self, *args, **kwargs):
        raise AssertionError("the synchronous provider path ran")

    monkeypatch.setattr(OpenRouterProvider, "generate_content", boom)
    monkeypatch.setattr(OpenRouterProvider, "async_generate_content", boom, raising=False)
    bs.reset_batch_store()
    yield OpenRouterBatchService()
    bs.reset_batch_store()


@pytest.fixture
def boot(tmp_path, service, monkeypatch):
    worlds = []
    factory = batch_world_factory(tmp_path, service)
    consulted: list[str] = []

    async def consult(self, config, request):
        consulted.append(config["model"])
        return {
            "model": config["model"],
            "stance": config.get("stance", "neutral"),
            "status": "success",
            "verdict": "now",
            "metadata": {"provider": "test", "model_name": config["model"]},
        }

    monkeypatch.setattr(ConsensusTool, "_consult_model", consult)

    def make():
        worlds.append(factory())
        return worlds[-1]

    make.consulted = consulted
    yield make
    for world in worlds:
        world.close()


def running(blocks):
    body = json.loads(json.loads(blocks[0].text)["content"])
    assert body["status"] == "running", body
    return body


MIXED = [{"model": OPUS, "stance": "for", "execution_mode": "batch"}, {"model": SONNET, "stance": "against"}]
MIXED_LABELS = [f"{OPUS}:for", f"{SONNET}:against"]


@pytest.mark.frozen_openrouter
class TestBatch:
    async def test_a_mixed_team_resumed_on_a_new_tool_after_the_file_changed(self, boot, service, teams_file):
        teams_file({"review": team(*MIXED)})
        first = boot()
        body = running(await first.consensus.execute(arguments(team="review", wait_seconds=0)))
        assert len(service.posts) == 1 and boot.consulted == [SONNET]
        assert body["team"] == {"name": "review", "members": MIXED_LABELS}
        handle = body["batch_handle"]
        payload = first.store.get(handle).payload
        assert set(payload) == set(PAYLOAD_KEYS) and len(PAYLOAD_KEYS) == 4
        assert [entry["team"] for entry in payload["models"]] == ["review", "review"]
        first.close()
        teams_file.path.unlink()

        second = boot()
        again = running(await second.consensus.execute({"batch_handle": handle, "wait_seconds": 0}))
        assert again["team"] == {"name": "review", "members": MIXED_LABELS}
        service.finish(service.posts[0]["id"])
        final = json.loads((await second.consensus.execute({"batch_handle": handle}))[0].text)
        assert final["status"] == "consensus_workflow_complete"
        assert final["team"] == {"name": "review", "members": MIXED_LABELS, "not_answered": []}
        assert boot.consulted == [SONNET] and len(service.posts) == 1

    async def test_a_batch_that_fails_names_the_member(self, boot, service, teams_file):
        teams_file({"review": team(*MIXED)})
        world = boot()
        handle = running(await world.consensus.execute(arguments(team="review", wait_seconds=0)))["batch_handle"]
        service.fail(service.posts[0]["id"])
        final = json.loads((await world.consensus.execute({"batch_handle": handle}))[0].text)
        assert final["team"]["not_answered"] == [f"{OPUS}:for"], final
        assert "gave no answer" in final["next_steps"]

    async def test_a_record_without_a_team_still_loads(self, boot, service):
        world = boot()
        body = running(await world.consensus.execute(arguments(models=[dict(m) for m in MIXED], wait_seconds=0)))
        payload = world.store.get(body["batch_handle"]).payload
        assert "team" not in body and all("team" not in entry for entry in payload["models"])
        assert set(payload) == set(PAYLOAD_KEYS)
        parse_payload(payload)
        service.finish(service.posts[0]["id"])
        final = json.loads((await boot().consensus.execute({"batch_handle": body["batch_handle"]}))[0].text)
        assert final["status"] == "consensus_workflow_complete" and "team" not in final

    @pytest.mark.parametrize("case", ["plan member", "image"])
    async def test_a_refused_batch_from_the_file_says_so(self, boot, service, teams_file, tmp_path, case):
        extra = {}
        if case == "image":
            image = tmp_path / "x.png"
            image.write_bytes(b"\x89PNG\r\n\x1a\n")
            extra["images"] = [str(image)]
            members = MIXED
        else:
            members = [{"model": LUNA, "execution_mode": "batch"}, {"model": SONNET}]
        teams_file({"review": team(*members)})
        world = boot()
        with pytest.raises(ToolExecutionError) as caught:
            await world.consensus.execute(arguments(team="review", **extra))
        content = json.loads(str(caught.value))["content"]
        assert "team 'review'" in content and str(teams_file.path) in content, content
        assert service.posts == [] and boot.consulted == []

    async def test_batch_asked_by_the_call_keeps_todays_text(self, boot, service, teams_file):
        members = [{"model": LUNA}, {"model": SONNET}]
        teams_file({"review": team(*members)})
        world = boot()
        texts = []
        for named in ({"team": "review"}, {"models": members}):
            with pytest.raises(ToolExecutionError) as caught:
                await world.consensus.execute(arguments(execution_mode="batch", **named))
            texts.append(json.loads(str(caught.value))["content"])
        assert texts[0] == texts[1] and str(teams_file.path) not in texts[0]
        assert service.posts == [] and boot.consulted == []

    async def test_the_file_is_not_blamed_for_what_the_call_asked(self, boot, service, teams_file):
        # OPUS is batch in the file and can be batched; the plan member fails only because of the call
        teams_file({"review": team(MIXED[0], {"model": LUNA})})
        world = boot()
        with pytest.raises(ToolExecutionError) as caught:
            await world.consensus.execute(arguments(team="review", execution_mode="batch"))
        assert str(teams_file.path) not in json.loads(str(caught.value))["content"]
        assert service.posts == [] and boot.consulted == []

    async def test_the_file_is_blamed_when_its_member_fails_with_or_without_the_call(self, boot, service, teams_file):
        teams_file({"review": team({"model": LUNA, "execution_mode": "batch"}, MIXED[1])})
        world = boot()
        with pytest.raises(ToolExecutionError) as caught:
            await world.consensus.execute(arguments(team="review", execution_mode="batch"))
        assert str(teams_file.path) in json.loads(str(caught.value))["content"]
        assert service.posts == [] and boot.consulted == []

    async def test_a_later_step_does_not_blame_the_file_for_an_ignored_team(self, boot, service, teams_file):
        teams_file({"review": team(*MIXED)})
        world = boot()
        with pytest.raises(ToolExecutionError) as caught:
            await world.consensus.execute(
                arguments(
                    team="review", step_number=2, total_steps=2, models=[{"model": LUNA, "execution_mode": "batch"}]
                )
            )
        assert str(teams_file.path) not in json.loads(str(caught.value))["content"]
        assert service.posts == [] and boot.consulted == []

    async def test_a_cancelled_run_still_names_the_team(self, boot, service, teams_file):
        teams_file({"review": team(*MIXED)})
        world = boot()
        handle = running(await world.consensus.execute(arguments(team="review", wait_seconds=0)))["batch_handle"]
        result = await world.consensus.execute({"batch_handle": handle, "cancel": True})
        body = json.loads(json.loads(result[0].text)["content"])
        assert body["status"] == "cancelled", body
        assert body["team"] == {"name": "review", "members": MIXED_LABELS, "not_answered": [f"{OPUS}:for"]}


# ---------------------------------------------------------------------------
# 4.1 listmodels
# ---------------------------------------------------------------------------


class TestListModels:
    async def test_without_teams_the_listing_is_unchanged(self, fakes, teams_file, monkeypatch, tmp_path):
        empty = await listing()
        teams_file.path.unlink()
        monkeypatch.delenv(ENV)
        monkeypatch.setenv("HOME", str(tmp_path / "home"))
        assert await listing() == empty and "Consensus Teams" not in empty

    async def test_teams_members_and_problems(self, fakes, teams_file):
        members = [*REVIEW, {"model": "no-such-model", "execution_mode": "batch"}]
        teams_file({"review": team(*members, description="Second opinions"), "bad": team()})
        text = await listing()
        section = team_section(text)
        assert str(teams_file.path) in section and "**review**: Second opinions" in section
        assert re.search(rf"`{FLASH}` \(for\) ✅", section)
        assert re.search(rf"`{PRO}` \(against, custom instructions\) ✅", section)
        assert re.search(r"`no-such-model` \(neutral, batch\) ❌", section)
        assert "team 'bad'" in section and "two members" in section
        assert "SECRET" not in text

    async def test_a_file_with_only_a_problem(self, fakes, teams_file):
        teams_file(text="{broken")
        assert "cannot be read" in team_section(await listing())


# ---------------------------------------------------------------------------
# 2.6 and 3.3 the documented examples
# ---------------------------------------------------------------------------


def documented_examples(name):
    text = (ROOT / "docs" / "tools" / name).read_text(encoding="utf-8")
    blocks = re.findall(r"^[ \t]*```jsonc?[^\n]*\n(.*?)^[ \t]*```", text, flags=re.S | re.M)
    # a teams file holds an object under "teams"; other json blocks in the page are calls
    return [block for block in blocks if '"teams"' in block]


@pytest.mark.parametrize("name", ["consensus.md", "batch.md"])
def test_the_documented_example_loads_without_a_problem(name, teams_file):
    examples = documented_examples(name)
    assert examples, f"docs/tools/{name} has no json example of a teams file"
    for example in examples:
        teams_file(text=example)
        result = load_teams()
        assert result.problems == [] and result.names(), example

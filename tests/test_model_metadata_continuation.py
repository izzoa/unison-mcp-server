"""
Test model metadata preservation during conversation continuation.

This test verifies that when using continuation_id without specifying a model,
the system correctly retrieves and uses the model from the previous conversation
turn instead of defaulting to DEFAULT_MODEL or the custom provider's default.

Bug: https://github.com/izzoa/unison-mcp-server/issues/111
"""

import json
from unittest.mock import MagicMock, patch

import pytest

from clink.agents import AgentOutput
from clink.constants import INTERNAL_DEFAULTS
from clink.parsers.base import ParsedCLIResponse
from clink.registry import get_registry as get_clink_registry
from handlers.tool_handlers import build_handlers
from providers.base import ModelProvider
from providers.registry import ModelProviderRegistry, set_default_registry
from providers.shared import ModelCapabilities, ModelResponse, ProviderType
from server import reconstruct_thread_context
from tools.registry import ToolRegistry
from tools.shared.exceptions import ToolExecutionError
from utils.conversation_memory import add_turn, create_thread, get_thread
from utils.model_context import ModelContext


class TestModelMetadataContinuation:
    """Test model metadata preservation during conversation continuation."""

    @pytest.mark.asyncio
    async def test_model_preserved_from_previous_turn(self):
        """Test that model is correctly retrieved from previous conversation turn."""
        # Create a thread with a turn that has a specific model
        thread_id = create_thread("chat", {"prompt": "test"})

        # Add an assistant turn with a specific model
        success = add_turn(
            thread_id, "assistant", "Here's my response", model_name="deepseek-r1-8b", model_provider="custom"
        )
        assert success

        # Test continuation without model should use previous turn's model
        arguments = {"continuation_id": thread_id}  # No model specified

        # Mock dependencies to avoid side effects
        with patch("utils.model_context.ModelContext.calculate_token_allocation") as mock_calc:
            mock_calc.return_value = MagicMock(
                total_tokens=200000,
                content_tokens=160000,
                response_tokens=40000,
                file_tokens=64000,
                history_tokens=64000,
            )

            with patch("utils.conversation_memory.build_conversation_history") as mock_build:
                mock_build.return_value = ("=== CONVERSATION HISTORY ===\n", 1000)

                # Call the actual function
                enhanced_args = await reconstruct_thread_context(arguments)

                # Verify model was retrieved from thread
                assert enhanced_args.get("model") == "deepseek-r1-8b"

                # Verify ModelContext would use the correct model
                model_context = ModelContext.from_arguments(enhanced_args)
                assert model_context.model_name == "deepseek-r1-8b"

    @pytest.mark.asyncio
    async def test_reconstruct_thread_context_preserves_model(self):
        """Test that reconstruct_thread_context preserves model from previous turn."""
        # Create thread with assistant turn
        thread_id = create_thread("chat", {"prompt": "initial"})
        add_turn(thread_id, "assistant", "Initial response", model_name="o3-mini", model_provider="openai")

        # Test reconstruction without specifying model
        arguments = {"continuation_id": thread_id, "prompt": "follow-up question"}

        # Mock the model context to avoid initialization issues in tests
        with patch("utils.model_context.ModelContext.calculate_token_allocation") as mock_calc:
            mock_calc.return_value = MagicMock(
                total_tokens=200000,
                content_tokens=160000,
                response_tokens=40000,
                file_tokens=64000,
                history_tokens=64000,
            )

            with patch("utils.conversation_memory.build_conversation_history") as mock_build:
                mock_build.return_value = ("=== CONVERSATION HISTORY ===\n", 1000)

                enhanced_args = await reconstruct_thread_context(arguments)

                # Verify model was retrieved from thread
                assert enhanced_args.get("model") == "o3-mini"

    @pytest.mark.asyncio
    async def test_multiple_turns_uses_last_assistant_model(self):
        """Test that with multiple turns, the last assistant turn's model is used."""
        thread_id = create_thread("chat", {"prompt": "analyze this"})

        # Add multiple turns with different models
        add_turn(thread_id, "assistant", "First response", model_name="gemini-3.8-flash", model_provider="google")
        add_turn(thread_id, "user", "Another question")
        add_turn(thread_id, "assistant", "Second response", model_name="o3", model_provider="openai")
        add_turn(thread_id, "user", "Final question")

        arguments = {"continuation_id": thread_id}

        # Mock dependencies
        with patch("utils.model_context.ModelContext.calculate_token_allocation") as mock_calc:
            mock_calc.return_value = MagicMock(
                total_tokens=200000,
                content_tokens=160000,
                response_tokens=40000,
                file_tokens=64000,
                history_tokens=64000,
            )

            with patch("utils.conversation_memory.build_conversation_history") as mock_build:
                mock_build.return_value = ("=== CONVERSATION HISTORY ===\n", 1000)

                # Call the actual function
                enhanced_args = await reconstruct_thread_context(arguments)

                # Should use the most recent assistant model
                assert enhanced_args.get("model") == "o3"

    @pytest.mark.asyncio
    async def test_no_previous_assistant_turn_defaults(self):
        """Test behavior when there's no previous assistant turn."""
        # Save and set DEFAULT_MODEL for test
        import importlib
        import os

        original_default = os.environ.get("DEFAULT_MODEL", "")
        os.environ["DEFAULT_MODEL"] = "auto"
        import config
        import utils.model_context

        importlib.reload(config)
        importlib.reload(utils.model_context)

        try:
            thread_id = create_thread("chat", {"prompt": "test"})

            # Only add user turns
            add_turn(thread_id, "user", "First question")
            add_turn(thread_id, "user", "Second question")

            arguments = {"continuation_id": thread_id}

            # Mock dependencies
            with patch("utils.model_context.ModelContext.calculate_token_allocation") as mock_calc:
                mock_calc.return_value = MagicMock(
                    total_tokens=200000,
                    content_tokens=160000,
                    response_tokens=40000,
                    file_tokens=64000,
                    history_tokens=64000,
                )

                with patch("utils.conversation_memory.build_conversation_history") as mock_build:
                    mock_build.return_value = ("=== CONVERSATION HISTORY ===\n", 1000)

                    # Call the actual function
                    enhanced_args = await reconstruct_thread_context(arguments)

                    # Should not have set a model
                    assert enhanced_args.get("model") is None

                    # ModelContext should use DEFAULT_MODEL
                    model_context = ModelContext.from_arguments(enhanced_args)
                    from config import DEFAULT_MODEL

                    assert model_context.model_name == DEFAULT_MODEL
        finally:
            # Restore original value
            if original_default:
                os.environ["DEFAULT_MODEL"] = original_default
            else:
                os.environ.pop("DEFAULT_MODEL", None)
            importlib.reload(config)
            importlib.reload(utils.model_context)

    @pytest.mark.asyncio
    async def test_explicit_model_overrides_previous_turn(self):
        """Test that explicitly specifying a model overrides the previous turn's model."""
        thread_id = create_thread("chat", {"prompt": "test"})
        add_turn(thread_id, "assistant", "Response", model_name="gemini-3.8-flash", model_provider="google")

        arguments = {"continuation_id": thread_id, "model": "o3"}  # Explicitly specified

        # Mock dependencies
        with patch("utils.model_context.ModelContext.calculate_token_allocation") as mock_calc:
            mock_calc.return_value = MagicMock(
                total_tokens=200000,
                content_tokens=160000,
                response_tokens=40000,
                file_tokens=64000,
                history_tokens=64000,
            )

            with patch("utils.conversation_memory.build_conversation_history") as mock_build:
                mock_build.return_value = ("=== CONVERSATION HISTORY ===\n", 1000)

                # Call the actual function
                enhanced_args = await reconstruct_thread_context(arguments)

                # Should keep the explicit model
                assert enhanced_args.get("model") == "o3"

    @pytest.mark.asyncio
    async def test_thread_chain_model_preservation(self):
        """Test model preservation across thread chains (parent-child relationships)."""
        # Create parent thread
        parent_id = create_thread("chat", {"prompt": "analyze"})
        add_turn(parent_id, "assistant", "Analysis", model_name="gemini-4-carbon", model_provider="google")

        # Create child thread using a simple tool instead of workflow tool
        child_id = create_thread("chat", {"prompt": "review"}, parent_thread_id=parent_id)

        # Child thread should be able to access parent's model through chain traversal
        # NOTE: Current implementation only checks current thread (not parent threads)
        context = get_thread(child_id)
        assert context.parent_thread_id == parent_id

        arguments = {"continuation_id": child_id}

        # Mock dependencies
        with patch("utils.model_context.ModelContext.calculate_token_allocation") as mock_calc:
            mock_calc.return_value = MagicMock(
                total_tokens=200000,
                content_tokens=160000,
                response_tokens=40000,
                file_tokens=64000,
                history_tokens=64000,
            )

            with patch("utils.conversation_memory.build_conversation_history") as mock_build:
                mock_build.return_value = ("=== CONVERSATION HISTORY ===\n", 1000)

                # Call the actual function
                enhanced_args = await reconstruct_thread_context(arguments)

                # No turns in child thread yet, so model should not be set
                assert enhanced_args.get("model") is None


# ---- recording and reusing the model, through the server's tool handler ----------------

DEFAULT = "gemini-3.8-flash"  # the server default the test configuration sets
OTHER = "gemini-4-carbon"
PLAN = "chatgpt/gpt-6-luna"


class FakeProviders:
    """A fake API-key provider and a fake plan provider, which record every model call."""

    def __init__(self):
        self.calls: list[tuple[ProviderType, str]] = []
        self.streamed: list[str] = []
        self.answer = "The analysis."
        self.error: str | None = None
        self.prompts: list[str] = []
        self.registry = ModelProviderRegistry(config={})
        self.add(ProviderType.GOOGLE, {DEFAULT: ["flash"], OTHER: ["pro"]})
        self.add(ProviderType.CHATGPT, {PLAN: []})

    def add(self, kind, models):
        fakes = self

        class Provider(ModelProvider):
            MODEL_CAPABILITIES = {
                name: ModelCapabilities(
                    provider=kind,
                    model_name=name,
                    friendly_name=name,
                    context_window=200_000,
                    max_output_tokens=8_000,
                    aliases=aliases,
                )
                for name, aliases in models.items()
            }

            def get_provider_type(self):
                return kind

            def generate_content(self, prompt, model_name, **kwargs):
                fakes.calls.append((kind, model_name))
                fakes.prompts.append(prompt)
                if fakes.error:
                    raise RuntimeError(fakes.error)
                return ModelResponse(content=fakes.answer, model_name=model_name, provider=kind)

            def generate_content_stream(self, prompt, model_name, **kwargs):
                fakes.streamed.append(model_name)
                yield from super().generate_content_stream(prompt, model_name, **kwargs)

        self.registry.register_provider(kind, Provider)


@pytest.fixture
def fakes(monkeypatch):
    monkeypatch.delenv("DISABLED_TOOLS", raising=False)
    monkeypatch.delenv("UNISON_PREFER_SUBSCRIPTIONS", raising=False)
    # An earlier test may have removed the key, and only a developer's .env would bring it back
    monkeypatch.setenv("GEMINI_API_KEY", "dummy-key-for-tests")
    fake_providers = FakeProviders()
    set_default_registry(fake_providers.registry)
    return fake_providers


def new_server():
    return build_handlers(ToolRegistry())


async def call(server, tool, **arguments):
    result = await server.handle_call_tool(tool, arguments)
    return json.loads(result[0].text)


async def step(server, tool="debug", number=1, more=False, **arguments):
    arguments.setdefault("findings", f"finding {number}")
    return await call(
        server, tool, step=f"step {number}", step_number=number, total_steps=2, next_step_required=more, **arguments
    )


async def investigate(server, **final):
    """Two debug steps: the first calls no model, the second is final."""

    first = await step(server, more=True, **({"model": final["model"]} if "model" in final else {}))
    thread_id = first["continuation_id"]
    await step(server, number=2, continuation_id=thread_id, **final)
    return thread_id


async def chat(server, tmp_path, thread_id=None, **arguments):
    if thread_id:
        arguments["continuation_id"] = thread_id
    response = await call(
        server, "chat", prompt="a question", working_directory_absolute_path=str(tmp_path), **arguments
    )
    return (response.get("continuation_offer") or {}).get("continuation_id", thread_id)


def last_turn(thread_id):
    return get_thread(thread_id).turns[-1]


def recorded(thread_id):
    turn = last_turn(thread_id)
    assert turn.role == "assistant"
    return turn.model_name, turn.model_provider


class TestWorkflowTurnModel:
    """A stored workflow turn names a model only when that model answered in that step."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "model, provider",
        [(DEFAULT, "google"), ("flash", "google"), (PLAN, "chatgpt")],
        ids=["name", "alias", "plan"],
    )
    async def test_not_streamed_answer(self, fakes, model, provider):
        thread_id = await investigate(new_server(), model=model)

        assert len(fakes.calls) == 1 and not fakes.streamed
        assert recorded(thread_id) == (model, provider)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("model", [DEFAULT, "flash"])
    async def test_streamed_answer(self, fakes, tmp_path, model):
        source = tmp_path / "code.py"
        source.write_text("print('hi')\n")

        response = await step(new_server(), "analyze", model=model, relevant_files=[str(source)])

        assert fakes.streamed == [model]
        assert recorded(response["continuation_id"]) == (model, "google")

    @pytest.mark.asyncio
    async def test_intermediate_step(self, fakes):
        response = await step(new_server(), more=True, model=OTHER)

        assert not fakes.calls
        assert recorded(response["continuation_id"]) == (None, None)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "final", [{"confidence": "certain"}, {"use_assistant_model": False}], ids=["certain", "assistant-off"]
    )
    async def test_final_step_without_a_model_call(self, fakes, final):
        thread_id = await investigate(new_server(), model=OTHER, **final)

        assert not fakes.calls
        assert recorded(thread_id) == (None, None)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "answer, error", [("x", "the call failed"), ("", None), ("  \n ", None)], ids=["failed", "empty", "blank"]
    )
    async def test_no_answer(self, fakes, answer, error):
        fakes.answer, fakes.error = answer, error

        thread_id = await investigate(new_server(), model=OTHER)

        assert fakes.calls
        assert recorded(thread_id) == (None, None)

    @pytest.mark.asyncio
    async def test_unanswered_step_right_after_an_answered_one(self, fakes):
        server = new_server()  # one tool instance for both steps
        thread_id = await investigate(server, model=OTHER)
        assert recorded(thread_id) == (OTHER, "google")

        await step(server, number=3, more=True, continuation_id=thread_id)

        assert recorded(thread_id) == (None, None)


class TestSelectedModel:
    """Only tools that need a model keep the selected one with their workflow state."""

    @pytest.mark.asyncio
    async def test_intermediate_step_keeps_the_selected_model(self, fakes):
        response = await step(new_server(), more=True, model="flash")

        assert last_turn(response["continuation_id"]).model_metadata["selected_model"] == "flash"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "tool, arguments",
        [
            ("consensus", {"models": [{"model": DEFAULT}, {"model": OTHER}]}),
            ("planner", {}),
            ("tracer", {"trace_mode": "precision", "target_description": "trace main"}),
            (
                "docgen",
                {"num_files_documented": 0, "total_files_to_document": 1, "document_complexity": True},
            ),
        ],
    )
    async def test_tool_without_a_single_model_stores_neither(self, fakes, tool, arguments):
        more = tool != "consensus"

        response = await step(new_server(), tool, more=more, model=OTHER, **arguments)

        thread_id = response.get("continuation_id") or response["continuation_offer"]["continuation_id"]
        turn = last_turn(thread_id)
        assert turn.role == "assistant" and turn.tool_name == tool
        assert (turn.model_name, turn.model_provider) == (None, None)
        assert "selected_model" not in (turn.model_metadata or {})

    @pytest.mark.asyncio
    async def test_turn_without_the_key_still_restores_its_workflow(self, fakes):
        thread_id = _old_debug_thread()

        response = await step(new_server(), number=2, continuation_id=thread_id)

        assert response["complete_investigation"]["steps_taken"] == 2
        assert "an earlier finding" in fakes.prompts[0]


def _old_debug_thread():
    """A debug conversation as stored before turns recorded any model."""

    thread_id = create_thread("debug", {"step": "step 1"})
    earlier = {"step": "step 1", "step_number": 1, "findings": "an earlier finding", "confidence": "low"}
    add_turn(
        thread_id,
        "assistant",
        "step 1 done",
        tool_name="debug",
        model_metadata={"work_history": [earlier], "initial_request": "step 1"},
    )
    return thread_id


@pytest.fixture
def cli_models(monkeypatch):
    """Replace the command-line program. Returns the model each run was given."""

    given: list[str | None] = []
    client = get_clink_registry().get_client("gemini")

    class Agent:
        async def run(self, **kwargs):
            given.append(kwargs["model"])
            return AgentOutput(
                parsed=ParsedCLIResponse(content="from the program", metadata={"model_used": OTHER}),
                sanitized_command=[client.name],
                returncode=0,
                stdout="",
                stderr="",
                duration_seconds=0.1,
                parser_name="gemini_json",
                output_file_content=None,
            )

    monkeypatch.setenv("CLINK_EXECUTION_MODE", "blocking")
    monkeypatch.setattr("tools.clink.create_agent", lambda _client: Agent())
    return given


async def clink(server, thread_id=None):
    arguments = {"prompt": "a task", "cli_name": "gemini"}
    if thread_id:
        arguments["continuation_id"] = thread_id
    response = await call(server, "clink", **arguments)
    return (response.get("continuation_offer") or {}).get("continuation_id", thread_id)


class TestContinuedCallKeepsTheModel:
    """Requirement: a continued call keeps the conversation's model."""

    @pytest.mark.asyncio
    async def test_model_named_only_on_the_first_step(self, fakes):
        server = new_server()
        first = await step(server, more=True, model=OTHER)

        await step(server, number=2, continuation_id=first["continuation_id"])

        assert fakes.calls == [(ProviderType.GOOGLE, OTHER)]

    @pytest.mark.asyncio
    async def test_plan_model_with_an_api_key_present(self, fakes):
        server = new_server()
        thread_id = await investigate(server, model=PLAN)

        await step(server, number=3, continuation_id=thread_id)

        assert fakes.calls == [(ProviderType.CHATGPT, PLAN)] * 2

    @pytest.mark.asyncio
    async def test_plan_no_longer_available(self, fakes):
        server = new_server()
        first = await step(server, more=True, model=PLAN)
        fakes.add(ProviderType.CHATGPT, {"chatgpt/gpt-6-sol": []})

        with pytest.raises(ToolExecutionError) as caught:
            await step(server, number=2, continuation_id=first["continuation_id"])

        error = json.loads(str(caught.value))
        assert error["content"] == fakes.registry.explain_unavailable(PLAN)
        assert PLAN in error["content"]
        assert not fakes.calls

    @pytest.mark.asyncio
    async def test_another_tool_in_the_same_conversation(self, fakes, tmp_path):
        server = new_server()
        thread_id = await chat(server, tmp_path, model=OTHER)

        await step(server, continuation_id=thread_id, findings="one")
        await step(server, number=2, continuation_id=thread_id)

        assert fakes.calls == [(ProviderType.GOOGLE, OTHER)] * 2

    @pytest.mark.asyncio
    async def test_model_selected_by_a_tool_that_is_disabled_here(self, fakes, tmp_path, monkeypatch):
        first = await step(new_server(), more=True, model=OTHER)
        monkeypatch.setenv("DISABLED_TOOLS", "debug")

        await chat(new_server(), tmp_path, first["continuation_id"])

        assert fakes.calls == [(ProviderType.GOOGLE, OTHER)]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("starter", ["planner", "clink"])
    async def test_conversation_started_by_a_tool_without_a_model(self, fakes, tmp_path, cli_models, starter):
        server = new_server()
        if starter == "planner":
            thread_id = (await step(server, "planner", more=True))["continuation_id"]
        else:
            thread_id = await clink(server)
        await chat(server, tmp_path, thread_id, model=PLAN)

        await chat(server, tmp_path, thread_id)

        assert fakes.calls == [(ProviderType.CHATGPT, PLAN)] * 2

    @pytest.mark.asyncio
    async def test_conversation_stored_before_this_change(self, fakes, tmp_path):
        thread_id = _old_debug_thread()

        await chat(new_server(), tmp_path, thread_id)

        assert fakes.calls == [(ProviderType.GOOGLE, DEFAULT)]


class TestNamedModelWins:
    """Requirement: a named model wins."""

    @pytest.mark.asyncio
    async def test_user_switches_model(self, fakes):
        server = new_server()
        thread_id = await investigate(server, model=PLAN)
        await step(server, number=3, more=True, continuation_id=thread_id, model=OTHER)

        await step(server, number=4, continuation_id=thread_id)

        assert fakes.calls == [(ProviderType.CHATGPT, PLAN), (ProviderType.GOOGLE, OTHER)]

    @pytest.mark.asyncio
    async def test_explicit_auto_chooses_as_in_a_new_conversation(self, fakes, tmp_path):
        server = new_server()
        new_thread = await chat(server, tmp_path, model="auto")
        chosen_for_new = fakes.calls[-1]
        assert new_thread
        thread_id = await chat(server, tmp_path, model=PLAN)

        await chat(server, tmp_path, thread_id, model="auto")

        assert fakes.calls[-1] == chosen_for_new
        assert chosen_for_new[1] != PLAN


class TestToolsWithoutTheirOwnModel:
    """Requirement: tools without their own model neither receive nor supply one."""

    @pytest.mark.asyncio
    async def test_command_line_program_after_chat(self, fakes, tmp_path, cli_models):
        server = new_server()
        thread_id = await chat(server, tmp_path, model=OTHER)

        await clink(server, thread_id)

        assert cli_models == [None]

    @pytest.mark.asyncio
    async def test_command_line_program_with_no_model_provider(self, fakes, tmp_path, cli_models):
        server = new_server()
        thread_id = await chat(server, tmp_path, model=OTHER)
        set_default_registry(ModelProviderRegistry(config={}))

        await clink(new_server(), thread_id)

        assert cli_models == [None]

    @pytest.mark.asyncio
    async def test_chat_after_a_command_line_program(self, fakes, tmp_path, cli_models):
        server = new_server()
        thread_id = await chat(server, tmp_path, model=PLAN)
        await clink(server, thread_id)
        assert recorded(thread_id) == (OTHER, "gemini")

        await chat(server, tmp_path, thread_id)

        assert fakes.calls == [(ProviderType.CHATGPT, PLAN)] * 2

    @pytest.mark.asyncio
    async def test_command_line_tool_disabled_on_this_server(self, fakes, tmp_path, cli_models, monkeypatch):
        server = new_server()
        thread_id = await chat(server, tmp_path, model=PLAN)
        await clink(server, thread_id)
        assert recorded(thread_id) == (OTHER, "gemini")
        monkeypatch.setenv("DISABLED_TOOLS", "clink")

        await chat(new_server(), tmp_path, thread_id)

        assert fakes.calls == [(ProviderType.CHATGPT, PLAN)] * 2

    def test_no_command_line_program_is_named_like_a_provider(self):
        programs = set(INTERNAL_DEFAULTS) | set(get_clink_registry().list_clients())

        assert not programs & {provider.value for provider in ProviderType}

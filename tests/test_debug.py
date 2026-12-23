"""
Tests for the debug tool using new WorkflowTool architecture.
"""

import json

import pytest

from handlers.tool_handlers import build_handlers
from providers.base import ModelProvider
from providers.shared import ModelCapabilities, ModelResponse, ProviderType
from tools.debug import DebugInvestigationRequest, DebugIssueTool
from tools.models import ToolModelCategory
from tools.registry import ToolRegistry
from utils.file_utils import read_file_content
from utils.model_context import ModelContext

FAKE_MODEL = "fake-debug-model"
FAKE_ANALYSIS = "root cause reported by the fake model"


class TestDebugTool:
    """Test suite for DebugIssueTool using new WorkflowTool architecture."""

    def test_tool_metadata(self):
        """Test basic tool metadata and configuration."""
        tool = DebugIssueTool()

        assert tool.get_name() == "debug"
        assert "debugging and root cause analysis" in tool.get_description()
        assert tool.get_default_temperature() == 1.0  # TEMPERATURE_ANALYTICAL
        assert tool.get_model_category() == ToolModelCategory.EXTENDED_REASONING
        assert tool.requires_model() is True

    def test_request_validation(self):
        """Test Pydantic request model validation."""
        # Valid investigation step request
        step_request = DebugInvestigationRequest(
            step="Investigating null pointer exception in UserService",
            step_number=1,
            total_steps=3,
            next_step_required=True,
            findings="Found potential null reference in user authentication flow",
            files_checked=["/src/UserService.java"],
            relevant_files=["/src/UserService.java"],
            relevant_context=["authenticate", "validateUser"],
            confidence="medium",
            hypothesis="Null pointer occurs when user object is not properly validated",
        )

        assert step_request.step_number == 1
        assert step_request.confidence == "medium"
        assert len(step_request.relevant_context) == 2

    def test_input_schema_generation(self):
        """Test that input schema is generated correctly."""
        tool = DebugIssueTool()
        schema = tool.get_input_schema()

        # Verify required investigation fields are present
        assert "step" in schema["properties"]
        assert "step_number" in schema["properties"]
        assert "total_steps" in schema["properties"]
        assert "next_step_required" in schema["properties"]
        assert "findings" in schema["properties"]
        assert "relevant_context" in schema["properties"]

        # Verify field types
        assert schema["properties"]["step"]["type"] == "string"
        assert schema["properties"]["step_number"]["type"] == "integer"
        assert schema["properties"]["next_step_required"]["type"] == "boolean"
        assert schema["properties"]["relevant_context"]["type"] == "array"

    def test_model_category_for_debugging(self):
        """Test that debug tool correctly identifies as extended reasoning category."""
        tool = DebugIssueTool()
        assert tool.get_model_category() == ToolModelCategory.EXTENDED_REASONING

    def test_relevant_context_handling(self):
        """Test that relevant_context is handled correctly."""
        request = DebugInvestigationRequest(
            step="Test investigation",
            step_number=1,
            total_steps=2,
            next_step_required=True,
            findings="Test findings",
            relevant_context=["method1", "method2"],
        )

        # Should have relevant_context directly
        assert request.relevant_context == ["method1", "method2"]

        # Test step data preparation
        tool = DebugIssueTool()
        step_data = tool.prepare_step_data(request)
        assert step_data["relevant_context"] == ["method1", "method2"]


class _RecordingProvider(ModelProvider):
    """Offline provider with one small model. It records every prompt it is sent."""

    MODEL_CAPABILITIES = {
        FAKE_MODEL: ModelCapabilities(
            provider=ProviderType.CUSTOM,
            model_name=FAKE_MODEL,
            friendly_name="Fake",
            context_window=100_000,
            max_output_tokens=8_192,
        )
    }

    def __init__(self):
        super().__init__(api_key="")
        self.prompts: list[str] = []

    def get_provider_type(self):
        return ProviderType.CUSTOM

    def generate_content(self, prompt, model_name, **kwargs):
        self.prompts.append(prompt)
        return ModelResponse(
            content=json.dumps({"status": "analysis_complete", "summary": FAKE_ANALYSIS}),
            model_name=model_name,
            friendly_name="Fake",
            provider=ProviderType.CUSTOM,
        )


class TestDebugRelevantFilesReachModel:
    """Final debug step through the server's tool handler, with relevant files."""

    @pytest.fixture
    def provider(self, _fresh_default_registry, monkeypatch):
        monkeypatch.delenv("DISABLED_TOOLS", raising=False)
        fake = _RecordingProvider()
        _fresh_default_registry.register_provider(ProviderType.CUSTOM, lambda api_key=None: fake)
        return fake

    @staticmethod
    def _write(folder, name, marker, lines=1):
        path = folder / name
        path.write_text(f"# {marker}\n" + "value = 'padding padding padding'\n" * lines)
        return str(path)

    @staticmethod
    async def _step(relevant_files, **overrides):
        arguments = {
            "step": "Investigate the crash",
            "step_number": 1,
            "total_steps": 1,
            "next_step_required": False,
            "findings": "The value is never initialised",
            "confidence": "high",
            "model": FAKE_MODEL,
            "relevant_files": relevant_files,
            **overrides,
        }
        result = await build_handlers(ToolRegistry()).handle_call_tool("debug", arguments)
        return json.loads(result[0].text)

    @staticmethod
    def _assert_analysed(response, provider):
        assert len(provider.prompts) == 1, response.get("expert_analysis")
        assert response["expert_analysis"]["summary"] == FAKE_ANALYSIS

    @pytest.mark.asyncio
    async def test_final_step_with_relevant_file_returns_analysis(self, provider, project_path):
        path = self._write(project_path, "app.py", "MARKER_ONLY_FILE")

        response = await self._step([path])

        self._assert_analysed(response, provider)
        assert provider.prompts[0].count("MARKER_ONLY_FILE") == 1

    @pytest.mark.asyncio
    async def test_file_listed_only_in_earlier_step_is_sent(self, provider, project_path):
        path = self._write(project_path, "app.py", "MARKER_EARLIER_STEP")
        first = await self._step([path], total_steps=2, next_step_required=True, confidence="low")
        assert not provider.prompts

        response = await self._step([], step_number=2, total_steps=2, continuation_id=first["continuation_id"])

        self._assert_analysed(response, provider)
        assert provider.prompts[0].count("MARKER_EARLIER_STEP") == 1

    @pytest.mark.asyncio
    async def test_missing_file_beside_readable_one(self, provider, project_path):
        readable = self._write(project_path, "app.py", "MARKER_READABLE")
        missing = str(project_path / "deleted.py")

        response = await self._step([missing, readable])

        self._assert_analysed(response, provider)
        assert provider.prompts[0].count("MARKER_READABLE") == 1

    @pytest.mark.asyncio
    async def test_files_above_allowance_are_limited(self, provider, project_path):
        markers = [f"MARKER_LARGE_{index}" for index in range(4)]
        paths = [
            self._write(project_path, f"large_{index}.py", marker, lines=800) for index, marker in enumerate(markers)
        ]
        allowance = ModelContext(FAKE_MODEL).calculate_token_allocation().file_tokens
        file_tokens = [read_file_content(path, include_line_numbers=True)[1] for path in paths]
        # Each file fits on its own, all of them together do not
        assert max(file_tokens) < allowance - 1_000 < sum(file_tokens)

        response = await self._step(paths)

        self._assert_analysed(response, provider)
        prompt = provider.prompts[0]
        sent = [tokens for marker, tokens in zip(markers, file_tokens, strict=True) if f"# {marker}" in prompt]
        assert sent
        assert len(sent) < len(paths)
        assert sum(sent) <= allowance
        assert "SKIPPED FILES (TOKEN LIMIT)" in prompt

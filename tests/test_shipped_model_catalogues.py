"""The model files shipped in ``conf/``: only current models, and a clear answer for the names of retired ones.

Pure file reads and in-process lookups; no network.
"""

from __future__ import annotations

import importlib.util
import json
import logging
from pathlib import Path

import pytest

from providers import litellm_adapter
from providers.gemini import GeminiModelProvider
from providers.openai import OpenAIModelProvider
from providers.openrouter import OpenRouterProvider
from providers.registries.openrouter import OpenRouterModelRegistry
from providers.registry import ModelProviderRegistry
from providers.shared import ProviderType
from providers.shared.batch_catalog import load_snapshot
from providers.xai import XAIModelProvider
from tools.models import ToolModelCategory
from utils.model_restrictions import ModelRestrictionService

REPO = Path(__file__).resolve().parent.parent
DIRECT = {
    "gemini_models.json": GeminiModelProvider,
    "openai_models.json": OpenAIModelProvider,
    "xai_models.json": XAIModelProvider,
}
PROVIDERS = {**DIRECT, "openrouter_models.json": OpenRouterProvider}


@pytest.fixture(scope="module", autouse=True)
def _with_unreviewed_models():
    """Load the catalogues as the server does, with the shipped list of unreviewed models (other tests leave it out)."""

    def reload() -> None:
        for provider_class in DIRECT.values():
            provider_class.reload_registry()
        OpenRouterProvider._registry = None

    litellm_adapter.set_discovery_enabled(True)
    reload()
    yield
    litellm_adapter.set_discovery_enabled(False)
    reload()


def _load(filename: str) -> dict:
    return json.loads((REPO / "conf" / filename).read_text(encoding="utf-8"))


def _names(entry: dict) -> list[str]:
    return [entry["model_name"], *entry["aliases"]]


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("filename", PROVIDERS)
class TestRetiredModels:
    def test_every_replacement_is_a_model_of_the_same_file(self, filename):
        data = _load(filename)
        current = {model["model_name"] for model in data["models"]}

        assert data["retired_models"]
        for retired in data["retired_models"]:
            assert retired["replacement"] in current, retired

    def test_no_name_is_both_current_and_retired(self, filename):
        data = _load(filename)
        current = {name.lower() for model in data["models"] for name in _names(model)}

        assert not current & {name.lower() for retired in data["retired_models"] for name in _names(retired)}

    def test_a_retired_name_is_refused_and_the_error_names_the_replacement(self, filename):
        provider = PROVIDERS[filename](api_key="test-key")

        for retired in _load(filename)["retired_models"]:
            for name in _names(retired):
                assert not provider.validate_model_name(name), name
                message = provider.explain_retired(name)
                assert message is not None and f"'{name}'" in message and f"'{retired['replacement']}'" in message

    def test_the_unreviewed_list_does_not_bring_a_retired_model_back(self, filename):
        offered = {name.lower() for name in PROVIDERS[filename](api_key="test-key").list_models(include_aliases=True)}

        for retired in _load(filename)["retired_models"]:
            assert not offered & {name.lower() for name in _names(retired)}


class TestRetiredNamesInRequests:
    def test_the_registry_explains_a_retired_name_and_nothing_else(self):
        registry = ModelProviderRegistry(config={})
        registry.register_provider(ProviderType.OPENAI, OpenAIModelProvider)

        assert registry.get_provider_for_model("o3") is None
        assert "Use 'gpt-6.2-sol' instead" in registry.explain_unavailable("O3")
        assert registry.explain_unavailable("no-such-model") is None
        assert registry.explain_unavailable("mini") is None

    def test_openrouter_refuses_a_variant_of_a_retired_model_too(self):
        provider = OpenRouterProvider(api_key="test-key")

        assert not provider.validate_model_name("openai/o3:online")
        assert "openai/gpt-6.2-sol" in provider.explain_retired("openai/o3:online")

    def test_a_model_retired_at_openai_but_listed_by_openrouter_still_works_there(self, monkeypatch):
        monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
        registry = ModelProviderRegistry(config={})
        registry.register_provider(ProviderType.OPENROUTER, OpenRouterProvider)
        registry.register_provider(ProviderType.OPENAI, OpenAIModelProvider)

        assert isinstance(registry.get_provider_for_model("gpt5"), OpenRouterProvider)

    def test_a_retired_name_in_an_allow_list_is_reported_with_its_replacement(self, monkeypatch, caplog):
        monkeypatch.setenv("OPENAI_ALLOWED_MODELS", "o4-mini,mini")
        service = ModelRestrictionService()

        with caplog.at_level(logging.WARNING):
            service.validate_against_known_models({ProviderType.OPENAI: OpenAIModelProvider(api_key="test-key")})

        assert "OPENAI_ALLOWED_MODELS" in caplog.text and "'o4-mini'" in caplog.text
        assert "Use 'gpt-6.1-terra' instead" in caplog.text
        assert "check for typos" not in caplog.text


class TestShortNames:
    @pytest.mark.parametrize(
        ("filename", "expected"),
        [
            (
                "gemini_models.json",
                {"pro": "gemini-4-carbon", "gemini": "gemini-4-carbon", "gemini-pro": "gemini-4-carbon"}
                | {"flash": "gemini-3.8-flash", "flashlite": "gemini-3.5-flash-lite"}
                | {"gemini3.1": "gemini-3.1-pro-preview"},
            ),
            (
                "openai_models.json",
                {"codex": "gpt-6.2-sol", "mini": "gpt-6.1-terra", "codex-mini": "gpt-6.1-terra", "nano": "gpt-6-luna"},
            ),
            ("xai_models.json", {"grok": "grok-4.7", "grok4.3": "grok-4.3"}),
        ],
    )
    def test_direct_names(self, filename, expected):
        capabilities = DIRECT[filename](api_key="test-key").get_capabilities

        assert {alias: capabilities(alias).model_name for alias in expected} == expected

    def test_openrouter_uses_the_same_models_for_the_same_names(self):
        openrouter = OpenRouterModelRegistry()

        for filename, provider_class in DIRECT.items():
            for model in provider_class(api_key="test-key").get_all_model_capabilities().values():
                if model.auto_discovered:
                    continue
                for alias in {"pro", "flash", "flashlite", "codex", "mini", "nano", "grok"} & set(model.aliases):
                    resolved = openrouter.resolve(alias)
                    assert resolved is not None and resolved.model_name.split("/")[1] == model.model_name, filename


class TestAutomaticChoice:
    @pytest.mark.parametrize(
        ("provider_class", "reasoning", "fast"),
        [
            (GeminiModelProvider, "gemini-4-carbon", "gemini-3.8-flash"),
            (OpenAIModelProvider, "gpt-6.2-sol", "gpt-6.1-terra"),
            (XAIModelProvider, "grok-4.7", "grok-4.3"),
        ],
    )
    def test_the_choice_among_all_models(self, provider_class, reasoning, fast):
        provider = provider_class(api_key="test-key")
        names = provider.list_models(include_aliases=False)

        assert provider.get_preferred_model(ToolModelCategory.EXTENDED_REASONING, names) == reasoning
        assert provider.get_preferred_model(ToolModelCategory.BALANCED, names) == reasoning
        assert provider.get_preferred_model(ToolModelCategory.FAST_RESPONSE, names) == fast

    def test_an_unreviewed_model_is_chosen_only_when_no_reviewed_one_is_allowed(self):
        provider = OpenAIModelProvider(api_key="test-key")
        unreviewed = next(n for n, c in provider.get_all_model_capabilities().items() if c.auto_discovered)

        for category in ToolModelCategory:
            assert provider.get_preferred_model(category, [unreviewed, "gpt-6-luna"]) == "gpt-6-luna"
            assert provider.get_preferred_model(category, [unreviewed]) == unreviewed


class TestGeminiRequestSettings:
    @pytest.mark.parametrize(
        ("model", "mode", "level"),
        [
            ("gemini-4-carbon", "minimal", "low"),
            ("gemini-4-carbon", "medium", "medium"),
            ("gemini-4-carbon", "max", "high"),
            ("gemini-3.8-flash", "minimal", "low"),
            ("gemini-3.5-flash-lite", "minimal", "minimal"),
        ],
    )
    def test_a_model_with_levels_gets_a_level_and_no_temperature(self, model, mode, level):
        provider = GeminiModelProvider(api_key="test-key")
        config = provider._generation_config(provider.get_capabilities(model), 0.4, None, mode)

        assert config.temperature is None
        assert config.thinking_config.thinking_level.value.lower() == level
        assert config.thinking_config.thinking_budget is None

    def test_a_model_without_levels_keeps_its_budget_and_temperature(self):
        provider = GeminiModelProvider(api_key="test-key")
        capabilities = provider.get_capabilities("gemini-3.1-pro-preview")
        config = provider._generation_config(capabilities, 0.4, 1000, "medium")

        assert config.temperature == 0.4 and config.max_output_tokens == 1000
        assert config.thinking_config.thinking_level is None
        assert config.thinking_config.thinking_budget == int(capabilities.max_thinking_tokens * 0.33)


class TestDataFiles:
    def test_the_shipped_batch_snapshot_agrees_with_the_reviewed_openrouter_models(self):
        snapshot = load_snapshot()
        assert snapshot is not None and len(snapshot.views) == len(snapshot.slugs) > 50

        for model in _load("openrouter_models.json")["models"]:
            assert model["supports_batch"] is snapshot.lists(model["model_name"]), model["model_name"]

    @pytest.mark.parametrize(
        ("alias", "slug"),
        [
            ("opus", "anthropic/claude-opus-5.6"),
            ("sonnet", "anthropic/claude-sonnet-5.6"),
            ("haiku", "anthropic/claude-haiku-5.5"),
            ("gemini", "google/gemini-4-carbon"),
            ("flash", "google/gemini-3.8-flash"),
            ("gpt5", "openai/gpt-5.5"),
            ("grok", "x-ai/grok-4.7"),
        ],
    )
    def test_the_batch_aliases_pick_these_models_from_the_shipped_snapshot(self, alias, slug):
        snapshot = load_snapshot()
        entry = OpenRouterModelRegistry().resolve(alias)

        assert snapshot is not None and entry is not None and entry.batch_family is not None
        assert entry.batch_family.select(snapshot.slugs) == slug

    def test_the_weekly_refresh_keeps_the_limits_that_were_set_on_purpose(self):
        script = _script("refresh_litellm_models")
        data = {"models": [{"model_name": "gpt-5.2", "context_window": 400_000, "max_output_tokens": 1}]}
        published = [{"model_name": "gpt-5.2", "context_window": 272_000, "max_output_tokens": 128_000}]

        updated, _ = script.merge_provider("openai_models.json", data, published, ProviderType.OPENAI)

        assert updated["models"][0]["context_window"] == 400_000
        assert updated["models"][0]["max_output_tokens"] == 128_000

    def test_the_weekly_refresh_knows_the_retired_names(self):
        reviewed = _script("refresh_litellm_models")._reviewed_names()

        assert {"o3", "gpt-6.2-sol"} <= reviewed["openai"]

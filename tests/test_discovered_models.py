"""The list of models nobody has reviewed: how it is built, read, replaced by the live one, and shown."""

from __future__ import annotations

import importlib.util
import json
import logging
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from providers import litellm_adapter as adapter
from providers.registries.azure import AzureModelRegistry
from providers.registries.custom import CustomEndpointModelRegistry
from providers.registries.gemini import GeminiModelRegistry
from providers.registries.openai import OpenAIModelRegistry
from providers.registries.openrouter import OpenRouterModelRegistry
from providers.registries.xai import XAIModelRegistry
from providers.shared import ProviderType

ROOT = Path(__file__).resolve().parent.parent
REGISTRIES = {
    ProviderType.OPENAI: OpenAIModelRegistry,
    ProviderType.GOOGLE: GeminiModelRegistry,
    ProviderType.AZURE: AzureModelRegistry,
    ProviderType.XAI: XAIModelRegistry,
    ProviderType.OPENROUTER: OpenRouterModelRegistry,
    ProviderType.CUSTOM: CustomEndpointModelRegistry,
}


@pytest.fixture(autouse=True)
def discovery():
    adapter.set_discovery_enabled(True)
    adapter.set_discovered_list(None)
    yield
    adapter.set_discovery_enabled(False)
    adapter.set_discovered_list(None)


def chat(provider="openai", **fields):
    return {"mode": "chat", "litellm_provider": provider, **fields}


def describe(registry) -> list:
    """Every model with every field. Temperature rules have no equality of their own."""
    return [
        (name, {**vars(model), "temperature_constraint": repr(vars(model.temperature_constraint))})
        for name, model in registry.model_map.items()
    ]


def write_list(path: Path, catalog: dict, date="2026-01-02") -> Path:
    path.write_text(json.dumps(adapter.build_discovered_document(catalog, fetched_at=date)), encoding="utf-8")
    return path


class TestBuilding:
    def test_only_chat_models_of_covered_providers_in_source_order(self):
        catalog = {
            "sample_spec": {"mode": "chat", "litellm_provider": "one of the providers"},
            "fallback_generalizations": {"rules": []},
            "xai/z": chat("xai"),
            "openai/a": chat(),
            "openai/image": {"mode": "image_generation", "litellm_provider": "openai"},
            "deepseek/x": chat("deepseek"),
            "openai/": chat(),
            "broken": "text",
            "listed": chat(["openai"]),
            "ollama/b": chat("ollama"),
        }
        assert list(adapter.build_discovered_entries(catalog)) == ["xai/z", "openai/a", "ollama/b"]

    def test_only_values_that_differ_from_the_default_are_kept(self):
        entries = adapter.build_discovered_entries(
            {
                "plain": chat(
                    supports_vision=False, supports_system_messages=True, input_cost_per_token=1, max_tokens=5
                ),
                "full": chat(
                    max_input_tokens=2e6,
                    max_output_tokens=100,
                    supports_vision=True,
                    supports_reasoning=True,
                    supports_system_messages=False,
                ),
                "odd": chat(max_input_tokens="many", max_output_tokens=-1),
            }
        )
        assert entries["plain"] == entries["odd"] == {"provider": "openai"}
        assert entries["full"] == {
            "provider": "openai",
            "max_input_tokens": 2_000_000,
            "max_output_tokens": 100,
            "supports_vision": True,
            "supports_reasoning": True,
            "supports_system_messages": False,
        }
        assert type(entries["full"]["max_input_tokens"]) is int

    def test_aliases_become_models_unless_the_name_is_taken(self):
        entries = adapter.build_discovered_entries(
            {
                "first": chat(aliases=["short", "second"], max_input_tokens=1),
                "second": chat(aliases=["short"], max_input_tokens=2),
            }
        )
        assert list(entries) == ["first", "second", "short"]
        assert entries["short"]["max_input_tokens"] == 1
        assert entries["second"]["max_input_tokens"] == 2

    @pytest.mark.parametrize("provider_type", list(REGISTRIES), ids=lambda item: item.value)
    def test_the_trimmed_list_gives_the_same_models_as_the_full_one(self, tmp_path, monkeypatch, provider_type):
        """Compared with the full list of the installed litellm package, read as the server did before."""
        package = Path(importlib.util.find_spec("litellm").submodule_search_locations[0])
        full = json.loads((package / "model_prices_and_context_window_backup.json").read_text(encoding="utf-8"))

        expected = {}
        for key, entry in full.items():
            if not isinstance(entry, dict) or entry.get("mode") != "chat":
                continue
            if entry.get("litellm_provider") in adapter._PROVIDER_TO_LITELLM[provider_type]:
                expected[adapter._strip_prefix(key)] = adapter._map_fields("", entry)
        monkeypatch.setattr(adapter, "DISCOVERED_MODELS_PATH", write_list(tmp_path / "list.json", full))
        trimmed = adapter.get_models_for_provider(provider_type)
        assert list(trimmed.items()) == list(expected.items())
        assert len(expected) > 5

        ours = REGISTRIES[provider_type]()
        monkeypatch.setattr(adapter, "get_models_for_provider", lambda _: expected)
        before = REGISTRIES[provider_type]()
        assert describe(ours) == describe(before)
        assert ours.alias_map == before.alias_map
        assert any(model.auto_discovered for model in ours.model_map.values())


class TestShippedFile:
    def test_it_is_valid_dated_and_covers_every_provider(self):
        shipped = adapter.read_discovered_list(adapter.DISCOVERED_MODELS_PATH)
        assert time.strptime(shipped.date, "%Y-%m-%d")
        assert not shipped.live
        for provider_type in REGISTRIES:
            assert adapter.get_models_for_provider(provider_type), provider_type

    def test_it_is_part_of_the_package(self):
        settings = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
        assert '\nproviders = ["data/*.json"]\n' in settings.split("[tool.setuptools.package-data]")[1].split("\n[")[0]
        assert adapter.DISCOVERED_MODELS_PATH.parent == ROOT / "providers" / "data"

    def test_it_is_read_once_and_only_when_needed(self, monkeypatch):
        reads = []
        real = adapter.read_discovered_list
        monkeypatch.setattr(adapter, "read_discovered_list", lambda path: reads.append(path) or real(path))
        adapter.set_discovery_enabled(False)
        assert not adapter.is_available()
        assert reads == []
        adapter.set_discovery_enabled(True)
        threads = [threading.Thread(target=OpenAIModelRegistry) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert len(reads) == 1

    @pytest.mark.parametrize(
        "content",
        [
            None,
            "{ not json",
            "[]",
            '{"format": 2, "entries": {"a": {"provider": "openai"}}}',
            '{"format": 1, "entries": {}}',
            '{"format": 1, "entries": {"a": "text", "b": {"provider": "nobody"}}}',
            '{"format": 1, "entries": {"a": {"provider": ["openai"]}}}',
            pytest.param("[" * 200_000 + "]" * 200_000, id="nested-too-deeply"),
        ],
    )
    def test_a_missing_or_damaged_file_leaves_the_reviewed_models(self, tmp_path, monkeypatch, caplog, content):
        path = tmp_path / "list.json"
        if content is not None:
            path.write_text(content, encoding="utf-8")
        monkeypatch.setattr(adapter, "DISCOVERED_MODELS_PATH", path)
        with caplog.at_level(logging.WARNING, logger=adapter.__name__):
            registries = [registry() for registry in REGISTRIES.values()]
        assert [record.levelname for record in caplog.records] == ["WARNING"]
        assert str(path) in caplog.text
        for registry in registries:
            assert registry.model_map or isinstance(registry, AzureModelRegistry)  # Azure has no reviewed models
            assert not any(model.auto_discovered for model in registry.model_map.values())

    def test_one_damaged_value_costs_only_that_value(self, tmp_path):
        path = tmp_path / "list.json"
        entry = {"provider": "openai", "max_input_tokens": "8192", "max_output_tokens": 5}
        path.write_text(json.dumps({"format": 1, "entries": {"openai/a": entry}}), encoding="utf-8")
        adapter.set_discovered_list(adapter.read_discovered_list(path))
        model = OpenAIModelRegistry().resolve("a")
        assert (model.context_window, model.max_output_tokens) == (0, 5)

    @pytest.mark.parametrize("names", [("zeta9", "zeta-9"), ("zeta-9", "zeta9")])
    def test_a_derived_alias_never_takes_the_name_of_another_model(self, tmp_path, names):
        """A name that is taken twice would make the whole catalogue unusable, also its reviewed models."""
        path = write_list(tmp_path / "list.json", {f"openai/{name}": chat() for name in names})
        adapter.set_discovered_list(adapter.read_discovered_list(path))
        registry = OpenAIModelRegistry()
        assert [registry.resolve(name).model_name for name in names] == list(names)
        assert registry.resolve("gpt-5.2")


# ----------------------------------------------------------------------
# Live list
# ----------------------------------------------------------------------
@pytest.fixture
def published(monkeypatch):
    """A local server in the place of GitHub. The test sets ``serve`` to a function that answers the request."""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            server.requests += 1
            try:
                server.serve(self)
            except OSError:
                pass  # the client gave up

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    server.requests = 0
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(adapter, "LITELLM_URL", f"http://127.0.0.1:{server.server_port}/list.json")
    yield server
    server.shutdown()
    server.server_close()


def answer(body: bytes, status=200):
    def serve(handler):
        handler.send_response(status)
        handler.send_header("Content-Length", str(len(body)))
        handler.end_headers()
        handler.wfile.write(body)

    return serve


def full_catalog(**extra) -> bytes:
    models = {f"openai/model-{number}": chat() for number in range(len(adapter.discovered_list().entries))}
    return json.dumps({**models, **extra}).encode()


class TestLiveList:
    def test_a_complete_list_is_used(self, published, caplog):
        published.serve = answer(full_catalog(**{"xai/grok-live": chat("xai", max_input_tokens=7)}))
        with caplog.at_level(logging.INFO, logger=adapter.__name__):
            assert adapter.use_live_list()
        assert adapter.discovered_list().live
        assert XAIModelRegistry().resolve("grok-live").context_window == 7
        assert "live model list" in caplog.text

    @pytest.mark.parametrize(
        "body, status, reason",
        [
            (b"{ not json", 200, "JSONDecodeError"),
            (b"[]", 200, "not a model list"),
            (b"{}", 200, "0 usable models"),
            (json.dumps({"openai/only": chat()}).encode(), 200, "1 usable models"),
            (b"gone", 404, "404"),
            (b"x" * 5000, 200, "byte limit"),
        ],
        ids=["damaged", "wrong-kind", "empty", "incomplete", "not-found", "oversized"],
    )
    def test_an_unusable_answer_keeps_the_shipped_list(self, published, monkeypatch, caplog, body, status, reason):
        shipped = adapter.discovered_list()
        if reason == "byte limit":
            monkeypatch.setattr(adapter, "MAX_LIST_BYTES", 1000)
        published.serve = answer(body, status)
        with caplog.at_level(logging.WARNING, logger=adapter.__name__):
            assert not adapter.use_live_list()
        assert adapter.discovered_list() is shipped
        assert len(caplog.records) == 1
        assert reason in caplog.text and shipped.date in caplog.text

    def test_a_refused_connection(self, published, caplog):
        published.shutdown()
        published.server_close()
        assert not adapter.use_live_list()
        assert not adapter.discovered_list().live
        assert "cannot be used" in caplog.text

    def test_a_slow_answer_is_given_up_and_ignored_later(self, published, monkeypatch, caplog):
        """Each piece arrives quickly, so a limit on single steps would never end this download."""
        monkeypatch.setattr(adapter, "LIVE_LIST_SECONDS", 0.5)
        body = full_catalog()
        released = threading.Event()

        def drip(handler):
            handler.send_response(200)
            handler.end_headers()
            for _ in range(200):
                if released.wait(0.05):
                    break
                handler.wfile.write(b" ")
                handler.wfile.flush()
            handler.wfile.write(body)

        published.serve = drip
        started = time.monotonic()
        assert not adapter.use_live_list()
        assert time.monotonic() - started < 5
        released.set()
        for thread in threading.enumerate():
            if thread.name == "live-model-list":
                thread.join(10)
        assert not adapter.discovered_list().live
        assert "TimeoutError" in caplog.text


class TestConfigure:
    @pytest.fixture
    def configure(self, monkeypatch):
        """Run ``configure_providers`` with one key, and put the registries back afterwards."""
        from providers.configure import configure_providers
        from providers.gemini import GeminiModelProvider
        from providers.openai import OpenAIModelProvider
        from providers.registry import ModelProviderRegistry
        from providers.xai import XAIModelProvider

        monkeypatch.setenv("OPENAI_API_KEY", "test")
        monkeypatch.setattr("providers.configure.atexit.register", lambda function: None)
        yield lambda: configure_providers(ModelProviderRegistry(config={}))
        adapter.set_discovery_enabled(False)
        for provider_class in (OpenAIModelProvider, GeminiModelProvider, XAIModelProvider):
            provider_class.reload_registry()

    def test_no_request_without_the_setting(self, configure, published, monkeypatch):
        monkeypatch.delenv("UNISON_LIVE_MODEL_LIST", raising=False)
        configure()
        assert published.requests == 0

    def test_registries_that_exist_already_get_the_live_models(self, configure, published, monkeypatch):
        from providers.gemini import GeminiModelProvider
        from providers.openai import OpenAIModelProvider
        from providers.xai import XAIModelProvider

        monkeypatch.setenv("UNISON_LIVE_MODEL_LIST", "true")
        extra = {"openai/live-o": chat(), "gemini/live-g": chat("gemini"), "xai/live-x": chat("xai")}
        published.serve = answer(full_catalog(**extra))
        configure()
        assert published.requests == 1
        assert "live-o" in OpenAIModelProvider.MODEL_CAPABILITIES
        assert "live-g" in GeminiModelProvider.MODEL_CAPABILITIES
        assert "live-x" in XAIModelProvider.MODEL_CAPABILITIES

    def test_a_missing_library_is_reported_and_the_provider_stays(self, monkeypatch, caplog):
        from providers.configure import configure_providers
        from providers.registry import ModelProviderRegistry

        monkeypatch.setenv("GEMINI_API_KEY", "test")
        monkeypatch.setenv("OPENAI_API_KEY", "test")
        monkeypatch.setattr("providers.configure.atexit.register", lambda function: None)
        monkeypatch.setattr("providers.shared.library_loader.library_installed", lambda name: name != "google.genai")
        registry = ModelProviderRegistry(config={})
        with caplog.at_level(logging.WARNING, logger="providers.configure"):
            configure_providers(registry)
        warnings = [record.getMessage() for record in caplog.records if "could not be loaded" in record.getMessage()]
        assert len(warnings) == 1
        assert "Gemini" in warnings[0] and "'google-genai'" in warnings[0]
        assert registry.get_provider(ProviderType.GOOGLE) is not None
        assert registry.get_provider_for_model("gemini-3.8-flash").get_provider_type() is ProviderType.GOOGLE


class TestListModels:
    async def _output(self, monkeypatch):
        from providers.openai import OpenAIModelProvider
        from tools.listmodels import ListModelsTool

        monkeypatch.setenv("OPENAI_API_KEY", "test")
        OpenAIModelProvider.reload_registry()
        try:
            return json.loads((await ListModelsTool().execute({}))[0].text)["content"]
        finally:
            adapter.set_discovery_enabled(False)
            OpenAIModelProvider.reload_registry()

    async def test_the_date_of_the_shipped_list_is_shown(self, monkeypatch):
        date = adapter.discovered_list().date
        output = await self._output(monkeypatch)
        assert f"**Auto-discovered** *(via LiteLLM, list of {date})*:" in output
        assert f"**Auto-discovered models**: via LiteLLM, list of {date}" in output

    async def test_a_live_list_is_named(self, monkeypatch):
        entries = {"openai/brand-new": {"provider": "openai"}}
        adapter.set_discovered_list(adapter.DiscoveredList(entries, live=True))
        output = await self._output(monkeypatch)
        assert "**Auto-discovered** *(via LiteLLM, live list)*:" in output
        assert "brand-new" in output

    async def test_no_list(self, monkeypatch):
        adapter.set_discovered_list(adapter.DiscoveredList({}))
        assert "Auto-discovered" not in await self._output(monkeypatch)

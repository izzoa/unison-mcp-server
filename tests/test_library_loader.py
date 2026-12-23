"""Provider libraries load on first use, and one that cannot be loaded affects only its own provider."""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from providers.anthropic import AnthropicModelProvider
from providers.azure_openai import AzureOpenAIProvider
from providers.dial import DIALModelProvider
from providers.gemini import GeminiModelProvider
from providers.openai import OpenAIModelProvider
from providers.shared import library_loader
from providers.shared.library_loader import ProviderLibraryError, library_installed, load_library, loaded_class
from utils.circuit_breaker import CircuitState

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def fake_library(tmp_path, monkeypatch):
    """Write a module that can be imported during the test; returns a function that takes its name and source."""

    names = []
    monkeypatch.syspath_prepend(str(tmp_path))

    def write(name: str, source: str) -> str:
        (tmp_path / f"{name}.py").write_text(textwrap.dedent(source), encoding="utf-8")
        names.append(name)
        return name

    yield write
    for name in names:
        sys.modules.pop(name, None)
        library_loader._reported.discard(name)


def run_isolated(code: str) -> str:
    """Run ``code`` in a new process, where no library is loaded yet."""

    env = {**os.environ, "PYTHONPATH": str(ROOT), "PYTHONIOENCODING": "utf-8"}
    done = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)], capture_output=True, text=True, env=env, cwd=ROOT, timeout=300
    )
    assert done.returncode == 0, done.stderr
    return done.stdout


class TestLoader:
    def test_a_missing_library_is_named_with_the_reason_and_the_repair_step(self):
        with pytest.raises(ProviderLibraryError) as caught:
            load_library("unison_no_such_library", "Example")
        message = str(caught.value)
        assert "Example" in message and "'unison_no_such_library'" in message
        assert "ModuleNotFoundError" in message
        assert "run-server.sh" in message and "run-server.ps1" in message

    def test_the_message_names_the_package_to_install(self):
        assert "'google-genai'" in str(ProviderLibraryError("google.genai", "Gemini", "reason"))

    def test_a_library_that_fails_while_loading(self, fake_library):
        name = fake_library("unison_broken_library", "raise OSError('wrong architecture')")
        for _ in range(2):  # not remembered: each attempt reports what it sees
            with pytest.raises(ProviderLibraryError, match="OSError: wrong architecture"):
                load_library(name, "Example")

    def test_two_threads_load_a_slow_library_once(self, fake_library, caplog):
        name = fake_library("unison_slow_library", "import time\ntime.sleep(0.3)\nREADY = True\n")
        start = threading.Barrier(2)
        ready = []

        def use():
            start.wait()
            ready.append(load_library(name, "Example").READY)

        with caplog.at_level(logging.INFO, logger=library_loader.__name__):
            threads = [threading.Thread(target=use) for _ in range(2)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(30)
            load_library(name, "Example")

        assert ready == [True, True]
        lines = [record.getMessage() for record in caplog.records]
        assert len(lines) == 1
        assert lines[0].startswith(f"Loaded library {name} for Example in ") and lines[0].endswith("s")

    def test_installed_does_not_load(self, fake_library):
        name = fake_library("unison_quiet_library", "raise RuntimeError('loaded')")
        assert library_installed(name) is True
        assert name not in sys.modules
        assert library_installed("unison_no_such_library") is False
        assert library_installed("unison_no_such_package.inner") is False

    def test_loaded_class_never_loads(self, fake_library, monkeypatch):
        name = fake_library("unison_error_library", "class Failure(Exception): pass\nNOT_A_CLASS = 1\n")
        assert loaded_class(name, "Failure") is None
        assert name not in sys.modules
        library = load_library(name, "Example")
        assert loaded_class(name, "Failure") is library.Failure
        assert loaded_class(name, "NOT_A_CLASS") is None
        monkeypatch.setitem(sys.modules, name, MagicMock())
        assert loaded_class(name, "Failure") is None


def _provider(kind):
    if kind is AzureOpenAIProvider:
        return kind("key", azure_endpoint="https://example.test", deployments={"gpt-4o": "prod"})
    return kind("key")


PROVIDERS = [
    pytest.param(OpenAIModelProvider, "gpt-6.1-terra", "openai", id="openai"),
    pytest.param(AzureOpenAIProvider, "gpt-4o", "openai", id="azure"),
    pytest.param(DIALModelProvider, "o3-2025-04-16", "openai", id="dial"),
    pytest.param(GeminiModelProvider, "gemini-3.8-flash", "google-genai", id="gemini"),
    pytest.param(AnthropicModelProvider, "claude-fable-5", "anthropic", id="anthropic"),
]


class TestProvidersWithABrokenLibrary:
    @pytest.fixture(autouse=True)
    def broken(self, monkeypatch):
        def fail(module, provider):
            # The words "connection" and "503" must not make this look like a fault of the service.
            raise ProviderLibraryError(module, provider, "ImportError: connection 503")

        for module in ("openai_compatible", "azure_openai", "dial", "gemini", "anthropic"):
            monkeypatch.setattr(f"providers.{module}.load_library", fail)
        monkeypatch.setattr("providers.base.time.sleep", lambda _: pytest.fail("the request was tried again"))

    @pytest.mark.parametrize("kind, model, package", PROVIDERS)
    def test_every_request_gives_the_same_clear_reason(self, kind, model, package):
        provider = _provider(kind)
        messages = set()
        for _ in range(8):  # more than the circuit breaker's threshold
            with pytest.raises((RuntimeError, ValueError)) as caught:
                provider.generate_content("hello", model, temperature=1.0)
            messages.add(str(caught.value))
        assert len(messages) == 1
        assert f"'{package}'" in messages.pop()
        assert provider._circuit_breaker.state is CircuitState.CLOSED
        assert provider._circuit_breaker.health_status()["failure_count"] == 0

    @pytest.mark.parametrize("kind, model, package", PROVIDERS)
    def test_streaming_too(self, kind, model, package):
        provider = _provider(kind)
        for _ in range(8):
            with pytest.raises((RuntimeError, ValueError), match=f"'{package}'"):
                list(provider.generate_content_stream("hello", model, temperature=1.0))
        assert provider._circuit_breaker.state is CircuitState.CLOSED

    def test_a_trial_request_frees_its_slot(self):
        """While the breaker tests a recovering provider, a broken library must not block the next request."""
        provider = _provider(OpenAIModelProvider)
        while provider._circuit_breaker.state is CircuitState.CLOSED:
            provider._circuit_breaker.record_failure()
        for _ in range(2):
            provider._circuit_breaker._opened_at -= 10_000
            with pytest.raises(RuntimeError, match="'openai'"):
                provider.generate_content("hello", "gpt-6.1-terra", temperature=1.0)

    async def test_the_async_helper_does_not_retry_either(self):
        provider = _provider(OpenAIModelProvider)
        calls = []

        async def operation():
            calls.append(1)
            raise ProviderLibraryError("openai", "OpenAI", "ImportError: connection 503")

        with pytest.raises(ProviderLibraryError):
            await provider._run_with_retries_async(operation, max_attempts=4, delays=[0])
        assert calls == [1]
        assert provider._circuit_breaker.health_status()["failure_count"] == 0

    def test_another_provider_still_works(self, monkeypatch):
        with pytest.raises(RuntimeError, match="'google-genai'"):
            _provider(GeminiModelProvider).generate_content("hello", "gemini-3.8-flash", temperature=1.0)

        answer = MagicMock()
        answer.choices[0].message.content = "hi"
        answer.choices[0].finish_reason = "stop"
        client_class = MagicMock()
        client_class.return_value.chat.completions.create.return_value = answer
        monkeypatch.setattr("providers.openai_compatible.OpenAI", client_class)
        reply = _provider(OpenAIModelProvider).generate_content("hello", "gpt-6.1-terra", temperature=1.0)
        assert reply.content == "hi"


def test_the_library_loads_before_the_proxy_variables_are_removed(monkeypatch):
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.test:1")
    seen = []

    def load(module, provider):
        seen.append(os.environ.get("HTTPS_PROXY"))
        return MagicMock()

    monkeypatch.setattr("providers.openai_compatible.load_library", load)
    monkeypatch.setattr("providers.azure_openai.load_library", load)
    assert _provider(OpenAIModelProvider).client is not None
    assert _provider(AzureOpenAIProvider).client is not None
    assert seen == ["http://proxy.test:1"] * 2


@pytest.mark.parametrize("kind, module", [(GeminiModelProvider, "gemini"), (AnthropicModelProvider, "anthropic")])
def test_requests_that_waited_for_the_library_share_one_client(monkeypatch, kind, module):
    """A second Gemini client would close the connections of the first one while a request still uses them."""
    everyone_waits = threading.Barrier(4)
    built = []

    def build(**_):
        time.sleep(0.05)  # long enough for the other threads to get here too
        built.append(MagicMock())
        return built[-1]

    def load(*_):
        everyone_waits.wait(30)
        return MagicMock(Client=build, Anthropic=build)

    monkeypatch.setattr(f"providers.{module}.load_library", load)
    provider = _provider(kind)
    used = []
    threads = [threading.Thread(target=lambda: used.append(provider.client)) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(60)
    assert len(built) == 1
    assert used == built * 4


class TestClosingDial:
    def test_closing_an_unused_provider_loads_nothing(self):
        out = run_isolated("""
            import sys
            from providers.dial import DIALModelProvider
            DIALModelProvider("key").close()
            print("openai" in sys.modules)
            """)
        assert out.strip().splitlines()[-1] == "False"

    def test_a_client_that_was_built_is_closed(self):
        provider = DIALModelProvider("key")
        built = provider._client = MagicMock()
        provider.close()
        built.close.assert_called_once_with()


def test_provider_modules_load_no_library():
    out = run_isolated("""
        import sys
        import providers
        import providers.configure, providers.anthropic, providers.chatgpt, providers.claude_cli
        import providers.custom, providers.dial, providers.xai
        print(sorted({"litellm", "openai", "anthropic", "google.genai", "tiktoken"} & set(sys.modules)))
        """)
    assert out.strip().splitlines()[-1] == "[]"

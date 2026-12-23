"""Tests for provider-aware token counting."""

import importlib.util
import os
import shutil
import socket
import sys
import warnings
from unittest.mock import MagicMock, patch

import pytest

from providers.shared import token_counting
from providers.shared.token_counting import count_text_tokens

SAMPLE = "Grüße, 世界 🌍: def foo(a): return a"


@pytest.fixture
def fresh_tokenizers(monkeypatch):
    """No encoding in use yet, no folder chosen by the user, and no network."""

    monkeypatch.setattr(token_counting, "_encodings", {})
    monkeypatch.delenv("CUSTOM_TIKTOKEN_CACHE_DIR", raising=False)
    monkeypatch.setenv("TIKTOKEN_CACHE_DIR", "")
    monkeypatch.setattr(socket.socket, "connect", lambda *a: pytest.fail("a connection was opened"))
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: pytest.fail("a host was looked up"))


@pytest.fixture
def forgotten_by_tiktoken(monkeypatch):
    """tiktoken must read its files again. That takes a second, so only the tests about the files do it."""

    import tiktoken.registry

    monkeypatch.setattr(tiktoken.registry, "ENCODINGS", {})


class TestLocalTokenizers:
    @pytest.mark.parametrize(
        "model, encoding",
        [
            ("gpt-4", "cl100k_base"),
            ("gpt-5-mini", "o200k_base"),
            ("gpt-oss-120b", "o200k_base"),
            ("gemini-2.5-pro", "cl100k_base"),
            ("claude-fable-5", "cl100k_base"),
            ("nobody/unknown-model", "cl100k_base"),
            ("text-davinci-003", "cl100k_base"),  # its own encoding is not in use
        ],
    )
    def test_encoding_per_model(self, fresh_tokenizers, model, encoding):
        import tiktoken

        count = count_text_tokens(SAMPLE, model)
        assert count == len(tiktoken.get_encoding(encoding).encode(SAMPLE))
        assert list(token_counting._encodings) == [encoding]

    def test_the_two_encodings_are_told_apart(self, fresh_tokenizers):
        assert count_text_tokens(SAMPLE, "gpt-4") != count_text_tokens(SAMPLE, "gpt-5")

    @pytest.mark.parametrize("model", ["gpt-4", "gpt-5", "gpt-oss-120b"])
    def test_reserved_markers_are_ordinary_text(self, fresh_tokenizers, model):
        assert count_text_tokens("<|endoftext|>", model) > 1

    @pytest.mark.parametrize("folder", ["empty", "missing", "damaged"])
    def test_without_usable_files_nothing_is_downloaded(self, fresh_tokenizers, monkeypatch, tmp_path, folder):
        chosen = tmp_path / folder
        if folder != "missing":
            chosen.mkdir()
        damaged = chosen / token_counting._ENCODING_FILES["cl100k_base"][0]
        if folder == "damaged":
            damaged.write_bytes(b"not a tokenizer")
        monkeypatch.setenv("TIKTOKEN_CACHE_DIR", str(chosen))
        assert count_text_tokens("Hello, world!", "gpt-4") is None
        assert damaged.exists() is (folder == "damaged")  # tiktoken would have deleted it

    def test_without_the_package_that_ships_the_files(self, fresh_tokenizers, monkeypatch):
        monkeypatch.setattr(token_counting, "_bundled_tokenizer_dir", lambda: None)
        assert count_text_tokens("Hello, world!", "gpt-4") is None

    @pytest.mark.parametrize("name", ["TIKTOKEN_CACHE_DIR", "CUSTOM_TIKTOKEN_CACHE_DIR"])
    def test_a_folder_set_by_the_user_is_used(
        self, fresh_tokenizers, forgotten_by_tiktoken, monkeypatch, tmp_path, name
    ):
        filename = token_counting._ENCODING_FILES["cl100k_base"][0]
        shutil.copy(token_counting._bundled_tokenizer_dir() / filename, tmp_path / filename)
        monkeypatch.setattr(token_counting, "_bundled_tokenizer_dir", lambda: pytest.fail("the other folder was used"))
        monkeypatch.setenv(name, str(tmp_path))
        assert count_text_tokens("Hello, world!", "gpt-4") == 4
        assert os.environ["TIKTOKEN_CACHE_DIR"] == str(tmp_path)

    def test_the_installed_litellm_has_the_files_and_is_not_loaded(
        self, fresh_tokenizers, forgotten_by_tiktoken, monkeypatch
    ):
        for name in [name for name in sys.modules if name.partition(".")[0] == "litellm"]:
            monkeypatch.delitem(sys.modules, name)
        folder = token_counting._bundled_tokenizer_dir()
        assert folder is not None, "litellm moved its tokenizer files"
        assert importlib.util.find_spec("litellm") is not None
        assert all((folder / filename).is_file() for filename, _ in token_counting._ENCODING_FILES.values())
        assert count_text_tokens("Hello, world!", "gpt-5") == 4
        assert "litellm" not in sys.modules


class TestModelProviderCountTokens:
    """Test ModelProvider.count_tokens() base class."""

    def _make_provider(self):
        from providers.base import ModelProvider

        class FakeProvider(ModelProvider):
            def __init__(self):
                self._supported_models = {"test-model": "test-model"}

            def generate_content(self, **kwargs):
                pass

            def get_provider_type(self):
                pass

            def get_capabilities(self, model_name):
                pass

        return FakeProvider()

    def test_empty_string_returns_0(self):
        provider = self._make_provider()
        assert provider.count_tokens("", "test-model") == 0

    def test_known_text(self):
        provider = self._make_provider()
        assert provider.count_tokens("Hello, world!", "test-model") == 4

    def test_text_length_is_used_without_a_tokenizer(self, monkeypatch):
        provider = self._make_provider()
        monkeypatch.setattr("providers.base.count_text_tokens", lambda text, model: None)
        assert provider.count_tokens("Hello world, this is prose text.", "test-model") == 8

    def test_heuristic_fallback_prose(self):
        provider = self._make_provider()
        result = provider._heuristic_count_tokens("Hello world, this is prose text.", "test-model")
        assert result == len("Hello world, this is prose text.") // 4

    def test_heuristic_fallback_code(self):
        provider = self._make_provider()
        code = "def foo() {\n    bar();\n    baz();\n}\n" * 50
        result = provider._heuristic_count_tokens(code, "test-model")
        assert result == len(code) // 3

    def test_non_empty_returns_at_least_1(self):
        provider = self._make_provider()
        result = provider._heuristic_count_tokens("x", "test-model")
        assert result >= 1


class TestOpenAICompatibleCountTokens:
    """Test OpenAICompatibleProvider.count_tokens()."""

    def test_tiktoken_returns_correct_count(self):
        """Test that tiktoken produces a reasonable token count for known text."""
        from providers.openai_compatible import OpenAICompatibleProvider
        from providers.shared import ProviderType

        class TestProvider(OpenAICompatibleProvider):
            def get_provider_type(self):
                return ProviderType.OPENAI

        provider = TestProvider.__new__(TestProvider)
        provider._supported_models = {"gpt-4": "gpt-4"}

        assert provider.count_tokens("Hello, world!", "gpt-4") == 4


class TestGeminiCountTokens:
    """Test GeminiModelProvider.count_tokens()."""

    def test_gemini_count_tokens_returns_int(self):
        """Test that Gemini provider produces a token count."""
        from providers.gemini import GeminiModelProvider

        provider = GeminiModelProvider.__new__(GeminiModelProvider)
        provider._supported_models = {"gemini-2.5-flash": "gemini-2.5-flash"}

        result = provider.count_tokens("Hello world test text", "gemini-2.5-flash")
        assert isinstance(result, int)
        assert result >= 1


class TestModelContextEstimateTokens:
    """Test ModelContext.estimate_tokens() delegation."""

    def test_delegates_to_provider(self):
        from utils.model_context import ModelContext

        mc = ModelContext.__new__(ModelContext)
        mc.model_name = "test"
        mock_provider = MagicMock()
        mock_provider.count_tokens.return_value = 50
        with patch.object(type(mc), "provider", new_callable=lambda: property(lambda self: mock_provider)):
            assert mc.estimate_tokens("hello") == 50

    def test_fallback_on_provider_error(self):
        from utils.model_context import ModelContext

        mc = ModelContext.__new__(ModelContext)
        mc.model_name = "test"
        mock_provider = MagicMock()
        mock_provider.count_tokens.side_effect = RuntimeError("boom")
        with patch.object(type(mc), "provider", new_callable=lambda: property(lambda self: mock_provider)):
            result = mc.estimate_tokens("hello world")
        assert result == len("hello world") // 3

    def test_fallback_on_mock_return(self):
        from utils.model_context import ModelContext

        mc = ModelContext.__new__(ModelContext)
        mc.model_name = "test"
        mock_provider = MagicMock()
        mock_provider.count_tokens.return_value = MagicMock()  # Not an int
        with patch.object(type(mc), "provider", new_callable=lambda: property(lambda self: mock_provider)):
            result = mc.estimate_tokens("hello")
        assert isinstance(result, int)


class TestDeprecatedEstimateTokens:
    """Test that utils.token_utils.estimate_tokens emits DeprecationWarning."""

    def test_emits_deprecation_warning(self):
        from utils.token_utils import estimate_tokens

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            result = estimate_tokens("hello world test")
            assert len(w) == 1
            assert issubclass(w[0].category, DeprecationWarning)
            assert "deprecated" in str(w[0].message).lower()
            assert result == len("hello world test") // 4

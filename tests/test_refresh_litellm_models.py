"""Tests for the weekly LiteLLM model refresh script."""

import http.client
import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

# Import the script modules
SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import refresh_litellm_models as refresh  # noqa: E402

# ---------------------------------------------------------------------------
# Sample data
# ---------------------------------------------------------------------------
SAMPLE_CATALOG = {
    "sample_spec": {"mode": "documentation"},
    "openai/gpt-5": {
        "litellm_provider": "openai",
        "mode": "chat",
        "max_input_tokens": 400000,
        "max_output_tokens": 128000,
        "supports_vision": True,
        "supports_function_calling": True,
        "supports_response_schema": True,
        "supports_reasoning": False,
    },
    "openai/gpt-99-turbo": {
        "litellm_provider": "openai",
        "mode": "chat",
        "max_input_tokens": 500000,
        "max_output_tokens": 200000,
        "supports_vision": True,
        "supports_function_calling": True,
        "supports_response_schema": True,
        "supports_reasoning": False,
    },
    "gemini/gemini-9-pro": {
        "litellm_provider": "gemini",
        "mode": "chat",
        "max_input_tokens": 2000000,
        "max_output_tokens": 65536,
        "supports_vision": True,
        "supports_function_calling": True,
        "supports_response_schema": True,
        "supports_reasoning": True,
    },
    "openai/dall-e-3": {
        "litellm_provider": "openai",
        "mode": "image_generation",
        "max_input_tokens": 0,
        "max_output_tokens": 0,
    },
}


class TestFetchAndParse:
    """Test fetch + parse logic with mocked HTTP."""

    def test_filter_chat_models_only(self):
        result = refresh.filter_models_by_provider(SAMPLE_CATALOG)
        all_names = [m["model_name"] for models in result.values() for m in models]
        assert "dall-e-3" not in all_names

    def test_filter_by_provider(self):
        result = refresh.filter_models_by_provider(SAMPLE_CATALOG)
        assert "openai_models.json" in result
        assert "gemini_models.json" in result
        openai_names = [m["model_name"] for m in result["openai_models.json"]]
        assert "gpt-5" in openai_names
        assert "gpt-99-turbo" in openai_names

    def test_strips_provider_prefix(self):
        result = refresh.filter_models_by_provider(SAMPLE_CATALOG)
        openai_names = [m["model_name"] for m in result["openai_models.json"]]
        assert "gpt-5" in openai_names
        assert "openai/gpt-5" not in openai_names

    def test_maps_litellm_fields(self):
        result = refresh.filter_models_by_provider(SAMPLE_CATALOG)
        gpt5 = next(m for m in result["openai_models.json"] if m["model_name"] == "gpt-5")
        assert gpt5["context_window"] == 400000
        assert gpt5["max_output_tokens"] == 128000
        assert gpt5["supports_images"] is True
        assert gpt5["supports_function_calling"] is True
        assert gpt5["supports_json_mode"] is True

    def test_ignores_unknown_providers(self):
        catalog = {
            "deepseek/deepseek-v3": {
                "litellm_provider": "deepseek",
                "mode": "chat",
                "max_input_tokens": 64000,
            }
        }
        result = refresh.filter_models_by_provider(catalog)
        assert not any("deepseek" in f for f in result)

    @patch("refresh_litellm_models.urllib.request.urlopen")
    def test_fetch_success(self, mock_urlopen):
        mock_resp = MagicMock()
        mock_resp.read.return_value = json.dumps({"test": "data"}).encode()
        mock_resp.__enter__ = lambda s: s
        mock_resp.__exit__ = MagicMock(return_value=False)
        mock_urlopen.return_value = mock_resp

        result = refresh.fetch_litellm_catalog()
        assert result == {"test": "data"}

    @patch("refresh_litellm_models.urllib.request.urlopen")
    def test_fetch_retries_on_failure(self, mock_urlopen, monkeypatch):
        import urllib.error

        monkeypatch.setattr(refresh.time, "sleep", lambda seconds: None)
        mock_urlopen.side_effect = [
            urllib.error.URLError("Network error"),
            urllib.error.URLError("Still failing"),
        ]
        with pytest.raises(urllib.error.URLError):
            refresh.fetch_litellm_catalog(max_retries=2)
        assert mock_urlopen.call_count == 2

    @pytest.mark.parametrize("error", [http.client.IncompleteRead(b"{"), TimeoutError(), ConnectionResetError()])
    @patch("refresh_litellm_models.urllib.request.urlopen")
    def test_a_download_that_breaks_off_is_tried_again_and_reported(self, mock_urlopen, monkeypatch, capsys, error):
        monkeypatch.setattr(refresh.time, "sleep", lambda seconds: None)
        mock_urlopen.return_value.__enter__.return_value.read.side_effect = error
        with pytest.raises(type(error)):
            refresh.fetch_litellm_catalog(max_retries=2)
        assert mock_urlopen.call_count == 2
        assert "ERROR: Failed to fetch" in capsys.readouterr().err


class TestMergeLogic:
    """Test the merge logic: updates, additions, curated field protection."""

    def _make_existing(self, models):
        return {"_README": {"description": "Test"}, "models": models}

    def test_update_existing_model_capacity(self):
        existing = self._make_existing(
            [
                {
                    "model_name": "gpt-5",
                    "aliases": ["gpt5"],
                    "intelligence_score": 16,
                    "description": "Curated description",
                    "context_window": 100000,
                    "max_output_tokens": 50000,
                    "supports_images": False,
                    "supports_function_calling": False,
                    "supports_json_mode": False,
                }
            ]
        )
        litellm_models = [
            {
                "model_name": "gpt-5",
                "context_window": 400000,
                "max_output_tokens": 128000,
                "supports_images": True,
                "supports_function_calling": True,
                "supports_json_mode": True,
            }
        ]
        from providers.shared.provider_type import ProviderType

        updated, result = refresh.merge_provider("openai_models.json", existing, litellm_models, ProviderType.OPENAI)

        model = updated["models"][0]
        assert model["context_window"] == 400000
        assert model["max_output_tokens"] == 128000
        assert model["supports_images"] is True
        assert len(result.updated) == 5

    def test_curated_fields_preserved(self):
        existing = self._make_existing(
            [
                {
                    "model_name": "gpt-5",
                    "aliases": ["gpt5", "five"],
                    "intelligence_score": 16,
                    "friendly_name": "My Custom Name",
                    "description": "My curated description",
                    "context_window": 100000,
                    "max_output_tokens": 50000,
                    "supports_images": False,
                    "supports_function_calling": False,
                    "supports_json_mode": False,
                }
            ]
        )
        litellm_models = [
            {
                "model_name": "gpt-5",
                "context_window": 400000,
                "max_output_tokens": 128000,
                "supports_images": True,
                "supports_function_calling": True,
                "supports_json_mode": True,
            }
        ]
        from providers.shared.provider_type import ProviderType

        updated, _ = refresh.merge_provider("openai_models.json", existing, litellm_models, ProviderType.OPENAI)

        model = updated["models"][0]
        assert model["aliases"] == ["gpt5", "five"]
        assert model["intelligence_score"] == 16
        assert model["friendly_name"] == "My Custom Name"
        assert model["description"] == "My curated description"

    def test_new_model_is_not_added_to_the_reviewed_catalogue(self):
        existing = self._make_existing([])
        litellm_models = [{"model_name": "gpt-99-turbo", "context_window": 500000, "max_output_tokens": 200000}]
        from providers.shared.provider_type import ProviderType

        updated, result = refresh.merge_provider("openai_models.json", existing, litellm_models, ProviderType.OPENAI)

        assert updated["models"] == []
        assert not result.has_changes

    def test_missing_from_litellm_flagged(self):
        existing = self._make_existing(
            [
                {
                    "model_name": "custom-internal",
                    "context_window": 8192,
                    "max_output_tokens": 4096,
                    "supports_images": False,
                    "supports_function_calling": False,
                    "supports_json_mode": False,
                }
            ]
        )
        from providers.shared.provider_type import ProviderType

        _, result = refresh.merge_provider("openai_models.json", existing, [], ProviderType.OPENAI)

        assert result.not_in_litellm == ["custom-internal"]

    def test_readme_preserved(self):
        readme = {"description": "Test metadata", "docs": "https://example.com"}
        existing = {"_README": readme, "models": []}
        from providers.shared.provider_type import ProviderType

        updated, _ = refresh.merge_provider("openai_models.json", existing, [], ProviderType.OPENAI)

        assert updated["_README"] == readme


class TestDiffSummary:
    """Test diff summary generation."""

    def test_summary_with_updates(self):
        r = refresh.MergeResult("openai_models.json")
        r.updated = [
            {"model": "gpt-5", "field": "context_window", "old": 100000, "new": 400000},
        ]
        r.not_in_litellm = ["custom-internal"]

        summary = refresh.generate_summary([r])

        assert "Updated fields**: 1" in summary
        assert "Not in LiteLLM**: 1" in summary
        assert "gpt-5" in summary
        assert "100000" in summary
        assert "400000" in summary
        assert "custom-internal" in summary

    def test_empty_summary(self):
        r = refresh.MergeResult("openai_models.json")
        summary = refresh.generate_summary([r])
        assert "Updated fields**: 0" in summary


@pytest.fixture
def files(tmp_path, monkeypatch):
    """Run the whole script on a copy of a small catalogue. Nothing is downloaded and no project file is written."""

    conf = tmp_path / "conf"
    conf.mkdir()
    reviewed = {"models": [{"model_name": "gpt-5", "context_window": 1, "aliases": ["five"]}]}
    (conf / "openai_models.json").write_text(json.dumps(reviewed), encoding="utf-8")
    (conf / "azure_models.json").write_text('{"models": []}', encoding="utf-8")
    monkeypatch.setattr(refresh, "CONF_DIR", conf)
    monkeypatch.setattr(refresh, "DISCOVERED_MODELS_PATH", tmp_path / "data" / "discovered.json")
    return tmp_path


def run(monkeypatch, catalog, *arguments) -> int:
    def fetch():
        if isinstance(catalog, Exception):
            raise catalog
        return catalog

    monkeypatch.setattr(refresh, "fetch_litellm_catalog", fetch)
    monkeypatch.setattr(sys, "argv", ["refresh", *arguments])
    return refresh.main()


def contents(folder: Path) -> dict[str, str]:
    return {path.relative_to(folder).as_posix(): path.read_text(encoding="utf-8") for path in folder.rglob("*.json")}


class TestWholeRun:
    def test_new_models_go_only_to_the_discovered_list(self, files, monkeypatch, capsys):
        assert run(monkeypatch, SAMPLE_CATALOG) == 0
        after = contents(files)
        document = json.loads(after["data/discovered.json"])
        assert list(document["entries"]) == ["openai/gpt-5", "openai/gpt-99-turbo", "gemini/gemini-9-pro"]
        assert document["format"] == 1 and document["fetched_at"]
        assert after["data/discovered.json"].count("\n") == len(document["entries"]) + 7  # one line per model
        reviewed = json.loads(after["conf/openai_models.json"])["models"]
        assert [(model["model_name"], model["context_window"]) for model in reviewed] == [("gpt-5", 400000)]

        summary = capsys.readouterr().out
        assert "**New models**: 2" in summary
        assert "- `openai/gpt-99-turbo`" in summary and "- `gemini/gemini-9-pro`" in summary
        assert "- `openai/gpt-5`" not in summary  # reviewed already

    def test_the_server_can_read_the_result(self, files, monkeypatch):
        from providers.litellm_adapter import build_discovered_entries, read_discovered_list

        run(monkeypatch, SAMPLE_CATALOG)
        assert read_discovered_list(refresh.DISCOVERED_MODELS_PATH).entries == build_discovered_entries(SAMPLE_CATALOG)

    def test_nothing_changed(self, files, monkeypatch, capsys):
        run(monkeypatch, SAMPLE_CATALOG)
        before = contents(files)
        monkeypatch.setattr(refresh.time, "strftime", lambda *_: "2099-01-01")
        priced = {key: {**entry, "input_cost_per_token": 5} for key, entry in SAMPLE_CATALOG.items()}
        assert run(monkeypatch, priced) == 2
        assert contents(files) == before
        assert "No changes detected" in capsys.readouterr().out

    def test_only_the_discovered_list_changed(self, files, monkeypatch, capsys):
        run(monkeypatch, SAMPLE_CATALOG)
        before = contents(files)
        smaller = {key: entry for key, entry in SAMPLE_CATALOG.items() if key != "gemini/gemini-9-pro"}
        smaller["ollama/tiny"] = {"litellm_provider": "ollama", "mode": "chat"}
        extract = refresh.build_extract(SAMPLE_CATALOG, fetched_at="")
        monkeypatch.setattr(refresh, "build_extract", lambda catalog, fetched_at: extract)
        capsys.readouterr()
        assert run(monkeypatch, smaller) == 0
        after = contents(files)
        assert {name for name in after if after[name] != before[name]} == {"data/discovered.json"}
        output = capsys.readouterr().out
        assert "**New models**: 1 | **No longer listed**: 1" in output
        assert "- `ollama/tiny`" in output and "- `gemini/gemini-9-pro`" in output

    @pytest.mark.parametrize("catalog", [{}, {"openai/gpt-5": SAMPLE_CATALOG["openai/gpt-5"]}])
    def test_an_incomplete_list_changes_nothing(self, files, monkeypatch, capsys, catalog):
        run(monkeypatch, SAMPLE_CATALOG)
        before = contents(files)
        assert run(monkeypatch, catalog) == 1
        assert contents(files) == before
        assert "incomplete" in capsys.readouterr().err

    def test_an_empty_list_is_refused_the_first_time_too(self, files, monkeypatch):
        before = contents(files)
        assert run(monkeypatch, {}) == 1
        assert contents(files) == before

    def test_a_file_that_cannot_be_written_changes_nothing(self, files, monkeypatch, capsys):
        (files / "blocked").write_text("a file where a folder must be", encoding="utf-8")
        monkeypatch.setattr(refresh, "DISCOVERED_MODELS_PATH", files / "blocked" / "discovered.json")
        before = contents(files)
        assert run(monkeypatch, SAMPLE_CATALOG) == 1
        assert contents(files) == before
        assert not list(files.rglob("*.tmp"))
        assert "could not be written" in capsys.readouterr().err

    def test_a_failed_download_changes_nothing(self, files, monkeypatch):
        before = contents(files)
        assert run(monkeypatch, OSError("no network")) == 1
        assert contents(files) == before

    def test_dry_run_writes_only_the_summary(self, files, monkeypatch, capsys):
        before = contents(files)
        summary = files / "summary.md"
        assert run(monkeypatch, SAMPLE_CATALOG, "--dry-run", "--output-summary", str(summary)) == 0
        assert contents(files) == before
        output = capsys.readouterr().out
        assert "[DRY RUN]" in output and "providers/data/" in output
        assert "Model Catalog Refresh Summary" in summary.read_text(encoding="utf-8")

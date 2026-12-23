#!/usr/bin/env python3
"""Fetch the latest LiteLLM model list and refresh the files Unison ships.

This script is designed to run in CI (weekly cron) or locally. It:
1. Fetches the live model_prices_and_context_window.json from LiteLLM's GitHub
2. Rewrites providers/data/litellm_discovered_models.json, the models the server offers although nobody has
   reviewed them (providers/litellm_adapter.py). New models go only there, never into conf/*.json
3. Updates the capacity fields of models that conf/*.json already has; curated fields are never overwritten
4. Rewrites conf/litellm_published_limits.json, the offline extract of the published per-model
   limits (output cap, sampling flag) that providers/shared/published_limits.py checks every
   model against at runtime; nothing is fetched at request time
5. Prints a summary that names the new models, so that a person can review them

Exit codes:
    0 — changes written
    1 — error, no file changed (also when the list has fewer than half as many covered models as the current one).
        Exception: a message that files could not be written, after which some may already be replaced
    2 — no changes detected

Usage:
    python scripts/refresh_litellm_models.py
    python scripts/refresh_litellm_models.py --dry-run
    python scripts/refresh_litellm_models.py --output-summary summary.md
"""

from __future__ import annotations

import argparse
import contextlib
import http.client
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

# ---------------------------------------------------------------------------
# Ensure repo root is importable so that this script and the server build the list with the same code
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from providers.litellm_adapter import (  # noqa: E402
    DISCOVERED_MODELS_PATH,
    LITELLM_URL,
    build_discovered_document,
    is_incomplete,
)
from providers.shared.provider_type import ProviderType  # noqa: E402
from providers.shared.published_limits import EXTRACT_FILENAME, build_extract  # noqa: E402

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
CONF_DIR = REPO_ROOT / "conf"

# Map litellm_provider values → (ProviderType, conf filename)
#
# ProviderType.ANTHROPIC is deliberately absent: conf/anthropic_models.json is
# hand-curated to the latest two generations per Claude family, so the weekly
# LiteLLM refresh must not enrich entries there (the same reason the
# provider is absent from providers/litellm_adapter.py's discovery maps).
PROVIDER_MAP: dict[str, tuple[ProviderType, str]] = {
    "openai": (ProviderType.OPENAI, "openai_models.json"),
    "gemini": (ProviderType.GOOGLE, "gemini_models.json"),
    "azure": (ProviderType.AZURE, "azure_models.json"),
    "xai": (ProviderType.XAI, "xai_models.json"),
    "openrouter": (ProviderType.OPENROUTER, "openrouter_models.json"),
    "ollama": (ProviderType.CUSTOM, "custom_models.json"),
}

# The catalogue that lists the reviewed models of a provider in LiteLLM's terms
REVIEWED_CATALOGUES = {name: conf_file for name, (_, conf_file) in PROVIDER_MAP.items()} | {
    "vertex_ai": "gemini_models.json"
}

# Fields that LiteLLM is authoritative for (capacity/capability). Every other field is curated and never overwritten.
LITELLM_FIELDS = (
    "context_window",
    "max_output_tokens",
    "supports_images",
    "supports_function_calling",
    "supports_json_mode",
)

# Reviewed limits that LiteLLM's figure must not replace
KEPT_LIMITS = {
    # OpenAI's model page: 400,000 tokens in total. LiteLLM lists only the input part (272,000).
    ("gpt-5.2", "context_window"),
    # Google caps a normal request at 65,536. LiteLLM lists the 1M that needs background execution.
    ("gemini-4-carbon", "max_output_tokens"),
}


# ---------------------------------------------------------------------------
# Fetch
# ---------------------------------------------------------------------------
def fetch_litellm_catalog(max_retries: int = 2) -> dict:
    """Fetch the live LiteLLM model catalog JSON. Retries once on failure."""
    for attempt in range(max_retries):
        try:
            req = urllib.request.Request(LITELLM_URL, headers={"User-Agent": "unison-mcp-refresh/1.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError("Expected top-level dict from LiteLLM JSON")
            return data
        except (OSError, http.client.HTTPException, ValueError) as exc:  # also a download that breaks off
            if attempt < max_retries - 1:
                print(f"Fetch attempt {attempt + 1} failed: {exc}. Retrying in 30s...", file=sys.stderr)
                time.sleep(30)
            else:
                print(f"ERROR: Failed to fetch LiteLLM catalog after {max_retries} attempts: {exc}", file=sys.stderr)
                raise


# ---------------------------------------------------------------------------
# Filter
# ---------------------------------------------------------------------------
def filter_models_by_provider(catalog: dict) -> dict[str, list[dict]]:
    """Filter catalog to chat-mode models grouped by conf filename.

    Returns: {conf_filename: [list of model dicts with flat names]}
    """
    result: dict[str, list[dict]] = {}

    for full_key, entry in catalog.items():
        if not isinstance(entry, dict):
            continue
        if entry.get("mode") != "chat":
            continue

        litellm_provider = entry.get("litellm_provider")
        if litellm_provider not in PROVIDER_MAP:
            continue

        provider_type, conf_file = PROVIDER_MAP[litellm_provider]

        # Strip provider prefix from model name
        flat_name = full_key
        for prefix in (f"{litellm_provider}/",):
            if flat_name.startswith(prefix):
                flat_name = flat_name[len(prefix) :]
                break

        model_info = {
            "model_name": flat_name,
            "context_window": entry.get("max_input_tokens") or 0,
            "max_output_tokens": entry.get("max_output_tokens") or 0,
            "supports_images": bool(entry.get("supports_vision", False)),
            "supports_function_calling": bool(entry.get("supports_function_calling", False)),
            "supports_json_mode": bool(entry.get("supports_response_schema", False)),
            "_supports_reasoning": bool(entry.get("supports_reasoning", False)),
            "_provider_type": provider_type,
        }

        result.setdefault(conf_file, []).append(model_info)

    return result


# ---------------------------------------------------------------------------
# Merge
# ---------------------------------------------------------------------------
class MergeResult:
    """Tracks changes made during a merge for summary generation."""

    def __init__(self, conf_file: str):
        self.conf_file = conf_file
        self.updated: list[dict] = []  # {"model": name, "field": f, "old": v, "new": v}
        self.not_in_litellm: list[str] = []

    @property
    def has_changes(self) -> bool:
        return bool(self.updated)


def merge_provider(
    conf_file: str,
    existing_data: dict,
    litellm_models: list[dict],
    provider_type: ProviderType,
) -> tuple[dict, MergeResult]:
    """Update the capacity fields of the models in an existing conf JSON structure. Never adds a model.

    Returns (updated_data, merge_result).
    """
    result = MergeResult(conf_file)

    models = list(existing_data.get("models", []))
    litellm_by_name = {m["model_name"]: m for m in litellm_models}

    for model in models:
        name = model["model_name"]
        litellm_entry = litellm_by_name.get(name)
        if not litellm_entry:
            result.not_in_litellm.append(name)
            continue

        for field in LITELLM_FIELDS:
            if (name, field) in KEPT_LIMITS:
                continue
            new_val = litellm_entry.get(field)
            if new_val is None or new_val == 0 or new_val is False:
                continue
            old_val = model.get(field)
            if old_val != new_val:
                result.updated.append(
                    {
                        "model": name,
                        "field": field,
                        "old": old_val,
                        "new": new_val,
                    }
                )
                model[field] = new_val

    updated_data = dict(existing_data)
    updated_data["models"] = models
    return updated_data, result


# ---------------------------------------------------------------------------
# Discovered models
# ---------------------------------------------------------------------------
class DiscoveredResult:
    """The new list of discovered models, compared with the file that is there."""

    def __init__(self, catalog: dict, *, fetched_at: str):
        self.document = build_discovered_document(catalog, fetched_at=fetched_at)
        entries = self.document["entries"]
        try:
            previous = json.loads(DISCOVERED_MODELS_PATH.read_text(encoding="utf-8"))["entries"]
            previous = dict(previous)
        except (OSError, ValueError, KeyError, TypeError):
            previous = {}
        self.previous_count = len(previous)
        # The order counts too: it decides which model gets an alias that two of them could have.
        self.changed = list(previous.items()) != list(entries.items())
        self.incomplete = is_incomplete(len(entries), len(previous))
        reviewed = _reviewed_names()
        self.new = [
            key
            for key, entry in entries.items()
            if key not in previous and key.removeprefix(f"{entry['provider']}/") not in reviewed[entry["provider"]]
        ]
        self.removed = [key for key in previous if key not in entries]


def _reviewed_names() -> dict[str, set[str]]:
    """The names in the reviewed catalogue of each provider, retired ones too, by LiteLLM's name for the provider."""
    names = {}
    for litellm_provider, conf_file in REVIEWED_CATALOGUES.items():
        path = CONF_DIR / conf_file
        data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        names[litellm_provider] = {model["model_name"] for model in data.get("models", [])}
        for retired in data.get("retired_models", []):
            names[litellm_provider] |= {retired["model_name"], *retired["aliases"]}
    return names


# ---------------------------------------------------------------------------
# Published-limits extract
# ---------------------------------------------------------------------------
def format_extract(document: dict) -> str:
    """The extract as text: one entry per line, so a refresh diff reads line by line."""
    head = {key: document[key] for key in ("format", "source", "fetched_at")}
    lines = ["{"]
    for key, value in head.items():
        lines.append(f"  {json.dumps(key)}: {json.dumps(value)},")
    lines.append('  "entries": {')
    items = list(document["entries"].items())
    for index, (key, record) in enumerate(items):
        comma = "," if index < len(items) - 1 else ""
        lines.append(f"    {json.dumps(key)}: {json.dumps(record, separators=(', ', ': '))}{comma}")
    lines.append("  }")
    lines.append("}")
    return "\n".join(lines) + "\n"


def published_limits_text(catalog: dict, *, fetched_at: str, path: Path) -> str | None:
    """The new text of the published-limits extract at ``path``; ``None`` when its entries did not change.

    ``fetched_at`` is only rewritten together with a change to the entries, so an unchanged catalog leaves the file
    (and the weekly PR) untouched.
    """
    document = build_extract(catalog, fetched_at=fetched_at)
    try:
        previous = json.loads(path.read_text(encoding="utf-8")).get("entries")
    except (OSError, ValueError, AttributeError):
        previous = None
    return None if previous == document["entries"] else format_extract(document)


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------
def replace_files(texts: dict[Path, str]) -> None:
    """Write every new text to a temporary file first, so that an error while writing changes no file.

    Only then are the files replaced, one after the other. No file is ever left half written.
    """
    temporary = {path: path.with_name(path.name + ".tmp") for path in texts}
    try:
        for path, text in texts.items():
            path.parent.mkdir(exist_ok=True)
            temporary[path].write_text(text, encoding="utf-8")
        for path, source in temporary.items():
            os.replace(source, path)
    finally:
        for source in temporary.values():
            with contextlib.suppress(OSError):
                source.unlink()


# ---------------------------------------------------------------------------
# Diff summary
# ---------------------------------------------------------------------------
def generate_summary(results: list[MergeResult], discovered: DiscoveredResult | None = None) -> str:
    """Generate a markdown diff summary for use as a PR body."""
    lines = ["## Model Catalog Refresh Summary\n"]

    total_updated = sum(len(r.updated) for r in results)
    new = discovered.new if discovered else []
    removed = discovered.removed if discovered else []
    total_missing = sum(len(r.not_in_litellm) for r in results)

    lines.append(
        f"**Updated fields**: {total_updated} | "
        f"**New models**: {len(new)} | "
        f"**No longer listed**: {len(removed)} | "
        f"**Not in LiteLLM**: {total_missing}\n"
    )

    if new or removed:
        lines.append(f"### `{DISCOVERED_MODELS_PATH.name}`\n")
    if new:
        lines.append("**New models, not reviewed** (offered as auto-discovered; add the good ones to `conf/`):")
        lines.extend(f"- `{key}`" for key in new)
        lines.append("")
    if removed:
        lines.append("**No longer in LiteLLM's list** (not offered any more unless reviewed):")
        lines.extend(f"- `{key}`" for key in removed)
        lines.append("")

    for r in results:
        if not r.updated and not r.not_in_litellm:
            continue

        lines.append(f"### `{r.conf_file}`\n")

        if r.updated:
            lines.append("**Updated:**")
            for u in r.updated:
                lines.append(f"- `{u['model']}`.{u['field']}: `{u['old']}` → `{u['new']}`")
            lines.append("")

        if r.not_in_litellm:
            lines.append("**Not found in LiteLLM** (may be pre-release, deprecated, or custom):")
            for name in r.not_in_litellm:
                lines.append(f"- `{name}`")
            lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser(description="Refresh model catalog from LiteLLM")
    parser.add_argument("--dry-run", action="store_true", help="Print summary without writing files")
    parser.add_argument("--output-summary", type=str, help="Write summary to this file path")
    args = parser.parse_args()

    # Fetch
    try:
        catalog = fetch_litellm_catalog()
    except Exception:
        return 1

    print(f"Fetched {len(catalog)} entries from LiteLLM catalog")

    stamp = time.strftime("%Y-%m-%d", time.gmtime())
    discovered = DiscoveredResult(catalog, fetched_at=stamp)
    count = len(discovered.document["entries"])
    if discovered.incomplete:
        print(
            f"ERROR: the published list has {count} covered models, the current one {discovered.previous_count}. "
            "It looks incomplete, so no file was changed.",
            file=sys.stderr,
        )
        return 1

    # Filter by provider
    provider_models = filter_models_by_provider(catalog)
    print(
        f"Filtered to {sum(len(v) for v in provider_models.values())} chat models "
        f"across {len(provider_models)} providers"
    )

    # Merge each provider
    all_results: list[MergeResult] = []
    texts: dict[Path, str] = {}  # the files to write, with their new content

    for conf_file, litellm_models in sorted(provider_models.items()):
        conf_path = CONF_DIR / conf_file
        if not conf_path.exists():
            print(f"  SKIP {conf_file}: file not found")
            continue

        with open(conf_path, encoding="utf-8") as f:
            existing_data = json.load(f)

        provider_type = PROVIDER_MAP[next(k for k, (_, fname) in PROVIDER_MAP.items() if fname == conf_file)][0]

        updated_data, result = merge_provider(conf_file, existing_data, litellm_models, provider_type)
        all_results.append(result)

        if result.has_changes:
            texts[conf_path] = json.dumps(updated_data, indent=2) + "\n"

        status = []
        if result.updated:
            status.append(f"{len(result.updated)} field updates")
        if result.not_in_litellm:
            status.append(f"{len(result.not_in_litellm)} not in LiteLLM")

        print(f"  {conf_file}: {', '.join(status) if status else 'no changes'}")

    # Generate summary
    print(f"  {DISCOVERED_MODELS_PATH.name}: {count} models, {len(discovered.new)} new")
    summary = generate_summary(all_results, discovered)

    if args.output_summary:
        Path(args.output_summary).write_text(summary, encoding="utf-8")
        print(f"Summary written to {args.output_summary}")

    # The published-limits extract is refreshed from the same catalog
    extract_path = CONF_DIR / EXTRACT_FILENAME
    extract = published_limits_text(catalog, fetched_at=stamp, path=extract_path)
    if extract is not None:
        texts[extract_path] = extract
    if discovered.changed:
        texts[DISCOVERED_MODELS_PATH] = format_extract(discovered.document)

    if not texts:
        print("\nNo changes detected.")
        if not args.output_summary:
            print(summary)
        return 2

    if args.dry_run:
        print("\n[DRY RUN] Would update the following files:")
        for path in texts:
            print(f"  {_shown(path)}")
        print("\n" + summary)
        return 0

    try:
        replace_files(texts)
    except OSError as exc:
        print(f"ERROR: the files could not be written, check them with git status: {exc}", file=sys.stderr)
        return 1
    for path in texts:
        print(f"  Wrote {_shown(path)}")
    print(f"\n{len(texts)} file(s) updated.")
    if not args.output_summary:
        print("\n" + summary)
    return 0


def _shown(path: Path) -> str:
    folder = "providers/data" if path == DISCOVERED_MODELS_PATH else "conf"
    return f"{folder}/{path.name}"


if __name__ == "__main__":
    sys.exit(main())

"""Models that LiteLLM lists and nobody has reviewed for Unison yet ("discovered" models).

The registries add these models to the reviewed ones in ``conf/``. They come from
``providers/data/litellm_discovered_models.json``, a trimmed copy of LiteLLM's published model list that
``scripts/refresh_litellm_models.py`` writes. The ``litellm`` package is not imported: that takes longer than the rest
of the server's start, and it downloads the list each time.

With ``UNISON_LIVE_MODEL_LIST=true`` the server downloads the list at start instead (:func:`use_live_list`).

The file lies outside ``conf/`` because Docker Compose keeps ``conf/`` in a volume, where an upgrade would not reach it.
"""

from __future__ import annotations

import json
import logging
import queue
import re
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .shared import ProviderType
from .shared.temperature import FixedTemperatureConstraint, RangeTemperatureConstraint, TemperatureConstraint

logger = logging.getLogger(__name__)

LITELLM_URL = "https://raw.githubusercontent.com/BerriAI/litellm/main/model_prices_and_context_window.json"
DISCOVERED_MODELS_PATH = Path(__file__).resolve().parent / "data" / "litellm_discovered_models.json"
LIST_FORMAT = 1

#: Limits for the live list. The time covers the whole download, not one step of it.
LIVE_LIST_SECONDS = 5.0
MAX_LIST_BYTES = 32 * 1024 * 1024  # LiteLLM's list had 6.5 MB in December 2026

# ---------------------------------------------------------------------------
# Provider prefix → ProviderType mapping
# ---------------------------------------------------------------------------
_PREFIX_TO_PROVIDER: dict[str, ProviderType] = {
    "openai/": ProviderType.OPENAI,
    "gemini/": ProviderType.GOOGLE,
    "vertex_ai/": ProviderType.GOOGLE,
    "azure/": ProviderType.AZURE,
    "xai/": ProviderType.XAI,
    "openrouter/": ProviderType.OPENROUTER,
    "ollama/": ProviderType.CUSTOM,
}

# Reverse mapping: ProviderType → list of litellm_provider strings to match
_PROVIDER_TO_LITELLM: dict[ProviderType, set[str]] = {
    ProviderType.OPENAI: {"openai"},
    ProviderType.GOOGLE: {"gemini", "vertex_ai"},
    ProviderType.AZURE: {"azure"},
    ProviderType.XAI: {"xai"},
    ProviderType.OPENROUTER: {"openrouter"},
    ProviderType.CUSTOM: {"ollama"},
}
_COVERED_PROVIDERS = frozenset(name for names in _PROVIDER_TO_LITELLM.values() for name in names)

# The fields that _map_fields reads, with the value it assumes when a field is missing. Only other values are stored.
_LIMIT_FIELDS = ("max_input_tokens", "max_output_tokens")
_FLAG_DEFAULTS = {
    "supports_vision": False,
    "supports_function_calling": False,
    "supports_response_schema": False,
    "supports_reasoning": False,
    "supports_system_messages": True,
}

Entry = dict[str, Any]


# ---------------------------------------------------------------------------
# Building and reading the list
# ---------------------------------------------------------------------------
def build_discovered_entries(catalog: Mapping[str, Any]) -> dict[str, Entry]:
    """Trim LiteLLM's published list to the chat models of the covered providers.

    The order of the source is kept: two entries can end up with the same name, and the first model that claims an
    alias gets it.
    """

    expanded: dict[str, Any] = dict(catalog)
    for info in catalog.values():
        aliases = info.get("aliases") if isinstance(info, Mapping) else None
        for alias in aliases if isinstance(aliases, list) else []:
            if isinstance(alias, str) and alias not in expanded:  # as litellm: an existing name wins
                expanded[alias] = info

    entries: dict[str, Entry] = {}
    for key, info in expanded.items():
        if not isinstance(info, Mapping) or info.get("mode") != "chat":
            continue
        if entry := _entry(key, info.get("litellm_provider"), info):
            entries[key] = entry
    return entries


def _entry(key: str, provider: Any, info: Mapping[str, Any]) -> Entry | None:
    """The stored form of one model, with every value checked; ``None`` when no covered provider has it."""
    if not isinstance(provider, str) or provider not in _COVERED_PROVIDERS or not _strip_prefix(key):
        return None
    entry: Entry = {"provider": provider}
    for name in _LIMIT_FIELDS:
        if limit := _limit(info.get(name)):
            entry[name] = limit
    for name, default in _FLAG_DEFAULTS.items():
        if bool(info.get(name, default)) is not default:
            entry[name] = not default
    return entry


def _limit(value: Any) -> int:
    """A token limit as a whole number; 0 when it is missing or not a number."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value < 10**12:
        return 0
    return int(value)


def build_discovered_document(catalog: Mapping[str, Any], *, fetched_at: str) -> dict[str, Any]:
    """The content of the shipped file."""
    entries = build_discovered_entries(catalog)
    return {"format": LIST_FORMAT, "source": LITELLM_URL, "fetched_at": fetched_at, "entries": entries}


@dataclass(frozen=True)
class DiscoveredList:
    """The list in use. ``date`` is ``None`` when it is not known; ``live`` means it was downloaded at start."""

    entries: Mapping[str, Entry]
    date: str | None = None
    live: bool = False


def read_discovered_list(path: Path) -> DiscoveredList:
    """Read a file written by the refresh script. Raises ``OSError`` or ``ValueError`` when it cannot be used."""

    if path.stat().st_size > MAX_LIST_BYTES:
        raise ValueError(f"the file is over the {MAX_LIST_BYTES} byte limit")
    document = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict) or document.get("format") != LIST_FORMAT:
        raise ValueError(f"it is not a model list in format {LIST_FORMAT}")
    raw = document.get("entries")
    entries = {
        key: entry
        for key, stored in (raw.items() if isinstance(raw, dict) else ())
        if isinstance(stored, dict) and (entry := _entry(key, stored.get("provider"), stored))
    }
    if not entries:
        raise ValueError("it holds no models")
    date = document.get("fetched_at")
    return DiscoveredList(entries, date if isinstance(date, str) and date else None)


_EMPTY_LIST = DiscoveredList({})
_list_lock = threading.Lock()
_list: DiscoveredList | None = None


def discovered_list() -> DiscoveredList:
    """The list in use. The shipped file is read once, when a registry first needs it."""

    global _list
    with _list_lock:
        if _list is None:
            try:
                _list = read_discovered_list(DISCOVERED_MODELS_PATH)
            except (OSError, ValueError, RecursionError) as exc:
                _list = _EMPTY_LIST
                logger.warning(
                    "The list of discovered models %s cannot be used (%s), so only reviewed models are offered. "
                    "Reinstall Unison or run scripts/refresh_litellm_models.py to repair it.",
                    DISCOVERED_MODELS_PATH,
                    exc,
                )
        return _list


def set_discovered_list(new_list: DiscoveredList | None) -> None:
    """Replace the list for registries that are built from now on; ``None`` goes back to the shipped file."""

    global _list
    with _list_lock:
        _list = new_list


# ---------------------------------------------------------------------------
# Live list (UNISON_LIVE_MODEL_LIST)
# ---------------------------------------------------------------------------
def _download_live_list(deadline: float) -> DiscoveredList:
    import httpx

    body = bytearray()
    with httpx.stream("GET", LITELLM_URL, timeout=LIVE_LIST_SECONDS) as response:
        response.raise_for_status()
        for chunk in response.iter_bytes():
            body += chunk
            if len(body) > MAX_LIST_BYTES:
                raise ValueError(f"the download is over the {MAX_LIST_BYTES} byte limit")
            if time.monotonic() > deadline:
                raise TimeoutError("the download took too long")
    catalog = json.loads(body)
    if not isinstance(catalog, dict):
        raise ValueError("the download is not a model list")
    return DiscoveredList(build_discovered_entries(catalog), live=True)


def use_live_list() -> bool:
    """Download LiteLLM's published list and use it instead of the shipped one. ``False`` when that is not possible.

    Waits at most :data:`LIVE_LIST_SECONDS` in total. An answer that comes later is ignored, so the models never change
    while the server runs. Registries that exist already must be reloaded by the caller.
    """

    answers: queue.SimpleQueue[DiscoveredList | Exception] = queue.SimpleQueue()
    deadline = time.monotonic() + LIVE_LIST_SECONDS

    def download() -> None:
        try:
            answers.put(_download_live_list(deadline))
        except Exception as exc:
            answers.put(exc)

    threading.Thread(target=download, name="live-model-list", daemon=True).start()
    try:
        answer = answers.get(timeout=LIVE_LIST_SECONDS)
    except queue.Empty:
        answer = TimeoutError(f"no answer after {LIVE_LIST_SECONDS:g} seconds")

    shipped = discovered_list()
    if isinstance(answer, DiscoveredList) and is_incomplete(len(answer.entries), len(shipped.entries)):
        answer = ValueError(f"it has {len(answer.entries)} usable models, the shipped list has {len(shipped.entries)}")
    if isinstance(answer, Exception):
        logger.warning(
            "UNISON_LIVE_MODEL_LIST is on, but the published model list cannot be used (%s: %s). "
            "Using the shipped list%s.",
            type(answer).__name__,
            answer,
            f" of {shipped.date}" if shipped.date else "",
        )
        return False
    set_discovered_list(answer)
    logger.info("Using the live model list with %d models", len(answer.entries))
    return True


def is_incomplete(new_count: int, current_count: int) -> bool:
    """Whether a downloaded list has too few models to be the whole list."""
    return new_count == 0 or new_count * 2 < current_count


# ---------------------------------------------------------------------------
# Model discovery
# ---------------------------------------------------------------------------
_discovery_enabled = True


def set_discovery_enabled(enabled: bool) -> None:
    """Toggle LiteLLM model discovery globally (useful for tests)."""
    global _discovery_enabled
    _discovery_enabled = enabled


def is_available() -> bool:
    """Return True if discovery is enabled and there is a list with models."""
    return _discovery_enabled and bool(discovered_list().entries)


def get_models_for_provider(provider_type: ProviderType) -> dict[str, dict[str, Any]]:
    """Return a mapping of flat model names → capability fields for a provider.

    Keys are stripped of their provider prefix (e.g. ``openai/gpt-5`` becomes ``gpt-5``).
    """
    litellm_providers = _PROVIDER_TO_LITELLM.get(provider_type)
    if not litellm_providers or not is_available():
        return {}

    return {
        flat_name: _map_fields(flat_name, entry)
        for key, entry in discovered_list().entries.items()
        if entry["provider"] in litellm_providers and (flat_name := _strip_prefix(key))
    }


def _strip_prefix(litellm_key: str) -> str:
    """Remove the provider prefix from a LiteLLM model key."""
    for prefix in _PREFIX_TO_PROVIDER:
        if litellm_key.startswith(prefix):
            return litellm_key[len(prefix) :]
    # Some entries have no prefix (e.g. bare model names under openai)
    return litellm_key


def _map_fields(flat_name: str, entry: dict[str, Any]) -> dict[str, Any]:
    """Convert an entry with LiteLLM's field names to a dict matching ModelCapabilities fields."""
    max_input = entry.get("max_input_tokens") or 0
    max_output = entry.get("max_output_tokens") or 0

    supports_vision = bool(entry.get("supports_vision", False))
    supports_function_calling = bool(entry.get("supports_function_calling", False))
    supports_json = bool(entry.get("supports_response_schema", False))
    supports_reasoning = bool(entry.get("supports_reasoning", False))
    supports_system = bool(entry.get("supports_system_messages", True))

    return {
        "context_window": max_input,
        "max_output_tokens": max_output,
        "supports_images": supports_vision,
        "supports_function_calling": supports_function_calling,
        "supports_json_mode": supports_json,
        "supports_extended_thinking": supports_reasoning,
        "supports_system_prompts": supports_system,
        "supports_streaming": True,
        # Pass raw reasoning flag for inference helpers
        "_litellm_supports_reasoning": supports_reasoning,
    }


# ---------------------------------------------------------------------------
# Inference helpers for auto-discovered models
# ---------------------------------------------------------------------------

# Pattern → intelligence score mapping (checked in order, first match wins)
_FAMILY_SCORE_PATTERNS: list[tuple[re.Pattern[str], int]] = [
    (re.compile(r"(ultra|opus)", re.I), 17),
    (re.compile(r"pro", re.I), 16),
    (re.compile(r"(flash|fast)", re.I), 12),
    (re.compile(r"(mini|lite|small)", re.I), 10),
    (re.compile(r"nano", re.I), 7),
]


def infer_intelligence_score(model_name: str, model_info: dict[str, Any]) -> int:
    """Guess an intelligence score (1-20) from model name and metadata."""
    score = 12  # default middle ground

    for pattern, value in _FAMILY_SCORE_PATTERNS:
        if pattern.search(model_name):
            score = value
            break

    # Context window boost
    ctx = model_info.get("context_window", 0)
    if ctx >= 1_000_000:
        score = max(score, 14)
    elif ctx >= 200_000:
        score = max(score, 13)

    return min(20, max(1, score))


def infer_aliases(model_name: str) -> list[str]:
    """Generate simple aliases by stripping hyphens and dots."""
    aliases: list[str] = []

    # e.g. "gpt-5.2-mini" → "gpt5.2-mini"
    no_hyphens_first = re.sub(r"^([a-zA-Z]+)-", r"\1", model_name)
    if no_hyphens_first != model_name:
        aliases.append(no_hyphens_first)

    return aliases


def infer_thinking_support(model_name: str, model_info: dict[str, Any]) -> tuple[bool, int]:
    """Return (supports_extended_thinking, max_thinking_tokens)."""
    if model_info.get("_litellm_supports_reasoning") or model_info.get("supports_extended_thinking"):
        return True, 32768
    return False, 0


def infer_temperature_constraint(model_name: str, model_info: dict[str, Any]) -> tuple[bool, TemperatureConstraint]:
    """Return (supports_temperature, constraint)."""
    name_lower = model_name.lower()

    # Check for known reasoning-only patterns
    reasoning_patterns = ("o1", "o3", "o4", "-reasoning")
    for pat in reasoning_patterns:
        if pat in name_lower:
            return False, FixedTemperatureConstraint(1.0)

    return True, RangeTemperatureConstraint(0.0, 2.0, 0.3)


def infer_defaults(
    model_name: str,
    model_info: dict[str, Any],
    provider_type: ProviderType,
) -> dict[str, Any]:
    """Build a complete defaults dict for an auto-discovered model.

    The returned dict contains all Unison-specific fields with inferred or
    safe-default values, ready to be merged with LiteLLM's base fields.
    """
    score = infer_intelligence_score(model_name, model_info)
    aliases = infer_aliases(model_name)
    thinks, think_tokens = infer_thinking_support(model_name, model_info)
    supports_temp, temp_constraint = infer_temperature_constraint(model_name, model_info)

    supports_images = model_info.get("supports_images", False)

    provider_labels = {
        ProviderType.OPENAI: "OpenAI",
        ProviderType.GOOGLE: "Gemini",
        ProviderType.AZURE: "Azure",
        ProviderType.XAI: "X.AI",
        ProviderType.OPENROUTER: "OpenRouter",
        ProviderType.CUSTOM: "Custom",
        ProviderType.DIAL: "DIAL",
    }
    label = provider_labels.get(provider_type, "Unknown")

    return {
        "intelligence_score": score,
        "aliases": aliases,
        "friendly_name": f"{label} ({model_name})",
        "description": "Auto-discovered via LiteLLM",
        "max_thinking_tokens": think_tokens,
        "supports_extended_thinking": thinks,
        "supports_temperature": supports_temp,
        "temperature_constraint": temp_constraint,
        "allow_code_generation": False,
        "use_openai_response_api": False,
        "default_reasoning_effort": None,
        "max_image_size_mb": 20.0 if supports_images else 0.0,
    }

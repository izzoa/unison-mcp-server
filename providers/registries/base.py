"""Shared infrastructure for JSON-backed model registries."""

from __future__ import annotations

import importlib.resources
import json
import logging
from collections.abc import Iterable
from dataclasses import dataclass, fields
from pathlib import Path

from utils.env import get_env
from utils.file_utils import read_json_file

from ..shared import ModelCapabilities, ProviderType, TemperatureConstraint

logger = logging.getLogger(__name__)


CAPABILITY_FIELD_NAMES = {field.name for field in fields(ModelCapabilities)}


@dataclass(frozen=True)
class RetiredModel:
    """A model its provider no longer offers, and the reviewed model to use instead (``retired_models`` in conf/)."""

    model_name: str
    replacement: str


def retired_model_message(requested_name: str, retired: RetiredModel) -> str:
    """The error for a request that names a retired model."""

    return (
        f"Model '{requested_name}' is no longer offered: its provider has retired it or announced its shutdown. "
        f"Use '{retired.replacement}' instead."
    )


# Fields filled from LiteLLM for models that exist ONLY in LiteLLM (auto-discovered entries).
# A curated JSON entry is never overridden by the registry merge; LiteLLM can only lower its output cap and
# narrow its temperature range at read time (providers/shared/published_limits.py, apply_published_limits).
# Note: supports_extended_thinking is excluded — LiteLLM's "supports_reasoning"
# has different semantics from Unison's thinking mode API.
_LITELLM_BASE_FIELDS = frozenset(
    {
        "context_window",
        "max_output_tokens",
        "supports_images",
        "supports_function_calling",
        "supports_json_mode",
    }
)


class CustomModelRegistryBase:
    """Load and expose capability metadata from a JSON manifest."""

    def __init__(
        self,
        *,
        env_var_name: str,
        default_filename: str,
        config_path: str | None = None,
    ) -> None:
        self._env_var_name = env_var_name
        self._default_filename = default_filename
        self._use_resources = False
        self._resource_package = "conf"
        self._default_path = Path(__file__).resolve().parents[3] / "conf" / default_filename

        self._litellm_discovery = config_path is None  # Only discover when using default config
        if config_path:
            self.config_path = Path(config_path)
        else:
            env_path = get_env(env_var_name)
            if env_path:
                self.config_path = Path(env_path)
            else:
                try:
                    resource = importlib.resources.files(self._resource_package).joinpath(default_filename)
                    if hasattr(resource, "read_text"):
                        self._use_resources = True
                        self.config_path = None
                    else:
                        raise AttributeError("resource accessor not available")
                except Exception:
                    self.config_path = Path(__file__).resolve().parents[3] / "conf" / default_filename

        self.alias_map: dict[str, str] = {}
        self.model_map: dict[str, ModelCapabilities] = {}
        self._extras: dict[str, dict] = {}
        self._retired: dict[str, RetiredModel] = {}

    def reload(self) -> None:
        data = self._load_config_data()
        json_configs = [config for config in self._parse_models(data) if config is not None]
        self._retired = self._parse_retired(data, json_configs)

        if self._litellm_discovery:
            json_configs = self._merge_with_litellm(json_configs)
        self._build_maps(json_configs)

    def _merge_with_litellm(
        self,
        json_configs: list[ModelCapabilities],
    ) -> list[ModelCapabilities]:
        """Merge JSON-parsed configs with LiteLLM-discovered models.

        Strategy:
        - Models in both: the JSON entry is kept as-is (JSON is authoritative for curated models).
        - Models in LiteLLM only: auto-discovered with inferred defaults.
        - Models in JSON only: kept as-is.
        """
        from ..litellm_adapter import get_models_for_provider, infer_defaults, is_available

        if not is_available():
            return json_configs

        provider_type = self._provider_default()
        litellm_models = get_models_for_provider(provider_type)

        if not litellm_models:
            return json_configs

        # Index JSON configs by model name for fast lookup
        json_by_name: dict[str, ModelCapabilities] = {}
        for cfg in json_configs:
            json_by_name[cfg.model_name] = cfg

        merged: list[ModelCapabilities] = []
        seen_names: set[str] = set()

        # 1. Process JSON models — keep as-is (JSON is authoritative for curated models)
        for cfg in json_configs:
            seen_names.add(cfg.model_name)
            merged.append(cfg)

        # 2. Process LiteLLM-only models (auto-discovered)
        # Collect the names that an inferred alias must not take: a duplicate would make the whole catalogue unusable
        existing_aliases: set[str] = {name.lower() for name in litellm_models} | set(self._retired)
        for cfg in merged:
            existing_aliases.add(cfg.model_name.lower())
            for alias in cfg.aliases:
                existing_aliases.add(alias.lower())

        for model_name, litellm_data in litellm_models.items():
            if model_name in seen_names or model_name.lower() in self._retired:
                continue

            defaults = infer_defaults(model_name, litellm_data, provider_type)

            # Filter out aliases that conflict with existing ones
            safe_aliases = [a for a in defaults.get("aliases", []) if a.lower() not in existing_aliases]
            for a in safe_aliases:
                existing_aliases.add(a.lower())
            defaults["aliases"] = safe_aliases

            # Build the ModelCapabilities from merged LiteLLM + inferred data
            cap_fields = {}
            cap_fields["provider"] = provider_type
            cap_fields["model_name"] = model_name
            cap_fields["auto_discovered"] = True

            # LiteLLM base fields (for auto-discovered, use all available data)
            _AUTO_DISCOVER_FIELDS = _LITELLM_BASE_FIELDS | {
                "supports_system_prompts",
                "supports_streaming",
            }
            for field_name in _AUTO_DISCOVER_FIELDS:
                if field_name in litellm_data:
                    cap_fields[field_name] = litellm_data[field_name]

            # Inferred defaults for Unison-specific fields
            for key, value in defaults.items():
                if key.startswith("_"):
                    continue
                if key in CAPABILITY_FIELD_NAMES:
                    cap_fields[key] = value

            # Only include fields that ModelCapabilities recognizes
            filtered = {k: v for k, v in cap_fields.items() if k in CAPABILITY_FIELD_NAMES}
            try:
                cap = ModelCapabilities(**filtered)
                merged.append(cap)
            except Exception:
                logger.debug("Skipping auto-discovered model %s: invalid fields", model_name)

        logger.debug(
            "LiteLLM merge for %s: %d JSON + %d auto-discovered = %d total",
            provider_type.value,
            len(json_configs),
            len(merged) - len(json_configs),
            len(merged),
        )

        return merged

    def list_models(self) -> list[str]:
        return list(self.model_map.keys())

    def list_aliases(self) -> list[str]:
        return list(self.alias_map.keys())

    def resolve(self, name_or_alias: str) -> ModelCapabilities | None:
        key = name_or_alias.lower()
        canonical = self.alias_map.get(key)
        if canonical:
            return self.model_map.get(canonical)

        for model_name in self.model_map:
            if model_name.lower() == key:
                return self.model_map[model_name]
        return None

    def get_capabilities(self, name_or_alias: str) -> ModelCapabilities | None:
        return self.resolve(name_or_alias)

    def get_retired(self, name_or_alias: str) -> RetiredModel | None:
        """The retired model that ``name_or_alias`` stood for, or ``None`` when it is not a retired name."""

        return self._retired.get(name_or_alias.strip().lower())

    def get_entry(self, model_name: str) -> dict | None:
        return self._extras.get(model_name)

    def get_model_config(self, model_name: str) -> ModelCapabilities | None:
        """Backwards-compatible accessor for registries expecting this helper."""

        return self.model_map.get(model_name) or self.resolve(model_name)

    def iter_entries(self) -> Iterable[tuple[str, ModelCapabilities, dict]]:
        for model_name, capability in self.model_map.items():
            yield model_name, capability, self._extras.get(model_name, {})

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _load_config_data(self) -> dict:
        if self._use_resources:
            try:
                resource = importlib.resources.files(self._resource_package).joinpath(self._default_filename)
                if hasattr(resource, "read_text"):
                    config_text = resource.read_text(encoding="utf-8")
                else:  # pragma: no cover - legacy Python fallback
                    with resource.open("r", encoding="utf-8") as handle:
                        config_text = handle.read()
                data = json.loads(config_text)
            except FileNotFoundError:
                logger.debug("Packaged %s not found", self._default_filename)
                return {"models": []}
            except Exception as exc:
                logger.warning("Failed to read packaged %s: %s", self._default_filename, exc)
                return {"models": []}
            return data or {"models": []}

        if not self.config_path:
            raise FileNotFoundError("Registry configuration path is not set")

        if not self.config_path.exists():
            logger.debug("Model registry config not found at %s", self.config_path)
            if self.config_path == self._default_path:
                fallback = Path.cwd() / "conf" / self._default_filename
                if fallback != self.config_path and fallback.exists():
                    logger.debug("Falling back to %s", fallback)
                    self.config_path = fallback
                else:
                    return {"models": []}
            else:
                return {"models": []}

        data = read_json_file(str(self.config_path))
        return data or {"models": []}

    @property
    def use_resources(self) -> bool:
        return self._use_resources

    def _parse_models(self, data: dict) -> Iterable[ModelCapabilities | None]:
        for raw in data.get("models", []):
            if not isinstance(raw, dict):
                continue
            yield self._convert_entry(raw)

    @staticmethod
    def _parse_retired(data: dict, configs: Iterable[ModelCapabilities]) -> dict[str, RetiredModel]:
        """Map every name of every retired model to its record. A name that a current model uses is not retired."""

        in_use = {name.lower() for config in configs for name in (config.model_name, *config.aliases)}
        retired: dict[str, RetiredModel] = {}
        for raw in data.get("retired_models", []):
            record = RetiredModel(model_name=raw["model_name"], replacement=raw["replacement"])
            for name in (record.model_name, *raw.get("aliases", [])):
                if name.lower() not in in_use:
                    retired[name.lower()] = record
        return retired

    def _convert_entry(self, raw: dict) -> ModelCapabilities | None:
        entry = dict(raw)
        model_name = entry.get("model_name")
        if not model_name:
            return None

        aliases = entry.get("aliases")
        if isinstance(aliases, str):
            entry["aliases"] = [alias.strip() for alias in aliases.split(",") if alias.strip()]

        entry.setdefault("friendly_name", self._default_friendly_name(model_name))

        temperature_hint = entry.get("temperature_constraint")
        if isinstance(temperature_hint, str):
            entry["temperature_constraint"] = TemperatureConstraint.create(temperature_hint)
        elif temperature_hint is None:
            entry["temperature_constraint"] = TemperatureConstraint.create("range")

        if "max_tokens" in entry:
            raise ValueError(
                "`max_tokens` is no longer supported. Use `max_output_tokens` in your model configuration."
            )

        unknown_keys = set(entry.keys()) - CAPABILITY_FIELD_NAMES - self._extra_keys()
        if unknown_keys:
            raise ValueError("Unsupported fields in model configuration: " + ", ".join(sorted(unknown_keys)))

        capability, extras = self._finalise_entry(entry)
        capability.provider = self._provider_default()
        self._extras[capability.model_name] = extras or {}
        return capability

    def _default_friendly_name(self, model_name: str) -> str:
        return model_name

    def _extra_keys(self) -> set[str]:
        return set()

    def _provider_default(self) -> ProviderType:
        return ProviderType.OPENROUTER

    def _finalise_entry(self, entry: dict) -> tuple[ModelCapabilities, dict]:
        return ModelCapabilities(**{k: v for k, v in entry.items() if k in CAPABILITY_FIELD_NAMES}), {}

    def _build_maps(self, configs: Iterable[ModelCapabilities]) -> None:
        alias_map: dict[str, str] = {}
        model_map: dict[str, ModelCapabilities] = {}

        for config in configs:
            if not config:
                continue
            model_map[config.model_name] = config

            model_name_lower = config.model_name.lower()
            if model_name_lower not in alias_map:
                alias_map[model_name_lower] = config.model_name

            for alias in config.aliases:
                alias_lower = alias.lower()
                if alias_lower in alias_map and alias_map[alias_lower] != config.model_name:
                    raise ValueError(
                        f"Duplicate alias '{alias}' found for models '{alias_map[alias_lower]}' and '{config.model_name}'"
                    )
                alias_map[alias_lower] = config.model_name

        self.alias_map = alias_map
        self.model_map = model_map


class CapabilityModelRegistry(CustomModelRegistryBase):
    """Registry that returns :class:`ModelCapabilities` objects with alias support."""

    def __init__(
        self,
        *,
        env_var_name: str,
        default_filename: str,
        provider: ProviderType,
        friendly_prefix: str,
        config_path: str | None = None,
    ) -> None:
        self._provider = provider
        self._friendly_prefix = friendly_prefix
        super().__init__(
            env_var_name=env_var_name,
            default_filename=default_filename,
            config_path=config_path,
        )
        self.reload()

    def _provider_default(self) -> ProviderType:
        return self._provider

    def _default_friendly_name(self, model_name: str) -> str:
        return self._friendly_prefix.format(model=model_name)

    def _finalise_entry(self, entry: dict) -> tuple[ModelCapabilities, dict]:
        filtered = {k: v for k, v in entry.items() if k in CAPABILITY_FIELD_NAMES}
        filtered.setdefault("provider", self._provider_default())
        capability = ModelCapabilities(**filtered)
        return capability, {}

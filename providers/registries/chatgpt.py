"""Registry loader for the models of a signed-in ChatGPT plan."""

from __future__ import annotations

from typing import Any

from ..shared import ModelCapabilities, ProviderType
from ..shared.plan_names import PLAN_PREFIXES
from .base import CAPABILITY_FIELD_NAMES, CustomModelRegistryBase

PREFIX = PLAN_PREFIXES[ProviderType.CHATGPT]


class ChatGPTModelRegistry(CustomModelRegistryBase):
    """What Unison knows about plan models. The signed-in account decides which of them are offered."""

    def __init__(self, config_path: str | None = None) -> None:
        super().__init__(
            env_var_name="CHATGPT_MODELS_CONFIG_PATH",
            default_filename="chatgpt_models.json",
            config_path=config_path,
        )
        self._litellm_discovery = False  # the account's own list is the only source of new models
        self.reload()

    def _extra_keys(self) -> set[str]:
        return {"upstream_model", "preferred_aliases"}

    def _provider_default(self) -> ProviderType:
        return ProviderType.CHATGPT

    def _default_friendly_name(self, model_name: str) -> str:
        return f"ChatGPT plan ({model_name.removeprefix(PREFIX)})"

    def _finalise_entry(self, entry: dict[str, Any]) -> tuple[ModelCapabilities, dict[str, Any]]:
        name, upstream = entry["model_name"], entry.get("upstream_model")
        if not upstream or name != f"{PREFIX}{upstream}":
            raise ValueError(f"ChatGPT model '{name}' must be named '{PREFIX}' followed by its 'upstream_model'")
        if entry.get("aliases"):
            raise ValueError(f"ChatGPT model '{name}' must use 'preferred_aliases' instead of 'aliases'")
        fields = {key: value for key, value in entry.items() if key in CAPABILITY_FIELD_NAMES}
        extras = {"upstream_model": upstream, "preferred_aliases": list(entry.get("preferred_aliases") or [])}
        return ModelCapabilities(**{"provider": ProviderType.CHATGPT, **fields}), extras

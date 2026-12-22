"""Registry loader for the models of a person's Claude plan, reached through their own Claude Code program."""

from __future__ import annotations

import re
from typing import Any

from ..shared import ModelCapabilities, ProviderType
from ..shared.plan_names import PLAN_PREFIXES, only_by_name
from .base import CAPABILITY_FIELD_NAMES, CustomModelRegistryBase

PREFIX = PLAN_PREFIXES[ProviderType.CLAUDE_CLI]


class ClaudeCLIModelRegistry(CustomModelRegistryBase):
    """The models Unison offers. Claude Code picks the current version of each family itself."""

    def __init__(self, config_path: str | None = None) -> None:
        super().__init__(
            env_var_name="CLAUDE_CLI_MODELS_CONFIG_PATH",
            default_filename="claude_cli_models.json",
            config_path=config_path,
        )
        self._litellm_discovery = False
        self.reload()

    def _extra_keys(self) -> set[str]:
        return {"upstream_model", "preferred_aliases"}

    def _provider_default(self) -> ProviderType:
        return ProviderType.CLAUDE_CLI

    def _default_friendly_name(self, model_name: str) -> str:
        return f"Claude plan ({model_name.removeprefix(PREFIX)})"

    def _finalise_entry(self, entry: dict[str, Any]) -> tuple[ModelCapabilities, dict[str, Any]]:
        name, upstream = entry["model_name"], str(entry.get("upstream_model") or "")
        ordinary_names = list(entry.get("preferred_aliases") or [])
        if not re.fullmatch(r"[A-Za-z0-9][\w.\[\]-]*", upstream):  # it becomes a command-line argument
            raise ValueError(f"Claude plan model '{name}' needs an 'upstream_model' that Claude Code accepts")
        if name != f"{PREFIX}{upstream}":
            raise ValueError(f"Claude plan model '{name}' must be named '{PREFIX}' followed by its 'upstream_model'")
        if entry.get("aliases"):
            raise ValueError(f"Claude plan model '{name}' must use 'preferred_aliases' instead of 'aliases'")
        if ordinary_names and only_by_name(name):
            raise ValueError(f"'{name}' can be charged to paid credits, so it cannot have 'preferred_aliases'")
        fields = {key: value for key, value in entry.items() if key in CAPABILITY_FIELD_NAMES}
        extras = {"upstream_model": upstream, "preferred_aliases": ordinary_names}
        return ModelCapabilities(**{"provider": ProviderType.CLAUDE_CLI, **fields}), extras

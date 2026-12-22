"""Model names that belong to a person's own plan, and the setting that prefers those plans."""

from __future__ import annotations

from utils.env import get_env_bool

from .provider_type import ProviderType

PLAN_PREFIXES = {ProviderType.CHATGPT: "chatgpt/", ProviderType.CLAUDE_CLI: "claude-cli/"}

# Shown in response metadata. It names the account, because a plan request can also use paid credits.
CHARGED_TO = {ProviderType.CHATGPT: "ChatGPT account", ProviderType.CLAUDE_CLI: "Claude plan login"}
PAID_CREDITS = "paid usage credits of the Claude account"  # when Claude Code reports that a request used them


def reserved_provider(model_name: str) -> ProviderType | None:
    """The only provider that may serve ``model_name``, or ``None`` for a name that is not reserved."""

    name = model_name.strip().lower()
    return next((provider for provider, prefix in PLAN_PREFIXES.items() if name.startswith(prefix)), None)


def only_by_name(model_name: str) -> bool:
    """Whether a plan model may only be used when somebody names it: some plans charge Fable to paid credits."""

    return reserved_provider(model_name) is ProviderType.CLAUDE_CLI and "fable" in model_name.lower()


def prefer_subscriptions() -> bool:
    return get_env_bool("UNISON_PREFER_SUBSCRIPTIONS")

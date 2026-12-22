"""Enumeration describing which backend owns a given model."""

from enum import Enum

__all__ = ["ProviderType"]


class ProviderType(Enum):
    """Canonical identifiers for every supported provider backend."""

    GOOGLE = "google"
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    AZURE = "azure"
    XAI = "xai"
    OPENROUTER = "openrouter"
    CUSTOM = "custom"
    DIAL = "dial"
    # Signed-in plans, not API keys. Their model names always start with ``chatgpt/`` or ``claude-cli/``.
    CHATGPT = "chatgpt"
    CLAUDE_CLI = "claude_cli"

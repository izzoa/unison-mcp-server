"""Conversions shared by the providers that talk to OpenAI's Responses API."""

from __future__ import annotations

import base64
from collections.abc import Mapping
from typing import Any

from utils.image_utils import validate_image

__all__ = ["extract_usage", "image_part", "to_responses_content"]


def to_responses_content(content: Any, role: str) -> list[dict[str, Any]]:
    """Convert a chat-format message ``content`` into Responses API content.

    Chat-completions content is either a plain string or a list of parts
    (``{"type": "text", ...}`` / ``{"type": "image_url", ...}``). The Responses
    API uses ``input_text`` / ``output_text`` and ``input_image`` instead.
    """

    text_type = "output_text" if role == "assistant" else "input_text"
    if isinstance(content, str):
        return [{"type": text_type, "text": content}]

    parts: list[dict[str, Any]] = []
    if isinstance(content, list):
        for part in content:
            if not isinstance(part, dict):
                continue
            ptype = part.get("type")
            if ptype == "text":
                parts.append({"type": text_type, "text": part.get("text", "")})
            elif ptype == "image_url":
                image_url = part.get("image_url")
                url = image_url.get("url") if isinstance(image_url, dict) else image_url
                if url:
                    parts.append({"type": "input_image", "image_url": url})
            elif ptype in ("input_text", "output_text", "input_image"):
                parts.append(part)  # already in Responses format

    return parts or [{"type": text_type, "text": ""}]


def extract_usage(usage: Any) -> dict[str, int]:
    """Token counts from a ``usage`` value of either OpenAI API, as an SDK object or as parsed JSON."""

    if not usage:
        return {}

    def has(name: str) -> bool:
        return name in usage if isinstance(usage, Mapping) else hasattr(usage, name)

    def count(name: str) -> int:
        return (usage.get(name) if isinstance(usage, Mapping) else getattr(usage, name, 0)) or 0

    # Distinguish shapes by which field EXISTS: chat-completions has prompt_tokens/completion_tokens; the Responses
    # API has input_tokens/output_tokens. Checking existence (not value) keeps the chat-completions None->0 semantics.
    if has("prompt_tokens"):
        return {
            "input_tokens": count("prompt_tokens"),
            "output_tokens": count("completion_tokens"),
            "total_tokens": count("total_tokens"),
        }
    input_tokens, output_tokens = count("input_tokens"), count("output_tokens")
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": count("total_tokens") or (input_tokens + output_tokens),
    }


def image_part(image_path: str) -> dict[str, Any]:
    """A chat-format ``image_url`` part for a file path or data URL. Raises ``ValueError`` for an unusable image."""

    if image_path.startswith("data:"):
        validate_image(image_path)
        return {"type": "image_url", "image_url": {"url": image_path}}
    image_bytes, mime_type = validate_image(image_path)
    image_data = base64.b64encode(image_bytes).decode()
    return {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{image_data}"}}

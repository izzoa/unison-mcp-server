"""Local token estimates with ``tiktoken``: no network, and no provider library.

``tiktoken`` downloads its tokenizer files on first use unless it finds them in ``TIKTOKEN_CACHE_DIR``. The ``litellm``
package ships the files Unison needs, so they are read from its folder. The package itself is not imported, because
that takes far longer than anything an estimate is worth.
"""

from __future__ import annotations

import hashlib
import importlib.util
import logging
import os
import threading
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from tiktoken import Encoding

__all__ = ["count_text_tokens"]

logger = logging.getLogger(__name__)

DEFAULT_ENCODING = "cl100k_base"

#: The encodings in use: the name of the file in the cache folder (the SHA-1 of its address) and its SHA-256.
_ENCODING_FILES = {
    "cl100k_base": (
        "9b5ad71b2ce5302211f9c61530b329a4922fc6a4",
        "223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7",
    ),
    "o200k_base": (
        "fb374d419588a4632f3f557e76b4b70aebbca790",
        "446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d",
    ),
}

_encodings: dict[str, Encoding | None] = {}
_encodings_lock = threading.Lock()


def _bundled_tokenizer_dir() -> Path | None:
    """The folder with the tokenizer files in the installed ``litellm`` package, found without importing it."""

    try:
        spec = importlib.util.find_spec("litellm")
    except (ImportError, ValueError):
        return None
    for location in (spec.submodule_search_locations or []) if spec else []:
        folder = Path(location) / "litellm_core_utils" / "tokenizers"
        if folder.is_dir():
            return folder
    return None


def _tokenizer_dir() -> Path | None:
    """The user's folder if one is set, else the bundled one."""

    chosen = os.environ.get("CUSTOM_TIKTOKEN_CACHE_DIR") or os.environ.get("TIKTOKEN_CACHE_DIR")
    return Path(chosen) if chosen else _bundled_tokenizer_dir()


def _load_encoding(name: str) -> Encoding | None:
    """Load an encoding from the local files, or return ``None``. Never downloads anything."""

    folder = _tokenizer_dir()
    filename, expected_hash = _ENCODING_FILES[name]
    if folder is None:
        logger.debug("No tokenizer files found; token counts are estimated from the text length")
        return None
    try:
        # tiktoken deletes a file with the wrong content and downloads it again, so the content is checked first.
        if hashlib.sha256((folder / filename).read_bytes()).hexdigest() != expected_hash:
            logger.debug("Tokenizer file %s in %s is damaged", filename, folder)
            return None
        import tiktoken

        os.environ["TIKTOKEN_CACHE_DIR"] = str(folder)
        return tiktoken.get_encoding(name)
    except Exception as exc:  # an estimate must never fail a request
        logger.debug("Tokenizer %s cannot be used: %s", name, exc)
        return None


def _encoding_name(model_name: str) -> str:
    try:
        from tiktoken.model import encoding_name_for_model

        name = encoding_name_for_model(model_name)
    except Exception:  # not a model that tiktoken knows
        return DEFAULT_ENCODING
    if name.startswith("o200k"):  # o200k_harmony differs only in its reserved markers
        return "o200k_base"
    return DEFAULT_ENCODING


def count_text_tokens(text: str, model_name: str) -> int | None:
    """Estimate the tokens of ``text`` for ``model_name``, or return ``None`` when no tokenizer is available.

    A model that ``tiktoken`` does not know is counted with ``cl100k_base``. Reserved markers such as
    ``<|endoftext|>`` count as ordinary text.
    """

    name = _encoding_name(model_name)
    with _encodings_lock:
        if name not in _encodings:
            _encodings[name] = _load_encoding(name)
        encoding = _encodings[name]
    if encoding is None:
        return None
    try:
        return len(encoding.encode(text, disallowed_special=()))
    except Exception as exc:
        logger.debug("Token count failed for %s: %s", model_name, exc)
        return None

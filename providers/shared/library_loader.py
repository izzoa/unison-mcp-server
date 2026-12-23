"""Loading of provider client libraries on first use.

The client libraries (``openai``, ``anthropic``, ``google.genai``) take seconds to import on a busy computer, and an MCP
client gives up on a server that does not answer within about 30 seconds. No provider module therefore imports its
library at the top: it calls :func:`load_library` where the client is built. ``tests/test_server_startup.py`` fails when
a library is loaded before the first request again.
"""

from __future__ import annotations

import importlib
import importlib.util
import logging
import sys
import threading
import time
from types import ModuleType

__all__ = ["ProviderLibraryError", "library_installed", "load_library", "loaded_class"]

logger = logging.getLogger(__name__)

#: The name to install, where it differs from the name to import.
_PACKAGE_NAMES = {"google.genai": "google-genai"}

_reported: set[str] = set()
_reported_lock = threading.Lock()


class ProviderLibraryError(RuntimeError):
    """A provider's client library cannot be loaded.

    This is a fault of the installation, not of the provider: it is never retried, and it does not count against the
    provider's circuit breaker.
    """

    def __init__(self, module: str, provider: str, reason: str) -> None:
        package = _PACKAGE_NAMES.get(module, module)
        super().__init__(
            f"{provider} cannot be used because its library '{package}' could not be loaded: {reason}. "
            f"To repair the installation, run the setup script again (./run-server.sh or run-server.ps1) "
            f"or reinstall the package '{package}', then restart the server."
        )
        self.module = module
        self.provider = provider


def load_library(module: str, provider: str) -> ModuleType:
    """Return ``module``, importing it if this is its first use.

    Python lets a second thread wait until the first one has finished the import, so there is no lock here, and different
    libraries can load at the same time. A failure is not remembered: the next request tries again and reports what it
    sees.

    Raises:
        ProviderLibraryError: If the library is missing or fails while it loads.
    """

    first_use = module not in sys.modules
    started = time.monotonic()
    try:
        library = importlib.import_module(module)
    except Exception as exc:  # a broken package can raise anything while it loads
        raise ProviderLibraryError(module, provider, f"{type(exc).__name__}: {exc}") from exc

    if first_use:
        with _reported_lock:
            first_use = module not in _reported
            _reported.add(module)
        if first_use:
            logger.info("Loaded library %s for %s in %.1fs", module, provider, time.monotonic() - started)
    return library


def library_installed(module: str) -> bool:
    """Whether ``module`` can be found, without loading it."""

    if module in sys.modules:
        return sys.modules[module] is not None
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def loaded_class(module: str, name: str) -> type | None:
    """The class ``name`` of ``module`` if the library is already loaded, else ``None``.

    For recognising a library's own errors: if the library is not loaded, an error cannot come from it.
    """

    candidate = getattr(sys.modules.get(module), name, None)
    return candidate if isinstance(candidate, type) else None

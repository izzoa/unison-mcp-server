"""Private, atomic storage for plan sign-ins, in ``~/.unison/auth`` (or ``UNISON_AUTH_DIR``).

==========================  ===============================================================
``host.json``               random identifier of this machine, created once
``chatgpt.json``            registration, verified identity, tokens, granted scopes, expiry
``chatgpt_models.json``     last model list the account reported, and when
``claude_cli.json``         accepted warning version and date; never a credential
==========================  ===============================================================

Every message of :class:`AuthStoreError` is safe to show: it names files and commands, never contents.
"""

from __future__ import annotations

import json
import logging
import os
import re
import secrets
import shlex
import stat
import sys
import time
import uuid
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from filelock import FileLock, Timeout

import utils.env  # noqa: F401  # loads .env, which may set UNISON_AUTH_DIR

logger = logging.getLogger(__name__)

AUTH_DIR_ENV = "UNISON_AUTH_DIR"
PLAN_SCOPE = "chatgpt.tokens.use.direct"

HOST_FILE = "host.json"
CHATGPT_FILE = "chatgpt.json"
CHATGPT_MODELS_FILE = "chatgpt_models.json"
CHATGPT_LOCK_FILE = "chatgpt.lock"
CLAUDE_FILE = "claude_cli.json"

_PRIVATE_FILES = os.name == "posix"  # elsewhere the profile folder's own permissions apply


class AuthStoreError(Exception):
    """The saved sign-in cannot be used as it is. The message says what to do."""


class DamagedRecordError(AuthStoreError):
    """A saved file is not what Unison wrote. Signing in again replaces it."""


class LockTimeoutError(AuthStoreError):
    """Another Unison process kept the sign-in locked for too long."""


def auth_command(arguments: str) -> str:
    """The exact ``auth`` command for this installation, for use in messages."""

    if Path(sys.argv[0] if sys.argv else "").name == "server.py":
        server = Path(__file__).resolve().parents[2] / "server.py"
        words = [sys.executable, str(server)]
        shown = " ".join(f'"{w}"' if " " in w else w for w in words) if os.name == "nt" else shlex.join(words)
        return f"{shown} auth {arguments}"
    program = "unison-mcp-server"
    if any(re.fullmatch(r"(archive|builds|environments)-v\d+", part) for part in Path(sys.prefix).parts):
        # uvx runs from uv's cache and installs no command that the user's shell could find.
        program = f"uvx --from git+https://github.com/izzoa/{program}.git {program}"
    return f"{program} auth {arguments}"


# ----------------------------------------------------------------------
# Files
# ----------------------------------------------------------------------
def _home_auth_dir() -> Path:
    return Path.home() / ".unison" / "auth"


def auth_dir() -> Path:
    # Read directly, not through get_env: this must not fall back to the real folder when .env overrides are forced.
    configured = os.environ.get(AUTH_DIR_ENV, "").strip()
    if not configured:
        return _home_auth_dir()
    path = Path(configured).expanduser()
    if not path.is_absolute():
        raise AuthStoreError(f"{AUTH_DIR_ENV} must be a full path, not '{configured}'.")
    return path


def _require_private(path: Path, info: os.stat_result, mode: str) -> None:
    if not _PRIVATE_FILES:
        return
    if info.st_uid != os.getuid():
        raise AuthStoreError(f"{path} belongs to another user, so Unison will not use it.")
    if stat.S_IMODE(info.st_mode) & 0o077:
        raise AuthStoreError(
            f"Other users can open {path}, so Unison will not use it. Fix it with: chmod {mode} {shlex.quote(str(path))}"
        )


def is_auth_path(path: Path) -> bool:
    """Whether a resolved path is in a sign-in folder. No tool may read those: the tokens would reach a model."""

    folders = []
    for find in (_home_auth_dir, auth_dir):
        try:
            folders.append(find())
        except (AuthStoreError, RuntimeError):
            pass  # an unusable setting or no home folder, so nothing is stored there
    # Letter case is ignored: on macOS and Windows another spelling opens the same file.
    parts = [part.casefold() for part in path.parts]
    for folder in folders:
        own = [part.casefold() for part in folder.resolve().parts]
        if parts[: len(own)] == own:
            return True
    return False


def _ensure_dir() -> Path:
    directory = auth_dir()
    try:
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        _require_private(directory, directory.stat(), "700")
    except OSError as exc:
        raise AuthStoreError(f"Unison cannot use the folder {directory} ({exc.strerror}).") from None
    return directory


def _read(name: str) -> dict[str, Any] | None:
    """The saved object, or ``None`` when there is none."""

    path = auth_dir() / name
    try:
        _require_private(path.parent, path.parent.stat(), "700")
        with open(path, encoding="utf-8") as handle:
            # Checked on the open file, so it cannot be swapped between the check and the read.
            _require_private(path, os.fstat(handle.fileno()), "600")
            text = handle.read()
    except FileNotFoundError:
        return None
    except UnicodeDecodeError:
        raise DamagedRecordError(f"{path} is damaged.") from None
    except OSError as exc:
        raise AuthStoreError(f"Unison cannot read {path} ({exc.strerror}).") from None
    try:
        data = json.loads(text)
    except ValueError:  # its message quotes the file
        data = None
    if not isinstance(data, dict):
        raise DamagedRecordError(f"{path} is damaged.")
    return data


def _write(name: str, data: Mapping[str, Any]) -> None:
    """Replace a file as a unit: an interruption leaves the old version, never part of the new one."""

    directory = _ensure_dir()
    path = directory / name
    temporary = directory / f".{name}.{secrets.token_hex(8)}.tmp"
    try:
        try:
            descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                json.dump(data, handle, indent=1)
                handle.flush()
                os.fsync(handle.fileno())
            _replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
    except OSError as exc:
        raise AuthStoreError(f"Unison cannot write {path} ({exc.strerror}).") from None
    if _PRIVATE_FILES:
        _sync_folder(directory)


def _sync_folder(directory: Path) -> None:
    """Make a rename survive a power cut. The new file is already in place, so a failure here is not an error."""

    try:
        folder = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(folder)
        finally:
            os.close(folder)
    except OSError as exc:  # some network folders do not support this
        logger.debug("Could not sync the folder %s (%s)", directory, exc.strerror)


def _replace(source: Path, target: Path) -> None:
    for attempt in range(5):
        try:
            os.replace(source, target)
            return
        except PermissionError:  # Windows: another process has the file open for a moment
            if os.name != "nt" or attempt == 4:
                raise
            time.sleep(0.05)


def _delete(name: str) -> None:
    path = auth_dir() / name
    try:
        path.unlink(missing_ok=True)
    except OSError as exc:
        raise AuthStoreError(f"Unison cannot delete {path} ({exc.strerror}).") from None


def file_signature(name: str) -> tuple[int, int, int, int] | None:
    """Changes whenever the file is replaced or its permissions change. ``None`` when there is no file."""

    try:
        info = (auth_dir() / name).stat()
    except OSError:
        return None
    return (info.st_mtime_ns, info.st_size, info.st_ino, info.st_mode)


# ----------------------------------------------------------------------
# This machine
# ----------------------------------------------------------------------
def host_id() -> str:
    """The identifier OpenAI asks each machine to keep. It is random and says nothing about the machine."""

    try:
        saved = (_read(HOST_FILE) or {}).get("host_id")
    except DamagedRecordError:
        saved = None
    if isinstance(saved, str) and saved.startswith("urn:uuid:"):
        return saved
    created = f"urn:uuid:{uuid.uuid4()}"
    _write(HOST_FILE, {"host_id": created})
    return created


# ----------------------------------------------------------------------
# ChatGPT
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class ChatGPTAccount:
    """One registration of Unison with one ChatGPT account. Tokens never appear in its ``repr``."""

    client_id: str
    subject: str = field(repr=False)
    email: str = field(repr=False)
    scopes: tuple[str, ...] = ()
    access_token: str = field(default="", repr=False)
    refresh_token: str = field(default="", repr=False)
    expires_at: float = 0.0
    signed_in: bool = True  # False after a sign-out, which keeps the registration

    @property
    def state(self) -> str:
        """``ready``, ``plan_off``, ``ended`` (OpenAI ended the session) or ``signed_out``."""

        if not self.signed_in:
            return "signed_out"
        if PLAN_SCOPE not in self.scopes:
            return "plan_off"
        if self.refresh_token or (self.access_token and self.expires_at > time.time()):
            return "ready"
        return "ended"

    def without_session(self) -> ChatGPTAccount:
        """After OpenAI ended the session: the tokens are useless, the registration is not."""

        return replace(self, access_token="", refresh_token="", expires_at=0.0)

    def signed_out(self) -> ChatGPTAccount:
        return replace(self.without_session(), signed_in=False)


def load_chatgpt() -> ChatGPTAccount | None:
    data = _read(CHATGPT_FILE)
    if data is None:
        return None
    texts = {k: data.get(k, "") for k in ("client_id", "subject", "email", "access_token", "refresh_token")}
    scopes, expires_at, signed_in = data.get("scopes", []), data.get("expires_at", 0), data.get("signed_in")
    if (
        not all(isinstance(value, str) for value in texts.values())
        or not texts["client_id"]
        or not texts["subject"]
        or not isinstance(scopes, list)
        or not all(isinstance(scope, str) for scope in scopes)
        or isinstance(expires_at, bool)
        or not isinstance(expires_at, (int, float))
        or not isinstance(signed_in, bool)
    ):
        raise DamagedRecordError(f"{auth_dir() / CHATGPT_FILE} is damaged.")
    return ChatGPTAccount(scopes=tuple(scopes), expires_at=float(expires_at), signed_in=signed_in, **texts)


def save_chatgpt(account: ChatGPTAccount) -> None:
    """Call while holding :func:`chatgpt_lock`."""

    _write(
        CHATGPT_FILE,
        {
            "client_id": account.client_id,
            "subject": account.subject,
            "email": account.email,
            "scopes": list(account.scopes),
            "access_token": account.access_token,
            "refresh_token": account.refresh_token,
            "expires_at": account.expires_at,
            "signed_in": account.signed_in,
        },
    )
    _delete_abandoned_copies()


def forget_chatgpt() -> None:
    """Remove the registration and its model list. The machine identifier stays. Call while holding the lock."""

    _delete(CHATGPT_FILE)
    forget_chatgpt_models()
    _delete_abandoned_copies()


def forget_chatgpt_models() -> None:
    _delete(CHATGPT_MODELS_FILE)


def _delete_abandoned_copies() -> None:
    """A process killed while saving leaves a temporary file with tokens. Only the lock holder writes these."""

    for leftover in auth_dir().glob(f".{CHATGPT_FILE}.*.tmp"):
        try:
            leftover.unlink(missing_ok=True)
        except OSError as exc:
            logger.warning("Could not delete the temporary file %s (%s)", leftover, exc.strerror)


@contextmanager
def chatgpt_lock(timeout: float) -> Iterator[None]:
    """One process and thread at a time may change the ChatGPT record. Blocks, so keep it off the event loop."""

    lock = FileLock(str(_ensure_dir() / CHATGPT_LOCK_FILE), timeout=timeout, mode=0o600)
    try:
        lock.acquire()
    except Timeout:
        raise LockTimeoutError("Another Unison process is busy with the ChatGPT sign-in. Try again shortly.") from None
    except OSError as exc:
        raise AuthStoreError(f"Unison cannot lock the ChatGPT sign-in ({exc.strerror}).") from None
    try:
        yield
    finally:
        lock.release()


@dataclass(frozen=True)
class ModelList:
    """The models OpenAI last reported for one registration."""

    client_id: str
    fetched_at: float
    models: tuple[dict[str, Any], ...]


def load_chatgpt_models(client_id: str) -> ModelList | None:
    """The saved list, or ``None`` when there is none for this registration. It holds no secrets."""

    try:
        data = _read(CHATGPT_MODELS_FILE)
    except DamagedRecordError as exc:
        logger.warning("%s It is ignored until the next sign-in.", exc)
        return None
    if data is None or data.get("client_id") != client_id:
        return None
    models, fetched_at = data.get("models"), data.get("fetched_at")
    if not isinstance(models, list) or isinstance(fetched_at, bool) or not isinstance(fetched_at, (int, float)):
        return None
    return ModelList(client_id, float(fetched_at), tuple(m for m in models if _is_model(m)))


def _is_model(entry: Any) -> bool:
    """Whether an entry has the fields the provider relies on. Another version may have written the file."""

    if not isinstance(entry, dict):
        return False
    slug, window, levels = entry.get("slug"), entry.get("context_window"), entry.get("reasoning_levels")
    return (
        isinstance(slug, str)
        and bool(slug)
        and isinstance(window, int)
        and isinstance(levels, list)
        and all(isinstance(level, str) for level in levels)
    )


def save_chatgpt_models(listing: ModelList) -> None:
    _write(
        CHATGPT_MODELS_FILE,
        {"client_id": listing.client_id, "fetched_at": listing.fetched_at, "models": list(listing.models)},
    )


# ----------------------------------------------------------------------
# Claude
# ----------------------------------------------------------------------
def load_claude_acceptance() -> int | None:
    """The version of the Claude warning the user accepted, or ``None``."""

    data = _read(CLAUDE_FILE)
    version = (data or {}).get("warning_version")
    return version if isinstance(version, int) and not isinstance(version, bool) else None


def save_claude_acceptance(warning_version: int) -> None:
    accepted_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    _write(CLAUDE_FILE, {"warning_version": warning_version, "accepted_at": accepted_at})


def remove_claude_acceptance() -> None:
    _delete(CLAUDE_FILE)

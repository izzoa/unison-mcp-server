"""Claude models paid by the user's own Claude plan, through their own installed and signed-in Claude Code program.

Unison never signs in to Claude and never reads, stores or forwards a Claude token. For each request it starts the
unmodified program without tools, asks it which login is active, and sends the prompt only when that is a plan login.

Behaviour checked with Claude Code 2.1.354 and 2.1.355. It is off until the user accepts the warning in
``utils/subscription_auth/claude.py``.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import re
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager, suppress
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import anyio

from utils.env import get_env
from utils.image_utils import validate_image
from utils.logging_setup import redact_text
from utils.subscription_auth import claude, store

from .base import ModelProvider
from .registries.claude_cli import PREFIX, ClaudeCLIModelRegistry
from .shared import BatchRequest, ModelCapabilities, ModelResponse, ProviderType
from .shared.plan_names import only_by_name, prefer_subscriptions

if TYPE_CHECKING:
    from tools.models import ToolModelCategory

logger = logging.getLogger(__name__)

MINIMUM_VERSION = (2, 1, 354)
MAX_INPUT_BYTES = 10_000_000  # Claude Code's own limit for standard input
_DEFAULT_TIMEOUT = 600.0
_DEFAULT_PROCESSES = 2
_LOGIN_CHECK_TIMEOUT = 60.0
_EXIT_WAIT = 3.0  # for a program that has given its answer
_STOP_WAIT = 2.0  # between asking a program to stop and killing it
_FINAL_WAIT = 1.0  # the same at the end of the server
_LINE_LIMIT = 64 * 1024 * 1024

# Everything else stays behind. Unison's own environment can hold API keys, another server address (which the login
# check cannot see) and, when Claude Code started Unison, that session's identity and settings.
_PASSED_ON = frozenset(
    {
        *("HOME", "USER", "LOGNAME", "PATH", "SHELL", "TMPDIR", "TEMP", "TMP", "TZ", "LANG", "LANGUAGE"),
        *("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY"),
        *("SSL_CERT_FILE", "SSL_CERT_DIR", "NODE_EXTRA_CA_CERTS"),
        "CLAUDE_CONFIG_DIR",  # where the user's own Claude Code keeps its sign-in
        *("USERPROFILE", "USERNAME", "HOMEDRIVE", "HOMEPATH", "APPDATA", "LOCALAPPDATA", "PROGRAMDATA"),
        *("PROGRAMFILES", "SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "COMSPEC", "PATHEXT", "CLAUDE_CODE_GIT_BASH_PATH"),
    }
)

_EFFORTS = {"minimal": "low", "low": "low", "medium": "medium", "high": "high", "max": "max"}
_IMAGE_TYPES = frozenset({"image/jpeg", "image/png", "image/gif", "image/webp"})
_SIGN_IN = "Sign in with Claude Code's own command: claude auth login"

BATCH_REFUSAL = "Claude plan models cannot run as a batch. Leave out execution_mode, or use a model with an API key."


class ClaudeCLIError(RuntimeError):
    """A request through Claude Code failed. ``str()`` is safe to show and says what to do."""

    def __init__(self, message: str, *, service_fault: bool = False) -> None:
        super().__init__(message)
        self.service_fault = service_fault  # counts towards treating the provider as down


@dataclass(frozen=True)
class Answer:
    text: str
    model: str
    usage: dict[str, int]
    stop_reason: str
    paid_credits: bool


# ----------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------
def _setting(name: str, default: float) -> float:
    raw = get_env(name)
    try:
        value = float(raw) if raw else default
    except ValueError:
        value = 0.0
    if 0 < value < float("inf"):
        return value
    logger.warning("%s must be a number above zero, so %g is used", name, default)
    return default


# ----------------------------------------------------------------------
# Processes: each one leads its own group, so that stopping it reaches everything it started
# ----------------------------------------------------------------------
_running: set[int] = set()
_folders: set[Path] = set()  # private folders of the running programs
_starting = threading.Lock()  # only guards the counter, never held while waiting
_active = 0
_has_turn: ContextVar[bool] = ContextVar("claude_cli_has_turn", default=False)


@asynccontextmanager
async def turn() -> AsyncIterator[None]:
    """Wait until fewer than the allowed number of programs run. Works across threads and event loops.

    A caller with its own time limit takes its turn before that time starts; the request inside then does not wait again.
    """

    global _active
    if _has_turn.get():
        yield
        return
    limit = max(1, int(_setting("CLAUDE_CLI_MAX_PROCESSES", _DEFAULT_PROCESSES)))
    while True:
        with _starting:
            if _active < limit:
                _active += 1
                break
        await asyncio.sleep(0.05)
    held = _has_turn.set(True)
    try:
        yield
    finally:
        with _starting:
            _active -= 1
        _has_turn.reset(held)


def _signal_group(pid: int, signum: int) -> None:
    with suppress(OSError):  # it has ended already
        os.killpg(pid, signum)


def _kill_group(pid: int) -> None:
    if os.name == "posix":
        _signal_group(pid, signal.SIGKILL)
    else:  # call only while the program runs: a finished one's number may belong to another program
        with suppress(OSError, subprocess.SubprocessError):
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], capture_output=True, timeout=10, check=False)


def _group_exists(pid: int) -> bool:
    try:
        os.killpg(pid, 0)
    except OSError:
        return False
    return True


def stop_all() -> None:
    """Stop every program that is still running and remove its folder. For the end of the server.

    The programs get a moment to finish for the reason given in ``_stop``. The folders go first, because the host may
    kill the server during that moment.
    """

    if os.name == "posix" and _running:
        for pid in list(_running):
            _signal_group(pid, signal.SIGTERM)
        _remove_folders()
        end = time.monotonic() + _FINAL_WAIT
        while time.monotonic() < end and any(_group_exists(pid) for pid in list(_running)):
            time.sleep(0.02)
    for pid in list(_running):
        _kill_group(pid)
        _running.discard(pid)
    _remove_folders()


def _remove_folders() -> None:
    for folder in list(_folders):
        shutil.rmtree(folder, ignore_errors=True)


def _stop_all_on_termination() -> None:
    """A host may end the server with SIGTERM, which skips every ``finally``. Only possible in the main thread."""

    if os.name != "posix" or threading.current_thread() is not threading.main_thread():
        return
    if signal.getsignal(signal.SIGTERM) is not signal.SIG_DFL:
        return

    def stop(signum: int, _frame: Any) -> None:
        stop_all()
        signal.signal(signum, signal.SIG_DFL)
        os.kill(os.getpid(), signum)

    signal.signal(signal.SIGTERM, stop)


async def _stop(process: asyncio.subprocess.Process) -> None:
    """Ask the program to stop, then kill its group. Runs to its end even if the caller is cancelled again and again.

    The short wait matters: Claude Code may be renewing the user's sign-in, and killing it while it saves the new one
    would sign the user out. The MCP library repeats a cancellation until the request has ended, and only its own kind
    of shield stops that, which does not reach into the tasks of ``asyncio.gather``. So this uses both kinds.
    """

    ending = asyncio.ensure_future(_end(process))
    cancelled: asyncio.CancelledError | None = None
    with anyio.CancelScope(shield=True):
        while not ending.done():
            try:
                await asyncio.shield(ending)
            except asyncio.CancelledError as exc:
                cancelled = exc
    ending.result()
    if cancelled is not None:
        raise cancelled


async def _end(process: asyncio.subprocess.Process) -> None:
    try:
        if process.returncode is None:
            if os.name == "posix":
                _signal_group(process.pid, signal.SIGTERM)
            with anyio.move_on_after(_STOP_WAIT):
                await process.wait()
    finally:
        if os.name == "posix" or process.returncode is None:
            _kill_group(process.pid)
        _running.discard(process.pid)
    if process.returncode is None:
        with anyio.move_on_after(_STOP_WAIT):
            await process.wait()


def _environment(folder: Path, program: str) -> dict[str, str]:
    passed = {k: v for k, v in os.environ.items() if k.upper() in _PASSED_ON or k.upper().startswith("LC_")}
    return {
        **passed,
        # A desktop app's PATH may lack the folder of ``claude``, which also holds ``node`` when npm installed it
        "PATH": os.pathsep.join(filter(None, [os.environ.get("PATH"), os.path.dirname(program)])),
        "ANTHROPIC_CONFIG_DIR": str(folder / "profiles"),  # empty, so no organization profile is picked up
        "DISABLE_COMPACT": "1",  # never answer a summary of the prompt instead of the prompt
    }


def _command(program: str, folder: Path, model: str, effort: str | None) -> list[str]:
    return [
        *(program, "-p", "--safe-mode", "--tools", "", "--setting-sources", "", "--strict-mcp-config"),
        *("--disable-slash-commands", "--no-session-persistence"),
        *("--system-prompt-file", str(folder / "system.txt")),
        *("--input-format", "stream-json", "--output-format", "stream-json", "--verbose"),
        *("--model", model),
        *(("--effort", effort) if effort else ()),
    ]


@asynccontextmanager
async def _conversation(model: str, effort: str | None, system_prompt: str) -> AsyncIterator[_Conversation]:
    """Start Claude Code in a private, temporary folder, and leave neither the program nor the folder behind."""

    program = claude.find_program()
    if program is None:
        raise ClaudeCLIError(claude.plan_problem() or "Claude Code was not found on this computer.")
    folder = Path(tempfile.mkdtemp(prefix="unison-claude-"))  # readable by this user only
    _folders.add(folder)
    process: asyncio.subprocess.Process | None = None
    try:
        (folder / "profiles").mkdir(mode=0o700)
        (folder / "system.txt").write_text(system_prompt, encoding="utf-8")
        _stop_all_on_termination()
        with open(folder / "errors.txt", "wb") as errors:
            try:
                process = await asyncio.create_subprocess_exec(
                    *_command(program, folder, model, effort),
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=errors,
                    cwd=folder,
                    env=_environment(folder, program),
                    limit=_LINE_LIMIT,
                    start_new_session=os.name == "posix",
                )
            except OSError as exc:
                raise ClaudeCLIError(f"Claude Code could not be started ({exc.strerror}).") from None
        _running.add(process.pid)
        yield _Conversation(process, folder / "errors.txt")
    finally:
        try:
            if process is not None:
                await _stop(process)
        finally:
            shutil.rmtree(folder, ignore_errors=True)
            _folders.discard(folder)


# ----------------------------------------------------------------------
# What the program says
# ----------------------------------------------------------------------
def _shown(value: Any, limit: int = 500) -> str:
    return redact_text(" ".join(str(value or "").split()))[:limit]


def login_problem(reply: Mapping[str, Any]) -> str | None:
    """Why the program's answer to ``initialize`` is not a plan login, or ``None``.

    Only the exact answer recorded for a plan login passes. A new kind of login, or a new way to describe one, stops
    the feature instead of charging an account the user did not expect.
    """

    account = reply.get("account")
    version = re.match(r"(\d+)\.(\d+)\.(\d+)", str(reply.get("claude_code_version") or ""))
    if not isinstance(account, dict) or version is None:
        return "Claude Code did not say which login it uses, so nothing was sent."
    if tuple(map(int, version.groups())) < MINIMUM_VERSION:
        wanted = ".".join(map(str, MINIMUM_VERSION))
        return f"Claude Code {version.group()} is too old for this. Update it to {wanted} or later: claude update"
    service, key, token = account.get("apiProvider"), account.get("apiKeySource"), account.get("tokenSource")
    if service != "firstParty":
        reported = f"the service '{_shown(service, 60)}'" if service else "no service"
    elif key:
        reported = f"an API key ({_shown(key, 60)})"
    elif token == "none":
        return f"Claude Code is not signed in. {_SIGN_IN}"
    elif token:
        reported = f"the login '{_shown(token, 60)}'"
    elif not (isinstance(account.get("subscriptionType"), str) and account["subscriptionType"].strip()):
        reported = "a login without a plan"
    else:
        return None
    return f"Claude Code would not use your Claude plan: it reported {reported}. Nothing was sent. {_SIGN_IN}"


@dataclass
class _Conversation:
    """One running program: a question about its login, then one prompt and its answer."""

    process: asyncio.subprocess.Process
    errors: Path
    _earlier: str = ""  # parts of a long answer that the program was told to continue
    _message_id: object = None
    _texts: list[str] = field(default_factory=list)  # of the current message
    _model: str = ""
    _started: bool = False
    _paid_credits: bool = False
    _limited: bool = False
    _fault: str = ""

    async def check_login(self) -> Mapping[str, Any]:
        """Ask which login is active. Makes no model request. Raises unless it is a plan login."""

        await self._send({"type": "control_request", "request_id": "login", "request": {"subtype": "initialize"}})
        try:
            with anyio.fail_after(_LOGIN_CHECK_TIMEOUT):
                while True:
                    event = await self._next_event()
                    reply = event.get("response")
                    if event.get("type") == "control_response" and isinstance(reply, dict):
                        break
        except TimeoutError:
            raise ClaudeCLIError("Claude Code did not say which login it uses, so nothing was sent.") from None
        body = reply.get("response") if reply.get("subtype") == "success" else None
        body = body if isinstance(body, dict) else {}
        problem = login_problem(body)
        if problem:
            raise ClaudeCLIError(problem)
        account: Mapping[str, Any] = body["account"]
        return account

    async def ask(self, message: bytes) -> Answer:
        await self._write(message)
        stdin = self.process.stdin
        if stdin is not None:
            stdin.close()  # one prompt, then the program ends by itself
        while True:
            event = await self._next_event()
            if event.get("type") == "result":
                break
            self._follow(event)
        answer = self._answer(event)
        with anyio.move_on_after(_EXIT_WAIT):
            await self.process.wait()
        return answer

    async def _send(self, event: Mapping[str, Any]) -> None:
        await self._write(json.dumps(event).encode() + b"\n")

    async def _write(self, data: bytes) -> None:
        stdin = self.process.stdin
        if stdin is None:
            return
        with suppress(BrokenPipeError, ConnectionResetError):  # it has ended; its output says why
            stdin.write(data)
            await stdin.drain()

    async def _next_event(self) -> dict[str, Any]:
        stdout = self.process.stdout
        while True:
            try:
                line = await stdout.readline() if stdout is not None else b""
            except ValueError:
                raise ClaudeCLIError("Claude Code's output was too long to read.") from None
            if not line:
                excerpt = self._error_excerpt()
                raise ClaudeCLIError(
                    "Claude Code ended without a complete answer." + (f" Its message: {excerpt}" if excerpt else "")
                )
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except ValueError:
                event = None
            if not isinstance(event, dict):
                raise ClaudeCLIError("Part of Claude Code's output was not readable, so its answer was not used.")
            return event

    def _error_excerpt(self) -> str:
        try:
            with open(self.errors, "rb") as handle:
                handle.seek(max(0, os.fstat(handle.fileno()).st_size - 4000))
                lines = handle.read().decode(errors="replace").splitlines()
        except OSError:
            return ""
        # The reason comes last, followed only by the places in the code that led to it
        return _shown("\n".join(line for line in lines if not line.lstrip().startswith("at ")), 4000)[-300:]

    def _follow(self, event: dict[str, Any]) -> None:
        kind = event.get("type")
        if kind == "system" and event.get("subtype") == "init":
            self._check_start(event)
        elif kind == "assistant":
            self._collect(event)
        elif kind == "user":  # the program tells the model to go on, after an answer that reached its length limit
            self._earlier += "".join(self._texts)
            self._texts = []
        elif kind == "rate_limit_event":
            info = event.get("rate_limit_info")
            if isinstance(info, dict):
                self._paid_credits = self._paid_credits or info.get("isUsingOverage") is True
                self._limited = info.get("status") == "rejected" and info.get("isUsingOverage") is not True
        elif kind == "control_request":
            raise ClaudeCLIError("Claude Code asked for a permission or a tool, so the request was stopped.")

    def _check_start(self, event: Mapping[str, Any]) -> None:
        if event.get("tools") != [] or event.get("mcp_servers") != []:
            raise ClaudeCLIError("Claude Code started with tools or MCP servers, so the request was stopped.")
        if event.get("apiKeySource") != "none":
            reported = _shown(event.get("apiKeySource"), 60) or "nothing"
            raise ClaudeCLIError(f"Claude Code reported an API key ({reported}), so the request was stopped.")
        self._started = True

    def _collect(self, event: Mapping[str, Any]) -> None:
        if not self._started:
            raise ClaudeCLIError("Claude Code answered before saying how it started, so its answer was not used.")
        message = event.get("message")
        if not isinstance(message, dict):
            return
        if event.get("error") or event.get("is_api_error_message"):
            self._fault = str(event.get("api_error") or event.get("error") or "")
            return
        self._model = str(message.get("model") or self._model)
        if message.get("id") != self._message_id:  # a new attempt replaces an unfinished one
            self._message_id, self._texts = message.get("id"), []
        for block in message.get("content") or []:
            kind = block.get("type") if isinstance(block, dict) else None
            if kind == "text":
                self._texts.append(str(block.get("text") or ""))
            elif isinstance(kind, str) and kind.endswith("tool_use"):
                raise ClaudeCLIError("Claude Code tried to use a tool, so the request was stopped.")

    def _answer(self, result: Mapping[str, Any]) -> Answer:
        text = result.get("result")
        if result.get("is_error") is not False or result.get("subtype") != "success":
            raise self._failure(result)
        if not self._started:
            raise ClaudeCLIError("Claude Code did not say how it started, so its answer was not used.")
        if not isinstance(text, str) or not text.strip():
            raise ClaudeCLIError("Claude Code's answer contained no text.")
        return Answer(
            text=self._earlier + text,  # the program's own result holds only the last part of a long answer
            model=self._model,
            usage=_usage(result.get("usage")),
            stop_reason=str(result.get("stop_reason") or ""),
            paid_credits=self._paid_credits,
        )

    def _failure(self, result: Mapping[str, Any]) -> ClaudeCLIError:
        errors = result.get("errors")
        text = _shown(result.get("result") or (" ".join(map(str, errors)) if isinstance(errors, list) else ""))
        text = text.rstrip(".") or "It gave no reason"
        status = result.get("api_error_status")
        if self._fault == "usage_limit_reached" or (self._limited and status == 429):
            return ClaudeCLIError(f"Your Claude plan limit was reached. {text}. You can use a model with an API key.")
        if self._fault == "authentication_failed" or status == 401:
            return ClaudeCLIError(f"Anthropic refused Claude Code's sign-in. {text}. {_SIGN_IN}")
        return ClaudeCLIError(
            f"The Claude Code request failed. {text}.",
            service_fault=isinstance(status, int) and status >= 500,
        )


def _usage(reported: Any) -> dict[str, int]:
    if not isinstance(reported, dict):
        return {}
    counts = {key: value for key, value in reported.items() if isinstance(value, int)}
    read = sum(counts.get(key, 0) for key in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
    written = counts.get("output_tokens", 0)
    return {"input_tokens": read, "output_tokens": written, "total_tokens": read + written}


async def check_login() -> str:
    """Ask Claude Code which login is active and return the plan's name. Sends no prompt."""

    async with _conversation("haiku", None, "") as conversation:
        account = await conversation.check_login()
    return _shown(account.get("subscriptionType"), 60)


# ----------------------------------------------------------------------
# Provider
# ----------------------------------------------------------------------
class ClaudeCLIModelProvider(ModelProvider):
    """Serves ``claude-cli/<model>`` names once the user has accepted the warning."""

    FRIENDLY_NAME = "Claude plan"
    NATIVE_ASYNC = True

    def __init__(self, api_key: str = "", **kwargs: Any) -> None:
        super().__init__(api_key, **kwargs)
        self._models: list[tuple[ModelCapabilities, list[str]]] = []
        try:
            entries = ClaudeCLIModelRegistry().iter_entries()
            self._models = [(model, extras.get("preferred_aliases", [])) for _, model, extras in entries]
        except Exception as exc:  # a broken custom catalog must not hide the tools of someone without a plan
            logger.warning("The Claude plan model catalog cannot be used, so it offers no model. %s", exc)
        self._offered = False

    def get_provider_type(self) -> ProviderType:
        return ProviderType.CLAUDE_CLI

    @property
    def PLAN_SUMMARY(self) -> str:  # for ``listmodels`` and ``version``
        return f"⚠️ {claude.short_warning()}"

    # ------------------------------------------------------------------
    # Models. Local files only: this runs at startup and for every listing.
    # ------------------------------------------------------------------
    def get_all_model_capabilities(self) -> dict[str, ModelCapabilities]:
        # When the record cannot be read, the last known state stays. The request then fails with the reason, instead
        # of an ordinary name silently moving to an API key.
        with suppress(store.AuthStoreError):
            # A program that is missing from the start offers nothing, so other providers keep the ordinary names. One
            # that goes missing later keeps its names.
            self._offered = claude.is_accepted() and (self._offered or claude.find_program() is not None)
        if not self._offered:
            return {}
        preferred = prefer_subscriptions()
        return {
            model.model_name: replace(model, aliases=list(names) if preferred else []) for model, names in self._models
        }

    def get_capabilities_by_rank(self) -> list[tuple[str, ModelCapabilities]]:
        models = self.get_all_model_capabilities().items()  # not the base class's cache: the user can turn this off
        return sorted(models, key=lambda item: (-item[1].get_effective_capability_rank(), item[0]))

    def availability_problem(self) -> str | None:
        return claude.plan_problem()

    def _raise_unsupported_model(self, model_name: str) -> None:
        problem = self.availability_problem()
        if problem:
            raise ValueError(f"Model '{model_name}' is not available. {problem}")
        names = ", ".join(self.list_models()) or "none"
        raise ValueError(f"The Claude plan does not offer '{model_name}' here. Available: {names}")

    def get_preferred_model(self, category: ToolModelCategory, allowed_models: list[str]) -> str | None:
        own_names = [name for name in allowed_models if name.startswith(PREFIX) and not only_by_name(name)]
        return self.select_preferred_model(category, own_names)

    # ------------------------------------------------------------------
    # Batch
    # ------------------------------------------------------------------
    def can_batch_model(self, model_name: str) -> bool:
        return False

    def explain_batch_refusal(self, model_name: str) -> str | None:
        # The registry asks every provider about every name, so answer only for this one's.
        return BATCH_REFUSAL if model_name.strip().lower().startswith(PREFIX) else None

    def submit_batch(self, model_name: str, requests: list[BatchRequest], resolution: Any = None) -> str:
        raise ValueError(BATCH_REFUSAL)

    # ------------------------------------------------------------------
    # Requests
    # ------------------------------------------------------------------
    def generate_content(
        self,
        prompt: str,
        model_name: str,
        system_prompt: str | None = None,
        temperature: float = 0.3,
        max_output_tokens: int | None = None,
        **kwargs: Any,
    ) -> ModelResponse:
        """For a caller without an event loop. The tools await :meth:`async_generate_content`."""

        return asyncio.run(
            self.async_generate_content(prompt, model_name, system_prompt, temperature, max_output_tokens, **kwargs)
        )

    async def async_generate_content(
        self,
        prompt: str,
        model_name: str,
        system_prompt: str | None = None,
        temperature: float = 0.3,
        max_output_tokens: int | None = None,
        **kwargs: Any,
    ) -> ModelResponse:
        """Ask the model. Claude Code has no option for a temperature or an output limit, so both are left out."""

        name = self.get_capabilities(model_name).model_name
        problem = self.availability_problem()
        if problem:
            raise ClaudeCLIError(problem)
        message = await asyncio.to_thread(self._message, prompt, name, kwargs.get("images") or [])
        if len(message) + len((system_prompt or "").encode()) > MAX_INPUT_BYTES:
            raise ClaudeCLIError(
                f"The prompt is too large for Claude Code, which accepts {MAX_INPUT_BYTES // 1_000_000} MB "
                "including images, which grow by a third when sent. Send fewer or smaller files."
            )
        effort = _EFFORTS.get(kwargs.get("thinking_mode") or "")

        async def attempt() -> Answer:
            async with turn():
                limit = _setting("CLAUDE_CLI_TIMEOUT_SECONDS", _DEFAULT_TIMEOUT)
                try:
                    with anyio.fail_after(limit):
                        async with _conversation(name.removeprefix(PREFIX), effort, system_prompt or "") as chat:
                            await chat.check_login()
                            return await chat.ask(message)
                except TimeoutError:
                    raise ClaudeCLIError(
                        f"Claude Code did not finish within {limit:g} seconds, so it was stopped. "
                        "CLAUDE_CLI_TIMEOUT_SECONDS changes this limit."
                    ) from None

        # One attempt: Claude Code repeats failed requests itself.
        answer = await self._run_with_retries_async(attempt, max_attempts=1, log_prefix=self.FRIENDLY_NAME)
        return ModelResponse(
            content=answer.text,
            usage=answer.usage,
            model_name=name,
            friendly_name=self.FRIENDLY_NAME,
            provider=ProviderType.CLAUDE_CLI,
            metadata={
                "model": answer.model or name.removeprefix(PREFIX),
                "finish_reason": "stop" if answer.stop_reason in ("", "end_turn") else answer.stop_reason,
                "paid_credits": answer.paid_credits,
            },
        )

    def _message(self, prompt: str, model_name: str, images: list[str]) -> bytes:
        content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        if images and not self.get_capabilities(model_name).supports_images:
            logger.warning("Model %s does not accept images, so %d were left out", model_name, len(images))
            images = []
        for image in images:
            try:
                data, media_type = validate_image(image)
                if media_type not in _IMAGE_TYPES:
                    raise ValueError(f"Claude does not accept {media_type} images, so one was left out")
            except ValueError as exc:
                logger.warning("%s", exc)
                continue
            source = {"type": "base64", "media_type": media_type, "data": base64.b64encode(data).decode()}
            content.append({"type": "image", "source": source})
        event = {
            "type": "user",
            "session_id": "",
            "parent_tool_use_id": None,
            "message": {"role": "user", "content": content},
            # Without this, Claude Code replaces "@path" in the text with that file's contents and runs "/commands".
            "client_composed": True,
        }
        return json.dumps(event).encode() + b"\n"

    # ------------------------------------------------------------------
    # Retry and circuit-breaker decisions
    # ------------------------------------------------------------------
    def _is_error_retryable(self, error: Exception) -> bool:
        return False

    def _is_provider_unhealthy_error(self, error: Exception) -> bool:
        return isinstance(error, ClaudeCLIError) and error.service_fault

"""GPT models paid by the signed-in user's ChatGPT plan, through OpenAI's public Responses API.

The requests are sent with ``httpx`` instead of the OpenAI SDK. The SDK adds a base address, organization, project and
extra headers from the environment, and none of those may travel with a person's plan credentials.

Written from https://developers.openai.com/siwc/token-sharing-open-source (models-and-inference, errors-and-recovery).
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import httpx

from config import __version__
from utils.subscription_auth import session, store
from utils.subscription_auth.store import ChatGPTAccount, auth_command

from .base import ModelProvider
from .litellm_adapter import infer_aliases
from .registries.chatgpt import PREFIX, ChatGPTModelRegistry
from .shared import BatchRequest, ModelCapabilities, ModelResponse, ProviderType, RangeTemperatureConstraint
from .shared.plan_names import prefer_subscriptions
from .shared.responses_format import extract_usage, image_part, to_responses_content

if TYPE_CHECKING:
    from tools.models import ToolModelCategory

logger = logging.getLogger(__name__)

_TIMEOUT = httpx.Timeout(600.0, connect=30.0)
_ATTEMPTS = 3
_RETRY_DELAYS = [1.0, 3.0]
_LIMIT_PAUSE = 60.0

_USAGE_LIMIT = "subscription_sharing_usage_limit_exceeded"
_NOT_ELIGIBLE = "subscription_sharing_user_not_eligible"
_INVALID_USER = "subscription_sharing_invalid_user"
_TEMPORARY = frozenset({"subscription_sharing_usage_unavailable", "subscription_sharing_user_unavailable"})
_SERVICE_FAULTS = _TEMPORARY | {"server_error", "internal_server_error", "service_unavailable"}

# Levels the API accepts, lowest first. An account can list others (such as ``ultra``) that the API rejects.
_API_LEVELS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
_WANTED_LEVEL = {"minimal": "low"}  # other thinking modes have the same name as their level

BATCH_REFUSAL = "ChatGPT plan models cannot run as a batch. Leave out execution_mode, or use a model with an API key."


class ChatGPTError(RuntimeError):
    """A plan request failed. ``str()`` says what to do; the fields are what OpenAI reported."""

    def __init__(
        self,
        message: str,
        *,
        status: int | None = None,
        code: str | None = None,
        request_id: str | None = None,
        retryable: bool = False,
        service_fault: bool = False,
    ) -> None:
        super().__init__(f"{message} (request ID: {request_id})" if request_id else message)
        self.status = status
        self.code = code
        self.request_id = request_id
        self.retryable = retryable
        self.service_fault = service_fault  # counts towards treating the provider as down


class IncompleteResponseError(ChatGPTError):
    """The answer stopped before OpenAI reported it complete, so its text is not returned."""


# ----------------------------------------------------------------------
# Pause after a usage limit, shared by the whole process
# ----------------------------------------------------------------------
class _LimitPause:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._until = 0.0
        self._message = ""

    def start(self, message: str) -> None:
        with self._lock:
            self._until, self._message = time.monotonic() + _LIMIT_PAUSE, message

    def check(self) -> None:
        with self._lock:
            if time.monotonic() < self._until:
                raise ChatGPTError(self._message, status=429, code=_USAGE_LIMIT)

    def clear(self) -> None:
        with self._lock:
            self._until = 0.0


_limit_pause = _LimitPause()


# ----------------------------------------------------------------------
# Errors
# ----------------------------------------------------------------------
def _failure(status: int | None, code: str | None, detail: str, request_id: str | None) -> ChatGPTError:
    """Decide by code, or by status alone when there is no code. ``detail`` is only ever shown."""

    reported = ", ".join(part for part in (f"status {status}" if status else "", code or "") if part)
    suffix = f" OpenAI's message: {detail}" if detail else ""
    if code == _USAGE_LIMIT:
        message = (
            "Your ChatGPT usage limit was reached. It can be the limit of your plan or the limit set for this app. "
            f"Check both at {session.USAGE_SETTINGS}, or use a model with an API key."
        )
        _limit_pause.start(message)
        return ChatGPTError(message, status=status, code=code, request_id=request_id)
    if code == _NOT_ELIGIBLE:
        message = (
            "This ChatGPT account or workspace cannot use its plan in other apps, so OpenAI refused the request. "
            "Ask your workspace administrator, or use a model with an API key."
        )
        return ChatGPTError(message, status=status, code=code, request_id=request_id)
    if code == _INVALID_USER or (status == 401 and code not in _TEMPORARY):
        message = (
            f"OpenAI refused the ChatGPT sign-in for this request ({reported}). If this happens again, sign in with: "
            f"{auth_command('login chatgpt')}"
        )
        return ChatGPTError(message, status=status or 401, code=code, request_id=request_id)
    if code in _TEMPORARY or (status == 503 and code is None):
        message = f"ChatGPT plan use is unavailable for the moment ({reported}). Try again later."
        return ChatGPTError(
            message, status=status, code=code, request_id=request_id, retryable=True, service_fault=True
        )
    if status == 429:
        message = f"OpenAI is limiting how fast requests can be sent ({reported}). Try again later."
        return ChatGPTError(message, status=status, code=code, request_id=request_id)
    return ChatGPTError(
        f"The ChatGPT request failed ({reported or 'no reason given'}).{suffix}",
        status=status,
        code=code,
        request_id=request_id,
        retryable=status == 503,
        service_fault=code in _SERVICE_FAULTS or (status is not None and status >= 500),
    )


def _refusal(response: httpx.Response, body: bytes, token: str) -> ChatGPTError:
    """The error for an answer that never became a stream. Its body may be JSON of several shapes, or plain text."""

    try:
        parsed: Any = json.loads(body)
    except ValueError:
        parsed = body.decode(errors="replace")
    error = parsed.get("error", parsed.get("detail")) if isinstance(parsed, dict) else parsed
    detail = error.get("message") if isinstance(error, dict) else error
    return _failure(
        response.status_code,
        session.error_code(parsed) if isinstance(error, dict) else None,
        _shown(detail, token),
        response.headers.get("x-request-id"),
    )


def _shown(detail: Any, token: str) -> str:
    text = " ".join(detail.split()) if isinstance(detail, str) else ""
    return text.replace(token, "<token>")[:300]


def _connection_failure(exc: httpx.HTTPError) -> ChatGPTError:
    kind = type(exc).__name__
    if isinstance(exc, (httpx.ConnectError, httpx.ConnectTimeout)):  # nothing was sent, so trying again is safe
        message = f"OpenAI could not be reached ({kind}). Check the network connection and try again."
        return ChatGPTError(message, retryable=True, service_fault=True)
    return IncompleteResponseError(
        f"The connection to OpenAI was lost before the answer was complete ({kind}). Try again.", service_fault=True
    )


# ----------------------------------------------------------------------
# Answer stream
# ----------------------------------------------------------------------
class _Answer:
    """Reads a server-sent event stream piece by piece. Only ``response.completed`` makes it an answer."""

    def __init__(self, request_id: str | None, token: str) -> None:
        self._request_id = request_id
        self._token = token
        self._rest = b""
        self._data: list[bytes] = []
        self._text: list[str] = []
        self._refusal: list[str] = []
        self.completed: dict[str, Any] | None = None

    def feed(self, piece: bytes) -> bool:
        """Add received bytes. ``True`` once the answer is complete."""

        # Split bytes at line feeds only: str.splitlines() also breaks at characters that JSON text may contain.
        *lines, self._rest = (self._rest + piece).split(b"\n")
        for line in lines:
            line = line.rstrip(b"\r")
            if line.startswith(b"data:"):
                self._data.append(line[5:])
            elif not line and self._data:
                data, self._data = b"\n".join(self._data), []
                self._event(data)
            if self.completed is not None:
                return True
        return False

    def _event(self, data: bytes) -> None:
        if data.strip() == b"[DONE]":
            return
        try:
            event = json.loads(data)
            kind = event["type"]
        except (ValueError, KeyError, TypeError):
            raise self._incomplete("part of it was not readable", service_fault=True) from None
        response = event.get("response")
        response = response if isinstance(response, dict) else {}
        if kind == "response.output_text.delta":
            self._text.append(str(event.get("delta", "")))
        elif kind == "response.refusal.delta":
            self._refusal.append(str(event.get("delta", "")))
        elif kind == "response.completed":
            self.completed = response
        elif kind == "response.incomplete":
            details = response.get("incomplete_details")
            reason = details.get("reason") if isinstance(details, dict) else None
            raise self._incomplete(f"OpenAI's reason: {reason or 'not given'}", code=reason)
        elif kind in ("response.failed", "error"):
            error = response.get("error") if kind == "response.failed" else event.get("error", event)
            error = error if isinstance(error, dict) else {}
            raise _failure(
                None, session.error_code({"error": error}), _shown(error.get("message"), self._token), self._request_id
            )

    def _incomplete(self, reason: str, *, code: Any = None, service_fault: bool = False) -> IncompleteResponseError:
        return IncompleteResponseError(
            f"The answer from ChatGPT is incomplete, so it was not used. {reason}.",
            code=code if isinstance(code, str) else None,
            request_id=self._request_id,
            service_fault=service_fault,
        )

    def result(self) -> tuple[str, dict[str, Any]]:
        if self.completed is None:
            raise self._incomplete("The stream ended early", service_fault=True)
        text = "".join(self._text) or "".join(self._refusal)
        if not text:
            raise self._incomplete("It contained no text")
        return text, self.completed


# ----------------------------------------------------------------------
# Provider
# ----------------------------------------------------------------------
class ChatGPTModelProvider(ModelProvider):
    """Serves ``chatgpt/<model>`` names for the signed-in account."""

    FRIENDLY_NAME = "ChatGPT plan"
    NATIVE_ASYNC = True
    PLAN_SUMMARY = f"Signed in. Usage and limits: {session.USAGE_SETTINGS}"  # for ``listmodels`` and ``version``

    def __init__(self, api_key: str = "", **kwargs: Any) -> None:
        super().__init__(api_key, **kwargs)
        self._catalog: ChatGPTModelRegistry | None = None
        try:
            self._catalog = ChatGPTModelRegistry()
        except Exception as exc:  # a broken custom catalog must not hide the tools of someone without a plan
            logger.warning("The ChatGPT model catalog cannot be used, so models get general limits. %s", exc)
        self._offered: dict[str, ModelCapabilities] = {}
        self._levels: dict[str, tuple[str, ...]] = {}
        self._offered_for: object = None
        self._offered_client: str | None = None
        self._problem: str | None = None
        self._offered_lock = threading.Lock()

    def get_provider_type(self) -> ProviderType:
        return ProviderType.CHATGPT

    # ------------------------------------------------------------------
    # Models. Files only: this runs at startup and for every listing.
    # ------------------------------------------------------------------
    def get_all_model_capabilities(self) -> dict[str, ModelCapabilities]:
        self._load_offered()
        return dict(self._offered)

    def get_capabilities_by_rank(self) -> list[tuple[str, ModelCapabilities]]:
        # Sorted here instead of in the base class's cache, which a sign-in in another thread could leave outdated.
        models = self.get_all_model_capabilities().items()
        return sorted(models, key=lambda item: (-item[1].get_effective_capability_rank(), item[0]))

    def availability_problem(self) -> str | None:
        return session.plan_problem()

    def _load_offered(self) -> None:
        """Follow the saved files, so a sign-in or sign-out in another program counts at once."""

        with self._offered_lock:
            preferred = prefer_subscriptions()
            try:
                files = (
                    store.file_signature(store.CHATGPT_FILE),
                    store.file_signature(store.CHATGPT_MODELS_FILE),
                    preferred,
                )
                if self._offered_for == files:
                    return
                account = store.load_chatgpt()
                if account and account.client_id != self._offered_client:  # another account may offer other models
                    self._offered, self._levels, self._offered_client = {}, {}, account.client_id
                entries = self._account_models(account)
                self._problem = None
            except store.AuthStoreError as exc:
                if str(exc) != self._problem:  # listings come here often
                    logger.warning("ChatGPT plan models cannot be used. %s", exc)
                self._offered_for, self._problem = None, str(exc)  # read again next time, it may be repaired
                # Models offered until now stay, so that a request fails with the reason. Without them, an ordinary
                # name that the user prefers to run on the plan would silently move to an API key.
                return
            offered: dict[str, ModelCapabilities] = {}
            levels: dict[str, tuple[str, ...]] = {}
            for entry in entries:
                capabilities = self._describe(entry, preferred)
                accepted = tuple(level for level in _API_LEVELS if level in entry.get("reasoning_levels", ()))
                levels[capabilities.model_name] = accepted
                offered[capabilities.model_name] = replace(capabilities, supports_extended_thinking=bool(accepted))
            self._offered, self._levels, self._offered_for = offered, levels, files

    @staticmethod
    def _account_models(account: store.ChatGPTAccount | None) -> tuple[dict[str, Any], ...]:
        # After OpenAI ended the session the models stay listed, so that a request explains how to sign in again.
        if account is None or account.state not in ("ready", "ended"):
            return ()
        return session.saved_models(account)

    def _describe(self, entry: dict[str, Any], preferred: bool) -> ModelCapabilities:
        """The catalog's description with the account's own limits, or conservative values for an unknown model."""

        slug, window, images = entry["slug"], entry.get("context_window") or 0, bool(entry.get("images"))
        aliases = [slug, *infer_aliases(slug)] if preferred else []  # the names API-key providers use for it
        known = self._catalog.get_capabilities(f"{PREFIX}{slug}") if self._catalog else None
        if self._catalog and known is not None:
            curated = (
                (self._catalog.get_entry(known.model_name) or {}).get("preferred_aliases", []) if preferred else []
            )
            return replace(
                known,
                aliases=list(dict.fromkeys([*curated, *aliases])),
                context_window=window or known.context_window,
                supports_images=images,
            )
        return ModelCapabilities(
            provider=ProviderType.CHATGPT,
            model_name=f"{PREFIX}{slug}",
            friendly_name=f"ChatGPT plan ({entry.get('display_name') or slug})",
            description=f"{entry.get('display_name') or slug} on your ChatGPT plan.",
            aliases=aliases,
            intelligence_score=12,
            context_window=window or 128_000,
            max_output_tokens=32_000,
            supports_images=images,
            max_image_size_mb=20.0 if images else 0.0,
            supports_temperature=False,
            temperature_constraint=RangeTemperatureConstraint(0.0, 2.0, 1.0),
        )

    def _raise_unsupported_model(self, model_name: str) -> None:
        try:
            store.load_chatgpt_models(session.usable_account().client_id)
        except (session.AuthError, store.AuthStoreError) as exc:
            raise ValueError(f"Model '{model_name}' is not available. {exc}") from None
        names = ", ".join(self.list_models()) or f"none (to load the list, run: {auth_command('login chatgpt')})"
        raise ValueError(f"Your ChatGPT account does not offer '{model_name}'. Available: {names}")

    def get_preferred_model(self, category: ToolModelCategory, allowed_models: list[str]) -> str | None:
        own_names = [name for name in allowed_models if name.startswith(PREFIX)]  # say in the choice who pays
        return self.select_preferred_model(category, own_names)

    def count_tokens(self, text: str, model_name: str) -> int:
        return super().count_tokens(text, self._resolve_model_name(model_name).removeprefix(PREFIX))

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
        """Ask the model. The plan route rejects a temperature and an output limit, so both are left out."""

        _limit_pause.check()
        name, body = self._request(prompt, model_name, system_prompt, kwargs)
        renewed = refreshed = False

        def attempt() -> tuple[str, dict[str, Any]]:
            nonlocal renewed, refreshed
            account = session.access_account()
            if not refreshed:
                refreshed = True
                session.refresh_models_if_old(account)
            try:
                return self._send(account, body)
            except ChatGPTError as exc:
                if exc.status != 401 or renewed:
                    raise
            renewed = True
            return self._send(session.access_account(rejected=account.access_token), body)

        answer = self._run_with_retries(
            attempt, max_attempts=_ATTEMPTS, delays=_RETRY_DELAYS, log_prefix=self.FRIENDLY_NAME
        )
        return self._model_response(name, *answer)

    async def async_generate_content(
        self,
        prompt: str,
        model_name: str,
        system_prompt: str | None = None,
        temperature: float = 0.3,
        max_output_tokens: int | None = None,
        **kwargs: Any,
    ) -> ModelResponse:
        """The same without a thread for the request itself, so that cancelling the call closes the connection."""

        _limit_pause.check()
        name, body = await asyncio.to_thread(self._request, prompt, model_name, system_prompt, kwargs)
        renewed = refreshed = False

        async def attempt() -> tuple[str, dict[str, Any]]:
            nonlocal renewed, refreshed
            account = await asyncio.to_thread(session.access_account)
            if not refreshed:
                refreshed = True
                await asyncio.to_thread(session.refresh_models_if_old, account)
            try:
                return await self._send_async(account, body)
            except ChatGPTError as exc:
                if exc.status != 401 or renewed:
                    raise
            renewed = True
            account = await asyncio.to_thread(session.access_account, account.access_token)
            return await self._send_async(account, body)

        answer = await self._run_with_retries_async(
            attempt, max_attempts=_ATTEMPTS, delays=_RETRY_DELAYS, log_prefix=self.FRIENDLY_NAME
        )
        return self._model_response(name, *answer)

    def _request(
        self, prompt: str, model_name: str, system_prompt: str | None, options: dict[str, Any]
    ) -> tuple[str, dict[str, Any]]:
        capabilities = self.get_capabilities(model_name)
        name = capabilities.model_name
        content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        images = options.get("images") or []
        if images and not capabilities.supports_images:
            logger.warning("Model %s does not accept images, so %d were left out", name, len(images))
            images = []
        for path in images:
            try:
                content.append(image_part(path))
            except ValueError as exc:
                logger.warning("%s", exc)
        body: dict[str, Any] = {
            "model": name.removeprefix(PREFIX),
            "input": [{"role": "user", "content": to_responses_content(content, "user")}],
            "store": False,
            "stream": True,
        }
        if system_prompt:
            body["instructions"] = system_prompt
        effort = self._effort(name, options.get("thinking_mode"))
        if effort:
            body["reasoning"] = {"effort": effort}
        return name, body

    def _effort(self, model_name: str, thinking_mode: str | None) -> str | None:
        """The level closest to the wanted one that the model and the API both accept; the lower one on a tie."""

        accepted = self._levels.get(model_name, ())
        wanted = _WANTED_LEVEL.get(thinking_mode or "", thinking_mode)
        if not accepted or wanted not in _API_LEVELS:
            return None  # the model uses its own default
        target = _API_LEVELS.index(wanted)
        return min(accepted, key=lambda level: (abs(_API_LEVELS.index(level) - target), _API_LEVELS.index(level)))

    # A new client for each request keeps no cookie or connection that belongs to an earlier account.
    @staticmethod
    def _headers(account: ChatGPTAccount) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {account.access_token}",
            "Accept": "text/event-stream",
            "User-Agent": f"unison-mcp-server/{__version__}",
        }

    def _send(self, account: ChatGPTAccount, body: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        address, headers = f"{session.ENDPOINTS.api}/responses", self._headers(account)
        try:
            with (
                session.new_client(httpx.Client, _TIMEOUT) as client,
                client.stream("POST", address, json=body, headers=headers) as response,
            ):
                if response.status_code != 200:
                    raise _refusal(response, response.read(), account.access_token)
                answer = _Answer(response.headers.get("x-request-id"), account.access_token)
                for piece in response.iter_bytes():
                    if answer.feed(piece):
                        break
        except httpx.HTTPError as exc:
            raise _connection_failure(exc) from None
        return answer.result()

    async def _send_async(self, account: ChatGPTAccount, body: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        address, headers = f"{session.ENDPOINTS.api}/responses", self._headers(account)
        try:
            async with (
                session.new_client(httpx.AsyncClient, _TIMEOUT) as client,
                client.stream("POST", address, json=body, headers=headers) as response,
            ):
                if response.status_code != 200:
                    raise _refusal(response, await response.aread(), account.access_token)
                answer = _Answer(response.headers.get("x-request-id"), account.access_token)
                async for piece in response.aiter_bytes():
                    if answer.feed(piece):
                        break
        except httpx.HTTPError as exc:
            raise _connection_failure(exc) from None
        return answer.result()

    def _model_response(self, model_name: str, text: str, completed: dict[str, Any]) -> ModelResponse:
        return ModelResponse(
            content=text,
            usage=extract_usage(completed.get("usage")),
            model_name=model_name,
            friendly_name=self.FRIENDLY_NAME,
            provider=ProviderType.CHATGPT,
            metadata={
                "model": completed.get("model") or model_name.removeprefix(PREFIX),
                "id": completed.get("id", ""),
                "created": completed.get("created_at", 0),
                "finish_reason": "stop",
                "endpoint": "responses",
            },
        )

    # ------------------------------------------------------------------
    # Retry and circuit-breaker decisions: from the typed fields, never from message text
    # ------------------------------------------------------------------
    def _is_error_retryable(self, error: Exception) -> bool:
        return isinstance(error, ChatGPTError) and error.retryable

    def _is_provider_unhealthy_error(self, error: Exception) -> bool:
        return isinstance(error, ChatGPTError) and error.service_fault

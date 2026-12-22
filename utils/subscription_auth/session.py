"""The signed-in ChatGPT session as a running server uses it: renew access, list models, sign out.

Everything here blocks (network, file lock). Async callers run it in a thread.
Written from OpenAI's public documentation (https://developers.openai.com/siwc/token-sharing-open-source).
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import Any, Literal, TypeVar
from urllib.parse import urlsplit

import httpx

from . import store
from .store import ChatGPTAccount, ModelList, auth_command

logger = logging.getLogger(__name__)

RENEW_WITHIN = 300.0  # seconds before expiry
LOCK_WAIT = 45.0  # longer than one renewal can take, so a waiter normally gets the result
MODEL_LIST_MAX_AGE = 24 * 3600.0
_HTTP_TIMEOUT = httpx.Timeout(15.0, connect=10.0)

USAGE_SETTINGS = "https://chatgpt.com/settings/usage"
DISCONNECT_HINT = "ChatGPT > Settings > Security and login"

# OpenAI's list of answers that mean the renewal token can never work again.
_SESSION_ENDED_CODES = frozenset(
    {
        "invalid_grant",
        "invalid_refresh_token",
        "token_expired",
        "refresh_token_expired",
        "refresh_token_invalidated",
        "refresh_token_reused",
    }
)


@dataclass(frozen=True)
class Endpoints:
    """Fixed on purpose. No setting or environment variable can send these credentials elsewhere."""

    issuer: str = "https://auth.openai.com"
    authorize: str = "https://auth.openai.com/api/accounts/authorize"
    token: str = "https://auth.openai.com/api/accounts/oauth/token"
    discovery: str = "https://auth.openai.com/.well-known/openid-configuration"
    api: str = "https://api.openai.com/v1"
    resource: str = "https://api.openai.com/v1"


ENDPOINTS = Endpoints()


class AuthError(Exception):
    """The ChatGPT sign-in cannot be used right now. The message is safe to show and says what to do."""


class NotSignedInError(AuthError):
    """There is no usable sign-in: none yet, plan use is off, or OpenAI ended the session."""


class TemporaryAuthError(AuthError):
    """The network or OpenAI failed. The saved sign-in is untouched."""


_Client = TypeVar("_Client")


def new_client(kind: Callable[..., _Client], timeout: httpx.Timeout) -> _Client:
    """An ``httpx`` client, or an :class:`AuthError` when this computer's connection settings are not usable."""

    try:
        return kind(timeout=timeout, follow_redirects=False)
    except (ImportError, OSError, ValueError, httpx.InvalidURL) as exc:  # their messages can quote a proxy password
        raise AuthError(
            f"The proxy or certificate settings of this computer cannot be used ({type(exc).__name__}). Check "
            "HTTPS_PROXY, ALL_PROXY, SSL_CERT_FILE and SSL_CERT_DIR. For a SOCKS proxy, install the Python package "
            "'socksio' next to Unison."
        ) from None


def http_client() -> httpx.Client:
    return new_client(httpx.Client, _HTTP_TIMEOUT)


def error_code(body: Any) -> str | None:
    """The machine-readable code of an error answer. Free text is never returned: it may name the account."""

    error = body.get("error") if isinstance(body, dict) else None
    code = error.get("code") if isinstance(error, dict) else error
    return code if isinstance(code, str) and re.fullmatch(r"[a-z0-9_.]{1,80}", code) else None


def json_object(response: httpx.Response) -> dict[str, Any]:
    try:
        body = response.json()
    except ValueError:
        return {}
    return body if isinstance(body, dict) else {}


def post_token(client: httpx.Client, form: Mapping[str, str]) -> tuple[int, dict[str, Any]]:
    """Send one request to the token address. The answer may hold tokens: never log it."""

    try:
        response = client.post(ENDPOINTS.token, data={**form, "resource": ENDPOINTS.resource})
    except httpx.HTTPError as exc:
        raise TemporaryAuthError(
            f"OpenAI's sign-in service could not be reached ({type(exc).__name__}). Your sign-in is kept. Try again."
        ) from None
    return response.status_code, json_object(response)


def discover(client: httpx.Client, field: str) -> str:
    """An address from OpenAI's discovery document, accepted only on OpenAI's own sign-in host."""

    try:
        response = client.get(ENDPOINTS.discovery)
    except httpx.HTTPError as exc:
        raise TemporaryAuthError(f"OpenAI's sign-in service could not be reached ({type(exc).__name__}).") from None
    address = json_object(response).get(field) if response.status_code == 200 else None
    if not isinstance(address, str):
        raise TemporaryAuthError(f"OpenAI's sign-in service did not give its {field} (status {response.status_code}).")
    if urlsplit(address)[:2] != urlsplit(ENDPOINTS.issuer)[:2]:
        raise AuthError(f"OpenAI's sign-in service gave a {field} on an unexpected host, so it was not used.")
    return address


def with_tokens(account: ChatGPTAccount, body: Mapping[str, Any]) -> ChatGPTAccount:
    """The account with the tokens of a successful answer. Missing fields keep their value."""

    access, refresh, scope = body.get("access_token"), body.get("refresh_token"), body.get("scope")
    lifetime = body.get("expires_in")
    if not isinstance(access, str) or not access:
        raise TemporaryAuthError("OpenAI's sign-in service answered without an access token. Try again.")
    if isinstance(lifetime, bool) or not isinstance(lifetime, (int, float)) or lifetime <= 0:
        lifetime = 3600
    return replace(
        account,
        access_token=access,
        refresh_token=refresh if isinstance(refresh, str) and refresh else account.refresh_token,
        scopes=tuple(sorted(set(scope.split()))) if isinstance(scope, str) else account.scopes,
        expires_at=time.time() + lifetime,
    )


# ----------------------------------------------------------------------
# Access
# ----------------------------------------------------------------------
def usable_account() -> ChatGPTAccount:
    """The signed-in account with plan use on, from the local file alone."""

    login = auth_command("login chatgpt")
    try:
        account = store.load_chatgpt()
    except store.DamagedRecordError as exc:
        raise NotSignedInError(f"{exc} Sign in again with: {login}") from None
    except store.AuthStoreError as exc:
        raise NotSignedInError(str(exc)) from None
    state = account.state if account else "signed_out"
    if account is None or state == "signed_out":
        raise NotSignedInError(f"You are not signed in to ChatGPT. Sign in with: {login}")
    if state == "plan_off":
        raise NotSignedInError(f"ChatGPT plan use is off for Unison. Turn it on with: {login} (or use an API key)")
    if state == "ended":
        raise NotSignedInError(f"Your ChatGPT sign-in has ended. Sign in again with: {login}")
    return account


def plan_problem() -> str | None:
    """Why ChatGPT plan models cannot be used right now and what to run, or ``None``. Reads local files only."""

    try:
        saved_models(usable_account())
    except (AuthError, store.AuthStoreError) as exc:
        return str(exc)
    return None


def saved_models(account: ChatGPTAccount) -> tuple[dict[str, Any], ...]:
    """The stored model list of ``account``. Raises :class:`store.AuthStoreError` when there is none."""

    listing = store.load_chatgpt_models(account.client_id)
    if listing and listing.models:
        return listing.models
    raise store.AuthStoreError(
        f"The list of your ChatGPT models is missing. Load it with: {auth_command('login chatgpt')}"
    )


def is_connected() -> bool:
    """Whether the user has connected an account, even one that cannot be used at the moment."""

    try:
        account = store.load_chatgpt()
    except store.AuthStoreError:
        return True
    return account is not None and account.state != "signed_out"


def _is_current(account: ChatGPTAccount, rejected: str | None) -> bool:
    return account.access_token != (rejected or "") and account.expires_at - time.time() > RENEW_WITHIN


def access_account(rejected: str | None = None) -> ChatGPTAccount:
    """An account whose access token is good for a request, renewed first when needed.

    ``rejected`` is an access token that OpenAI just refused. It is renewed only if it is still the stored one, so
    many callers refused with the same token cause one renewal.
    """

    account = usable_account()
    if _is_current(account, rejected):
        return account
    try:
        with store.chatgpt_lock(LOCK_WAIT):
            account = usable_account()  # another process may have renewed, or signed out, while this one waited
            return account if _is_current(account, rejected) else _renew(account)
    except store.LockTimeoutError as exc:
        raise TemporaryAuthError(str(exc)) from None
    except store.AuthStoreError as exc:
        raise AuthError(str(exc)) from None


def _renew(account: ChatGPTAccount) -> ChatGPTAccount:
    """Call while holding the lock. The new tokens are saved before use: the old renewal token is already dead."""

    login = auth_command("login chatgpt")
    if not account.refresh_token:
        store.save_chatgpt(account.without_session())
        raise NotSignedInError(f"Your ChatGPT sign-in has ended. Sign in again with: {login}")
    form = {
        "grant_type": "refresh_token",
        "client_id": account.client_id,
        "refresh_token": account.refresh_token,
    }
    with http_client() as client:
        status, body = post_token(client, form)
    if status == 200:
        renewed = with_tokens(account, body)
        store.save_chatgpt(renewed)
        logger.debug("ChatGPT access renewed")
        return renewed
    code = error_code(body)
    if 400 <= status < 500 and code in _SESSION_ENDED_CODES:
        store.save_chatgpt(account.without_session())
        logger.info("ChatGPT sign-in has ended (%s)", code)
        raise NotSignedInError(f"Your ChatGPT sign-in has ended ({code}). Sign in again with: {login}")
    if code == "invalid_client":
        raise AuthError(
            "OpenAI no longer accepts this registration (invalid_client). Remove it with: "
            f"{auth_command('logout chatgpt --forget')} and then sign in with: {login}"
        )
    raise TemporaryAuthError(
        f"ChatGPT access could not be renewed (status {status}{', ' + code if code else ''}). "
        "Your sign-in is kept. Try again shortly."
    )


# ----------------------------------------------------------------------
# Sign out
# ----------------------------------------------------------------------
def revoke(refresh_token: str, client_id: str, *, waits: tuple[float, ...] = (0, 1, 3)) -> bool:
    """Ask OpenAI to end the session. ``True`` only when OpenAI confirmed it."""

    form = {"token": refresh_token, "token_type_hint": "refresh_token", "client_id": client_id}
    try:
        client = http_client()
    except AuthError as exc:
        logger.warning("%s", exc)
        return False
    with client:
        for wait in waits:
            time.sleep(wait)
            try:
                status = client.post(discover(client, "revocation_endpoint"), data=form).status_code
            except (httpx.HTTPError, TemporaryAuthError):
                continue
            except AuthError as exc:
                logger.warning("%s", exc)
                return False
            if status < 500:
                return status == 200
    return False


SignOut = Literal["not_signed_in", "ended", "nothing_to_end", "unconfirmed"]


def sign_out(*, forget: bool = False) -> SignOut:
    """Ask OpenAI to end the session, then clear local tokens whatever the answer.

    ``nothing_to_end``: tokens were cleared, but none could renew the session. ``unconfirmed``: OpenAI may still
    have the session open. ``forget`` also removes the registration, so that the next sign-in may use another account
    or workspace.
    """

    result: SignOut = "nothing_to_end"
    with store.chatgpt_lock(LOCK_WAIT):
        try:
            account = store.load_chatgpt()
        except store.DamagedRecordError:
            store.forget_chatgpt()  # nothing in it can be read, so nothing in it can be revoked
            return "unconfirmed"
        if account is None:
            store.forget_chatgpt()  # a sign-in killed while saving can have left a copy
            return "not_signed_in"
        if account.state == "signed_out":
            result = "not_signed_in"
        try:
            if account.refresh_token:
                result = "ended" if revoke(account.refresh_token, account.client_id) else "unconfirmed"
        except KeyboardInterrupt:  # the user stopped waiting for OpenAI, not the sign-out
            result = "unconfirmed"
        finally:
            if forget:
                store.forget_chatgpt()
            else:
                store.save_chatgpt(account.signed_out())
                store.forget_chatgpt_models()
    return result


# ----------------------------------------------------------------------
# Model list
# ----------------------------------------------------------------------
def fetch_models(account: ChatGPTAccount) -> ModelList:
    """Ask OpenAI for the account's models, and save those it marks for display."""

    try:
        with http_client() as client:
            response = client.get(
                f"{ENDPOINTS.api}/models", headers={"Authorization": f"Bearer {account.access_token}"}
            )
    except httpx.HTTPError as exc:
        raise TemporaryAuthError(f"The ChatGPT model list could not be loaded ({type(exc).__name__}).") from None
    models = json_object(response).get("models")
    if response.status_code != 200 or not isinstance(models, list):
        raise TemporaryAuthError(f"The ChatGPT model list could not be loaded (status {response.status_code}).")
    shown = _shown_models(models)
    if not shown:  # saving it would hide every model, and only a request for a model loads the list again
        raise TemporaryAuthError("OpenAI listed no models for this ChatGPT account.")
    listing = ModelList(account.client_id, time.time(), tuple(shown))
    store.save_chatgpt_models(listing)
    return listing


def _shown_models(models: list[Any]) -> list[dict[str, Any]]:
    """Only entries meant for display, reduced to the fields Unison uses."""

    shown = []
    for entry in models:
        if not isinstance(entry, dict) or entry.get("visibility") != "list":
            continue
        slug = entry.get("slug")
        if not isinstance(slug, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,99}", slug):
            continue
        levels = entry.get("supported_reasoning_levels")
        names = [lv.get("effort") if isinstance(lv, dict) else lv for lv in levels] if isinstance(levels, list) else []
        window, inputs = entry.get("context_window"), entry.get("input_modalities")
        shown.append(
            {
                "slug": slug,
                "display_name": entry.get("display_name") if isinstance(entry.get("display_name"), str) else slug,
                "context_window": window if isinstance(window, int) and not isinstance(window, bool) else 0,
                "images": isinstance(inputs, list) and "image" in inputs,
                "reasoning_levels": [name for name in names if isinstance(name, str)],
            }
        )
    return shown


def refresh_models_if_old(account: ChatGPTAccount) -> None:
    """Renew a list older than a day. A failure keeps the old one and is not an error for the caller."""

    listing = store.load_chatgpt_models(account.client_id)
    if listing is not None and 0 <= time.time() - listing.fetched_at < MODEL_LIST_MAX_AGE:
        return
    try:
        fetch_models(account)
    except (AuthError, store.AuthStoreError) as exc:
        logger.warning("%s The last known list is used.", exc)

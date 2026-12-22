"""The interactive "Sign in with ChatGPT" flow, run by ``auth login chatgpt``.

OpenAI's published flow for open-source apps: Unison registers itself under its own name (no client secret, PKCE), the
browser returns to a listener on ``127.0.0.1``, and nothing is saved until the returned identity has been verified.
Written from https://developers.openai.com/siwc/token-sharing-open-source/sign-in.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import logging
import os
import secrets
import threading
import time
import webbrowser
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import TracebackType
from typing import Any
from urllib.parse import parse_qs, urlencode, urlsplit

import httpx
import jwt

from . import session, store
from .session import AuthError, TemporaryAuthError
from .store import PLAN_SCOPE, ChatGPTAccount, auth_command

logger = logging.getLogger(__name__)

APP_NAME = "Unison MCP"
SCOPE = f"openid profile email offline_access resource.invoke {PLAN_SCOPE}"
CALLBACK_PATH = "/auth/callback"  # OpenAI allows only the port to change between sign-ins
SIGN_IN_TIME_LIMIT = 600.0
_NEW_REGISTRATION = "dynamic_agent_client"
_SAVE_LOCK_WAIT = 60.0

PRIVACY_NOTICE = """\
Before you continue

- Unison receives: your name, email address, ChatGPT account identifier and access tokens.
- Unison stores:   your email address, account identifier, access tokens, granted permissions and model list,
                   in {folder} on this computer. Only your user account can read it.
- Unison sends:    your prompts and attached files to OpenAI when you use a chatgpt/ model. The sign-in itself
                   goes only to OpenAI. The Unison project receives nothing.
- To delete it:    {logout}
- Full notice:     https://github.com/izzoa/unison-mcp-server/blob/main/docs/subscriptions.md#privacy-notice
"""


class SignInCancelledError(AuthError):
    """The user refused on OpenAI's page."""


@dataclass(frozen=True)
class SignInResult:
    account: ChatGPTAccount
    models_error: str | None = None  # why the model list could not be loaded, if it could not

    @property
    def plan_on(self) -> bool:
        return self.account.state == "ready"


# ----------------------------------------------------------------------
# One attempt
# ----------------------------------------------------------------------
def _challenge(verifier: str) -> str:
    return base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()


@dataclass(frozen=True)
class _Attempt:
    """Fresh random values that tie the callback, the code and the identity to this one sign-in."""

    state: str = field(default_factory=lambda: secrets.token_urlsafe(32), repr=False)
    nonce: str = field(default_factory=lambda: secrets.token_urlsafe(32), repr=False)
    verifier: str = field(default_factory=lambda: secrets.token_urlsafe(64), repr=False)

    def address(self, redirect_uri: str, host_id: str, saved: ChatGPTAccount | None) -> str:
        """OpenAI's sign-in address.

        OpenAI's optional account hints are left out: this address is printed and can be seen in the list of running
        programs, and one of the hints is an ID token. The user picks the account on OpenAI's page instead.
        """

        query = {
            "client_id": saved.client_id if saved else _NEW_REGISTRATION,
            "ext_agent_host_id": host_id,
            "response_type": "code",
            "redirect_uri": redirect_uri,
            "scope": SCOPE,
            "resource": session.ENDPOINTS.resource,
            "state": self.state,
            "nonce": self.nonce,
            "code_challenge_method": "S256",
            "code_challenge": _challenge(self.verifier),
        }
        if saved is None:
            query["agent_name_hint"] = APP_NAME
        elif saved.scopes and PLAN_SCOPE not in saved.scopes:
            query["prompt"] = "consent"  # the user declined before; ask again instead of repeating that answer
        return f"{session.ENDPOINTS.authorize}?{urlencode(query)}"


# ----------------------------------------------------------------------
# Local listener
# ----------------------------------------------------------------------
class _HTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = os.name != "nt"  # on Windows that option would let another program share the port

    def handle_error(self, request: Any, client_address: Any) -> None:
        """The default prints a traceback, which can contain the address with the code."""


_PAGE = """<!doctype html><html lang="en"><meta charset="utf-8"><title>Unison</title>
<body style="font:17px/1.5 system-ui,sans-serif;max-width:36em;margin:4em auto;padding:0 1em"><p>{text}</p></body></html>"""


class _Listener:
    """Accepts one callback, only on the loopback address and only for the state it was created with."""

    def __init__(self, port: int, state: str) -> None:
        self._state = state
        self._callback: dict[str, str] = {}
        self._arrived = threading.Event()
        self._guard = threading.Lock()
        listener = self

        class Handler(BaseHTTPRequestHandler):
            timeout = 15

            def log_message(self, format: str, *args: Any) -> None:
                """The default prints each address, and the callback address contains the code."""

            def do_GET(self) -> None:
                listener._handle(self)

        try:
            self._server = _HTTPServer(("127.0.0.1", port), Handler)
        except (OSError, OverflowError) as exc:
            reason = getattr(exc, "strerror", None) or "not a valid port"
            raise AuthError(f"Port {port} on this computer cannot be used ({reason}). Try another --port.") from None
        self.port: int = self._server.server_address[1]
        self.redirect_uri = f"http://127.0.0.1:{self.port}{CALLBACK_PATH}"

    def __enter__(self) -> _Listener:
        threading.Thread(target=self._server.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True).start()
        return self

    def __exit__(
        self, kind: type[BaseException] | None, value: BaseException | None, trace: TracebackType | None
    ) -> None:
        self._server.shutdown()
        self._server.server_close()

    def wait(self, time_limit: float) -> dict[str, str]:
        deadline = time.monotonic() + time_limit
        # In short steps, because Ctrl+C cannot interrupt one long wait on Windows before Python 3.14.
        while not self._arrived.wait(min(0.5, max(0.0, deadline - time.monotonic()))):
            if time.monotonic() >= deadline:
                raise AuthError(
                    f"No sign-in arrived within {time_limit / 60:.0f} minutes, so Unison stopped waiting. "
                    f"Try again with: {auth_command('login chatgpt')}"
                )
        return self._callback

    def _handle(self, request: BaseHTTPRequestHandler) -> None:
        if request.headers.get("Host") != f"127.0.0.1:{self.port}":  # a web page posing as this address
            return self._reply(request, 400, "Wrong host.")
        address = urlsplit(request.path)
        if address.path != CALLBACK_PATH:
            return self._reply(request, 404, "Not found.")
        values = parse_qs(address.query, keep_blank_values=True)
        callback = {name: found[0] for name, found in values.items()}
        if any(len(found) > 1 for found in values.values()) or not hmac.compare_digest(
            callback.get("state", "").encode(), self._state.encode()
        ):
            return self._reply(request, 400, "This is not the sign-in Unison is waiting for, so it was ignored.")
        if callback.get("iss", session.ENDPOINTS.issuer) != session.ENDPOINTS.issuer:
            return self._reply(request, 400, "This answer did not come from OpenAI, so it was ignored.")
        with self._guard:
            if self._callback:
                return self._reply(request, 400, "This sign-in was already used.")
            self._callback = callback
        try:
            self._reply(request, 200, "Unison received the answer. Close this tab and go back to the terminal.")
        finally:  # also when the browser is gone; after the reply, so that closing the listener cannot cut it off
            self._arrived.set()

    @staticmethod
    def _reply(request: BaseHTTPRequestHandler, status: int, text: str) -> None:
        body = _PAGE.format(text=text).encode()
        request.send_response(status)
        request.send_header("Content-Type", "text/html; charset=utf-8")
        request.send_header("Content-Length", str(len(body)))
        request.send_header("Cache-Control", "no-store")
        request.send_header("Referrer-Policy", "no-referrer")
        request.send_header("Content-Security-Policy", "default-src 'none'; style-src 'unsafe-inline'")
        request.end_headers()
        request.wfile.write(body)


# ----------------------------------------------------------------------
# Identity
# ----------------------------------------------------------------------
_IDENTITY_FAILURES: tuple[tuple[type[Exception], str], ...] = (
    (jwt.ExpiredSignatureError, "it has expired"),
    (jwt.InvalidIssuerError, "it was not issued by OpenAI"),
    (jwt.InvalidAudienceError, "it was issued for another app"),
    (jwt.InvalidSignatureError, "its signature is not valid"),
    (jwt.MissingRequiredClaimError, "required information is missing"),
)


def _verified_identity(client: httpx.Client, id_token: Any, client_id: str, nonce: str) -> tuple[str, str]:
    """The account identifier and email of an ID token that OpenAI signed for this registration and this attempt."""

    if not isinstance(id_token, str) or not id_token:
        raise AuthError("OpenAI returned no identity, so nothing was saved. Try again.")
    try:
        response = client.get(session.discover(client, "jwks_uri"))
    except httpx.HTTPError as exc:
        raise TemporaryAuthError(f"OpenAI's signing keys could not be loaded ({type(exc).__name__}).") from None
    try:
        keys = {key.key_id: key for key in jwt.PyJWKSet.from_dict(session.json_object(response)).keys}
        claims = jwt.decode(
            id_token,
            keys[jwt.get_unverified_header(id_token).get("kid")].key,
            algorithms=["RS256"],
            audience=client_id,
            issuer=session.ENDPOINTS.issuer,
            leeway=30,
            options={"require": ["exp", "iat", "iss", "aud", "sub"]},
        )
    except (jwt.PyJWTError, KeyError, ValueError) as exc:  # their messages can quote the token
        reason = next((text for kind, text in _IDENTITY_FAILURES if isinstance(exc, kind)), "it could not be checked")
        raise AuthError(f"The identity OpenAI returned was rejected: {reason}. Nothing was saved. Try again.") from None
    if not hmac.compare_digest(str(claims.get("nonce", "")).encode(), nonce.encode()):
        raise AuthError(
            "The identity OpenAI returned was rejected: it belongs to another sign-in attempt. Nothing was saved."
        )
    email = claims.get("email")
    return str(claims["sub"]), email if isinstance(email, str) else ""


# ----------------------------------------------------------------------
# The whole flow
# ----------------------------------------------------------------------
def _say(line: str) -> None:
    print(line, flush=True)  # the address must also appear at once when the output goes to a file or another program


_TEXT_BROWSERS = {"www-browser", "links", "elinks", "lynx", "w3m"}


def _open_browser(address: str) -> None:
    """Try to show the address. A text browser is skipped: it would take over the terminal that shows the steps."""

    try:
        browser = webbrowser.get()
        if os.path.basename(getattr(browser, "name", "")) not in _TEXT_BROWSERS:
            browser.open(address)
    except Exception as exc:  # webbrowser.Error, or whatever a custom browser setting raises
        logger.debug("No browser could be opened (%s)", type(exc).__name__)


def sign_in(
    *,
    port: int = 0,
    say: Callable[[str], None] = _say,
    open_browser: Callable[[str], object] = _open_browser,
    time_limit: float = SIGN_IN_TIME_LIMIT,
) -> SignInResult:
    """Sign in through the browser and save the result. Any failure leaves an earlier sign-in as it was."""

    try:
        saved = store.load_chatgpt()
    except store.DamagedRecordError as exc:
        say(f"{exc} This sign-in will replace it.")
        saved = None
    host_id = store.host_id()
    session.http_client().close()  # an unusable proxy setting must show before the user approves anything
    say(PRIVACY_NOTICE.format(folder=store.auth_dir(), logout=auth_command("logout chatgpt --forget")))

    attempt = _Attempt()
    with _Listener(port, attempt.state) as listener:
        redirect_uri = listener.redirect_uri
        address = attempt.address(redirect_uri, host_id, saved)
        say("Approve the request on OpenAI's page. If it does not open, open this address on this computer:\n")
        say(address)
        say(f"\nWaiting on port {listener.port} for up to {time_limit / 60:.0f} minutes. Press Ctrl+C to stop.")
        # In a thread, because some browser programs return only when they are closed.
        threading.Thread(target=open_browser, args=(address,), daemon=True).start()
        callback = listener.wait(time_limit)
    return _finish(callback, attempt, redirect_uri, saved)


def _finish(
    callback: Mapping[str, str], attempt: _Attempt, redirect_uri: str, saved: ChatGPTAccount | None
) -> SignInResult:
    if callback.get("error") == "access_denied":
        raise SignInCancelledError("Sign-in was cancelled. Nothing was changed.")
    if "error" in callback:
        code = session.error_code(dict(callback))
        raise AuthError(f"OpenAI refused the sign-in{f' ({code})' if code else ''}. Nothing was changed.")
    client_id = callback.get("client_id") or (saved.client_id if saved else "")
    if saved and client_id != saved.client_id:
        raise _other_account()
    if not client_id or client_id == _NEW_REGISTRATION or not callback.get("code"):
        raise AuthError("OpenAI's answer was incomplete, so nothing was saved. Try again.")

    form = {
        "grant_type": "authorization_code",
        "client_id": client_id,
        "code": callback["code"],
        "code_verifier": attempt.verifier,
        "redirect_uri": redirect_uri,
    }
    with session.http_client() as client:
        status, body = session.post_token(client, form)
        if status != 200:
            code = session.error_code(body)
            raise AuthError(
                f"OpenAI did not complete the sign-in (status {status}{', ' + code if code else ''}). "
                "Nothing was changed. Try again."
            )
        try:
            subject, email = _verified_identity(client, body.get("id_token"), client_id, attempt.nonce)
            if saved and subject != saved.subject:
                raise _other_account()
            granted = ChatGPTAccount(client_id, subject, email)
            account = session.with_tokens(granted, body)
            _save(account)
        except BaseException as failure:  # also Ctrl+C: a session nobody can use must not stay open
            _end_rejected_session(body, client_id, failure)
            raise

    if account.state != "ready":
        return SignInResult(account)
    try:
        session.fetch_models(account)
    except (AuthError, store.AuthStoreError) as exc:
        return SignInResult(account, models_error=str(exc))
    return SignInResult(account)


def _save(account: ChatGPTAccount) -> None:
    """The lock is held only here, never while waiting for the browser, so servers can keep renewing."""

    with store.chatgpt_lock(_SAVE_LOCK_WAIT):
        try:
            current = store.load_chatgpt()
        except store.DamagedRecordError:
            current = None
        if current and (current.client_id, current.subject) != (account.client_id, account.subject):
            raise _other_account()  # a second sign-in finished first
        store.save_chatgpt(account)


def _other_account() -> AuthError:
    return AuthError(
        "That is a different ChatGPT account or registration than the saved one, so it was not used. The saved sign-in "
        f"is unchanged. To switch accounts, first run: {auth_command('logout chatgpt --forget')}"
    )


def _end_rejected_session(body: Mapping[str, Any], client_id: str, failure: BaseException) -> None:
    refresh_token = body.get("refresh_token")
    if not isinstance(refresh_token, str) or not refresh_token:
        return
    try:
        saved = store.load_chatgpt()
    except store.AuthStoreError:
        saved = None
    if saved and saved.refresh_token == refresh_token:
        return  # it failed or was stopped just after saving, so this session is the one in use
    if not session.revoke(refresh_token, client_id, waits=(0, 1)) and isinstance(failure, AuthError):
        failure.args = (
            f"{failure} OpenAI did not confirm that the rejected session ended. "
            f"You can disconnect {APP_NAME} in {session.DISCONNECT_HINT}.",
        )

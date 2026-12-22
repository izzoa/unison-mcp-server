"""A stand-in for OpenAI's sign-in and API hosts on this machine. No test here reaches the network."""

from __future__ import annotations

import base64
import hashlib
import json
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlencode, urlsplit

import httpx
import jwt
from cryptography.hazmat.primitives.asymmetric import rsa

from utils.subscription_auth import session, store
from utils.subscription_auth.chatgpt import SCOPE

CLIENT_ID = "oaiapp_test1"
SUBJECT = "user-subject-SECRET"
EMAIL = "person@example.com"
NO_PLAN_SCOPE = "openid profile email offline_access"

_KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)
_OTHER_KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)
_JWK = {**json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(_KEY.public_key())), "kid": "k1", "use": "sig", "alg": "RS256"}


def listed(slug: str, **changes: Any) -> dict[str, Any]:
    """One entry of the account's model list, shaped like the real one."""

    levels = ["low", "medium", "high", "xhigh", "max", "ultra"]
    return {
        "slug": slug,
        "display_name": slug.upper(),
        "visibility": "list",
        "context_window": 272000,
        "max_context_window": 872000,
        "input_modalities": ["text", "image"],
        "supported_reasoning_levels": [{"effort": level, "description": ""} for level in levels],
        "default_reasoning_level": "medium",
        **changes,
    }


def sse(*events: dict[str, Any]) -> bytes:
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events).encode()


def answer_events(text: str = "Paris", **response: Any) -> list[dict[str, Any]]:
    return [
        {"type": "response.created", "response": {"id": "resp_1", "status": "in_progress"}},
        *({"type": "response.output_text.delta", "delta": part} for part in (text[:2], text[2:])),
        {
            "type": "response.completed",
            "response": {
                "id": "resp_1",
                "status": "completed",
                "model": "gpt-6-luna",
                "usage": {"input_tokens": 22, "output_tokens": 5, "total_tokens": 27},
                **response,
            },
        },
    ]


@dataclass
class FakeOpenAI:
    """Set the attributes to choose the answers; read ``requests`` for what arrived."""

    granted: str = SCOPE
    issued_client_id: str = CLIENT_ID
    subject: str = SUBJECT
    claims: dict[str, Any] = field(default_factory=dict)  # replaces identity claims; ``None`` removes one
    wrong_key: bool = False
    refresh_answers: list[tuple[int, Any]] = field(default_factory=list)  # empty: renew normally
    refresh_delay: float = 0.0
    on_revoke: Callable[[], object] = field(default=lambda: None)
    revoke_status: int = 200
    models: Any = field(default_factory=lambda: [listed("gpt-6-luna"), listed("gpt-6-sol")])
    models_status: int = 200
    responses: list[tuple[int, Any, dict[str, str]]] = field(default_factory=list)  # empty: answer "Paris"
    discovery: dict[str, str] = field(default_factory=dict)
    requests: list[tuple[str, dict[str, str], bytes]] = field(default_factory=list)
    query: dict[str, str] = field(default_factory=dict)  # of the last authorization address
    renewals: int = 0
    base: str = ""

    def sent(self, path: str) -> list[tuple[dict[str, str], bytes]]:
        return [(headers, body) for seen, headers, body in self.requests if seen == path]

    def forms(self, path: str) -> list[dict[str, str]]:
        return [{k: v[0] for k, v in parse_qs(body.decode()).items()} for _, body in self.sent(path)]

    def bodies(self) -> list[dict[str, Any]]:
        return [json.loads(body) for _, body in self.sent("/v1/responses")]

    def endpoints(self) -> session.Endpoints:
        return session.Endpoints(
            authorize=f"{self.base}/authorize",
            token=f"{self.base}/token",
            discovery=f"{self.base}/discovery",
            api=f"{self.base}/v1",
            issuer=self.base,
        )

    # -- what the browser does ------------------------------------------------
    def browse(self, start: str, **answer: str | None) -> httpx.Response:
        """Approve the request on the page at ``start``, and come back with OpenAI's answer."""

        with httpx.Client(trust_env=False) as browser:
            self.query = {k: v[0] for k, v in parse_qs(urlsplit(start).query).items()}
            back = {
                "code": "AUTH-CODE-SECRET",
                "state": self.query["state"],
                "client_id": self.issued_client_id,
                "scope": self.granted,
                **answer,
            }
            values = {k: v for k, v in back.items() if v is not None}
            return browser.get(f"{self.query['redirect_uri']}?{urlencode(values)}")

    def browser(self, **answer: str | None):
        def open_browser(address: str) -> bool:
            threading.Thread(target=self.browse, args=(address,), kwargs=answer, daemon=True).start()
            return True

        return open_browser

    # -- answers ---------------------------------------------------------------
    def identity(self, client_id: str) -> str:
        now = int(time.time())
        claims = {
            "iss": self.base,
            "aud": client_id,
            "exp": now + 600,
            "iat": now,
            "sub": self.subject,
            "email": EMAIL,
            "name": "Pat Person",
            "nonce": self.query.get("nonce"),
            **self.claims,
        }
        claims = {k: v for k, v in claims.items() if v is not None}
        return jwt.encode(claims, _OTHER_KEY if self.wrong_key else _KEY, "RS256", headers={"kid": "k1"})

    def token_answer(self, form: dict[str, str]) -> tuple[int, Any]:
        if form["resource"] != "https://api.openai.com/v1":
            return 400, {"error": "invalid_target"}
        if form["grant_type"] == "authorization_code":
            digest = hashlib.sha256(form["code_verifier"].encode()).digest()
            proof = base64.urlsafe_b64encode(digest).rstrip(b"=").decode()
            if proof != self.query["code_challenge"] or form["redirect_uri"] != self.query["redirect_uri"]:
                return 400, {"error": "invalid_grant"}
            return 200, {
                "access_token": "ACCESS-0-SECRET",
                "refresh_token": "REFRESH-0-SECRET",
                "id_token": self.identity(form["client_id"]),
                "scope": self.granted,
                "expires_in": 3600,
                "token_type": "Bearer",
            }
        time.sleep(self.refresh_delay)
        if "scope" in form:
            return 400, {"error": "invalid_scope"}
        if self.refresh_answers:
            return self.refresh_answers.pop(0)
        if form["refresh_token"] != f"REFRESH-{self.renewals}-SECRET":
            return 400, {"error": "refresh_token_reused"}
        self.renewals += 1
        return 200, {
            "access_token": f"ACCESS-{self.renewals}-SECRET",
            "refresh_token": f"REFRESH-{self.renewals}-SECRET",
            "id_token": "NEW-ID-TOKEN-SECRET",
            "scope": self.granted,
            "expires_in": 3600,
        }

    def start(self) -> ThreadingHTTPServer:
        fake, guard = self, threading.Lock()

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:
                pass

            def out(self, status: int, body: Any, headers: dict[str, str] | None = None) -> None:
                data = body if isinstance(body, bytes) else json.dumps(body).encode()
                kind = "text/event-stream" if isinstance(body, bytes) else "application/json"
                headers = {"Content-Type": kind, "Content-Length": str(len(data)), **(headers or {})}
                self.send_response(status)
                for name, value in headers.items():
                    self.send_header(name, value)
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self) -> None:
                path = urlsplit(self.path).path
                fake.requests.append((path, dict(self.headers), b""))
                if path == "/discovery":
                    known = {"jwks_uri": f"{fake.base}/jwks", "revocation_endpoint": f"{fake.base}/revoke"}
                    return self.out(200, {**known, **fake.discovery})
                if path == "/jwks":
                    return self.out(200, {"keys": [_JWK]})
                if path == "/v1/models":
                    return self.out(fake.models_status, {"models": fake.models})
                self.out(404, {})

            def do_POST(self) -> None:
                path = urlsplit(self.path).path
                body = self.rfile.read(int(self.headers["Content-Length"]))
                fake.requests.append((path, dict(self.headers), body))
                if path == "/revoke":
                    fake.on_revoke()
                    return self.out(fake.revoke_status, b"")
                if path == "/token":
                    form = {k: v[0] for k, v in parse_qs(body.decode()).items()}
                    with guard:
                        status, answer = fake.token_answer(form)
                    return self.out(status, answer)
                if fake.responses:
                    status, answer, headers = fake.responses.pop(0)
                    return self.out(status, answer, headers)
                self.out(200, sse(*answer_events()))

        class Server(ThreadingHTTPServer):
            daemon_threads = True

            def handle_error(self, *args: Any) -> None:
                pass

        server = Server(("127.0.0.1", 0), Handler)
        self.base = f"http://127.0.0.1:{server.server_address[1]}"
        threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
        return server


def account(**changes: Any) -> store.ChatGPTAccount:
    """A signed-in account whose tokens match what :class:`FakeOpenAI` expects."""

    values: dict[str, Any] = {
        "client_id": CLIENT_ID,
        "subject": SUBJECT,
        "email": EMAIL,
        "scopes": tuple(sorted(SCOPE.split())),
        "access_token": "ACCESS-0-SECRET",
        "refresh_token": "REFRESH-0-SECRET",
        "expires_at": time.time() + 3600,
    }
    return store.ChatGPTAccount(**{**values, **changes})


def save(**changes: Any) -> store.ChatGPTAccount:
    saved = account(**changes)
    store._ensure_dir()
    store.save_chatgpt(saved)
    return saved

"""``auth login chatgpt`` against a local stand-in for OpenAI (utils/subscription_auth/chatgpt.py)."""

from __future__ import annotations

import json
import logging
import os
import socket
import stat
import struct
import threading
import time
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest

from tests.fake_chatgpt import CLIENT_ID, EMAIL, NO_PLAN_SCOPE, FakeOpenAI, save
from utils.subscription_auth import chatgpt, session, store


@pytest.fixture
def openai(monkeypatch):
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.setenv(name, "127.0.0.1")
    fake = FakeOpenAI()
    server = fake.start()
    monkeypatch.setattr(session, "ENDPOINTS", fake.endpoints())
    monkeypatch.setattr(session.time, "sleep", lambda seconds: None)
    yield fake
    server.shutdown()
    server.server_close()


def sign_in(openai, *, lines=None, open_browser=None, time_limit=5, **answer):
    lines = [] if lines is None else lines
    return chatgpt.sign_in(
        say=lines.append, open_browser=open_browser or openai.browser(**answer), time_limit=time_limit
    )


def nothing_changed(openai, before) -> bool:
    return store.load_chatgpt() == before and not openai.sent("/v1/models")


# ---- first sign-in ------------------------------------------------------------
def test_the_first_sign_in_registers_unison_and_saves_the_verified_account(openai):
    result = sign_in(openai)
    assert result.plan_on and result.models_error is None
    saved = store.load_chatgpt()
    assert saved == result.account
    files = "".join(path.read_text() for path in store.auth_dir().iterdir())
    assert "Pat Person" not in files and "eyJ" not in files  # the ID token holds the name, so it is not kept
    assert (saved.client_id, saved.email, saved.refresh_token) == (CLIENT_ID, EMAIL, "REFRESH-0-SECRET")
    assert 3500 < saved.expires_at - time.time() <= 3600
    assert [m["slug"] for m in store.load_chatgpt_models(CLIENT_ID).models] == ["gpt-6-luna", "gpt-6-sol"]

    query = openai.query
    assert query["client_id"] == "dynamic_agent_client" and query["agent_name_hint"] == "Unison MCP"
    assert query["ext_agent_host_id"] == store.host_id()
    assert query["code_challenge_method"] == "S256" and query["resource"] == "https://api.openai.com/v1"
    assert set(query["scope"].split()) == set(chatgpt.SCOPE.split())
    assert urlsplit(query["redirect_uri"])[:3] == (
        "http",
        f"127.0.0.1:{urlsplit(query['redirect_uri']).port}",
        "/auth/callback",
    )
    assert not {"prompt", "id_token_hint", "login_hint", "force_reconsent"} & set(query)
    assert openai.forms("/token")[0]["client_id"] == CLIENT_ID


def test_the_privacy_notice_comes_before_the_browser(openai):
    lines, seen = [], []

    def open_browser(address):
        seen.extend(lines)
        return openai.browser()(address)

    sign_in(openai, lines=lines, open_browser=open_browser)
    notice = "\n".join(seen)
    for part in ("receives", "stores", str(store.auth_dir()), "on this computer", "To delete it", "Full notice"):
        assert part in notice


def test_codex_credentials_are_never_read(openai, monkeypatch, tmp_path):
    codex = tmp_path / ".codex"
    codex.mkdir()
    (codex / "auth.json").write_text(json.dumps({"tokens": {"access_token": "CODEX"}}))
    monkeypatch.setenv("CODEX_HOME", str(codex))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    with pytest.raises(session.NotSignedInError):
        session.access_account()
    assert "codex" not in "".join(p.read_text() for p in Path(chatgpt.__file__).parent.glob("*.py")).lower()


# ---- rejections ---------------------------------------------------------------
@pytest.mark.parametrize(
    "problem, message",
    [
        ({"wrong_key": True}, "signature"),
        ({"claims": {"iss": "https://evil.example"}}, "not issued by OpenAI"),
        ({"claims": {"aud": "oaiapp_other"}}, "another app"),
        ({"claims": {"exp": 1}}, "expired"),
        ({"claims": {"exp": None}}, "missing"),
        ({"claims": {"sub": None}}, "missing"),
        ({"claims": {"nonce": "other"}}, "another sign-in attempt"),
        ({"claims": {"nonce": None}}, "another sign-in attempt"),
    ],
)
@pytest.mark.parametrize("earlier", [False, True])
def test_an_identity_that_fails_verification_saves_nothing(openai, problem, message, earlier):
    before = save(refresh_token="OLD") if earlier else None
    for name, value in problem.items():
        setattr(openai, name, value)
    with pytest.raises(session.AuthError, match=message) as rejected:
        sign_in(openai)
    assert nothing_changed(openai, before)
    assert [f["token"] for f in openai.forms("/revoke")] == ["REFRESH-0-SECRET"]
    assert "SECRET" not in str(rejected.value) and "eyJ" not in str(rejected.value)


def test_an_unsigned_identity_is_rejected(openai, monkeypatch):
    real = openai.identity
    monkeypatch.setattr(openai, "identity", lambda client_id: real(client_id).rsplit(".", 1)[0] + ".")
    with pytest.raises(session.AuthError, match="rejected"):
        sign_in(openai)
    assert nothing_changed(openai, None)


def test_signing_keys_from_another_host_are_not_used(openai):
    openai.discovery = {"jwks_uri": "http://127.0.0.1.evil.example/jwks"}
    with pytest.raises(session.AuthError, match="unexpected host"):
        sign_in(openai)
    assert nothing_changed(openai, None)


def test_callbacks_that_do_not_belong_to_the_attempt_are_ignored(openai):
    """Each is refused without ending the attempt, and only the real one is exchanged."""

    statuses = []

    def open_browser(address):
        def attack():
            with httpx.Client(trust_env=False) as client:
                query = {k: v[0] for k, v in parse_qs(urlsplit(address).query).items()}
                back, state = query["redirect_uri"], query["state"]
                evil = "code=EVIL&client_id=oaiapp_evil"
                statuses.extend(
                    [
                        client.get(f"{back}?{evil}&state=wrong").status_code,
                        client.get(f"{back}?{evil}").status_code,
                        client.get(f"{back}?{evil}&state={state}&state={state}").status_code,
                        client.get(f"{back}?{evil}&state={state}&iss=https://evil.example").status_code,
                        client.get(f"{back}?{evil}&state={state}", headers={"Host": "evil.example"}).status_code,
                        client.get(back.replace("/auth/callback", "/other") + f"?{evil}&state={state}").status_code,
                    ]
                )
            openai.browse(address)

        pool.submit(attack)
        return True

    with ThreadPoolExecutor(1) as pool:
        assert sign_in(openai, open_browser=open_browser).plan_on
    assert statuses == [400, 400, 400, 400, 400, 404]
    assert [f["code"] for f in openai.forms("/token")] == ["AUTH-CODE-SECRET"]


@pytest.mark.parametrize("answer", [{"client_id": None}, {"client_id": "dynamic_agent_client"}, {"code": None}])
def test_an_incomplete_registration_is_not_exchanged(openai, answer):
    with pytest.raises(session.AuthError, match="incomplete"):
        sign_in(openai, **answer)
    assert openai.sent("/token") == [] and store.load_chatgpt() is None


def test_a_refused_code_changes_nothing(openai, monkeypatch):
    before = save()
    monkeypatch.setattr(openai, "token_answer", lambda form: (400, {"error": "invalid_grant"}))
    with pytest.raises(session.AuthError, match="invalid_grant"):
        sign_in(openai)
    assert nothing_changed(openai, before)


def test_cancelling_on_openais_page(openai):
    before = save()
    with pytest.raises(chatgpt.SignInCancelledError, match="cancelled"):
        sign_in(openai, code=None, error="access_denied")
    assert nothing_changed(openai, before) and openai.sent("/token") == []


def test_an_unexpected_error_from_openai(openai):
    with pytest.raises(session.AuthError, match="server_error"):
        sign_in(openai, code=None, error="server_error")
    assert openai.sent("/token") == []


def test_the_time_limit_stops_the_listener(openai):
    addresses = []
    with pytest.raises(session.AuthError, match="Try again with: .*auth login chatgpt"):
        sign_in(openai, open_browser=lambda address: addresses.append(address) or True, time_limit=0.1)
    with socket.socket() as probe:
        port = urlsplit(parse_qs(urlsplit(addresses[0]).query)["redirect_uri"][0]).port
        assert probe.connect_ex(("127.0.0.1", port)) != 0


def test_ctrl_c_after_the_exchange_ends_the_session(openai, monkeypatch):
    def interrupted(account):
        raise KeyboardInterrupt

    monkeypatch.setattr(chatgpt, "_save", interrupted)
    with pytest.raises(KeyboardInterrupt):
        sign_in(openai)
    assert len(openai.sent("/revoke")) == 1


def reset_after_callback(openai):
    """A browser that sends the callback and drops the connection at once, such as on a quick reload."""

    def open_browser(address):
        query = {k: v[0] for k, v in parse_qs(urlsplit(address).query).items()}
        openai.query = query
        back = urlsplit(query["redirect_uri"])
        with socket.create_connection((back.hostname, back.port)) as raw:
            path = f"{back.path}?code=AUTH-CODE-SECRET&client_id={CLIENT_ID}&state={query['state']}"
            raw.sendall(f"GET {path} HTTP/1.1\r\nHost: {back.netloc}\r\n\r\n".encode())
            raw.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))

    return open_browser


def test_a_browser_that_leaves_before_the_reply_does_not_lose_the_sign_in(openai, monkeypatch):
    def gone(*args):
        raise BrokenPipeError

    monkeypatch.setattr(chatgpt._Listener, "_reply", staticmethod(gone))
    assert sign_in(openai, open_browser=reset_after_callback(openai)).plan_on


@pytest.mark.parametrize("problem", [OSError(22, "Invalid argument"), KeyboardInterrupt()])
def test_a_problem_after_the_new_record_is_in_place_does_not_end_its_session(openai, monkeypatch, problem):
    save(access_token="OLD", refresh_token="OLD")
    real, folders = os.fsync, []

    def fsync(descriptor):
        if stat.S_ISDIR(os.fstat(descriptor).st_mode) and store.load_chatgpt().refresh_token != "OLD":
            folders.append(descriptor)
            if len(folders) == 1:
                raise problem
        real(descriptor)

    monkeypatch.setattr(os, "fsync", fsync)
    if isinstance(problem, OSError):  # some network folders cannot be synced; the file itself was written
        assert sign_in(openai).plan_on
    else:
        with pytest.raises(KeyboardInterrupt):
            sign_in(openai)
    assert folders and store.load_chatgpt().refresh_token == "REFRESH-0-SECRET"
    assert openai.sent("/revoke") == []


def test_a_renewal_that_is_running_cannot_overwrite_the_new_sign_in(openai, monkeypatch):
    old = save()
    at_save, held = threading.Event(), threading.Event()

    def old_renewal_fails():
        with store.chatgpt_lock(5):
            held.set()
            at_save.wait(5)
            time.sleep(0.3)  # the sign-in is waiting for the lock now
            store.save_chatgpt(old.without_session())

    real = chatgpt._save
    monkeypatch.setattr(chatgpt, "_save", lambda account: (at_save.set(), real(account)))
    renewal = threading.Thread(target=old_renewal_fails)
    renewal.start()
    held.wait(5)
    sign_in(openai)
    renewal.join()
    assert store.load_chatgpt().state == "ready"


def test_unusable_proxy_settings_are_explained_before_the_browser_opens(openai, monkeypatch):
    monkeypatch.setenv("ALL_PROXY", "socks://name:PROXY-SECRET@127.0.0.1:9")
    opened = []
    with pytest.raises(session.AuthError, match="settings of this computer.*ALL_PROXY") as failure:
        sign_in(openai, open_browser=opened.append)
    assert opened == [] and "SECRET" not in str(failure.value)


# ---- signing in again -----------------------------------------------------------
def test_signing_in_again_reuses_the_registration_and_machine(openai):
    sign_in(openai)
    host = openai.query["ext_agent_host_id"]
    assert sign_in(openai, client_id=None).plan_on  # OpenAI may leave the ID out of a repeat answer
    query = openai.query
    assert (query["client_id"], query["ext_agent_host_id"]) == (CLIENT_ID, host)
    assert not {"agent_name_hint", "prompt", "id_token_hint", "login_hint"} & set(query)


def test_another_account_is_rejected_and_its_session_ended(openai):
    before = save(refresh_token="OLD")
    openai.subject = "someone-else"
    with pytest.raises(session.AuthError, match="logout chatgpt --forget"):
        sign_in(openai)
    assert nothing_changed(openai, before) and len(openai.sent("/revoke")) == 1


def test_a_rejected_session_that_stays_open_is_reported(openai):
    save(refresh_token="OLD")
    openai.subject, openai.revoke_status = "someone-else", 500
    with pytest.raises(session.AuthError, match="(?s)--forget.*did not confirm.*disconnect Unison MCP"):
        sign_in(openai)


def test_another_registration_is_rejected_before_the_exchange(openai):
    before = save()
    with pytest.raises(session.AuthError, match="logout chatgpt --forget"):
        sign_in(openai, client_id="oaiapp_other")
    assert nothing_changed(openai, before) and openai.sent("/token") == []


def test_switching_accounts_after_forgetting(openai):
    sign_in(openai)
    host = store.host_id()
    session.sign_out(forget=True)
    openai.subject, openai.issued_client_id = "someone-else", "oaiapp_test2"
    assert sign_in(openai).account.client_id == "oaiapp_test2"
    assert openai.query["client_id"] == "dynamic_agent_client" and openai.query["ext_agent_host_id"] == host


def test_a_second_sign_in_that_finished_first_wins(openai, monkeypatch):
    real = chatgpt._verified_identity

    def other_finishes_first(*args):
        save(client_id="oaiapp_faster", subject="other")
        return real(*args)

    monkeypatch.setattr(chatgpt, "_verified_identity", other_finishes_first)
    with pytest.raises(session.AuthError, match="different ChatGPT account"):
        sign_in(openai)
    assert store.load_chatgpt().client_id == "oaiapp_faster"


def test_a_damaged_record_is_replaced(openai):
    save()
    (store.auth_dir() / store.CHATGPT_FILE).write_text("{")
    lines = []
    assert sign_in(openai, lines=lines).plan_on
    assert "damaged" in lines[0] and openai.query["client_id"] == "dynamic_agent_client"


def test_servers_can_renew_while_a_sign_in_waits(openai):
    save(expires_at=0.0)
    renewed = []

    def open_browser(address):
        renewed.append(session.access_account().access_token)
        return openai.browser()(address)

    assert sign_in(openai, open_browser=open_browser).plan_on
    assert renewed == ["ACCESS-1-SECRET"]


# ---- plan use -------------------------------------------------------------------
def test_declining_plan_use_and_turning_it_on_later(openai):
    openai.granted = NO_PLAN_SCOPE
    result = sign_in(openai)
    assert not result.plan_on and store.load_chatgpt().state == "plan_off"
    assert openai.sent("/v1/models") == []

    openai.granted = chatgpt.SCOPE
    assert sign_in(openai).plan_on
    assert openai.query["prompt"] == "consent" and openai.query["client_id"] == CLIENT_ID
    assert set(openai.query["scope"].split()) == set(chatgpt.SCOPE.split())
    assert store.load_chatgpt_models(CLIENT_ID)


def test_permission_comes_from_the_token_answer_not_from_the_callback(openai):
    openai.granted = NO_PLAN_SCOPE
    assert not sign_in(openai, scope=chatgpt.SCOPE).plan_on


def test_a_model_list_that_does_not_load_is_reported(openai):
    openai.models_status = 500
    result = sign_in(openai)
    assert result.plan_on and "model list" in result.models_error


# ---- what is shown --------------------------------------------------------------
def test_the_address_is_shown_before_a_browser_program_that_does_not_return(openai):
    """Also what someone without a browser uses, for example over SSH."""

    save()
    lines, given, closed = [], [], threading.Event()

    def open_browser(address):
        given.append(address)
        closed.wait(10)

    with ThreadPoolExecutor(1) as pool:
        waiting = pool.submit(sign_in, openai, lines=lines, open_browser=open_browser)
        deadline = time.monotonic() + 5
        while not given and time.monotonic() < deadline:
            time.sleep(0.01)
        shown = next(line for line in lines if line.startswith(openai.base))
        assert given == [shown]
        openai.browse(shown)
        assert waiting.result().plan_on
    closed.set()
    text = "\n".join(lines)
    assert f"port {urlsplit(openai.query['redirect_uri']).port}" in text
    assert "SECRET" not in text and EMAIL not in text


@pytest.mark.parametrize("name, used", [("xdg-open", True), ("/usr/bin/w3m", False), ("lynx", False)])
def test_text_browsers_do_not_take_over_the_terminal(monkeypatch, name, used):
    opened = []
    browser = SimpleNamespace(name=name, open=opened.append)
    monkeypatch.setattr(chatgpt.webbrowser, "get", lambda: browser)
    chatgpt._open_browser("http://address")
    assert bool(opened) is used


def test_no_browser_at_all(monkeypatch):
    def missing():
        raise webbrowser.Error("could not locate runnable browser")

    monkeypatch.setattr(chatgpt.webbrowser, "get", missing)
    chatgpt._open_browser("http://address")


def test_the_port_can_be_chosen_and_a_busy_one_is_explained(openai):
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        taken.listen()
        with pytest.raises(session.AuthError, match="Try another --port"):
            chatgpt.sign_in(port=taken.getsockname()[1], say=lambda line: None, open_browser=openai.browser())
    with pytest.raises(session.AuthError, match="Try another --port"):
        chatgpt.sign_in(port=70000, say=lambda line: None, open_browser=openai.browser())


def test_nothing_secret_is_logged_or_shown(openai, caplog, capfd):
    caplog.set_level(logging.DEBUG)
    caplog.set_level(logging.DEBUG, logger="httpx")  # another library may have silenced it
    lines = []
    sign_in(openai, lines=lines)
    sign_in(openai, lines=lines)
    openai.wrong_key = True
    with pytest.raises(session.AuthError):
        sign_in(openai, lines=lines)
    printed = capfd.readouterr()
    # The simulated browser runs in its own thread of this process and logs the addresses it opens; Unison does not.
    records = [r for r in caplog.records if r.threadName == "MainThread" or not r.name.startswith("http")]
    assert any(r.name.startswith("httpcore") for r in records)  # the capture works
    logged = "\n".join(caplog.handler.format(r) for r in records) + printed.out + printed.err
    for secret in ("SECRET", "eyJ", EMAIL, openai.query["state"], openai.query["nonce"]):
        assert secret not in logged
    shown = "\n".join(lines)
    assert "SECRET" not in shown and "eyJ" not in shown and EMAIL not in shown

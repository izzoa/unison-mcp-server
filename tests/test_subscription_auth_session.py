"""Renewal, sign-out and model list of the ChatGPT session (utils/subscription_auth/session.py)."""

from __future__ import annotations

import logging
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from tests.fake_chatgpt import CLIENT_ID, NO_PLAN_SCOPE, FakeOpenAI, account, listed, save
from utils.subscription_auth import session, store

EXPIRING = {"expires_at": 0.0}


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


# ---- renewal ----------------------------------------------------------------
def test_a_fresh_token_is_used_without_any_request(openai):
    saved = save()
    assert session.access_account() == saved
    assert openai.requests == []


@pytest.mark.parametrize("left", [-10, 200])
def test_access_is_renewed_shortly_before_it_expires_and_saved_before_use(openai, left):
    save(expires_at=time.time() + left)
    renewed = session.access_account()
    assert renewed.access_token == "ACCESS-1-SECRET" and renewed.refresh_token == "REFRESH-1-SECRET"
    assert store.load_chatgpt() == renewed
    assert openai.forms("/token") == [
        {
            "grant_type": "refresh_token",
            "client_id": CLIENT_ID,
            "refresh_token": "REFRESH-0-SECRET",
            "resource": "https://api.openai.com/v1",
        }
    ]


def test_callers_refused_with_the_same_token_share_one_renewal(openai):
    save()
    openai.refresh_delay = 0.2
    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(lambda _: session.access_account(rejected="ACCESS-0-SECRET"), range(8)))
    assert {r.access_token for r in results} == {"ACCESS-1-SECRET"}
    assert len(openai.sent("/token")) == 1


CHILD = """
import sys
from utils.subscription_auth import session
base = sys.argv[1]
session.ENDPOINTS = session.Endpoints(issuer=base, token=base + "/token", discovery=base + "/discovery", api=base + "/v1")
print("ready", flush=True); sys.stdin.readline()
print(session.access_account().access_token, flush=True)
"""


def test_two_processes_send_one_renewal(openai):
    save(**EXPIRING)
    openai.refresh_delay = 0.5
    run = {"stdin": subprocess.PIPE, "stdout": subprocess.PIPE, "text": True}
    children = [subprocess.Popen([sys.executable, "-c", CHILD, openai.base], **run) for _ in range(2)]
    for child in children:
        assert child.stdout.readline() == "ready\n"
    for child in children:  # both are loaded, so both find the expired token at the same time
        child.stdin.write("go\n")
        child.stdin.flush()
    assert [child.communicate(timeout=30)[0] for child in children] == ["ACCESS-1-SECRET\n"] * 2
    assert len(openai.sent("/token")) == 1


@pytest.mark.parametrize(
    "answer", [(500, {}), (503, {"detail": "down"}), (429, {}), (400, {"error": "odd"}), (200, {})]
)
def test_a_temporary_failure_keeps_the_sign_in(openai, answer):
    saved = save(**EXPIRING)
    openai.refresh_answers = [answer]
    with pytest.raises(session.TemporaryAuthError):
        session.access_account()
    assert store.load_chatgpt() == saved
    assert session.access_account().access_token == "ACCESS-1-SECRET"  # the next request simply works


def test_no_network_keeps_the_sign_in(openai, monkeypatch):
    saved = save(**EXPIRING)
    monkeypatch.setattr(session, "ENDPOINTS", session.Endpoints(token="http://127.0.0.1:9/token"))
    with pytest.raises(session.TemporaryAuthError, match="kept"):
        session.access_account()
    assert store.load_chatgpt() == saved


@pytest.mark.parametrize("code", sorted(session._SESSION_ENDED_CODES))
@pytest.mark.parametrize("shape", ["flat", "nested"])
def test_an_ended_session_clears_tokens_and_keeps_the_registration(openai, code, shape):
    save(**EXPIRING)
    openai.refresh_answers = [(400, {"error": code if shape == "flat" else {"code": code, "message": "x"}})]
    with pytest.raises(session.NotSignedInError, match="auth login chatgpt"):
        session.access_account()
    left = store.load_chatgpt()
    assert (left.access_token, left.refresh_token, left.client_id) == ("", "", CLIENT_ID)
    with pytest.raises(session.NotSignedInError, match="has ended"):
        session.access_account()
    assert len(openai.sent("/token")) == 1  # a dead token is not tried again


def test_a_removed_registration_is_explained_and_nothing_is_cleared(openai):
    saved = save(**EXPIRING)
    openai.refresh_answers = [(401, {"error": "invalid_client"})]
    with pytest.raises(session.AuthError, match="logout chatgpt --forget"):
        session.access_account()
    assert store.load_chatgpt() == saved


def test_a_busy_lock_ends_as_a_temporary_failure(openai, monkeypatch):
    save(**EXPIRING)
    monkeypatch.setattr(session, "LOCK_WAIT", 0.1)
    with store.chatgpt_lock(1), ThreadPoolExecutor(1) as pool:
        with pytest.raises(session.TemporaryAuthError, match="busy"):
            pool.submit(session.access_account).result()
    assert openai.requests == []


@pytest.mark.parametrize(
    "saved, message",
    [
        (None, "not signed in"),
        (account().signed_out(), "not signed in"),
        (account(scopes=tuple(NO_PLAN_SCOPE.split())), "plan use is off"),
        (account().without_session(), "has ended"),
    ],
)
def test_an_unusable_sign_in_says_what_to_run(openai, saved, message):
    if saved:
        with store.chatgpt_lock(1):
            store.save_chatgpt(saved)
    with pytest.raises(session.NotSignedInError, match=f"(?s){message}.*auth login chatgpt"):
        session.access_account()
    assert openai.requests == []


# ---- sign-out ---------------------------------------------------------------
def test_sign_out_revokes_first_and_keeps_the_registration(openai):
    save()
    session.fetch_models(account())
    kept = []
    openai.on_revoke = lambda: kept.append(store.load_chatgpt().refresh_token)
    assert session.sign_out() == "ended"
    assert kept == ["REFRESH-0-SECRET"]  # a crash while asking OpenAI must not lose the only copy
    assert openai.forms("/revoke") == [
        {"token": "REFRESH-0-SECRET", "token_type_hint": "refresh_token", "client_id": CLIENT_ID}
    ]
    text = "".join(p.read_text() for p in store.auth_dir().iterdir())
    assert "SECRET" not in text.replace("user-subject-SECRET", "")
    assert store.load_chatgpt().client_id == CLIENT_ID and store.load_chatgpt_models(CLIENT_ID) is None


def test_forgetting_removes_the_registration_and_keeps_the_machine(openai):
    host = store.host_id()
    save()
    assert session.sign_out(forget=True) == "ended"
    assert store.load_chatgpt() is None and store.host_id() == host


def test_an_unconfirmed_sign_out_still_clears_the_tokens(openai):
    save()
    openai.revoke_status = 503
    assert session.sign_out() == "unconfirmed"
    assert len(openai.sent("/revoke")) == 3 and store.load_chatgpt().state == "signed_out"


def test_a_revocation_address_on_another_host_gets_no_token(openai):
    save()
    openai.discovery = {"revocation_endpoint": "https://evil.example/revoke"}
    assert session.sign_out() == "unconfirmed"
    assert openai.sent("/revoke") == [] and store.load_chatgpt().state == "signed_out"


def test_signing_out_without_a_sign_in(openai):
    assert session.sign_out() == "not_signed_in" and openai.requests == []


def test_ctrl_c_while_openai_does_not_answer_still_signs_out(openai, monkeypatch):
    save()

    def stop(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(session, "revoke", stop)
    assert session.sign_out() == "unconfirmed" and store.load_chatgpt().state == "signed_out"


def test_tokens_without_a_renewable_session_are_cleared(openai):
    save(refresh_token="")
    assert session.sign_out() == "nothing_to_end"
    assert store.load_chatgpt().access_token == "" and openai.sent("/revoke") == []
    assert session.sign_out() == "not_signed_in"


def test_signing_out_removes_a_copy_left_by_a_killed_sign_in(openai):
    store.host_id()
    leftover = store.auth_dir() / f".{store.CHATGPT_FILE}.0123.tmp"
    leftover.write_text("REFRESH-SECRET")
    assert session.sign_out(forget=True) == "not_signed_in" and not leftover.exists()


@pytest.mark.parametrize("proxy", ["socks5://127.0.0.1:9", "socks://127.0.0.1:9", "http://[bad"])
def test_unusable_proxy_settings_do_not_stop_a_sign_out(openai, monkeypatch, proxy):
    save()
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(name)
    monkeypatch.setenv("ALL_PROXY", proxy)
    monkeypatch.setitem(sys.modules, "socksio", None)  # not installed with Unison
    assert session.sign_out() == "unconfirmed" and store.load_chatgpt().state == "signed_out"


def test_a_missing_certificate_file_does_not_stop_a_sign_out(openai, monkeypatch, tmp_path):
    save()
    monkeypatch.setenv("SSL_CERT_FILE", str(tmp_path / "removed.pem"))
    assert session.sign_out() == "unconfirmed" and store.load_chatgpt().state == "signed_out"


# ---- model list ----------------------------------------------------------------
def test_only_models_meant_for_display_are_kept(openai):
    openai.models = [
        listed("gpt-6-sol"),
        listed("gpt-reserve", visibility="hide"),
        listed("no-visibility", visibility=None),
        listed("bad/slug"),
        {"visibility": "list"},
        "text",
        listed("odd", context_window="big", input_modalities=None, supported_reasoning_levels=None),
    ]
    models = session.fetch_models(account()).models
    assert [m["slug"] for m in models] == ["gpt-6-sol", "odd"]
    assert models[0]["context_window"] == 272000 and models[0]["images"] is True
    assert (models[1]["context_window"], models[1]["images"], models[1]["reasoning_levels"]) == (0, False, [])
    assert store.load_chatgpt_models(CLIENT_ID).models == models


def test_an_old_list_is_loaded_again_and_a_failure_keeps_it(openai, monkeypatch):
    listing = session.fetch_models(account())
    session.refresh_models_if_old(account())
    assert len(openai.sent("/v1/models")) == 1  # still fresh

    old = store.ModelList(CLIENT_ID, time.time() - session.MODEL_LIST_MAX_AGE - 1, listing.models)
    store.save_chatgpt_models(old)
    openai.models_status = 500
    session.refresh_models_if_old(account())
    assert store.load_chatgpt_models(CLIENT_ID) == old

    openai.models_status, openai.models = 200, [listed("hidden", visibility="hide")]
    session.refresh_models_if_old(account())
    assert store.load_chatgpt_models(CLIENT_ID) == old

    openai.models_status, openai.models = 200, [listed("gpt-7")]
    session.refresh_models_if_old(account())
    assert [m["slug"] for m in store.load_chatgpt_models(CLIENT_ID).models] == ["gpt-7"]


# ---- logs ---------------------------------------------------------------------
def test_nothing_secret_is_logged_at_debug_level(openai, caplog):
    caplog.set_level(logging.DEBUG)
    caplog.set_level(logging.DEBUG, logger="httpx")  # another library may have silenced it
    shown = []
    save(**EXPIRING)
    session.fetch_models(session.access_account())
    for answer in [(500, {"error": "x"}), (400, {"error": {"code": "invalid_grant", "message": "REFRESH-9-SECRET"}})]:
        openai.refresh_answers = [answer]
        with pytest.raises(session.AuthError) as failure:
            session.access_account(rejected=store.load_chatgpt().access_token)
        shown.append(str(failure.value))
    save()
    session.sign_out(forget=True)
    assert caplog.records  # the capture works
    text = "\n".join(caplog.handler.format(r) for r in caplog.records) + "".join(shown)
    assert "SECRET" not in text and "example.com" not in text


def test_waiting_for_the_lock_does_not_need_the_same_thread_to_finish(openai):
    """Two threads of one server exclude each other like two servers do."""

    order = []

    def hold():
        with store.chatgpt_lock(5):
            order.append("in")
            threading.Event().wait(0.1)
            order.append("out")

    threads = [threading.Thread(target=hold) for _ in range(3)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert order == ["in", "out"] * 3

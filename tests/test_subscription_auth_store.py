"""Private storage of plan sign-ins (utils/subscription_auth/store.py)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.fake_chatgpt import CLIENT_ID, account, listed, save
from utils.file_utils import read_files
from utils.subscription_auth import session, store

posix_only = pytest.mark.skipif(os.name != "posix", reason="Windows uses the profile folder's permissions")
REAL_FOLDER = Path("~/.unison/auth").expanduser()


# ---- test isolation ---------------------------------------------------------
@pytest.mark.parametrize("clear", [False, True])
def test_no_test_can_reach_the_real_sign_in(monkeypatch, clear):
    if clear:
        monkeypatch.delenv(store.AUTH_DIR_ENV)
    assert REAL_FOLDER not in [store.auth_dir(), *store.auth_dir().parents]


def test_programs_started_by_tests_cannot_reach_it_either():
    code = "from utils.subscription_auth import store; print(store.auth_dir())"
    shown = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip()
    assert Path(shown) == store.auth_dir() != REAL_FOLDER


def test_the_folder_setting_must_be_a_full_path(monkeypatch):
    monkeypatch.setenv(store.AUTH_DIR_ENV, "relative/auth")
    with pytest.raises(store.AuthStoreError, match="full path"):
        store.auth_dir()


# ---- files ------------------------------------------------------------------
@posix_only
def test_files_are_private_from_the_first_moment(monkeypatch):
    modes = []
    real_replace = os.replace
    monkeypatch.setattr(os, "replace", lambda a, b: (modes.append(oct(os.stat(a).st_mode & 0o777)), real_replace(a, b)))
    old = os.umask(0)
    try:
        save()
        store.host_id()
        store.save_chatgpt_models(store.ModelList(CLIENT_ID, 1.0, ()))
        store.save_claude_acceptance(1)
    finally:
        os.umask(old)
    assert modes == ["0o600"] * 4
    assert oct(store.auth_dir().stat().st_mode & 0o777) == "0o700"
    assert all(path.stat().st_mode & 0o077 == 0 for path in store.auth_dir().iterdir())


@posix_only
@pytest.mark.parametrize("mode", [0o640, 0o604, 0o666])
def test_a_file_others_can_open_is_refused_with_the_command_that_fixes_it(mode):
    save()
    path = store.auth_dir() / store.CHATGPT_FILE
    path.chmod(mode)
    with pytest.raises(store.AuthStoreError) as refused:
        store.load_chatgpt()
    command = str(refused.value).split("Fix it with: ")[1]
    subprocess.run(command, shell=True, check=True)
    assert store.load_chatgpt() == account(expires_at=store.load_chatgpt().expires_at)


@posix_only
def test_a_folder_others_can_open_is_refused():
    save()
    store.auth_dir().chmod(0o755)
    with pytest.raises(store.AuthStoreError, match="chmod 700"):
        store.load_chatgpt()
    with pytest.raises(store.AuthStoreError, match="chmod 700"):
        store.save_chatgpt(account())
    store.auth_dir().chmod(0o700)


@pytest.mark.parametrize("failing", ["fsync", "replace"])
def test_an_interrupted_write_keeps_the_old_record_and_leaves_no_copy(monkeypatch, failing):
    before = save()

    def fail(*args):
        raise OSError(28, "No space left on device")

    with monkeypatch.context() as patch:
        patch.setattr(os, failing, fail)
        with pytest.raises(store.AuthStoreError, match="No space left"):
            store.save_chatgpt(account(access_token="OTHER"))
    assert store.load_chatgpt() == before
    assert [p.name for p in store.auth_dir().iterdir()] == [store.CHATGPT_FILE]


def test_a_copy_left_by_a_killed_process_is_removed():
    save()
    leftover = store.auth_dir() / f".{store.CHATGPT_FILE}.0123.tmp"
    leftover.write_text("REFRESH-SECRET")
    save()
    assert not leftover.exists()


@pytest.mark.parametrize(
    "content",
    [b"", b"{", b"[]", b"\xff\xfe", b'{"client_id": "x"}', b'{"client_id": "TOKEN-SECRET", "subject": 5}'],
)
def test_a_damaged_record_is_reported_without_its_content(content):
    save()
    (store.auth_dir() / store.CHATGPT_FILE).write_bytes(content)
    with pytest.raises(store.DamagedRecordError) as damaged:
        store.load_chatgpt()
    assert "SECRET" not in str(damaged.value) and store.CHATGPT_FILE in str(damaged.value)


@pytest.mark.parametrize("configured", [True, False])
def test_unisons_file_tools_cannot_read_the_sign_in(monkeypatch, tmp_path, configured):
    save()
    folder = store.auth_dir()
    if not configured:  # the usual place stays closed when another one, or an unusable one, is set
        monkeypatch.setenv(store.AUTH_DIR_ENV, "relative")
    link = tmp_path / "link.json"
    link.symlink_to(folder / store.CHATGPT_FILE)
    other_case = folder.parent / folder.name.upper() / store.CHATGPT_FILE.upper()
    for path in (folder / store.CHATGPT_FILE, folder, folder.parent, link, other_case):
        assert "SECRET" not in str(read_files([str(path)])), path
    ordinary = tmp_path / "main.py"
    ordinary.write_text("ORDINARY = 1")
    assert "ORDINARY" in str(read_files([str(ordinary)]))


# ---- records ----------------------------------------------------------------
def test_nothing_is_saved_until_something_is_written():
    assert store.load_chatgpt() is None and store.load_claude_acceptance() is None
    assert store.load_chatgpt_models(CLIENT_ID) is None
    assert not store.auth_dir().exists()


def test_the_account_round_trips_and_hides_its_secrets():
    saved = save()
    assert store.load_chatgpt() == saved
    assert "SECRET" not in repr(saved) and "example.com" not in repr(saved)


def test_the_machine_identifier_is_created_once_and_survives_forgetting():
    first = store.host_id()
    assert first.startswith("urn:uuid:") and store.host_id() == first
    save()
    store.save_chatgpt_models(store.ModelList(CLIENT_ID, 1.0, ()))
    store.forget_chatgpt()
    assert store.load_chatgpt() is None and store.load_chatgpt_models(CLIENT_ID) is None
    assert store.host_id() == first


def test_account_states():
    assert account().state == "ready"
    assert account(scopes=("openid",)).state == "plan_off"
    assert account(refresh_token="").state == "ready"
    assert account(refresh_token="", expires_at=1.0).state == "ended"
    assert account().without_session().state == "ended"
    signed_out = account().signed_out()
    assert signed_out.state == "signed_out" and signed_out.client_id == CLIENT_ID and signed_out.scopes


def test_a_model_list_belongs_to_one_registration():
    store.save_chatgpt_models(store.ModelList(CLIENT_ID, 5.0, tuple(session._shown_models([listed("gpt-6-sol")]))))
    assert store.load_chatgpt_models(CLIENT_ID).models[0]["slug"] == "gpt-6-sol"
    assert store.load_chatgpt_models("oaiapp_other") is None


def test_a_damaged_model_list_is_ignored():
    store.save_chatgpt_models(store.ModelList(CLIENT_ID, 5.0, ()))
    (store.auth_dir() / store.CHATGPT_MODELS_FILE).write_text("{")
    assert store.load_chatgpt_models(CLIENT_ID) is None


def test_unexpected_entries_in_a_model_list_are_dropped():
    good = session._shown_models([listed("gpt-6-sol")])[0]
    bad = [{"name": "x"}, {**good, "reasoning_levels": None}, {**good, "context_window": "big"}, {**good, "slug": ""}]
    store.save_chatgpt_models(store.ModelList(CLIENT_ID, 5.0, (*bad, good)))
    assert store.load_chatgpt_models(CLIENT_ID).models == (good,)


def test_the_claude_acceptance_holds_a_version_and_a_date_only():
    store.save_claude_acceptance(3)
    assert store.load_claude_acceptance() == 3
    assert set(json.loads((store.auth_dir() / store.CLAUDE_FILE).read_text())) == {"warning_version", "accepted_at"}
    store.remove_claude_acceptance()
    assert store.load_claude_acceptance() is None


def test_commands_in_messages_match_the_installation(monkeypatch):
    monkeypatch.setattr(sys, "prefix", "/home/me/project/.unison_venv")  # the tests themselves may run through uv
    monkeypatch.setattr(sys, "argv", ["/usr/local/bin/unison-mcp-server"])
    assert store.auth_command("status") == "unison-mcp-server auth status"
    monkeypatch.setattr(sys, "argv", ["server.py"])
    words = store.auth_command("status").split()
    monkeypatch.setattr(sys, "argv", ["unison-mcp-server"])
    monkeypatch.setattr(sys, "prefix", "/home/me/.cache/uv/archive-v0/abc")
    assert store.auth_command("status") == (
        "uvx --from git+https://github.com/izzoa/unison-mcp-server.git unison-mcp-server auth status"
    )
    assert words[0] == sys.executable and Path(words[1]).is_file() and words[2:] == ["auth", "status"]

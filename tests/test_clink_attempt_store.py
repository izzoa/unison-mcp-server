"""Records of clink_attempts groups: storage, keys, recovery, discard and retention.

The git work is replaced by :class:`FakeGit`, which treats ``<folder>/<id>-N`` directories as
worktrees and every file in them as a change.
"""

import json
import os
import shutil
import stat
import subprocess
import sys
import textwrap
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import pytest

from clink.attempt_store import (
    RETENTION_SECONDS,
    AttemptStore,
    Changes,
    CorruptRecordError,
    FileChange,
    GitActions,
    GroupBusyError,
    KeyTakenError,
    UnknownAttemptError,
    UnknownGroupError,
    request_fingerprint,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
TASK = "please rewrite the secret frobnicator"


def save_files(record, attempt, patch_path):
    worktree = Path(attempt.worktree)
    files = sorted(p for p in worktree.iterdir() if p.name != "ignored.log")
    ignored = ["ignored.log"] if (worktree / "ignored.log").exists() else []
    patch = None
    if files:
        text = "".join(f"{p.name}:{p.read_text()}\n" for p in files)
        patch_path.write_text(text)
        patch = str(patch_path)
    return Changes(
        patch=patch,
        files=[FileChange(p.name, 1, 0) for p in files],
        diff_bytes=patch_path.stat().st_size if patch else 0,
        ignored_files=ignored,
    )


class FakeGit:
    def __init__(self, folder):
        self.folder = folder
        self.unlisted = set()
        self.save_fails = False
        self.remove_fails = False
        self.removed = []

    def actions(self):
        return GitActions(save=self.save, list_worktrees=self.list_worktrees, remove=self.remove)

    def save(self, record, attempt, patch_path):
        if self.save_fails:
            raise RuntimeError("the repository was moved")
        return save_files(record, attempt, patch_path)

    def list_worktrees(self, record):
        return [p for p in self.folder.iterdir() if p.is_dir() and p.name not in self.unlisted]

    def remove(self, record, path):
        if self.remove_fails:
            raise RuntimeError("a file is open")
        self.removed.append(path.name)
        shutil.rmtree(path)


class Clock:
    now = 1_000_000.0

    def __call__(self):
        return self.now


@pytest.fixture
def folder(tmp_path):
    return tmp_path / "attempts"


@pytest.fixture
def git(folder):
    return FakeGit(folder)


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def store(folder, git, clock):
    return AttemptStore(folder, git.actions(), clock=clock)


def request(**changes):
    return request_fingerprint({"prompt": TASK, "attempts": ["codex", "claude"], **changes})


def create(store, key=None, fingerprint=None):
    return store.create(
        repository="/repo",
        subdirectory="",
        base_commit="abc123",
        base_tree="def456",
        include_uncommitted=False,
        attempts=[("codex", None), ("claude", "opus")],
        fingerprint=fingerprint or request(),
        key=key,
        left_out_secrets=["server.pem"],
        checkout_before={"head": "abc123", "branches": {}, "files": {}},
    )


def start(store, edits=({"a.txt": "one"}, {}), key=None):
    """A group whose worktrees exist and whose attempts are working."""

    _, run = create(store, key)
    for number, files in enumerate(edits, start=1):
        run.worktree_path(number).mkdir()
        run.start_attempt(number)
        for name, text in files.items():
            (run.worktree_path(number) / name).write_text(text)
    return run


def ended(store, edits=({"a.txt": "one"}, {"b.txt": "two"}), key=None):
    run = start(store, edits, key)
    for number in (1, 2):
        run.end_attempt(number, "completed", summary=f"did {number}")
    run.finish()
    return run.group_id


# ---------------------------------------------------------------- records


def test_record_round_trips_and_keeps_no_task_or_environment(store, folder, monkeypatch):
    monkeypatch.setenv("SOME_API_KEY", "sk-very-private-value")
    group_id = ended(store, key="my-key")

    text = (folder / f"{group_id}.json").read_text()
    assert TASK not in text and "sk-very-private-value" not in text and "my-key" not in text

    record = AttemptStore(folder, store.actions).load(group_id).record
    assert record.state == "completed"
    assert record.checkout_before == {"head": "abc123", "branches": {}, "files": {}}
    assert record.base_commit == "abc123" and record.left_out_secrets == ["server.pem"]
    first, second = record.attempts
    assert (first.cli_name, first.model, second.model) == ("codex", None, "opus")
    assert first.summary == "did 1" and first.files == [FileChange("a.txt", 1, 0)]
    assert first.patch == str(folder / f"{group_id}-1.patch")
    assert not list(folder.glob("*.tmp")) and not list(folder.glob(".*.tmp"))


@pytest.mark.skipif(os.name == "nt", reason="POSIX permissions")
def test_folder_records_locks_and_patches_are_private(store, folder):
    group_id = ended(store)

    assert stat.S_IMODE(folder.stat().st_mode) == 0o700
    for path in folder.iterdir():
        if path.is_file():
            assert stat.S_IMODE(path.stat().st_mode) == 0o600, path.name
    assert (folder / f"{group_id}-1.patch").is_file()


@pytest.mark.parametrize(
    "content",
    ["{not json", "[]", "{}", '{"group_id": 5}', None],
    ids=["syntax", "list", "empty", "type", "wrong-attempt"],
)
def test_corrupt_record_is_reported_and_left_alone(store, folder, clock, content):
    group_id = ended(store, ({}, {}), key="k")
    path = folder / f"{group_id}.json"
    if content is None:
        data = json.loads(path.read_text())
        data["attempts"][0]["files"] = "all of them"
        content = json.dumps(data)
    path.write_text(content)

    with pytest.raises(CorruptRecordError, match="damaged"):
        store.load(group_id)
    assert store.damaged() == [path]
    assert store.list_kept() == []
    assert store.find("k", request()) is None
    clock.now += 2 * RETENTION_SECONDS
    assert store.cleanup() == []
    assert path.read_text() == content


@pytest.mark.parametrize("job_id", ["00000000", "../../etc", "", "XYZ"])
def test_unknown_group(store, job_id):
    ended(store)
    with pytest.raises(UnknownGroupError):
        store.load(job_id)


# ---------------------------------------------------------------- keys


def test_repeated_key_returns_the_group_also_after_a_restart(store, folder, git):
    record, run = create(store, key="k")
    again, second = create(store, key="k")
    assert second is None and again.group_id == record.group_id
    run.close()

    restarted = AttemptStore(folder, git.actions())
    assert restarted.find("k", request()).group_id == record.group_id
    assert create(restarted, key="k")[1] is None
    assert len(list(folder.glob("*.json"))) == 1


def test_key_reused_for_another_task_is_refused(store):
    create(store, key="k")
    with pytest.raises(KeyTakenError, match="already taken"):
        create(store, key="k", fingerprint=request(prompt="something else"))
    with pytest.raises(KeyTakenError):
        store.find("k", request(include_uncommitted=True))


def test_two_stores_racing_on_one_key_start_one_group(folder, git):
    stores = [AttemptStore(folder, git.actions()) for _ in range(4)]
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(lambda s: create(s, key="same"), stores))

    assert len({record.group_id for record, _ in results}) == 1
    assert sum(run is not None for _, run in results) == 1


RACER = """
    import sys, time
    from pathlib import Path
    from clink.attempt_store import AttemptStore, GitActions

    folder, go = Path(sys.argv[1]), Path(sys.argv[2])
    store = AttemptStore(folder, GitActions(None, None, None))
    print("ready", flush=True)
    while not go.exists():
        time.sleep(0.01)
    record, run = store.create(
        repository="/repo", subdirectory="", base_commit="c", base_tree="t", include_uncommitted=False,
        attempts=[("codex", None), ("claude", None)], fingerprint="f", key="same",
    )
    print(record.group_id, "new" if run else "old", flush=True)
"""


def child(code, *args):
    return subprocess.Popen(
        [sys.executable, "-c", textwrap.dedent(code), *map(str, args)],
        cwd=REPO_ROOT,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )


def test_two_processes_starting_with_the_same_key(tmp_path, folder):
    go = tmp_path / "go"
    processes = [child(RACER, folder, go) for _ in range(2)]
    try:
        for process in processes:
            assert process.stdout.readline().strip() == "ready"
        go.touch()
        answers = [process.communicate(timeout=60)[0].split() for process in processes]
    finally:
        for process in processes:
            process.kill()
            process.wait()

    assert answers[0][0] == answers[1][0]
    assert sorted(a[1] for a in answers) == ["new", "old"]
    assert len(list(folder.glob("*.json"))) == 1


# ---------------------------------------------------------------- group states


def test_running_here(store):
    run = start(store)
    group = store.load(run.group_id)
    assert group.here and not group.elsewhere and group.record.state == "running"


def test_failed_and_cancelled_attempts(store):
    run = start(store, ({"a": "1"}, {"b": "2"}))
    run.end_attempt(1, "failed", error="timed out")
    with pytest.raises(ValueError):
        run.finish()
    run.end_attempt(2, "cancelled")
    run.finish("cancelled", warnings=["the checkout changed"])

    record = store.load(run.group_id).record
    assert record.state == "cancelled" and record.warnings == ["the checkout changed"]
    assert record.attempts[0].error == "timed out" and record.attempts[0].patch
    assert all(a.worktree_present for a in record.attempts)


def test_abandon_forgets_the_group(store, folder):
    _, run = create(store, key="k")
    run.abandon()
    assert store.find("k", request()) is None
    assert not list(folder.glob("*.json"))
    assert create(store, key="k")[1] is not None


def test_save_skipped_at_shutdown_is_done_by_the_next_load(store, folder, git):
    run = start(store, ({"a": "1"}, {}))
    run.end_attempt(1, "cancelled", save=False)
    run.close()
    assert not list(folder.glob("*.patch"))

    record = AttemptStore(folder, git.actions()).load(run.group_id).record
    assert record.state == "interrupted"
    assert [a.state for a in record.attempts] == ["cancelled", "interrupted"]
    assert Path(record.attempts[0].patch).read_text() == "a:1\n"
    assert not record.attempts[1].worktree_present


def test_folder_a_patch_cannot_hold_keeps_the_worktree(store, git):
    git.save = lambda record, attempt, patch_path: Changes(unsaved=["vendor/lib"])
    store.actions = git.actions()
    group_id = ended(store)

    for attempt in store.load(group_id).record.attempts:
        assert attempt.unsaved == ["vendor/lib"] and attempt.worktree_present


def test_failed_save_keeps_the_worktree(store, git):
    git.save_fails = True
    run = start(store, ({"a": "1"}, {}))
    for number in (1, 2):
        run.end_attempt(number, "completed")
    run.finish()

    for attempt in store.load(run.group_id).record.attempts:
        assert attempt.save_error == "the repository was moved"
        assert attempt.worktree_present and Path(attempt.worktree).is_dir()
        assert not attempt.unchanged


# ---------------------------------------------------------------- recovery


HOLDER = """
    import sys, time
    from pathlib import Path
    from clink.attempt_store import AttemptStore, GitActions

    store = AttemptStore(Path(sys.argv[1]), GitActions(None, None, None))
    _, run = store.create(
        repository="/repo", subdirectory="", base_commit="c", base_tree="t", include_uncommitted=False,
        attempts=[("codex", None), ("claude", None)], fingerprint="f",
    )
    for number in (1, 2):
        run.worktree_path(number).mkdir()
        run.start_attempt(number)
    (run.worktree_path(1) / "work.txt").write_text("half done")
    print(run.group_id, flush=True)
    sys.stdin.readline()
"""


def test_killed_server_leaves_an_interrupted_group_with_saved_changes(store, folder, git):
    process = child(HOLDER, folder)
    try:
        group_id = process.stdout.readline().strip()

        elsewhere = store.load(group_id)
        assert elsewhere.elsewhere and elsewhere.record.state == "running"
        assert [g.elsewhere for g in store.list_kept()] == [True]
        with pytest.raises(GroupBusyError):
            store.discard(group_id, [1])
        assert store.cleanup() == []
        assert not list(folder.glob("*.patch"))
    finally:
        process.kill()
        process.wait()

    before = (folder / f"{group_id}.json").read_text()
    assert [g.record.state for g in store.list_kept()] == ["interrupted"]
    assert (folder / f"{group_id}.json").read_text() == before  # listing changes nothing

    group = store.load(group_id)
    assert not group.elsewhere
    assert group.record.state == "interrupted"
    first, second = group.record.attempts
    assert first.state == second.state == "interrupted"
    assert first.saved_at is not None
    assert Path(first.patch).read_text() == "work.txt:half done\n"
    assert first.worktree_present
    assert not second.worktree_present and git.removed == [f"{group_id}-2"]


def test_crash_while_preparing(store, folder, git):
    _, run = create(store)
    run.close()  # no worktree was made
    record = AttemptStore(folder, git.actions()).load(run.group_id).record
    assert record.state == "interrupted"
    assert not any(a.worktree_present for a in record.attempts)
    assert record.released_at is not None


# ---------------------------------------------------------------- automatic removal and discard


def test_unchanged_worktree_is_removed_when_the_attempt_ends(store, git):
    run = start(store, ({}, {"ignored.log": "x"}))
    run.end_attempt(1, "completed")
    assert git.removed == [f"{run.group_id}-1"]
    assert run.record.attempts[0].unchanged and not run.record.attempts[0].worktree_present

    run.end_attempt(2, "completed")
    second = run.record.attempts[1]
    assert second.worktree_present and second.ignored_files == ["ignored.log"]


def test_unchanged_worktree_git_does_not_list_is_kept(store, git):
    run = start(store, ({}, {}))
    git.unlisted.add(f"{run.group_id}-1")
    run.end_attempt(1, "completed")
    assert run.worktree_path(1).is_dir() and run.record.attempts[0].worktree_present


def test_discard_one_attempt_saves_later_edits_first(store):
    group_id = ended(store, ({"a": "1", "ignored.log": "x"}, {"b": "2"}))
    record = store.load(group_id).record
    (Path(record.attempts[0].worktree) / "later").write_text("edit")

    [result] = store.discard(group_id, [1])

    assert result.removed and result.ignored_files == ["ignored.log"]
    assert "later:edit" in Path(result.patch).read_text()
    record = store.load(group_id).record
    assert record.attempts[0].discarded_at and not Path(record.attempts[0].worktree).exists()
    assert record.attempts[1].worktree_present and Path(record.attempts[1].worktree).is_dir()
    assert record.released_at is None

    [again] = store.discard(group_id, [1])
    assert not again.removed and "already" in again.note and again.patch == result.patch


def test_discard_keeps_a_worktree_it_cannot_save(store, git):
    group_id = ended(store)
    git.save_fails = True
    [result] = store.discard(group_id, [1])
    assert not result.removed and "moved" in result.note
    assert Path(store.load(group_id).record.attempts[0].worktree).is_dir()

    git.save_fails = False
    assert store.discard(group_id, [1])[0].removed


def test_failed_removal_can_be_repeated(store, git):
    group_id = ended(store)
    git.remove_fails = True
    [result] = store.discard(group_id, [1])
    assert not result.removed and "a file is open" in result.note
    assert store.load(group_id).record.attempts[0].worktree_present

    git.remove_fails = False
    assert store.discard(group_id, [1])[0].removed


def test_discard_refuses_a_path_git_does_not_list(store, git):
    group_id = ended(store)
    git.unlisted.add(f"{group_id}-1")
    [result] = store.discard(group_id, [1])
    assert not result.removed and "does not list" in result.note
    assert git.removed == []


def test_discard_refuses_a_path_outside_the_folder(store, folder, git, tmp_path):
    group_id = ended(store)
    outside = tmp_path / f"{group_id}-1"
    outside.mkdir()
    (outside / "precious").write_text("keep")
    path = folder / f"{group_id}.json"
    data = json.loads(path.read_text())
    data["attempts"][0]["worktree"] = str(outside)
    path.write_text(json.dumps(data))
    git.list_worktrees = lambda record: [outside]
    store = AttemptStore(folder, git.actions())

    [result] = store.discard(group_id, [1])

    assert not result.removed and "will not remove" in result.note
    assert (outside / "precious").read_text() == "keep" and git.removed == []


@pytest.mark.skipif(os.name == "nt", reason="symlinks need privileges on Windows")
def test_discard_refuses_a_symlink(store, git, tmp_path):
    group_id = ended(store)
    worktree = Path(store.load(group_id).record.attempts[0].worktree)
    shutil.rmtree(worktree)
    (tmp_path / "elsewhere").mkdir()
    worktree.symlink_to(tmp_path / "elsewhere")

    [result] = store.discard(group_id, [1])

    assert not result.removed and (tmp_path / "elsewhere").is_dir() and git.removed == []


def test_discard_with_an_unknown_number_removes_nothing(store, git):
    group_id = ended(store)
    with pytest.raises(UnknownAttemptError, match="1 to 2"):
        store.discard(group_id, [1, 3])
    assert git.removed == []


def test_discard_while_running_is_refused(store, folder, git):
    run = start(store)
    for other in (store, AttemptStore(folder, git.actions())):
        with pytest.raises(GroupBusyError):
            other.discard(run.group_id, [1])
    assert run.worktree_path(1).is_dir()


# ---------------------------------------------------------------- listing and retention


def test_list_shows_only_groups_with_a_worktree(store, clock):
    kept = ended(store)
    clock.now += 1
    ended(store, ({}, {}))
    assert [g.record.group_id for g in store.list_kept()] == [kept]
    store.discard(kept, [1, 2])
    assert store.list_kept() == []


def test_discarded_group_survives_a_week_and_goes_after_thirty_days(store, folder, clock):
    group_id = ended(store)
    clock.now += 365 * 86400
    store.discard(group_id, [1, 2])  # retention counts from the discard, not the start

    clock.now += 7 * 86400
    assert store.cleanup() == []
    record = store.load(group_id).record
    assert Path(record.attempts[0].patch).is_file()

    clock.now += RETENTION_SECONDS
    assert store.cleanup() == [group_id]
    assert not list(folder.glob(f"{group_id}*"))


def test_group_without_changes_is_cleaned_up(store, clock):
    group_id = ended(store, ({}, {}))
    clock.now += RETENTION_SECONDS - 1
    assert store.cleanup() == []
    clock.now += 1
    assert store.cleanup() == [group_id]


def test_old_group_that_was_never_discarded_stays(store, folder, git, clock):
    group_id = ended(store, ({"a": "1"}, {}))
    clock.now += 365 * 86400
    assert store.cleanup() == []
    assert (folder / f"{group_id}-1").is_dir() and (folder / f"{group_id}-1.patch").is_file()
    assert git.removed == [f"{group_id}-2"]


def test_worktree_removed_by_hand_starts_the_thirty_days(store, clock):
    group_id = ended(store)
    for attempt in store.load(group_id).record.attempts:
        shutil.rmtree(attempt.worktree)
    clock.now += 365 * 86400
    assert store.cleanup() == []
    clock.now += RETENTION_SECONDS
    assert store.cleanup() == [group_id]


def test_attempts_ending_together_are_all_recorded(store):
    run = start(store, ({"a": "1"}, {"b": "2"}))
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(lambda n: run.end_attempt(n, "completed", summary=str(n)), (1, 2)))
    run.finish()
    assert [a.summary for a in store.load(run.group_id).record.attempts] == ["1", "2"]


# ---------------------------------------------------------------- removals that stop halfway, and odd records


class Stopped(RuntimeError):
    code = "git_timeout"


@pytest.mark.parametrize("how", ["unlisted", "timeout", "left behind"])
def test_a_half_removed_worktree_keeps_its_patch_and_can_be_discarded_again(store, git, folder, how):
    group_id = ended(store)
    worktree = folder / f"{group_id}-1"
    good = (folder / f"{group_id}-1.patch").read_text()

    def halfway(record, path):
        (path / "a.txt").unlink()
        if how == "left behind":
            return
        if how == "timeout":
            raise Stopped("git worktree did not finish")
        git.unlisted.add(path.name)  # what git does when it cannot delete everything
        raise RuntimeError("Permission denied")

    store = AttemptStore(folder, GitActions(git.save, git.list_worktrees, halfway))
    [result] = store.discard(group_id, [1])
    assert not result.removed and "discard again" in result.note

    store = AttemptStore(folder, GitActions(git.save, git.list_worktrees, git.remove))
    [result] = store.discard(group_id, [1])

    assert result.removed and not worktree.exists()
    assert Path(result.patch).read_text() == good


def test_a_refused_removal_still_saves_later_edits_next_time(store, git, folder):
    group_id = ended(store)
    git.remove_fails = True  # as for a locked worktree: nothing was deleted
    [result] = store.discard(group_id, [1])
    assert "discard again" not in result.note

    git.remove_fails = False
    (folder / f"{group_id}-1" / "later").write_text("edit")
    [result] = store.discard(group_id, [1])
    assert result.removed and "later:edit" in Path(result.patch).read_text()


def test_a_server_killed_while_removing_does_not_save_what_is_left(store, git, folder):
    group_id = ended(store)

    def killed(record, path):
        (path / "a.txt").unlink()
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        AttemptStore(folder, GitActions(git.save, git.list_worktrees, killed)).discard(group_id, [1])

    [result] = AttemptStore(folder, git.actions()).discard(group_id, [1])
    assert result.removed and "a.txt:one" in Path(result.patch).read_text()


@pytest.mark.parametrize("how", ["dies", "discards"])
def test_a_copy_no_cli_ran_in_is_never_saved_as_a_patch(store, folder, git, how):
    _, run = create(store)
    for number in (1, 2):
        run.worktree_path(number).mkdir()
    run.close()  # the server died while the worktrees were being filled
    later = AttemptStore(folder, git.actions())
    if how == "dies":
        later.load(run.group_id)
    else:
        later.discard(run.group_id, [1, 2])

    record = later.load(run.group_id).record
    assert [a.patch for a in record.attempts] == [None, None]
    assert not list(folder.glob("*.patch")) and not list(folder.glob(f"{run.group_id}-*"))


def test_a_record_cannot_point_at_another_patch(store, folder, git, tmp_path):
    group_id = ended(store)
    path = folder / f"{group_id}.json"
    data = json.loads(path.read_text())
    data["attempts"][0]["patch"] = str(tmp_path / "private")
    path.write_text(json.dumps(data))

    record = AttemptStore(folder, git.actions()).load(group_id).record

    assert record.attempts[0].patch == str(folder / f"{group_id}-1.patch")


@pytest.mark.skipif(os.name == "nt", reason="needs symlinks")
def test_a_link_in_place_of_a_worktree_is_not_read(store, folder, git, tmp_path):
    run = start(store)
    theirs = tmp_path / "theirs"
    theirs.mkdir()
    (theirs / "private").write_text("mine")
    shutil.rmtree(run.worktree_path(1))
    run.worktree_path(1).symlink_to(theirs)

    attempt = run.end_attempt(1, "completed")

    assert attempt.patch is None and "will not read it" in attempt.save_error
    assert (theirs / "private").read_text() == "mine"


def test_an_attempt_is_marked_saved_only_with_its_whole_result(store, git):
    run = start(store)
    seen = []

    class Files(list):
        def __iter__(self):
            seen.append(run.record.attempts[0].saved_at)
            return super().__iter__()

    def save(record, attempt, patch_path):
        changes = save_files(record, attempt, patch_path)
        changes.files = Files(changes.files)
        return changes

    store.actions = GitActions(save, git.list_worktrees, git.remove)
    run.end_attempt(1, "completed")

    assert seen[0] is None and run.record.attempts[0].saved_at is not None


def test_a_crashed_group_is_compared_with_the_checkout_once(store, folder, git):
    compared = []
    actions = replace(git.actions(), compare=lambda record: compared.append(record.checkout_before) or ["changed"])
    run = start(store)
    run.close()  # the server stopped

    later = AttemptStore(folder, actions)
    assert later.load(run.group_id).record.warnings == ["changed"]
    assert later.load(run.group_id).record.warnings == ["changed"]
    assert compared == [{"head": "abc123", "branches": {}, "files": {}}]


def test_read_only_leftovers_of_a_half_removal_are_deleted(store, folder, git, monkeypatch):
    run = start(store)
    for number in (1, 2):
        run.end_attempt(number, "completed")
    run.finish()
    worktree = folder / f"{run.group_id}-1"
    (worktree / "locked").write_text("x")

    def half(record, path):
        git.unlisted.add(path.name)
        raise RuntimeError("a file is open")

    broken = AttemptStore(folder, replace(git.actions(), remove=half))
    assert not broken.discard(run.group_id, [1])[0].removed
    os.chmod(worktree / "locked", stat.S_IRUSR)
    real = os.unlink

    def like_windows(path, *, dir_fd=None):
        if not os.stat(path, dir_fd=dir_fd, follow_symlinks=False).st_mode & stat.S_IWUSR:
            raise PermissionError(13, "Access is denied", str(path))
        real(path, dir_fd=dir_fd)

    monkeypatch.setattr(os, "unlink", like_windows)

    result = store.discard(run.group_id, [1])[0]

    assert result.removed, result.note
    assert not worktree.exists()


@pytest.mark.skipif(os.name != "posix" or os.geteuid() == 0, reason="needs folder permissions that bind")
@pytest.mark.parametrize("mode", [0o000, 0o500], ids=["unreadable", "read-only"])
def test_leftovers_in_a_folder_without_permissions_are_deleted(store, folder, git, tmp_path, mode):
    """For example a module cache a CLI left in its worktree."""

    run = start(store)
    for number in (1, 2):
        run.end_attempt(number, "completed")
    run.finish()
    worktree = folder / f"{run.group_id}-1"

    def half(record, path):
        git.unlisted.add(path.name)
        raise RuntimeError("a file is open")

    broken = AttemptStore(folder, replace(git.actions(), remove=half))
    assert not broken.discard(run.group_id, [1])[0].removed
    (worktree / "cache" / "deep").mkdir(parents=True)
    (worktree / "cache" / "deep" / "file").write_text("x")
    outside = tmp_path / "outside"
    outside.mkdir()
    outside.chmod(0o500)
    (worktree / "link").symlink_to(outside, target_is_directory=True)
    (worktree / "cache").chmod(mode)
    try:
        result = store.discard(run.group_id, [1])[0]

        assert result.removed, result.note
        assert not worktree.exists()
        assert stat.S_IMODE(outside.stat().st_mode) == 0o500  # a linked folder is left as it was
    finally:
        outside.chmod(0o700)
        if (worktree / "cache").exists():
            (worktree / "cache").chmod(0o700)

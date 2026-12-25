"""Records of ``clink_attempts`` groups, so results and worktrees survive a restart.

Everything lives flat in the attempts folder, which the caller names::

    <id>.json       record
    <id>.lock       held while the group runs (or is being changed)
    <id>-1/         worktree of attempt 1 (created by the caller)
    <id>-1.patch    its changes (written by the caller's ``save`` action)

Only the holder of a group's lock writes its record. The system releases a lock when its process
dies, so a free lock with an unfinished record means the server stopped.

A record holds no task text and no environment value: a request is kept only as a fingerprint.
This module runs no git. Saving, listing and removing worktrees come from :class:`GitActions`.
Every call here blocks, so keep it off the event loop.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import secrets
import shutil
import stat
import sys
import threading
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from types import NoneType, UnionType
from typing import Any, Union, get_args, get_origin, get_type_hints

from filelock import FileLock, Timeout

logger = logging.getLogger(__name__)

#: How long patches and results stay once no worktree of a group is left.
RETENTION_SECONDS = 30 * 24 * 3600.0

_STORE_LOCK = ".store.lock"
_STORE_LOCK_TIMEOUT = 30.0
_GROUP_ID = re.compile(r"[0-9a-f]{8}")

# Attempt states: pending, running, then one of the last four.
_UNENDED = frozenset({"pending", "running"})
ENDED_STATES = frozenset({"completed", "failed", "cancelled", "interrupted"})


class AttemptStoreError(Exception):
    """A request the store cannot carry out. The message is fit to show to the caller."""


class UnknownGroupError(AttemptStoreError):
    pass


class CorruptRecordError(AttemptStoreError):
    pass


class KeyTakenError(AttemptStoreError):
    pass


class GroupBusyError(AttemptStoreError):
    pass


class UnknownAttemptError(AttemptStoreError):
    pass


@dataclass
class FileChange:
    path: str
    added: int | None = None  # None for a binary file
    removed: int | None = None
    status: str = "M"  # git's letter: A, M, D or T


@dataclass
class Changes:
    """What the ``save`` action found in one worktree."""

    patch: str | None = None
    files: list[FileChange] = field(default_factory=list)
    diff_bytes: int = 0
    ignored_files: list[str] = field(default_factory=list)
    new_commits: bool = False
    #: Folders whose content a patch cannot hold.
    unsaved: list[str] = field(default_factory=list)

    @property
    def unchanged(self) -> bool:
        return not (self.files or self.diff_bytes or self.ignored_files or self.new_commits or self.unsaved)


@dataclass
class AttemptRecord:
    number: int
    cli_name: str
    model: str | None
    worktree: str
    state: str = "pending"
    started_at: float | None = None
    finished_at: float | None = None
    summary: str = ""
    error: str | None = None
    #: False once the worktree was removed, whether discarded, unchanged or gone.
    worktree_present: bool = True
    discarded_at: float | None = None
    saved_at: float | None = None
    save_error: str | None = None
    patch: str | None = None
    files: list[FileChange] = field(default_factory=list)
    diff_bytes: int = 0
    ignored_files: list[str] = field(default_factory=list)
    new_commits: bool = False
    unsaved: list[str] = field(default_factory=list)
    #: A removal deleted some of the worktree. What is left is never saved again: it would replace the good patch.
    partly_removed: bool = False

    @property
    def unchanged(self) -> bool:
        """Saved successfully and found to hold nothing new."""

        return self.saved_at is not None and self.save_error is None and self.changes().unchanged

    def changes(self) -> Changes:
        return Changes(self.patch, self.files, self.diff_bytes, self.ignored_files, self.new_commits, self.unsaved)


@dataclass
class GroupRecord:
    group_id: str
    repository: str
    subdirectory: str
    base_commit: str
    base_tree: str
    include_uncommitted: bool
    fingerprint: str
    created_at: float
    attempts: list[AttemptRecord]
    key_hash: str | None = None
    state: str = "running"  # running, completed, cancelled or interrupted
    finished_at: float | None = None
    #: When the last worktree went away; retention counts from here.
    released_at: float | None = None
    left_out_uncommitted: list[str] = field(default_factory=list)
    left_out_secrets: list[str] = field(default_factory=list)
    left_out_repositories: list[str] = field(default_factory=list)
    #: The user's checkout at the start (paths and fingerprints), to compare with at the end. A run that did not
    #: reach its end is compared when it is next read, and this is then cleared.
    checkout_before: dict[str, Any] | None = None
    submodules: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    #: The repository's common git directory, which stays when a linked checkout is removed.
    git_dir: str = ""

    def attempt(self, number: int) -> AttemptRecord:
        for attempt in self.attempts:
            if attempt.number == number:
                return attempt
        raise UnknownAttemptError(
            f"Group {self.group_id} has no attempt {number}; it has attempts 1 to {len(self.attempts)}."
        )


@dataclass(frozen=True)
class GitActions:
    """The git work the store needs. Each may raise; its message is shown to the caller."""

    #: Save the worktree's changes since the base as ``patch_path`` and describe them.
    save: Callable[[GroupRecord, AttemptRecord, Path], Changes]
    #: The worktrees git lists for the group's repository.
    list_worktrees: Callable[[GroupRecord], Iterable[Path]]
    #: Remove one worktree of the group's repository, with whatever it contains.
    remove: Callable[[GroupRecord, Path], None]
    #: Warnings about how the user's checkout differs from ``checkout_before``, for a run that did not reach its end.
    compare: Callable[[GroupRecord], list[str]] = lambda record: []


@dataclass
class StoredGroup:
    record: GroupRecord
    #: Another server holds the group's lock and the record is unfinished.
    elsewhere: bool = False
    #: This store holds it: it is running here.
    here: bool = False


@dataclass
class DiscardResult:
    number: int
    removed: bool
    patch: str | None
    ignored_files: list[str]
    #: Why the worktree was kept, or a note that it was already gone.
    note: str | None = None


def request_fingerprint(request: Mapping[str, Any]) -> str:
    """A digest of what a start asked for, so a reused key can be told apart without keeping the task."""

    text = json.dumps(request, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()


def _key_hash(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8", "surrogatepass")).hexdigest()


class GroupRun:
    """The running group this server holds. Attempts may end from different threads."""

    def __init__(self, store: AttemptStore, record: GroupRecord, lock: FileLock) -> None:
        self.record = record
        self._store = store
        self._lock = lock
        self._mutex = threading.RLock()
        self._open = True

    @property
    def group_id(self) -> str:
        return self.record.group_id

    def worktree_path(self, number: int) -> Path:
        return Path(self.record.attempt(number).worktree)

    def patch_path(self, number: int) -> Path:
        return self._store.patch_path(self.group_id, number)

    def start_attempt(self, number: int) -> None:
        with self._mutex:
            attempt = self.record.attempt(number)
            attempt.state, attempt.started_at = "running", self._store.clock()
            self._write()

    def end_attempt(
        self,
        number: int,
        state: str,
        *,
        summary: str = "",
        error: str | None = None,
        save: bool = True,
    ) -> AttemptRecord:
        """Record how an attempt ended, save its changes and remove its worktree if nothing is new.

        ``save=False`` (server shutdown) leaves the saving to the next call that loads the group.
        """

        if state not in ENDED_STATES:
            raise ValueError(f"not an ended state: {state}")
        with self._mutex:
            attempt = self.record.attempt(number)
            attempt.state, attempt.finished_at = state, self._store.clock()
            attempt.summary, attempt.error = summary, error
            self._write()
        if save:
            # git runs outside the mutex so that the attempts do not wait for each other.
            self._store._settle(self.record, attempt)
            with self._mutex:
                self._write()
        return attempt

    def finish(self, state: str = "completed", warnings: Sequence[str] = ()) -> None:
        """End the group and release its lock. Every attempt must have ended."""

        with self._mutex:
            if any(a.state in _UNENDED for a in self.record.attempts):
                raise ValueError("an attempt has not ended")
            self.record.state, self.record.finished_at = state, self._store.clock()
            self.record.warnings.extend(warnings)
            self._store._mark_released(self.record)
            try:
                self._write()
            finally:
                self.close()

    def abandon(self) -> None:
        """No CLI was started: forget the group. The caller removes any worktree it created."""

        with self._mutex:
            try:
                self._store._delete_files(self.record)
            finally:
                self.close()

    def close(self) -> None:
        """Release the lock. An unfinished record then reads as interrupted."""

        with self._mutex:
            if self._open:
                self._open = False
                self._store._held.pop(self.group_id, None)
                self._lock.release()

    def _write(self) -> None:
        if self._open:
            self._store._write(self.record)


class AttemptStore:
    def __init__(
        self,
        folder: Path,
        actions: GitActions,
        *,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.folder = Path(folder)
        self.actions = actions
        self.clock = clock
        self._held: dict[str, GroupRun] = {}

    # ------------------------------------------------------------------ paths

    def worktree_path(self, group_id: str, number: int) -> Path:
        return self.folder / f"{group_id}-{number}"

    def patch_path(self, group_id: str, number: int) -> Path:
        return self.folder / f"{group_id}-{number}.patch"

    def _record_path(self, group_id: str) -> Path:
        return self.folder / f"{group_id}.json"

    # ------------------------------------------------------------------ starting

    def find(self, key: str, fingerprint: str) -> GroupRecord | None:
        """The group a key belongs to, or ``None``. A different request under the key is refused."""

        wanted = _key_hash(key)
        for record in self._records():
            if record.key_hash == wanted:
                if record.fingerprint != fingerprint:
                    raise KeyTakenError(
                        f"The idempotency_key is already taken by group {record.group_id}, "
                        "which was started with a different request. Use a new key."
                    )
                return record
        return None

    def create(
        self,
        *,
        repository: str,
        subdirectory: str,
        base_commit: str,
        base_tree: str,
        include_uncommitted: bool,
        attempts: Sequence[tuple[str, str | None]],
        fingerprint: str,
        key: str | None = None,
        left_out_uncommitted: Sequence[str] = (),
        left_out_secrets: Sequence[str] = (),
        left_out_repositories: Sequence[str] = (),
        checkout_before: Mapping[str, Any] | None = None,
        submodules: Sequence[str] = (),
        group_id: str | None = None,
        git_dir: str = "",
    ) -> tuple[GroupRecord, GroupRun | None]:
        """Record a new group and hold its lock, before any worktree or CLI exists.

        When ``key`` already belongs to the same request, that group is returned with no run.
        ``group_id`` is one :meth:`new_id` gave the caller before the group could be recorded.
        """

        self._ensure_folder()
        store_lock = FileLock(str(self.folder / _STORE_LOCK), mode=0o600, thread_local=False)
        try:
            store_lock.acquire(timeout=_STORE_LOCK_TIMEOUT)
        except Timeout:
            raise GroupBusyError("Another Unison process is busy with the attempts folder. Try again.") from None
        try:
            if key:
                existing = self.find(key, fingerprint)
                if existing is not None:
                    return existing, None
            group_id = group_id or self.new_id()
            lock = self._try_lock(group_id)
            if lock is None:
                raise GroupBusyError("Could not lock a new group. Try again.")
            record = GroupRecord(
                group_id=group_id,
                repository=repository,
                subdirectory=subdirectory,
                base_commit=base_commit,
                base_tree=base_tree,
                include_uncommitted=include_uncommitted,
                fingerprint=fingerprint,
                created_at=self.clock(),
                key_hash=_key_hash(key) if key else None,
                attempts=[
                    AttemptRecord(number, cli_name, model, str(self.worktree_path(group_id, number)))
                    for number, (cli_name, model) in enumerate(attempts, start=1)
                ],
                left_out_uncommitted=list(left_out_uncommitted),
                left_out_secrets=list(left_out_secrets),
                left_out_repositories=list(left_out_repositories),
                checkout_before=dict(checkout_before) if checkout_before is not None else None,
                submodules=list(submodules),
                git_dir=git_dir,
            )
            try:
                self._write(record)
            except BaseException:
                lock.release()
                raise
            run = GroupRun(self, record, lock)
            self._held[group_id] = run
            return record, run
        finally:
            store_lock.release()

    def new_id(self) -> str:
        while True:
            group_id = secrets.token_hex(4)
            if not any(self.folder.glob(f"{group_id}*")):
                return group_id

    # ------------------------------------------------------------------ reading and recovery

    def load(self, group_id: str) -> StoredGroup:
        """Read a group, first finishing what a stopped server left undone.

        An unfinished group whose lock is free was interrupted: its unended attempts are marked
        and every unsaved worktree is saved.
        """

        run = self._held.get(group_id)
        if run is not None:
            return StoredGroup(run.record, here=True)
        record = self._read(group_id)
        unfinished = record.state == "running" or self._uncompared(record)
        if not unfinished and not any(self._unsaved(a) for a in record.attempts):
            return StoredGroup(record)
        lock = self._try_lock(group_id)
        if lock is None:
            return StoredGroup(record, elsewhere=record.state == "running")
        try:
            record = self._read(group_id)  # it may have finished before the lock was free
            self._recover(record)
        finally:
            lock.release()
        return StoredGroup(record)

    def list_kept(self) -> list[StoredGroup]:
        """Groups that still have a worktree, oldest first. Changes nothing on disk.

        A stopped server's group reads as interrupted here; :meth:`load` records that.
        """

        kept = []
        for record in self._records():
            if not any(a.worktree_present and Path(a.worktree).is_dir() for a in record.attempts):
                continue
            group = StoredGroup(record, here=record.group_id in self._held)
            if record.state == "running" and not group.here:
                lock = self._try_lock(record.group_id)
                if lock is None:
                    group.elsewhere = True
                else:
                    lock.release()
                    self._mark_interrupted(record)
            kept.append(group)
        return sorted(kept, key=lambda g: g.record.created_at)

    def damaged(self) -> list[Path]:
        """Records that cannot be read. They are never deleted."""

        broken = []
        for path in self._record_files():
            try:
                self._read(path.stem)
            except CorruptRecordError:
                broken.append(path)
            except UnknownGroupError:
                pass
        return broken

    @staticmethod
    def _uncompared(record: GroupRecord) -> bool:
        return record.state == "interrupted" and record.checkout_before is not None

    def _recover(self, record: GroupRecord) -> None:
        stopped = record.state == "running"
        if stopped:
            self._mark_interrupted(record)
            record.finished_at = self.clock()
            self._write(record)
        # Before saving, which removes unchanged worktrees.
        if self._uncompared(record) or (stopped and record.checkout_before is not None):
            record.warnings.extend(self.actions.compare(record))
            record.checkout_before = None
            self._write(record)
        for attempt in record.attempts:
            if self._unsaved(attempt):
                self._settle(record, attempt)
                self._write(record)
            elif attempt.worktree_present and not Path(attempt.worktree).exists():
                attempt.worktree_present = False
        self._mark_released(record)
        self._write(record)

    def _mark_interrupted(self, record: GroupRecord) -> None:
        unended = [a for a in record.attempts if a.state in _UNENDED]
        for attempt in unended:
            attempt.state = "interrupted"
        interrupted = any(a.state == "interrupted" for a in record.attempts)
        record.state = "interrupted" if interrupted else "completed"

    @staticmethod
    def _unsaved(attempt: AttemptRecord) -> bool:
        return (
            attempt.state not in _UNENDED
            and attempt.worktree_present
            and attempt.saved_at is None
            and attempt.save_error is None
        )

    # ------------------------------------------------------------------ saving and removing

    def _save(self, record: GroupRecord, attempt: AttemptRecord) -> bool:
        patch_path = self.patch_path(record.group_id, attempt.number)
        try:
            # A link or another path in place of the worktree would put someone else's files in the patch.
            foreign = self._foreign(record, attempt)
            if foreign:
                raise AttemptStoreError(foreign.replace("remove it", "read it"))
            changes = self.actions.save(record, attempt, patch_path)
        except Exception as exc:
            logger.warning("Could not save attempt %s of group %s", attempt.number, record.group_id, exc_info=True)
            attempt.save_error = str(exc) or type(exc).__name__
            return False
        attempt.save_error = None
        if changes.patch is not None:
            attempt.patch = changes.patch
            _make_private(Path(changes.patch))
        elif attempt.patch is not None and not Path(attempt.patch).exists():
            attempt.patch = None
        attempt.files = list(changes.files)
        attempt.diff_bytes = changes.diff_bytes
        attempt.ignored_files = list(changes.ignored_files)
        attempt.new_commits = changes.new_commits
        attempt.unsaved = list(changes.unsaved)
        attempt.saved_at = self.clock()  # last: another attempt's write must not record half a result as saved
        return True

    def _settle(self, record: GroupRecord, attempt: AttemptRecord) -> None:
        """Save an ended attempt and remove its worktree when it holds nothing new."""

        if not Path(attempt.worktree).exists():
            attempt.worktree_present = False
            return
        if attempt.started_at is None:
            # No CLI ever ran here, and after a crash the copy may be half built: a patch of it would delete files.
            refusal = self._remove(record, attempt)
            if refusal:
                attempt.save_error = f"No CLI ran in this worktree. {refusal}"
            return
        if self._save(record, attempt) and attempt.changes().unchanged:
            refusal = self._remove(record, attempt)
            if refusal:
                logger.warning("Kept the unchanged worktree %s: %s", attempt.worktree, refusal)

    def _foreign(self, record: GroupRecord, attempt: AttemptRecord) -> str | None:
        """Why this path is not the attempt's own folder, or ``None``."""

        path = Path(attempt.worktree)
        own = self.worktree_path(record.group_id, attempt.number)
        if path.name != own.name or path.is_symlink() or path.resolve().parent != self.folder.resolve():
            return f"{path} is not this attempt's folder in {self.folder}, so Unison will not remove it."
        return None

    def _listed(self, record: GroupRecord, path: Path) -> bool:
        return _same_path(path) in {_same_path(p) for p in self.actions.list_worktrees(record)}

    def _refusal(self, record: GroupRecord, attempt: AttemptRecord) -> str | None:
        """Why this path must not be removed, or ``None``."""

        path = Path(attempt.worktree)
        try:
            foreign = self._foreign(record, attempt)
            if foreign:
                return foreign
            listed = self._listed(record, path)
        except Exception as exc:
            return f"git could not list the worktrees of {record.repository}: {exc}"
        if not listed:
            return f"git does not list {path} as a worktree of {record.repository}, so Unison will not remove it."
        return None

    def _remove(self, record: GroupRecord, attempt: AttemptRecord) -> str | None:
        """Remove a saved worktree. Returns why it was kept, if it was."""

        refusal = self._refusal(record, attempt)
        if refusal:
            attempt.partly_removed = False  # nothing was touched
            return refusal
        path = Path(attempt.worktree)
        try:
            self.actions.remove(record, path)
        except Exception as exc:
            # git drops a worktree from its list even when it cannot delete all of it, and a git that was stopped
            # for taking too long may have deleted part. A refusal (a locked worktree) leaves it listed and whole.
            try:
                attempt.partly_removed = getattr(exc, "code", None) == "git_timeout" or not self._listed(record, path)
            except Exception:
                attempt.partly_removed = True
            return str(exc) or type(exc).__name__
        attempt.partly_removed = path.exists()
        if attempt.partly_removed:
            return f"{attempt.worktree} could not be removed completely."
        attempt.worktree_present = False
        return None

    def _remove_rest(self, record: GroupRecord, attempt: AttemptRecord) -> str | None:
        """Delete what a removal left behind. git may no longer list it, and its patch was saved before."""

        path = Path(attempt.worktree)
        try:
            foreign = self._foreign(record, attempt)
            if foreign:
                return foreign
            _remove_tree(path)
        except OSError as exc:
            return f"The rest of {path} could not be deleted: {exc}"
        try:
            if self._listed(record, path):
                self.actions.remove(record, path)
        except Exception as exc:  # a stale entry, which git prunes by itself
            logger.debug("Could not drop %s from git's list (%s)", path, exc)
        attempt.worktree_present = attempt.partly_removed = False
        return None

    def discard(self, group_id: str, numbers: Sequence[int]) -> list[DiscardResult]:
        """Save later changes, then remove the named worktrees of an ended group."""

        if group_id in self._held:
            raise GroupBusyError(f"Group {group_id} is still running. Cancel it or wait before discarding.")
        self._read(group_id)
        lock = self._try_lock(group_id)
        if lock is None:
            raise GroupBusyError(
                f"Group {group_id} is in use by another Unison server (running or being changed). Nothing was removed."
            )
        try:
            record = self._read(group_id)
            self._recover(record)
            chosen = [record.attempt(n) for n in dict.fromkeys(numbers)]  # all must exist before any is removed
            results = []
            for attempt in chosen:
                results.append(self._discard_one(record, attempt))
                self._mark_released(record)
                self._write(record)
            return results
        finally:
            lock.release()

    def _discard_one(self, record: GroupRecord, attempt: AttemptRecord) -> DiscardResult:
        def result(removed: bool, note: str | None = None) -> DiscardResult:
            return DiscardResult(attempt.number, removed, attempt.patch, list(attempt.ignored_files), note)

        if not attempt.worktree_present:
            return result(False, "The worktree was already removed.")
        if not Path(attempt.worktree).exists():
            attempt.worktree_present = False
            return result(False, "The worktree folder was already gone.")
        if attempt.partly_removed:
            refusal = self._remove_rest(record, attempt)
            if refusal:
                return result(False, refusal)
            attempt.discarded_at = self.clock()
            return result(True)
        # Check first, so that nothing outside our own worktrees is even read into a patch.
        refusal = self._refusal(record, attempt)
        if refusal:
            return result(False, refusal)
        if attempt.started_at is not None and not self._save(record, attempt):  # no CLI ran: nothing to save
            return result(False, f"Its changes could not be saved, so it was kept: {attempt.save_error}")
        attempt.partly_removed = True  # on disk first: a server killed while removing must not save what is left
        self._write(record)
        refusal = self._remove(record, attempt)
        if refusal:
            if attempt.partly_removed:
                refusal += " Part of it may be deleted. Its patch was saved first; discard again to delete the rest."
            return result(False, refusal)
        attempt.discarded_at = self.clock()
        return result(True)

    # ------------------------------------------------------------------ retention

    def _mark_released(self, record: GroupRecord) -> None:
        if (
            record.released_at is None
            and record.state != "running"
            and not any(a.worktree_present for a in record.attempts)
        ):
            record.released_at = self.clock()

    def cleanup(self) -> list[str]:
        """Delete records and patches of groups with no worktree left for 30 days. Removes no worktree."""

        deleted = []
        for record in self._records():
            group_id = record.group_id
            if group_id in self._held or record.state == "running":
                continue
            lock = self._try_lock(group_id)
            if lock is None:
                continue
            try:
                record = self._read(group_id)
                if any(self.worktree_path(group_id, a.number).exists() for a in record.attempts):
                    continue
                if record.released_at is None:  # removed by hand: the 30 days start now
                    for attempt in record.attempts:
                        attempt.worktree_present = False
                    self._mark_released(record)
                    self._write(record)
                elif self.clock() - record.released_at >= RETENTION_SECONDS:
                    self._delete_files(record)
                    deleted.append(group_id)
            except (AttemptStoreError, OSError) as exc:
                logger.warning("Could not clean up group %s: %s", group_id, exc)
            finally:
                lock.release()
        return deleted

    def _delete_files(self, record: GroupRecord) -> None:
        # The record goes first: without it a leftover patch is harmless, the other way round is not.
        self._record_path(record.group_id).unlink(missing_ok=True)
        for attempt in record.attempts:
            self.patch_path(record.group_id, attempt.number).unlink(missing_ok=True)
        try:
            (self.folder / f"{record.group_id}.lock").unlink(missing_ok=True)
        except OSError:  # Windows: still open
            pass

    # ------------------------------------------------------------------ files

    def _ensure_folder(self) -> None:
        try:
            self.folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        except OSError as exc:
            raise AttemptStoreError(f"Unison cannot use the folder {self.folder} ({exc.strerror}).") from None

    def _try_lock(self, group_id: str) -> FileLock | None:
        # thread_local=False: a group is locked and released from different worker threads.
        lock = FileLock(str(self.folder / f"{group_id}.lock"), mode=0o600, thread_local=False)
        try:
            lock.acquire(timeout=0)
        except Timeout:
            return None
        except OSError as exc:
            raise AttemptStoreError(f"Unison cannot lock group {group_id} ({exc.strerror}).") from None
        return lock

    def _record_files(self) -> list[Path]:
        return sorted(p for p in self.folder.glob("*.json") if _GROUP_ID.fullmatch(p.stem))

    def _records(self) -> list[GroupRecord]:
        records = []
        for path in self._record_files():
            try:
                records.append(self._read(path.stem))
            except (CorruptRecordError, UnknownGroupError) as exc:
                logger.warning("%s", exc)
        return records

    def _read(self, group_id: str) -> GroupRecord:
        unknown = f"No clink_attempts group has the job_id '{group_id}'."
        if not _GROUP_ID.fullmatch(group_id):
            raise UnknownGroupError(unknown)
        path = self._record_path(group_id)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            record: GroupRecord = _build(GroupRecord, data)
            if record.group_id != group_id:
                raise ValueError("wrong id")
            for attempt in record.attempts:  # never read, or offer to apply, any other file a record names
                if attempt.patch is not None:
                    attempt.patch = str(self.patch_path(group_id, attempt.number))
        except FileNotFoundError:
            raise UnknownGroupError(unknown) from None
        except (OSError, ValueError, TypeError, RecursionError):
            raise CorruptRecordError(f"The record {path} is damaged or cannot be read.") from None
        return record

    def _write(self, record: GroupRecord) -> None:
        """Replace the record as a unit: an interruption leaves the old version, never part of the new one."""

        path = self._record_path(record.group_id)
        temporary = self.folder / f".{record.group_id}.{secrets.token_hex(4)}.tmp"
        try:
            try:
                descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                    json.dump(asdict(record), handle, indent=1)
                    handle.flush()
                    os.fsync(handle.fileno())
                _replace(temporary, path)
            finally:
                temporary.unlink(missing_ok=True)
        except OSError as exc:
            raise AttemptStoreError(f"Unison cannot write {path} ({exc.strerror}).") from None


def _build(kind: Any, value: Any) -> Any:
    """Turn decoded JSON back into ``kind``, raising ``ValueError`` when it does not fit."""

    origin = get_origin(kind)
    if origin in (Union, UnionType):
        if value is None and NoneType in get_args(kind):
            return None
        return _build(next(a for a in get_args(kind) if a is not NoneType), value)
    if (kind is dict or origin is dict) and isinstance(value, dict):
        return value
    if origin is list and isinstance(value, list):
        return [_build(get_args(kind)[0], item) for item in value]
    if is_dataclass(kind) and isinstance(kind, type) and isinstance(value, dict):
        hints = get_type_hints(kind)
        return kind(**{f.name: _build(hints[f.name], value[f.name]) for f in fields(kind) if f.name in value})
    if kind is float and type(value) is int:
        return float(value)
    if kind in (str, int, float, bool) and type(value) is kind:
        return value
    raise ValueError("unexpected value")


def _open_folders(path: Path) -> None:
    """Give the owner full rights on every folder under ``path``; nothing is reached through a link or junction."""

    pending = [str(path)]
    while pending:
        folder = pending.pop()
        try:
            info = os.lstat(folder)
            junction = getattr(info, "st_reparse_tag", 0)  # Windows only; lstat does not call a junction a link
            if junction or not stat.S_ISDIR(info.st_mode):
                continue
            if info.st_mode & stat.S_IRWXU != stat.S_IRWXU:
                os.chmod(folder, stat.S_IMODE(info.st_mode) | stat.S_IRWXU)
            with os.scandir(folder) as entries:
                pending.extend(entry.path for entry in entries if entry.is_dir(follow_symlinks=False))
        except OSError:
            continue  # the removal reports what it cannot do


def _remove_tree(path: Path) -> None:
    """``shutil.rmtree`` that also deletes what lacks permission: folders without them (a module cache), and read-only
    files, which Windows refuses to delete."""

    def retry(function: Callable[..., Any], failed: str, error: object) -> None:
        cause = error[1] if isinstance(error, tuple) else error  # ``onerror`` passes ``sys.exc_info()``
        assert isinstance(cause, BaseException)
        # Only a removal can be repeated with just the path. chmod would follow a link.
        removal = function in (os.unlink, os.remove, os.rmdir)
        if not removal or not isinstance(cause, PermissionError) or os.path.islink(failed):
            raise cause
        os.chmod(failed, stat.S_IMODE(os.lstat(failed).st_mode) | stat.S_IWRITE)
        function(failed)

    _open_folders(path)
    if sys.version_info >= (3, 12):
        shutil.rmtree(path, onexc=retry)
    else:
        shutil.rmtree(path, onerror=retry)


def _same_path(path: Path) -> str:
    return os.path.normcase(str(Path(path).resolve()))


def _make_private(path: Path) -> None:
    try:
        os.chmod(path, 0o600)
    except OSError as exc:
        logger.debug("Could not restrict %s (%s)", path, exc.strerror)


def _replace(source: Path, target: Path) -> None:
    for attempt in range(5):
        try:
            os.replace(source, target)
            return
        except PermissionError:  # Windows: another process has the file open for a moment
            if os.name != "nt" or attempt == 4:
                raise
            time.sleep(0.05)

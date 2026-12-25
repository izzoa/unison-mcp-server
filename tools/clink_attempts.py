"""clink_attempts tool - one task for two or three AI CLIs, each in its own git worktree.

A group is one background job (a second :class:`~tools.clink_jobs.ClinkJobManager`, one group at a time) whose task
prepares everything and then runs the attempts together. Each attempt is clink's blocking run on a private
``CLinkTool`` started in its worktree. The job id is the group id, so ``job_id`` keeps working after a restart, from
the records of :mod:`clink.attempt_store`. Git work is :mod:`clink.worktrees`; the reply text is
:mod:`clink.attempt_report`. Unison never applies, merges or commits a result.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePath
from typing import Any, NoReturn, TypeVar

from mcp.types import TextContent

from clink import get_registry
from clink.agents import create_agent
from clink.attempt_report import cap_text, render_discard, render_list, render_result
from clink.attempt_store import (
    AttemptRecord,
    AttemptStore,
    AttemptStoreError,
    Changes,
    DiscardResult,
    FileChange,
    GitActions,
    GroupRecord,
    GroupRun,
    StoredGroup,
    UnknownGroupError,
    request_fingerprint,
)
from clink.constants import CLINK_DEPTH_ENV_VAR
from clink.models import ResolvedCLIClient
from clink.workdir import find_project_root
from clink.worktrees import (
    Base,
    CheckoutState,
    Repository,
    Worktree,
    WorktreeError,
    attempts_dir,
    compare_checkouts,
    create_base,
    create_worktrees,
    inspect_repository,
    list_worktrees_blocking,
    remove_worktree_blocking,
    save_changes_blocking,
    snapshot_checkout,
    snapshot_checkout_blocking,
)
from tools.clink import CLinkTool, model_rejection
from tools.clink_jobs import (
    CANCEL_WAIT_SECONDS,
    DEFAULT_WAIT_SECONDS,
    MAX_WAIT_SECONDS,
    PROGRESS_INTERVAL_SECONDS,
    ClinkJob,
    ClinkJobManager,
    report_progress,
    wait_budget,
    wait_with_progress,
)
from tools.models import ToolModelCategory, ToolOutput
from tools.shared.base_models import ToolRequest
from tools.shared.base_tool import BaseTool
from tools.shared.batch_support import execution_mode_rejection
from tools.shared.exceptions import ToolExecutionError
from utils.mcp_context import get_current_request_context

logger = logging.getLogger(__name__)

TOOL_NAME = "clink_attempts"
MIN_ATTEMPTS = 2
MAX_ATTEMPTS = 3
#: Groups one server runs at a time.
MAX_GROUPS = 1
#: A recorded group is read (and, after a crash, saved) at least this long, however short the requested wait.
_MIN_READ_WAIT_SECONDS = 2.0

_START_KEYS = (
    "prompt",
    "attempts",
    "absolute_file_paths",
    "working_dir",
    "include_uncommitted",
    "idempotency_key",
)
_KEYS = frozenset({*_START_KEYS, "wait_seconds", "job_id", "cancel", "list", "discard"})

T = TypeVar("T")


@dataclass(frozen=True)
class _Start:
    """A checked start request."""

    prompt: str
    attempts: tuple[tuple[str, str | None], ...]
    files: tuple[str, ...]
    directory: Path
    include_uncommitted: bool | None
    key: str | None
    fingerprint: str
    #: What the choice of directory had to say, repeated in the result.
    warnings: tuple[str, ...] = ()


def _error(message: str, code: str | None = None, metadata: dict[str, Any] | None = None) -> ToolExecutionError:
    details = dict(metadata or {})
    if code:
        details["error_code"] = code
    output = ToolOutput.model_validate(
        {"status": "error", "content": message, "content_type": "text", "metadata": details or None}
    )
    return ToolExecutionError(output.model_dump_json())


def _fail(message: str, code: str | None = None) -> NoReturn:
    raise _error(message, code)


def _safe(text: str) -> str:
    """Escape lone surrogates (non-UTF-8 file names) so the reply serializes."""
    return text.encode("utf-8", "backslashreplace").decode("utf-8")


def _reply(content: str, job_id: str | None, status: str, content_type: str = "markdown") -> list[TextContent]:
    metadata: dict[str, Any] = {"tool_name": TOOL_NAME, "attempts_status": status}
    if job_id:
        metadata["job_id"] = job_id
    output = ToolOutput.model_validate(
        {"status": "success", "content": _safe(content), "content_type": content_type, "metadata": metadata}
    )
    return [TextContent(type="text", text=output.model_dump_json())]


def _payload(payload: dict[str, Any]) -> list[TextContent]:
    return _reply(json.dumps(payload, indent=2), payload.get("job_id"), str(payload["status"]), "json")


async def _to_end(function: Callable[[], T]) -> tuple[T, bool]:
    """Run blocking work in a thread to its end, even when cancelled meanwhile; says whether it was."""
    task = asyncio.ensure_future(asyncio.to_thread(function))
    cancelled = False
    while not task.done():
        try:
            await asyncio.wait([task])
        except asyncio.CancelledError:
            cancelled = True
    return task.result(), cancelled


async def _emit(progress: float, message: str) -> None:
    await report_progress(get_current_request_context(), progress, message)


async def _wait(event: asyncio.Event, budget: float, message: str) -> None:
    await wait_with_progress(
        event, budget, interval_seconds=PROGRESS_INTERVAL_SECONDS, message=lambda: message, emit=_emit
    )


async def _finished(task: asyncio.Task[Any], budget: float, message: str) -> bool:
    """Whether ``task`` ends within the budget. Never cancels it."""
    event = asyncio.Event()
    task.add_done_callback(lambda _task: event.set())
    await _wait(event, budget, message)
    return task.done()


# ----------------------------------------------------------------------------------------------------------------
# Git work the record store needs
# ----------------------------------------------------------------------------------------------------------------


def _ignore_patterns(cli_name: str) -> tuple[str, ...]:
    try:
        return tuple(create_agent(get_registry().get_client(cli_name)).fs_violation_ignore_patterns)
    except KeyError:  # no longer configured
        return ()


def _git_actions(folder: Path) -> GitActions:
    def save(record: GroupRecord, attempt: AttemptRecord, patch_path: Path) -> Changes:
        saved = save_changes_blocking(
            Path(attempt.worktree),
            base_tree=record.base_tree,
            base_commit=record.base_commit,
            patch_path=patch_path,
            ignore_patterns=_ignore_patterns(attempt.cli_name),
            submodules=record.submodules,
        )
        return Changes(
            patch=str(saved.patch) if saved.patch else None,
            files=[FileChange(item.path, item.added, item.removed, item.status) for item in saved.files],
            diff_bytes=saved.patch_bytes,
            ignored_files=list(saved.new_ignored),
            new_commits=saved.new_commits,
            unsaved=list(saved.unsaved),
        )

    def git_dir(record: GroupRecord) -> Path | None:
        return Path(record.git_dir) if record.git_dir else None

    def compare(record: GroupRecord) -> list[str]:
        top = Path(record.repository)
        if record.checkout_before is None or not (top / ".git").exists():
            return []  # a checkout that is gone is reported with the result
        try:
            # The record is untrusted: read only a repository that holds one of this group's own worktrees.
            own = {os.path.realpath(folder / f"{record.group_id}-{a.number}") for a in record.attempts}
            if not own.intersection(os.path.realpath(path) for path in list_worktrees_blocking(top)):
                return [
                    "Your checkout could not be compared with its state at the start: git lists none of the group's "
                    "worktrees for it."
                ]
            before = CheckoutState.from_dict(record.checkout_before)
            return compare_checkouts(before, snapshot_checkout_blocking(top), later=True)
        except (WorktreeError, OSError, KeyError, TypeError, ValueError) as exc:
            return [f"Your checkout could not be compared with its state at the start: {exc}"]

    return GitActions(
        save=save,
        list_worktrees=lambda record: list_worktrees_blocking(Path(record.repository), git_dir(record)),
        remove=lambda record, path: remove_worktree_blocking(Path(record.repository), path, folder, git_dir(record)),
        compare=compare,
    )


# ----------------------------------------------------------------------------------------------------------------
# Passed files
# ----------------------------------------------------------------------------------------------------------------


def _relative_to(path: Path, top: Path) -> PurePath | None:
    """``path`` relative to ``top`` by file identity, so that another spelling of the folder is still inside."""
    names: list[str] = []
    current = path
    while True:
        try:
            if os.path.samefile(current, top):
                return PurePath(*reversed(names))
        except OSError:
            pass
        if current.parent == current:
            return None
        names.append(current.name)
        current = current.parent


def _locate(path: str, top: Path) -> PurePath | None:
    """Where a passed file lies inside the repository, or ``None`` when it lies outside."""
    given = Path(path)
    lexical = Path(os.path.realpath(given.parent)) / given.name
    found = _relative_to(lexical, top)
    return found if found is not None else _relative_to(Path(os.path.realpath(given)), top)


def _within(path: str, folders: Sequence[str]) -> bool:
    """Whether ``path`` is one of ``folders``, lies in one, or contains one."""
    for folder in folders:
        name = folder.rstrip("/")
        if path == name or path.startswith(name + "/") or name.startswith(path + "/"):
            return True
    return False


def _map_files(files: Sequence[str], places: dict[str, PurePath | None], tree: Worktree, base: Base) -> list[str]:
    """The paths a CLI in ``tree`` gets; refuses a file of the repository that the copy does not have."""
    mapped: list[str] = []
    for path in files:
        place = places[path]
        if place is None:
            mapped.append(path)
            continue
        copy = tree.path / place
        if not os.path.lexists(copy):
            name = place.as_posix()
            if _within(name, base.left_out_secrets):
                why = "its name is typical for a secret, so it was left out"
            elif _within(name, base.left_out_uncommitted):
                why = "it is uncommitted or untracked and include_uncommitted is false"
            elif _within(name, base.submodules):
                why = "submodule folders are empty in the copies"
            elif _within(name, base.left_out_repositories):
                why = "it is in an untracked git repository of its own, which is not copied"
            elif not os.path.lexists(path):
                why = "it does not exist"
            else:
                why = "git ignores it, and ignored files are not copied"
            raise WorktreeError("file_not_copied", f"{path} would not be in the attempts' copies: {why}.")
        mapped.append(str(copy))
    return mapped


def _separate_copy_section(tree: Path, original: Path) -> str:
    return (
        "=== SEPARATE COPY ===\n"
        f"You are working in a separate copy of the user's repository (a git worktree) at {tree}. "
        f"The user's own checkout is at {original}. You must not create, change or delete anything in the original, "
        "and you must not change branches, the stash or git settings, which the copy shares with it. "
        "Work only in your copy; its changes are collected when you finish. "
        "Ignored files and installed dependencies are not in the copy."
    )


def _check_cli(cli_name: str, model: str | None) -> ResolvedCLIClient:
    """Everything that can be known about an attempt's CLI before anything starts."""
    try:
        client = get_registry().get_client(cli_name)
        role = client.get_role(None)
    except KeyError as exc:
        _fail(str(exc.args[0]), "unknown_cli")
    program = client.executable[0]
    if shutil.which(program) is None:
        _fail(f"CLI '{client.name}' cannot run: its program '{program}' was not found.", "cli_not_found")
    rejection = model_rejection(client, model)
    if rejection:
        _fail(f"CLI '{client.name}': {rejection}", "invalid_model")
    if not role.prompt_path.is_file():
        _fail(f"CLI '{client.name}' cannot run: its prompt file {role.prompt_path} is missing.", "cli_not_configured")
    return client


def _remove_new(repository: Path, trees: Sequence[Worktree], folder: Path) -> None:
    """Undo worktrees in which no CLI has run."""
    for tree in trees:
        try:
            remove_worktree_blocking(repository, tree.path, folder)
        except WorktreeError as exc:
            logger.warning("Could not remove the unused worktree %s: %s", tree.path, exc.message)


def _count_kept(store: AttemptStore) -> int:
    return sum(1 for group in store.list_kept() if group.record.state != "running")


# ----------------------------------------------------------------------------------------------------------------
# The service: what outlives one tool call
# ----------------------------------------------------------------------------------------------------------------


class AttemptsService:
    def __init__(self) -> None:
        self.manager = ClinkJobManager(runner=self._run_group, limit=MAX_GROUPS)
        self.shutting_down = False
        self._stores: dict[Path, AttemptStore] = {}
        self._starts: dict[str, _Start] = {}  # running jobs only
        self._runs: dict[str, GroupRun] = {}
        self._loads: dict[str, asyncio.Task[StoredGroup]] = {}
        self._discards: dict[str, tuple[tuple[int, ...], asyncio.Task[list[DiscardResult]]]] = {}

    def store(self, source_repository: Path | None = None) -> AttemptStore:
        folder = attempts_dir(source_repository)
        store = self._stores.get(folder)
        if store is None:
            store = self._stores[folder] = AttemptStore(folder, _git_actions(folder))
        return store

    def live_job(self, job_id: str) -> ClinkJob | None:
        job = self.manager.get(job_id)
        return job if job is not None and not job.terminal else None

    def _live_by_key(self, key: str) -> ClinkJob | None:
        for job in self.manager.running_jobs():
            start = self._starts.get(job.job_id)
            if start is not None and start.key == key:
                return job
        return None

    # ------------------------------------------------------------------ calls

    async def start(self, start: _Start, budget: float) -> list[TextContent]:
        source = await asyncio.to_thread(find_project_root, start.directory)
        store = self.store(source or start.directory)
        if start.key:
            live = self._live_by_key(start.key)
            found: GroupRecord | None = None
            if live is None:
                found = await asyncio.to_thread(store.find, start.key, start.fingerprint)
                live = self._live_by_key(start.key)
            if live is not None:
                if self._starts[live.job_id].fingerprint != start.fingerprint:
                    _fail(
                        f"The idempotency_key is already taken by group {live.job_id}, which was started with a "
                        "different request. Use a new key.",
                        "key_taken",
                    )
                await _wait(live.done_event, budget, f"{TOOL_NAME}: group {live.job_id} still running")
                return await self.reply_for_job(live, budget)
            if found is not None:
                return await self.result(found.group_id, budget)

        # No await between this check and the start, so two calls cannot both pass it.
        running = self.manager.running_jobs()
        if running:
            _fail(
                f"A group is already running (job_id '{running[0].job_id}'); one runs at a time. Wait for it or cancel "
                "it with that job_id.",
                "group_running",
            )
        group_id = store.new_id()
        self._starts[group_id] = start
        job = self.manager.start({"start": start}, job_id=group_id)
        await _wait(job.done_event, budget, f"{TOOL_NAME}: group {group_id} still running")
        return await self.reply_for_job(job, budget)

    async def follow(self, job_id: str, budget: float) -> list[TextContent]:
        """A call with only ``job_id``."""
        if job_id in self._discards:
            return await self._discard_reply(job_id, budget)
        job = self.manager.get(job_id)
        if job is None:
            return await self.result(job_id, budget)
        await _wait(job.done_event, budget, f"{TOOL_NAME}: group {job_id} still running")
        return await self.reply_for_job(job, budget)

    async def cancel(self, job_id: str, budget: float) -> list[TextContent]:
        job = self.live_job(job_id)
        if job is not None:
            self.manager.cancel(job_id)
            await _wait(job.done_event, CANCEL_WAIT_SECONDS, f"{TOOL_NAME}: stopping group {job_id}")
            return await self.reply_for_job(job, budget)
        done = self.manager.get(job_id)
        if done is not None:
            return await self.reply_for_job(done, budget)
        group = await self._load(job_id, budget)
        if group is not None and group.elsewhere:
            _fail(
                f"Group {job_id} is running in another Unison server, which this one cannot stop. Cancel it there.",
                "running_elsewhere",
            )
        return await self.result(job_id, budget)

    async def discard(self, job_id: str, numbers: tuple[int, ...], budget: float) -> list[TextContent]:
        if self.live_job(job_id) is not None:
            _fail(f"Group {job_id} is still running. Cancel it or wait before discarding.", "group_running")
        store = self.store()
        pending = self._discards.get(job_id)
        if pending is not None and pending[0] != numbers:
            if not pending[1].done():
                _fail(f"Another discard of group {job_id} is still running. Call again when it is done.")
            pending = None
        if pending is None:
            load = self._loads.get(job_id)
            if load is not None and not await _finished(load, budget, f"{TOOL_NAME}: reading group {job_id}"):
                return _payload(
                    {
                        "status": "running",
                        "job_id": job_id,
                        "instructions": "Its changes are still being saved and nothing was removed. Repeat the "
                        "discard shortly.",
                    }
                )
            task = asyncio.create_task(asyncio.to_thread(store.discard, job_id, list(numbers)))
            task.add_done_callback(lambda done: done.cancelled() or done.exception())
            self._discards[job_id] = (numbers, task)
        return await self._discard_reply(job_id, budget)

    async def list_groups(self) -> list[TextContent]:
        store = self.store()

        def render() -> str:
            return render_list(store.list_kept(), store.damaged())

        return _reply(await asyncio.to_thread(render), None, "list")

    # ------------------------------------------------------------------ replies

    @staticmethod
    def _working(job_id: str, what: str, status: str = "running") -> list[TextContent]:
        return _payload(
            {
                "status": status,
                "job_id": job_id,
                "instructions": f"{what} Call {TOOL_NAME} again with ONLY job_id='{job_id}'.",
            }
        )

    async def _discard_reply(self, job_id: str, budget: float) -> list[TextContent]:
        numbers, task = self._discards[job_id]
        budget = max(budget, _MIN_READ_WAIT_SECONDS)
        if not await _finished(task, budget, f"{TOOL_NAME}: removing worktrees of group {job_id}"):
            return self._working(job_id, "The worktrees are still being removed.", "discarding")
        if self._discards.get(job_id) == (numbers, task):
            del self._discards[job_id]
        results = task.result()
        record = (await asyncio.to_thread(self.store().load, job_id)).record
        content = await asyncio.to_thread(render_discard, record, results)
        return _reply(content, job_id, "discarded")

    async def _load(self, job_id: str, budget: float) -> StoredGroup | None:
        """The recorded group, or ``None`` when reading it (saving after a crash) takes longer than the budget."""
        task = self._loads.get(job_id)
        if task is None:
            store = self.store()
            task = asyncio.create_task(asyncio.to_thread(store.load, job_id))
            self._loads[job_id] = task
            task.add_done_callback(lambda done: self._forget_load(job_id, done))
        if not await _finished(task, max(budget, _MIN_READ_WAIT_SECONDS), f"{TOOL_NAME}: reading group {job_id}"):
            return None
        return task.result()

    def _forget_load(self, job_id: str, task: asyncio.Task[StoredGroup]) -> None:
        if self._loads.get(job_id) is task:
            del self._loads[job_id]
        if not task.cancelled():
            task.exception()  # read, so that it is not logged as never retrieved

    async def result(self, job_id: str, budget: float) -> list[TextContent]:
        group = await self._load(job_id, budget)
        if group is None:
            return self._working(job_id, "Its changes are still being saved.")
        if group.elsewhere or group.here:
            status = "running_elsewhere" if group.elsewhere else "running"
            where = "Another Unison server is running this group." if group.elsewhere else "The group is still running."
            return _payload(
                {
                    "status": status,
                    "job_id": job_id,
                    "attempts": self._attempt_states(group.record.attempts),
                    "instructions": f"{where} Call {TOOL_NAME} again with ONLY job_id='{job_id}' for the result.",
                }
            )
        store = self.store()

        def render() -> str:
            return render_result(group, kept=_count_kept(store))

        return _reply(await asyncio.to_thread(render), job_id, group.record.state)

    @staticmethod
    def _attempt_states(attempts: Sequence[AttemptRecord]) -> list[dict[str, Any]]:
        now = time.time()
        return [
            {
                "attempt": attempt.number,
                "cli_name": attempt.cli_name,
                "model": attempt.model,
                "state": attempt.state,
                "elapsed_seconds": (
                    round((attempt.finished_at or now) - attempt.started_at, 1) if attempt.started_at else 0.0
                ),
            }
            for attempt in attempts
        ]

    async def reply_for_job(self, job: ClinkJob, budget: float) -> list[TextContent]:
        if not job.terminal:
            return await self._running_reply(job)
        try:
            return await self.result(job.job_id, budget)
        except (UnknownGroupError, WorktreeError):
            # Nothing was recorded: the start was refused, cancelled while preparing, or found its key taken.
            if job.error_json:
                raise ToolExecutionError(job.error_json) from None
            if job.result_json:
                return [TextContent(type="text", text=job.result_json)]
            return _payload(
                {
                    "status": job.state,
                    "job_id": job.job_id,
                    "instructions": "The group stopped before any CLI started. Nothing was kept.",
                }
            )

    async def _running_reply(self, job: ClinkJob) -> list[TextContent]:
        run = self._runs.get(job.job_id)
        start = self._starts.get(job.job_id)
        if run is not None:
            attempts = self._attempt_states(run.record.attempts)
        else:
            attempts = [
                {"attempt": number, "cli_name": name, "model": model, "state": "preparing", "elapsed_seconds": 0.0}
                for number, (name, model) in enumerate(start.attempts if start else (), 1)
            ]
        store = self.store()
        kept = await asyncio.to_thread(_count_kept, store)
        cancelling = job.cancel_requested
        instructions = (
            "The cancel was accepted and the CLIs are being stopped. Do not resubmit the task. "
            f"Call {TOOL_NAME} again with ONLY job_id='{job.job_id}' to confirm it reports 'cancelled'."
            if cancelling
            else f"The CLIs are still working. Call {TOOL_NAME} again with ONLY job_id='{job.job_id}' to continue "
            f"waiting (each call waits up to {int(DEFAULT_WAIT_SECONDS)}s; cancel=true stops all of them). "
            "Do not report the task as done before receiving the final result."
        )
        return _payload(
            {
                "status": "cancelling" if cancelling else "running",
                "job_id": job.job_id,
                "elapsed_seconds": round(job.elapsed_seconds(), 1),
                "attempts": attempts,
                "groups_with_kept_worktrees": kept,
                "instructions": instructions,
            }
        )

    # ------------------------------------------------------------------ the job

    async def _run_group(self, job: ClinkJob, arguments: dict[str, Any]) -> str:
        try:
            return await self._group(job.job_id, arguments["start"])
        except WorktreeError as exc:
            raise _error(exc.message, exc.code) from None
        except AttemptStoreError as exc:
            raise _error(str(exc), "attempts_store") from None
        finally:
            run = self._runs.pop(job.job_id, None)
            if run is not None:
                run.close()  # a no-op after finish(); otherwise the record reads as interrupted
            self._starts.pop(job.job_id, None)

    async def _group(self, group_id: str, start: _Start) -> str:
        """Prepare everything, run the attempts, record the end. Returns a reply only for another group's result."""
        clients = [_check_cli(name, model) for name, model in start.attempts]
        repository = await inspect_repository(start.directory)
        places = {path: _locate(path, repository.top) for path in start.files}
        base = await create_base(repository, start.include_uncommitted)
        store = self.store(repository.top)
        before = await snapshot_checkout(repository.top)
        await asyncio.to_thread(store.cleanup)
        run = await self._record(group_id, start, repository, base, store, before.to_dict())
        if run is None:  # another server recorded the same key meanwhile
            assert start.key is not None
            existing = await asyncio.to_thread(store.find, start.key, start.fingerprint)
            assert existing is not None
            return (await self.result(existing.group_id, 0))[0].text
        self._runs[group_id] = run

        trees: list[Worktree] = []
        try:
            trees = await create_worktrees(repository, base, store.folder, group_id, len(clients))
            files = [_map_files(start.files, places, tree, base) for tree in trees]
        except BaseException:
            await _to_end(lambda: _remove_new(repository.top, trees, store.folder))
            run.abandon()
            raise

        cancelled = await self._run_attempts(run, start, repository, clients, trees, files)

        warnings = list(start.warnings)
        try:
            if not self.shutting_down:  # otherwise the next read of the group compares
                # A cancel that arrives here must not drop the comparison.
                snapshot = asyncio.ensure_future(snapshot_checkout(repository.top))
                while not snapshot.done():
                    try:
                        await asyncio.wait([snapshot])
                    except asyncio.CancelledError:
                        cancelled = True
                if not self.shutting_down:
                    warnings += compare_checkouts(before, snapshot.result())
        except (WorktreeError, OSError) as exc:
            warnings.append(f"Your checkout could not be compared with its state at the start: {exc}")
        finally:
            states = {attempt.state for attempt in run.record.attempts}
            stopped = self.shutting_down or "interrupted" in states
            state = "interrupted" if stopped else "cancelled" if cancelled else "completed"
            run.finish(state, warnings)
        if cancelled:
            raise asyncio.CancelledError
        return ""

    async def _record(
        self,
        group_id: str,
        start: _Start,
        repository: Repository,
        base: Base,
        store: AttemptStore,
        checkout_before: dict[str, Any],
    ) -> GroupRun | None:
        (_record, run), cancelled = await _to_end(
            lambda: store.create(
                group_id=group_id,
                repository=str(repository.top),
                subdirectory=repository.subdir,
                base_commit=base.commit,
                base_tree=base.tree,
                include_uncommitted=base.includes_uncommitted,
                attempts=start.attempts,
                fingerprint=start.fingerprint,
                key=start.key,
                left_out_uncommitted=base.left_out_uncommitted,
                left_out_secrets=base.left_out_secrets,
                left_out_repositories=base.left_out_repositories,
                checkout_before=checkout_before,
                submodules=base.submodules,
                git_dir=str(repository.common_dir or ""),
            )
        )
        if cancelled:
            if run is not None:
                run.abandon()
            raise asyncio.CancelledError
        return run

    async def _run_attempts(
        self,
        run: GroupRun,
        start: _Start,
        repository: Repository,
        clients: Sequence[ResolvedCLIClient],
        trees: Sequence[Worktree],
        files: Sequence[list[str]],
    ) -> bool:
        """Run all attempts together. A cancel reaches every one of them; returns whether there was one."""
        tasks = []
        for index, client in enumerate(clients):
            tree = trees[index]
            arguments: dict[str, Any] = {
                "prompt": start.prompt,
                "cli_name": client.name,
                "absolute_file_paths": files[index],
                "images": [],
                "working_dir": str(tree.directory),
            }
            model = start.attempts[index][1]
            if model:
                arguments["model"] = model
            section = _separate_copy_section(tree.path, repository.top)
            tasks.append(asyncio.create_task(self._attempt(run, tree.number, arguments, section)))

        cancelled = False
        while not all(task.done() for task in tasks):
            try:
                await asyncio.wait(tasks)
            except asyncio.CancelledError:
                if not cancelled:
                    cancelled = True
                    for task in tasks:
                        task.cancel()
        for task in tasks:
            if not task.cancelled() and task.exception() is not None:
                logger.error("An attempt of group %s crashed", run.group_id, exc_info=task.exception())
        # A task cancelled before its first step never ran any of its own code.
        for attempt in run.record.attempts:
            if attempt.state in ("pending", "running"):
                await self._end(run, attempt.number, "interrupted" if self.shutting_down else "cancelled")
        return cancelled

    async def _attempt(self, run: GroupRun, number: int, arguments: dict[str, Any], section: str) -> None:
        state, summary, error = "failed", "", None
        try:
            run.start_attempt(number)
            tool = CLinkTool()
            tool.configure_private_run(section)
            result = await tool.run_private(arguments)
            summary = cap_text(str(json.loads(result[0].text).get("content") or ""))
            state = "completed"
        except ToolExecutionError as exc:
            try:
                message = str(json.loads(exc.payload).get("content") or exc.payload)
            except (ValueError, AttributeError):
                message = exc.payload
            error = cap_text(message)
        except asyncio.CancelledError:
            state = "interrupted" if self.shutting_down else "cancelled"
        except Exception as exc:
            logger.exception("Attempt %s of group %s crashed", number, run.group_id)
            error = cap_text(f"The attempt failed unexpectedly: {exc}")
        await self._end(run, number, state, summary, error)

    async def _end(self, run: GroupRun, number: int, state: str, summary: str = "", error: str | None = None) -> None:
        """Record an attempt's end and save its changes; at shutdown the next ``job_id`` call saves them."""
        save = not self.shutting_down
        try:
            await _to_end(lambda: run.end_attempt(number, state, summary=summary, error=error, save=save))
        except AttemptStoreError as exc:
            logger.warning("Could not record the end of attempt %s of group %s: %s", number, run.group_id, exc)

    async def shutdown(self) -> None:
        self.shutting_down = True
        await self.manager.shutdown()


_service: AttemptsService | None = None


def get_attempts_service() -> AttemptsService:
    global _service
    if _service is None:
        _service = AttemptsService()
    return _service


def reset_attempts_service_for_tests() -> None:
    global _service
    _service = None


async def shutdown_clink_attempts() -> None:
    """Stop every running group (server teardown); safe when none was started."""
    if _service is not None:
        await _service.shutdown()


# ----------------------------------------------------------------------------------------------------------------
# The tool
# ----------------------------------------------------------------------------------------------------------------


def _given(value: Any) -> bool:
    return value is not None and value is not False and value != [] and value != ""


def _parse_attempts(value: Any) -> tuple[tuple[str, str | None], ...]:
    allowed = f"'attempts' takes {MIN_ATTEMPTS} or {MAX_ATTEMPTS} entries of {{cli_name, model?}}."
    if not isinstance(value, list) or not MIN_ATTEMPTS <= len(value) <= MAX_ATTEMPTS:
        _fail(allowed, "attempts")
    attempts = []
    for entry in value:
        if not isinstance(entry, dict) or set(entry) - {"cli_name", "model"}:
            _fail(allowed, "attempts")
        name = str(entry.get("cli_name") or "").strip()
        if not name:
            _fail(f"Every attempt needs a cli_name. {allowed}", "attempts")
        attempts.append((name, str(entry.get("model") or "").strip() or None))
    return tuple(attempts)


def _parse_discard(value: Any) -> tuple[int, ...]:
    if not isinstance(value, list) or not value or any(type(item) is not int for item in value):
        _fail("'discard' takes a list of attempt numbers, for example [2].")
    return tuple(dict.fromkeys(value))


def _refuse_nested() -> None:
    """A CLI that Unison started may not use the tool at all, whatever the recursion limit for ``clink`` is."""
    try:
        depth = int(os.environ.get(CLINK_DEPTH_ENV_VAR, "") or 0)
    except ValueError:
        depth = 0
    if depth > 0:
        _fail(
            f"Recursion refused: this server runs inside a CLI that Unison started ({CLINK_DEPTH_ENV_VAR}={depth}), "
            f"and {TOOL_NAME} cannot be used from there.",
            "recursion",
        )


class CLinkAttemptsTool(BaseTool):
    """Run one task on several CLIs, each in its own worktree, and compare what they did."""

    def __init__(self) -> None:
        self._cli_names = get_registry().list_clients()
        super().__init__()  # type: ignore[no-untyped-call]

    def get_name(self) -> str:
        return TOOL_NAME

    def get_description(self) -> str:
        return (
            f"Give one task to {MIN_ATTEMPTS}-{MAX_ATTEMPTS} external AI CLIs at once, each in its own git worktree "
            "of the repository, and compare their changes. Each attempt is a paid CLI session: use this only when "
            "the user asks for several attempts. Unison never applies, merges or commits a result; the reply gives "
            "each patch and an apply command, and the user decides. Long runs return status='running' with a job_id: "
            "call again with only job_id (cancel=true stops all). Discard worktrees only when the user asks."
        )

    def get_annotations(self) -> dict[str, Any]:
        return {"readOnlyHint": False}

    def requires_model(self) -> bool:
        return False

    def get_model_category(self) -> ToolModelCategory:
        return ToolModelCategory.BALANCED

    def get_system_prompt(self) -> str:
        return ""

    def get_request_model(self) -> type[ToolRequest]:
        return ToolRequest

    async def prepare_prompt(self, request: Any) -> str:
        return ""

    def get_input_schema(self) -> dict[str, Any]:
        text = {"type": "string"}
        flag = {"type": "boolean"}
        attempt = {
            "type": "object",
            "properties": {
                "cli_name": {"type": "string", "enum": self._cli_names},
                "model": {**text, "description": "Passed to that CLI; omit for its default."},
            },
            "required": ["cli_name"],
            "additionalProperties": False,
        }
        properties = {
            "prompt": {**text, "description": "The task, the same for every attempt. Required to start."},
            "attempts": {
                "type": "array",
                "items": attempt,
                "description": f"{MIN_ATTEMPTS}-{MAX_ATTEMPTS} attempts; the same CLI may repeat. Required to start.",
            },
            "absolute_file_paths": {
                "type": "array",
                "items": text,
                "description": "Full paths of relevant files; each CLI gets the path in its own copy.",
            },
            "working_dir": {**text, "description": "Full path inside the repository; derived when omitted."},
            "include_uncommitted": {
                **flag,
                "description": "Copy uncommitted and untracked work into every attempt. Needed only when the checkout "
                "has some; ask the user if unsure.",
            },
            "idempotency_key": {**text, "description": "Repeating a start with the same key starts nothing new."},
            "wait_seconds": {"type": "integer", "description": "How long this call may wait (0-50, default 45)."},
            "job_id": {**text, "description": "Follow, cancel or discard an earlier group."},
            "cancel": {**flag, "description": "With job_id: stop every CLI of the group."},
            "list": {**flag, "description": "Show the groups that still have worktrees. Nothing else is needed."},
            "discard": {
                "type": "array",
                "items": {"type": "integer"},
                "description": "With job_id, only when the user asks: attempt numbers whose worktrees are removed. "
                "Their patches are kept.",
            },
        }
        return {"type": "object", "properties": properties, "required": [], "additionalProperties": False}

    async def execute(self, arguments: dict[str, Any]) -> list[TextContent]:
        _refuse_nested()
        # The handler's private argument; it removes any a caller sends.
        arguments = dict(arguments)
        mcp_roots = arguments.pop("_mcp_roots", None)
        rejection = execution_mode_rejection(TOOL_NAME, arguments, accepts_execution_mode=False)
        if rejection:
            _fail(rejection)
        arguments.pop("execution_mode", None)
        unknown = sorted(set(arguments) - _KEYS)
        if unknown:
            _fail(f"{TOOL_NAME} does not take: {', '.join(unknown)}. It takes: {', '.join(sorted(_KEYS))}.")
        try:
            return await self._dispatch(arguments, mcp_roots)
        except WorktreeError as exc:
            raise _error(exc.message, exc.code) from None
        except AttemptStoreError as exc:
            raise _error(str(exc), "attempts_store") from None

    async def _dispatch(self, arguments: dict[str, Any], mcp_roots: Any) -> list[TextContent]:
        service = get_attempts_service()
        budget = wait_budget(arguments.get("wait_seconds"), DEFAULT_WAIT_SECONDS, MAX_WAIT_SECONDS)
        given = {name for name in _KEYS if _given(arguments.get(name))}
        # An empty list is still a discard request (refused below), and false is an answer to include_uncommitted.
        given |= {name for name in ("discard", "include_uncommitted") if arguments.get(name) is not None}

        if "list" in given:
            others = given - {"list", "wait_seconds"}
            if others:
                _fail(f"'list' shows the kept groups and takes nothing else (got {', '.join(sorted(others))}).")
            return await service.list_groups()

        job_id = str(arguments.get("job_id") or "").strip()
        if not job_id:
            for name in ("cancel", "discard"):
                if name in given:
                    _fail(f"'{name}' needs the job_id of the group.")
            return await service.start(await self._checked_start(arguments, mcp_roots), budget)

        extra = sorted(given.intersection(_START_KEYS))
        if extra:
            _fail(f"With job_id, leave out {', '.join(extra)}: they only start a new group.")
        if "discard" in given:
            if "cancel" in given:
                _fail("Use either 'cancel' or 'discard': cancel first, then discard what was kept.")
            return await service.discard(job_id, _parse_discard(arguments["discard"]), budget)
        if "cancel" in given:
            return await service.cancel(job_id, budget)
        return await service.follow(job_id, budget)

    async def _checked_start(self, arguments: dict[str, Any], mcp_roots: Any) -> _Start:
        prompt = str(arguments.get("prompt") or "")
        if not prompt.strip():
            _fail("prompt is required to start a group (or pass job_id to follow an earlier one).")
        attempts = _parse_attempts(arguments.get("attempts"))
        files = arguments.get("absolute_file_paths") or []
        if not isinstance(files, list) or not all(isinstance(item, str) and os.path.isabs(item) for item in files):
            _fail("absolute_file_paths takes full (absolute) paths.")
        include = arguments.get("include_uncommitted")
        if include is not None and not isinstance(include, bool):
            _fail("include_uncommitted is true or false.")
        working_dir = str(arguments.get("working_dir") or "").strip() or None
        derivation = await CLinkTool().choose_directory(working_dir, files, mcp_roots)
        key = str(arguments.get("idempotency_key") or "").strip() or None
        fingerprint = request_fingerprint(
            {
                "prompt": prompt,
                "attempts": attempts,
                "files": files,
                "working_dir": working_dir,
                "include_uncommitted": include,
                # The same words about another project are another request.
                "directory": str(derivation.path),
            }
        )
        warnings = tuple(derivation.warnings)
        return _Start(prompt, attempts, tuple(files), derivation.path, include, key, fingerprint, warnings)

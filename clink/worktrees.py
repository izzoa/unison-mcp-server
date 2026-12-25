"""Git work for parallel clink attempts: one separate worktree per attempt, and its changes as one patch.

Every attempt starts from one recorded set of files, the *base*: the current commit's files, optionally with the
user's uncommitted work on top. A worktree is filled from the base with ``read-tree`` and never ``reset``, so a CLI
sees that uncommitted work as staged changes. Changes are saved by comparing files with the base, not commits.

The user's files, index, stash and branches are never changed. Temporary index files are used wherever git needs
one, hooks are switched off for Unison's own commands, and no git command runs through a shell, may prompt, or runs
without a time limit. The public coroutines do their work in a thread, away from the event loop. The ``*_blocking``
functions are the same work for callers that already run off the loop, such as the attempt store.

Needs git 2.18 or later (``status --no-renames``; ``worktree remove`` needs 2.17).
"""

from __future__ import annotations

import asyncio
import fnmatch
import hashlib
import os
import re
import shlex
import shutil
import signal
import stat
import subprocess
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeVar

from clink.workdir import broad_directory_reason
from utils.env import get_env
from utils.fs_snapshot import SnapshotDiff, classify_changes

__all__ = [
    "ATTEMPTS_DIR_ENV",
    "Base",
    "CheckoutState",
    "FileChange",
    "Repository",
    "SavedChanges",
    "Worktree",
    "WorktreeError",
    "apply_command",
    "attempts_dir",
    "compare_checkouts",
    "create_base",
    "create_worktrees",
    "find_git",
    "inspect_repository",
    "is_secret_name",
    "list_worktrees",
    "list_worktrees_blocking",
    "powershell_only",
    "remove_worktree",
    "remove_worktree_blocking",
    "save_changes",
    "save_changes_blocking",
    "snapshot_checkout",
    "snapshot_checkout_blocking",
]

ATTEMPTS_DIR_ENV = "CLINK_ATTEMPTS_DIR"

GIT_TIMEOUT = 60.0
#: For commands that read or write many files (checkout, diff, removal), including a Git LFS download.
GIT_FILES_TIMEOUT = 600.0

#: Variables that make git work on another repository or index. A CLI would inherit them.
_REDIRECT_VARS = (
    "GIT_DIR",
    "GIT_WORK_TREE",
    "GIT_INDEX_FILE",
    "GIT_COMMON_DIR",
    "GIT_OBJECT_DIRECTORY",
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    "GIT_NAMESPACE",
)
_CONFLICT_CODES = frozenset({"DD", "AU", "UD", "UA", "DU", "AA", "UU"})
_SECRET_PATTERNS = (
    ".env",
    ".env.*",
    "*.pem",
    "*.key",
    "*.p12",
    "*.pfx",
    "id_rsa*",
    "id_ed25519*",
    "credentials*.json",
    ".netrc",
    ".npmrc",
    ".pypirc",
    "*.tfvars",
)
_EXAMPLE_SUFFIXES = (".example", ".sample", ".template")  # of ``.env.*`` only
_GITLINK = "160000"
_MAX_NAMED = 10
_MAX_HASHED_BYTES = 20 * 1024 * 1024

T = TypeVar("T")


class WorktreeError(Exception):
    """A refusal or a git failure. ``code`` is machine-readable."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class Repository:
    """The user's checkout at the time of the call."""

    top: Path
    subdir: str  # the chosen directory relative to ``top``, "" for the top itself
    commit: str
    dirty: tuple[str, ...]  # changed and untracked, not ignored, relative to ``top``
    conflicts: tuple[str, ...]
    #: The git directory all worktrees of the repository share; it stays when a linked checkout is removed.
    common_dir: Path | None = None


@dataclass(frozen=True)
class Base:
    """The files every attempt starts from."""

    commit: str
    tree: str
    includes_uncommitted: bool
    left_out_uncommitted: tuple[str, ...] = ()  # the choice was not to include them
    left_out_secrets: tuple[str, ...] = ()
    left_out_repositories: tuple[str, ...] = ()  # untracked folders that are git repositories of their own
    submodules: tuple[str, ...] = ()  # empty in every worktree


@dataclass(frozen=True)
class Worktree:
    number: int
    path: Path
    directory: Path  # where the CLI starts


@dataclass(frozen=True)
class FileChange:
    path: str
    status: str  # "A", "M", "D" or "T"
    added: int | None  # None for a binary file
    removed: int | None


@dataclass(frozen=True)
class SavedChanges:
    patch: Path | None  # None when there are no changes
    patch_bytes: int = 0
    files: tuple[FileChange, ...] = ()
    new_ignored: tuple[str, ...] = ()
    unsaved: tuple[str, ...] = ()  # folders whose content a patch cannot hold
    new_commits: bool = False

    @property
    def has_anything_new(self) -> bool:
        """Whether removing the worktree would lose something, so that only a request may remove it."""
        return bool(self.files or self.new_ignored or self.unsaved or self.new_commits)


@dataclass(frozen=True)
class CheckoutState:
    """What is compared before and after a run. ``files`` maps each changed path to a fingerprint of it."""

    head: str
    branches: dict[str, str] = field(default_factory=dict)
    files: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"head": self.head, "branches": dict(self.branches), "files": dict(self.files)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CheckoutState:
        return cls(str(data["head"]), dict(data["branches"]), dict(data["files"]))


# ----------------------------------------------------------------------------------------------------------------
# Running git
# ----------------------------------------------------------------------------------------------------------------


def find_git() -> str | None:
    return shutil.which("git")


def _is_windows() -> bool:
    """A seam so that the Windows-only settings are testable elsewhere."""
    return os.name == "nt"


def _git_config() -> list[str]:
    settings = [
        f"core.hooksPath={os.devnull}",
        "core.fsmonitor=false",
        "core.splitIndex=false",
        "core.safecrlf=false",
        "submodule.recurse=false",
    ]
    if _is_windows():
        settings.append("core.longpaths=true")
    return [part for setting in settings for part in ("-c", setting)]


def _git_env(extra: Mapping[str, str] | None) -> dict[str, str]:
    env = {key: value for key, value in os.environ.items() if key not in _REDIRECT_VARS}
    env.update({"GIT_TERMINAL_PROMPT": "0", "GIT_OPTIONAL_LOCKS": "0", "LC_MESSAGES": "C"})
    env.update(extra or {})
    return env


def _kill(process: subprocess.Popen[bytes]) -> None:
    try:
        if os.name == "posix":
            os.killpg(process.pid, signal.SIGKILL)  # filters and helpers hold the pipes open
        else:
            process.kill()
    except (OSError, ProcessLookupError):
        pass


def _git(
    cwd: Path,
    args: Sequence[str],
    *,
    data: bytes | None = None,
    env: Mapping[str, str] | None = None,
    timeout: float = GIT_TIMEOUT,
    ok: Sequence[int] = (0,),
    output: Path | None = None,
) -> bytes:
    """Run one git command and return its output, or write it to ``output`` (created private)."""
    executable = find_git()
    if executable is None:
        raise WorktreeError("git_missing", "No git program was found.")
    command = [executable, *_git_config(), *args]
    sink = None
    try:
        if output is not None:
            sink = os.open(output, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with subprocess.Popen(  # noqa: S603
            command,
            cwd=cwd,
            env=_git_env(env),
            stdin=subprocess.DEVNULL if data is None else subprocess.PIPE,
            stdout=subprocess.PIPE if sink is None else sink,
            stderr=subprocess.PIPE,
            start_new_session=os.name == "posix",
        ) as process:
            try:
                out, err = process.communicate(data, timeout=timeout)
            except subprocess.TimeoutExpired:
                _kill(process)
                process.communicate()
                raise WorktreeError(
                    "git_timeout", f"git {args[0]} did not finish within {timeout:g} seconds."
                ) from None
    except OSError as exc:
        raise WorktreeError("git_failed", f"git {args[0]} could not run in {cwd}: {exc}") from None
    finally:
        if sink is not None:
            os.close(sink)
    if process.returncode not in ok:
        detail = err.decode("utf-8", "replace").strip()[-2000:]
        raise WorktreeError("git_failed", f"git {args[0]} failed: {detail or f'exit code {process.returncode}'}")
    return out or b""


def _text(cwd: Path, args: Sequence[str], **kwargs: Any) -> str:
    return os.fsdecode(_git(cwd, args, **kwargs)).rstrip("\r\n")


def _split(out: bytes) -> list[str]:
    return [os.fsdecode(part) for part in out.split(b"\0") if part]


def _join(paths: Sequence[str]) -> bytes:
    return b"".join(os.fsencode(path) + b"\0" for path in paths)


async def _in_thread(function: Callable[[], T]) -> T:
    """Run blocking work in a thread. A cancelled caller still waits for it, so nothing is left half done."""
    task = asyncio.ensure_future(asyncio.to_thread(function))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        await asyncio.wait([task])
        if not task.cancelled():
            task.exception()  # read, so that it is not logged as never retrieved
        raise


def _named(paths: Sequence[str]) -> str:
    shown = ", ".join(path if path.isprintable() else repr(path) for path in paths[:_MAX_NAMED])
    more = len(paths) - _MAX_NAMED
    return shown + (f" and {more} more" if more > 0 else "")


# ----------------------------------------------------------------------------------------------------------------
# Repository and base
# ----------------------------------------------------------------------------------------------------------------


def _status(cwd: Path, env: Mapping[str, str] | None = None) -> list[tuple[str, str]]:
    """``(XY, path)`` for everything changed or untracked and not ignored."""
    out = _git(
        cwd,
        ["status", "--porcelain=v1", "-z", "--untracked-files=all", "--no-renames", "--ignore-submodules=dirty"],
        env=env,
        timeout=GIT_FILES_TIMEOUT,
    )
    return [(entry[:2], entry[3:]) for entry in _split(out)]


def _inspect(directory: Path) -> Repository:
    if find_git() is None:
        raise WorktreeError("git_missing", "No git program was found.")
    redirected = [name for name in _REDIRECT_VARS if name in os.environ]
    if redirected:
        raise WorktreeError(
            "git_environment",
            f"The server's environment sets {', '.join(redirected)}. A CLI would inherit it and work on the wrong "
            "repository. Restart the server without it.",
        )
    try:
        found = _git(directory, ["rev-parse", "--show-toplevel", "--show-prefix"])
    except WorktreeError as exc:
        raise WorktreeError("not_a_repository", f"{directory} is not in a git checkout. {exc.message}") from None
    lines = os.fsdecode(found).split("\n")
    top = Path(os.path.realpath(lines[0]))
    subdir = lines[1].strip("/") if len(lines) > 1 else ""
    try:
        commit = _text(top, ["rev-parse", "--verify", "--quiet", "HEAD^{commit}"])
    except WorktreeError:
        raise WorktreeError("no_commit", f"The repository at {top} has no commit yet.") from None
    status = _status(top)
    common = _text(top, ["rev-parse", "--git-common-dir"])  # may be relative to ``top``
    return Repository(
        top=top,
        subdir=subdir,
        commit=commit,
        dirty=tuple(dict.fromkeys(path for _, path in status)),
        conflicts=tuple(path for code, path in status if code in _CONFLICT_CODES),
        common_dir=Path(os.path.realpath(top / common)),
    )


async def inspect_repository(directory: Path) -> Repository:
    """Check that ``directory`` lies in a checkout with a commit, and read its state without changing it."""
    return await _in_thread(lambda: _inspect(directory))


def is_secret_name(path: str) -> bool:
    name = path.rstrip("/").rsplit("/", 1)[-1].casefold()
    if name.startswith(".env.") and name.endswith(_EXAMPLE_SUFFIXES):
        return False
    return any(fnmatch.fnmatchcase(name, pattern) for pattern in _SECRET_PATTERNS)


def _index_entries(cwd: Path, env: Mapping[str, str]) -> dict[str, str]:
    """Mode of every path in an index."""
    entries = {}
    for entry in _split(_git(cwd, ["ls-files", "-s", "-z"], env=env)):
        meta, _, path = entry.partition("\t")
        entries[path] = meta.split(" ", 1)[0]
    return entries


def _copy_index(checkout: Path, folder: Path) -> dict[str, str]:
    """Environment that points git at a private copy of the checkout's index."""
    git_dir = Path(_text(checkout, ["rev-parse", "--absolute-git-dir"]))
    copy = folder / "index"
    if (git_dir / "index").exists():
        shutil.copy2(git_dir / "index", copy)  # with its time: git uses it to notice just-changed files
    return {"GIT_INDEX_FILE": str(copy)}


def _beyond_link(checkout: Path, path: str) -> bool:
    """Whether a folder on the way to ``path`` is now a symbolic link; git calls such a file gone."""
    current = checkout
    for part in path.split("/")[:-1]:
        current /= part
        if current.is_symlink():
            return True
    return False


def _stage(
    checkout: Path, env: Mapping[str, str], status: Sequence[tuple[str, str]], skip: Callable[[str], bool]
) -> list[str]:
    """Bring a private index up to the working files. Returns untracked repositories, which cannot be added."""
    untracked = {path for code, path in status if code == "??"}
    gitlinks = {path for path, mode in _index_entries(checkout, env).items() if mode == _GITLINK}
    add: list[str] = []
    remove: list[str] = []
    repositories: list[str] = []
    for code, path in {path: (code, path) for code, path in status}.values():
        if path.endswith("/"):
            repositories.append(path.rstrip("/"))
        elif code == "D " and path not in untracked:  # not "DU": after a CLI's merge, that file is there
            continue  # staged deletion; a file still there is ignored and must not come back
        elif skip(path):
            continue
        elif _beyond_link(checkout, path):
            remove.append(path)  # update-index would fail on it, and with it the whole save
        else:
            try:
                mode = os.lstat(checkout / path).st_mode
            except (FileNotFoundError, NotADirectoryError):
                remove.append(path)
                continue
            if stat.S_ISDIR(mode) and path not in gitlinks:
                remove.append(path)
            else:
                add.append(path)
    if remove:
        _git(checkout, ["update-index", "--force-remove", "-z", "--stdin"], data=_join(remove), env=env)
    if add:
        _git(
            checkout,
            ["update-index", "--add", "--remove", "--replace", "-z", "--stdin"],
            data=_join(add),
            env=env,
            timeout=GIT_FILES_TIMEOUT,
        )
    return repositories


def _tree_entries(cwd: Path, tree: str) -> dict[str, tuple[str, str]]:
    entries = {}
    for entry in _split(_git(cwd, ["ls-tree", "-r", "-z", "--full-tree", tree])):
        meta, _, path = entry.partition("\t")
        mode, _, sha = meta.split(" ", 2)
        entries[path] = (mode, sha)
    return entries


def _create_base(repository: Repository, include_uncommitted: bool | None) -> Base:
    top = repository.top
    if include_uncommitted is None and repository.dirty:
        raise WorktreeError(
            "uncommitted_changes",
            f"The checkout has uncommitted or untracked files: {_named(repository.dirty)}. Call again with "
            "include_uncommitted=true to copy them into every attempt (ignored files and likely secrets stay out), "
            "or include_uncommitted=false to start from the last commit.",
        )
    left_out_secrets: list[str] = []
    repositories: list[str] = []
    if include_uncommitted and repository.dirty:
        if repository.conflicts:
            raise WorktreeError(
                "merge_conflicts",
                f"The checkout has unresolved merge conflicts: {_named(repository.conflicts)}. Resolve them, or "
                "call with include_uncommitted=false.",
            )
        committed = _tree_entries(top, repository.commit)

        def secret(path: str) -> bool:
            return path not in committed and is_secret_name(path)

        with tempfile.TemporaryDirectory(prefix="unison-index-") as folder:
            env = _copy_index(top, Path(folder))
            status = _status(top)
            repositories = _stage(top, env, status, secret)
            staged = [path for path in _index_entries(top, env) if secret(path)]  # added by the user before
            if staged:
                _git(top, ["update-index", "--force-remove", "-z", "--stdin"], data=_join(staged), env=env)
            left_out_secrets = sorted({path for _, path in status if secret(path)} | set(staged))
            tree = _text(top, ["write-tree"], env=env)
    else:
        tree = _text(top, ["rev-parse", "--verify", f"{repository.commit}^{{tree}}"])
    return Base(
        commit=repository.commit,
        tree=tree,
        includes_uncommitted=bool(include_uncommitted) and bool(repository.dirty),
        left_out_uncommitted=() if include_uncommitted else repository.dirty,
        left_out_secrets=tuple(left_out_secrets),
        left_out_repositories=tuple(repositories),
        submodules=tuple(path for path, (mode, _) in _tree_entries(top, tree).items() if mode == _GITLINK),
    )


async def create_base(repository: Repository, include_uncommitted: bool | None) -> Base:
    """Record the files the attempts start from. ``None`` is accepted only for a clean checkout."""
    return await _in_thread(lambda: _create_base(repository, include_uncommitted))


# ----------------------------------------------------------------------------------------------------------------
# The attempts folder
# ----------------------------------------------------------------------------------------------------------------


def _home_attempts_dir() -> Path:
    return Path.home() / ".unison" / "attempts"


def _is_inside(path: Path, folder: Path) -> bool:
    """By file identity, so that another spelling of the same folder is still inside."""
    for candidate in (path, *path.parents):
        try:
            if os.path.samefile(candidate, folder):
                return True
        except OSError:
            continue
    return False


def attempts_dir(source_repository: Path | None = None) -> Path:
    """The folder for worktrees, records and patches, created private. Refuses an unsafe ``CLINK_ATTEMPTS_DIR``."""
    configured = (get_env(ATTEMPTS_DIR_ENV) or "").strip()

    def refuse(reason: str) -> WorktreeError:
        which = f"{ATTEMPTS_DIR_ENV}={configured!r}" if configured else "The default attempts folder"
        advice = "" if configured else f" Set {ATTEMPTS_DIR_ENV} to a private folder of your own."
        return WorktreeError("attempts_dir", f"{which} {reason}.{advice}")

    try:
        path = Path(configured).expanduser() if configured else _home_attempts_dir()
    except RuntimeError:
        raise refuse("cannot be found, because there is no home folder") from None
    if not path.is_absolute():
        raise refuse("is not a full path")
    broad = broad_directory_reason(path)
    if broad:
        raise refuse(f"is {broad}")
    path = Path(os.path.realpath(path))
    if source_repository is not None and _is_inside(path, source_repository):
        raise refuse(f"is inside the repository {source_repository}")
    try:
        if not configured:
            path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        path.mkdir(mode=0o700, parents=True, exist_ok=True)
        info = path.stat()
    except OSError as exc:
        raise refuse(f"cannot be used ({exc.strerror})") from None
    if os.name == "posix":
        if info.st_uid != os.getuid():
            raise refuse("belongs to another user")
        if stat.S_IMODE(info.st_mode) & 0o077:
            raise refuse(f"is open to other users. Fix it with: chmod 700 {shlex.quote(str(path))}")
    return path


# ----------------------------------------------------------------------------------------------------------------
# Worktrees
# ----------------------------------------------------------------------------------------------------------------


def _explain(error: WorktreeError) -> WorktreeError:
    lowered = error.message.lower()
    if "filename too long" in lowered or "file name too long" in lowered or "path too long" in lowered:
        return WorktreeError(
            "path_too_long",
            f"{error.message}\nA path in the worktree is too long. Set {ATTEMPTS_DIR_ENV} to a shorter folder.",
        )
    return WorktreeError("worktree_failed", error.message)


def _discard_new(repository: Path, paths: Sequence[Path]) -> None:
    """Undo worktrees this call created. No CLI has run in them, so nothing can be lost."""
    for path in paths:
        try:
            _git(repository, ["worktree", "remove", "--force", str(path)], timeout=GIT_FILES_TIMEOUT)
        except WorktreeError:
            pass  # never registered, or only partly made
        shutil.rmtree(path, ignore_errors=True)


def _create_worktrees(repository: Repository, base: Base, folder: Path, group_id: str, count: int) -> list[Worktree]:
    paths = [folder / f"{group_id}-{number}" for number in range(1, count + 1)]
    for path in paths:
        if os.path.lexists(path):
            raise WorktreeError("worktree_failed", f"{path} exists already.")
    created: list[Path] = []
    worktrees = []
    try:
        for number, path in enumerate(paths, 1):
            created.append(path)
            _git(
                repository.top,
                ["worktree", "add", "--detach", "--no-checkout", str(path), base.commit],
                timeout=GIT_FILES_TIMEOUT,
            )
            _git(path, ["read-tree", "--reset", "-u", base.tree], timeout=GIT_FILES_TIMEOUT)
            directory = path / repository.subdir if repository.subdir else path
            directory.mkdir(parents=True, exist_ok=True)  # it may hold only files that were not copied
            worktrees.append(Worktree(number, path, directory))
    except BaseException as exc:
        _discard_new(repository.top, created)
        if isinstance(exc, WorktreeError):
            raise _explain(exc) from None
        if isinstance(exc, OSError):
            raise _explain(WorktreeError("worktree_failed", str(exc))) from None
        raise
    return worktrees


async def create_worktrees(
    repository: Repository, base: Base, folder: Path, group_id: str, count: int
) -> list[Worktree]:
    """``folder/<group_id>-<n>`` for each attempt, all from ``base``; on any failure none of them remains."""
    task = asyncio.ensure_future(asyncio.to_thread(_create_worktrees, repository, base, folder, group_id, count))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        await asyncio.wait([task])
        if not task.cancelled() and task.exception() is None:
            made = [worktree.path for worktree in task.result()]
            await _in_thread(lambda: _discard_new(repository.top, made))
        raise


def _from(repository: Path, git_dir: Path | None) -> tuple[Path, dict[str, str] | None]:
    """Where to run a command on the repository as a whole: its common git directory when that is known, because
    the user's checkout may have been a linked worktree that is gone."""
    if git_dir is not None and git_dir.is_absolute() and git_dir.is_dir():
        return git_dir, {"GIT_DIR": str(git_dir)}
    return repository, None


def list_worktrees_blocking(repository: Path, git_dir: Path | None = None) -> list[Path]:
    cwd, env = _from(repository, git_dir)
    out = os.fsdecode(_git(cwd, ["worktree", "list", "--porcelain"], env=env))
    return [Path(line[len("worktree ") :]) for line in out.splitlines() if line.startswith("worktree ")]


async def list_worktrees(repository: Path) -> list[Path]:
    return await _in_thread(lambda: list_worktrees_blocking(repository))


def _same_path(first: Path, second: Path) -> bool:
    try:
        return os.path.samefile(first, second)
    except OSError:
        return os.path.realpath(first) == os.path.realpath(second)


def remove_worktree_blocking(repository: Path, worktree: Path, folder: Path, git_dir: Path | None = None) -> None:
    if not worktree.is_absolute() or worktree.is_symlink() or not _same_path(worktree.parent, folder):
        raise WorktreeError("not_a_worktree", f"{worktree} does not lie directly in {folder}. Nothing was removed.")
    if not any(_same_path(worktree, listed) for listed in list_worktrees_blocking(repository, git_dir)):
        raise WorktreeError("not_a_worktree", f"git does not list {worktree} as a worktree of {repository}.")
    cwd, env = _from(repository, git_dir)
    _git(cwd, ["worktree", "remove", "--force", str(worktree)], env=env, timeout=GIT_FILES_TIMEOUT)


async def remove_worktree(repository: Path, worktree: Path, folder: Path) -> None:
    """Remove one worktree with everything in it. The caller saves its changes first."""
    await _in_thread(lambda: remove_worktree_blocking(repository, worktree, folder))


# ----------------------------------------------------------------------------------------------------------------
# Saving changes
# ----------------------------------------------------------------------------------------------------------------


def _is_bookkeeping(paths: Sequence[str], patterns: tuple[str, ...]) -> set[str]:
    _, bookkeeping = classify_changes(SnapshotDiff(created=list(paths)), patterns)
    return set(bookkeeping.created)


_DIFF = ["diff", "--cached", "--no-renames", "--no-ext-diff", "--no-textconv", "--ignore-submodules=dirty"]
_OBJECT_ID = re.compile(r"[0-9a-f]{40,64}")


def _changed(worktree: Path, env: Mapping[str, str], tree: str) -> list[tuple[str, str]]:
    parts = _split(_git(worktree, [*_DIFF, "--name-status", "-z", tree], env=env, timeout=GIT_FILES_TIMEOUT))
    return list(zip(parts[0::2], parts[1::2], strict=True))


def _leave_out(worktree: Path, env: Mapping[str, str], tree: str, patterns: tuple[str, ...]) -> None:
    """Take new bookkeeping files and new ignored files (a CLI can force-add them) out of the private index."""
    added = [path for status, path in _changed(worktree, env, tree) if status == "A"]
    if not added:
        return
    unwanted = _is_bookkeeping(added, patterns)
    # "./" keeps git from reading a name that starts with ":" as pathspec magic, which fails the command
    names = _join([f"./{path}" for path in added])
    ignored = _git(worktree, ["check-ignore", "--no-index", "-z", "--stdin"], data=names, env=env, ok=(0, 1))
    unwanted.update(path.removeprefix("./") for path in _split(ignored))
    if unwanted:
        _git(worktree, ["update-index", "--force-remove", "-z", "--stdin"], data=_join(sorted(unwanted)), env=env)


def save_changes_blocking(
    worktree: Path,
    *,
    base_tree: str,
    base_commit: str,
    patch_path: Path,
    ignore_patterns: tuple[str, ...] = (),
    submodules: Sequence[str] = (),
) -> SavedChanges:
    """Write everything that differs from the base to ``patch_path``. The worktree and its index stay as they are.

    ``ignore_patterns`` are the agent's ``fs_violation_ignore_patterns``. Without changes no file is written and an
    earlier patch is left alone.
    """
    if not (_OBJECT_ID.fullmatch(base_tree) and _OBJECT_ID.fullmatch(base_commit)):
        # They come from a record on disk and are passed to git, which would read "--output=..." as an option.
        raise WorktreeError("save_failed", "The group's record does not name a valid base commit and tree.")
    top = Path(_text(worktree, ["rev-parse", "--show-toplevel"]))
    if not _same_path(top, worktree):
        raise WorktreeError("not_a_worktree", f"{worktree} is no longer a worktree of its own (git finds {top}).")
    head = _text(worktree, ["rev-parse", "--verify", "HEAD"])
    with tempfile.TemporaryDirectory(prefix="unison-index-") as folder:
        env = _copy_index(worktree, Path(folder))
        repositories = _stage(worktree, env, _status(worktree, env), lambda path: False)
        _leave_out(worktree, env, base_tree, ignore_patterns)

        statuses = _changed(worktree, env, base_tree)
        counts: dict[str, tuple[int | None, int | None]] = {}
        for entry in _split(_git(worktree, [*_DIFF, "--numstat", "-z", base_tree], env=env, timeout=GIT_FILES_TIMEOUT)):
            added, removed, path = entry.split("\t", 2)
            counts[path] = (None, None) if added == "-" else (int(added), int(removed))
        files = tuple(FileChange(path, status, *counts.get(path, (0, 0))) for status, path in statuses)

        ignored = _split(
            _git(
                worktree,
                [
                    "ls-files",
                    "-z",
                    "--others",
                    "--ignored",
                    "--exclude-standard",
                    "--directory",
                    "--no-empty-directory",
                ],
                env=env,
                timeout=GIT_FILES_TIMEOUT,
            )
        )
        bookkeeping = _is_bookkeeping(ignored, ignore_patterns)
        # Also a repository the CLI made and committed: the patch names its commit, not its files.
        gitlinks = [path for path, mode in _index_entries(worktree, env).items() if mode == _GITLINK]

        size = 0
        patch: Path | None = None
        if files:
            partial = patch_path.with_name(patch_path.name + ".tmp")
            try:
                _git(
                    worktree,
                    [*_DIFF, "--binary", "--full-index", "--no-color", "--submodule=short"]
                    # --unified: with the user's diff.context=0, git apply would refuse the patch
                    + ["--unified=3", "--src-prefix=a/", "--dst-prefix=b/", base_tree],
                    env=env,
                    timeout=GIT_FILES_TIMEOUT,
                    output=partial,
                )
                size = partial.stat().st_size
                os.replace(partial, patch_path)
            except OSError as exc:
                raise WorktreeError("save_failed", f"The patch {patch_path} could not be written: {exc}") from None
            finally:
                partial.unlink(missing_ok=True)
            patch = patch_path
    filled = []
    for name in dict.fromkeys([*submodules, *gitlinks]):
        try:
            if any((worktree / name).iterdir()):
                filled.append(name)
        except OSError:
            continue
    return SavedChanges(
        patch=patch,
        patch_bytes=size,
        files=files,
        new_ignored=tuple(path for path in ignored if path not in bookkeeping),
        unsaved=tuple(dict.fromkeys([*repositories, *filled])),
        new_commits=head != base_commit,
    )


async def save_changes(
    worktree: Path,
    *,
    base_tree: str,
    base_commit: str,
    patch_path: Path,
    ignore_patterns: tuple[str, ...] = (),
    submodules: Sequence[str] = (),
) -> SavedChanges:
    """``save_changes_blocking`` in a thread."""
    return await _in_thread(
        lambda: save_changes_blocking(
            worktree,
            base_tree=base_tree,
            base_commit=base_commit,
            patch_path=patch_path,
            ignore_patterns=ignore_patterns,
            submodules=submodules,
        )
    )


# ----------------------------------------------------------------------------------------------------------------
# Applying, and watching the user's checkout
# ----------------------------------------------------------------------------------------------------------------


def _quote_windows(text: str) -> str:
    """Double quotes, which PowerShell and cmd both read. A path that either would change inside them gets
    PowerShell's single quotes (see :func:`_needs_powershell`), which cmd does not read, so nothing is applied
    to another path there.
    Inside single quotes it reads every curly single quote as ``'``, so those are doubled as well.
    """
    if _needs_powershell(text):
        return "'" + re.sub("(['\u2018\u2019\u201a\u201b])", r"\1\1", text) + "'"
    return f'"{text}"'


def _needs_powershell(*paths: Path | str) -> bool:
    """Whether these paths are quoted for PowerShell only: it changes ``$``, backticks and curly double quotes inside
    double quotes, and cmd expands ``%NAME%`` inside them.
    """
    return any(mark in str(path) for path in paths for mark in "%$`\u201c\u201d\u201e")


def powershell_only(checkout: Path | str, patch: Path | str) -> bool:
    """Whether :func:`apply_command` gives, here, a command that works in PowerShell and not in ``cmd``."""
    return _is_windows() and _needs_powershell(checkout, patch)


def apply_command(checkout: Path | str, patch: Path | str, *, windows: bool | None = None) -> str:
    """The command the user may run. ``git apply`` is all or nothing and changes only working files.

    ``--whitespace=nowarn`` keeps a user's ``apply.whitespace=error`` (or ``fix``) from refusing or rewriting it.
    """
    quote = _quote_windows if (_is_windows() if windows is None else windows) else shlex.quote
    return f"git -C {quote(str(checkout))} apply --whitespace=nowarn {quote(str(patch))}"


def _fingerprint(path: Path) -> str:
    try:
        info = os.lstat(path)
        if stat.S_ISLNK(info.st_mode):
            return "link:" + os.readlink(path)
        if not stat.S_ISREG(info.st_mode):
            return "other"
        if info.st_size > _MAX_HASHED_BYTES:
            return f"large:{info.st_size}:{info.st_mtime_ns}"
        digest = hashlib.sha256()
        with open(path, "rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                digest.update(block)
        return f"{stat.S_IMODE(info.st_mode):o}:{digest.hexdigest()}"
    except FileNotFoundError:
        return "missing"
    except OSError:
        return "unreadable"


def _snapshot(top: Path) -> CheckoutState:
    head = _text(top, ["rev-parse", "HEAD"])
    ref = _text(top, ["symbolic-ref", "--quiet", "HEAD"], ok=(0, 1))
    listed = _text(top, ["for-each-ref", "--format=%(objectname) %(refname:short)", "refs/heads"])
    branches = {}
    for line in listed.splitlines():
        sha, _, name = line.partition(" ")
        branches[name] = sha
    files = {path: f"{code} {_fingerprint(top / path)}" for code, path in _status(top)}
    return CheckoutState(f"{ref} {head}", branches, files)


def snapshot_checkout_blocking(top: Path) -> CheckoutState:
    return _snapshot(top)


async def snapshot_checkout(top: Path) -> CheckoutState:
    return await _in_thread(lambda: _snapshot(top))


def compare_checkouts(before: CheckoutState, after: CheckoutState, *, later: bool = False) -> list[str]:
    """Warnings about differences, without saying who made them. ``later``: the run did not reach its end, so the
    comparison is made at some time after it."""

    def differing(old: Mapping[str, str], new: Mapping[str, str]) -> list[str]:
        return sorted(key for key in old.keys() | new.keys() if old.get(key) != new.get(key))

    changed = []
    if files := differing(before.files, after.files):
        changed.append(f"files: {_named(files)}")
    if branches := differing(before.branches, after.branches):
        changed.append(f"branches: {_named(branches)}")
    if before.head != after.head:
        changed.append("the current commit or branch")
    if not changed:
        return []
    listed = "; ".join(changed)
    if later:
        return [
            f"Your checkout changed since the attempts started ({listed}). The server stopped during the run, so this "
            "was compared later. It may have been you or one of the CLIs."
        ]
    return [f"Your checkout changed while the attempts ran ({listed}). It may have been you or one of the CLIs."]

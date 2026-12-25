"""clink/worktrees.py on real temporary git repositories."""

import asyncio
import os
import shutil
import stat
import subprocess
import threading
from pathlib import Path

import pytest

from clink import worktrees
from clink.worktrees import (
    WorktreeError,
    apply_command,
    attempts_dir,
    compare_checkouts,
    create_base,
    create_worktrees,
    inspect_repository,
    is_secret_name,
    list_worktrees,
    remove_worktree,
    save_changes,
    snapshot_checkout,
)

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")

_REAL_HOME_ATTEMPTS = worktrees._home_attempts_dir  # taken before conftest's fixture replaces it


@pytest.fixture(autouse=True)
def _isolated_git(tmp_path, monkeypatch):
    """No developer or system git settings, and no redirection from a surrounding git hook."""
    for name in worktrees._REDIRECT_VARS:
        monkeypatch.delenv(name, raising=False)
    config = tmp_path / "gitconfig"
    config.write_text(
        "[user]\n\tname = T\n\temail = t@example.com\n[init]\n\tdefaultBranch = main\n"
        '[protocol "file"]\n\tallow = always\n'
    )
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(config))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    (tmp_path / "home").mkdir()


def git(cwd, *args, check=True):
    done = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=False)
    if check:
        assert done.returncode == 0, done.stderr
    return done.stdout


def write(root, name, content="x\n"):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content if isinstance(content, bytes) else content.encode())
    return path


def make_repo(path, files=None):
    path.mkdir(parents=True)
    git(path, "init", "-q")
    for name, content in (files or {"a.txt": "one\ntwo\nthree\n"}).items():
        write(path, name, content)
    git(path, "add", "-A")
    git(path, "commit", "-qm", "initial")
    return path


@pytest.fixture
def repo(tmp_path):
    return make_repo(
        tmp_path / "user repo",
        {
            "a.txt": "one\ntwo\nthree\n",
            "staged.txt": "s\n",
            "gone.txt": "g\n",
            "old name.txt": "rename me\n",
            "bin.dat": b"\x00\x01\x02",
            "run.sh": "#!/bin/sh\n",
            ".gitignore": "*.log\n.env\nbuild/\n",
            "pkg/mod.py": "m = 1\n",
        },
    )


def user_state(repo):
    return (
        git(repo, "status", "--porcelain", "--untracked-files=all"),
        git(repo, "diff", "--cached"),
        git(repo, "diff"),
        git(repo, "stash", "list"),
        git(repo, "branch", "-a", "-v"),
        git(repo, "rev-parse", "HEAD"),
        (repo / ".git" / "index").read_bytes(),
    )


def make_dirty(repo):
    write(repo, "staged.txt", "staged change\n")
    git(repo, "add", "staged.txt")
    write(repo, "a.txt", "one\nTWO\nthree\n")
    (repo / "gone.txt").unlink()
    git(repo, "mv", "old name.txt", "new name.txt")
    write(repo, "bin.dat", b"\x00\xff\x00")
    write(repo, "untracked dir/new.txt", "new\n")
    write(repo, "debug.log", "ignored\n")
    write(repo, ".env", "SECRET=1\n")


async def start(repo, include=None, count=1, directory=None, group="abc12345"):
    repository = await inspect_repository(directory or repo)
    base = await create_base(repository, include)
    folder = attempts_dir(repository.top)
    trees = await create_worktrees(repository, base, folder, group, count)
    return repository, base, folder, trees


async def save(tree, base, folder, patterns=()):
    return await save_changes(
        tree.path,
        base_tree=base.tree,
        base_commit=base.commit,
        patch_path=folder / f"{tree.path.name}.patch",
        ignore_patterns=patterns,
        submodules=base.submodules,
    )


def run_apply(repo, patch):
    command = apply_command(repo, patch, windows=False)
    return subprocess.run(command, shell=True, capture_output=True, text=True, check=False)


def files_of(root):
    return {
        str(p.relative_to(root)): p.read_bytes()
        for p in root.rglob("*")
        if p.is_file() and ".git" not in p.relative_to(root).parts
    }


# ----- repository checks -----------------------------------------------------------------------------------------


async def test_not_a_repository_and_no_commit(tmp_path):
    plain = tmp_path / "plain"
    plain.mkdir()
    with pytest.raises(WorktreeError) as error:
        await inspect_repository(plain)
    assert error.value.code == "not_a_repository"
    empty = tmp_path / "empty"
    empty.mkdir()
    git(empty, "init", "-q")
    with pytest.raises(WorktreeError) as error:
        await inspect_repository(empty)
    assert error.value.code == "no_commit"


@pytest.mark.parametrize("name", ["GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_COMMON_DIR"])
async def test_redirected_git_environment_is_refused(repo, monkeypatch, name):
    monkeypatch.setenv(name, str(repo / ".git"))
    with pytest.raises(WorktreeError) as error:
        await inspect_repository(repo)
    assert error.value.code == "git_environment" and name in error.value.message


async def test_git_has_a_time_limit_and_no_prompt(repo):
    git(repo, "config", "alias.hang", "!sleep 30")
    with pytest.raises(WorktreeError) as error:
        worktrees._git(repo, ["hang"], timeout=0.3)
    assert error.value.code == "git_timeout"
    assert worktrees._git_env(None)["GIT_TERMINAL_PROMPT"] == "0"


# ----- uncommitted work, secrets, ignored files ------------------------------------------------------------------


async def test_dirty_checkout_without_a_choice_stops_and_names_files(repo, _private_attempts_dir):
    write(repo, "a.txt", "changed\n")
    write(repo, "extra.txt")
    repository = await inspect_repository(repo)
    with pytest.raises(WorktreeError) as error:
        await create_base(repository, None)
    assert error.value.code == "uncommitted_changes"
    assert "a.txt" in error.value.message and "extra.txt" in error.value.message
    assert len(await list_worktrees(repository.top)) == 1


async def test_clean_checkout_starts_without_asking(repo):
    write(repo, "debug.log")  # ignored files do not make it dirty
    _, base, _, (tree,) = await start(repo)
    assert not base.includes_uncommitted and base.left_out_uncommitted == ()
    assert tree.path.parent == attempts_dir()
    assert git(tree.path, "status", "--porcelain") == ""
    assert not (tree.path / "debug.log").exists()


async def test_leaving_uncommitted_work_out(repo):
    make_dirty(repo)
    before = user_state(repo)
    _, base, _, (tree,) = await start(repo, include=False)
    assert git(tree.path, "status", "--porcelain") == ""
    assert (tree.path / "a.txt").read_text() == "one\ntwo\nthree\n"
    assert "a.txt" in base.left_out_uncommitted
    assert user_state(repo) == before


async def test_including_uncommitted_work(repo):
    make_dirty(repo)
    before = user_state(repo)
    _, base, folder, trees = await start(repo, include=True, count=2)
    assert user_state(repo) == before  # partly staged work, stash and branches included
    expected = {k: v for k, v in files_of(repo).items() if k not in ("debug.log", ".env")}
    for tree in trees:
        assert files_of(tree.path) == expected
        assert git(tree.path, "diff") == ""  # the CLI sees the work as staged
        assert "staged.txt" in git(tree.path, "diff", "--cached", "--name-only")
        saved = await save(tree, base, folder)
        assert saved.patch is None and not saved.has_anything_new


async def test_secret_files_are_left_out(repo):
    write(repo, "server.pem", "KEY\n")
    write(repo, "conf/credentials-prod.json", "{}\n")
    write(repo, ".env.local", "S=1\n")
    write(repo, ".env.example", "S=\n")
    write(repo, "id_rsa", "KEY\n")
    git(repo, "add", "id_rsa")  # staged but never committed
    before = user_state(repo)
    _, base, _, (tree,) = await start(repo, include=True)
    assert base.left_out_secrets == (".env.local", "conf/credentials-prod.json", "id_rsa", "server.pem")
    present = files_of(tree.path)
    assert ".env.example" in present and not set(base.left_out_secrets) & set(present)
    assert user_state(repo) == before


async def test_committed_secret_name_is_copied_with_its_change(tmp_path):
    repo = make_repo(tmp_path / "r", {"test.pem": "old\n"})
    write(repo, "test.pem", "new\n")
    _, base, _, (tree,) = await start(repo, include=True)
    assert (tree.path / "test.pem").read_text() == "new\n" and base.left_out_secrets == ()


def test_secret_names():
    for name in [".env", ".ENV", "a/b/.env.prod", "x.key", "x.p12", "x.pfx", "id_ed25519.pub", ".netrc", "p.tfvars"]:
        assert is_secret_name(name), name
    for name in [".env.example", ".env.sample", ".env.template", ".env.prod.example", "env", "credentials.py"]:
        assert not is_secret_name(name), name


async def test_staged_removal_of_a_now_ignored_file_does_not_copy_it(repo):
    write(repo, "local.cfg", "v\n")
    git(repo, "add", "local.cfg")
    git(repo, "commit", "-qm", "cfg")
    git(repo, "rm", "-q", "--cached", "local.cfg")
    write(repo, ".gitignore", "local.cfg\n")
    _, _, _, (tree,) = await start(repo, include=True)
    assert not (tree.path / "local.cfg").exists()


async def test_merge_conflict(repo):
    git(repo, "switch", "-qc", "other")
    write(repo, "a.txt", "theirs\n")
    git(repo, "commit", "-qam", "theirs")
    git(repo, "switch", "-q", "main")
    write(repo, "a.txt", "ours\n")
    git(repo, "commit", "-qam", "ours")
    git(repo, "merge", "other", check=False)
    repository = await inspect_repository(repo)
    with pytest.raises(WorktreeError) as error:
        await create_base(repository, True)
    assert error.value.code == "merge_conflicts" and "a.txt" in error.value.message
    assert (await create_base(repository, False)).tree


# ----- worktrees -------------------------------------------------------------------------------------------------


async def test_subdirectory_and_untouched_checkout(repo):
    repository, _, _, trees = await start(repo, count=2, directory=repo / "pkg")
    assert repository.subdir == "pkg"
    assert [t.directory for t in trees] == [t.path / "pkg" for t in trees]
    assert [t.path.name for t in trees] == ["abc12345-1", "abc12345-2"]
    assert (trees[0].path / "a.txt").exists()
    assert git(repo, "status", "--porcelain") == ""
    assert git(trees[0].path, "branch", "--show-current") == ""


async def test_no_hook_runs(repo, tmp_path):
    marker = tmp_path / "hook-ran"
    for name in ("post-checkout", "post-index-change", "reference-transaction"):
        hook = write(repo, f".git/hooks/{name}", f"#!/bin/sh\necho {name} >> '{marker}'\n")
        hook.chmod(0o755)
    write(repo, "a.txt", "changed\n")
    _, base, folder, (tree,) = await start(repo, include=True)
    await save(tree, base, folder)
    assert not marker.exists()


async def test_second_worktree_failing_removes_the_first(repo, monkeypatch):
    real = worktrees._git
    fills = []

    def failing(cwd, args, **kwargs):
        if args[0] == "read-tree":
            fills.append(cwd)
            if len(fills) == 2:
                raise WorktreeError("git_failed", "error: unable to create file: Filename too long")
        return real(cwd, args, **kwargs)

    monkeypatch.setattr(worktrees, "_git", failing)
    with pytest.raises(WorktreeError) as error:
        await start(repo, count=2)
    assert error.value.code == "path_too_long"
    assert "unable to create file" in error.value.message and "CLINK_ATTEMPTS_DIR" in error.value.message
    assert list(attempts_dir().iterdir()) == []
    assert len(await list_worktrees(repo)) == 1


async def test_existing_folder_is_not_touched(repo):
    keep = write(attempts_dir(), "abc12345-2/keep.txt")
    with pytest.raises(WorktreeError):
        await start(repo, count=2)
    assert keep.exists() and len(await list_worktrees(repo)) == 1


async def test_cancel_during_creation_leaves_nothing(repo, monkeypatch):
    real = worktrees._git
    reached, release = threading.Event(), threading.Event()

    def slow(cwd, args, **kwargs):
        if args[0] == "read-tree":
            reached.set()
            release.wait(10)
        return real(cwd, args, **kwargs)

    monkeypatch.setattr(worktrees, "_git", slow)
    task = asyncio.create_task(start(repo, count=2))
    await asyncio.to_thread(reached.wait, 10)
    task.cancel()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert list(attempts_dir().iterdir()) == []
    assert len(await list_worktrees(repo)) == 1


async def test_submodule_is_empty_and_reported_and_writing_into_it_is_noticed(repo, tmp_path):
    library = make_repo(tmp_path / "library", {"lib.py": "x\n"})
    git(repo, "submodule", "add", "-q", str(library), "vendor/lib")
    git(repo, "commit", "-qm", "sub")
    _, base, folder, (tree,) = await start(repo)
    assert base.submodules == ("vendor/lib",)
    assert list((tree.path / "vendor/lib").iterdir()) == []
    assert not (await save(tree, base, folder)).has_anything_new
    write(tree.path, "vendor/lib/lost.py")
    saved = await save(tree, base, folder)
    assert saved.unsaved == ("vendor/lib",) and saved.has_anything_new


async def test_repository_that_is_a_submodule(repo, tmp_path):
    library = make_repo(tmp_path / "library", {"lib.py": "x\n"})
    git(repo, "submodule", "add", "-q", str(library), "vendor/lib")
    git(repo, "commit", "-qm", "sub")
    inner = repo / "vendor/lib"
    write(inner, "lib.py", "dirty\n")
    repository, base, folder, (tree,) = await start(repo, include=True, directory=inner)
    assert repository.top == Path(os.path.realpath(inner))
    assert (tree.path / "lib.py").read_text() == "dirty\n"
    write(tree.path, "lib.py", "better\n")
    saved = await save(tree, base, folder)
    assert run_apply(inner, saved.patch).returncode == 0
    assert (inner / "lib.py").read_text() == "better\n"


async def test_sparse_checkout(repo):
    write(repo, "other/far.txt")
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "far")
    git(repo, "sparse-checkout", "set", "pkg")
    _, base, folder, (tree,) = await start(repo)
    assert (tree.path / "pkg/mod.py").exists() and not (tree.path / "other").exists()
    write(tree.path, "pkg/mod.py", "m = 2\n")
    write(tree.path, "outside/new.txt")
    saved = await save(tree, base, folder)
    assert [(f.status, f.path) for f in saved.files] == [("A", "outside/new.txt"), ("M", "pkg/mod.py")]
    assert run_apply(repo, saved.patch).returncode == 0


@pytest.mark.skipif(shutil.which("git-lfs") is None, reason="git-lfs is not installed")
async def test_lfs_content_and_failure(tmp_path):
    repo = make_repo(tmp_path / "r")
    git(repo, "lfs", "install", "--local")
    git(repo, "lfs", "track", "*.big")
    write(repo, "data.big", "large content\n")
    os.utime(repo / "data.big", (1_600_000_000, 1_600_000_000))  # else status may clean it again, restoring the object
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "lfs")
    _, _, _, (tree,) = await start(repo)
    assert (tree.path / "data.big").read_text() == "large content\n"
    shutil.rmtree(repo / ".git" / "lfs" / "objects")
    with pytest.raises(WorktreeError) as error:
        await start(repo, group="ffff0000")
    assert error.value.code == "worktree_failed" and "data.big" in error.value.message
    assert not (attempts_dir() / "ffff0000-1").exists()


# ----- saving and applying ---------------------------------------------------------------------------------------


def make_every_change(root):
    write(root, "a.txt", "one\ntrailing space \nthree\n")
    write(root, "staged.txt", "changed and staged\n")
    git(root, "add", "staged.txt")
    (root / "gone.txt").unlink()
    (root / "old name.txt").rename(root / "renamed file.txt")
    write(root, "bin.dat", bytes(range(256)))
    (root / "run.sh").chmod(0o755)
    write(root, "brand new.bin", b"\x00new\x00")
    write(root, "deep/er/added.txt", "no newline at end")
    (root / "pkg" / "mod.py").unlink()
    (root / "pkg").rmdir()
    write(root, "pkg", "now a file\n")


async def test_every_kind_of_change_survives_save_and_apply(repo):
    git(repo, "config", "apply.whitespace", "error")
    _, base, folder, (tree,) = await start(repo)
    write(tree.path, "committed.txt", "by the CLI\n")
    git(tree.path, "add", "-A")
    git(tree.path, "commit", "-qm", "cli work")
    make_every_change(tree.path)
    index_before = git(tree.path, "diff", "--cached", "--name-status")

    saved = await save(tree, base, folder)

    assert git(tree.path, "diff", "--cached", "--name-status") == index_before
    assert saved.new_commits and saved.patch_bytes == saved.patch.stat().st_size
    assert stat.S_IMODE(saved.patch.stat().st_mode) == 0o600
    by_path = {f.path: f for f in saved.files}
    assert by_path["committed.txt"].status == "A" and by_path["gone.txt"].status == "D"
    assert by_path["bin.dat"].added is None and by_path["a.txt"].added == 1

    head = git(repo, "rev-parse", "HEAD")
    done = run_apply(repo, saved.patch)
    assert done.returncode == 0, done.stderr
    assert files_of(repo) == files_of(tree.path)
    assert os.access(repo / "run.sh", os.X_OK)
    assert git(repo, "rev-parse", "HEAD") == head and git(repo, "diff", "--cached") == ""


async def test_patch_excludes_the_users_own_work_and_applies_on_top_of_it(repo):
    make_dirty(repo)
    _, base, folder, (tree,) = await start(repo, include=True)
    write(tree.path, "a.txt", "one\nTWO\nTHREE\n")
    saved = await save(tree, base, folder)
    assert [f.path for f in saved.files] == ["a.txt"] and not saved.new_commits
    assert run_apply(repo, saved.patch).returncode == 0
    assert (repo / "a.txt").read_text() == "one\nTWO\nTHREE\n"


async def test_patch_that_does_not_fit_changes_nothing(repo):
    _, base, folder, (tree,) = await start(repo)
    write(tree.path, "a.txt", "attempt\n")
    write(tree.path, "other.txt")
    saved = await save(tree, base, folder)
    write(repo, "a.txt", "user went on\n")
    before = files_of(repo)
    assert run_apply(repo, saved.patch).returncode != 0
    assert files_of(repo) == before


async def test_autocrlf(repo):
    git(repo, "config", "core.autocrlf", "true")
    git(repo, "config", "core.safecrlf", "true")
    (repo / "a.txt").unlink()
    git(repo, "checkout", "--", "a.txt")
    assert b"\r\n" in (repo / "a.txt").read_bytes()
    _, base, folder, (tree,) = await start(repo)
    write(tree.path, "a.txt", "one\r\n2\r\nthree\r\n")
    saved = await save(tree, base, folder)
    done = run_apply(repo, saved.patch)
    assert done.returncode == 0, done.stderr
    assert (repo / "a.txt").read_bytes() == b"one\r\n2\r\nthree\r\n"


async def test_diff_settings_of_the_user_do_not_spoil_the_patch(repo):
    git(repo, "config", "diff.noprefix", "true")
    git(repo, "config", "diff.external", "false")
    git(repo, "config", "color.ui", "always")
    git(repo, "config", "diff.context", "0")  # without context lines git apply refuses a patch
    _, base, folder, (tree,) = await start(repo)
    write(tree.path, "a.txt", "one\nnew\nthree\n")
    saved = await save(tree, base, folder)
    assert saved.patch.read_bytes().startswith(b"diff --git a/a.txt b/a.txt")
    assert run_apply(repo, saved.patch).returncode == 0


async def test_ignored_and_bookkeeping_files(repo):
    _, base, folder, (tree,) = await start(repo)
    write(tree.path, "build/out.o")
    write(tree.path, "trace.log")
    write(tree.path, "forced.log")
    git(tree.path, "add", "-f", "forced.log")
    write(tree.path, ".crush/state.json")
    write(tree.path, ".aider.input.history")
    saved = await save(tree, base, folder, (".crush/**", ".aider.input.history"))
    assert saved.files == () and saved.patch is None
    assert saved.new_ignored == ("build/", "forced.log", "trace.log")
    assert saved.has_anything_new


async def test_only_bookkeeping_is_nothing_new(repo):
    _, base, folder, (tree,) = await start(repo)
    write(tree.path, ".crush/state.json")
    assert not (await save(tree, base, folder, (".crush/**",))).has_anything_new


async def test_nested_repository_is_reported_as_unsaved(repo):
    _, base, folder, (tree,) = await start(repo)
    make_repo(tree.path / "made", {"f": "x\n"})
    saved = await save(tree, base, folder)
    assert saved.unsaved == ("made",) and saved.files == ()


async def test_nested_repository_the_cli_committed_is_reported_as_unsaved(repo):
    _, base, folder, (tree,) = await start(repo)
    make_repo(tree.path / "made", {"f": "x\n"})
    git(tree.path, "add", "made")
    git(tree.path, "commit", "-qm", "as a gitlink")
    saved = await save(tree, base, folder)
    assert saved.unsaved == ("made",)  # the patch names its commit only


@pytest.mark.skipif(os.name == "nt", reason="not a Windows file name")
async def test_names_that_look_like_pathspec_magic_are_saved(repo):
    write(repo, ".gitignore", ":!skip\n")
    git(repo, "commit", "-qam", "ignore one")
    _, base, folder, (tree,) = await start(repo)
    names = [":x", ":!skip", ":(top)y", "*", "-n"]
    for name in names:
        write(tree.path, name)
    git(tree.path, "add", "-f", "./:!skip")

    saved = await save(tree, base, folder)

    assert sorted(f.path for f in saved.files) == sorted(set(names) - {":!skip"})
    assert saved.new_ignored == (":!skip",)


@pytest.mark.skipif(os.name == "nt", reason="needs symlinks")
@pytest.mark.parametrize("uncommitted", [False, True])
async def test_a_folder_replaced_by_a_link_is_saved(repo, uncommitted):
    def move(root):
        (root / "moved").mkdir()
        (root / "pkg").rename(root / "moved" / "pkg")
        (root / "pkg").symlink_to("moved/pkg")

    if uncommitted:
        move(repo)
    _, base, folder, (tree,) = await start(repo, include=uncommitted or None)
    if uncommitted:
        assert (tree.path / "pkg").is_symlink()
        write(tree.path, "a.txt", "work\n")
    else:
        move(tree.path)

    saved = await save(tree, base, folder)

    assert run_apply(repo, saved.patch).returncode == 0
    assert files_of(repo) == files_of(tree.path)


async def test_files_of_a_merge_the_cli_left_unresolved_are_saved(repo):
    _, base, folder, (tree,) = await start(repo)
    git(tree.path, "rm", "-q", "a.txt")
    git(tree.path, "commit", "-qm", "delete")
    git(tree.path, "checkout", "-q", "--detach", base.commit)
    write(tree.path, "a.txt", "modified by them\n")
    git(tree.path, "commit", "-qam", "modify")
    theirs = git(tree.path, "rev-parse", "HEAD").strip()
    git(tree.path, "checkout", "-q", "--detach", "HEAD@{2}")
    git(tree.path, "merge", theirs, check=False)
    assert git(tree.path, "status", "--porcelain").startswith("DU a.txt")

    saved = await save(tree, base, folder)

    assert "+modified by them" in saved.patch.read_text()
    assert [(f.path, f.status) for f in saved.files] == [("a.txt", "M")]


@pytest.mark.parametrize("field", ["base_tree", "base_commit"])
async def test_a_record_cannot_pass_git_an_option(repo, tmp_path, field):
    _, base, folder, (tree,) = await start(repo)
    values = {"base_tree": base.tree, "base_commit": base.commit, field: f"--output={tmp_path / 'overwritten'}"}
    write(tree.path, "a.txt", "work\n")

    with pytest.raises(WorktreeError, match="valid base"):
        await save_changes(tree.path, patch_path=folder / "p.patch", **values)

    assert not (tmp_path / "overwritten").exists()


async def test_saving_fails_when_the_repository_moved(repo, tmp_path):
    _, base, folder, (tree,) = await start(repo)
    write(tree.path, "a.txt", "work\n")
    repo.rename(tmp_path / "moved")
    with pytest.raises(WorktreeError):
        await save(tree, base, folder)
    assert (tree.path / "a.txt").read_text() == "work\n"


async def test_saving_refuses_a_worktree_that_lost_its_git_file(repo):
    _, base, folder, (tree,) = await start(repo)
    (tree.path / ".git").unlink()
    with pytest.raises(WorktreeError):
        await save(tree, base, folder)


def test_apply_command_quoting():
    posix = apply_command("/home/a b/it's", "/home/a b/1.patch", windows=False)
    assert posix == """git -C '/home/a b/it'"'"'s' apply --whitespace=nowarn '/home/a b/1.patch'"""
    windows = apply_command("C:\\Users\\A B\\repo", "C:\\Users\\A B\\1.patch", windows=True)
    assert windows == 'git -C "C:\\Users\\A B\\repo" apply --whitespace=nowarn "C:\\Users\\A B\\1.patch"'
    assert "'C:\\$x''y'" in apply_command("C:\\$x'y", "p", windows=True)
    # PowerShell reads curly quotes as quotes: in double quotes they would end the string, in single ones too
    assert "git -C 'C:\\\u201cx\u201d' " in apply_command("C:\\\u201cx\u201d", "p", windows=True)
    assert "'C:\\$\u2019\u2019;calc'" in apply_command("C:\\$\u2019;calc", "p", windows=True)
    assert '"C:\\Jo\u2019s"' in apply_command("C:\\Jo\u2019s", "p", windows=True)
    # cmd expands %NAME% even inside double quotes
    assert "git -C 'C:\\%TEMP%' " in apply_command("C:\\%TEMP%", "p", windows=True)


# ----- checkout comparison ---------------------------------------------------------------------------------------


async def test_compare_checkouts(repo):
    write(repo, "a.txt", "already dirty\n")
    before = await snapshot_checkout(repo)
    assert compare_checkouts(before, await snapshot_checkout(repo)) == []
    write(repo, "a.txt", "changed again\n")
    write(repo, "intruder.txt")
    git(repo, "branch", "sneaky")
    restored = worktrees.CheckoutState.from_dict(before.to_dict())
    (warning,) = compare_checkouts(restored, await snapshot_checkout(repo))
    assert "a.txt, intruder.txt" in warning and "sneaky" in warning and "may have been you" in warning


# ----- removal ---------------------------------------------------------------------------------------------------


async def test_remove_worktree_only_from_the_folder_and_git_list(repo, tmp_path):
    repository, _, folder, (tree,) = await start(repo)
    outside = tmp_path / "mine"
    git(repo, "worktree", "add", "-q", "--detach", str(outside))
    stray = write(folder, "stray/keep.txt").parent
    for path in (outside, stray, repo, folder / ".." / "mine"):
        with pytest.raises(WorktreeError) as error:
            await remove_worktree(repository.top, path, folder)
        assert error.value.code == "not_a_worktree"
    assert outside.exists() and stray.exists()
    write(tree.path, "untracked.txt")
    await remove_worktree(repository.top, tree.path, folder)
    assert not tree.path.exists()
    assert len(await list_worktrees(repo)) == 2


# ----- the attempts folder ---------------------------------------------------------------------------------------


def test_tests_cannot_reach_the_real_folder(monkeypatch, _private_attempts_dir):
    assert os.environ["CLINK_ATTEMPTS_DIR"] == str(_private_attempts_dir)
    monkeypatch.delenv("CLINK_ATTEMPTS_DIR")
    assert worktrees._home_attempts_dir() == _private_attempts_dir
    assert attempts_dir() == Path(os.path.realpath(_private_attempts_dir))


def test_default_location_is_beneath_home_and_private(monkeypatch, tmp_path):
    monkeypatch.delenv("CLINK_ATTEMPTS_DIR")
    monkeypatch.setattr(worktrees, "_home_attempts_dir", _REAL_HOME_ATTEMPTS)  # HOME is a temporary folder here
    folder = attempts_dir()
    assert folder == Path(os.path.realpath(tmp_path / "home" / ".unison" / "attempts"))
    assert stat.S_IMODE(folder.stat().st_mode) == 0o700
    assert stat.S_IMODE(folder.parent.stat().st_mode) == 0o700


@pytest.mark.parametrize("value", ["relative/dir", "/", "/etc/unison", "/tmp", "/var/tmp"])
def test_unsafe_settings_are_refused(monkeypatch, value):
    monkeypatch.setenv("CLINK_ATTEMPTS_DIR", value)
    with pytest.raises(WorktreeError) as error:
        attempts_dir()
    assert error.value.code == "attempts_dir" and "CLINK_ATTEMPTS_DIR" in error.value.message


def test_folder_inside_the_repository_is_refused(repo, monkeypatch):
    monkeypatch.setenv("CLINK_ATTEMPTS_DIR", str(repo / "attempts"))
    with pytest.raises(WorktreeError) as error:
        attempts_dir(repo)
    assert "inside the repository" in error.value.message and not (repo / "attempts").exists()


def test_folder_open_to_others_is_refused(monkeypatch, tmp_path):
    shared = tmp_path / "shared"
    shared.mkdir()
    shared.chmod(0o755)
    monkeypatch.setenv("CLINK_ATTEMPTS_DIR", str(shared))
    with pytest.raises(WorktreeError) as error:
        attempts_dir()
    assert "chmod 700" in error.value.message
    assert stat.S_IMODE(shared.stat().st_mode) == 0o755


def test_long_paths_are_enabled_for_windows(monkeypatch):
    assert "core.longpaths=true" not in worktrees._git_config()
    monkeypatch.setattr(worktrees, "_is_windows", lambda: True)
    assert "core.longpaths=true" in worktrees._git_config()

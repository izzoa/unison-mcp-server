# clink_attempts - one task, two or three CLIs

`clink_attempts` gives the same task to two or three external AI CLIs at once. Each one works in its own
[git worktree](https://git-scm.com/docs/git-worktree) of your repository, and the reply puts their changes side by
side. Unison does not rank the results, ask a model to judge them, apply them, merge or commit. You decide.

Each attempt is a full, paid CLI session. Use the tool when you want several attempts; for one CLI use
[`clink`](clink.md).

> **CAUTION**: the CLIs run with the same relaxed permission flags as in [`clink`](clink.md), so they edit files and run
> commands without asking. A worktree is **not a sandbox** (see [Limits of the separation](#limits-of-the-separation)).

## Requirements

- git 2.18 or later on the server's `PATH`. Without a `git` program the tool is not listed, the server log says why, and
  you have to restart the server after installing it.
- A repository with at least one commit.
- Two or three CLIs as configured for [`clink`](clink.md#configuration). The same CLI may appear more than once, for
  example with two models.

The tool is on by default. Add `clink_attempts` to `DISABLED_TOOLS` to remove it.

## Example

Ask your MCP client:

```
Use clink_attempts to let codex and claude each fix the failing date parsing in src/dates.py
```

The call behind it:

```json
{
  "prompt": "Fix the date parsing bug in src/dates.py and add a test for it",
  "attempts": [
    {"cli_name": "codex"},
    {"cli_name": "claude", "model": "opus"}
  ],
  "absolute_file_paths": ["/Users/you/code/app/src/dates.py"]
}
```

A call waits 45 seconds by default. If the CLIs are still working, the reply has status `running`, a `job_id` and the
state of each attempt. Call again with **only** that `job_id` to keep waiting.

When all attempts have ended, the reply lists for each one its status and duration, the CLI's summary or error, the
changed files with added and removed lines, a diff excerpt, the path of the complete patch, the command that applies it,
and the path of the worktree:

```
## Attempt 1: codex (model default) - completed, 412.3 s
summary:
| ...
changes: 2 files, +14 -3
| M src/dates.py (+5 -3)
| A tests/test_dates.py (+9 -0)
(diff)
patch (1290 bytes): /Users/you/.unison/attempts/3f9a1c2b-1.patch
apply: git -C /Users/you/code/app apply --whitespace=nowarn /Users/you/.unison/attempts/3f9a1c2b-1.patch
worktree (kept): /Users/you/.unison/attempts/3f9a1c2b-1
```

The whole reply stays within 20,000 characters. Long summaries, file lists and diffs are shortened and marked, and
binary content is left out of the excerpt. The patch file is always complete. Each attempt's heading, patch path, apply
command and worktree path are kept; with very long paths or many files, the CLIs' text is shortened further or left out
to make room for them.

### Telling Unison's lines from the CLIs' text

Every line of a summary, error, file list or diff starts with `| `. No line of Unison's own does, so a line such as
`| apply: ...` is something a CLI wrote, not a command from Unison. All kinds of line breaks start a new `| ` line, and
terminal escapes and other control characters are shown as text (`\x1b`). Where a file name appears inside one of
Unison's lines, such as a warning, it is kept on that line. The diffs keep their `+`, `-` and space after the `| `; use
the patch file, not the excerpt, to apply them.

One attempt that fails or times out does not stop the others; it carries its error and whatever it had changed.
Time limits are those of [`clink`](clink.md#timeouts).

## Parameters

| Parameter | Use |
|---|---|
| `prompt` | The task, the same for every attempt. Required to start |
| `attempts` | 2 or 3 entries of `{cli_name, model?}`. Attempts are numbered from 1 in this order. Required to start |
| `absolute_file_paths` | Files for context. They also select the repository |
| `working_dir` | A directory in the repository; derived when omitted |
| `include_uncommitted` | `true` or `false`; needed only when the checkout has uncommitted work |
| `idempotency_key` | A repeated start with the same key and request returns the same group and starts nothing, also after a restart. The same key with another request is refused |
| `wait_seconds` | How long this call may wait, 0-50 (default 45) |
| `job_id` | Follow, cancel or discard an earlier group |
| `cancel` | With `job_id`: stop every CLI of the group. What they changed is saved and kept |
| `list` | Show the groups that still have a worktree. Takes nothing else |
| `discard` | With `job_id`: attempt numbers whose worktrees are removed |

Every CLI runs with its `default` role. `role`, `images`, `continuation_id`, `read_only` and `execution_mode` are not
available, and `CLINK_EXECUTION_MODE=blocking` has no effect here.

The repository is chosen [as `clink` chooses its working directory](clink.md#working-directory) (your files, the host's
folders, `CLINK_DEFAULT_WORKING_DIR`, the server's directory), with the same refusals. A manifest's `working_dir` is not
used. Each CLI starts in the matching directory of its worktree, and a passed file inside the repository is given to it
as the path in its own copy. A passed file that would not be in the copy, for example an ignored one, fails the call.

Nothing is started until every CLI, program and model, the repository, the files and your choice about uncommitted work
have been checked and all worktrees exist.

A server runs **one group at a time**. This limit is separate from `clink`'s background jobs.

Every call, including `job_id`, `list` and `discard`, is refused inside a CLI that Unison itself started (`UNISON_CLINK_DEPTH` above 0), whatever
`CLINK_MAX_RECURSION_DEPTH` allows. **opencode's shared service mode (`CLINK_OPENCODE_MODE=service`) does not pass
`UNISON_CLINK_DEPTH` on**, so a CLI in that mode could use the tool. See [opencode v2](clink.md#opencode-v2).

## Uncommitted work

If your checkout has changed or untracked files that are not ignored and the call does not say what to do with them,
nothing starts: the call fails with `uncommitted_changes`, names the files and asks for one of these.

- `include_uncommitted: true` - every worktree gets the same copy of your changed, deleted and untracked files. The CLIs
  see it as staged changes, and it is not part of any attempt's patch. Git stores copies of these files in the
  repository's object store until its normal cleanup removes them; nothing refers to them and a push does not send them.
  Unresolved merge conflicts are refused.
- `include_uncommitted: false` - every worktree matches the current commit. A patch may then not apply on top of your
  uncommitted work.

Your files, index, stash and branches are not changed either way, and no checkout hook runs.

## What a worktree does not have

- **Ignored files.** They are never copied: no `.env`, no build output.
- **Installed dependencies** (`node_modules`, virtual environments, ...).
- **Likely secrets** that are not in the current commit, even if not ignored: `.env` and `.env.*` (except `.example`,
  `.sample` and `.template`), `*.pem`, `*.key`, `*.p12`, `*.pfx`, `id_rsa*`, `id_ed25519*`, `credentials*.json`,
  `.netrc`, `.npmrc`, `.pypirc` and `*.tfvars`. The reply names those left out. The list goes by name and cannot catch
  everything. A secret that is committed **is** in every worktree.
- **Submodule contents.** Submodule folders are empty, and the reply names them.
- Untracked folders that are git repositories of their own.

Git LFS files are provided by your own git setup; if git reports an error while providing them, no CLI starts.

To run tests on an attempt, go to the worktree path from the reply and **set up its own Python environment** (or install
the dependencies your project needs). An environment from your checkout, for example an editable install in an inherited
`VIRTUAL_ENV`, would test your original code instead.

## Limits of the separation

Worktrees keep the CLIs from overwriting each other and you by accident. They are not a sandbox:

- A CLI can still read and write any file your user can, including your checkout. It is told where the original is and
  not to change it.
- All worktrees share the repository's branches, stash and git settings with your checkout.
- The CLIs inherit the server's environment, as with `clink` (`UNISON_CLINK_STRIP_SECRETS` applies).

If your checkout's files, branches or current commit differ between the start and the end, the reply warns you. It
cannot tell whether you or a CLI did it, and it does not look at ignored files, the stash or git settings.

## Applying a result

Run the `apply` command from the reply yourself:

```bash
git -C /path/to/your/checkout apply --whitespace=nowarn /path/to/3f9a1c2b-1.patch
```

The changes appear as uncommitted changes; nothing is staged or committed. `git apply` is all or nothing: if any part no
longer fits, for example because you edited the same lines or already applied another attempt, it fails and changes
nothing. Commits a CLI made are part of the patch as changes; their messages stay in the worktree.

If the checkout you started from was a linked worktree that has since been removed, the reply says that the folder is
gone instead of giving a command; apply the patch with `git apply` in another checkout. Discarding still works, because
the worktrees belong to the repository, not to that checkout.

New files that git ignores are not in the patch. The reply names them; copy them from the worktree if you need them.

## Discarding and keeping

A worktree with nothing new (no changes, new ignored files or commits) is removed when its attempt ends. Every other
worktree stays until you ask:

```json
{"job_id": "3f9a1c2b", "discard": [2]}
```

Before removing a worktree, Unison saves any change made in it since the result, including your own edits. If saving
fails, the worktree is kept. Ignored files and commit messages of a discarded worktree are lost. A running group cannot
be discarded; cancel it first.

If a removal stops halfway, for example because a program holds a file open, the patch saved just before it is kept.
Discard the attempt again to delete the rest; what was changed in the folder in the meantime is not saved.

After a discard the patch and the result stay: they are deleted only when no worktree of the group is left and at least
30 days have passed since then. The cleanup runs when a new group starts. It never removes a worktree.

`{"list": true}` shows the groups that still have worktrees, for example in a new session, with their `job_id`.

## After a crash or restart

Each group is recorded on disk before any CLI starts, so `job_id` keeps working after a restart. Attempts that were
working when the server stopped are reported as `interrupted` and are not restarted. Their changes are saved when the
group is next read. After a hard crash a CLI may still have been writing then; a discard saves later changes first.

The comparison with your checkout is made then too, so its warning covers everything that changed since the start,
including your own work after the server stopped.

While another running server holds a group, the reply says `running_elsewhere`.

To clean up by hand, use git in your repository: `git worktree list` shows the attempts,
`git worktree remove --force <path>` removes one (this loses what was not saved), and `git worktree prune` forgets
folders you deleted yourself.

On Windows, programs started by a cancelled CLI may keep running, as with `clink`. The Windows code paths of this tool
have not been run on Windows. An apply command whose paths hold `%`, `$`, a backtick or a curly double quote is quoted for
PowerShell and does not work in `cmd`; the reply says so.

## Where things are kept

Worktrees, records and patches are in `~/.unison/attempts`, private to your user:

```
3f9a1c2b.json       record (no task text, only a fingerprint of it; it holds the CLIs' summaries and errors)
3f9a1c2b.lock       held while the group runs
3f9a1c2b-1/         worktree of attempt 1
3f9a1c2b-1.patch    its changes
```

`CLINK_ATTEMPTS_DIR` moves the folder. It must be a full path (`~` is allowed), not a system, temporary or otherwise
broad directory, and not inside the repository. On macOS and Linux an existing folder must belong to you and be closed
to other users (`chmod 700`). Groups are looked up in the folder that is configured now, so changing the setting hides
earlier groups. See [Docker](../docker-deployment.md#clink_attempts-in-docker) for containers.

## Disk use and cost

- **Disk:** every attempt is a full checkout of the repository, plus whatever its CLI installs or builds there. Kept
  worktrees are not removed automatically. The reply says how many groups are still kept.
- **Cost:** two or three attempts are two or three paid CLI sessions on your accounts. A repeated call with the same
  `idempotency_key` does not pay twice. Cancelled and failed attempts may still be billed by their provider.

## Related guides

- [clink](clink.md) - one CLI at a time. To continue working on an attempt, call `clink` with `working_dir` set to its
  worktree
- [Configuration](../configuration.md#clink-attempts-folder)

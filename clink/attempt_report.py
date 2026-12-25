"""The text of ``clink_attempts`` results: what each attempt did, within the reply limit.

Text a CLI had a hand in (summaries, errors, file names, diffs) never starts a line of its own: its blocks are
quoted with :data:`QUOTE` on every line, and what stands inside one of Unison's lines is kept on that line. The fields
of every attempt come before that text in the budget, which is shortened to leave them room.

Everything here reads a :class:`~clink.attempt_store.GroupRecord` and its patch files, and changes nothing. Every
shortened part is marked. Nothing ranks the attempts. The functions read files, so keep them off the event loop.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path

from clink.attempt_store import AttemptRecord, DiscardResult, GroupRecord, StoredGroup
from clink.worktrees import apply_command, powershell_only

__all__ = ["CONTENT_LIMIT", "QUOTE", "SUMMARY_LIMIT", "cap_text", "render_discard", "render_list", "render_result"]

#: The reply content's budget. The whole reply is 20,000 characters like clink's; the rest is its JSON envelope.
CONTENT_LIMIT = 19_400
SUMMARY_LIMIT = 2_000
#: Starts every line of a block of CLI text. No line of Unison's own starts with it.
QUOTE = "| "

_PATCH_READ_BYTES = 200_000
_DIFF_RESERVE = 1_500
# (summary characters, file names, characters per name), from what an attempt normally gets down to the least
_LEVELS = ((SUMMARY_LIMIT, 50, 200), (1_400, 30, 120), (800, 12, 100), (300, 4, 80), (120, 1, 60), (0, 0, 40))
_LEFT_OUT = "[left out to fit the reply limit]"
_NO_DIFF = "[diff not shown; it is in the patch]"
#: Characters that move the cursor or reorder text: controls, lone surrogates and the bidirectional marks.
_BIDI = frozenset("\u061c\u200e\u200f\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069")
_SUMMARY_TAG = re.compile(r"<SUMMARY>(.*?)</SUMMARY>", re.IGNORECASE | re.DOTALL)
_BINARY_NOTE = "(binary content is left out here; it is in the patch file)\n"


def cap_text(text: str, limit: int = SUMMARY_LIMIT) -> str:
    """``text`` within ``limit`` characters; a longer one gives its ``<SUMMARY>`` block, or is cut and marked."""
    text = text.strip()
    if len(text) <= limit:
        return text
    match = _SUMMARY_TAG.search(text)
    if match and match.group(1).strip():
        text = match.group(1).strip()
        if len(text) <= limit:
            return text
    return _cut(text, limit)


def _cut(text: str, limit: int) -> str:
    """The start of ``text``, marked when the rest is left out."""
    if len(text) <= limit:
        return text
    marker = " [cut]"  # no count: a stored summary that was cut once may be cut again
    return text[: max(0, limit - len(marker))] + marker


def _cost(text: str) -> int:
    """Length of ``text`` inside a JSON string, which is what the reply is measured in."""
    return len(json.dumps(text, ensure_ascii=False)) - 2


def _visible(line: str) -> str:
    """One line with everything that could hide or rearrange text written out as an escape."""
    if line.isprintable():
        return line
    return "".join(
        (
            char.encode("unicode_escape").decode("ascii")
            if char != "\t" and (unicodedata.category(char) in ("Cc", "Cs") or char in _BIDI)
            else char
        )
        for char in line
    )


def _one_line(text: str) -> str:
    """``text`` for use inside one of Unison's own lines."""
    return _visible(" ".join(text.splitlines()))


def _quoted(text: str) -> str:
    """``text`` as a block; ``splitlines`` knows every character that any reader may take for a line break."""
    return "\n".join(QUOTE + _visible(line) for line in text.splitlines())


def _quoted_within(text: str, limit: int) -> str:
    """A quoted block of ``text`` capped by what it costs in the reply, so that many short lines or escapes count."""
    allowed, size = limit * 3 // 2, limit
    while True:
        block = _quoted(cap_text(text, size))
        if _cost(block) <= allowed or size <= 0:
            return block
        size = min(size - 1, size * allowed // _cost(block))


def _cli_text(label: str, text: str, limit: int) -> str:
    return f"{label}:\n{_quoted_within(text, limit)}" if limit else f"{label}: {_LEFT_OUT}"


def _short(path: str, limit: int) -> str:
    shown = path if path.isprintable() else repr(path)
    return shown if len(shown) <= limit else "..." + shown[-(limit - 3) :]


def _named(paths: Sequence[str], count: int = 10, width: int = 100) -> str:
    shown = ", ".join(_short(path, width) for path in paths[:count])
    more = len(paths) - count
    return shown + (f" and {more} more" if more > 0 else "")


def _when(stamp: float | None) -> str:
    if stamp is None:
        return "an unknown time"
    return datetime.fromtimestamp(stamp, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _totals(attempt: AttemptRecord) -> str:
    added = sum(change.added or 0 for change in attempt.files)
    removed = sum(change.removed or 0 for change in attempt.files)
    count = len(attempt.files)
    return f"{count} file{'s' if count != 1 else ''}, +{added} -{removed}"


def _duration(attempt: AttemptRecord) -> str:
    if attempt.started_at is None or attempt.finished_at is None:
        return ""
    return f", {max(0.0, attempt.finished_at - attempt.started_at):.1f} s"


def _worktree_line(attempt: AttemptRecord) -> str:
    if attempt.worktree_present:
        return f"worktree (kept): {attempt.worktree}"
    if attempt.discarded_at is not None:
        return f"worktree (discarded, its patch is kept): {attempt.worktree}"
    if attempt.unchanged:
        return f"worktree (removed, nothing was new): {attempt.worktree}"
    return f"worktree (no longer there): {attempt.worktree}"


def _patch_to_show(attempt: AttemptRecord) -> str | None:
    return attempt.patch if attempt.patch and attempt.files else None


def _apply_lines(record: GroupRecord, patch: str) -> list[str]:
    if not (Path(record.repository) / ".git").exists():  # for example a linked worktree that was removed
        return [
            f"no apply command: your checkout folder is gone ({record.repository}). Run git apply with the patch in "
            "another checkout of the repository."
        ]
    lines = [f"apply: {apply_command(record.repository, patch)}"]
    if powershell_only(record.repository, patch):
        lines.append("(PowerShell only: cmd would read these paths differently)")
    return lines


def _attempt_text(record: GroupRecord, attempt: AttemptRecord, level: tuple[int, int, int]) -> tuple[str, str]:
    """The text before and after the diff."""
    summary_limit, names, width = level
    model = attempt.model or "default"
    title = _one_line(f"{attempt.cli_name} (model {model}) - {attempt.state}")
    head = [f"## Attempt {attempt.number}: {title}{_duration(attempt)}"]
    if attempt.error:
        head.append(_cli_text("error", attempt.error, summary_limit))
    if attempt.summary:
        head.append(_cli_text("summary", attempt.summary, summary_limit))
    if attempt.state == "interrupted":
        if attempt.saved_at is not None:
            head.append(
                f"The server stopped while this attempt worked. Its changes were saved at {_when(attempt.saved_at)}; "
                "a CLI may still have been writing then. A discard saves later changes first."
            )
        else:
            head.append("The server stopped while this attempt worked.")

    if attempt.save_error:
        head.append(
            _cli_text("The changes could not be saved, so the worktree is kept", attempt.save_error, summary_limit)
        )
    elif attempt.files:
        head.append(f"changes: {_totals(attempt)}")
        for change in attempt.files[:names]:
            size = "binary" if change.added is None else f"+{change.added} -{change.removed}"
            head.append(f"{QUOTE}{_one_line(change.status)} {_short(change.path, width)} ({size})")
        if len(attempt.files) > names:
            head.append(f"  [{len(attempt.files) - names} more files are not listed; all are in the patch]")
    elif attempt.saved_at is not None:
        head.append("changes: no changes")
    else:
        head.append("changes: not saved yet")
    listed = max(1, min(10, names))
    if attempt.ignored_files:
        head.append("new ignored files (not in the patch, only in the worktree):")
        head.append(QUOTE + _named(attempt.ignored_files, listed, width))
    if attempt.unsaved:
        head.append("folders a patch cannot hold (only in the worktree):")
        head.append(QUOTE + _named(attempt.unsaved, listed, width))
    if attempt.new_commits:
        head.append("The CLI committed: the changes are in the patch, the commit messages only in the worktree.")

    tail = []
    patch = _patch_to_show(attempt)
    if patch:
        tail.append(f"patch ({attempt.diff_bytes} bytes): {patch}")
        tail.extend(_apply_lines(record, patch))
    tail.append(_worktree_line(attempt))
    return "\n".join(head), "\n".join(tail)


def _read_patch(path: str) -> tuple[str, bool]:
    """The start of a patch and whether that is all of it."""
    try:
        with open(path, "rb") as handle:
            data = handle.read(_PATCH_READ_BYTES + 1)
    except OSError:
        return "", False
    complete = len(data) <= _PATCH_READ_BYTES
    if not complete:
        data = data[:_PATCH_READ_BYTES]
        data = data[: data.rfind(b"\n") + 1]
    return data.decode("utf-8", "replace"), complete


def _unit(diff: str) -> str:
    return _quoted(diff) + "\n"


def _diff_units(patch: str, complete: bool) -> tuple[list[str], bool]:
    """Pieces a diff may be cut between (a file's first hunk with its header, then each hunk), and whether anything
    was already left out."""
    shortened = not complete
    units: list[str] = []
    files = [block for block in re.split(r"(?m)^(?=diff --git )", patch) if block]
    if not complete and files:
        last = re.split(r"(?m)^(?=@@ )", files[-1])
        files[-1] = "".join(last[:-1])  # the last hunk read may be only part of itself
    for block in files:
        if not block:
            continue
        binary = block.find("\nGIT binary patch")
        if binary >= 0:
            units.append(_unit(block[: binary + 1]) + _BINARY_NOTE)
            shortened = True
            continue
        header, *hunks = re.split(r"(?m)^(?=@@ )", block)
        if hunks:
            units.append(_unit(header + hunks[0]))
            units.extend(_unit(hunk) for hunk in hunks[1:])
        else:
            units.append(_unit(header))
    return units, shortened


def _excerpt(units: list[str], shortened: bool, budget: int, patch: str) -> str:
    """As many whole units as fit in ``budget``, marked when that is not the whole diff. The marker that names the
    patch is long with long paths; without room for it, a short one is left."""
    whole = "".join(units)
    if not shortened and _cost(_fenced(whole)) <= budget:
        return _fenced(whole)
    room = budget - _cost(_cut_marker(len(units), len(units), patch)) - _cost(_fenced(""))
    taken: list[str] = []
    for unit in units:
        room -= _cost(unit)
        if room < 0:
            break
        taken.append(unit)
    marker = _cut_marker(len(taken), len(units), patch)
    if not taken and _cost(marker) > budget:
        return _NO_DIFF
    return (_fenced("".join(taken)) + "\n" if taken else "") + marker


def _fenced(diff: str) -> str:
    return "````diff\n" + diff.rstrip("\n") + "\n````"


def _cut_marker(shown: int, total: int, patch: str) -> str:
    if shown == total:
        return f"[diff shortened; the complete patch is {patch}]"
    return f"[diff cut: {shown} of {total} parts shown; the complete patch is {patch}]"


def _shares(costs: dict[int, int], room: int) -> dict[int, int]:
    """Split ``room``: small diffs get all they need, the others share what is left equally."""
    shares = {}
    left = len(costs)
    for number, cost in sorted(costs.items(), key=lambda item: item[1]):
        shares[number] = max(0, min(cost, room // left))
        room -= shares[number]
        left -= 1
    return shares


def _header(record: GroupRecord, status: str, kept: int, level: tuple[int, int, int]) -> str:
    summary_limit, names, width = level
    count, width = max(1, min(10, names)), min(100, width)
    warning_limit = max(160, min(600, summary_limit))

    def named(paths: Sequence[str]) -> str:
        return _named(paths, count, width)

    base = "uncommitted work included" if record.include_uncommitted else "the last commit only"
    lines = [f"status: {status}", f"job_id: {record.group_id}", f"repository: {record.repository}"]
    if record.subdirectory:
        lines.append(f"the CLIs started in: {record.subdirectory}")
    lines.append(f"base: commit {record.base_commit}, {base}")
    if record.left_out_uncommitted:
        lines.append(
            f"Your uncommitted work was left out ({named(record.left_out_uncommitted)}). A patch may not apply on "
            "top of it."
        )
    if record.left_out_secrets:
        lines.append(f"Left out as likely secrets: {named(record.left_out_secrets)}")
    if record.left_out_repositories:
        lines.append(f"Left out folders that are git repositories of their own: {named(record.left_out_repositories)}")
    if record.submodules:
        lines.append(f"Submodule folders are empty in each attempt: {named(record.submodules)}")
    lines.append("Ignored files and installed dependencies are missing from the worktrees.")
    # Cut, not cap_text: a warning names files a CLI made, and a <SUMMARY> tag in one would take the warning's place.
    lines.extend(f"warning: {_one_line(_cut(warning, warning_limit))}" for warning in record.warnings)
    lines.append("Unison has not applied anything. You decide which attempt to apply, if any.")
    lines.append(_kept_line(kept))
    return "\n".join(lines)


def _kept_line(kept: int) -> str:
    return (
        f"Groups with kept worktrees: {kept}. list=true shows them; discard (only when the user asks) takes job_id "
        "and discard=[attempt numbers]."
    )


def render_result(group: StoredGroup, *, kept: int, limit: int = CONTENT_LIMIT) -> str:
    """The full result of an ended group."""
    record = group.record
    for level in _LEVELS:
        header = _header(record, record.state, kept, level)
        texts = {attempt.number: _attempt_text(record, attempt, level) for attempt in record.attempts}
        fixed = "\n\n".join([header, *("\n".join(pair) for pair in texts.values())])
        if _cost(fixed) <= limit - _DIFF_RESERVE:
            break

    diffs: dict[int, tuple[list[str], bool, str]] = {}
    for attempt in record.attempts:
        patch = _patch_to_show(attempt)
        if patch:
            text, complete = _read_patch(patch)
            if text:
                units, shortened = _diff_units(text, complete)
                diffs[attempt.number] = (units, shortened, patch)
    costs = {
        number: _cost(_fenced("".join(units))) + (_cost(_cut_marker(0, 0, patch)) if shortened else 0) + 2
        for number, (units, shortened, patch) in diffs.items()
    }
    shares = _shares(costs, limit - _cost(fixed) - 4 * len(costs)) if costs else {}

    sections = [header]
    for attempt in record.attempts:
        head, tail = texts[attempt.number]
        parts = [head]
        if attempt.number in diffs:
            units, shortened, patch = diffs[attempt.number]
            parts.append(_excerpt(units, shortened, shares[attempt.number], patch))
        parts.append(tail)
        sections.append("\n".join(parts))
    content = "\n\n".join(sections)
    return _bounded(content, limit)


def _bounded(content: str, limit: int) -> str:
    """The last guard; the levels above keep results well inside the limit, even with very long paths."""
    if _cost(content) <= limit:
        return content
    marker = "\n[reply cut; the complete patches are on disk]"
    end = limit - _cost(marker)
    while _cost(content[:end]) > limit - _cost(marker):
        end -= max(1, _cost(content[:end]) - limit + _cost(marker))
    return content[: max(0, end)] + marker


def render_discard(record: GroupRecord, results: Sequence[DiscardResult]) -> str:
    lines = [f"job_id: {record.group_id}", "status: discard done"]
    for result in results:
        attempt = record.attempt(result.number)
        if result.removed:
            lines.append(f"attempt {result.number}: worktree removed.")
        else:
            lines.append(f"attempt {result.number}: nothing removed. {_one_line(result.note or '')}".rstrip())
        if result.patch:
            lines.append(f"  patch (kept at least 30 days): {result.patch}")
            lines.extend(f"  {line}" for line in _apply_lines(record, result.patch))
        if result.removed:
            if result.ignored_files:
                lines.extend(["  ignored files that are lost:", QUOTE + _named(result.ignored_files)])
            if attempt.unsaved:
                lines.extend(["  folders that were not in the patch and are lost:", QUOTE + _named(attempt.unsaved)])
            lost = "Ignored files and commit messages of a discarded worktree are lost."
            lines.append(f"  {lost}")
    return _bounded("\n".join(lines), CONTENT_LIMIT)


def render_list(groups: Sequence[StoredGroup], damaged: Sequence[Path]) -> str:
    lines = [f"status: list\nGroups with kept worktrees: {len(groups)}"]
    for group in groups:
        record = group.record
        state = "running in another server" if group.elsewhere else record.state
        block = [
            f"\n## job_id {record.group_id} ({state})",
            f"repository: {record.repository}",
            f"started: {_when(record.created_at)}",
        ]
        for attempt in record.attempts:
            if attempt.saved_at is not None:
                size = _totals(attempt)
            else:
                size = "changes not saved yet"
            block.append(f"attempt {attempt.number}: {attempt.cli_name} - {attempt.state}, {size}")
            if attempt.patch:
                block.append(f"  patch: {attempt.patch}")
            if attempt.worktree_present:
                block.append(f"  worktree: {attempt.worktree}")
        text = "\n".join(block)
        if _cost("\n".join([*lines, text])) > CONTENT_LIMIT - 1_000:
            lines.append(f"\n[list cut: {len(groups) - groups.index(group)} more groups are not shown]")
            break
        lines.append(text)
    if damaged:
        lines.append(f"\nRecords that cannot be read (left alone): {_named([str(path) for path in damaged], 10, 200)}")
    if groups:
        lines.append("\nCall with job_id alone for a group's full result.")
    return _bounded("\n".join(lines), CONTENT_LIMIT)

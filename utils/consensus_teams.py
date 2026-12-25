"""Named groups of models with stances for the consensus tool, read from a file the user owns.

The file is read again for every listing and call. Nothing here looks at providers: whether a member
exists or is allowed depends on keys and sign-ins that can change at any time, so that is decided when
the member is used. Reading never raises; what is wrong is returned as a list of problems, and one
broken team does not affect the others.
"""

from __future__ import annotations

import json
import logging
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from utils.env import get_env

logger = logging.getLogger(__name__)

TEAMS_PATH_ENV = "CONSENSUS_TEAMS_CONFIG_PATH"
STANCES = ("for", "against", "neutral")
EXECUTION_MODES = ("batch",)
# The file is read again on every listing and call, so a wrong path to a large file must not be read at all
MAX_FILE_BYTES = 1024 * 1024
# An error message goes back to the calling agent, and a broken file can hold thousands of problems
MAX_REPORTED_PROBLEMS = 10
MAX_PROBLEM_CHARS = 300
MAX_REPORTED_NAMES = 50

_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,39}")
_TEAM_FIELDS = ("description", "models")
_MEMBER_FIELDS = ("model", "stance", "stance_prompt", "execution_mode")

# The problems last written to the log, so that reading an unchanged broken file is not repeated in it
_logged: tuple[str, ...] = ()


@dataclass(frozen=True)
class Team:
    name: str
    description: str
    members: tuple[Mapping[str, str], ...]

    def models(self) -> list[dict[str, str]]:
        """The members as a consensus ``models`` list, in the order the file has them."""
        return [dict(member) for member in self.members]


@dataclass
class Teams:
    """What the teams file holds. ``teams`` and ``broken`` are keyed by the name in lower case."""

    path: str
    teams: dict[str, Team] = field(default_factory=dict)
    broken: dict[str, str] = field(default_factory=dict)
    problems: list[str] = field(default_factory=list)

    def find(self, name: str) -> Team | None:
        return self.teams.get(name.strip().lower())

    def names(self) -> list[str]:
        return [team.name for team in self.teams.values()]

    def explain_missing(self, name: str) -> str:
        """Why ``name`` cannot be used, and which teams can."""
        names = self.names()
        usable = ", ".join(names[:MAX_REPORTED_NAMES])
        if len(names) > MAX_REPORTED_NAMES:
            usable += f" and {len(names) - MAX_REPORTED_NAMES} more (`listmodels` shows all)"
        choices = f"Usable teams: {usable}." if usable else "No team is usable."
        reason = self.broken.get(name.strip().lower())
        if reason:
            return f"Team '{name.strip()}' cannot be used: {_shorten(reason)} (in {self.path}). {choices}"
        message = f"There is no team '{name.strip()}' in {self.path}. {choices}"
        if self.problems:
            message += " Problems in the file: " + "; ".join(map(_shorten, self.problems[:MAX_REPORTED_PROBLEMS]))
            left_out = len(self.problems) - MAX_REPORTED_PROBLEMS
            if left_out > 0:
                message += f"; and {left_out} more problems (`listmodels` shows all)"
        return message


def _shorten(problem: str) -> str:
    return problem if len(problem) <= MAX_PROBLEM_CHARS else problem[:MAX_PROBLEM_CHARS] + "..."


class _Object(dict[str, Any]):
    """A JSON object that remembers the keys it had more than once, which plain parsing drops."""

    def __init__(self, pairs: Sequence[tuple[str, Any]]) -> None:
        super().__init__()
        self.pairs = list(pairs)
        self.repeated: list[str] = []
        for key, value in pairs:
            if key in self:
                self.repeated.append(key)
            self[key] = value


def _is_comment(key: str) -> bool:
    return key.startswith("_")


def _check_keys(value: _Object, accepted: tuple[str, ...], where: str) -> str | None:
    for key in value.repeated:
        if not _is_comment(key):
            return f"{where}the field '{key}' is given twice"
    for key in value:
        if key not in accepted and not _is_comment(key):
            return f"{where}unknown field '{key}' (the fields are {', '.join(accepted)})"
    return None


def _read_member(value: Any, position: int) -> tuple[dict[str, str] | None, str | None]:
    where = f"member {position}: "
    if not isinstance(value, _Object):
        return None, f"{where}it must be an object"
    problem = _check_keys(value, _MEMBER_FIELDS, where)
    if problem:
        return None, problem

    model = value.get("model")
    if not isinstance(model, str) or not model.strip():
        return None, f"{where}'model' must be a model name"
    member = {"model": model.strip()}

    for key, accepted in (("stance", STANCES), ("execution_mode", EXECUTION_MODES)):
        if key in value:
            if value[key] not in accepted:
                return None, f"{where}'{key}' must be one of {', '.join(accepted)}"
            member[key] = value[key]

    if "stance_prompt" in value:
        if not isinstance(value["stance_prompt"], str):
            return None, f"{where}'stance_prompt' must be text"
        member["stance_prompt"] = value["stance_prompt"]

    return member, None


def _read_team(name: str, value: Any) -> tuple[Team | None, str | None]:
    if not _NAME.fullmatch(name):
        return None, "a team name is 1 to 40 letters, digits, hyphens or underscores, and starts with a letter or digit"
    if not isinstance(value, _Object):
        return None, "it must be an object"
    problem = _check_keys(value, _TEAM_FIELDS, "")
    if problem:
        return None, problem

    description = value.get("description", "")
    if not isinstance(description, str):
        return None, "'description' must be text"
    entries = value.get("models")
    if not isinstance(entries, list) or len(entries) < 2:
        return None, "'models' must be a list of at least two members"

    members: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for position, entry in enumerate(entries, start=1):
        member, problem = _read_member(entry, position)
        if member is None:
            return None, problem
        pair = (member["model"].lower(), member.get("stance", "neutral"))
        if pair in seen:
            return None, f"member {position}: the same model and stance appear twice"
        seen.add(pair)
        members.append(member)

    return Team(name=name, description=description.strip(), members=tuple(members)), None


def _parse(document: Any, result: Teams) -> None:
    if not isinstance(document, _Object):
        result.problems.append("the file must hold an object with a 'teams' object")
        return
    if "teams" in document.repeated:
        # Which one the user meant is unknown, and a team decides what is billed
        result.problems.append("the field 'teams' is given twice, so no team is used")
        return
    problem = _check_keys(document, ("teams",), "")
    if problem:
        result.problems.append(problem)
    entries = document.get("teams")
    if entries is None:
        return
    if not isinstance(entries, _Object):
        result.problems.append("'teams' must be an object that maps each name to a team")
        return

    pairs = [(name, value) for name, value in entries.pairs if not _is_comment(name)]
    counts: dict[str, int] = {}
    for name, _ in pairs:
        counts[name.lower()] = counts.get(name.lower(), 0) + 1

    for name, value in pairs:
        key = name.lower()
        if key in result.broken:
            continue
        if counts[key] > 1:
            team, problem = None, "two teams have this name (letter case is ignored), so neither is used"
        else:
            team, problem = _read_team(name, value)
        if team is None:
            result.broken[key] = str(problem)
            result.problems.append(f"team '{name}': {problem}")
        else:
            result.teams[key] = team


def _read(result: Teams, path: Path, required: bool) -> None:
    try:
        if not path.exists():
            if required:
                result.problems.append(f"{TEAMS_PATH_ENV} names a file that does not exist")
            return
        if not path.is_file():
            result.problems.append("it is not a file")
            return
        if path.stat().st_size > MAX_FILE_BYTES:
            result.problems.append(f"it is larger than {MAX_FILE_BYTES // 1024} KiB")
            return
        document = json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=_Object)
        # Half of a surrogate pair (such as \\ud800) is accepted by the JSON reader but cannot be sent or listed
        json.dumps(document, ensure_ascii=False).encode("utf-8")
        _parse(document, result)
    except (OSError, ValueError, RecursionError) as error:
        result.problems.append(f"it cannot be read: {error}")


def load_teams() -> Teams:
    """Read the teams file named by ``CONSENSUS_TEAMS_CONFIG_PATH``, else ``~/.unison/consensus_teams.json``."""

    global _logged

    configured = (get_env(TEAMS_PATH_ENV) or "").strip()
    name = configured or os.path.join("~", ".unison", "consensus_teams.json")
    path = Path(os.path.expanduser(name))
    result = Teams(path=str(path))

    if not path.is_absolute():
        if configured:
            result.problems.append(f"{TEAMS_PATH_ENV} must be a full path")
        # Without a home folder there is no default file, and that is not a mistake of the user's
    else:
        _read(result, path, required=bool(configured))

    found = tuple(f"{result.path}: {problem}" for problem in result.problems)
    if found != _logged:
        for line in found:
            logger.warning("Consensus teams file %s", line)
        _logged = found

    return result

"""The weekly refresh job (``.github/workflows/litellm-refresh.yml``), run step by step in a scratch repository.

The shell steps are taken from the workflow file. ``gh`` and ``git push`` are replaced, so nothing leaves the computer.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
JOB = yaml.safe_load((ROOT / ".github/workflows/litellm-refresh.yml").read_text(encoding="utf-8"))["jobs"]["refresh"]
STEPS = {step["name"]: step for step in JOB["steps"]}

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="the job runs on Linux")

SUMMARY = '## Summary\n- `$(touch hacked)` and "quotes"\n'


@pytest.fixture
def job(tmp_path):
    repository, bin_folder, runner = (tmp_path / name for name in ("repo", "bin", "runner"))
    for folder in (repository / "conf", repository / "providers", repository / "scripts", bin_folder, runner):
        folder.mkdir(parents=True)
    (repository / "conf" / "a.json").write_text("{}")
    env = {
        "PATH": f"{bin_folder}:{Path(sys.executable).parent}:/usr/bin:/bin",
        "HOME": str(tmp_path),
        "RUNNER_TEMP": str(runner),
        "GITHUB_OUTPUT": str(tmp_path / "output"),
        "GIT_CONFIG_NOSYSTEM": "1",
        "GH_LOG": str(tmp_path / "gh.log"),
    }
    gh = bin_folder / "gh"
    gh.write_text(
        '#!/bin/bash\nif [ "$2" = list ]; then exit 0; fi\nprintf "%s\\n" "$@" > "$GH_LOG"\n'
        'while [ $# -gt 0 ]; do [ "$1" = --body-file ] && cat "$2" >> "$GH_LOG"; shift; done\n'
    )
    gh.chmod(0o755)

    def git(*arguments):
        return subprocess.run(
            ["git", *arguments], cwd=repository, env=env, capture_output=True, text=True, check=True
        ).stdout

    git("init", "-q", "-b", "main")
    git("-c", "user.name=t", "-c", "user.email=t@example.test", "add", ".")
    git("-c", "user.name=t", "-c", "user.email=t@example.test", "commit", "-qm", "start")
    git("init", "-q", "--bare", str(tmp_path / "remote"))
    git("remote", "add", "origin", str(tmp_path / "remote"))

    def run(script: str):
        """Run the job as GitHub does; returns ``(failed step, outputs, the arguments and text given to gh)``."""
        (repository / "scripts" / "refresh_litellm_models.py").write_text(script)
        git("-c", "user.name=t", "-c", "user.email=t@example.test", "add", "scripts")
        git("-c", "user.name=t", "-c", "user.email=t@example.test", "commit", "-qm", "script")
        outputs = {"steps.existing_pr.outputs.pr_number": ""}
        for step in JOB["steps"]:
            if "run" not in step or step["name"] == "Install dependencies":
                continue
            condition = step.get("if", "'yes' == 'yes'")
            for name, value in outputs.items():
                condition = condition.replace(name, repr(value))
            if not all(re.fullmatch(r"'(.*)' == '\1'", part.strip()) for part in condition.split("&&")):
                continue
            command = step["run"]
            assert "summary.outputs" not in command
            done = subprocess.run(
                ["/bin/bash", "-e", "-c", command], cwd=repository, env=env, capture_output=True, text=True
            )
            if done.returncode:
                return step["name"], outputs, ""
            for line in (
                Path(env["GITHUB_OUTPUT"]).read_text().splitlines()
                if "id" in step and os.path.exists(env["GITHUB_OUTPUT"])
                else []
            ):
                name, value = line.split("=", 1)
                outputs[f"steps.{step['id']}.outputs.{name}"] = value
            Path(env["GITHUB_OUTPUT"]).unlink(missing_ok=True)
        log = Path(env["GH_LOG"])
        return None, outputs, log.read_text() if log.exists() else ""

    run.git = git
    run.repository = repository
    return run


def script(code: int, *files: str) -> str:
    lines = ["import pathlib, sys", f"pathlib.Path(sys.argv[2]).write_text({SUMMARY!r})"]
    for file in files:
        lines += [f"p = pathlib.Path({file!r})", "p.parent.mkdir(exist_ok=True)", "p.write_text('[1]')"]
    return "\n".join([*lines, f"sys.exit({code})", ""])


def test_changes_become_a_pull_request(job):
    failed, _, gh = job(script(0, "conf/a.json", "providers/data/list.json"))
    assert failed is None
    assert set(job.git("show", "--name-only", "--format=", "HEAD").split()) == {
        "conf/a.json",
        "providers/data/list.json",
    }
    assert job.git("ls-remote", "origin", "refs/heads/chore/litellm-model-refresh")
    assert gh.startswith("pr\ncreate\n") and SUMMARY in gh and "Auto-generated" in gh
    assert not (job.repository / "hacked").exists()


def test_a_change_of_only_the_new_list_is_noticed(job):
    """The file is not tracked yet, so ``git diff`` alone would not show it."""
    failed, _, gh = job(script(0, "providers/data/list.json"))
    assert failed is None and gh
    assert job.git("show", "--name-only", "--format=", "HEAD").split() == ["providers/data/list.json"]


def test_no_change_is_not_an_error(job):
    failed, outputs, gh = job(script(2))
    assert failed is None and gh == ""
    assert outputs["steps.check.outputs.has_changes"] == "false"


def test_an_error_fails_the_job(job):
    assert job(script(1))[0] == "Run refresh script"
    assert not any(step.get("continue-on-error") for step in JOB["steps"])


def test_the_packages_that_the_script_needs_are_installed_first():
    names = list(STEPS)
    assert STEPS["Install dependencies"]["run"] == "pip install -r requirements.lock.txt"
    assert names.index("Setup Python") < names.index("Install dependencies") < names.index("Run refresh script")

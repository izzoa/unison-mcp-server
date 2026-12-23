"""Settings that the setup scripts always pass on from the shell to the server (``ALWAYS_FORWARDED_SETTINGS``)."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
NAME = "UNISON_LIVE_MODEL_LIST"

#: What .env holds, what the shell holds, and what a client gets on top of the settings in .env
CASES = [
    pytest.param("OPENAI_API_KEY=k\n", "true", "true", id="shell-with-other-settings-in-env-file"),
    pytest.param(f"OPENAI_API_KEY=k\n# {NAME}=false\n", "true", "true", id="a-comment-is-not-a-setting"),
    pytest.param(None, "true", "true", id="no-env-file"),
    pytest.param(f"{NAME}=false\n", "true", None, id="env-file-wins"),
    pytest.param(f"OPENAI_API_KEY=k\nexport {NAME} =\n", "true", None, id="env-file-wins-when-empty"),
    pytest.param("OPENAI_API_KEY=k\n", None, None, id="not-set"),
]


def environment(home: Path, shell_value: str | None) -> dict[str, str]:
    env = {"HOME": str(home), "USERPROFILE": str(home), "APPDATA": str(home), "LOCALAPPDATA": str(home)}
    env["PATH"] = os.pathsep.join([str(Path(sys.executable).parent), os.environ["PATH"]])
    return env | ({NAME: shell_value} if shell_value is not None else {})


def test_both_scripts_have_the_same_list():
    shell = re.search(r"ALWAYS_FORWARDED_SETTINGS=\((.*?)\)", (ROOT / "run-server.sh").read_text(encoding="utf-8"))
    windows = re.search(
        r"\$script:AlwaysForwardedSettings = @\((.*?)\)", (ROOT / "run-server.ps1").read_text(encoding="utf-8")
    )
    assert re.findall(r'"(\w+)"', shell[1]) == re.findall(r'"(\w+)"', windows[1]) == [NAME]


# ---- run-server.sh -------------------------------------------------------------------
@pytest.mark.skipif(sys.platform == "win32", reason="run-server.sh is for macOS and Linux")
class TestShellScript:
    def run(self, folder: Path, env_file: str | None, shell_value: str | None, commands: str, answer="y") -> str:
        if env_file is not None:
            (folder / ".env").write_text(env_file, encoding="utf-8")
        done = subprocess.run(
            ["/bin/bash", "-c", f'source "{ROOT}/run-server.sh"\n{commands}'],
            cwd=folder,
            env=environment(folder, shell_value),
            input=answer,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert done.returncode == 0, done.stderr
        return done.stdout

    @pytest.mark.parametrize("env_file, shell_value, expected", CASES)
    def test_settings_for_clients(self, tmp_path, env_file, shell_value, expected):
        out = self.run(tmp_path, env_file, shell_value, "parse_env_variables")
        settings = [line.split("=", 1) for line in out.splitlines() if "=" in line]
        assert len({name for name, _ in settings}) == len(settings)
        found = dict(settings)
        if env_file and env_file.startswith(NAME):
            assert found == {NAME: "false"}
        else:
            assert found.get(NAME) == expected
            assert found.get("OPENAI_API_KEY") == ("k" if env_file else None)

    @pytest.mark.parametrize("env_file, shell_value, expected", CASES)
    def test_an_editor_entry(self, tmp_path, env_file, shell_value, expected):
        config = tmp_path / "editor" / "mcp.json"
        self.run(tmp_path, env_file, shell_value, f'configure_json_mcp_host Editor "{config}" servers python server.py')
        entry = json.loads(config.read_text(encoding="utf-8"))["servers"]["unison"]
        assert entry.get("env") == ({NAME: expected} if expected else None)
        assert entry["command"] == "python"

    @pytest.mark.parametrize("env_file, shell_value, expected", CASES)
    @pytest.mark.parametrize("before", [{}, {"command": "/old/path", "env": {"KEEP": "1"}}], ids=["new", "moved"])
    def test_a_gemini_cli_entry(self, tmp_path, env_file, shell_value, expected, before):
        config = tmp_path / ".gemini" / "settings.json"
        config.parent.mkdir()
        config.write_text(json.dumps({"theme": "x", "mcpServers": {"unison": before} if before else {}}))
        self.run(tmp_path, env_file, shell_value, f'check_gemini_cli_integration python server.py "{tmp_path}"')
        settings = json.loads(config.read_text(encoding="utf-8"))
        entry = settings["mcpServers"]["unison"]
        assert settings["theme"] == "x"
        assert entry["command"] == f"{tmp_path}/unison-mcp-server"
        assert entry.get("env", {}) == before.get("env", {}) | ({NAME: expected} if expected else {})


# ---- run-server.ps1 ------------------------------------------------------------------
# One PowerShell process runs every case, because starting it takes much longer than the work itself.
POWERSHELL = """
$ErrorActionPreference = 'Stop'  # as in the script
$tree = [System.Management.Automation.Language.Parser]::ParseFile('@SCRIPT@', [ref]$null, [ref]$null)
$kind = [System.Management.Automation.Language.FunctionDefinitionAst]
$tree.FindAll({ $args[0] -is $kind }, $false) | ForEach-Object { . ([scriptblock]::Create($_.Extent.Text)) }
$script:AlwaysForwardedSettings = @('@NAME@')
$script:LegacyServerNames = @('zen')
function Read-Host { 'y' }
function Test-Command { $true }
function Set-ClaudeMcpToolTimeout { }
function claude {
    if ($args[1] -eq 'add') { [IO.File]::WriteAllText("$folder/claude.txt", ($args -join '|')) }
    $global:LASTEXITCODE = 0
}
foreach ($case in (Get-Content cases.json -Raw | ConvertFrom-Json)) {
    $folder = $case.folder
    Set-Location $folder
    foreach ($name in 'USERPROFILE', 'APPDATA', 'LOCALAPPDATA') { Set-Item "env:$name" $folder }
    [Environment]::SetEnvironmentVariable('OPENAI_API_KEY', $null)
    [Environment]::SetEnvironmentVariable('@NAME@', $case.value)
    if ($case.only_gemini) { Test-GeminiCliIntegration 'python' "$folder/server.py"; continue }
    Import-EnvFile
    foreach ($mode in 'editor', 'docker') {
        $client = @{ Name = $mode; DetectionType = 'Path'; DetectionPath = $folder
                     ConfigPath = "$folder/$mode/mcp.json"; ConfigJsonPath = 'servers.unison' }
        Configure-McpClient -Client $client -UseDocker ($mode -eq 'docker') -PythonPath 'python' -ServerPath "$folder/server.py"
    }
    Test-ClaudeCliIntegration 'python' "$folder/server.py"
    Test-CodexCliIntegration 'python' "$folder/server.py"
    Test-QwenCliIntegration 'python' "$folder/server.py"
    Test-GeminiCliIntegration 'python' "$folder/server.py"
}
"""


#: Gemini CLI entries for Unison that exist before the script runs, and the settings each must have afterwards
GEMINI_ENTRIES = {
    "moved": ({"command": "/old/path", "env": {"KEEP": "1"}}, {"KEEP": "1", NAME: "true"}),
    "without-a-command": ({"httpUrl": "http://localhost:1/mcp"}, {NAME: "true"}),
    "not-an-entry": ("text", {NAME: "true"}),
}


@pytest.fixture(scope="module")
def windows_run(tmp_path_factory):
    """Run every case; returns the folder of each case by its id, and the output."""
    if shutil.which("pwsh") is None:
        pytest.skip("PowerShell is not installed")
    root = tmp_path_factory.mktemp("windows")
    folders = {}
    for case in CASES:
        env_file, _, _ = case.values
        folder = folders[case.id] = root / case.id
        (folder / ".gemini").mkdir(parents=True)
        (folder / ".gemini" / "settings.json").write_text(
            json.dumps({"theme": "x", "mcpServers": {"zen": {}, "other": {"command": "keep"}}}), encoding="utf-8"
        )
        if env_file is not None:
            (folder / ".env").write_text(env_file, encoding="utf-8")
    cases = [{"folder": str(folders[case.id]), "value": case.values[1]} for case in CASES]
    for name, (before, _) in GEMINI_ENTRIES.items():
        folder = folders[name] = root / name
        (folder / ".gemini").mkdir(parents=True)
        (folder / ".gemini" / "settings.json").write_text(
            json.dumps({"mcpServers": {"unison": before}}), encoding="utf-8"
        )
        cases.append({"folder": str(folder), "value": "true", "only_gemini": True})
    (root / "cases.json").write_text(json.dumps(cases), encoding="utf-8")
    script = POWERSHELL.replace("@SCRIPT@", str(ROOT / "run-server.ps1")).replace("@NAME@", NAME)
    done = subprocess.run(
        ["pwsh", "-NoProfile", "-NonInteractive", "-Command", script],
        cwd=root,
        env=environment(root, None),
        capture_output=True,
        text=True,
        timeout=600,  # only ends a process that hangs; a busy computer needs minutes
    )
    return folders, done.stdout + done.stderr


@pytest.mark.parametrize("case", [case.id for case in CASES])
def test_the_windows_script_passes_the_setting_to_every_client(windows_run, case):
    folders, output = windows_run
    folder = folders[case]
    env_file, _, expected = next(item.values for item in CASES if item.id == case)
    wanted = {NAME: expected} if expected else {}

    def entry(path: str, container="mcpServers") -> dict:
        assert (folder / path).exists(), output
        return json.loads((folder / path).read_text(encoding="utf-8-sig"))[container]["unison"]

    assert entry("editor/mcp.json", "servers").get("env", {}) == wanted
    docker = entry("docker/mcp.json", "servers")["args"]
    given = [docker[index + 1] for index, item in enumerate(docker) if item == "-e"]
    assert given == [f"{key}={value}" for key, value in wanted.items()]
    assert docker[-3:] == ["unison-mcp-server:latest", "python", "server.py"]

    options = "".join(f"-e|{key}={value}|" for key, value in wanted.items())
    registration = (folder / "claude.txt").read_text(encoding="utf-8")
    assert registration == f"mcp|add|{options}-s|user|unison|python|{folder}/server.py"

    from_file = {NAME: "false"} if env_file and env_file.startswith(NAME) else {}
    codex = (folder / ".codex" / "config.toml").read_text(encoding="utf-8")
    assert re.findall(rf'^{NAME} = "(.*)"$', codex, re.M) == list((wanted | from_file).values())
    qwen = entry(".qwen/settings.json").get("env", {})
    assert {key: value for key, value in qwen.items() if key == NAME} == wanted | from_file

    assert entry(".gemini/settings.json").get("env", {}) == wanted
    gemini = json.loads((folder / ".gemini" / "settings.json").read_text(encoding="utf-8-sig"))
    assert gemini["theme"] == "x", "the person's other settings stay"
    assert set(gemini["mcpServers"]) == {"other", "unison"}


@pytest.mark.parametrize("name", GEMINI_ENTRIES)
def test_the_windows_script_updates_an_existing_gemini_entry(windows_run, name):
    folders, output = windows_run
    settings = json.loads((folders[name] / ".gemini" / "settings.json").read_text(encoding="utf-8-sig"))
    entry = settings["mcpServers"]["unison"]
    assert entry["command"].endswith("unison-mcp-server.cmd"), output
    assert entry["env"] == GEMINI_ENTRIES[name][1]

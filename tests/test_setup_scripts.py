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
LIVE = "UNISON_LIVE_MODEL_LIST"
LOGS = "UNISON_LOG_DIR"
NAMES = [LIVE, LOGS]

#: The values in the shell; the folder has a space and a backslash, which TOML has to escape
SHELL = {LIVE: "true", LOGS: "/srv/my logs\\unison"}
FILE = {LIVE: "false", LOGS: "/from the file"}

#: What .env holds, what the shell holds, what a client gets from the shell, and what .env holds of these names
CASES = [
    pytest.param("OPENAI_API_KEY=k\n", SHELL, SHELL, {}, id="shell-with-other-settings-in-env-file"),
    pytest.param(f"OPENAI_API_KEY=k\n# {LIVE}=false\n# {LOGS}=/x\n", SHELL, SHELL, {}, id="a-comment-is-not-a-setting"),
    pytest.param(None, SHELL, SHELL, {}, id="no-env-file"),
    pytest.param(f'{LIVE}=false\n{LOGS}="{FILE[LOGS]}"\n', SHELL, {}, FILE, id="env-file-wins"),
    pytest.param(f"OPENAI_API_KEY=k\nexport {LIVE} =\nexport {LOGS}=\n", SHELL, {}, {}, id="env-file-wins-when-empty"),
    pytest.param(
        f'OPENAI_API_KEY=k\n{LOGS}="{FILE[LOGS]}"\n',
        SHELL,
        {LIVE: SHELL[LIVE]},
        {LOGS: FILE[LOGS]},
        id="env-file-names-one-of-them",
    ),
    pytest.param("OPENAI_API_KEY=k\n", {}, {}, {}, id="not-set"),
]


def environment(home: Path, shell: dict[str, str]) -> dict[str, str]:
    env = {"HOME": str(home), "USERPROFILE": str(home), "APPDATA": str(home), "LOCALAPPDATA": str(home)}
    env["PATH"] = os.pathsep.join([str(Path(sys.executable).parent), os.environ["PATH"]])
    return env | shell


def test_both_scripts_have_the_same_list():
    shell = re.search(r"ALWAYS_FORWARDED_SETTINGS=\((.*?)\)", (ROOT / "run-server.sh").read_text(encoding="utf-8"))
    windows = re.search(
        r"\$script:AlwaysForwardedSettings = @\((.*?)\)", (ROOT / "run-server.ps1").read_text(encoding="utf-8")
    )
    assert re.findall(r'"(\w+)"', shell[1]) == re.findall(r'"(\w+)"', windows[1]) == NAMES


# ---- run-server.sh -------------------------------------------------------------------
@pytest.mark.skipif(sys.platform == "win32", reason="run-server.sh is for macOS and Linux")
class TestShellScript:
    def run(self, folder: Path, env_file: str | None, shell: dict[str, str], commands: str, answer="y") -> str:
        if env_file is not None:
            (folder / ".env").write_text(env_file, encoding="utf-8")
        done = subprocess.run(
            ["/bin/bash", "-c", f'source "{ROOT}/run-server.sh"\n{commands}'],
            cwd=folder,
            env=environment(folder, shell),
            input=answer,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert done.returncode == 0, done.stderr
        return done.stdout

    @pytest.mark.parametrize("env_file, shell, added, from_file", CASES)
    def test_settings_for_clients(self, tmp_path, env_file, shell, added, from_file):
        out = self.run(tmp_path, env_file, shell, "parse_env_variables")
        settings = [line.split("=", 1) for line in out.splitlines() if "=" in line]
        assert len({name for name, _ in settings}) == len(settings)
        found = dict(settings)
        assert {name: value for name, value in found.items() if name in NAMES} == added | from_file
        assert found.get("OPENAI_API_KEY") == ("k" if "OPENAI_API_KEY=k" in (env_file or "") else None)

    def test_a_first_run_env_file_keeps_the_settings_and_not_the_keys_of_the_shell(self, tmp_path):
        example = (ROOT / ".env.example").read_text(encoding="utf-8")
        shell = {LOGS: SHELL[LOGS], "OPENAI_API_KEY": "from-the-shell"}
        out = self.run(tmp_path, example, shell, "parse_env_variables")
        found = dict(line.split("=", 1) for line in out.splitlines() if "=" in line)
        assert "DEFAULT_MODEL" in found, "the file yields other settings"
        assert found[LOGS] == SHELL[LOGS]
        assert "OPENAI_API_KEY" not in found

    @pytest.mark.parametrize("env_file, shell, added, from_file", CASES)
    def test_an_editor_entry(self, tmp_path, env_file, shell, added, from_file):
        config = tmp_path / "editor" / "mcp.json"
        self.run(tmp_path, env_file, shell, f'configure_json_mcp_host Editor "{config}" servers python server.py')
        entry = json.loads(config.read_text(encoding="utf-8"))["servers"]["unison"]
        assert entry.get("env") == (added or None)
        assert entry["command"] == "python"

    @pytest.mark.parametrize("env_file, shell, added, from_file", CASES)
    @pytest.mark.parametrize("before", [{}, {"command": "/old/path", "env": {"KEEP": "1"}}], ids=["new", "moved"])
    def test_a_gemini_cli_entry(self, tmp_path, env_file, shell, added, from_file, before):
        config = tmp_path / ".gemini" / "settings.json"
        config.parent.mkdir()
        config.write_text(json.dumps({"theme": "x", "mcpServers": {"unison": before} if before else {}}))
        self.run(tmp_path, env_file, shell, f'check_gemini_cli_integration python server.py "{tmp_path}"')
        settings = json.loads(config.read_text(encoding="utf-8"))
        entry = settings["mcpServers"]["unison"]
        assert settings["theme"] == "x"
        assert entry["command"] == f"{tmp_path}/unison-mcp-server"
        assert entry.get("env", {}) == before.get("env", {}) | added


# ---- run-server.sh, the log folder ---------------------------------------------------
@pytest.mark.skipif(sys.platform == "win32", reason="run-server.sh is for macOS and Linux")
class TestShellLogFolder:
    """A copy of the script stands in a temporary project, so that nothing reaches the real ``logs`` folder."""

    #: ``tail`` would never return
    STAND_IN = 'tail() { echo "tail|$1|$2"; }\n'

    @pytest.fixture
    def place(self, tmp_path):
        project, home = tmp_path / "my project", tmp_path / "my home"
        project.mkdir()
        home.mkdir()
        shutil.copy(ROOT / "run-server.sh", project / "run-server.sh")
        return project, home

    def run(self, place, shell: dict[str, str], commands: str) -> subprocess.CompletedProcess[str]:
        project, home = place
        # $0 gives the script its folder; it must differ from the sourced file, or main would run
        return subprocess.run(
            ["/bin/bash", "-c", f'source "{project}/run-server.sh"\n{self.STAND_IN}{commands}', f"{project}/caller"],
            cwd=project,
            env=environment(home, shell),
            capture_output=True,
            text=True,
            timeout=60,
        )

    @pytest.mark.parametrize(
        "value, expected",
        [
            (None, "{project}/logs"),
            ("", "{project}/logs"),
            ("   ", "{project}/logs"),
            ("/srv/my logs", "/srv/my logs"),
            ("  /srv/my logs  ", "/srv/my logs"),
            ("~", "{home}"),
            ("~/unison logs", "{home}/unison logs"),
            ("/srv/~/logs", "/srv/~/logs"),
        ],
    )
    def test_the_folder(self, place, value, expected):
        done = self.run(place, {} if value is None else {LOGS: value}, "log_dir")
        assert done.returncode == 0, done.stderr
        assert done.stdout == expected.format(project=place[0], home=place[1]) + "\n"

    @pytest.mark.parametrize(
        "env_file, expected",
        [
            (None, "{project}/logs"),
            (f'{LOGS}="{{chosen}}"\n', "{chosen}"),
            (f'{LOGS}="~/unison-logs"\n', "{home}/unison-logs"),
        ],
        ids=["without-the-setting", "a-chosen-folder", "the-home-sign-in-quotes"],
    )
    def test_following_the_log(self, place, env_file, expected):
        project, home = place
        chosen = project.parent / "chosen logs"
        if env_file is not None:
            (project / ".env").write_text(env_file.format(chosen=chosen), encoding="utf-8")
        done = self.run(place, {}, "if [[ -f .env ]]; then set -a; source .env; set +a; fi\nfollow_logs")
        assert done.returncode == 0, done.stderr
        log = Path(expected.format(project=project, home=home, chosen=chosen)) / "mcp_server.log"
        assert f"tail|-f|{log}" in done.stdout.splitlines()
        assert log.is_file()
        assert not list(project.parent.rglob("~"))

    def test_a_relative_path_is_refused_and_creates_nothing(self, place):
        done = self.run(place, {LOGS: "my-logs"}, "follow_logs")
        assert done.returncode != 0
        assert LOGS in done.stderr and "full path" in done.stderr
        assert "tail|" not in done.stdout
        assert not (place[0] / "my-logs").exists()

    @pytest.mark.parametrize(
        "folder, full", [("/a b", True), ("C:/logs", True), ("c:\\logs", True), ("my-logs", False)]
    )
    def test_full_paths(self, place, folder, full):
        done = self.run(place, {}, f"is_full_path '{folder}' && echo yes || echo no")
        assert done.stdout.strip() == ("yes" if full else "no")

    def test_the_location_message_uses_the_same_folder(self):
        script = (ROOT / "run-server.sh").read_text(encoding="utf-8")
        assert "logs_folder=$(log_dir)" in script
        assert 'echo "Logs will be written to: $logs_folder/$LOG_FILE"' in script
        assert "$LOG_DIR" not in script


# ---- run-server.ps1 ------------------------------------------------------------------
# One PowerShell process runs every case, because starting it takes much longer than the work itself.
POWERSHELL = """
$ErrorActionPreference = 'Stop'  # as in the script
$tree = [System.Management.Automation.Language.Parser]::ParseFile('@SCRIPT@', [ref]$null, [ref]$null)
$kind = [System.Management.Automation.Language.FunctionDefinitionAst]
$tree.FindAll({ $args[0] -is $kind }, $false) | ForEach-Object { . ([scriptblock]::Create($_.Extent.Text)) }
$script:AlwaysForwardedSettings = @(@NAMES@)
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
    foreach ($name in @(@NAMES@)) { [Environment]::SetEnvironmentVariable($name, $case.shell.$name) }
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
    "moved": ({"command": "/old/path", "env": {"KEEP": "1"}}, {"KEEP": "1", **SHELL}),
    "without-a-command": ({"httpUrl": "http://localhost:1/mcp"}, SHELL),
    "not-an-entry": ("text", SHELL),
}


@pytest.fixture(scope="module")
def windows_run(tmp_path_factory):
    """Run every case; returns the folder of each case by its id, and the output."""
    if shutil.which("pwsh") is None:
        pytest.skip("PowerShell is not installed")
    root = tmp_path_factory.mktemp("windows")
    folders = {}
    for case in CASES:
        env_file = case.values[0]
        folder = folders[case.id] = root / case.id
        (folder / ".gemini").mkdir(parents=True)
        (folder / ".gemini" / "settings.json").write_text(
            json.dumps({"theme": "x", "mcpServers": {"zen": {}, "other": {"command": "keep"}}}), encoding="utf-8"
        )
        if env_file is not None:
            (folder / ".env").write_text(env_file, encoding="utf-8")
    cases = [{"folder": str(folders[case.id]), "shell": case.values[1]} for case in CASES]
    for name, (before, _) in GEMINI_ENTRIES.items():
        folder = folders[name] = root / name
        (folder / ".gemini").mkdir(parents=True)
        (folder / ".gemini" / "settings.json").write_text(
            json.dumps({"mcpServers": {"unison": before}}), encoding="utf-8"
        )
        cases.append({"folder": str(folder), "shell": SHELL, "only_gemini": True})
    (root / "cases.json").write_text(json.dumps(cases), encoding="utf-8")
    script = POWERSHELL.replace("@NAMES@", ", ".join(f"'{name}'" for name in NAMES))
    return folders, run_powershell(script, root, environment(root, {}))


def run_powershell(script: str, folder: Path, env: dict[str, str]) -> str:
    done = subprocess.run(
        ["pwsh", "-NoProfile", "-NonInteractive", "-Command", script.replace("@SCRIPT@", str(ROOT / "run-server.ps1"))],
        cwd=folder,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,  # only ends a process that hangs; a busy computer needs minutes
    )
    return done.stdout + done.stderr


@pytest.mark.parametrize("case", [case.id for case in CASES])
def test_the_windows_script_passes_the_setting_to_every_client(windows_run, case):
    folders, output = windows_run
    folder = folders[case]
    _, _, wanted, from_file = next(item.values for item in CASES if item.id == case)

    def entry(path: str, container="mcpServers") -> dict:
        assert (folder / path).exists(), output
        return json.loads((folder / path).read_text(encoding="utf-8-sig"))[container]["unison"]

    assert entry("editor/mcp.json", "servers").get("env", {}) == wanted
    docker = entry("docker/mcp.json", "servers")["args"]
    given = [docker[index + 1] for index, item in enumerate(docker) if item == "-e"]
    assert given == [f"{key}={value}" for key, value in wanted.items() if key != LOGS]
    assert not any(LOGS in item for item in docker), "the container cannot write to a folder of this computer"
    assert docker[-3:] == ["unison-mcp-server:latest", "python", "server.py"]

    options = "".join(f"-e|{key}={value}|" for key, value in wanted.items())
    registration = (folder / "claude.txt").read_text(encoding="utf-8")
    assert registration == f"mcp|add|{options}-s|user|unison|python|{folder}/server.py"

    codex = (folder / ".codex" / "config.toml").read_text(encoding="utf-8")
    lines = re.findall(rf'^({"|".join(NAMES)}) = "(.*)"$', codex, re.M)
    escaped = {key: value.replace("\\", "\\\\") for key, value in (wanted | from_file).items()}
    assert len(lines) == len(escaped) and dict(lines) == escaped
    qwen = entry(".qwen/settings.json").get("env", {})
    assert {key: value for key, value in qwen.items() if key in NAMES} == wanted | from_file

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


# ---- run-server.ps1, the log folder --------------------------------------------------
POWERSHELL_LOGS = """
$ErrorActionPreference = 'Stop'
$tree = [System.Management.Automation.Language.Parser]::ParseFile('@SCRIPT@', [ref]$null, [ref]$null)
$kind = [System.Management.Automation.Language.FunctionDefinitionAst]
$tree.FindAll({ $args[0] -is $kind }, $false) | ForEach-Object { . ([scriptblock]::Create($_.Extent.Text)) }
$script:LOG_FILE = 'mcp_server.log'
function Start-Server { [IO.File]::WriteAllText("$folder/started.txt", 'yes') }
$results = @{}
foreach ($case in (Get-Content cases.json -Raw | ConvertFrom-Json)) {
    $folder = $case.folder
    Set-Location $folder
    [Environment]::SetEnvironmentVariable('UNISON_LOG_DIR', $case.value)
    if (Test-Path ".env") { Import-EnvFile }
    $result = @{ folder = "$(Get-LogDir)" }
    if ($case.follow) {
        function Get-Content { param($LiteralPath, [switch]$Wait) [IO.File]::WriteAllText("$folder/followed.txt", "$LiteralPath|$Wait") }
        Follow-Logs
        Remove-Item function:Get-Content
    }
    if ($case.initialize) {
        Initialize-Logging
        $result.afterDocker = @(Get-ChildItem -Recurse -Directory -Name)
        Initialize-Logging -Path (Get-LogDir)
    }
    $results[$case.id] = $result
}
$results | ConvertTo-Json -Depth 5 | Set-Content ../results.json
"""

#: The setting in the shell, and the folder it stands for
FOLDERS = {
    "absent": (None, "{project}/logs"),
    "blank": ("   ", "{project}/logs"),
    "full-path": ("  /srv/my logs\\unison  ", "/srv/my logs\\unison"),
    "home": ("~", "{home}"),
    "below-home": ("~/unison logs", "{home}/unison logs"),
    # A backslash after ~ separates folders on Windows only
    "below-home-backslash": ("~\\unison logs", "{home}\\unison logs" if os.name == "nt" else "~\\unison logs"),
}

#: What .env holds, and the folder whose log is followed
FOLLOWED = {
    "follow-default": (None, "{project}/logs"),
    "follow-chosen": (f'{LOGS}="{{chosen}}"\n', "{chosen}"),
    "follow-home-in-quotes": (f'{LOGS}="~/unison-logs"\n', "{home}/unison-logs"),
}


@pytest.fixture(scope="module")
def windows_logs(tmp_path_factory):
    """Run every log folder case; returns the root folder, the results by case id, and the output."""
    if shutil.which("pwsh") is None:
        pytest.skip("PowerShell is not installed")
    root = tmp_path_factory.mktemp("windows-logs")
    home, chosen = root / "my home", root / "chosen [logs]"
    home.mkdir()
    cases = []
    for name, (value, _) in FOLDERS.items():
        (root / name).mkdir()
        cases.append({"id": name, "folder": str(root / name), "value": value})
    for name, (env_file, expected) in FOLLOWED.items():
        project = root / name
        project.mkdir()
        if env_file is not None:
            (project / ".env").write_text(env_file.format(chosen=chosen), encoding="utf-8")
        # Without the file the script starts the server instead of following
        log = Path(expected.format(project=project, home=home, chosen=chosen)) / "mcp_server.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        log.touch()
        cases.append({"id": name, "folder": str(project), "value": None, "follow": True})
    (root / "initialize").mkdir()
    # A folder that cannot be made: below an ordinary file on Windows, elsewhere in a folder without write access
    locked = root / "locked"
    if os.name == "nt":
        locked.touch()
    else:
        locked.mkdir(mode=0o500)
    values = {"initialize": root / "new" / "my logs", "unusable": locked / "logs", "relative": "my-logs"}
    for name, value in values.items():
        (root / name).mkdir(exist_ok=True)
        cases.append({"id": name, "folder": str(root / name), "value": str(value), "initialize": True})
    (root / "cases.json").write_text(json.dumps(cases), encoding="utf-8")
    output = run_powershell(POWERSHELL_LOGS, root, environment(home, {}))
    locked.chmod(0o700)
    assert (root / "results.json").exists(), output
    return root, json.loads((root / "results.json").read_text(encoding="utf-8-sig")), output


@pytest.mark.parametrize("name", FOLDERS)
def test_the_windows_log_folder(windows_logs, name):
    root, results, output = windows_logs
    expected = FOLDERS[name][1].format(project=root / name, home=root / "my home")
    assert Path(results[name]["folder"]) == Path(expected), output


@pytest.mark.parametrize("name", FOLLOWED)
def test_the_windows_script_follows_the_log(windows_logs, name):
    root, _, output = windows_logs
    project = root / name
    folder = FOLLOWED[name][1].format(project=project, home=root / "my home", chosen=root / "chosen [logs]")
    followed, wait = (project / "followed.txt").read_text(encoding="utf-8").split("|")
    assert Path(followed) == Path(folder) / "mcp_server.log", output
    assert wait == "True"
    assert f"Following logs at: {followed}" in output
    assert not (project / "started.txt").exists()
    assert not list(root.rglob("~"))


def test_the_windows_script_creates_the_chosen_folder_and_keeps_logs_for_docker(windows_logs):
    root, results, output = windows_logs
    assert results["initialize"]["afterDocker"] == ["logs"], "Docker Compose mounts the logs folder of the project"
    assert (root / "new" / "my logs").is_dir(), output


def test_the_windows_script_creates_no_folder_for_a_relative_path(windows_logs):
    root, _, output = windows_logs
    assert "UNISON_LOG_DIR must be a full path, not 'my-logs'" in output
    assert not (root / "relative" / "my-logs").exists()


def test_an_unusable_log_folder_does_not_stop_the_windows_script(windows_logs):
    root, results, output = windows_logs
    assert "unusable" in results, output
    if os.name == "nt" or os.geteuid() != 0:  # root may write anywhere
        assert "Could not create the log folder" in output
        assert not (root / "locked" / "logs").exists()

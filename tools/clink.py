"""clink tool - bridge Unison MCP requests to external AI CLIs."""

from __future__ import annotations

import asyncio
import contextlib
import functools
import json
import logging
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, NoReturn

from mcp.types import TextContent
from pydantic import BaseModel, Field

from clink import get_registry
from clink.agents import AgentOutput, CLIAgentError, create_agent
from clink.constants import CLINK_DEPTH_ENV_VAR, CLINK_MAX_DEPTH_ENV_VAR, DEFAULT_CLINK_MAX_DEPTH
from clink.models import ResolvedCLIClient, ResolvedCLIRole
from clink.workdir import Derivation, WorkingDirError, derive_working_dir, roots_from_uris
from config import TEMPERATURE_BALANCED
from tools.clink_jobs import (
    CANCEL_WAIT_SECONDS,
    DEFAULT_WAIT_SECONDS,
    MAX_WAIT_SECONDS,
    PROGRESS_INTERVAL_SECONDS,
    ClinkJob,
    get_clink_job_manager,
    report_progress,
    wait_budget,
    wait_with_progress,
)
from tools.models import ToolModelCategory, ToolOutput
from tools.shared.base_models import COMMON_FIELD_DESCRIPTIONS
from tools.shared.batch_support import execution_mode_rejection
from tools.shared.exceptions import ToolExecutionError
from tools.simple.base import SchemaBuilder, SimpleTool
from utils.env import get_env
from utils.fs_snapshot import SnapshotStats, capture_snapshot, classify_changes, diff_snapshots
from utils.launch_info import cwd_substitution
from utils.mcp_context import get_current_request_context

#: clink arguments that steer job control rather than the CLI run itself;
#: stripped before arguments reach the blocking execution path.
_JOB_CONTROL_KEYS = frozenset({"job_id", "cancel", "wait_seconds", "idempotency_key"})

# Wall-clock ceiling for each read-only verification snapshot. Observed live:
# an unbounded walk of a large OneDrive-synced repo took 60-90s per snapshot
# (twice per call), starving the actual CLI run of the MCP host's tool-timeout
# budget. Override with CLINK_SNAPSHOT_BUDGET_SECONDS.
_DEFAULT_SNAPSHOT_BUDGET_SECONDS = 30.0

# Working-directory derivation (clink/workdir.py) is filesystem work: it runs off the event loop under a
# cooperative deadline, with an outer wait_for as a backstop for a probe blocked inside the kernel (a
# hung network mount). Module-level so tests can shrink them.
_WORKDIR_DEADLINE_SECONDS = 2.0
_WORKDIR_WAIT_SECONDS = 2.5

logger = logging.getLogger(__name__)

MAX_RESPONSE_CHARS = 20_000

SUMMARY_PATTERN = re.compile(r"<SUMMARY>(.*?)</SUMMARY>", re.IGNORECASE | re.DOTALL)

# Stated in both the Pydantic field description and the published JSON schema for ``model``: the string
# is the external CLI's business, and Unison's own batch execution never applies to a subprocess.
_MODEL_FORWARDING_NOTE = (
    "The value is forwarded to the external CLI verbatim, exactly as given (including any colon-delimited "
    "suffix); Unison does not parse or rewrite it. Server-side batch execution does not apply to clink "
    "(there is no execution_mode here and Unison never submits a provider batch for a CLI call); whether a "
    "model string yields batch pricing is up to the CLI and its provider. A 'supported_models' allowlist "
    "matches exactly, so a suffixed value does not match an unsuffixed entry."
)


def _json_safe(text: str) -> str:
    """Escape lone surrogates (a surrogateescape'd non-UTF-8 directory name) so the response serializes as UTF-8."""
    return text.encode("utf-8", "backslashreplace").decode("utf-8")


def _check_recursion_guard() -> None:
    """Raise ``ToolExecutionError`` when the clink recursion depth is exceeded.

    Reads ``UNISON_CLINK_DEPTH`` (default 0) and compares against
    ``CLINK_MAX_RECURSION_DEPTH`` (default :data:`DEFAULT_CLINK_MAX_DEPTH`).
    The depth is incremented by :meth:`BaseCLIAgent._build_environment` for
    every CLI we spawn, so a clink-spawned CLI that itself invokes Unison
    via MCP sees a higher depth at this entry point.

    With the default max of 1, depth 0 and 1 succeed (so the user's primary
    CLI → Unison → a clink-spawned CLI works normally), but depth 2+ fails
    (the spawned CLI re-invoking Unison creates the loop).
    """
    raw_depth = os.environ.get(CLINK_DEPTH_ENV_VAR, "")
    try:
        current_depth = int(raw_depth) if raw_depth else 0
    except ValueError:
        current_depth = 0

    raw_max = os.environ.get(CLINK_MAX_DEPTH_ENV_VAR, "")
    try:
        max_depth = int(raw_max) if raw_max else DEFAULT_CLINK_MAX_DEPTH
    except ValueError:
        max_depth = DEFAULT_CLINK_MAX_DEPTH

    if current_depth > max_depth:
        raise ToolExecutionError(
            f"clink recursion limit exceeded "
            f"({CLINK_DEPTH_ENV_VAR}={current_depth}, max={max_depth}). "
            f"This usually means the calling CLI has Unison wired as an MCP "
            f"server while also invoking the clink tool, creating a loop. "
            f"Remove Unison from the calling CLI's MCP server config, or "
            f"raise {CLINK_MAX_DEPTH_ENV_VAR} in your environment if the "
            f"depth is intentional."
        )


def model_rejection(client: ResolvedCLIClient, model: str | None) -> str | None:
    """Why ``model`` must not be passed to this CLI, or ``None``."""
    if not model:
        return None
    if model.startswith("-"):
        # A model value beginning with "-" can be interpreted as a CLI flag by the spawned CLI (or collide with an
        # adjacent flag during read-only flag stripping), corrupting the command. Real model identifiers never start
        # with "-".
        return f"Invalid model '{model}': model identifiers cannot start with '-'."
    if client.supported_models and model not in client.supported_models:
        allowed = ", ".join(client.supported_models)
        return (
            f"Model '{model}' is not in the supported_models allowlist for CLI "
            f"'{client.name}'. Allowed values: {allowed}."
        )
    return None


# clink-specific wording: the shared "images" text promises visual context, which only some CLIs deliver.
_IMAGES_DESCRIPTION = (
    "Optional absolute image paths or base64 blobs. Delivered only to CLIs with image transport (amp, copilot); "
    "aider, claude, codex, crush, gemini and opencode ignore them."
)

_READ_ONLY_DESCRIPTION = (
    "Restrict the external CLI to read-only operations. Layers: (1) the CLI's own sandbox/plan flag where it has one "
    "(claude, codex, gemini, aider, copilot; amp, crush, opencode and custom CLIs have none), (2) a prompt "
    "instruction, (3) a post-run snapshot diff of the working directory subtree (detective, not preventive: it "
    "cannot see out-of-tree writes or command side effects). Check metadata.read_only_enforced (false means layer 1 "
    "did not apply) and metadata.read_only_violations. Violations are reported in metadata and do not block the "
    "response."
)


class CLinkRequest(BaseModel):
    """Request model for clink tool."""

    prompt: str | None = Field(
        default=None,
        description="Prompt forwarded to the target CLI. Required when starting a run; omit with job_id.",
    )
    job_id: str | None = Field(
        default=None,
        description=(
            "Continue a previous clink call that returned status='running'. Pass ONLY the job_id "
            "(optionally with wait_seconds or cancel); the call waits for the running CLI and "
            "returns its full result when finished."
        ),
    )
    cancel: bool = Field(
        default=False,
        description="With job_id: cancel the running job and kill the CLI's process tree.",
    )
    wait_seconds: int | None = Field(
        default=None,
        description="How long this call may wait before returning a still-running job payload (0-50, default 45).",
    )
    idempotency_key: str | None = Field(
        default=None,
        description=(
            "Optional client-chosen key. Retrying a start call with the same key while the original "
            "run is still going returns the existing job instead of launching duplicate paid CLI work."
        ),
    )
    cli_name: str | None = Field(
        default=None,
        description=(
            "Configured CLI client name to invoke. Required when more than one CLI is "
            "configured; may be omitted only when a single CLI is configured, in which case "
            "that one is used."
        ),
    )
    role: str | None = Field(
        default=None,
        description="Optional role preset defined in the CLI configuration (defaults to 'default').",
    )
    absolute_file_paths: list[str] = Field(
        default_factory=list,
        description=COMMON_FIELD_DESCRIPTIONS["absolute_file_paths"],
    )
    images: list[str] = Field(
        default_factory=list,
        description=_IMAGES_DESCRIPTION,
    )
    continuation_id: str | None = Field(
        default=None,
        description=COMMON_FIELD_DESCRIPTIONS["continuation_id"],
    )
    read_only: bool = Field(
        default=False,
        description=_READ_ONLY_DESCRIPTION,
    )
    model: str | None = Field(
        default=None,
        description=(
            "Optional model identifier forwarded to the selected CLI. Opencode uses the "
            "'provider/model' convention (e.g. 'anthropic/claude-sonnet-4-5', 'openai/gpt-6.2-sol', "
            "'ollama/llama3.2'; opencode v2 also accepts 'provider/model#variant'); other CLIs "
            "accept their own forms (e.g. 'sonnet' for claude, "
            "model aliases for gemini/codex). When omitted, the CLI uses whatever default is "
            "set by its manifest. Validation is best-effort: if the selected CLI defines a "
            "'supported_models' allowlist in its manifest, the value is checked against it; "
            "otherwise invalid model strings surface as CLI-level errors (opencode's own error "
            "type and message lead the error text). " + _MODEL_FORWARDING_NOTE
        ),
    )
    working_dir: str | None = Field(
        default=None,
        description=(
            "Optional: may be omitted, in which case clink derives it (the directory this conversation "
            "already used, else the project root of absolute_file_paths, else the host's MCP roots, else the "
            "operator's configured defaults, else the MCP server's own working directory) and reports the choice in the "
            "response. Pass it to override, or when a call is refused as ambiguous or underivable. "
            "Absolute path to the directory the spawned CLI should run in (set as both its cwd and "
            "its PWD); broad directories such as / or /tmp are refused. Pass your project or "
            "worktree root so the CLI can see your files — some CLIs (e.g. Copilot) root their "
            "file tools at their working directory and refuse paths outside it."
        ),
    )


class CLinkTool(SimpleTool):
    """Bridge MCP requests to configured CLI agents.

    Schema metadata is cached at construction time and execution relies on the shared
    SimpleTool hooks for conversation memory. Prompt preparation is customised so we
    pass instructions and file references suitable for another CLI agent.
    """

    def __init__(self) -> None:
        # Cache registry metadata so the schema surfaces concrete enum values.
        self._registry = get_registry()
        self._cli_names = self._registry.list_clients()
        self._role_map: dict[str, list[str]] = {name: self._registry.list_roles(name) for name in self._cli_names}
        self._all_roles: list[str] = sorted({role for roles in self._role_map.values() for role in roles})
        # No vendor preference: a single configured client is the only implicit
        # default. With more than one, `cli_name` is required — see
        # _resolve_client() and the matching rule in get_input_schema().
        self._default_cli_name = self._cli_names[0] if len(self._cli_names) == 1 else None
        self._active_system_prompt: str = ""
        # Background jobs (tools/clink_jobs.py) run execute() on a private
        # instance after the originating MCP request has already returned;
        # sending progress against that completed request would violate the
        # spec, so job runners disable the heartbeat per instance.
        self._progress_heartbeat_enabled = True
        # Switches for a private run (one attempt of clink_attempts), see configure_private_run.
        self._offer_continuation = True
        self._private_prompt_section: str | None = None
        super().__init__()

    def disable_progress_heartbeat(self) -> None:
        """Suppress MCP progress notifications for this instance (job mode)."""
        self._progress_heartbeat_enabled = False

    def configure_private_run(self, prompt_section: str) -> None:
        """Make this instance run one CLI on behalf of another tool.

        No progress (the originating request may be over), no conversation thread (it would remember a directory that
        may be removed), and ``prompt_section`` in the prompt whatever a passed ``prompt.txt`` says.
        """
        self.disable_progress_heartbeat()
        self._offer_continuation = False
        self._private_prompt_section = prompt_section

    async def run_private(self, arguments: dict[str, Any]) -> list[TextContent]:
        """The blocking run of a privately configured instance."""
        return await self._execute_blocking(arguments)

    async def choose_directory(
        self, working_dir: str | None, passed_files: list[str], mcp_roots: Any = None
    ) -> Derivation:
        """clink's choice of directory for a new run, without any CLI's manifest."""
        request = CLinkRequest(working_dir=working_dir)
        return await self._derive_working_dir(request, None, passed_files, None, mcp_roots=mcp_roots)

    def _resolve_client(self, cli_name: str | None) -> ResolvedCLIClient:
        """Resolve the effective CLI client for a request.

        The single resolution path shared by every entry point that assembles a
        prompt or dispatches to a CLI, so no caller passes an unresolved value
        into the registry (where ``None`` would surface as an ``AttributeError``
        rather than an actionable message).

        ``cli_name`` is required whenever more than one client is configured —
        matching what :meth:`get_input_schema` already advertises. Selecting an
        arbitrary client instead would silently send the request somewhere the
        caller did not ask for.
        """
        if not self._cli_names:
            self._raise_tool_error("No CLI clients are configured for clink.")

        selected = (cli_name or "").strip() or self._default_cli_name
        if not selected:
            available = ", ".join(self._cli_names)
            self._raise_tool_error(
                f"'cli_name' is required when multiple CLI clients are configured. " f"Available clients: {available}."
            )

        try:
            return self._registry.get_client(selected)
        except KeyError as exc:
            self._raise_tool_error(str(exc))

    def get_name(self) -> str:
        return "clink"

    def get_description(self) -> str:
        # Deliberately names no CLI: the generated `cli_name` enum is the
        # authoritative list of configured targets, and a hardcoded example
        # list goes stale (this previously advertised Qwen, never a target).
        return (
            "Link a request to an external AI CLI through Unison MCP to reuse their capabilities "
            "inside existing workflows. See the 'cli_name' enum for the configured targets. "
            "Long runs never time out: each call waits a bounded time and returns status='running' "
            "with a job_id when the CLI needs longer — call clink again with just that job_id to "
            "keep waiting (cancel=true aborts). Never report the task done before a final result."
        )

    def get_annotations(self) -> dict[str, Any]:
        """clink is not read-only: the CLI it spawns can edit files and run commands in the working directory.

        Only ``read_only=true`` asks the CLI to refrain (via its own sandbox flag, a prompt instruction and a
        post-run snapshot diff), and that is best-effort rather than a guarantee, so the tool is published as
        not read-only and an MCP client may confirm before calling it.
        """
        return {"readOnlyHint": False}

    def requires_model(self) -> bool:
        return False

    def get_model_category(self) -> ToolModelCategory:
        return ToolModelCategory.BALANCED

    def get_default_temperature(self) -> float:
        return TEMPERATURE_BALANCED

    def get_system_prompt(self) -> str:
        return self._active_system_prompt or ""

    def get_request_model(self):
        return CLinkRequest

    def get_input_schema(self) -> dict[str, Any]:
        # Surface configured CLI names and roles directly in the schema so MCP clients
        # (and downstream agents) can discover available options without consulting
        # a separate registry call.
        role_descriptions = []
        for name in self._cli_names:
            roles = ", ".join(sorted(self._role_map.get(name, ["default"]))) or "default"
            role_descriptions.append(f"{name}: {roles}")

        if role_descriptions:
            cli_available = ", ".join(self._cli_names) if self._cli_names else "(none configured)"
            default_text = (
                f" Default: {self._default_cli_name}." if self._default_cli_name and len(self._cli_names) <= 1 else ""
            )
            cli_description = (
                "Configured CLI client name (from conf/cli_clients). Available: " + cli_available + default_text
            )
            role_description = (
                "Optional role preset defined for the selected CLI (defaults to 'default'). Roles per CLI: "
                + "; ".join(role_descriptions)
            )
        else:
            cli_description = "Configured CLI client name (from conf/cli_clients)."
            role_description = "Optional role preset defined for the selected CLI (defaults to 'default')."

        properties = {
            "prompt": {
                "type": "string",
                "description": (
                    "User request forwarded to the CLI (conversation context is pre-applied). "
                    "Required when starting a run; omit when continuing with job_id."
                ),
            },
            "job_id": {
                "type": "string",
                "description": (
                    "Continue a previous clink call that returned status='running'. Pass ONLY the "
                    "job_id (optionally wait_seconds or cancel); returns the full result when the "
                    "CLI finishes, or another running payload to keep polling."
                ),
            },
            "cancel": {
                "type": "boolean",
                "default": False,
                "description": "With job_id: cancel the running job and kill the CLI's process tree.",
            },
            "wait_seconds": {
                "type": "integer",
                "description": "How long this call may wait before returning a still-running job payload (0-50, default 45).",
            },
            "idempotency_key": {
                "type": "string",
                "description": (
                    "Optional client-chosen key: retrying a start with the same key while the original "
                    "run is still going returns the existing job instead of duplicate paid CLI work."
                ),
            },
            "cli_name": {
                "type": "string",
                "enum": self._cli_names,
                "description": cli_description,
            },
            "role": {
                "type": "string",
                "enum": self._all_roles or ["default"],
                "description": role_description,
            },
            "absolute_file_paths": SchemaBuilder.SIMPLE_FIELD_SCHEMAS["absolute_file_paths"],
            "images": {**SchemaBuilder.COMMON_FIELD_SCHEMAS["images"], "description": _IMAGES_DESCRIPTION},
            "continuation_id": SchemaBuilder.COMMON_FIELD_SCHEMAS["continuation_id"],
            "read_only": {
                "type": "boolean",
                "default": False,
                "description": _READ_ONLY_DESCRIPTION,
            },
            "model": {
                "type": "string",
                "description": (
                    "Optional model forwarded to the selected CLI. Opencode uses 'provider/model' "
                    "(e.g. 'anthropic/claude-sonnet-4-5', 'openai/gpt-6.2-sol', 'ollama/llama3.2'; opencode v2 "
                    "also accepts 'provider/model#variant'); other CLIs "
                    "accept their own forms (e.g. 'sonnet' for claude). Omit to use the CLI's manifest "
                    "default. Validation is best-effort — invalid models surface as CLI-level errors "
                    "(opencode's own error type and message lead the text) unless the manifest declares a "
                    "'supported_models' allowlist. " + _MODEL_FORWARDING_NOTE
                ),
            },
            "working_dir": {
                "type": "string",
                "description": (
                    "Optional: may be omitted, in which case clink derives it (the directory this "
                    "conversation already used, else the project root of absolute_file_paths, else the host's "
                    "MCP roots, else the operator's configured defaults, else the server's own working "
                    "directory) and reports "
                    "the choice in the response. Pass it to override, or when a call is refused as "
                    "ambiguous or underivable. Absolute path to the directory the spawned CLI should run "
                    "in (set as both its cwd and its PWD); broad directories such as / or /tmp are "
                    "refused. Pass your project or worktree root so the CLI can see your files (some "
                    "CLIs root their file tools at their cwd)."
                ),
            },
        }

        # No schema-level required fields: a job continuation passes only
        # job_id, while a start needs prompt (and cli_name when several CLIs
        # are configured) — both enforced at runtime with actionable errors.
        schema = {
            "type": "object",
            "properties": properties,
            "required": [],
            "additionalProperties": False,
        }

        return schema

    def get_tool_fields(self) -> dict[str, dict[str, Any]]:
        """Unused by clink because we override the schema end-to-end."""
        return {}

    #: Bounds for how long a single clink call may wait before returning a
    #: still-running job payload (see tools/clink_jobs.py).
    _DEFAULT_JOB_WAIT_SECONDS = DEFAULT_WAIT_SECONDS
    _MAX_JOB_WAIT_SECONDS = MAX_WAIT_SECONDS
    _CANCEL_WAIT_SECONDS = CANCEL_WAIT_SECONDS

    async def execute(self, arguments: dict[str, Any]) -> list[TextContent]:
        """Dispatcher: start a run (bounded wait) or continue/cancel a job.

        Every call returns within the wait budget. Runs finishing inside it
        return exactly what a blocking call would have returned; longer runs
        return a job payload whose job_id continues the wait on the next call.
        ``CLINK_EXECUTION_MODE=blocking`` restores the pure blocking behavior.
        """
        # Server-side batch execution cannot apply to a CLI bridge; refuse it rather than ignore it.
        batch_rejection = execution_mode_rejection(self.get_name(), arguments, accepts_execution_mode=False)
        if batch_rejection:
            self._raise_tool_error(batch_rejection)

        job_id = str(arguments.get("job_id") or "").strip()
        if job_id:
            return await self._continue_job(job_id, arguments)

        if not str(arguments.get("prompt") or "").strip():
            self._raise_tool_error(
                "prompt is required to start a clink run (or pass job_id to continue a previous one)."
            )

        mode = (get_env("CLINK_EXECUTION_MODE") or "hybrid").strip().lower()
        if mode == "blocking":
            return await self._execute_blocking(arguments)

        run_args = {k: v for k, v in arguments.items() if k not in _JOB_CONTROL_KEYS}
        manager = get_clink_job_manager()
        job = manager.start(run_args, idempotency_key=arguments.get("idempotency_key"))
        await self._wait_for_job(job, self._wait_budget(arguments))
        return self._job_response(job)

    async def _continue_job(self, job_id: str, arguments: dict[str, Any]) -> list[TextContent]:
        manager = get_clink_job_manager()
        if arguments.get("cancel"):
            job = manager.cancel(job_id)
            if job is None:
                self._raise_tool_error(
                    f"Unknown clink job '{job_id}'. It may have expired or the MCP server restarted "
                    "(jobs are in-memory)."
                )
            await self._wait_for_job(job, self._CANCEL_WAIT_SECONDS)
            return self._job_response(job)

        job = manager.get(job_id)
        if job is None:
            self._raise_tool_error(
                f"Unknown clink job '{job_id}'. It may have expired (results are retained ~30 min) "
                "or the MCP server restarted (jobs are in-memory). Start a new clink run."
            )
        await self._wait_for_job(job, self._wait_budget(arguments))
        return self._job_response(job)

    def _wait_budget(self, arguments: dict[str, Any]) -> float:
        return wait_budget(arguments.get("wait_seconds"), self._DEFAULT_JOB_WAIT_SECONDS, self._MAX_JOB_WAIT_SECONDS)

    async def _wait_for_job(self, job: ClinkJob, budget_seconds: float) -> None:
        """Wait on the job's done-event, emitting progress heartbeats."""
        await wait_with_progress(
            job.done_event,
            budget_seconds,
            interval_seconds=self._PROGRESS_HEARTBEAT_INTERVAL_SECONDS,
            message=lambda: f"clink: {job.cli_name} still running ({int(job.elapsed_seconds())}s elapsed)",
            emit=self._emit_progress,
        )

    def _job_response(self, job: ClinkJob) -> list[TextContent]:
        if job.state == "completed" and job.result_json:
            # Transparent: exactly what the blocking call would have returned,
            # continuation offer and metadata included.
            return [TextContent(type="text", text=job.result_json)]
        if job.state == "failed" and job.error_json:
            raise ToolExecutionError(job.error_json)

        cancelling = job.state == "running" and job.cancel_requested
        payload: dict[str, Any] = {
            "status": "cancelling" if cancelling else job.state,
            "job_id": job.job_id,
            "cli_name": job.cli_name,
            "elapsed_seconds": round(job.elapsed_seconds(), 1),
        }
        if cancelling:
            payload["instructions"] = (
                "The cancel was accepted and the CLI is being stopped. Do not resubmit the task. "
                f"Call clink again with ONLY job_id='{job.job_id}' to confirm it reports 'cancelled'."
            )
        elif job.state == "running":
            payload["instructions"] = (
                "The CLI is still working. Call clink again with ONLY job_id="
                f"'{job.job_id}' to continue waiting (each call waits up to "
                f"{int(self._DEFAULT_JOB_WAIT_SECONDS)}s; pass cancel=true to abort). "
                "Do not report the task as done before receiving the final result."
            )
        output = ToolOutput(
            status="success",
            content=json.dumps(payload, indent=2),
            content_type="json",
            metadata={"tool_name": self.get_name()},
        )
        return [TextContent(type="text", text=output.model_dump_json())]

    async def _execute_blocking(self, arguments: dict[str, Any]) -> list[TextContent]:
        # Recursion guard: if we're already running inside a clink-spawned CLI
        # that itself wired Unison as an MCP server, refuse to spawn another
        # CLI rather than enter a context-window-exploding loop. See
        # clink-multi-cli-infrastructure spec for the env-var propagation
        # contract.
        _check_recursion_guard()

        # Files passed on THIS call, captured by the handler before the continuation merge replayed the first
        # turn's files (only present on continuation calls). Private: never reaches the request model.
        passed_files_raw = arguments.pop("_passed_file_paths", None)

        # The host's roots, resolved by the MCP handler in the foreground before any state changed (never by this
        # tool, and never by a background job, which only receives them through its run arguments). Private: always
        # popped, even for an explicit working_dir, so it never reaches the request model or the CLI invocation.
        # The handler is what keeps a client from smuggling this key in: this tool trusts whatever it receives.
        mcp_roots_raw = arguments.pop("_mcp_roots", None)

        self._current_arguments = arguments
        request = self.get_request_model()(**arguments)

        path_error = self._validate_file_paths(request)
        if path_error:
            self._raise_tool_error(path_error)

        client_config = self._resolve_client(request.cli_name)

        try:
            role_config = client_config.get_role(request.role)
        except KeyError as exc:
            self._raise_tool_error(str(exc))

        requested_model = (request.model or "").strip() or None
        rejection = model_rejection(client_config, requested_model)
        if rejection:
            self._raise_tool_error(rejection)

        absolute_file_paths = self.get_request_files(request)
        continuation_id = self.get_request_continuation_id(request)

        # One derived directory drives the spawn, PWD, the read-only snapshot and the reported metadata.
        if passed_files_raw is None:
            passed_files = list(absolute_file_paths)
        else:
            passed_files = [p for p in passed_files_raw if isinstance(p, str)]
        derivation = await self._derive_working_dir(
            request, client_config, passed_files, continuation_id, mcp_roots=mcp_roots_raw
        )
        working_dir = derivation.path
        provenance = self._provenance_metadata(derivation)

        images = self.get_request_images(request)

        from utils.tool_execution_context import ToolExecutionContext

        _exec_ctx = ToolExecutionContext.from_arguments(arguments)
        self._model_context = _exec_ctx.model_context if _exec_ctx else None

        system_prompt_text = role_config.prompt_path.read_text(encoding="utf-8")
        include_system_prompt = not self._use_external_system_prompt(client_config)

        try:
            prompt_text = await self._prepare_prompt_for_role(
                request,
                role_config,
                client=client_config,
                system_prompt=system_prompt_text,
                include_system_prompt=include_system_prompt,
            )
        except Exception as exc:
            logger.exception("Failed to prepare clink prompt")
            self._raise_tool_error(f"Failed to prepare prompt: {exc}", metadata=provenance)

        # Capture pre-execution filesystem snapshot for read-only verification.
        # Rooted at the same directory the CLI will actually run in.
        pre_snapshot = None
        read_only = getattr(request, "read_only", False)
        snapshot_dir = str(working_dir)
        snapshot_budget = self._snapshot_budget_seconds()
        pre_stats = SnapshotStats()
        if read_only:
            # Full-depth, include gitignored/transient so a deep or gitignored
            # write (e.g. to .env) cannot silently evade read-only verification.
            # Bulk dirs (.git, node_modules, ...) are pruned and the walk is
            # time-budgeted so verification can never starve the CLI call
            # itself of the host's tool-timeout budget.
            # Off the event loop: a budgeted walk can still take tens of
            # seconds, and background jobs must not stall poll responses.
            pre_snapshot = await asyncio.to_thread(
                capture_snapshot,
                snapshot_dir,
                include_ignored=True,
                time_budget_seconds=snapshot_budget,
                stats=pre_stats,
            )

        agent = create_agent(client_config)
        heartbeat = asyncio.create_task(self._progress_heartbeat(client_config.name))
        try:
            result = await agent.run(
                role=role_config,
                prompt=prompt_text,
                system_prompt=system_prompt_text if system_prompt_text.strip() else None,
                files=absolute_file_paths,
                images=images,
                read_only=read_only,
                model=requested_model,
                working_dir=working_dir,
            )
        except CLIAgentError as exc:
            metadata = self._build_error_metadata(client_config, exc, provenance=provenance)
            self._raise_tool_error(
                f"CLI '{client_config.name}' execution failed: {exc}",
                metadata=metadata,
            )
        finally:
            # Stop the heartbeat before any response (success or error) is
            # built: the spec forbids progress after request completion.
            heartbeat.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await heartbeat

        metadata = self._build_success_metadata(client_config, role_config, result, requested_model=requested_model)
        metadata = self._prune_metadata(metadata, client_config, reason="normal")

        # Report where the CLI actually ran, and how that directory was chosen, so callers never have to ask.
        metadata.update(provenance)

        # Post-execution read-only verification
        if read_only and pre_snapshot is not None:
            post_stats = SnapshotStats()
            post_snapshot = await asyncio.to_thread(
                capture_snapshot,
                snapshot_dir,
                include_ignored=True,
                time_budget_seconds=snapshot_budget,
                stats=post_stats,
            )
            diff = diff_snapshots(pre_snapshot, post_snapshot)
            sandbox_flags = agent.get_read_only_args()
            # Report enforcement honestly. `read_only_enforced` reflects whether a
            # layer-1 CLI/OS sandbox flag was actually applied. When it is empty,
            # the only enforcement is the prompt instruction plus this best-effort,
            # detective (not preventive) snapshot diff, which covers the
            # working-directory subtree only and cannot see command execution or
            # out-of-tree writes. Do not let an empty diff read as proof of no
            # side effects.
            metadata["read_only_sandbox_flags"] = sandbox_flags
            metadata["read_only_enforced"] = bool(sandbox_flags)
            metadata["read_only_enforcement"] = {
                "sandbox_flags": bool(sandbox_flags),
                "prompt_instruction": True,
                "post_execution_verification": True,
            }
            verification_partial = pre_stats.truncated or post_stats.truncated
            metadata["read_only_verification_coverage"] = (
                "working_dir_subtree (partial)" if verification_partial else "working_dir_subtree"
            )
            metadata["read_only_verification_stats"] = {
                "pre_entries": pre_stats.entry_count,
                "post_entries": post_stats.entry_count,
                "pre_elapsed_seconds": round(pre_stats.elapsed_seconds, 2),
                "post_elapsed_seconds": round(post_stats.elapsed_seconds, 2),
                "truncated": verification_partial,
            }
            by_model, by_bookkeeping = classify_changes(diff, agent.fs_violation_ignore_patterns)
            metadata["read_only_violations"] = {
                "by_model": by_model.to_dict(),
                "by_cli_bookkeeping": by_bookkeeping.to_dict(),
            }
            if by_model.has_changes:
                logger.warning(
                    "Read-only violation detected for CLI '%s': %s",
                    client_config.name,
                    by_model.to_dict(),
                )

        content, metadata = self._apply_output_limit(
            client_config,
            result.parsed.content,
            metadata,
        )

        model_info = {
            "provider": client_config.name,
            "model_name": result.parsed.metadata.get("model_used"),
        }

        if continuation_id:
            try:
                self._record_assistant_turn(continuation_id, content, request, model_info)
            except Exception:
                logger.debug("Failed to record assistant turn for continuation %s", continuation_id, exc_info=True)

        continuation_offer = self._create_continuation_offer(request, model_info) if self._offer_continuation else None
        self._store_working_dir(continuation_id, continuation_offer, derivation)
        if continuation_offer:
            tool_output = self._create_continuation_offer_response(
                content,
                continuation_offer,
                request,
                model_info,
            )
            tool_output.metadata = self._merge_metadata(tool_output.metadata, metadata)
        else:
            tool_output = ToolOutput(
                status="success",
                content=content,
                content_type="text",
                metadata=metadata,
            )

        return [TextContent(type="text", text=tool_output.model_dump_json())]

    async def prepare_prompt(self, request) -> str:
        client_config = self._resolve_client(getattr(request, "cli_name", None))
        role_config = client_config.get_role(request.role)
        system_prompt_text = role_config.prompt_path.read_text(encoding="utf-8")
        include_system_prompt = not self._use_external_system_prompt(client_config)
        return await self._prepare_prompt_for_role(
            request,
            role_config,
            client=client_config,
            system_prompt=system_prompt_text,
            include_system_prompt=include_system_prompt,
        )

    async def _prepare_prompt_for_role(
        self,
        request: CLinkRequest,
        role: ResolvedCLIRole,
        *,
        client: ResolvedCLIClient,
        system_prompt: str,
        include_system_prompt: bool,
    ) -> str:
        """Load the role prompt and assemble the final user message."""
        self._active_system_prompt = system_prompt
        try:
            user_content = self.handle_prompt_file_with_fallback(request).strip()
            guidance = self._agent_capabilities_guidance(client)
            file_section = self._format_file_references(self.get_request_files(request))

            sections: list[str] = []
            active_prompt = self.get_system_prompt().strip()
            if include_system_prompt and active_prompt:
                sections.append(active_prompt)

            # Read-only enforcement: prompt-level instruction
            if getattr(request, "read_only", False):
                # Stated behaviorally rather than by tool name. Enumerated names go
                # stale — the five previously listed here match no current target,
                # including Gemini — and naming a handful implicitly narrows a
                # prohibition meant to cover every write path, including shell
                # redirection and tools that did not exist when this was written.
                sections.append(
                    "=== READ-ONLY MODE ===\n"
                    "CRITICAL CONSTRAINT: You are operating in READ-ONLY mode. "
                    "You MUST NOT create, modify, delete, or rename any file. "
                    "Do not use any tool that writes to the filesystem, whatever it is called, "
                    "and do not achieve the same effect by other means such as shell commands "
                    "or output redirection. "
                    "Only read files and provide analysis. Any file modification is a violation."
                )

            if self._private_prompt_section:
                sections.append(self._private_prompt_section)

            sections.append(guidance)
            sections.append("=== USER REQUEST ===\n" + user_content)
            if file_section:
                sections.append("=== FILE REFERENCES ===\n" + file_section)
            sections.append("Provide your response below using your own CLI tools as needed:")
            return "\n\n".join(sections)
        finally:
            self._active_system_prompt = ""

    def _use_external_system_prompt(self, client: ResolvedCLIClient) -> bool:
        runner_name = (client.runner or client.name).lower()
        return runner_name == "claude"

    def _build_success_metadata(
        self,
        client: ResolvedCLIClient,
        role: ResolvedCLIRole,
        result: AgentOutput,
        *,
        requested_model: str | None = None,
    ) -> dict[str, Any]:
        """Capture execution metadata for successful CLI calls."""
        metadata: dict[str, Any] = {
            "cli_name": client.name,
            "role": role.name,
            "command": result.sanitized_command,
            "duration_seconds": round(result.duration_seconds, 3),
            "parser": result.parser_name,
            "return_code": result.returncode,
        }
        metadata.update(result.parsed.metadata)
        if requested_model:
            metadata["model_requested"] = requested_model

        if result.stderr.strip():
            metadata.setdefault("stderr", result.stderr.strip())
        if result.output_file_content and "raw" not in metadata:
            metadata["raw_output_file"] = result.output_file_content
        return metadata

    def _merge_metadata(self, base: dict[str, Any] | None, extra: dict[str, Any]) -> dict[str, Any]:
        merged = dict(base or {})
        merged.update(extra)
        return merged

    def _apply_output_limit(
        self,
        client: ResolvedCLIClient,
        content: str,
        metadata: dict[str, Any],
    ) -> tuple[str, dict[str, Any]]:
        if len(content) <= MAX_RESPONSE_CHARS:
            return content, metadata

        summary = self._extract_summary(content)
        if summary:
            summary_text = summary
            if len(summary_text) > MAX_RESPONSE_CHARS:
                logger.debug(
                    "Clink summary from %s exceeded %d chars; truncating summary to fit.",
                    client.name,
                    MAX_RESPONSE_CHARS,
                )
                summary_text = summary_text[:MAX_RESPONSE_CHARS]
            summary_metadata = self._prune_metadata(metadata, client, reason="summary")
            summary_metadata.update(
                {
                    "output_summarized": True,
                    "output_original_length": len(content),
                    "output_summary_length": len(summary_text),
                    "output_limit": MAX_RESPONSE_CHARS,
                }
            )
            logger.info(
                "Clink compressed %s output via <SUMMARY>: original=%d chars, summary=%d chars",
                client.name,
                len(content),
                len(summary_text),
            )
            return summary_text, summary_metadata

        truncated_metadata = self._prune_metadata(metadata, client, reason="truncated")
        truncated_metadata.update(
            {
                "output_truncated": True,
                "output_original_length": len(content),
                "output_limit": MAX_RESPONSE_CHARS,
            }
        )

        excerpt_limit = min(4000, MAX_RESPONSE_CHARS // 2)
        excerpt = content[:excerpt_limit]
        truncated_metadata["output_excerpt_length"] = len(excerpt)

        logger.warning(
            "Clink truncated %s output: original=%d chars exceeds limit=%d; excerpt_length=%d",
            client.name,
            len(content),
            MAX_RESPONSE_CHARS,
            len(excerpt),
        )

        message = (
            f"CLI '{client.name}' produced {len(content)} characters, exceeding the configured clink limit "
            f"({MAX_RESPONSE_CHARS} characters). The full output was suppressed to stay within MCP response caps. "
            "Please narrow the request (review fewer files, summarize results) or run the CLI directly for the full log.\n\n"
            f"--- Begin excerpt ({len(excerpt)} of {len(content)} chars) ---\n{excerpt}\n--- End excerpt ---"
        )

        return message, truncated_metadata

    def _extract_summary(self, content: str) -> str | None:
        match = SUMMARY_PATTERN.search(content)
        if not match:
            return None
        summary = match.group(1).strip()
        return summary or None

    def _prune_metadata(
        self,
        metadata: dict[str, Any],
        client: ResolvedCLIClient,
        *,
        reason: str,
    ) -> dict[str, Any]:
        cleaned = dict(metadata)
        events = cleaned.pop("events", None)
        if events is not None:
            cleaned[f"events_removed_for_{reason}"] = True
            logger.debug(
                "Clink dropped %s events metadata for %s response (%s)",
                client.name,
                reason,
                type(events).__name__,
            )
        return cleaned

    #: Seconds between MCP progress heartbeats while a CLI runs. Class-level so
    #: tests can shrink it.
    _PROGRESS_HEARTBEAT_INTERVAL_SECONDS = PROGRESS_INTERVAL_SECONDS

    async def _progress_heartbeat(self, cli_name: str) -> None:
        """Emit MCP progress notifications while the spawned CLI runs.

        ``ServerSession.report_progress`` is a no-op when the caller sent no
        ``progressToken``, so this costs nothing for hosts that don't ask.
        Hosts that reset their tool timeout on progress keep long CLI runs
        alive; the rest at least surface liveness to the user. A heartbeat
        failure must never break the CLI call itself.
        """
        if not self._progress_heartbeat_enabled:
            return
        started = time.monotonic()
        sequence = 0
        while True:
            await asyncio.sleep(self._PROGRESS_HEARTBEAT_INTERVAL_SECONDS)
            sequence += 1
            elapsed = int(time.monotonic() - started)
            await self._emit_progress(float(sequence), f"clink: {cli_name} still running ({elapsed}s elapsed)")

    async def _emit_progress(self, progress: float, message: str) -> None:
        """Send one MCP progress notification; a failure never breaks the call."""
        if not self._progress_heartbeat_enabled:
            return
        await report_progress(get_current_request_context(), progress, message)

    def _snapshot_budget_seconds(self) -> float:
        """Wall-clock budget per read-only verification snapshot."""
        raw = (get_env("CLINK_SNAPSHOT_BUDGET_SECONDS") or "").strip()
        if raw:
            try:
                value = float(raw)
            except ValueError:
                logger.warning("Ignoring invalid CLINK_SNAPSHOT_BUDGET_SECONDS=%r (not a number)", raw)
            else:
                if value > 0:
                    return value
                logger.warning("Ignoring invalid CLINK_SNAPSHOT_BUDGET_SECONDS=%r (must be positive)", raw)
        return _DEFAULT_SNAPSHOT_BUDGET_SECONDS

    def _build_error_metadata(
        self,
        client: ResolvedCLIClient,
        exc: CLIAgentError,
        *,
        provenance: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Assemble metadata for failed CLI calls.

        Read-only verification (``read_only_enforced``, ``read_only_sandbox_flags``,
        ``read_only_violations``) is intentionally NOT included in error metadata
        because verification only runs after a successful ``agent.run()``. If a
        future change needs to surface partial verification on error paths,
        wire it explicitly here rather than relying on shape compatibility.
        """
        metadata: dict[str, Any] = {
            "cli_name": client.name,
            "return_code": exc.returncode,
        }
        if exc.stdout:
            metadata["stdout"] = exc.stdout.strip()
        if exc.stderr:
            metadata["stderr"] = exc.stderr.strip()
        if provenance:
            # A failing call still says where (and why there) the CLI ran.
            metadata.update(provenance)
        return metadata

    async def _derive_working_dir(
        self,
        request: CLinkRequest,
        client: ResolvedCLIClient | None,
        passed_files: list[str],
        continuation_id: str | None,
        mcp_roots: Any = None,
    ) -> Derivation:
        """Choose the one directory this call runs in (see ``clink/workdir.py`` for the precedence chain).

        Gathers the inputs, runs the filesystem work off the event loop under a deadline, logs the derivation's
        warnings, and turns a refusal into a ``ToolExecutionError`` that carries ``error_code``, ``candidates``,
        ``tried`` and ``warnings`` in its ``ToolOutput`` metadata. ``mcp_roots`` is the handler's private
        ``{"uris": [...], "warnings": [...]}`` (None when no roots were requested); an explicit ``working_dir``
        ignores it, so such a call is neither fenced by roots nor warned about them.
        """
        explicit = (request.working_dir or "").strip() or None
        roots, roots_warnings = (None, []) if explicit else self._roots_from_private_argument(mcp_roots)

        continuation_dir: str | None = None
        continuation_source: str | None = None
        if continuation_id:
            try:
                from utils import conversation_store

                thread = conversation_store.get_thread(continuation_id)
                if thread is not None:
                    continuation_dir = thread.working_dir
                    continuation_source = thread.working_dir_source
            except Exception:
                logger.debug("Failed to load stored working_dir for continuation %s", continuation_id, exc_info=True)

        try:
            server_cwd: str | None = os.getcwd()
        except OSError:  # the launch directory was deleted under the server
            server_cwd = None

        derive = functools.partial(
            derive_working_dir,
            explicit=explicit,
            roots=roots,
            file_paths=passed_files,
            continuation_dir=continuation_dir,
            continuation_source=continuation_source,
            manifest_dir=client.working_dir if client else None,
            env_default=(get_env("CLINK_DEFAULT_WORKING_DIR") or "").strip() or None,
            server_cwd=server_cwd,
            server_cwd_substituted=cwd_substitution() is not None,
            fallback_policy=get_env("CLINK_WORKING_DIR_FALLBACK"),
            deadline=time.monotonic() + _WORKDIR_DEADLINE_SECONDS,
            extra_warnings=roots_warnings,
        )
        try:
            derivation = await asyncio.wait_for(asyncio.to_thread(derive), timeout=_WORKDIR_WAIT_SECONDS)
        except asyncio.TimeoutError:
            # Backstop for a probe blocked in the kernel; the abandoned thread finishes on its own.
            error = WorkingDirError(
                "underivable",
                "The project-root search timed out before a working directory could be derived. "
                "Pass working_dir (an absolute path to the project root).",
                warnings=roots_warnings,
            )
            self._raise_working_dir_error(error)
        except WorkingDirError as error:
            self._raise_working_dir_error(error)

        for warning in derivation.warnings:
            logger.warning("clink working_dir (%s): %s", derivation.source, warning)
        return derivation

    @staticmethod
    def _roots_from_private_argument(raw: Any) -> tuple[list[str] | None, list[str]]:
        """Turn the handler's ``_mcp_roots`` into ``(root directory paths or None, warnings)``.

        The handler resolved the host's roots in the foreground and left ``{"uris": [...], "warnings": [...]}``;
        a missing or malformed value means no roots. URIs that cannot be converted (a non-local host, a non-``file``
        scheme, an encoded separator, ...) are skipped with a warning; the handler's own warnings (a timeout, a
        protocol error) come first. Existence and broadness are ``derive_working_dir``'s to judge.
        """
        if not isinstance(raw, dict):
            return None, []
        uris = raw.get("uris")
        handler_warnings = raw.get("warnings")
        paths, conversion_warnings = roots_from_uris(
            list(uris) if isinstance(uris, (list, tuple)) else [], windows=(os.name == "nt")
        )
        warnings = [w for w in handler_warnings if isinstance(w, str)] if isinstance(handler_warnings, list) else []
        return paths or None, warnings + conversion_warnings

    def _raise_working_dir_error(self, error: WorkingDirError) -> NoReturn:
        for warning in error.warnings:
            logger.warning("clink working_dir (%s): %s", error.code, warning)
        self._raise_tool_error(
            error.message,
            metadata={
                "error_code": error.code,
                "candidates": [_json_safe(str(candidate)) for candidate in error.candidates],
                "tried": [_json_safe(item) for item in error.tried],
                "warnings": [_json_safe(item) for item in error.warnings],
            },
        )

    @staticmethod
    def _provenance_metadata(derivation: Derivation) -> dict[str, Any]:
        """The three fields every response that chose a directory carries."""
        return {
            "working_dir": _json_safe(str(derivation.path)),
            "working_dir_source": derivation.source,
            "working_dir_warnings": [_json_safe(item) for item in derivation.warnings],
        }

    def _store_working_dir(
        self,
        continuation_id: str | None,
        continuation_offer: dict[str, Any] | None,
        derivation: Derivation,
    ) -> None:
        """Remember the resolved directory on the conversation thread so later turns reuse it.

        Skipped when this turn merely reused the stored directory: rewriting it would replace the stored source
        (a stored explicit home directory must stay ``explicit`` to remain reusable). A storage failure never
        fails the call.
        """
        if derivation.source == "continuation":
            return
        thread_id = continuation_id or (continuation_offer or {}).get("continuation_id")
        if not thread_id:
            return
        try:
            from utils import conversation_store

            conversation_store.set_thread_working_dir(str(thread_id), str(derivation.path), derivation.source)
        except Exception:
            logger.debug("Failed to store working_dir on thread %s", thread_id, exc_info=True)

    def _raise_tool_error(self, message: str, metadata: dict[str, Any] | None = None) -> NoReturn:
        error_output = ToolOutput(status="error", content=message, content_type="text", metadata=metadata)
        raise ToolExecutionError(error_output.model_dump_json())

    def _agent_capabilities_guidance(self, client: ResolvedCLIClient) -> str:
        """Build the capabilities guidance for the CLI actually being invoked.

        Interpolates the resolved client's name rather than consulting a lookup
        table, so a newly registered target is named correctly with no change
        here. Deliberately asserts no specific capability: ``ResolvedCLIClient``
        models none, targets differ in what they can do (aider has no web
        search, for instance), and promising a facility the target lacks
        misinforms the model about the tools available to it.
        """
        return (
            f"You are operating through the {client.name} CLI agent. Use whatever tools are "
            "available to you to gather the information you need. Deliver the final answer "
            "yourself without asking the Unison MCP host to perform searches or file reads "
            "on your behalf."
        )

    def _format_file_references(self, files: list[str]) -> str:
        if not files:
            return ""

        references: list[str] = []
        for file_path in files:
            try:
                path = Path(file_path)
                stat = path.stat()
                modified = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat()
                size = stat.st_size
                references.append(f"- {file_path} (last modified {modified}, {size} bytes)")
            except OSError:
                references.append(f"- {file_path} (unavailable)")
        return "\n".join(references)

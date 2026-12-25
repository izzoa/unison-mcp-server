<div align="center">

# Unison - Providers Together

  <em>Unison - Providers Together</em><br />
  <sub><a href="docs/name-change.md">Formerly known as Zen MCP</a></sub>

  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/mockups/hero-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/mockups/hero-light.svg">
    <img alt="Unison hero: GPT debugs a race condition while Gemini Pro validates the fix, both sharing one continuation thread"
         src="docs/assets/mockups/hero-dark.svg" width="820">
  </picture>

👉 **[Watch more examples](#-watch-tools-in-action)**

### Your CLI + Multiple Models = Your AI Dev Team

**Use the 🤖 CLI you love:**  
[Claude Code](https://www.anthropic.com/claude-code) · [Gemini CLI](https://github.com/google-gemini/gemini-cli) · [Codex CLI](https://github.com/openai/codex) · [Qwen Code CLI](https://qwenlm.github.io/qwen-code-docs/) · [Cursor](https://cursor.com) · _and more_

**With multiple models within a single prompt:**  
Gemini · OpenAI · Anthropic · Grok · Azure · Ollama · OpenRouter · DIAL · On-Device Model

</div>

---

## What this fork adds over PAL

Unison forks [BeehiveInnovations/pal-mcp-server](https://github.com/BeehiveInnovations/pal-mcp-server) and preserves every PAL tool, provider, and workflow. On top of that, it changes what's possible:

- 🔗 **CLI-to-CLI orchestration.** The new [`clink`](docs/tools/clink.md) tool spawns **eight** subagents — Claude Code, Codex, Gemini CLI, opencode, Aider, Crush, Amp, and GitHub Copilot CLI — in isolated contexts with role presets, read-only enforcement (native CLI flags + post-call filesystem-snapshot diff), and a cross-cutting recursion guard for MCP-aware CLIs. **PAL has no equivalent.**
- 🌿 **Parallel attempts in separate git worktrees.** [`clink_attempts`](docs/tools/clink_attempts.md) gives one task to two or three CLIs at once and shows their changes side by side, with a patch and an apply command for each. Unison never applies or commits a result. Each attempt is a paid CLI session, and a worktree is not a sandbox.
- 🌐 **75+ providers through one integration.** clink + opencode routes a single call to OpenAI, Anthropic, Google, Ollama, OpenRouter, xAI, Mistral, Groq, DeepSeek, and ~70 more via `provider/model` syntax. No per-provider implementation work.
- 🧠 **About 220 more models, without setup.** Besides the reviewed catalogs, Unison offers the chat models that [LiteLLM](https://github.com/BerriAI/litellm) lists for OpenAI, Gemini, X.AI, OpenRouter and Ollama. New ones arrive with each Unison release, or at each start with [`UNISON_LIVE_MODEL_LIST=true`](docs/configuration.md#model-list). Auto-mode picks the smartest available model using `intelligence_score`, not hardcoded preference lists that go stale.
- ⚡ **Native Anthropic provider.** `ANTHROPIC_API_KEY` activates Claude directly over the Messages API — a curated latest-two-generations catalog (Fable 5.1 / 5, Opus 5.5 / 5 / 4.8, Sonnet 5.5 / 5 / 4.6, Haiku 5.5 / 4.5) with Unison's thinking modes mapped onto adaptive-thinking effort levels (or extended-thinking budgets on the older models that take them). The `opus` / `sonnet` / `haiku` / `claude` aliases resolve natively ahead of OpenRouter. **PAL reaches Claude only through OpenRouter.**
- 🔑 **Your ChatGPT plan instead of an API key (experimental).** `unison-mcp-server auth login chatgpt` signs you in, and the GPT models of your plan become available as `chatgpt/<model>` in every tool that calls a model, with no OpenAI key. A plan request never moves to an API key, and each response says that your ChatGPT account paid. It uses OpenAI's preview of ChatGPT sign-in for open-source tools: OpenAI can change or stop it, and whether its terms cover a local MCP server is not confirmed. Not available in Docker ([guide](docs/subscriptions.md)). **PAL needs an API key for every OpenAI model.**
- ⚠️ **Your Claude plan through your own Claude Code (off until you accept a warning).** This is not an Anthropic-approved integration and can put your Claude account at risk: read the [warning](docs/subscriptions.md#read-this-before-you-turn-it-on) first. After `unison-mcp-server auth enable claude`, `claude-cli/opus`, `claude-cli/sonnet` and `claude-cli/haiku` run in your installed `claude` program, without tools and only while it is signed in with a plan. Unison never handles the login. An `ANTHROPIC_API_KEY` is the route Anthropic prefers. **PAL has no plan-backed Claude models; its clink runs Claude Code as a full agent.**
- 💸 **Batch execution at about half price.** `execution_mode="batch"` on [`chat`](docs/tools/chat.md) and [`consensus`](docs/tools/consensus.md) runs the call through OpenRouter's asynchronous Batch API. It trades latency for cost: a call waits a bounded ~45s, then returns a `batch_handle` you resume later, even after a server restart. Consensus submits one batch per model and joins them under one handle. Limits: OpenRouter only, text only, only models OpenRouter lists as `<slug>:batch` (a family alias such as `opus`, `gemini` or `flash` resolves to the latest batch-listed model of its family, and a full slug batches when OpenRouter lists it, curated or not; `listmodels` shows what each alias resolves to), and no provider-side cancel (cancelling is local and the provider batch is still billed); OpenRouter keeps results 30 days. See the [batch guide](docs/tools/batch.md).
- 👥 **Consensus teams.** Save a group of models and stances once in `~/.unison/consensus_teams.json`, then ask [`consensus`](docs/tools/consensus.md#teams) for it by name. No team is shipped.
- 🛡️ **Production reliability.** Optional **SQLite conversation backend** survives restarts; a **per-provider circuit breaker** fails fast on outages so consensus doesn't hang on a dead provider.
- 🔌 **Pip-installable tool plugins.** Third-party packages add tools via `[project.entry-points."unison.tools"]` — validated, quarantined on failure, never able to crash the server ([guide](docs/plugins.md)). Opt-in **structured observability**: JSON activity logs (`UNISON_JSON_LOGS`) and OpenTelemetry spans/metrics per tool call (`UNISON_OTEL_ENABLED`), credential-redacted end to end.

**Migration is lossless** — every PAL tool, provider, and workflow is preserved. The [full PAL vs Unison comparison](#pal-vs-unison-full-comparison) below breaks down each capability.

---

## 🆕 Now with CLI-to-CLI Bridge

<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/mockups/clink-subagent-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/mockups/clink-subagent-light.svg">
    <img alt="clink subagent: codex spawns a claude codereviewer in an isolated read-only context, audits auth/, returns findings without polluting the codex context window"
         src="docs/assets/mockups/clink-subagent-dark.svg" width="820">
  </picture>
</div>

The new **[`clink`](docs/tools/clink.md)** (CLI + Link) tool connects external AI CLIs directly into your workflow:

- **Connect external CLIs** like [Gemini CLI](https://github.com/google-gemini/gemini-cli), [Codex CLI](https://github.com/openai/codex), [Claude Code](https://www.anthropic.com/claude-code), [opencode](https://opencode.ai), [Aider](https://aider.chat), [Crush](https://github.com/charmbracelet/crush), [Amp](https://ampcode.com), and [GitHub Copilot CLI](https://docs.github.com/copilot/how-tos/copilot-cli) directly into your workflow
- **CLI Subagents** - Launch isolated CLI instances from _within_ your current CLI! Claude Code can spawn Codex subagents, Codex can spawn Gemini CLI subagents, etc. Offload heavy tasks (code reviews, bug hunting) to fresh contexts while your main session's context window remains unpolluted. Each subagent returns only final results.
- **Context Isolation** - Run separate investigations without polluting your primary workspace
- **Role Specialization** - Spawn `planner`, `codereviewer`, or custom role agents with specialized system prompts
- **Per-call Model Selection** - Pick a model at call time via the `model` parameter. Opencode uses `provider/model` (e.g. `anthropic/claude-sonnet-4-5`, `openai/gpt-5`, `ollama/llama3.2`) and unlocks ~75 providers through a single integration. Manifests can declare an optional `supported_models` allowlist to curate available models per CLI
- **Full CLI Capabilities** - Web search, file inspection, MCP tool access, latest documentation lookups
- **Seamless Continuity** - Sub-CLIs participate as first-class members with full conversation context between tools

```bash
# Codex spawns Codex subagent for isolated code review in fresh context
clink with codex codereviewer to audit auth module for security issues
# Subagent reviews in isolation, returns final report without cluttering your context as codex reads each file and walks the directory structure

# Per-call model selection through opencode (anthropic, openai, ollama, openrouter, ...)
clink with opencode using anthropic/claude-sonnet-4-5 to refactor the payment flow

# Consensus from different AI models → Implementation handoff with full context preservation between tools
Use consensus with codex and gemini-pro to decide: dark mode or offline support next
Continue with clink gemini - implement the recommended feature
# Gemini receives full debate context and starts coding immediately
```

👉 **[Learn more about clink](docs/tools/clink.md)**

---

## How to clink

The `clink` tool takes five parameters that matter day-to-day: `cli_name`, `role`, `model`, `read_only`, and `working_dir` (optional — derived from the files you pass or the conversation when omitted). Everything else (file attachments, continuation IDs) works the same as any other Unison tool.

Long runs can't be killed by your MCP host's tool timeout: every `clink` call waits a bounded ~45s, and a CLI that needs longer returns `status: "running"` with a `job_id` — call `clink` again with just that `job_id` to keep waiting (or `cancel: true` to abort), and the full result arrives the moment the CLI finishes. Fast runs are byte-identical to a normal blocking call. See [docs/tools/clink.md](docs/tools/clink.md) for the contract.

### Basic invocation

```bash
# Minimum: just pick a CLI and prompt it
clink with gemini to summarize the auth module

# Pick a role preset (default | planner | codereviewer)
clink with codex codereviewer to audit auth/ for OWASP top 10 issues
clink with claude planner to draft a phased migration off the legacy queue

# Pick a per-call model (especially powerful with opencode)
clink with opencode using anthropic/claude-sonnet-4-5 to refactor payments.py
clink with opencode using openai/gpt-5 to write a property-based test suite

# Read-only mode (analysis without file writes)
clink with claude codereviewer in read-only mode to review PR #482

# working_dir is optional: clink derives it from the files you pass (their git/project root,
# worktrees included), the conversation, or the host's MCP roots, and refuses rather than guesses.
# Pass it to pin the project/worktree root explicitly — important when the MCP server runs
# elsewhere (Claude Desktop launches it from /, which says nothing about your project) or when a
# worktree subagent passes no files; Copilot's file tools are rooted at its cwd
clink with copilot working_dir="/abs/path/to/your/repo" to summarize this codebase
```

### Supported CLIs

| CLI | Strengths | Read-only flag |
|---|---|---|
| `gemini` | Long-context analysis, free tier, web search | `--approval-mode plan` |
| `codex` | OpenAI-hosted reasoning models, web search via tool | `--sandbox read-only` (native) |
| `claude` | Anthropic models with strong agentic behavior | `--permission-mode plan` |
| `opencode` | **75+ providers** behind one CLI (OpenAI, Anthropic, Google, Ollama, OpenRouter, xAI, Mistral, Groq, …) via `provider/model` syntax | _(none — see note)_ |
| `aider` | Largest AI-CLI userbase, git-integrated diff-edit workflow, multi-provider via standard env keys | `--dry-run` (native) |
| `crush` | Charm-built multi-provider TUI / CLI, `provider/model` syntax for routing | _(none — prompt + snapshot)_ |
| `amp` | Sourcegraph-backed, code-search-aware tools, structured JSONL output, image input via `--stream-json-input` | _(none — prompt + snapshot)_ |
| `copilot` | GitHub-backed, available on every Copilot plan; native image/PDF attachments; BYOK support for routing to your own provider | `--available-tools view,grep,glob` (fail-closed) |

> **Note on copilot read-only mode:** Copilot is the only target that restricts the model's *tool schema* rather than gating tool use. `--available-tools` is an allowlist, so a tool added by a future Copilot release is excluded by default instead of silently permitted — measured on CLI 1.0.78, it cuts the schema from 23 tools to exactly 3, including removal of MCP server tools. This is application-level enforcement, not an OS sandbox like Codex's `--sandbox read-only`, and it trades away shell access: `git diff` is unavailable under `read_only=true`, though the native `view`/`grep`/`glob` tools cover most read needs.

> **Note on opencode/crush/amp read-only mode:** these three CLIs have no native flag for read-only-while-still-executing semantics. Read-only enforcement falls back to prompt-level instruction + post-execution filesystem snapshot diff — both CLI-agnostic. CLI bookkeeping that each CLI creates on first-run (`.opencode/...`, `.crush/...`) is classified separately under `read_only_violations.by_cli_bookkeeping` so it doesn't drown out genuine model-write detection. Aider is the exception — its documented `--dry-run` flag provides native read-only enforcement, supplemented by snapshot verification.

> **Recursion guard for MCP-aware CLIs:** Crush and Amp both support user-defined MCP servers. If you wire Unison as an MCP server in their config AND invoke `clink with cli_name="crush"` (or `"amp"`) from a Unison-aware CLI, you'd create a context-window-exploding loop. A cross-cutting guard at `CLinkTool.execute()` reads `UNISON_CLINK_DEPTH` from the environment and refuses invocations beyond `CLINK_MAX_RECURSION_DEPTH` (default 1) with a clear remediation message. Applies to ALL spawned CLIs.

### Where to find valid `model` values

`opencode` is the heavy hitter — one integration unlocks the entire models.dev catalog. To see what your installation can serve:

```bash
opencode models                          # all models from authenticated providers
opencode models | grep ^anthropic/        # filter by provider
opencode models | wc -l                   # count (typically 300+ once you've authed a few providers)
opencode auth list                        # check which providers are authenticated
```

| CLI | How to discover valid models | Format |
|---|---|---|
| `opencode` | `opencode models` (local) · [models.dev](https://models.dev) (catalog) | `provider/model` (e.g. `anthropic/claude-sonnet-4-5`, `openai/gpt-5`, `ollama/llama3.2`) |
| `claude` | `claude --help` · [Claude Code docs](https://docs.claude.com/en/docs/claude-code) | aliases (`sonnet`, `opus`, `haiku`) or full IDs |
| `gemini` | `gemini --help` · [Gemini CLI docs](https://github.com/google-gemini/gemini-cli) | model IDs (e.g. `gemini-3.1-pro-preview`) |
| `codex` | `codex --help` · [Codex CLI docs](https://github.com/openai/codex) | OpenAI model IDs (e.g. `gpt-6.2-sol`) |
| `aider` | `aider --help` · [Aider docs](https://aider.chat/docs) | provider-prefixed names (e.g. `gpt-4o-mini`, `claude-sonnet-4-5`) per Aider's `--model` flag |
| `crush` | `crush models` (local) | `provider/model` (e.g. `anthropic/claude-sonnet-4-5`, `openai/gpt-4o`) — same shape as opencode |
| `amp` | `amp --help` · [Amp owner's manual](https://ampcode.com/manual) | **Named modes only**: `deep`, `large`, `rush`, `smart` (mapped to `--mode`, not arbitrary model strings) |
| `copilot` | `copilot help` · [Copilot CLI reference](https://docs.github.com/copilot/reference/copilot-cli-reference/cli-programmatic-reference) | model IDs (e.g. `gpt-5.3-codex`, `claude-sonnet-4.6`, `claude-haiku-4.5`) via `--model` |

**Validation behavior:** the `model` field is free-text — invalid values come back as a CLI-level error in response metadata, not a schema rejection. Authentication for opencode providers is opencode's own concern (`opencode auth`); Unison doesn't manage credentials. On opencode v2, clink runs opencode on a private server by default (`CLINK_OPENCODE_MODE=standalone`), so provider API keys exported in Unison's environment reach it — and are withheld when `UNISON_CLINK_STRIP_SECRETS` is set; credentials saved with `opencode auth` live in opencode's own database. See [opencode v2](docs/tools/clink.md#opencode-v2).

### Curating models per CLI (optional)

Add a `supported_models` allowlist to any `conf/cli_clients/*.json` manifest. When set, requests are validated against the list before the CLI is invoked — out-of-list values are rejected with a clear error naming the allowed values:

```json
{
  "name": "opencode",
  "command": "opencode run",
  "supported_models": [
    "anthropic/claude-sonnet-4-5",
    "anthropic/claude-opus-4-5",
    "openai/gpt-5"
  ],
  "roles": { "default": { "prompt_path": "systemprompts/clink/default.txt" } }
}
```

When `supported_models` is omitted (the default), any model string is forwarded verbatim.

### When `model` is omitted

Each manifest's `additional_args` carries the CLI's default — claude defaults to `sonnet`, gemini and codex use whatever default their CLI picks. Calls that don't specify `model` produce byte-for-byte identical commands to before this feature shipped, so existing workflows keep working unchanged.

---

## Why Unison MCP?

**Why rely on one AI model when you can orchestrate them all?**

A Model Context Protocol server that supercharges tools like [Claude Code](https://www.anthropic.com/claude-code), [Codex CLI](https://developers.openai.com/codex/cli), and IDE clients such
as [Cursor](https://cursor.com) or the [Claude Dev VS Code extension](https://marketplace.visualstudio.com/items?itemName=Anthropic.claude-vscode). **Unison MCP connects your favorite AI tool
to multiple AI models** for enhanced code analysis, problem-solving, and collaborative development.

### True AI Collaboration with Conversation Continuity

Unison supports **conversation threading** so your CLI can **discuss ideas with multiple AI models, exchange reasoning, get second opinions, and even run collaborative debates between models** to help you reach deeper insights and better solutions.

Your CLI always stays in control but gets perspectives from the best AI for each subtask. Context carries forward seamlessly across tools and models, enabling complex workflows like: code reviews with multiple models → automated planning → implementation → pre-commit validation.

> **You're in control.** Your CLI of choice orchestrates the AI team, but you decide the workflow. Craft powerful prompts that bring in Gemini Pro, GPT, Flash, or local offline models exactly when needed.

<details>
<summary><b>Reasons to Use Unison MCP</b></summary>

A typical workflow with Claude Code as an example:

1. **Multi-Model Orchestration** - Claude coordinates with Gemini Pro, GPT, Grok, and 50+ other models to get the best analysis for each task

2. **Context Revival Magic** - Even after Claude's context resets, continue conversations seamlessly by having other models "remind" Claude of the discussion

3. **Guided Workflows** - Enforces systematic investigation phases that prevent rushed analysis and ensure thorough code examination

4. **Extended Context Windows** - Break Claude's limits by delegating to Gemini (1M tokens) or GPT-6 (922K input tokens) for massive codebases

5. **True Conversation Continuity** - Full context flows across tools and models - Gemini remembers what GPT said 10 steps ago

6. **Model-Specific Strengths** - Extended thinking with Gemini Pro, blazing speed with Flash, strong reasoning with GPT, privacy with local Ollama

7. **Professional Code Reviews** - Multi-pass analysis with severity levels, actionable feedback, and consensus from multiple AI experts

8. **Smart Debugging Assistant** - Systematic root cause analysis with hypothesis tracking and confidence levels

9. **Automatic Model Selection** - Claude intelligently picks the right model for each subtask (or you can specify)

10. **Vision Capabilities** - Analyze screenshots, diagrams, and visual content with vision-enabled models

11. **Local Model Support** - Run Llama, Mistral, or other models locally for complete privacy and zero API costs

12. **Bypass MCP Token Limits** - Automatically works around MCP's 25K limit for large prompts and responses

**The Killer Feature:** When Claude's context resets, just ask to "continue with codex" - the other model's response magically revives Claude's understanding without re-ingesting documents!

#### Example: Multi-Model Code Review Workflow

1. `Perform a codereview using gemini pro and codex and use planner to generate a detailed plan, implement the fixes and do a final precommit check by continuing from the previous codereview`
2. This triggers a [`codereview`](docs/tools/codereview.md) workflow where Claude walks the code, looking for all kinds of issues
3. After multiple passes, collects relevant code and makes note of issues along the way
4. Maintains a `confidence` level between `exploring`, `low`, `medium`, `high` and `certain` to track how confidently it's been able to find and identify issues
5. Generates a detailed list of critical -> low issues
6. Shares the relevant files, findings, etc with **Gemini Pro** to perform a deep dive for a second [`codereview`](docs/tools/codereview.md)
7. Comes back with a response and next does the same with GPT, adding to the prompt if a new discovery comes to light
8. When done, Claude takes in all the feedback and combines a single list of all critical -> low issues, including good patterns in your code. The final list includes new findings or revisions in case Claude misunderstood or missed something crucial and one of the other models pointed this out
9. It then uses the [`planner`](docs/tools/planner.md) workflow to break the work down into simpler steps if a major refactor is required
10. Claude then performs the actual work of fixing highlighted issues
11. When done, Claude returns to Gemini Pro for a [`precommit`](docs/tools/precommit.md) review

All within a single conversation thread! Gemini Pro in step 11 _knows_ what was recommended by GPT in step 7! Taking that context
and review into consideration to aid with its final pre-commit review.

**Think of it as Claude Code _for_ Claude Code.** This MCP isn't magic. It's just **super-glue**.

> **Remember:** Claude stays in full control — but **YOU** call the shots.
> Unison is designed to have Claude engage other models only when needed — and to follow through with meaningful back-and-forth.
> **You're** the one who crafts the powerful prompt that makes Claude bring in Gemini, Flash, GPT — or fly solo.
> You're the guide. The prompter. The puppeteer.
> #### You are the AI - **Actually Intelligent**.
</details>

#### Recommended AI Stack

<details>
<summary>For Claude Code Users</summary>

For best results when using [Claude Code](https://claude.ai/code):  

- **Sonnet 4.6 / Sonnet 5** - All agentic work and orchestration
- **Gemini 4 Carbon** (`pro`) OR **GPT-6.2 Sol** (`codex`) - Deep thinking, additional code reviews, debugging and validations, pre-commit analysis
</details>

<details>
<summary>For Codex Users</summary>

For best results when using [Codex CLI](https://developers.openai.com/codex/cli):  

- **GPT-5.2 Codex Medium** - All agentic work and orchestration
- **Gemini 4 Carbon** (`pro`) OR **GPT-6.2 Sol** (`codex`) - Deep thinking, additional code reviews, debugging and validations, pre-commit analysis
</details>

## PAL vs Unison: full comparison

Unison inherits the entire PAL feature set. Every row below is an addition or hard upgrade — nothing is removed.

| Capability | PAL MCP | Unison MCP |
|---|---|---|
| **CLI-to-CLI orchestration** | — | **`clink`** spawns **8 CLIs** as subagents — Claude, Codex, Gemini, opencode, Aider, Crush, Amp, GitHub Copilot — with role presets (`planner`, `codereviewer`), optional `supported_models` allowlist per CLI, and a cross-cutting recursion guard for MCP-aware targets |
| **Parallel attempts** | — | **[`clink_attempts`](docs/tools/clink_attempts.md)** runs one task on 2-3 CLIs at once, each in its own git worktree, and returns each attempt's changes as a patch you may apply. Never applies, merges or commits; asks before copying or leaving out uncommitted work; not a sandbox; needs `git` |
| **Read-only mode for sub-CLIs** | — | Native CLI flags (`--sandbox read-only`, `--approval-mode plan`, `--permission-mode plan`, `--dry-run`) + prompt instruction + full-tree post-call filesystem-snapshot diff; `read_only_enforced` metadata reflects whether a real sandbox flag was applied; CLI bookkeeping (e.g. `.opencode/`) classified separately so it doesn't drown out genuine model writes |
| **Safe working directory for sub-CLIs** | — | `working_dir` is **optional**: clink derives it — conversation → the project root of the files you pass (VCS root outranks package markers, git worktrees resolve to the worktree) → host MCP roots as a fence (on by default; `CLINK_MCP_ROOTS=legacy` skips the modern-era exchange Claude Code needs, `off` never asks) → manifest → `CLINK_DEFAULT_WORKING_DIR` → a guarded server cwd — and **refuses** (`ambiguous`, `roots_conflict`, `underivable`, …) instead of guessing. A broadness guard rejects `/`, system directories, shared containers and temp roots, and every response reports `working_dir`, `working_dir_source` and `working_dir_warnings` |
| **Provider reach via one integration** | One provider per implementation | **75+ providers** through opencode via `provider/model` syntax (OpenAI, Anthropic, Google, Ollama, OpenRouter, xAI, Mistral, Groq, DeepSeek, …) |
| **Native Anthropic (Claude) provider** | — (Claude reachable only via OpenRouter) | `ANTHROPIC_API_KEY` activates the Messages API directly: latest-two-generations catalog (Fable 5.1/5, Opus 5.5/5/4.8, Sonnet 5.5/5/4.6, Haiku 5.5/4.5), thinking modes mapped onto adaptive-thinking effort or extended-thinking budgets per model, `ANTHROPIC_ALLOWED_MODELS` restrictions, `ANTHROPIC_API_URL` gateway override |
| **ChatGPT plan instead of an API key** _(experimental)_ | — (OpenAI models need an API key) | `auth login chatgpt` makes the models OpenAI lists for your account available as `chatgpt/<model>`. Plan names never reach another provider, `charged_to` names the payer, `CHATGPT_ALLOWED_MODELS` restricts them, and `UNISON_PREFER_SUBSCRIPTIONS` opts ordinary names and auto mode in. Built on an OpenAI preview; not in Docker or batch ([guide](docs/subscriptions.md)) |
| **Claude plan instead of an API key** _(at your own risk)_ | — (clink runs Claude Code as a full agent) | ⚠️ This is not an Anthropic-approved integration and can put your Claude account at risk ([warning](docs/subscriptions.md#read-this-before-you-turn-it-on)). Off until a person accepts that in a terminal with `auth enable claude`; then `claude-cli/<model>` runs in your own Claude Code, without tools. Refuses any login that is not a plan; `CLAUDE_CLI_ALLOWED_MODELS` restricts it; not in Docker or batch |
| **Model catalog** | Static JSON files, manually curated — go stale the day a provider ships a new model | **About 220 more models from [LiteLLM's list](https://github.com/BerriAI/litellm)** ship with Unison for OpenAI, Gemini, X.AI, OpenRouter and Ollama, with curated overrides for tuned metadata |
| **Discovered vs curated** | All models treated equally | `listmodels` distinguishes curated (hand-tuned `intelligence_score`, aliases) from auto-discovered |
| **Auto-mode model selection** | Hardcoded preference lists per provider | Data-driven using `intelligence_score` and capability flags — newly discovered high-scoring models surface automatically |
| **Catalog freshness** | Manual JSON updates only | **Weekly CI workflow** fetches the latest LiteLLM catalog and opens a PR for human review; `UNISON_LIVE_MODEL_LIST=true` downloads it at each start instead |
| **Start-up** | Loads every provider library before it answers the MCP client | Answers first: a provider's library loads with the first request that needs it, and a broken one affects only its own provider |
| **Published model limits** | A model's output cap and temperature range are whatever the curated entry says | Every model, on every path, is checked against what **LiteLLM** publishes (and, under batch only, OpenRouter's listing): the output cap is the smallest valid published figure (LiteLLM's alone on the synchronous and streaming paths), a `temperature` of 0-2 is accepted and clamped to the selected model's rule (LiteLLM publishes no numeric range, so a labelled vendor table is the fallback). Offline, conservative key matching, refreshed weekly with the catalog ([details](docs/tools/batch.md#published-limits-litellm-and-openrouter-on-every-path)) |
| **Conversation persistence** | In-memory only — lost on restart | Optional **SQLite backend** (`STORAGE_BACKEND=sqlite`), zero-config |
| **Batch execution** | — (every call at full price) | **`execution_mode="batch"`** on `chat` and `consensus` submits to OpenRouter's Batch API at ~50% of standard per-token price. Bounded wait (default 45s, max 50s) then a resumable `batch_handle` that survives server restarts (dedicated SQLite store at `.unison/batches.db`, `BATCH_STORE_PATH`, `BATCH_RETENTION_DAYS`, no `STORAGE_BACKEND` needed); consensus runs one batch per model; a model that can't batch is refused rather than silently billed at full price. **Limits:** OpenRouter only, text only, models OpenRouter lists as `:batch` (family aliases like `opus`, `gemini`, `flash` float to the latest batch-listed model; version-pinned aliases and full slugs do not), no provider cancel (local cancel only; the provider batch continues and is billed), results kept 30 days by the provider |
| **Saved consensus teams** | — (list the models in every call) | `team` on `consensus` uses a named group of models and stances from your own `~/.unison/consensus_teams.json` (or `CONSENSUS_TEAMS_CONFIG_PATH`); `listmodels` shows which members can be used. No team is shipped ([guide](docs/tools/consensus.md#teams)) |
| **Provider failure handling** | Wait through the full retry cycle on every call | **Per-provider circuit breaker** — fails fast after N consecutive failures, auto-probes recovery; consensus skips dead providers and synthesizes from the rest |
| **Install reproducibility & SDK currency** | Open version ranges resolved at install time | **Locked installs** — `uv.lock` plus committed pip exports consumed by the setup scripts, CI, and Docker, with a CI drift check (the wheel smoke test deliberately still canaries open ranges); runs on the **mcp 2.x SDK** with wire-level equivalence to the 1.x behavior verified against captured fixtures |

> All core tools, providers, workflows, and conversation continuity features from PAL are fully preserved. See [docs/name-change.md](docs/name-change.md) for migration notes.
>
> **How model routing works:** User-facing aliases (e.g., `"gemini"`, `"pro"`, `"flash"`) are curated in `conf/*.json` and always point to a specific model. When auto-mode selects a model (no alias specified), it uses `intelligence_score` and capability flags dynamically — so newly discovered models with high scores are preferred automatically. The weekly LiteLLM refresh PR flags new models that need alias curation.

## Quick Start (5 minutes)

**Prerequisites:** Python 3.10+, Git, [uv installed](https://docs.astral.sh/uv/getting-started/installation/)

**1. Get API Keys** (choose one or more, or use a plan instead):
- **[OpenRouter](https://openrouter.ai/)** - Access multiple models with one API
- **[Gemini](https://makersuite.google.com/app/apikey)** - Google's latest models
- **[OpenAI](https://platform.openai.com/api-keys)** - GPT-6 and GPT-5.2 series
- **[Azure OpenAI](https://learn.microsoft.com/azure/ai-services/openai/)** - Enterprise deployments of GPT-4o, GPT-4.1, GPT-5 family
- **[Anthropic](https://console.anthropic.com/)** - Claude models (Fable, Opus, Sonnet, Haiku) with native extended thinking
- **[X.AI](https://console.x.ai/)** - Grok models
- **[DIAL](https://dialx.ai/)** - Vendor-agnostic model access
- **[Ollama](https://ollama.ai/)** - Local models (free)
- **[Your ChatGPT plan](docs/subscriptions.md)** (experimental) - GPT models without a key: install first, then sign in (step 3)
- **[Your Claude plan](docs/subscriptions.md#claude-plan)** (at your own risk) - Not approved by Anthropic and can put your account at risk: read the warning first

**2. Install** (choose one):

**Option A: Clone and Automatic Setup** (recommended)
```bash
git clone https://github.com/izzoa/unison-mcp-server.git
cd unison-mcp-server

# Handles everything: setup, config, API keys from system environment. 
# Auto-configures Claude Desktop, Claude Code, Gemini CLI, Codex CLI, Qwen Code CLI,
# VS Code, VS Code Insiders, Cursor, Windsurf, and Trae (same host set on Windows)
# Enable / disable additional settings in .env
./run-server.sh  
```

**On Windows, use `run-server.ps1` instead — WSL is not required.** It is native PowerShell and invokes no bash.

> **Requires PowerShell 7.0+.** The Windows PowerShell 5.1 that ships with Windows 10/11 cannot parse this script. Install it with `winget install --id Microsoft.PowerShell --source winget`, then run `pwsh` rather than `powershell`.

```powershell
git clone https://github.com/izzoa/unison-mcp-server.git
cd unison-mcp-server

# Windows blocks unsigned scripts by default; allow it for this shell only
Set-ExecutionPolicy -ExecutionPolicy Bypass -Scope Process

.\run-server.ps1
```

>
> `Set-ExecutionPolicy -Scope Process` applies to the current shell only and needs no administrator rights, but it **cannot** override a `MachinePolicy` or `UserPolicy` set by Group Policy — those take precedence. On a managed machine, contact your administrator.

**Option B: Instant Setup with [uvx](https://docs.astral.sh/uv/getting-started/installation/)**
```json
// Add to ~/.claude/settings.json or .mcp.json
// Don't forget to add your API keys under env
{
  "mcpServers": {
    "unison": {
      "command": "bash",
      "args": ["-c", "for p in $(which uvx 2>/dev/null) $HOME/.local/bin/uvx /opt/homebrew/bin/uvx /usr/local/bin/uvx uvx; do [ -x \"$p\" ] && exec \"$p\" --from git+https://github.com/izzoa/unison-mcp-server.git unison-mcp-server; done; echo 'uvx not found' >&2; exit 1"],
      "env": {
        "PATH": "/usr/local/bin:/usr/bin:/bin:/opt/homebrew/bin:~/.local/bin",
        "GEMINI_API_KEY": "your-key-here",
        "DISABLED_TOOLS": "analyze,refactor,testgen,secaudit,docgen,tracer",
        "DEFAULT_MODEL": "auto"
      }
    }
  }
}
```

**3. Sign in with your ChatGPT plan** (optional, experimental)

In the cloned folder:

```bash
.unison_venv/bin/python server.py auth login chatgpt
```

On Windows, run `.unison_venv\Scripts\python.exe server.py auth login chatgpt`. With uvx:

```bash
uvx --from git+https://github.com/izzoa/unison-mcp-server.git unison-mcp-server auth login chatgpt
```

Then restart your coding tool and name a plan model, for example `chatgpt/gpt-6-luna`. The [plan guide](docs/subscriptions.md) covers who pays, privacy and signing out, and the Claude plan, whose [warning](docs/subscriptions.md#read-this-before-you-turn-it-on) you need to read first.

**4. Start Using!**
```
"Use unison to analyze this code for security issues with gemini pro"
"Debug this error with codex and then get flash to suggest optimizations"
"Plan the migration strategy with unison, get consensus from multiple models"
"clink with cli_name=\"gemini\" role=\"planner\" to draft a phased rollout plan"
```

👉 **[Complete Setup Guide](docs/getting-started.md)** with detailed installation, configuration for Gemini / Codex / Qwen, and troubleshooting
👉 **[Cursor & VS Code Setup](docs/getting-started.md#ide-clients-cursor--vs-code)** for IDE integration instructions
📺 **[Watch tools in action](#-watch-tools-in-action)** to see real-world examples

## Provider Configuration

Unison activates any provider that has credentials in your `.env`, and your [ChatGPT plan](docs/subscriptions.md) (experimental) while you are signed in. A [Claude plan](docs/subscriptions.md#claude-plan) is used only after you accept a warning about the risk to your account. See `.env.example` for deeper customization.

**Circuit Breaker** — Each provider has a built-in circuit breaker that detects sustained provider-side failures (outages, timeouts, connection errors, 5xx, and 408/429 rate-limit or quota responses) and fails fast instead of waiting through the full retry cycle. When a provider fails `CIRCUIT_FAILURE_THRESHOLD` consecutive times (default 5), its circuit opens and requests return immediately for `CIRCUIT_RESET_TIMEOUT_SECONDS` (default 60s) before probing recovery. Request-level 4xx errors such as 400, 401, 403, 404 and 422 (bad request, revoked or invalid key, unknown model) are treated as caller faults and do not count toward the threshold. The consensus tool automatically skips unavailable providers and synthesizes from the rest. See `.env.example` for configuration options.

## Core Tools

> **Note:** Each tool comes with its own multi-step workflow, parameters, and descriptions that consume valuable context window space even when not in use. To optimize performance, some tools are disabled by default. See [Tool Configuration](#tool-configuration) below to enable them.

**Collaboration & Planning** *(Enabled by default)*
- **[`clink`](docs/tools/clink.md)** - Bridge requests to external AI CLIs (Gemini planner, codereviewer, etc.). Supports `read_only` mode for safe analysis without file modifications
- **[`clink_attempts`](docs/tools/clink_attempts.md)** - One task for two or three CLIs, each in its own git worktree; compare their changes and apply the one you want yourself
- **[`chat`](docs/tools/chat.md)** - Brainstorm ideas, get second opinions, validate approaches. With capable models (GPT-6.2 Sol, Gemini 4 Carbon), generates complete code / implementation
- **[`thinkdeep`](docs/tools/thinkdeep.md)** - Extended reasoning, edge case analysis, alternative perspectives
- **[`planner`](docs/tools/planner.md)** - Break down complex projects into structured, actionable plans
- **[`consensus`](docs/tools/consensus.md)** - Get expert opinions from multiple AI models with stance steering

**Code Analysis & Quality**
- **[`debug`](docs/tools/debug.md)** - Systematic investigation and root cause analysis
- **[`precommit`](docs/tools/precommit.md)** - Validate changes before committing, prevent regressions
- **[`codereview`](docs/tools/codereview.md)** - Professional reviews with severity levels and actionable feedback
- **[`analyze`](docs/tools/analyze.md)** *(disabled by default - [enable](#tool-configuration))* - Understand architecture, patterns, dependencies across entire codebases

**Development Tools** *(Disabled by default - [enable](#tool-configuration))*
- **[`refactor`](docs/tools/refactor.md)** - Intelligent code refactoring with decomposition focus
- **[`testgen`](docs/tools/testgen.md)** - Comprehensive test generation with edge cases
- **[`secaudit`](docs/tools/secaudit.md)** - Security audits with OWASP Top 10 analysis
- **[`docgen`](docs/tools/docgen.md)** - Generate documentation with complexity analysis

**Utilities**
- **[`apilookup`](docs/tools/apilookup.md)** - Forces current-year API/SDK documentation lookups by instructing the AI to research in a separate sub-task (saves tokens within the current context window), prevents outdated training data responses
- **[`challenge`](docs/tools/challenge.md)** - Prevent "You're absolutely right!" responses with critical analysis
- **[`tracer`](docs/tools/tracer.md)** *(disabled by default - [enable](#tool-configuration))* - Step-by-step code tracing workflow (call flow / dependency mapping)

<details>
<summary><b id="tool-configuration">👉 Tool Configuration</b></summary>

### Default Configuration

To optimize context window usage, only essential tools are enabled by default:

**Enabled by default:**
- `clink`, `clink_attempts` (needs `git`), `chat`, `thinkdeep`, `planner`, `consensus` - Core collaboration tools
- `codereview`, `precommit`, `debug` - Essential code quality tools
- `apilookup` - Rapid API/SDK information lookup
- `challenge` - Critical thinking utility

**Disabled by default:**
- `analyze`, `refactor`, `testgen`, `secaudit`, `docgen`, `tracer`

### Enabling Additional Tools

To enable additional tools, remove them from the `DISABLED_TOOLS` list:

**Option 1: Edit your .env file**
```bash
# Default configuration (from .env.example)
DISABLED_TOOLS=analyze,refactor,testgen,secaudit,docgen,tracer

# To enable specific tools, remove them from the list
# Example: Enable analyze tool
DISABLED_TOOLS=refactor,testgen,secaudit,docgen,tracer

# To enable ALL tools
DISABLED_TOOLS=
```

**Option 2: Configure in MCP settings**
```json
// In ~/.claude/settings.json or .mcp.json
{
  "mcpServers": {
    "unison": {
      "env": {
        // Tool configuration
        "DISABLED_TOOLS": "refactor,testgen,secaudit,docgen,tracer",
        "DEFAULT_MODEL": "pro",
        "DEFAULT_THINKING_MODE_THINKDEEP": "high",
        
        // API configuration
        "GEMINI_API_KEY": "your-gemini-key",
        "OPENAI_API_KEY": "your-openai-key",
        "OPENROUTER_API_KEY": "your-openrouter-key",
        
        // Logging and performance
        "LOG_LEVEL": "INFO",
        "CONVERSATION_TIMEOUT_HOURS": "6",
        "MAX_CONVERSATION_TURNS": "50"
      }
    }
  }
}
```

**Option 3: Enable all tools**
```json
// Remove or empty the DISABLED_TOOLS to enable everything
{
  "mcpServers": {
    "unison": {
      "env": {
        "DISABLED_TOOLS": ""
      }
    }
  }
}
```

**Note:**
- Essential tools (`version`, `listmodels`) cannot be disabled
- After changing tool configuration, restart your Claude session for changes to take effect
- Each tool adds to context window usage, so only enable what you need

</details>

## 📺 Watch Tools In Action

<details>
<summary><b>Chat Tool</b> - Collaborative decision making and multi-turn conversations</summary>

<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/mockups/gallery-chat-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/mockups/gallery-chat-light.svg">
    <img alt="chat: Gemini Pro recommends Redis over Memcached for session storage, then GPT picks up the same thread to discuss cluster-mode tradeoffs without re-explanation"
         src="docs/assets/mockups/gallery-chat-dark.svg" width="820">
  </picture>
</div>

</details>

<details>
<summary><b>Consensus Tool</b> - Multi-model debate and decision making</summary>

<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/mockups/gallery-consensus-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/mockups/gallery-consensus-light.svg">
    <img alt="consensus: gpt-5 votes for postgres, gemini-pro against, grok-4 neutral; Unison synthesizes a recommendation to stay on sqlite until p99 write latency exceeds 100ms"
         src="docs/assets/mockups/gallery-consensus-dark.svg" width="820">
  </picture>
</div>

</details>

<details>
<summary><b>PreCommit Tool</b> - Comprehensive change validation</summary>

<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/mockups/gallery-precommit-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/mockups/gallery-precommit-light.svg">
    <img alt="precommit: Gemini Pro scans a staged auth fix, confirms tests cover the lockf path, and blocks the push because session.py:88 still leaks a session token in a log statement"
         src="docs/assets/mockups/gallery-precommit-dark.svg" width="820">
  </picture>
</div>

</details>

<details>
<summary><b>API Lookup Tool</b> - Current vs outdated API documentation</summary>

**Without Unison — stale prompt-caching shape, outdated model ID:**

<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/mockups/gallery-api-lookup-before-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/mockups/gallery-api-lookup-before-light.svg">
    <img alt="without Unison: claude answers from training data, suggests the old cache_control-on-request shape with claude-3-5-sonnet-20240620, both stale"
         src="docs/assets/mockups/gallery-api-lookup-before-dark.svg" width="820">
  </picture>
</div>

**With Unison — apilookup fetches current docs in a sub-process:**

<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/mockups/gallery-api-lookup-after-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/mockups/gallery-api-lookup-after-light.svg">
    <img alt="with Unison: apilookup fetches anthropic.com docs in a sub-process at zero context cost, returns the current cache_control-on-content-block shape with the latest Claude model ID"
         src="docs/assets/mockups/gallery-api-lookup-after-dark.svg" width="820">
  </picture>
</div>

</details>

<details>
<summary><b>Challenge Tool</b> - Critical thinking vs reflexive agreement</summary>

**Without Unison — reflexive agreement:**

<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/mockups/gallery-challenge-before-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/mockups/gallery-challenge-before-light.svg">
    <img alt="without Unison: claude agrees the user_id index can be dropped without verifying the premise, even confidently estimating an INSERT speedup"
         src="docs/assets/mockups/gallery-challenge-before-dark.svg" width="820">
  </picture>
</div>

**With Unison — pushback with concrete checks:**

<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/mockups/gallery-challenge-after-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/mockups/gallery-challenge-after-light.svg">
    <img alt="with Unison: challenge tool pushes back, asks for pg_stat_user_indexes scans, foreign-key dependencies, and ORDER BY patterns before dropping the index"
         src="docs/assets/mockups/gallery-challenge-after-dark.svg" width="820">
  </picture>
</div>

</details>

## Key Features

**AI Orchestration**
- **Auto model selection** - Claude picks the right AI for each task
- **Multi-model workflows** - Chain different models in single conversations
- **[Consensus teams](docs/tools/consensus.md#teams)** - Name a group of models in `~/.unison/consensus_teams.json` and ask for it by name; no team is shipped
- **Conversation continuity** - Context preserved across tools and models
- **[Context revival](docs/context-revival.md)** - Continue conversations even after context resets
- **[Parallel attempts](docs/tools/clink_attempts.md)** - Two or three CLIs work on the same task in separate git worktrees; you compare and decide
- **[Safe sub-CLI working directory](docs/tools/clink.md#working-directory)** - clink derives where a spawned CLI runs from your files, conversation and host roots, refuses broad or ambiguous directories, and reports how it decided

**Model Support**
- **Multiple providers** - Gemini, OpenAI, Anthropic, Azure, X.AI, OpenRouter, DIAL, Ollama
- **[ChatGPT plan sign-in](docs/subscriptions.md)** (experimental) - Use the GPT models of your own ChatGPT plan without an API key
- **[Claude plan through your own Claude Code](docs/subscriptions.md#claude-plan)** (at your own risk) - Not an Anthropic-approved integration; off until you accept the warning
- **Latest models** - Claude Fable 5.1 / Opus 5.5, GPT-6.2 Sol, Gemini 4 Carbon, Grok 4.7, local Llama
- **[Automatic model discovery](docs/configuration.md#model-list)** - Models from [LiteLLM's list](https://github.com/BerriAI/litellm) ship with each release; `UNISON_LIVE_MODEL_LIST=true` gets the current list at each start
- **[Thinking modes](docs/advanced-usage.md#thinking-modes)** - Control reasoning depth vs cost
- **[Batch execution](docs/tools/batch.md)** - `execution_mode="batch"` on `chat` and `consensus` for about half-price runs through OpenRouter's Batch API (text only, models OpenRouter lists as `:batch` with family aliases resolving to the latest, resumable by `batch_handle`; cancel is local only and the provider batch is still billed)
- **Vision support** - Analyze images, diagrams, screenshots

**Developer Experience**
- **Guided workflows** - Systematic investigation prevents rushed analysis
- **Smart file handling** - Auto-expand directories, manage token limits
- **Web search hints** - `chat` can ask the calling agent to run web searches for current documentation; `apilookup` orchestrates documentation lookups
- **[Large prompt support](docs/advanced-usage.md#working-with-large-prompts)** - Bypass MCP's 25K token limit

## Example Workflows

**Multi-model Code Review:**
```
"Perform a codereview using gemini pro and codex, then use planner to create a fix strategy"
```
→ Claude reviews code systematically → Consults Gemini Pro → Gets GPT's perspective → Creates unified action plan

**Collaborative Debugging:**
```
"Debug this race condition with max thinking mode, then validate the fix with precommit"
```
→ Deep investigation → Expert analysis → Solution implementation → Pre-commit validation

**Architecture Planning:**
```
"Plan our microservices migration, get consensus from pro and codex on the approach"
```
→ Structured planning → Multiple expert opinions → Consensus building → Implementation roadmap

👉 **[Advanced Usage Guide](docs/advanced-usage.md)** for complex workflows, model configuration, and power-user features

## Quick Links

**📖 Documentation**
- [Docs Overview](docs/index.md) - High-level map of major guides
- [Getting Started](docs/getting-started.md) - Complete setup guide
- [Tools Reference](docs/tools/) - All tools with examples
- [Advanced Usage](docs/advanced-usage.md) - Power user features
- [Configuration](docs/configuration.md) - Environment variables, restrictions
- [Use Your ChatGPT or Claude Plan](docs/subscriptions.md) - Instead of an API key (ChatGPT is experimental, Claude is at your own risk)
- [Adding Providers](docs/adding_providers.md) - Provider-specific setup (OpenAI, Azure, custom gateways)
- [Model Ranking Guide](docs/model_ranking.md) - How intelligence scores drive auto-mode suggestions

**🔧 Setup & Support**
- [WSL Setup](docs/wsl-setup.md) - Optional for Windows; `run-server.ps1` is native and needs no WSL
- [Troubleshooting](docs/troubleshooting.md) - Common issues
- [Contributing](docs/contributions.md) - Code standards, PR process

## License

AGPL-3.0 License - see [LICENSE](LICENSE) file for details.

## Acknowledgments

This project is based on [BeehiveInnovations/pal-mcp-server](https://github.com/BeehiveInnovations/pal-mcp-server). Full credit to the original authors for the foundation this work builds upon.

Built with the power of **Multi-Model AI** collaboration 🤝
- **A**ctual **I**ntelligence by real Humans
- [MCP (Model Context Protocol)](https://modelcontextprotocol.com)
- [Codex CLI](https://developers.openai.com/codex/cli)
- [Claude Code](https://claude.ai/code)
- [Gemini](https://ai.google.dev/)
- [OpenAI](https://openai.com/)
- [Azure OpenAI](https://learn.microsoft.com/azure/ai-services/openai/)

### Star History

[![Star History Chart](https://api.star-history.com/svg?repos=izzoa/unison-mcp-server&type=Date)](https://www.star-history.com/#izzoa/unison-mcp-server&Date)

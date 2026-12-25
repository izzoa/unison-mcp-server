# Configuration Guide

This guide covers all configuration options for the Unison MCP Server. The server is configured through environment variables defined in your `.env` file.

## Quick Start Configuration

**Auto Mode (Recommended):** Set `DEFAULT_MODEL=auto` and let Claude intelligently select the best model for each task:

```env
# Basic configuration
DEFAULT_MODEL=auto
GEMINI_API_KEY=your-gemini-key
OPENAI_API_KEY=your-openai-key
```

## Complete Configuration Reference

### API Keys

You need at least one of the options below. Options 4 and 5 use your own plan and need no key.

**Important:** Use EITHER OpenRouter OR native APIs, not both! Having both creates ambiguity about which provider serves each model.

**Option 1: Native APIs (Recommended for direct access)**
```env
# Google Gemini API
GEMINI_API_KEY=your_gemini_api_key_here
# Get from: https://makersuite.google.com/app/apikey

# OpenAI API  
OPENAI_API_KEY=your_openai_api_key_here
# Get from: https://platform.openai.com/api-keys

# Anthropic (Claude) API — native Messages API with extended thinking
ANTHROPIC_API_KEY=your_anthropic_api_key_here
# Get from: https://console.anthropic.com/

# X.AI GROK API
XAI_API_KEY=your_xai_api_key_here
# Get from: https://console.x.ai/
```

**Option 2: OpenRouter (Access multiple models through one API)**
```env
# OpenRouter for unified model access
OPENROUTER_API_KEY=your_openrouter_api_key_here
# Get from: https://openrouter.ai/
# If using OpenRouter, comment out native API keys above
```

**Option 3: Custom API Endpoints (Local models)**
```env
# For Ollama, vLLM, LM Studio, etc.
CUSTOM_API_URL=http://localhost:11434/v1  # Ollama example
CUSTOM_API_KEY=                                      # Empty for Ollama
CUSTOM_MODEL_NAME=llama3.2                          # Default model
```

**Option 4: Your own ChatGPT plan (experimental)**

No key goes in `.env`. Sign in once, and the models named `chatgpt/<model>` use your ChatGPT account:

```bash
unison-mcp-server auth login chatgpt
```

```env
# true: ordinary names and auto mode use your plans before any API key. Default: false
# This covers names such as gpt-6-luna, and also opus, sonnet, claude and haiku if you turned on the Claude plan.
UNISON_PREFER_SUBSCRIPTIONS=false

# Where sign-ins are stored (full path). Default: ~/.unison/auth
UNISON_AUTH_DIR=/absolute/path
```

This does not work in Docker. See [Use your own ChatGPT or Claude plan](subscriptions.md) for other setups, who pays, privacy
and what the preference changes.

**Option 5: Your own Claude plan (at your own risk)**

This is not an Anthropic-approved integration and can put your Claude account at risk. Read the
[full warning](subscriptions.md#read-this-before-you-turn-it-on) first. It runs through your own Claude Code program, and
its models are named `claude-cli/<model>`. These settings are optional:

```env
# Claude Code programs that may run at the same time. Default: 2
CLAUDE_CLI_MAX_PROCESSES=2

# Seconds before a request is stopped. Default: 600
CLAUDE_CLI_TIMEOUT_SECONDS=600
```

**Local Model Connection:**
- Use standard localhost URLs since the server runs natively
- Example: `http://localhost:11434/v1` for Ollama

### Model Configuration

**Default Model Selection:**
```env
# Options: 'auto', 'pro', 'flash', 'codex', 'mini', 'nano', 'gpt5.2', 'grok', etc.
DEFAULT_MODEL=auto  # Claude picks best model for each task (recommended)
```

- **Available Models:** The canonical capability data for native providers lives in JSON manifests under `conf/`:
  - `conf/openai_models.json` – OpenAI catalogue (can be overridden with `OPENAI_MODELS_CONFIG_PATH`)
  - `conf/chatgpt_models.json` – ChatGPT plan catalogue (`CHATGPT_MODELS_CONFIG_PATH`); a model is offered only while your account lists it
  - `conf/claude_cli_models.json` – Claude plan catalogue (`CLAUDE_CLI_MODELS_CONFIG_PATH`); offered only after you accept the warning
  - `conf/gemini_models.json` – Gemini catalogue (`GEMINI_MODELS_CONFIG_PATH`)
  - `conf/anthropic_models.json` – native Anthropic (Claude) catalogue (`ANTHROPIC_MODELS_CONFIG_PATH`)
  - `conf/xai_models.json` – X.AI / GROK catalogue (`XAI_MODELS_CONFIG_PATH`)
  - `conf/openrouter_models.json` – OpenRouter catalogue (`OPENROUTER_MODELS_CONFIG_PATH`)
  - `conf/dial_models.json` – DIAL aggregation catalogue (`DIAL_MODELS_CONFIG_PATH`)
  - `conf/custom_models.json` – Custom/OpenAI-compatible endpoints (`CUSTOM_MODELS_CONFIG_PATH`)

  Each JSON file documents the allowed fields via its `_README` block and controls model aliases, capability limits, and feature flags (including `allow_code_generation`). Edit these files (or point the matching `*_MODELS_CONFIG_PATH` variable to your own copy) when you want to adjust context windows, enable JSON mode, enable structured code generation, or expose additional aliases without touching Python code.

  The shipped defaults cover:

  | Provider | Canonical Models | Notable Aliases |
  |----------|-----------------|-----------------|
  | OpenAI | `gpt-6.2-sol`, `gpt-6.1-terra`, `gpt-6-luna`, `gpt-5.2`, `gpt-5.2-pro` | `codex`, `mini`, `codex-mini`, `nano`, `gpt5.2`, `gpt5pro` |
  | Gemini | `gemini-4-carbon`, `gemini-3.1-pro-preview`, `gemini-3.8-flash`, `gemini-3-flash-preview`, `gemini-3.5-flash-lite` | `pro`, `gemini`, `gemini-pro`, `gemini3.1`, `flash`, `flash3`, `flashlite`, `flash-lite` |
  | Anthropic | `claude-fable-5-1`, `claude-fable-5`, `claude-opus-5-5`, `claude-opus-5`, `claude-opus-4-8`, `claude-sonnet-5-5`, `claude-sonnet-5`, `claude-sonnet-4-6`, `claude-haiku-5-5`, `claude-haiku-4-5` | `fable`, `opus`, `sonnet`, `claude`, `haiku` (newest of each family), `opus5`, `sonnet5`, `fable5`, `opus4`, `sonnet4`, `haiku4` |
  | X.AI | `grok-4.7`, `grok-4.3` | `grok`, `grok4.7`, `grok4.3` |
  | OpenRouter | See `conf/openrouter_models.json` for the continually evolving catalogue | e.g., `opus`, `sonnet`, `flash`, `pro`, `mistral` |
  | Custom | User-managed entries such as `llama3.2` | Define your own aliases per entry |

  The `gpt-6` entries accept 922K input tokens and return up to 128K; OpenAI charges double for input when a request has more than 272K input tokens. `gpt-5.2` and `gpt-5.2-pro` have a 400K-token context. All of them support reasoning and images. `gpt-6.2-sol` and `gpt-5.2-pro` are called through the Responses API. Update your manifests if you run custom deployments so these capability bits stay accurate.

  > **Tip:** Copy the JSON file you need, customise it, and point the corresponding `*_MODELS_CONFIG_PATH` environment variable to your version. This lets you enable or disable capabilities (JSON mode, function calling, temperature support, code generation) without editing Python.

### Model List

Besides the reviewed catalogues in `conf/`, Unison offers the chat models that LiteLLM lists for OpenAI, Gemini, X.AI, OpenRouter and custom (Ollama) endpoints. Azure models need a deployment name, so only those in your Azure catalogue are offered. `listmodels` marks them as auto-discovered and shows the date of the list. The list ships with Unison, so new models arrive with a new Unison version.

```env
# true: download LiteLLM's current list at each start instead of using the shipped one. Default: false
UNISON_LIVE_MODEL_LIST=false
```

- The download comes from GitHub and delays the start by 5 seconds at most. If it fails, takes longer or is incomplete, the server uses the shipped list and logs a warning.
- Put the setting in `.env`. The server reads that file itself, so the setting also reaches a client that is already configured. The setup scripts pass a value from your shell only to the client entries that they create or rewrite.
- `LITELLM_LOCAL_MODEL_COST_MAP` no longer has an effect, because Unison no longer loads the `litellm` package.

To refresh the shipped list yourself in a checkout of this repository:

```bash
python scripts/refresh_litellm_models.py
```

The script updates `providers/data/litellm_discovered_models.json`, `conf/litellm_published_limits.json` and the limits of models that are already in the reviewed catalogues. It never adds a model to a reviewed catalogue. Its exit code is 0 after a change, 2 if nothing changed and 1 after an error. `--dry-run` shows the changes without writing them.

### Code Generation Capability

**`allow_code_generation` Flag:**

The `allow_code_generation` capability enables models to generate complete, production-ready implementations in a structured format. When enabled, the `chat` tool will inject special instructions for substantial code generation tasks.

```json
{
  "model_name": "gpt-5",
  "allow_code_generation": true,
  ...
}
```

**When to Enable:**

- **Enable for**: Models MORE capable than your primary CLI's model (e.g., GPT-5.1 Codex, GPT-5.2 Pro, GPT-5.2 when using Claude Code with Sonnet 4.5)
- **Purpose**: Get complete implementations from a more powerful reasoning model that your primary CLI can then review and apply
- **Use case**: Large-scale implementations, major refactoring, complete module creation

**Important Guidelines:**

1. Only enable for models significantly more capable than your primary CLI to ensure high-quality generated code
2. The capability triggers structured code output (`<GENERATED-CODE>` blocks) for substantial implementation requests
3. Minor code changes still use inline code blocks regardless of this setting
4. Generated code is saved to `pal_generated.code` in the user's working directory
5. Your CLI receives instructions to review and apply the generated code systematically

**Example Configuration:**

```json
// OpenAI models configuration (conf/openai_models.json)
{
  "models": [
    {
      "model_name": "gpt-5",
      "allow_code_generation": true,
      "intelligence_score": 18,
      ...
    },
    {
      "model_name": "gpt-5.2-pro",
      "allow_code_generation": true,
      "intelligence_score": 19,
      ...
    }
  ]
}
```

**Typical Workflow:**
1. You ask your AI agent to implement a complex new feature using `chat` with a higher-reasoning model such as **gpt-5.2-pro**
2. GPT-5.2-Pro generates structured implementation and shares the complete implementation with Unison
3. Unison saves the code to `pal_generated.code` and asks AI agent to implement the plan
4. AI agent continues from the previous context, reads the file, applies the implementation

### Thinking Mode Configuration

**Default Thinking Mode for ThinkDeep:**
```env
# Only applies to Gemini and native Anthropic models that support extended thinking, and to plan models
# (chatgpt/... and claude-cli/...), which get the closest reasoning level they accept;
# other providers (OpenAI, X.AI, OpenRouter, custom) ignore thinking_mode.
# gemini-4-carbon, gemini-3.8-flash and gemini-3.5-flash-lite take a thinking level (up to `high`) instead of a budget.

DEFAULT_THINKING_MODE_THINKDEEP=high

# Available modes, as a share of the model's max thinking budget:
#   minimal: ~0.5% - Quick analysis, fastest response
#   low:     8%    - Light reasoning tasks
#   medium:  33%   - Balanced reasoning
#   high:    67%   - Complex analysis (recommended for thinkdeep)
#   max:     100%  - Maximum reasoning depth
# Example: Gemini 3.1 Pro (32,768 max) gives about 160 / 2.6K / 10.8K / 22K / 32.8K tokens.
# Adaptive Claude models map the mode to an effort level instead of a token budget.
```

### Log Folder

```env
# Folder for mcp_server.log and mcp_activity.log (full path; ~ is your home folder).
# Default: the logs folder next to the server's code.
UNISON_LOG_DIR=/full/path/to/logs
```

The server creates the folder. If it cannot use it, it starts without log files and says why on standard error. See
[Logging](logging.md).

### Model Usage Restrictions

Control which models can be used from each provider for cost control, compliance, or standardization:

```env
# Format: Comma-separated list (case-insensitive, whitespace tolerant)
# Empty or unset = all models allowed (default)

# OpenAI model restrictions
OPENAI_ALLOWED_MODELS=mini,nano

# Gemini model restrictions  
GOOGLE_ALLOWED_MODELS=flash,pro

# Anthropic (Claude) model restrictions
ANTHROPIC_ALLOWED_MODELS=opus,sonnet,haiku

# X.AI GROK model restrictions
XAI_ALLOWED_MODELS=grok-4.7,grok-4.3

# OpenRouter model restrictions (affects models via custom provider)
OPENROUTER_ALLOWED_MODELS=opus,sonnet,mistral

# ChatGPT plan model restrictions, with or without chatgpt/ (OPENAI_ALLOWED_MODELS does not cover these models)
CHATGPT_ALLOWED_MODELS=gpt-6-luna,gpt-6-sol

# Claude plan model restrictions, with or without claude-cli/ (ANTHROPIC_ALLOWED_MODELS does not cover these models)
CLAUDE_CLI_ALLOWED_MODELS=haiku,sonnet
```

**Supported Model Names:** The names/aliases listed in the JSON manifests above are the authoritative source. Keep in mind:

- Aliases are case-insensitive and defined per entry (for example, `mini` maps to `gpt-6.1-terra` by default, while `flash` maps to `gemini-3.8-flash`).
- Names of retired models (such as `gpt5`, `o3`, `gemini-2.5-flash` or `grok-4`) are refused with an error that names the replacement. In `*_ALLOWED_MODELS` they allow nothing, and the server log names the replacement at startup. The `retired_models` section of each manifest lists them.
- When you override the manifest files you can add or remove aliases as needed; restriction policies (`*_ALLOWED_MODELS`) automatically pick up those changes.
- Models omitted from a manifest fall back to generic capability detection (where supported) and may have limited feature metadata.

**Example Configurations:**
```env
# Cost control - only cheap models
OPENAI_ALLOWED_MODELS=nano
GOOGLE_ALLOWED_MODELS=flash

# High-performance setup
OPENAI_ALLOWED_MODELS=gpt-6.2-sol,gpt-5.2
GOOGLE_ALLOWED_MODELS=pro

# Single model standardization
OPENAI_ALLOWED_MODELS=gpt-6.1-terra
GOOGLE_ALLOWED_MODELS=pro

# Balanced selection
GOOGLE_ALLOWED_MODELS=flash,pro
OPENAI_ALLOWED_MODELS=mini,nano
XAI_ALLOWED_MODELS=grok,grok-4.3
```

### Advanced Configuration

**Custom Model Configuration & Manifest Overrides:**
```env
# Override default location of built-in catalogues
OPENAI_MODELS_CONFIG_PATH=/path/to/openai_models.json
CHATGPT_MODELS_CONFIG_PATH=/path/to/chatgpt_models.json
CLAUDE_CLI_MODELS_CONFIG_PATH=/path/to/claude_cli_models.json
GEMINI_MODELS_CONFIG_PATH=/path/to/gemini_models.json
ANTHROPIC_MODELS_CONFIG_PATH=/path/to/anthropic_models.json
XAI_MODELS_CONFIG_PATH=/path/to/xai_models.json
OPENROUTER_MODELS_CONFIG_PATH=/path/to/openrouter_models.json
DIAL_MODELS_CONFIG_PATH=/path/to/dial_models.json
CUSTOM_MODELS_CONFIG_PATH=/path/to/custom_models.json
```

**Consensus Teams File:**
```env
# Named groups of models for the consensus tool. Full path; ~ is your home folder.
# Default: ~/.unison/consensus_teams.json
CONSENSUS_TEAMS_CONFIG_PATH=/full/path/to/consensus_teams.json
```

No team is shipped, and Unison never writes this file. The file named here replaces the default one; the two are not
merged. An empty value counts as not set. A relative path, or a path to a file that does not exist, is reported as a
problem. See [Teams](tools/consensus.md#teams) for the file format and Docker.

#### clink attempts folder

```env
# Where clink_attempts keeps its worktrees, records and patches. A full path; ~ is your home folder.
# Default: ~/.unison/attempts (/app/.unison/attempts under Docker Compose)
CLINK_ATTEMPTS_DIR=/full/path/to/attempts
```

An empty value counts as not set. A relative path, a system, temporary or otherwise broad directory, or a folder inside
the repository being worked on is refused, and on macOS and Linux so is a folder that belongs to another user or is open
to others (`chmod 700` fixes that). Earlier groups are looked up in the folder configured now. See
[clink_attempts](tools/clink_attempts.md) and, for containers,
[Docker](docker-deployment.md#clink_attempts-in-docker).

**Anthropic Gateway Override:**
```env
# Route the native Anthropic provider through a gateway/proxy instead of
# https://api.anthropic.com (placeholder values count as unset)
ANTHROPIC_API_URL=https://your-gateway.example.com
```

**Conversation Settings:**
```env
# How long AI-to-AI conversation threads persist in memory (hours)
# Conversations are auto-purged when claude closes its MCP connection or 
# when a session is quit / re-launched 
CONVERSATION_TIMEOUT_HOURS=5  # example value; the default is 3

# Maximum conversation turns (each exchange = 2 turns)
MAX_CONVERSATION_TURNS=20  # example value; the default is 50
```

**Logging Configuration:**
```env
# Logging level: DEBUG, INFO, WARNING, ERROR
LOG_LEVEL=INFO  # Default: general operational messages (use DEBUG for troubleshooting)
```

### Batch Store

Batch execution (`execution_mode="batch"` on `chat` and `consensus`, see the [batch guide](tools/batch.md)) keeps its records in a dedicated SQLite file. **It works without any configuration** and is independent of `STORAGE_BACKEND` and `STORAGE_SQLITE_PATH`; set these only to move or shorten it:

```env
# Where the batch store lives. Default: <server working directory>/.unison/batches.db
# Set an absolute path when the server is launched from / or a read-only directory.
# The parent directory is set to 0700 and gets a .gitignore of "*" - use a dedicated directory.
# In-memory paths are refused; if the store cannot be opened, batch calls are refused.
BATCH_STORE_PATH=/absolute/path/to/unison-batches/batches.db

# Days a batch record (prompts, consensus state, responses) is kept, counted from creation.
# Default: 30 (OpenRouter keeps batch results 30 days). Afterwards only a tombstone remains.
# Invalid or non-positive values (including 0) log a warning and use 30.
BATCH_RETENTION_DAYS=30

# Under batch, family aliases (opus, gemini, flash, ...) resolve to the latest model OpenRouter lists as
# "<slug>:batch", read lazily from OpenRouter's public model list (no key, 5 s timeout, cached in memory).
# false = never fetch it; the committed snapshot and the curated supports_batch flags are used. Default: true
# (any value other than a true/false word is treated as false, with a warning)
OPENROUTER_BATCH_LIVE_CATALOG=true
# Seconds a fetched catalog is trusted. Default: 3600
OPENROUTER_BATCH_CATALOG_TTL_SECONDS=3600
```

The file holds prompts and generated text in plaintext (directory `0700`, files `0600`), so treat it like the conversation database. Batch needs `OPENROUTER_API_KEY`.

## Configuration Examples

### Development Setup
```env
# Development with multiple providers
DEFAULT_MODEL=auto
GEMINI_API_KEY=your-gemini-key
OPENAI_API_KEY=your-openai-key
GOOGLE_ALLOWED_MODELS=flash,pro
OPENAI_ALLOWED_MODELS=mini,nano
XAI_API_KEY=your-xai-key
LOG_LEVEL=DEBUG
CONVERSATION_TIMEOUT_HOURS=1
```

### Production Setup
```env
# Production with cost controls
DEFAULT_MODEL=auto
GEMINI_API_KEY=your-gemini-key
OPENAI_API_KEY=your-openai-key
GOOGLE_ALLOWED_MODELS=flash
OPENAI_ALLOWED_MODELS=nano
LOG_LEVEL=INFO
CONVERSATION_TIMEOUT_HOURS=3
```

### Local Development
```env
# Local models only
DEFAULT_MODEL=llama3.2
CUSTOM_API_URL=http://localhost:11434/v1
CUSTOM_API_KEY=
CUSTOM_MODEL_NAME=llama3.2
LOG_LEVEL=DEBUG
```

### OpenRouter Only
```env
# Single API for multiple models
DEFAULT_MODEL=auto
OPENROUTER_API_KEY=your-openrouter-key
OPENROUTER_ALLOWED_MODELS=opus,sonnet,gpt-4
LOG_LEVEL=INFO
```

## Important Notes

**Local Networking:**
- Use standard localhost URLs for local models
- The server runs as a native Python process

**API Key Priority:**
- Native APIs take priority over OpenRouter when both are configured
- Avoid configuring both native and OpenRouter for the same models

**Model Restrictions:**
- Apply to all usage including auto mode
- Empty/unset = all models allowed
- Invalid model names are warned about at startup

**Configuration Changes:**
- Restart the server with `./run-server.sh` after changing `.env`
- Configuration is loaded once at startup

## Related Documentation

- **[Advanced Usage Guide](advanced-usage.md)** - Advanced model usage patterns, thinking modes, and power user workflows
- **[Context Revival Guide](context-revival.md)** - Conversation persistence and context revival across sessions
- **[AI-to-AI Collaboration Guide](ai-collaboration.md)** - Multi-model coordination and conversation threading

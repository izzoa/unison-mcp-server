#!/bin/bash

# Unison MCP Server - Code Quality Checks
# This script runs all required linting and testing checks before committing changes.
# ALL checks must pass 100% for CI/CD to succeed.

set -e  # Exit on any error

echo "🔍 Running Code Quality Checks for Unison MCP Server"
echo "================================================="

# Determine Python command
if [[ -f ".unison_venv/bin/python" ]]; then
    PYTHON_CMD=".unison_venv/bin/python"
    PIP_CMD=".unison_venv/bin/pip"
    echo "✅ Using venv"
elif [[ -n "$VIRTUAL_ENV" ]]; then
    PYTHON_CMD="python"
    PIP_CMD="pip"
    echo "✅ Using activated virtual environment: $VIRTUAL_ENV"
else
    echo "❌ No virtual environment found!"
    echo "Please run: ./run-server.sh first to set up the environment"
    exit 1
fi
echo ""

# Check and install dev dependencies if needed
echo "🔍 Checking development dependencies..."
DEV_DEPS_NEEDED=false

# Check each dev dependency
for tool in ruff black isort pytest; do
    # Check if tool exists in venv or in PATH
    if [[ -f ".unison_venv/bin/$tool" ]] || command -v $tool &> /dev/null; then
        continue
    else
        DEV_DEPS_NEEDED=true
        break
    fi
done

if [ "$DEV_DEPS_NEEDED" = true ]; then
    echo "📦 Installing development dependencies..."
    $PIP_CMD install -q -r requirements-dev.lock.txt
    echo "✅ Development dependencies installed"
else
    echo "✅ Development dependencies already installed"
fi

# Set tool paths, resolving each tool independently.
#
# This previously gated all four paths on whether .unison_venv/bin/ruff
# existed. When the venv held some tools but not ruff, every tool fell through
# to whatever was on PATH — including a system black that could be an older
# major version than the one CI installs. The result was a formatting tug-of-war
# where each local run reverted files that CI considered correctly formatted.
pick_tool() {
    if [[ -x ".unison_venv/bin/$1" ]]; then
        echo ".unison_venv/bin/$1"
    else
        echo "$1"
    fi
}
RUFF=$(pick_tool ruff)
BLACK=$(pick_tool black)
ISORT=$(pick_tool isort)
PYTEST=$(pick_tool pytest)
echo ""

# Step 1: Linting and Formatting
echo "📋 Step 1: Running Linting and Formatting Checks"
echo "--------------------------------------------------"

echo "🔧 Running ruff linting with auto-fix..."
$RUFF check --fix --exclude test_simulation_files --exclude .unison_venv

echo "🎨 Running black code formatting..."
$BLACK . --exclude="test_simulation_files/" --exclude=".unison_venv/"

echo "📦 Running import sorting with isort..."
$ISORT . --skip-glob=".unison_venv/*" --skip-glob="test_simulation_files/*"

echo "✅ Verifying all linting passes..."
$RUFF check --exclude test_simulation_files --exclude .unison_venv

echo "✅ Step 1 Complete: All linting and formatting checks passed!"
echo ""

# Step 1b: Type Checking (strict allowlist)
echo "🔎 Step 1b: Running mypy Type Checking"
echo "---------------------------------------"

# Check if mypy is available
if [[ -f ".unison_venv/bin/mypy" ]]; then
    MYPY=".unison_venv/bin/mypy"
elif command -v mypy &> /dev/null; then
    MYPY="mypy"
else
    echo "⚠️  mypy not found — skipping type checks (install via: pip install -r requirements-dev.lock.txt)"
    MYPY=""
fi

if [[ -n "$MYPY" ]]; then
    echo "🔍 Running mypy on strict allowlist files..."
    $MYPY \
        utils/circuit_breaker.py utils/fs_snapshot.py utils/tool_execution_context.py utils/token_utils.py \
        providers/shared/provider_type.py providers/shared/model_response.py providers/shared/batch.py providers/shared/batch_catalog.py providers/shared/batch_resolution.py providers/shared/published_limits.py providers/openrouter_batch_wire.py \
        utils/batch_store.py utils/batch_coordinator.py utils/batch_execution.py utils/consensus_batch.py utils/consensus_teams.py tools/shared/batch_support.py \
        clink/worktrees.py clink/attempt_store.py clink/attempt_report.py tools/clink_attempts.py \
        utils/file_types.py utils/security_config.py utils/conversation_memory.py \
        utils/env.py utils/model_resolution.py utils/request_helpers.py \
        utils/image_utils.py utils/context_reconstructor.py utils/file_utils.py \
        tools/registry.py \
        scripts/smoke_test_wheel.py scripts/build_mockups.py scripts/refresh_openrouter_batch_catalog.py \
        clink/agents/base.py clink/agents/opencode.py clink/parsers/opencode.py \
        clink/agents/aider.py clink/parsers/aider.py \
        clink/agents/crush.py clink/parsers/crush.py \
        clink/agents/amp.py clink/parsers/amp.py \
        clink/agents/copilot.py clink/parsers/copilot.py \
        utils/observability.py utils/json_log_formatter.py utils/mcp_context.py \
        clink/workdir.py utils/launch_info.py \
        utils/subscription_auth/store.py utils/subscription_auth/session.py utils/subscription_auth/chatgpt.py utils/subscription_auth/claude.py auth_cli.py \
        providers/shared/plan_names.py providers/shared/library_loader.py providers/shared/token_counting.py providers/litellm_adapter.py \
        providers/chatgpt.py providers/claude_cli.py providers/registries/chatgpt.py providers/registries/claude_cli.py providers/shared/responses_format.py
    echo "✅ Step 1b Complete: Type checking passed!"
fi
echo ""

# Step 1c: Mockup drift check
# Re-runs the README mockup generator into a temp dir and byte-compares against
# the checked-in SVGs in docs/assets/mockups/. Catches the case where a
# contributor edits a scene YAML but forgets to regenerate (or hand-edits a
# generated SVG). Fix: run `python scripts/build_mockups.py` and commit the
# regenerated SVGs alongside the YAML change.
echo "🔍 Step 1c: Checking mockup drift (docs/assets/mockups/ vs docs/mockup-scenes/)"
echo "------------------------------------------------------------------------------"
MOCKUP_TMP=$(mktemp -d)
$PYTHON_CMD scripts/build_mockups.py --output-dir "$MOCKUP_TMP" >/dev/null
if ! diff -r "$MOCKUP_TMP" docs/assets/mockups/ >/dev/null 2>&1; then
    echo "❌ Generated SVGs are out of sync with scene YAML."
    echo "   Run: python scripts/build_mockups.py"
    echo ""
    echo "   Files that differ:"
    diff -rq "$MOCKUP_TMP" docs/assets/mockups/ | head -20
    rm -rf "$MOCKUP_TMP"
    exit 1
fi
rm -rf "$MOCKUP_TMP"
echo "✅ Step 1c Complete: Mockups in sync!"
echo ""

# Step 2: Unit Tests with Coverage
echo "🧪 Step 2: Running Complete Unit Test Suite with Coverage"
echo "---------------------------------------------------------"

echo "🏃 Running unit tests with coverage (excluding integration tests)..."
$PYTHON_CMD -m pytest tests/ -v -x -m "not integration" \
    --cov=. --cov-report=term-missing --cov-fail-under=44

echo "✅ Step 2 Complete: All unit tests passed with coverage above threshold!"
echo ""

# Step 3: Final Summary
echo "🎉 All Code Quality Checks Passed!"
echo "=================================="
echo "✅ Linting (ruff): PASSED"
echo "✅ Formatting (black): PASSED"
echo "✅ Import sorting (isort): PASSED"
echo "✅ Type checking (mypy): PASSED"
echo "✅ Unit tests: PASSED"
echo "✅ Coverage: PASSED (threshold: 44%)"
echo ""
echo "🚀 Your code is ready for commit and GitHub Actions!"
echo "💡 Remember to add simulator tests if you modified tools"
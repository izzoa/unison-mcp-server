"""Claude plan use: the warning a person must accept, and finding their own Claude Code program.

Unison never signs in to Claude and never reads a Claude token. The only thing saved is which warning was accepted.
Everything here is local and fast: no network, no subprocess.
"""

from __future__ import annotations

import os
import shutil

from . import store
from .store import auth_command

# Raise this whenever the meaning of WARNING changes. Earlier acceptances then stop counting.
WARNING_VERSION = 1
ACCEPTANCE = "I accept"

LEGAL_PAGE = "https://code.claude.com/docs/en/legal-and-compliance"
HELP_ARTICLE = "https://support.claude.com/en/articles/13189465-log-in-to-your-claude-account"

# docs/subscriptions.md shows the same text; a test compares them.
WARNING = f"""\
Unison would send your prompts through your own installed Claude Code program, using the Claude plan that program is \
signed in to. Unison never sees your Claude login or token.

This is not an Anthropic-approved integration, and it can put your Claude account at risk:

1. Anthropic does not permit third-party applications to offer Claude login, or to route requests through plan \
credentials on behalf of their users.
2. Anthropic says plan usage is meant for ordinary use of its own applications. It prohibits third-party tools from \
routing third-party traffic against plan limits.
3. Anthropic permits you to sign in to the unmodified Claude Code program with your own plan. It has not said whether \
sending your own requests through Unison falls under the prohibition in point 2. It may.
4. Anthropic may enforce its rules without notice, which can affect your account.
5. If usage credits are turned on for your account, requests past your plan limits are charged to those credits \
without asking. On some plans that includes Fable requests. Turning credits off in your Claude settings prevents this.

An API key (ANTHROPIC_API_KEY) is Anthropic's preferred route for third-party tools. Some plans include monthly API \
credits that work with one.

Use this only for your own requests, on your own machine.

Anthropic's legal page: {LEGAL_PAGE}
Anthropic's help article on plan logins: {HELP_ARTICLE}"""


def short_warning() -> str:
    """One paragraph for the startup log and the model listing."""

    return (
        "Claude plan use is on. It is not an Anthropic-approved integration and can put your Claude account at risk. "
        f"To turn it off, run: {auth_command('disable claude')}"
    )


def is_accepted() -> bool:
    """Whether the current warning was accepted. Raises :class:`store.AuthStoreError` when that cannot be read."""

    return store.load_claude_acceptance() == WARNING_VERSION


def was_enabled() -> bool:
    """Whether a person turned this on at some time, even if it cannot be used at the moment."""

    try:
        return store.load_claude_acceptance() is not None
    except store.AuthStoreError:
        return True


# Desktop apps start servers with a short PATH, so the usual installation folders are searched as well
_INSTALL_FOLDERS = ("~/.local/bin", "~/.claude/local", "/opt/homebrew/bin", "/usr/local/bin")


def find_program() -> str | None:
    """The user's own ``claude`` program."""

    found = shutil.which("claude")
    if found:
        return found
    return shutil.which("claude", path=os.pathsep.join(map(os.path.expanduser, _INSTALL_FOLDERS)))


def plan_problem() -> str | None:
    """Why Claude plan models cannot be used right now and what to run, or ``None``. Reads local files only."""

    enable = auth_command("enable claude")
    try:
        accepted = store.load_claude_acceptance()
    except store.DamagedRecordError as exc:
        return f"{exc} To read the warning and accept it again, run: {enable}"
    except store.AuthStoreError as exc:
        return str(exc)
    if accepted is None:
        return f"Claude plan use is off. To read the warning about it and turn it on, run: {enable}"
    if accepted != WARNING_VERSION:
        return (
            f"The warning about Claude plan use has changed, so it is off. To read it and accept again, run: {enable}"
        )
    if find_program() is None:
        return (
            "The claude program was not found in the PATH that Unison was started with. Install Claude Code from "
            "https://claude.com/claude-code, or add its folder to PATH in Unison's MCP configuration."
        )
    return None

"""``unison-mcp-server auth ...``: connect Unison to a person's own plan, and the console script's entry point.

This module must not import ``server``: that opens the running server's log files and loads third-party plugins.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence


def main() -> None:
    """Console script: handle ``auth ...`` here, otherwise start the server."""

    if sys.argv[1:2] == ["auth"]:
        sys.exit(run_auth(sys.argv[2:]))
    import server

    server.run()


def run_auth(arguments: Sequence[str]) -> int:
    """Run one ``auth`` command and return its exit code."""

    options = _parser().parse_args(arguments)
    from utils.subscription_auth.session import AuthError
    from utils.subscription_auth.store import AuthStoreError

    try:
        if options.command == "enable":
            return _enable_claude()
        if options.command == "disable":
            return _disable_claude()
        if options.command == "login":
            return _login_chatgpt(options.port)
        if options.command == "logout":
            return _logout_chatgpt(options.forget)
        return _status(options.quiet)
    except (AuthError, AuthStoreError) as exc:
        print(f"\nError: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nStopped.", file=sys.stderr)
        return 130


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="unison-mcp-server auth",
        description="Use your own ChatGPT or Claude plan with Unison instead of an API key.",
    )
    commands = parser.add_subparsers(
        dest="command", required=True, metavar="login | logout | enable | disable | status"
    )

    login = commands.add_parser("login", help="sign in to ChatGPT through your browser")
    login.add_argument("provider", choices=["chatgpt"])
    login.add_argument("--port", type=int, default=0, help="local port for the answer (default: any free port)")

    logout = commands.add_parser("logout", help="sign out of ChatGPT and delete the saved tokens")
    logout.add_argument("provider", choices=["chatgpt"])
    logout.add_argument("--forget", action="store_true", help="also forget the account, to sign in with another one")

    enable = commands.add_parser("enable", help="read the warning about Claude plan use, and turn it on")
    enable.add_argument("provider", choices=["claude"])

    disable = commands.add_parser("disable", help="turn Claude plan use off")
    disable.add_argument("provider", choices=["claude"])

    status = commands.add_parser("status", help="show what is connected")
    status.add_argument("--quiet", action="store_true", help="print nothing; exit 0 when a plan can be used, else 1")
    return parser


def _login_chatgpt(port: int) -> int:
    from utils.subscription_auth import chatgpt, session, store
    from utils.subscription_auth.store import auth_command

    result = chatgpt.sign_in(port=port)
    print(f"\nSigned in to ChatGPT as {result.account.email or 'your account'}.")
    if not result.plan_on:
        print("ChatGPT plan use is OFF, because it was not allowed on OpenAI's page. No chatgpt/ model is offered.")
        print(f"To turn it on, run: {auth_command('login chatgpt')}")
        print("Or use an OpenAI API key instead (OPENAI_API_KEY).")
        return 0
    print("ChatGPT plan use is ON.")
    print("Eligible requests use your ChatGPT plan, or ChatGPT credits if you allow that for this app.")
    print(f"See your usage and set limits: {session.USAGE_SETTINGS}")
    if result.models_error:
        kept = store.load_chatgpt_models(result.account.client_id)
        print(f"\n{result.models_error}", end=" ")
        print("The last known list is used." if kept else "No chatgpt/ model is offered until it loads.")
        print(f"To try again, run: {auth_command('login chatgpt')}")
    return 0


def _logout_chatgpt(forget: bool) -> int:
    from utils.subscription_auth import chatgpt, session

    result = session.sign_out(forget=forget)
    if result == "not_signed_in":
        print("There was no active ChatGPT sign-in." + (" No account is saved now." if forget else ""))
        return 0
    print("Signed out of ChatGPT. The saved tokens were deleted from this computer.")
    if forget:
        print("The saved account was forgotten, so the next sign-in can use another one.")
    if result == "unconfirmed":
        print("OpenAI did not confirm that the session ended.")
        print(f"To be sure, disconnect {chatgpt.APP_NAME} in {session.DISCONNECT_HINT}.")
    return 0


def _status(quiet: bool) -> int:
    from utils.subscription_auth import claude, session, store
    from utils.subscription_auth.store import auth_command

    if quiet:
        return 0 if session.plan_problem() is None or claude.plan_problem() is None else 1

    account, listing, problem = None, None, None
    try:
        account = store.load_chatgpt()
        listing = store.load_chatgpt_models(account.client_id) if account else None
    except store.AuthStoreError as exc:
        problem = str(exc)
    state = account.state if account else "signed_out"
    login = auth_command("login chatgpt")
    if problem and account is None:
        print(f"ChatGPT: cannot be used. {problem}")
    elif account is None or state == "signed_out":
        print(f"ChatGPT: not signed in. To sign in, run: {login}")
    else:
        print(f"ChatGPT: signed in as {account.email or 'your account'}")
        if state == "ended":
            print(f"  The sign-in has ended. Sign in again with: {login}")
        elif state == "plan_off":
            print(f"  Plan use: off. Turn it on with: {login}")
        else:
            print(f"  Plan use: on ({len(listing.models) if listing else 0} models)")
            if not listing:
                print(f"  {problem or f'The model list is missing. Load it with: {login}'}")
            print(f"  Usage and limits: {session.USAGE_SETTINGS}")
    problem = claude.plan_problem()
    if problem:
        print(f"Claude: {'cannot be used' if claude.was_enabled() else 'not enabled'}. {problem}")
        return 0
    print("Claude: enabled")
    print(f"  {claude.short_warning()}")
    plan, problem = _claude_login()
    print(f"  Claude Code: {problem}" if problem else f"  Claude Code: signed in with a plan ({plan})")
    return 0


def _claude_login() -> tuple[str, str | None]:
    """The plan Claude Code is signed in with, or why it cannot be used. No prompt is sent."""

    import asyncio

    from providers.claude_cli import ClaudeCLIError, check_login

    try:
        return asyncio.run(check_login()), None
    except ClaudeCLIError as exc:
        return "", str(exc)


def _enable_claude() -> int:
    from utils.subscription_auth import claude, store

    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        print("Error: a person must run this in a terminal, because it asks them to accept a warning.", file=sys.stderr)
        return 1
    print(f"\n{claude.WARNING}\n")
    if claude.find_program() is None:
        print("Claude Code was not found on this computer, so there is nothing to turn on.", file=sys.stderr)
        print("Install it from https://claude.com/claude-code", file=sys.stderr)
        return 1
    print("Checking which login Claude Code uses...")
    plan, problem = _claude_login()
    if problem:
        print(f"\nError: {problem}", file=sys.stderr)
        return 1
    print(f"Claude Code is signed in with a plan ({plan}).\n")
    try:
        typed = input(f"To accept this risk and turn it on, type: {claude.ACCEPTANCE}\n> ")
    except EOFError:
        typed = ""
    if typed.strip() != claude.ACCEPTANCE:
        print("Nothing was changed. Claude plan use stays as it was.")
        return 1
    store.save_claude_acceptance(claude.WARNING_VERSION)
    print("Claude plan use is ON. Its models are named claude-cli/opus, claude-cli/sonnet and claude-cli/haiku.")
    print("claude-cli/fable is used only when you name it.")
    print(f"To turn it off, run: {store.auth_command('disable claude')}")
    return 0


def _disable_claude() -> int:
    from utils.subscription_auth import store

    store.remove_claude_acceptance()
    print("Claude plan use is OFF. Your Claude Code sign-in was not changed.")
    return 0


if __name__ == "__main__":
    sys.exit(run_auth(sys.argv[1:]))

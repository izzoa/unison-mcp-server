"""Sign-ins that let Unison use a person's own plan instead of an API key.

``store``   private files: who is signed in, tokens, model list
``session`` what a running server needs: renew access, list models, sign out
``chatgpt`` the interactive browser sign-in; only the command line imports it

No MCP tool may start a sign-in: the caller of a tool is a model, not the person who owns the account.
"""

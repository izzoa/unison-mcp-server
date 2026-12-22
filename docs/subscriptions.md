# Use your own ChatGPT or Claude plan

- **ChatGPT:** sign in, and Unison can use the GPT models of your plan without an OpenAI API key. Start below.
- **Claude:** possible through your own Claude Code program, with a risk to your account. See [Claude plan](#claude-plan).

> **Experimental.** This uses OpenAI's preview of
> [ChatGPT sign-in for open-source tools](https://developers.openai.com/siwc/token-sharing-open-source). OpenAI can
> change or stop it, and it is not confirmed that its terms cover a local MCP server. Unison registers under its own
> name and does not use the sign-in of Codex or any other program.

## Sign in with ChatGPT

1. Run this on the computer where Unison runs:

   ```bash
   unison-mcp-server auth login chatgpt
   ```

2. Approve the request on OpenAI's page. Leave ChatGPT plan use allowed.
3. Check the result:

   ```bash
   unison-mcp-server auth status
   ```

4. Restart your coding tool if it does not list Unison's tools.

The commands on this page are for an installed package. With another setup, start them like this:

- **uvx:**

  ```bash
  uvx --from git+https://github.com/izzoa/unison-mcp-server.git unison-mcp-server auth status
  ```

- **Cloned folder**, from inside it (on Windows, `.unison_venv\Scripts\python.exe` instead):

  ```bash
  .unison_venv/bin/python server.py auth status
  ```

This does not work in Docker: the browser cannot reach the sign-in inside a container.

## Choose a ChatGPT model

- Plan models are named `chatgpt/` followed by the model, for example `chatgpt/gpt-6-luna`. Unison offers the models that
  OpenAI lists for your account. The `listmodels` tool shows them.
- Names that start with `chatgpt/` are never sent to another provider, even while you are signed out.
- Signing in changes nothing else: ordinary names and auto mode keep using your API keys. Auto mode picks a plan model
  only if you have no other provider.

### Use the plan first

To let ordinary names use the plan as well, add this [setting](#where-settings-go) and restart your coding tool:

```env
UNISON_PREFER_SUBSCRIPTIONS=true
```

Then `gpt-6-luna` means `chatgpt/gpt-6-luna`, and auto mode picks a plan model first. If your sign-in ends, these names
fail with the command to run, until you sign in again, sign out, or turn the setting off. Batch requests by an ordinary
name or in auto mode still go to a provider with an API key, because the plan cannot run batches.

If you also turned on the [Claude plan](#claude-plan), the setting moves `opus`, `sonnet`, `claude` and `haiku` to it as
well, with the risk described there.

### Allow only some models

```env
CHATGPT_ALLOWED_MODELS=gpt-6-luna,gpt-6-sol
```

`OPENAI_ALLOWED_MODELS` does not cover plan models. Unison warns about that when it starts.

### Where settings go

- **Installed package or uvx:** the `env` block of Unison's entry in your coding tool's MCP configuration.
- **Cloned folder:** the `.env` file. If Unison's entry in your coding tool also lists the setting, change it there too,
  because that value wins. The setup script copies settings there.

## Who pays for ChatGPT requests

- Eligible requests use your ChatGPT plan, or ChatGPT credits if you allow that for this app.
- Each response from a plan model says so: its metadata contains `charged_to: ChatGPT account`.
- See your usage and set a limit for Unison in [ChatGPT settings > Usage](https://chatgpt.com/settings/usage).
- When a limit is reached, the request fails with a message. Unison does not switch to an API key.
- Plan models cannot run as a batch. A temperature and an output limit are left out, because OpenAI rejects them.

## Sign in on another computer over SSH

The browser must reach the computer where Unison runs. Forward one port:

1. On your own computer, connect with the port forwarded:

   ```bash
   ssh -L 1455:127.0.0.1:1455 you@remote-computer
   ```

2. In that connection, start the sign-in on the same port:

   ```bash
   unison-mcp-server auth login chatgpt --port 1455
   ```

3. Open the printed address in the browser on your own computer.

## Sign out of ChatGPT

```bash
unison-mcp-server auth logout chatgpt
```

This ends the session at OpenAI and deletes the tokens from this computer. If OpenAI cannot be reached, the tokens are
still deleted, and the command tells you where to disconnect Unison in ChatGPT.

## Switch to another ChatGPT account

1. Forget the current account:

   ```bash
   unison-mcp-server auth logout chatgpt --forget
   ```

2. Sign in again:

   ```bash
   unison-mcp-server auth login chatgpt
   ```

Signing in with a different account without the first step is refused, and the saved sign-in stays as it was.

## Where sign-ins are stored

In `~/.unison/auth`, readable only by your user account (on Windows, the permissions of your user folder apply):

| File | Content |
|------|---------|
| `chatgpt.json` | Tokens, email address, account identifier and granted permissions |
| `chatgpt_models.json` | The models OpenAI lists for your account |
| `host.json` | A random identifier for this computer, which OpenAI asks for |
| `claude_cli.json` | Which Claude warning you accepted, and when. No login or token |

Set `UNISON_AUTH_DIR` to a full path to store them elsewhere. In a cloned folder, `.env` covers both the server and the
sign-in command. With an installed package or uvx, set the same value in the MCP configuration and for the command:

```bash
UNISON_AUTH_DIR=/full/path unison-mcp-server auth login chatgpt
```

The tokens are not encrypted, so do not put this folder in a backup or repository that other people can read. Unison's
own file tools refuse to read this folder. A program that `clink` starts reads files by itself, so this does not cover
it. If the permissions of a file are loosened on macOS or Linux, Unison refuses to read it and prints the command that
repairs it.

## Claude plan

Unison can send requests through your own installed Claude Code program, which uses the Claude plan it is signed in to.
This is off until you accept the warning below.

### Read this before you turn it on

> Unison would send your prompts through your own installed Claude Code program, using the Claude plan that program is
> signed in to. Unison never sees your Claude login or token.
>
> This is not an Anthropic-approved integration, and it can put your Claude account at risk:
>
> 1. Anthropic does not permit third-party applications to offer Claude login, or to route requests through plan
>    credentials on behalf of their users.
> 2. Anthropic says plan usage is meant for ordinary use of its own applications. It prohibits third-party tools from
>    routing third-party traffic against plan limits.
> 3. Anthropic permits you to sign in to the unmodified Claude Code program with your own plan. It has not said
>    whether sending your own requests through Unison falls under the prohibition in point 2. It may.
> 4. Anthropic may enforce its rules without notice, which can affect your account.
> 5. If usage credits are turned on for your account, requests past your plan limits are charged to those credits
>    without asking. On some plans that includes Fable requests. Turning credits off in your Claude settings prevents
>    this.
>
> An API key (ANTHROPIC_API_KEY) is Anthropic's preferred route for third-party tools. Some plans include monthly API
> credits that work with one.
>
> Use this only for your own requests, on your own machine.
>
> Anthropic's legal page: https://code.claude.com/docs/en/legal-and-compliance
>
> Anthropic's help article on plan logins:
> https://support.claude.com/en/articles/13189465-log-in-to-your-claude-account

### Turn it on

1. Install [Claude Code](https://claude.com/claude-code) 2.1.354 or later and sign in there with your plan. Unison never
   does this for you.
2. Run this in a terminal, read the warning and type the words it asks for:

   ```bash
   unison-mcp-server auth enable claude
   ```

3. Check the result:

   ```bash
   unison-mcp-server auth status
   ```

4. Restart your coding tool if it does not list Unison's tools.

This does not work in Docker. If your Claude Code uses an API key or a cloud account, use Unison's
[Anthropic provider](configuration.md) with `ANTHROPIC_API_KEY` instead: only a plan login is accepted here.

### Choose a Claude model

| Name | Model |
|------|-------|
| `claude-cli/opus`, `claude-cli/sonnet`, `claude-cli/haiku` | The current version of each family, chosen by Claude Code |
| `claude-cli/fable` | Used only when you name it, because some plans charge Fable to paid credits |

- The response metadata names the exact model in `model_resolved`.
- Names that start with `claude-cli/` are never sent to another provider.
- With `UNISON_PREFER_SUBSCRIPTIONS=true`, `opus`, `sonnet`, `claude` and `haiku` use your Claude plan first. `fable` and
  full names such as `claude-opus-5-5` do not. If both plans are on, auto mode considers ChatGPT first.
- `CLAUDE_CLI_ALLOWED_MODELS=haiku,sonnet` allows only those plan models. `ANTHROPIC_ALLOWED_MODELS` does not cover them.

### What happens with each request

1. Unison starts your unmodified `claude` program without tools, MCP servers, plugins, hooks or your instruction files,
   in an empty temporary folder.
2. It asks the program which login is active. Unless that is a plan login, it stops, and nothing is sent.
3. It sends the prompt. Text such as `@file` or `/command` stays plain text.

Claude Code adds a short description of the computer (operating system, folder, date) to each request. Hooks and
settings that your organization enforces on this computer still apply, and Unison cannot see or stop them. That includes
an enforced server address.

### Who pays for Claude requests

- Requests use your Claude plan limits. The metadata contains `charged_to: Claude plan login`.
- When Claude Code reports that a request used paid credits, it says `charged_to: paid usage credits of the Claude
  account` instead. That report is not documented by Anthropic, so do not rely on it alone. To rule out charges, turn
  usage credits off in your Claude settings.
- When a limit is reached, the request fails with a message. Unison does not switch to an API key.
- Some users report that `claude -p`, which Unison uses, takes more of the plan limits than working in Claude Code
  itself. Anthropic has not confirmed this.
- Claude plan models cannot run as a batch, and a temperature is left out.

### Limits you can change

```env
# Claude Code programs that may run at the same time. Default: 2
CLAUDE_CLI_MAX_PROCESSES=2

# Seconds before a request is stopped. Default: 600
CLAUDE_CLI_TIMEOUT_SECONDS=600
```

One request can hold 10 MB. Images count for a third more than their file size, so about 7 MB of images fit.

`consensus` with more than two Claude plan models asks them in rounds and takes longer. A higher
`CLAUDE_CLI_MAX_PROCESSES` changes that. Each model gets at most 120 seconds there, whatever
`CLAUDE_CLI_TIMEOUT_SECONDS` says.

### Turn it off

```bash
unison-mcp-server auth disable claude
```

Your Claude Code sign-in stays as it is.

## If something does not work

| Message | What to do |
|---------|------------|
| Plan use is off | Run `unison-mcp-server auth login chatgpt` again and allow plan use on OpenAI's page |
| The sign-in has ended | Run `unison-mcp-server auth login chatgpt` again |
| Usage limit was reached | Check [ChatGPT settings > Usage](https://chatgpt.com/settings/usage), or use a model with an API key |
| Account or workspace cannot use its plan in other apps | Ask your workspace administrator, or use a model with an API key |
| Port cannot be used | Choose another one with `--port` |
| Claude Code is not signed in | Run `claude auth login`, then try again. If you set `CLAUDE_CONFIG_DIR` in your terminal, set it for Unison too |
| Claude Code would not use your Claude plan | Sign Claude Code in with your plan, or use `ANTHROPIC_API_KEY` |
| The claude program was not found | Install Claude Code, or run `which claude` and add the folder that contains it (the printed path without `/claude` at the end) to `PATH` in the `env` block of Unison's MCP configuration |
| Claude Code is too old | Run `claude update` |
| Claude plan limit was reached | Wait for the time in the message, or use a model with an API key |

## Privacy notice

**What Unison receives from OpenAI when you sign in:** your name, email address and ChatGPT account identifier, the
permissions you granted, access tokens, and the list of models your account can use.

**What Unison receives from Claude Code:** when Unison checks your login, the program's answer includes your email address,
organization and plan name. Unison uses only the type of login and the plan name, and stores none of it.

**What Unison stores:** what it receives from OpenAI except your name, in the files listed under
[Where sign-ins are stored](#where-sign-ins-are-stored).

**What Unison sends:**

- To OpenAI, when you use a `chatgpt/` model: the prompt, the system instructions, and the files and images that you or
  your coding tool attach. Unison asks OpenAI not to store the response (`store: false`). OpenAI's own terms and your
  ChatGPT data settings apply to what it receives.
- To OpenAI, when you sign in or access is renewed: your tokens and the random identifier of this computer.
- To Anthropic, through your Claude Code program, when you use a `claude-cli/` model: the prompt, the system instructions,
  and attached files and images. Your agreement with Anthropic and your Claude settings apply.
- To the Unison project or anyone else: nothing.

**How long it is kept:** until you sign out.

- `auth logout chatgpt` deletes the tokens and the model list. It keeps your email address, account identifier,
  registration and granted permissions, so that the next sign-in uses the same registration.
- `auth logout chatgpt --forget` deletes those too. The random identifier of this computer stays in `host.json`; you can
  delete that file yourself.
- `auth disable claude` deletes the record of the accepted warning.

**Your prompts in Unison:** Unison keeps recent conversations so that tools can continue them, whichever model you use.
See [Configuration](configuration.md).

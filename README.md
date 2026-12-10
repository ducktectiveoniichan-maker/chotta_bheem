# chotta_bheem

One premise in. One finished piece of reasoning out.

An MCP server that thinks one premise through. Bring it a claim, a decision, an idea, a plan or a situation. It brings back an answer built to be read in one pass:

> **Quit, but not yet: land the first paying clients while the salary still arrives.**
>
> The case for going is real. Scarce engineering skills earn more when you sell them directly, and the margin your employer keeps today would become yours. That margin only shows up once clients know your name.
>
> Names take time to spread. A fungus never leaves the log it feeds on until its threads reach the next one, and a freelance career grows the same way: the network goes out first, the income follows. ...
>
> **The hinge:** this holds only while your niche keeps paying a premium; if rates fall, stay put.
> **The move:** sign one paying client this quarter, evenings only, before you hand in notice.

<sub>Illustrative, written by hand to show the shape. Not a recorded run.</sub>

How it gets made is in [DESIGN.md](DESIGN.md). The answer never says.

## Two ways to run it

**On your Claude subscription, no API key.** The default when no key is set. The server makes no model calls: the Claude you are already talking to does the thinking, step by step, and the server supplies the method, the math and the checks. Pro is enough, and nothing is billed beyond your plan's usage.

**On the Claude API, with a key.** The server runs its own models: nine positions in parallel, each blind to the others, which is the stronger version of the design. Billed to the key, roughly half a dollar to a dollar an answer.

## Add it to Claude on the web, the desktop app and your phone

A connector reaches the server from Anthropic's cloud, so the server has to live at a public HTTPS address.

**1. Deploy it.** On [Render](https://render.com): **New**, then **Blueprint**, then pick this repository and its branch. Render reads `render.yaml` and builds the `Dockerfile` on the free plan. No key and no token: this setup makes no model calls, so there is nothing to spend and nothing to guard.

**2. Copy the address** Render gives the service, such as `https://chotta-bheem.onrender.com`.

**3. Add it.** At [claude.ai/customize/connectors](https://claude.ai/customize/connectors), select **Add**, then **Add custom connector**. Enter the address with `/mcp` on the end, leave sign-in off (**No sign-in**, if the dialog asks), and select **Add**. The connector follows your account to the desktop app and your phone.

Then ask for it: *"unfold this: should I take the startup offer?"*

Render's free plan sleeps after 15 idle minutes and takes about a minute to wake, so the first call after a nap is slow. The paid Starter plan stays awake.

### With an API key

Add `ANTHROPIC_API_KEY` and a `CHOTTA_TOKEN` (a long random string: `openssl rand -hex 32`) to the service's **Environment**, and set `CHOTTA_ENGINE` to `api`. A server that spends money won't listen on a public address without a token, so Claude has to send it: in the connector dialog, under **Sign-in method** choose **API key**, paste the token and send it as **Authorization: Bearer**; or open **Request headers** (under **Advanced**), pick `authorization` and enter `Bearer <token>`. The token never goes in the URL, where it would end up in logs. Claude can't edit a connector's headers later: to change the token, remove the connector and add it again.

## Run it on your own machine

Python 3.10 or later.

```bash
git clone https://github.com/ducktectiveoniichan-maker/chotta_bheem
```

```bash
cd chotta_bheem && pip install -e .
```

Claude Code:

```bash
claude mcp add --transport stdio --scope user chotta_bheem -- chotta-bheem
```

Claude Desktop, in `claude_desktop_config.json` (use the full path to the `chotta-bheem` script in the environment you installed into):

```json
{
  "mcpServers": {
    "chotta_bheem": { "command": "/full/path/to/chotta-bheem" }
  }
}
```

Both run on your subscription as they stand. For the API engine, sign in first:

```bash
ant auth login   # or set ANTHROPIC_API_KEY
```

and set `CHOTTA_ENGINE=api` in the server's environment (a set `ANTHROPIC_API_KEY` picks it on its own). If Claude Code warns that its own `/login` is expiring or has ended, run `/login` there first. Otherwise Claude Code can switch to this sign-in without asking, which sends the conversation so far to the Console organization and bills it.

Claude Code can also use a deployed server (add `--header "Authorization: Bearer <token>"` if it has a token):

```bash
claude mcp add --transport http --scope user chotta_bheem https://<your-service>/mcp
```

To try the connector without deploying, serve HTTP from your machine and put a tunnel in front:

```bash
chotta-bheem --http --host 0.0.0.0
```

```bash
cloudflared tunnel --url http://localhost:8000
```

Then use the `https://...trycloudflare.com/mcp` address it prints in step 3 above.

## The tool

| Argument | |
|---|---|
| `premise` | What to think through, in your own words. Up to 4,000 characters. |
| `context` | Optional background that changes the answer. Up to 16,000 characters. |
| `depth` | `quick` (110 to 170 words), `standard` (180 to 300, the default) or `deep` (340 to 520). |

On a subscription, `unfold` starts the work and four follow-up tools (`unfold_frame`, `unfold_positions`, `unfold_review`, `unfold_finish`) carry it through; Claude calls them in order on its own. On the API, `unfold` does it all in one call.

## Time and cost

**On a subscription:** every tool call returns at once. The time is Claude writing four steps of work and then the answer, a couple of minutes, counted against your plan like any long reply.

**On the API:** four rounds of model calls, five when the draft needs tightening, thirteen or fourteen calls in all with nine of them in parallel: count on a minute or two. The first run of the day is slower, because the API compiles each output schema once and caches it for 24 hours. Every call runs on Claude Opus 5.5 by default ($4 in, $20 out, per million tokens). A standard answer should land around half a dollar to a dollar; that is an estimate from token budgets, not a measurement.

Connectors give a tool call 240 seconds, and the API engine keeps inside that. It gives itself 225 (`CHOTTA_DEADLINE`): within 45 seconds of that it ships the draft without the polish pass, and past the deadline it says so in one plain line instead of letting the call die. Claude Code waits as long as it takes: its tool timeout defaults to about 28 hours, and a call past two minutes moves to the background. Claude Desktop has been [reported](https://claudeissues.com/issue/63379-bug-desktop-app-cancels-stdio-mcp-tool-calls-at-60s-and-ignores-mcp-tool-timeout) to cancel stdio tool calls at about 60 seconds. If that bites, use `depth: quick` with `CHOTTA_FAST=1`, or move the nine parallel calls to Sonnet with `CHOTTA_MODEL_COLUMNS=claude-sonnet-5-5`.

## Settings

All optional, all environment variables.

| Variable | Default | |
|---|---|---|
| `CHOTTA_ENGINE` | `auto` | `host`: run on the calling model, no key. `api`: run its own models on a key. `auto`: `api` when `ANTHROPIC_API_KEY` or `ANTHROPIC_AUTH_TOKEN` is set, `host` otherwise. |
| `CHOTTA_MODEL` | `claude-opus-5-5` | Model for every stage. |
| `CHOTTA_MODEL_FRAMER`, `CHOTTA_MODEL_COLUMNS`, `CHOTTA_MODEL_JUDGES`, `CHOTTA_MODEL_WRITER` | `CHOTTA_MODEL` | Model per stage. |
| `CHOTTA_EFFORT_FRAMER`, `CHOTTA_EFFORT_COLUMNS`, `CHOTTA_EFFORT_JUDGES`, `CHOTTA_EFFORT_WRITER` | `medium`, `low`, `medium`, `medium` | `low`, `medium`, `high`, `xhigh` or `max`. |
| `CHOTTA_FAST` | off | Fast mode on Opus 5.5 and Fable 5.2: quicker output at premium pricing. Drops to standard speed when rate limited. |
| `CHOTTA_TIMEOUT` | `180` | Seconds per model call. |
| `CHOTTA_CONCURRENCY` | `9` | Model calls in flight at once. |
| `CHOTTA_TRACE_DIR` | unset | Write each run's backstage record here as JSON. It contains your premises. |
| `CHOTTA_DEADLINE` | `225` | Seconds before a run gives up with a plain message. `off` waits forever. |
| `CHOTTA_TOKEN` | unset | HTTP only. The secret clients send as `Authorization: Bearer <token>` (or `X-API-Key`). At least 16 characters. Required on a public address with the API engine; optional with the host engine. |
| `CHOTTA_HOST` | `127.0.0.1` | HTTP only. Address to listen on: `0.0.0.0` on a server. |
| `PORT` | `8000` | HTTP only. Port to listen on. Hosting platforms set it for you. |
| `CHOTTA_LOG_LEVEL` | `WARNING`, `INFO` over HTTP | Server log level. Logs go to stderr and never include the token. |

The model, effort, fast, timeout, concurrency and deadline settings apply to the API engine only. Every API call opts into server-side fallbacks: if a model declines a request, the API retries it on another model before the answer fails.

## Tests

```bash
pip install -e '.[dev]'
```

```bash
pytest
```

The suite runs offline in seconds. A scripted stand-in plays every model call on the API engine and every step a calling model would take on the host engine, so the math, the critic, both engines and the MCP surface are all exercised without a key. The HTTP tests start a real server on a local port and talk to it with the MCP SDK's own client, under both the 2025 and the 2026 protocol versions. Neither a live API run nor a real model driving the host engine is covered. Set `CHOTTA_TRACE_DIR` for the first real runs and read what comes back.

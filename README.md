# chotta_bheem

One premise in. One finished piece of reasoning out.

An MCP server with a single tool, `unfold`. It speaks stdio to clients on your machine and Streamable HTTP to Claude's connectors. Bring it a claim, a decision, an idea, a plan or a situation. It brings back an answer built to be read in one pass:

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

## Install

Python 3.10 or later.

```bash
git clone https://github.com/ducktectiveoniichan-maker/chotta_bheem
```

```bash
cd chotta_bheem && pip install -e .
```

Sign in to the Claude API:

```bash
ant auth login   # or set ANTHROPIC_API_KEY
```

If Claude Code warns that its own `/login` is expiring or has ended, run `/login` there first. Otherwise Claude Code can switch to this sign-in without asking, which sends the conversation so far to the Console organization and bills it.

## Connect

### As a connector: Claude on the web, the desktop app and your phone

Connectors reach the server from Anthropic's cloud, so it has to live at a public HTTPS address.

**1. Deploy it.** On [Render](https://render.com): **New**, then **Blueprint**, then pick this repository and branch. Render reads `render.yaml`, asks for your `ANTHROPIC_API_KEY`, generates a `CHOTTA_TOKEN` and builds the `Dockerfile` on the free plan. Any other container host works the same way: build the `Dockerfile`, set `ANTHROPIC_API_KEY` and `CHOTTA_TOKEN` (a long random string: `openssl rand -hex 32`), and send HTTPS to the port in `PORT`.

**2. Collect two things:** the service address, such as `https://chotta-bheem-xxxx.onrender.com`, and the token (on Render: the service's **Environment** tab).

**3. Add it to Claude.** At [claude.ai/customize/connectors](https://claude.ai/customize/connectors), select **Add**, then **Add custom connector**.

- URL: `https://<your-service>/mcp`
- The token goes in a header. If the dialog shows **Sign-in method**, choose **API key**, paste the token and send it as **Authorization: Bearer**. Otherwise open **Request headers** (under **Advanced** if you don't see it), pick `authorization` and enter `Bearer <token>`.
- Select **Add**. The connector follows your account to the desktop app and your phone.

On Team and Enterprise an Owner adds it under **Organization settings > Connectors**, and everyone shares the one token. Claude can't edit a connector's headers later: to change the token, remove the connector and add it again.

The token never goes in the URL: URLs end up in logs on the way, headers don't. Without it the server answers 401 to everything at `/mcp`, and on a public address it won't start at all until `CHOTTA_TOKEN` is set.

### Claude Code

On your machine, over stdio:

```bash
claude mcp add --transport stdio --scope user chotta_bheem -- chotta-bheem
```

Or pointed at a deployed server:

```bash
claude mcp add --transport http --scope user chotta_bheem https://<your-service>/mcp --header "Authorization: Bearer <token>"
```

### Claude Desktop, on your machine

In `claude_desktop_config.json` (use the full path to the `chotta-bheem` script in the environment you installed into):

```json
{
  "mcpServers": {
    "chotta_bheem": {
      "command": "/full/path/to/chotta-bheem",
      "env": { "ANTHROPIC_API_KEY": "sk-ant-..." }
    }
  }
}
```

### Run the HTTP server yourself

```bash
chotta-bheem --http
```

That serves `http://127.0.0.1:8000/mcp`, and while it listens only on this machine it needs no token. To try a connector without deploying, give it a token and put a tunnel in front:

```bash
export CHOTTA_TOKEN=$(openssl rand -hex 32) && echo "$CHOTTA_TOKEN"
```

```bash
chotta-bheem --http
```

```bash
cloudflared tunnel --url http://localhost:8000
```

Then use the `https://...trycloudflare.com/mcp` address it prints, with the token, in step 3 above.

Once it's connected, hand it something worth thinking through: *"unfold this: should I take the startup offer?"*

## The tool

| Argument | |
|---|---|
| `premise` | What to think through, in your own words. Up to 4,000 characters. |
| `context` | Optional background that changes the answer. Up to 16,000 characters. |
| `depth` | `quick` (110 to 170 words), `standard` (180 to 300, the default) or `deep` (340 to 520). |

## Time and cost

Each answer takes four rounds of model calls, five when the draft needs tightening, thirteen or fourteen calls in all with nine of them in parallel: count on a minute or two. The first run of the day is slower, because the API compiles each output schema once and caches it for 24 hours. Every call runs on Claude Opus 5.5 by default ($4 in, $20 out, per million tokens). A standard answer should land around half a dollar to a dollar; that is an estimate from token budgets, not a measurement.

Connectors give a tool call 240 seconds, and the server keeps inside that. It gives itself 225 (`CHOTTA_DEADLINE`): within 45 seconds of that it ships the draft without the polish pass, and past the deadline it says so in one plain line instead of letting the call die. Render's free plan sleeps after 15 idle minutes and takes about a minute to wake, which comes out of that budget on the first call after a nap; the paid Starter plan stays awake.

Claude Code waits as long as it takes: its tool timeout defaults to about 28 hours, and a call past two minutes moves to the background. Claude Desktop has been [reported](https://claudeissues.com/issue/63379-bug-desktop-app-cancels-stdio-mcp-tool-calls-at-60s-and-ignores-mcp-tool-timeout) to cancel stdio tool calls at about 60 seconds. If that bites, use `depth: quick` with `CHOTTA_FAST=1`, or move the nine parallel calls to Sonnet with `CHOTTA_MODEL_COLUMNS=claude-sonnet-5-5`.

## Settings

All optional, all environment variables.

| Variable | Default | |
|---|---|---|
| `CHOTTA_MODEL` | `claude-opus-5-5` | Model for every stage. |
| `CHOTTA_MODEL_FRAMER`, `CHOTTA_MODEL_COLUMNS`, `CHOTTA_MODEL_JUDGES`, `CHOTTA_MODEL_WRITER` | `CHOTTA_MODEL` | Model per stage. |
| `CHOTTA_EFFORT_FRAMER`, `CHOTTA_EFFORT_COLUMNS`, `CHOTTA_EFFORT_JUDGES`, `CHOTTA_EFFORT_WRITER` | `medium`, `low`, `medium`, `medium` | `low`, `medium`, `high`, `xhigh` or `max`. |
| `CHOTTA_FAST` | off | Fast mode on Opus 5.5 and Fable 5.2: quicker output at premium pricing. Drops to standard speed when rate limited. |
| `CHOTTA_TIMEOUT` | `180` | Seconds per model call. |
| `CHOTTA_CONCURRENCY` | `9` | Model calls in flight at once. |
| `CHOTTA_TRACE_DIR` | unset | Write each run's backstage record here as JSON. It contains your premises. |
| `CHOTTA_DEADLINE` | `225` | Seconds before a run gives up with a plain message. `off` waits forever. |
| `CHOTTA_TOKEN` | unset | HTTP only. The secret clients send as `Authorization: Bearer <token>` (or `X-API-Key`). At least 16 characters. Required unless the server listens on this machine only. |
| `CHOTTA_HOST` | `127.0.0.1` | HTTP only. Address to listen on: `0.0.0.0` on a server. |
| `PORT` | `8000` | HTTP only. Port to listen on. Hosting platforms set it for you. |
| `CHOTTA_LOG_LEVEL` | `WARNING`, `INFO` over HTTP | Server log level. Logs go to stderr and never include the token. |

Every call opts into server-side fallbacks: if a model declines a request, the API retries it on another model before the answer fails.

## Tests

```bash
pip install -e '.[dev]'
```

```bash
pytest
```

The suite runs offline in seconds: a scripted stand-in plays every model call, so the math, the critic, the pipeline and the MCP surface are all exercised without a key. The HTTP tests start a real server on a local port and talk to it with the MCP SDK's own client, under both the 2025 and the 2026 protocol versions. The live API is the one thing it cannot exercise. Set `CHOTTA_TRACE_DIR` for the first real runs and read what comes back.

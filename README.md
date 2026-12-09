# chotta_bheem

One premise in. One finished piece of reasoning out.

An MCP server with a single tool, `unfold`. Bring it a claim, a decision, an idea, a plan or a situation. It brings back an answer built to be read in one pass:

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

Claude Code:

```bash
claude mcp add --transport stdio --scope user chotta_bheem -- chotta-bheem
```

Claude Desktop, in `claude_desktop_config.json` (use the full path to the `chotta-bheem` script in the environment you installed into):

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

Then hand it something worth thinking through: *"unfold this: should I take the startup offer?"*

## The tool

| Argument | |
|---|---|
| `premise` | What to think through, in your own words. Up to 4,000 characters. |
| `context` | Optional background that changes the answer. Up to 16,000 characters. |
| `depth` | `quick` (110 to 170 words), `standard` (180 to 300, the default) or `deep` (340 to 520). |

## Time and cost

Each answer takes four rounds of model calls, five when the draft needs tightening, thirteen or fourteen calls in all with nine of them in parallel: count on a minute or two. The first run of the day is slower, because the API compiles each output schema once and caches it for 24 hours. Every call runs on Claude Opus 5.5 by default ($4 in, $20 out, per million tokens). A standard answer should land around half a dollar to a dollar; that is an estimate from token budgets, not a measurement.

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
| `CHOTTA_LOG_LEVEL` | `WARNING` | Server log level. Logs go to stderr. |

Every call opts into server-side fallbacks: if a model declines a request, the API retries it on another model before the answer fails.

## Tests

```bash
pip install -e '.[dev]'
```

```bash
pytest
```

The suite runs offline in seconds: a scripted stand-in plays every model call, so the math, the critic, the pipeline and the MCP surface are all exercised without a key. The live API is the one thing it cannot exercise. Set `CHOTTA_TRACE_DIR` for the first real runs and read what comes back.

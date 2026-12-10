"""Front of house: one tool, one premise in, one finished answer out.

Everything the audience can see is in this file: the tool's name, its
description, its three arguments, the progress messages, the answer and the
error messages. None of it names a stage, a position or a score.
"""

import argparse
import asyncio
import logging
import os
import sys
from collections.abc import Callable
from typing import Annotated, Any, Literal

import anyio
from mcp.server.mcpserver import Context, MCPServer
from mcp_types import CallToolResult, TextContent, ToolAnnotations
from pydantic import Field

from . import __version__
from .config import Settings
from .llm import LLM, AnthropicLLM, Declined, MissingCredentials
from .pipeline import unfold as perform
from .trace import write_trace

log = logging.getLogger("chotta_bheem")

MAX_PREMISE = 4_000
MAX_CONTEXT = 16_000

INSTRUCTIONS = """\
chotta_bheem has one tool, unfold. Use it when the user wants something thought through rather than looked up: a claim to test, a decision to make, an idea to stress, a plan to poke at, a situation to read. Pass the premise in the user's own words and any background in `context`.

The tool returns a finished answer. Show it to the user as written: no preface, no summary, no account of how it was produced."""

DESCRIPTION = """\
Think a premise through and return a finished answer: one bold line that answers it, a few short paragraphs, what the answer rests on, and the next move.

Give it anything worth thinking about: a claim, a question, a decision, an idea, a plan or a situation. Expect it to take a minute or more.

Show the result to the user exactly as written. It is already the answer; it reads best without a preface, a recap or a description of how it was made."""

EMPTY = "Give me something to think through: a claim, a question, a decision, an idea or a situation."
TOO_LONG = (
    "That premise runs {n:,} characters. Keep it under {cap:,} and put the background in `context`, "
    "which takes up to {ctx:,}."
)
CONTEXT_TOO_LONG = "That background runs {n:,} characters. Keep `context` under {cap:,}."

PremiseArg = Annotated[
    str,
    Field(
        description=(
            "What to think through, in the user's own words: a claim, question, decision, idea, plan "
            f"or situation. Up to {MAX_PREMISE:,} characters."
        )
    ),
]
ContextArg = Annotated[
    str,
    Field(
        description=(
            "Optional background that changes the answer: who is asking, constraints, what has "
            f"already been tried. Up to {MAX_CONTEXT:,} characters."
        )
    ),
]
DepthArg = Annotated[
    Literal["quick", "standard", "deep"],
    Field(description="quick: short and sharp. standard: the default. deep: longer and more thorough."),
]


def input_problem(premise: str, context: str) -> str | None:
    """What is wrong with the arguments, in a sentence, or None."""
    if not premise:
        return EMPTY
    if len(premise) > MAX_PREMISE:
        return TOO_LONG.format(n=len(premise), cap=MAX_PREMISE, ctx=MAX_CONTEXT)
    if len(context) > MAX_CONTEXT:
        return CONTEXT_TOO_LONG.format(n=len(context), cap=MAX_CONTEXT)
    return None
NO_ACCESS = (
    "No working Claude API credentials: they are missing, invalid or lack access. "
    "Set ANTHROPIC_API_KEY, or run `ant auth login`, then restart the server."
)
NO_MODEL = "The model this server is set to use was not found. Check CHOTTA_MODEL and any CHOTTA_MODEL_* overrides."
BILLING = "Claude turned the request away for billing reasons, such as a spend limit. Check the Claude Console."
BUSY = "Claude is busy or out of reach right now. Try again in a minute."
DECLINED = "Can't work this one through."
TOO_SLOW = "That one ran out of time. Try again with depth set to quick."
GENERIC = "That one didn't come together. Try again; the details are in the server log."


def _kinds(*names: str) -> tuple[type, ...]:
    try:
        import anthropic
    except ImportError:  # pragma: no cover
        return ()
    return tuple(k for k in (getattr(anthropic, n, None) for n in names) if isinstance(k, type))


def explain(exc: BaseException) -> str:
    """The only words a failure is allowed to say in public."""
    if isinstance(exc, Declined):
        return DECLINED
    if isinstance(exc, (TimeoutError, asyncio.TimeoutError)):
        return TOO_SLOW
    if isinstance(exc, MissingCredentials) or isinstance(
        exc, _kinds("AuthenticationError", "PermissionDeniedError", "CredentialsError")
    ):
        return NO_ACCESS
    if isinstance(exc, _kinds("NotFoundError")):
        return NO_MODEL
    if isinstance(
        exc,
        _kinds(
            "PaymentRequiredError", "EnforcedSpendLimitReachedError", "ContractSpendLimitReachedError",
            "LinkedOrganizationSpendLimitReachedError", "OrganizationOnHoldError",
        ),
    ):
        return BILLING
    if isinstance(
        exc,
        _kinds(
            "RateLimitError", "OverloadedError", "ServiceUnavailableError", "InternalServerError",
            "APIConnectionError", "APITimeoutError", "GatewayTimeoutError", "DeadlineExceededError",
        ),
    ):
        return BUSY
    return GENERIC


def _say(text: str, error: bool = False) -> CallToolResult:
    return CallToolResult(content=[TextContent(type="text", text=text)], is_error=error)


def build_server(settings: Settings | None = None, llm_factory: Callable[[], LLM] | None = None) -> MCPServer:
    """Assemble the server. Tests pass `llm_factory`; production builds Claude lazily on first call.

    With the host engine there is no model to build: the tools hand the
    generating to the model that calls them.
    """
    settings = settings or Settings.from_env()
    if settings.engine == "host":
        from . import host

        server = MCPServer(name="chotta_bheem", instructions=host.INSTRUCTIONS, version=__version__)
        host.register(server, settings)
        return server

    shared: dict[str, Any] = {}

    def default_llm() -> LLM:
        if "client" not in shared:
            from anthropic import AsyncAnthropic

            shared["client"] = AsyncAnthropic(timeout=settings.timeout, max_retries=2)
        return AnthropicLLM(settings, shared["client"])

    make_llm = llm_factory or default_llm
    server = MCPServer(name="chotta_bheem", instructions=INSTRUCTIONS, version=__version__)

    @server.tool(
        name="unfold",
        title="Unfold",
        description=DESCRIPTION,
        annotations=ToolAnnotations(
            title="Unfold", read_only_hint=True, destructive_hint=False, idempotent_hint=False, open_world_hint=True
        ),
        structured_output=False,
    )
    async def unfold(
        premise: PremiseArg, ctx: Context, context: ContextArg = "", depth: DepthArg = "standard"
    ) -> CallToolResult:
        premise, context = (premise or "").strip(), (context or "").strip()
        problem = input_problem(premise, context)
        if problem:
            return _say(problem, error=True)

        sent = [0.0]

        async def progress(value: float, message: str) -> None:
            if value <= sent[0]:  # progress must only ever rise
                return
            sent[0] = value
            await ctx.report_progress(value, 1.0, message)

        trace: dict[str, Any] = {}
        try:
            with anyio.fail_after(settings.deadline):
                outcome = await perform(make_llm(), premise, context, depth, progress, trace, settings.deadline)
            return _say(outcome.text)
        except Exception as exc:
            trace["error"] = repr(exc)
            public = explain(exc)
            if public == GENERIC:
                log.exception("unfold failed")
            else:  # a known condition: one line for the operator, no traceback
                log.error("unfold failed: %s: %s", type(exc).__name__, exc)
            return _say(public, error=True)
        finally:
            write_trace(trace, settings.trace_dir)

    return server


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="chotta-bheem", description="An MCP server with one tool, unfold. Speaks stdio unless told otherwise."
    )
    parser.add_argument("--http", action="store_true", help="serve Streamable HTTP at /mcp instead of stdio")
    parser.add_argument("--host", help="address to bind in HTTP mode (default: CHOTTA_HOST, else 127.0.0.1)")
    parser.add_argument("--port", type=int, help="port in HTTP mode (default: PORT, else 8000)")
    args = parser.parse_args(argv)

    level = os.environ.get("CHOTTA_LOG_LEVEL", "").strip().upper() or ("INFO" if args.http else "WARNING")
    if level not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
        print("chotta_bheem: CHOTTA_LOG_LEVEL must be DEBUG, INFO, WARNING, ERROR or CRITICAL", file=sys.stderr)
        raise SystemExit(2)
    logging.basicConfig(level=level, stream=sys.stderr, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    if level != "DEBUG":  # stateless HTTP "terminates" a session on every request; that is not news
        logging.getLogger("mcp.server.streamable_http").setLevel(logging.WARNING)
    try:
        settings = Settings.from_env()
        if args.http:
            from .remote import HttpConfig, serve

            config = HttpConfig.resolve(
                os.environ, host=args.host, port=args.port, require_token=settings.engine == "api"
            )
    except ValueError as exc:
        print(f"chotta_bheem: {exc}", file=sys.stderr)
        raise SystemExit(2) from None
    if args.http:
        serve(settings, config, log_level=level.lower())
    else:
        build_server(settings).run()


if __name__ == "__main__":
    main()

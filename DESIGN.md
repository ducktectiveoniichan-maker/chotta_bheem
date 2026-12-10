# Backstage

The audience sees a premise go in and an answer come out. This is everything between.

```
premise
  -> frame                                  1 call
  -> nine positions, in parallel            9 calls
  -> causal review  |  stakes review        2 calls, in parallel
  -> route + conviction                     pure math, no model
  -> writer                                 1 call
  -> critic: audit, one revision, excision  0 or 1 call
answer
```

## Two engines

The diagram above is the API engine: the design as drawn, nine independent calls in parallel on the operator's key.

The host engine exists because a Claude subscription does not come with an API key. It makes no model calls at all. Five tool calls hand the work to the model already in the conversation, one step at a time (frame, nine positions, review, draft), and the server keeps everything that is not generation: the far-field rule, the ceilings, the order of the steps, the route, the conviction and the critic. Each call answers at once; the thinking happens between them, in the host.

What it gives up is independence. The nine positions come from one mind in one sitting, which is exactly the anchoring the parallel design exists to prevent, and the reviewer is the author. The structure, the math and the checks survive, and so does an answer that never mentions any of it. One more cost: the method travels in the tool results, so anyone who expands a tool call can read the backstage. The answer itself stays clean.

## The original design, mapped

| Original | Here | What changed |
|---|---|---|
| (no Stage 1) | `Frame`, the framer | Added. Without a shared frame, nine agents argue nine different premises. The framer fixes the proposition, the subject, the strongest rival position and four candidate far fields. |
| 3 x 3 lattice, floaters | `lattice.py` | The labels now compute things: see the math below. |
| Nine column agents, (+Z, (x, y), -Z) | Nine parallel calls, `ColumnReport` | Each returns one claim (the plate) plus the players who gain and pay (the stack). |
| Sub-Master 1 | Causal review + `route.py` | The review cuts false, misleading, empty and duplicate claims, protects dissent and distant parallels, scores the rest and names the bridges between them. The order is then solved exactly, not guessed. |
| Sub-Master 2 | Stakes review + `locked()` | Merges players, scores how much each matters to the subject, locks what matters however much it hurts. A stake survives only if the claim under it survived Sub-Master 1. |
| Grandmaster | Writer | Receives the route, the locked players, the hinge and a conviction level. Never sees a cell id, a coordinate or a score. |
| (none) | Critic, `critic.py` | Added. The Grandmaster is a single point of failure: one call can undo everything upstream. The critic checks by rule, not by opinion. |

## The math

**1. The +0.25 shift is load-bearing.** Label each index i as i + 0.25, so -1, 0, +1 read -0.75, +0.25, +1.25. Then sign(vx * vy) is each position's stance toward the premise, and it is right on all nine, including the double negative at (-1, -1): breaking the case against the premise supports the premise. With symmetric labels, x * y is zero on five of the nine cells and says nothing. One reading of why the asymmetry fits: a plain counterexample does more work than a plain extrapolation (Popper's asymmetry), so the break row sits nearer neutral (|-0.75| < |1.25|) and is allowed to stay closer to the obvious, while the forward row must reach further to earn its place.

**2. Radius sets how far into the tail each position must reach.** Sampling temperature is gone: current models reject temperature, top_p and top_k. So entropy is made literal with verbalized sampling (Zhang et al. 2026): each position lists four candidate insights with the probability a typical expert would offer each, then must develop one whose probability sits under a ceiling that falls with distance from neutral:

cap = exp(-1.5 (r - r_min)), with r = |(vx, vy)| and r_min = |(0.25, 0.25)|.

| Position | (vx, vy) | r | Stance | Cap |
|---|---|---|---|---|
| home.base | (0.25, 0.25) | 0.35 | for | 1.00 |
| home.break | (0.25, -0.75) | 0.79 | against | 0.52 |
| rival.base | (-0.75, 0.25) | 0.79 | against | 0.52 |
| rival.break | (-0.75, -0.75) | 1.06 | for | 0.35 |
| home.next | (0.25, 1.25) | 1.27 | for | 0.25 |
| far.base | (1.25, 0.25) | 1.27 | for | 0.25 |
| rival.next | (-0.75, 1.25) | 1.46 | against | 0.19 |
| far.break | (1.25, -0.75) | 1.46 | against | 0.19 |
| far.next | (1.25, 1.25) | 1.77 | for | 0.12 |

The home case keeps its most natural argument; the far field's forward leap has to bring something a typical expert offers about one time in eight. A position that picks above its cap anyway is marked tame and loses value.

**3. Markovian adjacency is a Gray code.** Moving between positions costs the squared lattice distance: 1 for a neighbour, 2 for a diagonal, 8 corner to corner. A walk through all nine at unit cost exists: the reflected ternary Gray code, where each step changes one thing at a time. At the level of sentences the same idea is the given-new contract (Clark and Haviland 1977): start from what the reader holds, end on what is new. The writer is told exactly that.

**4. The route is solved exactly.** Which surviving claims make the answer, and in what order, is a prize-collecting Hamiltonian path:

maximise sum(value) - node_cost * k + start_bonus(first) + end_bonus(last) - sum(step costs) - sum(redundancy over pairs)

over every subset of size k_min to k_max and every order of it. Step cost is 0.25 * gap - 0.30 * link strength, so a real bridge named by the causal review makes even a long jump cheap. Redundancy is TF-IDF cosine overlap above 0.3, plus any duplicate the review named. With at most nine nodes, Held-Karp dynamic programming over bitmasks finds the optimum in about forty thousand steps. No heuristic. The tests check it against brute force.

**5. Value.** value = truth * (1 + 1.2 weight + 0.9 surprise) + 0.6 stake, with truth, weight and surprise scaled to 0 to 1 and stake set by the locked player who matters most (a small bonus when the truth hurts). Minus 0.3 if the position was tame, minus 0.4 if a home or rival position drifted into arguing the other side.

**6. Conviction is pooled, not vibed.** Each surviving claim pushes for or against with strength (truth / 3) * (weight / 3). The pushes add in log-odds space, the standard way to pool independent evidence, damped by sqrt(n) because nine claims about one premise are not nine independent witnesses: p = sigmoid(2 * sum / sqrt(n)). The result picks one of five registers (firm, lean, torn, lean against, firm against) that set how hard the opening line commits and how much hedging the critic tolerates. Without this, polish makes a coin flip read like a verdict.

**7. The far field is chosen, not drawn.** The framer proposes four distant disciplines with a fit and a distance score. Following structure mapping (Gentner 1983), fit gates first (fit of at least 2), then the pick maximises fit * distance. A field is never chosen for being far.

## Presentation: what holds a reader

| Finding | Source | What it decided |
|---|---|---|
| 79% of web readers scan; concise, scannable and objective text measured 124% more usable together. | [NN/g, Morkes and Nielsen 1997](https://www.nngroup.com/articles/concise-scannable-and-objective-how-to-write-for-the-web/), [how users read](https://nngroup.com/articles/how-users-read-on-the-web) | The bold first line is the scan target. Short paragraphs. |
| Curiosity is a felt information gap; small and specific pulls hardest. | [Loewenstein 1994, via NOVA](https://www.pbs.org/wgbh/nova/article/how-to-stimulate-curiosity/) | The opening line answers but leaves the why open; the paragraphs close it. |
| Readers integrate fastest when each sentence starts from the known and ends on the new. | [Clark and Haviland 1977](https://web.stanford.edu/~clark/1970s/Clark,%20H.H.%20_%20Haviland,%20S.E.%20_Comprehension%20and%20the%20given-new%20contract_%201977.pdf) | The writer's flow rule, and the route solver's reason to exist. |
| Fluent text is judged truer, true or not. | Reber and Schwarz 1999; [Reber and Unkelbach 2010](https://link.springer.com/article/10.1007/s13164-010-0039-7) | The hinge line: the answer shows where it would break, so polish cannot hide a weak premise. |
| Memory favours the first and the last thing (serial position, peak-end). | Murdock 1962; Kahneman et al. 1993 | Answer first, move last. |
| Working memory holds about four chunks. | Cowan 2001 | Two to four paragraphs, never a nine-bullet report. |
| Uniform cohesion is a tell of machine text. | [PLOS ONE 2025](https://journals.plos.org/plosone/article?id=10.1371%2Fjournal.pone.0333007) | The critic flags monotone sentence length and stock connectives. |
| Asking a model for several answers with probabilities, then sampling the tail, raises diversity 1.6 to 2.1 times in creative writing without hurting accuracy. | [Zhang et al. 2026](https://arxiv.org/html/2510.01171v2), [ICML](https://proceedings.mlr.press/v306/zhang26hy.html) | The tail caps above. |

The resulting shape: one bold sentence that answers (bottom line up front, plus the gap), two to four short paragraphs chained old to new and naming who gains and who pays, then **The hinge** and **The move**. No headings, no bullets, no dashes, no sentence about how it was made.

## Keeping the engine hidden

The tool exposes one argument that matters (`premise`). Progress messages are patter: "Reading the premise", "Turning it over", "Weighing it", "Writing", "Tightening", "Done". The writer never sees ids, coordinates or scores. The critic scans the draft for engine vocabulary (sub-master, lattice, floater, markov, rival position and the rest), self-narration ("let's", "multiple perspectives", "this analysis") and stock phrasing; a word the asker used first is exempt. One revision is allowed; any leak that survives it is cut out sentence by sentence. Errors return fixed plain sentences; details go to the server log. The trace file exists only if the operator asks for one.

MCP sampling was rejected as a backend: it is deprecated in the 2026-07-28 spec, Claude Code never supported it, and a client that shows sampling requests to the user would put the whole engine on screen. The server calls the Claude API directly.

## Over HTTP

The same server, the same single tool, served as Streamable HTTP at `/mcp` for Claude's connectors.

**Stateless.** Every request stands alone: no session table, so a redeploy, a restart or a second instance loses nothing. Answers stream as server-sent events with a keep-alive ping every 15 seconds, so a minute of thinking never looks like a dead connection to a proxy. Progress rides the same stream. Clients on the 2025-11-25 protocol and on 2026-07-28 both work; the tests run each against a real socket.

**A token, in a header.** On the API engine the endpoint spends its operator's credits, so off the local machine it demands `CHOTTA_TOKEN`: as `Authorization: Bearer`, a bare `Authorization` value, or `X-API-Key`, compared in constant time. Anything else at `/mcp` gets 401. The token is never accepted in the URL: Claude's connector docs say not to, the MCP spec forbids access tokens in query strings, and URLs land in access logs. On a non-loopback address the API engine refuses to start without a token at all. The host engine spends nothing, so there the token is optional. Without a token on localhost, the SDK's Host check blocks DNS rebinding; with a token that check is off, because the token does its job and tunnels rewrite the Host header.

**A clock.** Connectors allow 240 seconds per tool call. The host engine's calls return at once; an API run gives itself 225. Within 45 seconds of that it ships the draft as repaired by rule instead of asking for a revision; past it, the call ends with one plain line rather than a silent client timeout.

**Still hidden.** The front page says what it is and where the endpoint lives, `/health` says `ok`, the server header is off, and the access log sees paths and status codes but never the token.

**Not built.** The 2026-07-28 tasks extension would let a deep run outlive 240 seconds on the surfaces that support it, and OAuth would give each person their own sign-in. Neither is needed for one person's connector; both are the next step if it becomes more than that.

## The critique

The user asked for this not to be gentle.

**The numbers were decoration.** -0.75, +0.25 and +1.25 did nothing in the original design: no step read them. They now compute three things (stance, tail ceiling, step cost), and the shift turned out to be the best idea in the lattice, possibly by accident.

**"Entropy" and "probability" were costumes.** The axes are a view (whose argument) and an operation (state, extend, break). Calling them entropy and probability borrowed rigour the design did not have. They are literal now: entropy as the probability ceiling, probability as pooled log-odds.

**"Nine autonomous agents" oversells.** They are nine prompted completions with no tools, no memory and no autonomy. The literature on multi-agent debate is sobering: debate does not reliably beat self-consistency or ensembling ([Smit et al. 2024](https://proceedings.mlr.press/v235/smit24a.html)), and one model with a strong prompt nearly matches the best discussion setups ([Wang et al. 2024](https://aclanthology.org/2024.acl-long.331)). What the nine buy is not debate but independence: no position can anchor on another, so the counterargument cannot be talked out of existence before anyone reads it. That is worth thirteen calls. Agency is not part of it.

**The lattice has a blind spot.** Three views times three operations is a basis, not the basis. The most robust debiasing move in forecasting, the outside view (how do cases like this usually go?), had no cell. It now lives in the home break position's job. History, incentives and second-order effects over time still have no home of their own.

**The Grandmaster is a single point of failure.** Everything upstream can be right and one bad draft still ships. Hence the critic, which judges by rule because a second opinion from the same kind of model would share the same blind spots.

**Sprezzatura has a cost.** Concealed effort plus fluent prose is exactly how confident nonsense wins: fluency reads as truth. The magician's rule, followed blindly, builds a persuasion machine. The countermeasures are structural: conviction gates the tone, the hinge line puts the answer's failure condition in public, and the trace keeps the receipts backstage for anyone who wants them.

**It is not new.** Strip the names and it is Zwicky's morphological box crossed with stakeholder analysis, run through an editorial pipeline. That is fine. The combination is good and the adjacency idea is the genuinely sharp part: it is the given-new contract at the scale of an argument.

**It costs what it costs.** Thirteen or fourteen calls for one answer. On anything with a one-minute client timeout it needs the quick depth, fast mode or cheaper models for the nine positions.

## Not yet verified

No API key was available where this was built, so no live API run has happened, and no real model has driven the host engine either. Every stage is exercised offline by a scripted stand-in: on the API engine it plays the model calls, on the host engine it plays the calling model, submitting each step's payload. The prompts and briefs have not met a real model. Latency and cost are estimates from token budgets.

What is verified: both engines end to end with the stand-in, over stdio and over HTTP on a real socket with the MCP SDK's own client, on the 2025-11-25 and 2026-07-28 protocols; the real SDK's request shape against a mock network, and a real 401 from the API with a fake key; the HTTP entry point and the Docker image run the way Render runs them (injected `PORT`; on the API engine, no token means no start, and with one, 401 without it and a clean answer with it). One caveat on the image: this sandbox re-signs TLS, so the test build trusted the sandbox's CA for `pip`. The committed Dockerfile carries no such change and needs none on a normal host.

The first real runs will show where to tune. On the host engine: whether the calling model walks all five steps without wandering, whether it honours the ceilings, and whether it shows the finished answer untouched. On the API engine (traces in `CHOTTA_TRACE_DIR`): positions that ignore their ceiling (marked tame), a causal review that cuts too deep (the engine readmits the three soundest claims when fewer than two survive), drafts that need the revision pass, and how close a standard run comes to the 225-second clock.

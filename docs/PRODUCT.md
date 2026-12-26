# Product vision and requirements

*Adopted 2026-12-21 as the project's direction (D-135). The requirements marked proposed wait for your approval. [`ROADMAP.md`](ROADMAP.md) holds the plan, and [`ENGINE_ARCHITECTURE.md`](ENGINE_ARCHITECTURE.md) the design.*

## What we are building

A drafting engine for League of Legends. During champion select, a player enters the picks and bans so far. The engine says how the draft stands, which champions would help most, and why.

It should do for a draft what a chess engine does for a position, with one honest difference. A chess engine can prove its evaluation by playing on. Ours rests on what happened in 11.6 million past games, so it reports how sure it is.

## How it is delivered (decided 2026-12-25, D-197)

A website that runs the engine in the visitor's browser, with no inference server. The model is a set of lookup tables, about 18 MB, downloaded once and scored locally in microseconds ([`architecture/08-browser-inference.md`](architecture/08-browser-inference.md)). The site will have two parts:

- **Interactive drafting tools,** built on the framework-independent library in [`packages/draft-engine/`](../packages/draft-engine/).
- **A research section,** articles drawn from [`docs/research/`](research/) and [`docs/architecture/`](architecture/), with their committed figures and records.

No website code exists yet, and nothing is deployed. Hosting and the public release stay later decisions ([OD-9](ROADMAP.md#13-open-decisions), [OD-70](ROADMAP.md#13-open-decisions)), and a public tool still depends on D-006.

## Who it is for

| Player | What they ask in champion select | What the engine answers |
|---|---|---|
| Solo-queue player with a small pool | "Which of my four champions fits this draft?" | Their own champions ranked, with the reason for each |
| Player about to ban | "What should I ban if I plan to play Vex?" | The champions that hurt Vex most, weighted by how often they appear |
| Player who likes theory | "Why is this draft bad for us?" | The three or four terms that move the forecast most |
| Coach or duo reviewing a game | "Which pick cost us?" | Each pick against the plausible alternatives |

The first tester is you. The prototype succeeds if you want it open during your own games.

## Principles

1. **Useful before complete.** A working tool on a good model comes before a better model with no tool.
2. **Every number carries its uncertainty and its support.** A pair seen in 40 games does not look like one seen in 40,000.
3. **Explanations are the model's own arithmetic.** The engine shows terms that add up to its forecast. It invents no story about game mechanics.
4. **Observed, not promised.** "Drafts like this won 54% of the time" is what the data supports. "Pick this and gain 4%" is not.
5. **Three polished screens before ten rough ones.**

## What makes it different

These are hypotheses about the product. I have not researched competing tools, and Phase 2 should do that before we rely on any of them.

- It evaluates the whole draft, all 45 champion pairs together, instead of one lane matchup at a time.
- Its probabilities are calibrated. When it says 60%, those drafts win about 60% of the time.
- It says when it does not know.
- Its reasons are exact contributions to the forecast.

## Requirements for the first version (proposed)

**Must have.**

- Enter picks, bans and roles for both sides, in any order, and undo.
- A win probability for complete and partial drafts, with the number of open slots shown.
- Ranked candidates for any open slot, restricted to champions with enough games in that role.
- A filter for "champions I play", typed in by the player.
- For each candidate: predicted advantage over an average pick, the main reasons, games of support and uncertainty.
- Ban suggestions, for a planned champion or for the draft in general.
- A visible label with the patches the model describes, 16.19 to 16.23.
- A recommendation in under 100 ms on this machine. The scoring itself takes far less ([`ENGINE_ARCHITECTURE.md`](ENGINE_ARCHITECTURE.md) §5).

**Should have.** Side-by-side comparison of two or three candidates. Counterpick risk for a candidate. A saved draft link or file.

**Not in the first version.** Player lookups, live client integration, search over many turns, patch-to-patch tracking, accounts, and any claim about a specific player's win rate.

## How we will know it works

| Level | Measure | Where |
|---|---|---|
| Model | Log loss, calibration and thin-pair reliability on games it never saw | [`Q1.4_M5T.md`](research/Q1.4_M5T.md) §5 |
| Partial drafts | Hide slots in real games and score the forecast against the result | [`ENGINE_ARCHITECTURE.md`](ENGINE_ARCHITECTURE.md) §7 |
| Advice | Among past games whose pick was one of the engine's top choices, does the forecast stay calibrated? | [`ENGINE_ARCHITECTURE.md`](ENGINE_ARCHITECTURE.md) §8 |
| Usefulness | Do you, and later a few other players, keep using it? | Phase 2 play-testing |

No dataset we have can show that following the advice wins more games. That needs players who use it.

## What could sink it

| Risk | Why it matters | What we do |
|---|---|---|
| **The model ages.** It describes patches 16.19 to 16.23. | Players care about the current patch. This is the largest gap between a good prototype and a public product. | Label it. Keep champion strengths separate from pair tables in the artifact, so a later update could refresh the small part alone. Going public needs your decision on D-006, and this document does not assume one. |
| **The edge is modest.** The engine's model names a favourite at 60% or more in about one game in five and has an AUC of 0.586. | Overselling destroys trust. | Show probabilities, never verdicts. |
| **Advice looks stronger than it is.** The best plausible alternative beats the actual pick by 6.7 points at the median, with a standard error of about 2.8. | Part of that gap is noise, and part is the player's reason for the pick, which the model cannot see. | Show uncertainty, test advice calibration before trusting rankings, and keep the player's own pool first. |
| **Picks are choices.** People pick champions they play well. | A champion's record includes who plays it. | Associational wording everywhere. Personalization waits for Phase 4's evidence. |
| **Riot's rules for third-party tools** | They may limit what a public tool can do in champion select. | Read the current policy before Phase 6. I have not checked it. |

The favourite and AUC figures come from the selected M5.2F on the validation fold ([M5T R2](research/Q1.4_M5T.md#r2-the-models-compared)). The alternative-pick figures come from `python -m scripts.q1_4.m5_replan --part engine`, with LR3 on 20,000 validation drafts with one random slot each.

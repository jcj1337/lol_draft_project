# Roadmap: an AI drafting engine for League of Legends

*Adopted 2026-12-15. This is the primary plan for development and research. It says what we will build, in what order, how we know a stage is finished, and why we made each significant decision. [CLAUDE.md](../CLAUDE.md) holds the working agreement that every coding session follows.*

## Status

| | |
|---|---|
| Current stage | None. The roadmap is adopted. No stage has started. |
| Proposed next stage | P0, collector and data infrastructure. It needs a stage brief and approval first. |
| Last updated | 2026-12-15 |

The per-stage progress table is in [§10](#10-progress). Decisions are in [§11](#11-decision-log), and decisions waiting for review are in [§12](#12-open-decisions).

---

## 1. The goal

The goal is a drafting engine that does for League of Legends champion select what a chess engine does for a chess position. Given any state of a draft, it should be able to:

- evaluate a complete or partial draft as a win probability with an uncertainty range;
- recommend picks and bans;
- anticipate how the opponent is likely to respond;
- simulate the rest of the draft sequence;
- personalize recommendations to a player's champion pool and proficiency;
- review a finished draft and show which decisions cost the most.

The chess analogy maps onto concrete components. Each one is the product of a research question.

| Chess engine | Drafting engine | Comes from |
|---|---|---|
| Evaluation function | Value model `V(draft, context) → P(blue wins)` | Q1 |
| Learned piece and position features | Champion representations (embeddings) | Q2 |
| Move generation and ordering | Candidate champions per slot, ranked by a policy `π` | E0, Q4 |
| Opponent model | `π` again, used to predict what the population picks next | E0, Q4 |
| Search | Expectimax over the pick order | E0, Q4 |
| Playing style and opening repertoire | Player proficiency and champion pools | Q3, Q4 |
| Post-game analysis | Draft review | E0, Q4 |

### Where the analogy breaks

These differences are the reason the roadmap answers research questions before it builds the engine.

1. **The signal is small.** In chess the position decides the game. In solo queue the draft decides a small part of it. The best model so far lowers test log loss by 8.6 × 10⁻³ against a constant prediction whose log loss is about 0.693 (established, [feasibility study §3.4](FEASIBILITY_STUDY.md)). Every engine component works with an evaluation that is mostly noise for any single game.
2. **There is no simulator.** A chess engine can check an evaluation by playing the position out. We cannot play League games to test a draft. `V` is learned only from games people already played. A search that maximizes `V` will also seek out drafts where `V` is wrong in our favour, so search amplifies evaluation errors.
3. **The data is observational.** A champion pick is a decision, not a randomized treatment. "Picking X gives you Y%" assumes you play X like the average player who chose X in that situation (feasibility §4).
4. **The opponent is a population, not a perfect adversary.** Chess engines assume the opponent plays the best move (minimax). A solo-queue opponent picks what people like them tend to pick. The natural search is expectimax over a learned opponent policy.
5. **Information is hidden.** Flex picks hide enemy roles. Enemy champion pools are unknown. The collected data has no pick order (feasibility §4).

---

## 2. How the documents fit together

| Document | Role | Rule |
|---|---|---|
| `docs/ROADMAP.md` (this file) | The plan, progress and decision log. | Update it at the end of every stage. |
| [`docs/PROJECT_OVERVIEW.md`](PROJECT_OVERVIEW.md) | What the code and data do today. | Update it when a stage changes what it describes. |
| [`docs/FEASIBILITY_STUDY.md`](FEASIBILITY_STUDY.md) | A dated snapshot of what the data supported on 2026-12-15. | Do not edit. Its measurements are the baseline this roadmap cites as established. This roadmap replaces its §7 plan. |
| [`CLAUDE.md`](../CLAUDE.md) | The working agreement for every session. | Change it only by agreement. |

Where stage briefs and stage reports live is open decision [OD-1](#12-open-decisions).

---

## 3. How we work

The user designs this project together with Claude and uses it to learn machine learning, statistics and software architecture. The workflow serves that aim as much as it serves the results. [CLAUDE.md](../CLAUDE.md) states the full protocol. This section is the summary.

### The stage lifecycle

```
  brief ──▶ review ──▶ approval ──▶ implementation ──▶ report ──▶ record ──▶ stop
 (Claude)   (user)     (user)      (Claude explains    (Claude)   (roadmap,
                                    changes and                    decision
                                    deviations)                    log)
```

1. **Work on one agreed stage at a time.** Nothing starts on a stage the user has not approved, and no stage advances on its own.
2. **The brief comes before any code.** It covers six things:
   1. What we are trying to accomplish and why.
   2. The mathematical and statistical intuition behind it.
   3. The proposed approach and how it works.
   4. Reasonable alternatives and their tradeoffs.
   5. Assumptions, failure modes and subtle sources of error.
   6. Exactly which files, components and experiments will be created or changed.
3. **The user approves the stage,** or approves it with changes. Every substantive methodological or architectural change during the stage also needs approval.
4. **During implementation,** Claude explains meaningful changes and flags any deviation from the agreed design when it happens.
5. **The report** says what was built, how it works, what was tested, what the results mean, what remains uncertain, and where to read the code.
6. **The record step** updates the progress table and the decision log.
7. **Then work stops** until the user picks the next stage.

### How claims are labelled

Every claim in a brief, a report or this roadmap carries one of these labels.

| Label | Meaning |
|---|---|
| Established | Measured in this project. The claim cites the document section or output file that holds the number. |
| Hypothesis | A claim we expect to hold and intend to test. It states the result that would refute it. |
| Proposed | A design decision Claude recommends and the user has not yet accepted. |
| Decided | A decision the user accepted. It has an entry in the decision log. |

### Standards every stage keeps

- **Use the simplest thing that answers the question.** Build no infrastructure before a stage needs it. A counting model that answers the question beats a neural model that answers it equally well.
- **Every number is reproducible.** A result names the command, the configuration and the dataset manifest that produced it.
- **Claims stay associational unless a design supports more.** "Drafts like this won 60% of the time" is a measurement. "This pick raises your chance by 3 points" is a causal claim and needs a stated argument.
- **Completion criteria are checkable.** A stage is done when each criterion is met and the user agrees. If a criterion turns out to be wrong, change it through the decision log, not silently.

---

## 4. Phase overview

```
P0  Collector improvements and data infrastructure
 │    └─ collection keeps running in the background from here on ──────────┐
 ▼                                                                         │
Q1  How much does draft matter?               ──▶ value model V v1         │
 ▼                                                                         │
Q2  Can we discover strategic champion          ──▶ champion embeddings    │
    representations?                                                       │
 ▼                                                                         │
E0  Non-personalized drafting engine (optional milestone, first part of Q4)│
 ▼                                                                         │
Q3  How does player proficiency affect draft value?  ◀── months of data ◀──┘
 ▼
Q4  The full drafting engine, personalized

M   Meta evolution (optional, after at least 6 months of uniform collection)
```

The order follows from dependencies and from calendar time.

- **Q1 comes first** because its value model is the evaluation function every later component reuses. It is also the question the current data answers best (feasibility §1).
- **Q2 follows Q1** because outcome-based embeddings come out of the Q1 models, and Q2 should know how much interaction signal those embeddings rest on.
- **E0 is allowed after Q2** because Q3 is blocked by calendar time. A non-personalized engine gives a working tool while proficiency data accumulates, and it shows which engine parts actually need personalization.
- **Q3 comes late** because the data it needs does not exist yet. Mastery snapshots and rank history must be collected for months before they can be studied (feasibility §5, direction 3). P0 starts that clock.
- **Q4 comes last** because personalization, pool optimization and credible draft review need Q1 to Q3.

---

## 5. P0. Collector improvements and data infrastructure

**Purpose.** Some data cannot be recovered later. Rank at game time and champion mastery before a game exist only if someone records them at the time. Every day of collection without them is lost for Q3 and for meta evolution. P0 makes the collector record what later stages need, and builds the minimal data layer that Q1 needs to start.

**Starting point (established, feasibility §3.1 and §4).** `data/collector/drafts.sqlite` holds 11,615,690 games from 2026-09-24 to 2026-11-23, patches 16.19 to 16.23. The collector stopped on 2026-11-22 when its development key expired. The `matches` table in `scripts/collect_drafts.py` stores picks by role, bans, the 10 PUUIDs, `n_diamond_plus`, `n_emerald` and `crawled_from`. It does not store participant order, per-player performance, rank at game time, mastery, or which crawled player led to each match. The `roster` table is overwritten on each refresh.

### Scope

The collection items come from feasibility §6, in its order of value per cost.

| Item | Extra API calls | Serves |
|---|---|---|
| 1. Participant order per team, the likely proxy for pick order | None | Q4 search, counterpick analysis |
| 2. Compact per-player fields from the match JSON already downloaded (positions, spells, runes, KDA, damage, gold, CS, vision, laning advantages) | None | Q1 laning targets, Q2 playstyle, Q3 |
| 3. Append-only daily rank history instead of the overwritten `roster` | None | Q3, rank analyses |
| 4. Crawl provenance: the crawled player who surfaced each match, and their tier at crawl time | None | Sampling weights, the Q3 selection model |
| 5. Weekly champion-mastery snapshots for crawled players | About 500k platform calls per sweep, on a separate rate limit from match-v5 | Q3 |
| 6. Continuous, unattended collection with a personal API key | None | Q3, M |
| 7. Patch-note covariates (buffs, nerfs, reworks per patch) | No Riot quota | M |

The infrastructure items are the minimum Q1 needs.

| Item | Serves |
|---|---|
| 8. A memory-mapped data layer that generalizes `scripts/feasibility_audit/extract.py` and reads the new tables | Every analysis |
| 9. Frozen analysis snapshots, each with a manifest (source rows, counts, date, code version) | Reproducibility of Q1 and later |
| 10. CUDA PyTorch in `.venv` (it has `torch 2.14.1+cpu` today) | Q1 model training |
| 11. A data-health report: games per day by region and crawl source, missing-field rates, snapshot freshness | Catching collection failures early |

P0 excludes the split registry, the evaluation protocol and all model work. Those belong to Q1.3 and later. See [D-004](#11-decision-log).

### Questions the P0 brief must answer

- **Schema migration.** New tables or new columns on a 16.8 GB database? Old rows cannot be backfilled for rank or mastery. They could be backfilled for participant order and per-player fields only by downloading every match again.
- **Storage and disk.** Per-player fields cost an estimated 11 to 23 GB per 11M games (feasibility §6). The disk had 57 GB free on 2026-12-15.
- **The Emerald collector.** Does `scripts/collect_emerald.py` get the same changes, and how do `pack` and `merge` carry the new tables?
- **Open pull requests.** PR #2 (`scale-pipeline`) and PR #3 (`rank-mix`) are open and stacked on `data-collector`. Their changes are not in `main`. See [OD-2](#12-open-decisions).
- **Sampling policy.** The crawl visits the most active players first, and weekly volume fell by half over the window (feasibility §3.1). Does Q3 need a more uniform sample of players?
- **Pick-order validation.** Checking participant order against the League client needs a few dozen of the user's own games.

### Completion criteria

- A fresh collector run stores every new field for every new match. A verification script compares a sample against the raw match JSON.
- The rank history gains one snapshot per day without overwriting earlier ones.
- One full mastery sweep is stored with timestamps. The rule for when a snapshot may be used as a feature is written down.
- The collector has run for 7 consecutive days without manual intervention, or the blocker is documented with its workaround.
- The data layer reproduces the feasibility study's counts on the existing database: 11,615,690 games, 11,450,376 export-eligible, and zero integrity failures. It builds the frozen Q1 snapshot with a manifest.
- `torch.cuda.is_available()` returns `True` in `.venv`, and a small training step runs on the GPU.
- `docs/PROJECT_OVERVIEW.md` §4 describes the new schema.

---

## 6. Q1. How much does draft matter?

**The question.** How much of a game's outcome can be predicted from the draft alone? How does that predictive information divide into individual champion strength, lane matchups, allied synergies, cross-role enemy interactions and higher-order composition effects? How does each part grow with more data and with more expressive models?

**Why first.** The answer is the foundation of the engine. If interactions carry little signal, the engine is a tier list and search is pointless. If they carry a lot, search and counterpicking have something to exploit.

### What we already know

Established by the feasibility study. These come from counting models (no gradient training) on a random split within each patch. Units are test log-loss improvement over the constant model, × 10⁻³.

- Champion strength alone reaches 4.94 at 7.8M training games and is nearly saturated (§3.4).
- Adding shrunk residuals for all 35 role-pair groups reaches 8.62. The pair gain grows by about 0.7 to 0.9 per doubling of training data and is still growing at 7.8M (§3.4).
- 72% of the pair gain survives when only cells with at least 1,000 games are used. Training on 16.19 to 16.21 and testing on 16.22 gives a pair gain of 5.88 (§3.4).
- With pairs, 12.5% of held-out games have a favourite at 60% or more, against 4.9% for strength alone (§3.4).
- Lane-matchup effects are the largest pair effects: 2.09 pp top, 1.78 pp mid (§3.4).

Not yet established:

- Whether the pair gain survives a player-disjoint split. The same players and duos appear in training and test, so a pair cell could memorize people instead of champion interactions.
- Whether anything beyond pairs carries signal.
- How gradient-trained low-rank models compare with counting tables at this scale.

### Hypotheses to sharpen in 1.1

| ID | Hypothesis | Refuted if |
|---|---|---|
| H1.1 | The pair gain stays clearly positive under a player-disjoint split. | Its confidence interval includes zero. |
| H1.2 | Lane matchups carry the largest share of interaction signal, top and mid most of all. | Another effect class or role pair carries more. |
| H1.3 | Low-rank pair models match per-cell tables at large n and beat them at small n. | Tables win at every n. |
| H1.4 | Effects beyond pairs add less than pairs add beyond strength. | The higher-order gain is comparable to the pair gain. |
| H1.5 | The interaction gain is not saturated at the largest available n. | The scaling curve flattens within its confidence band. |

The thresholds in "refuted if" are placeholders. Stage 1.1 replaces them with numbers.

### The mathematical frame (proposed)

A model `q` predicts `P(blue wins | draft)`. Its expected test log loss splits into two parts:

$$\mathbb{E}[\ell(q)] = H(Y \mid D) + \mathbb{E}_D\big[\mathrm{KL}\big(p(\cdot \mid D)\,\|\,q(\cdot \mid D)\big)\big]$$

`H(Y | D)` is the irreducible uncertainty about the winner once the draft is known. The KL term is the model's error. The constant model's log loss is about `H(Y)`, so the improvement over the constant model is

$$\Delta(q) \approx H(Y) - H(Y \mid D) - \mathbb{E}_D[\mathrm{KL}] = I(D;Y) - \mathbb{E}_D[\mathrm{KL}] \le I(D;Y).$$

The identity is standard information theory (established). It gives Q1 a precise meaning. Every model's improvement is a lower bound on the mutual information between draft and outcome, in nats. The bound tightens in two ways, and these are the two scaling axes Q1 studies:

- **More data** shrinks estimation error, the part of the KL that comes from noisy parameters.
- **More expressive models** shrink approximation error, the part of the KL that comes from effects the model cannot represent.

The feasibility numbers fit this frame. A strength model that stops improving with more data has run out of approximation capacity. A pair model that keeps improving is still paying estimation error.

Using `Δ` as the primary measure of "how much draft matters" is a proposed decision for stage 1.1.

### The decomposition, with a League example

Every Q1 model keeps the symmetric form from overview §6.0:

$$\text{score} = s_{\text{context}} + h(\text{blue}, \text{red}) - h(\text{red}, \text{blue}), \qquad P(\text{blue wins}) = \sigma(\text{score})$$

Each effect class adds terms to `h`. Take blue Malphite top and Orianna mid against red Riven top, Kha'Zix jungle, Zed mid and Draven ADC.

| Effect class | What it captures | Example term |
|---|---|---|
| Strength | Each champion in its role, this patch | Malphite top's own win rate |
| Lane matchup | Same-role opponents | Malphite top against Riven top |
| Cross-role enemy | Opponents in different roles | Malphite against Zed, whose damage is all physical and so runs into Malphite's armor |
| Ally synergy | Teammate pairs | Malphite's ultimate followed by Orianna's |
| Higher-order | Anything not a sum of the above | Red's damage is almost all physical. Armor against a team with no magic damage is worth more than the sum of its value against each physical champion, because blue can build only armor. That depends on the whole team, not on any pair. |

One subtlety matters for 1.1. The increments in a nested sequence of models depend on the order in which effect classes are added, because the classes are correlated through who picks what. Decide the order up front, or average over orders, which is the Shapley approach.

### 1.1 Problem formulation

**Objective.** Turn "how much does draft matter" into quantities we can measure and defend, and write the hypotheses down before seeing any new result.

**Questions to settle.**

- The primary estimand. The candidates are `Δ` (information), the spread of predicted probabilities (how often drafts are lopsided) and decision value (the gap between the best and a typical pick for one slot).
- What counts as "draft": picks only, or picks and bans. Side, region and rank mix are context to control for, not draft.
- The decomposition rule: a fixed order of effect classes, or Shapley averages over orders.
- The population that results apply to: which games, patches, regions and ranks.
- Which claims Q1 will not make, causal claims first.

**Completion criteria.**

- A problem statement the user accepts, with each estimand given as a formula, the decomposition rule, the population, and the claims Q1 excludes.
- Each hypothesis has a numeric refutation threshold.
- The decision log records the primary estimand and the decomposition rule.

### 1.2 Data preparation and representation

**Objective.** A frozen, documented analysis dataset and one draft representation that every Q1 model shares.

**Questions to settle.**

- Inclusion rules: minimum duration, rare and off-role picks, incidental platforms such as ME1 and RU.
- Which snapshot: the existing 11.6M games, or that plus data collected during P0. See [OD-3](#12-open-decisions).
- Roles: how far to trust Riot's `teamPosition`, and how to treat the 60 flex champions (feasibility §3.3).
- Champion identity: one parameter per (role, champion) cell, or a champion vector plus a role vector. Patches: per-patch strength, or pooled strength with per-patch offsets.
- Context: side advantage by region and rank mix. Blue wins 49.5% on EUW1 and 51.8% on JP1 (established, feasibility §3.1).
- Whether to include a duo indicator, and how to define it without using future games.

**Completion criteria.**

- A dataset manifest lists source, row selection and counts per patch and region. It reconciles with feasibility §3.1 or explains each difference.
- A round-trip test passes. A decoded sample of games matches the SQLite rows exactly.
- A team-swap test passes. Swapping teams and flipping the outcome yields a row encoded by the same rules.
- The training arrays load within a stated RAM and GPU budget, and the footprint is measured.
- Each choice above has a decision-log entry.

### 1.3 Experimental design, validation and leakage prevention

**Objective.** Fix how every Q1 claim will be tested before any new model result is seen.

**Questions to settle.**

- **Splits.** Within-patch random matches the live tool (overview §5). Cross-patch forward measures patch-day performance. Player-disjoint measures whether the gain depends on seeing the same people. A game has ten players, so a split where all ten test players are unseen discards most games. The brief must design a player-disjoint split that keeps enough data and still answers the leakage question.
- **Test-set discipline.** Tune on validation only. Evaluate each final configuration on test once, and log every test evaluation.
- **Uncertainty.** Games share players, so they are not independent, and a plain bootstrap over games understates the standard error. Options are a cluster bootstrap over player groups, or repeated splits with several seeds.
- **Leakage tests every model must pass.** Permuted labels give `Δ` near zero. Predictions are antisymmetric under a team swap. No feature uses the game itself or later games. Each model reports its player-disjoint gap.
- **Metrics.** `Δ` with confidence intervals, calibration including the tails, and the spread of predictions. AUC is secondary.
- **Multiple comparisons.** The 35 role-pair groups need a correction or a hierarchical model before any per-group claim.

**Completion criteria.**

- The split registry is code with tests. The same seed gives the same split, the disjointness checks pass, and split sizes are reported.
- The user accepts a written evaluation protocol.
- The feasibility counting models are reproduced on the Q1 snapshot under every split. That gives the first answer to H1.1. It comes first on purpose: it tests the premise that pair signal is real before any more models are built.
- The permutation test of that baseline gives a `Δ` consistent with zero.

### 1.4 Model architecture and mathematical justification

**Objective.** A ladder of nested models in which each step adds one effect class, and a written justification for each functional form.

**The proposed ladder.** The 1.4 brief argues for it and weighs alternatives.

| Step | Adds | Form |
|---|---|---|
| M0 | Side advantage by region and rank mix | One parameter per context cell |
| M1 | Strength | One parameter per (role, champion, patch) cell, shrunk |
| M2 | Lane matchups | Five same-role pair terms |
| M3 | Cross-role enemy pairs | The other twenty enemy role pairs |
| M4 | Ally pairs | Ten teammate role pairs |
| M5 | Low-rank pairs | A factorization machine of rank `k`, an alternative way to write M2 to M4 |
| M6 | Higher-order effects | A set model or transformer over the ten picks, fitted on top of M5 |

**Topics the brief must explain from first principles.**

- The logistic link, and why a symmetric score is the natural model of a two-team contest (Bradley-Terry).
- Why `h(blue, red) − h(red, blue)` forces team-swap antisymmetry.
- L2 regularization as a Gaussian prior. Shrinkage and the feasibility study's `n50 = 0.25 / τ²`.
- Low-rank factorization, and how it lets a rare pair borrow strength from similar champions.
- What each model cannot express.
- Identifiability. Embeddings are only defined up to a rotation.
- Warm starts, and why the FM needed one (overview §6.4).
- Permutation invariance within a team.

**Completion criteria.**

- Each model has a written specification: its equation, parameter count, what it can and cannot express, its regularizer, and why.
- Unit tests pass:
  - every model is antisymmetric under a team swap;
  - each model reduces exactly to its predecessor when its new parameters are zero;
  - on synthetic drafts with planted effects, each model recovers the planted effects and does not invent effects that were not planted.
- The full ladder runs end to end on a small sample on the GPU.
- The decision log records whether M6 is worth building.

### 1.5 Evaluation, ablations and scaling experiments

**Objective.** Measure each effect class's contribution, and how it grows with data and with model capacity.

**Experiments.**

- **Data scaling.** Training sizes of 100k, 250k, 500k, 1M, 2M, 5M and about 10M games, for each model, split and seed.
- **Capacity scaling.** FM rank `k`, and M6 width and depth, at fixed training size.
- **Ablations.** Remove each effect class from the full model. Decompose the interaction gain by role pair.
- **Spread and calibration.** For every model, including the tails.
- **Subgroups.** Rank mix and region, with the confounds named in feasibility §3.5.

**Completion criteria.**

- One command produces a results table with confidence intervals for every planned cell, from a stored configuration.
- Every model passes the 1.3 leakage tests.
- Each headline number is explained. The report says what limits it, and rules out that it measures something other than the intended effect.
- The report compares the GPU time spent with the estimate. Feasibility §5 estimated one to two days.
- The report lists every deviation from the 1.3 protocol.

### 1.6 Interpretation and conclusions

**Objective.** Answer Q1 in plain language with error bars, and decide what carries forward.

**The report must answer.**

- How much information the draft carries, as a lower bound, and how lopsided drafts get.
- How much each effect class contributes, and which role pairs matter most.
- Whether each class keeps growing with data and capacity. Any extrapolation beyond the data is labelled as such.
- For each hypothesis: supported, refuted, or unresolved.
- What this implies for the next questions:
  - Q2: are outcome-based embeddings well enough identified to interpret?
  - Q3: how large are draft effects, as the yardstick for proficiency effects?
  - Q4: is there enough interaction structure for search to beat a tier list?

**Completion criteria.**

- The user accepts the Q1 report.
- Value model v1 is frozen with a manifest of its data snapshot, configuration and metrics.
- The results section of `docs/PROJECT_OVERVIEW.md` reflects the new findings.
- This roadmap lists the open questions that Q2 inherits.

---

## 7. Q2. Can we discover strategic champion representations on our own?

*High-level. Stage design waits for the Q1 conclusions.*

**The question.** Can we learn champion representations without supplying archetypes such as "tank" or "enchanter", and do those representations recover recognizable strategic concepts or reveal unexpected relationships?

**Three sources of representation** (feasibility §5, direction 2):

- **Outcome-based.** Champion vectors from the Q1 low-rank and higher-order models. They encode matchup and synergy structure.
- **Draft co-occurrence.** Which champions appear with and against which, across 11M drafts, learned the way word2vec learns words from context. They mostly encode role and pick context.
- **Shared player pools.** The 40.65M (player, champion) pairs. People who play Syndra also play Orianna. These are the most likely source of kit-based archetypes.

**What a credible answer needs.**

- The hand labels in `src/champion_labels.py` are used only as a held-out probe, never as training input.
- A baseline representation built from pick rate and win rate alone. A learned representation has to beat it.
- Neighbourhood stability under bootstrap resampling, because rotations make coordinates meaningless.
- Agreement and disagreement across the three sources. Champions close in one source and far apart in another are candidates for "unexpected relationships".
- A practical test: do the representations improve `V` for rare pairs or new champions?

**Likely deliverables.** Trained representations, an analysis report with figures, and a decision on which representation the engine uses.

---

## 8. E0. A non-personalized drafting engine (optional milestone)

*Decided after Q2 whether to build it. It is the first part of Q4, pulled forward.*

**Scope.** Evaluate partial drafts. Learn an order-agnostic opponent policy `π` that predicts the champion in a hidden slot from the visible picks and bans. Rank candidates with uncertainty. Estimate ban value as the change in expected `V` when a champion is removed from `π`. Review finished drafts. Add expectimax over the standard solo-queue order only if P0 validates participant order as pick order.

**Out of scope.** Personalization, pool optimization and causal claims about recommendations.

---

## 9. Q3, Q4 and meta evolution

*High-level. Each gets a detailed design when its prerequisites are met.*

### Q3. How does player proficiency influence draft value?

**Sub-questions.** How much do mastery, specialization (one-tricks), learning curves on new champions, and transfer of proficiency between similar champions change win probability? When should a player pick a comfortable champion over a counterpick?

**The first job is to establish what observational data can identify.** The feasibility study found five threats (§3.6, §5):

- Players enter the crawl by reaching Diamond, so their recorded games over-represent winning runs.
- Players drop champions after losses, so survivors look better.
- A player's first game in the window may be their 300th on that champion.
- Form and tilt vary over time.
- A mastery snapshot taken after a game contains that game.

**Data readiness gate.** At least 3 months of mastery snapshots and rank history from P0 (feasibility §5, direction 3).

**Likely methods.** Within-player comparisons, hierarchical experience curves, and event studies around champion pickups.

The answer to "comfort or counterpick?" puts the size of proficiency effects next to the size of lane-matchup effects from Q1. A two-standard-deviation bad matchup costs roughly 3 to 4 pp (feasibility §5).

### Q4. The drafting engine

**Components.**

- Partial-draft evaluation.
- Opponent modelling.
- Expectimax search over the solo-queue pick order: B1, R1-R2, B2-B3, R3-R4, B4-B5, R5.
- Personalized recommendations from Q3.
- Ban evaluation.
- Draft review.
- Champion pool optimization.

**The hardest open problem is evaluating the advice, not computing it.** Good predictions of played games do not show that following the engine wins more games. The feasibility study proposes off-policy evaluation with `π` as the propensity model (§9.3).

**The key risk is search exploiting errors in `V`** (§1 of this roadmap). Uncertainty estimates and depth limits are the first defenses.

### M. Meta evolution (optional)

**Prerequisites.** At least 6 months of uniformly sampled collection and patch-note covariates (feasibility §5, direction 6).

**Questions.** How fast does the population adopt strong champions? Do regions lead or lag each other? Can patch notes and early data predict next week's meta?

---

## 10. Progress

| Stage | Status | Started | Finished | Record |
|---|---|---|---|---|
| P0 Collector and data infrastructure | Not started | | | |
| 1.1 Problem formulation | Not started | | | |
| 1.2 Data preparation and representation | Not started | | | |
| 1.3 Experimental design, validation and leakage prevention | Not started | | | |
| 1.4 Model architecture and mathematical justification | Not started | | | |
| 1.5 Evaluation, ablations and scaling experiments | Not started | | | |
| 1.6 Interpretation and conclusions | Not started | | | |
| Q2 Champion representations | Not designed | | | |
| E0 Non-personalized engine | Optional, not designed | | | |
| Q3 Player proficiency | Not designed. Gated on P0 data. | | | |
| Q4 Drafting engine | Not designed | | | |
| M Meta evolution | Optional, not designed | | | |

Status values are: not designed, not started, brief proposed, approved, in progress, done, deferred.

---

## 11. Decision log

Each entry gives the decision, why we made it, and the main alternative. Entries are never deleted. A reversed decision gets a new entry that names the one it supersedes.

| ID | Date | Decision | Rationale and alternatives | Status |
|---|---|---|---|---|
| D-001 | 2026-12-15 | Organize the project as P0, then Q1 to Q4, with an optional E0 after Q2 and optional meta evolution. | The user set this structure. It matches the feasibility ranking. Q1 has the best fit between question and data, and Q3 is blocked by calendar time. | Decided |
| D-002 | 2026-12-15 | Keep the feasibility study unedited as a historical reference. This roadmap replaces its §7 plan. | A dated snapshot stays citable. The alternative, revising it in place, would make its numbers hard to trust. | Decided |
| D-003 | 2026-12-15 | Use the stage workflow in §3 and `CLAUDE.md`: brief, approval, implementation, report, record, stop. | The user wants to understand and defend every significant decision. | Decided |
| D-004 | 2026-12-15 | Put the split registry and evaluation protocol in Q1.3, not in P0. P0 only keeps the fields that splits need: player hashes, timestamps and patch. | Feasibility §7 put the split registry in phase 0. Split design is a methodological question that belongs with the rest of Q1's validation design. | Proposed |
| D-005 | 2026-12-15 | Start collector changes before any Q1 analysis. | Rank at game time and pre-game mastery cannot be recovered later. Starting Q1 first would cost weeks of Q3 data. | Decided |

---

## 12. Open decisions

These need the user's review. Each is listed here until it becomes a decision-log entry.

| ID | Question | Claude's recommendation | Needed by |
|---|---|---|---|
| OD-1 | Where do stage briefs and stage reports live? | One file per stage under `docs/research/`, created when the stage starts. The roadmap links to each. | P0 brief |
| OD-2 | What happens to open PRs #2 (`scale-pipeline`) and #3 (`rank-mix`)? | Review them in the P0 brief. The P0 memmap data layer may replace their CSV-based featurizer and export work. The `rank_mix` question may fold into Q1.5's rank subgroup analysis. | P0 brief |
| OD-3 | Does Q1 use the frozen 11.6M-game snapshot, or wait to include data collected during P0? | Freeze the existing snapshot. It is enough for the scaling ladder, and new data would arrive with a different schema mid-study. | 1.2 |
| OD-4 | Build E0 before Q3? | Decide after Q2, based on how long Q3's data gate still has to run. | End of Q2 |
| OD-5 | Apply for a personal Riot API key. | Apply now. Approval time is outside our control, and P0's unattended-collection criterion depends on it. This is an action for the user. | P0 |

# Drafting engine: architecture

*Accepted for the prototype on 2026-12-21 (D-146). The model artifact and the value model exist, in [`src/engine/`](../src/engine/). Since Phase 2A (2026-12-25, D-197 to D-202) the value model also runs in the browser: [`src/engine/bundle.py`](../src/engine/bundle.py) exports a bundle and [`packages/draft-engine/`](../packages/draft-engine/) scores it, equal to the Python engine ([`architecture/08-browser-inference.md`](architecture/08-browser-inference.md)). Everything from the draft state upward is still a design. Labels follow [`CLAUDE.md`](../CLAUDE.md): established numbers were measured in this project, and the design itself is proposed. Timings come from `python -m scripts.q1_4.m5_replan --part engine` on the selected full-scale LR3, one CPU thread, 200 runs each, with other programs open ([record](../outputs/q1_4/m5/replan/engine.json)).*

## Summary

1. Every pairwise model we have (LR3, M5.1, M5.2 and M5.2F) exports to the same artifact: one strength table and 25 pair tables, 752,550 numbers, 3 MB. The engine changes model by changing a version string. It loads `m52f-shared-1619-1623-0bdbd875` today, M5.2F without its residual part and with a baseline constant, with LR3 as the fallback (D-153). That model is provisional until the acceptance look (OD-58).
2. Scoring all 173 champions for a slot takes 0.03 ms. Speed does not limit the design. Since Phase 2A the value model runs in a browser with no server, and scores a slot in about 9.5 µs there (D-197).
3. A partial draft has a simple first answer. Score the visible picks in the gauge we already use, where an average open slot contributes almost nothing.
4. Predicting a partial draft and advising a pick are different problems. The first can be tested on our data. The second needs assumptions about players that the data cannot check.

## 1. Layers

```
 research and training         scripts/, src/logistic.py, src/lowrank.py
        │  export (one command, parity-checked)
        ▼
 model artifact                versioned folder: tables + manifest
        │  load
        ▼
 value model                   log-odds, candidate scores, additive terms
        │
 draft state ──────────────▶   recommendation logic ◀── pick frequencies
 (picks, bans, roles)          (rank, ban, compare)
                                       │
                                       ▼
                               explanations ──▶ API ──▶ frontend
```

| Layer | Owns | Never does |
|---|---|---|
| Research and training | Fitting, tuning, evaluation | Get imported by the engine |
| Artifact | The numbers, their provenance and their checks | Hold code |
| Value model | `log-odds(draft)` and its parts | Know about bans, turns or users |
| Draft state | What is picked, banned and open, and what is legal | Score anything |
| Recommendation | Turning scores into ranked choices | Read tables directly |
| Explanation | Choosing and wording the terms to show | Change a number |
| API and frontend | Input and display | Hold drafting logic |

The engine reads the artifact and `src/engine/` only. The training code can change freely as long as the export passes its parity check.

## 2. Interfaces

The value model is the one boundary that must stay stable. [`src/engine/value.py`](../src/engine/value.py) implements it as `PairwiseModel`, which serves every additive pairwise model we have.

```python
class ValueModel(Protocol):
    version: str
    def log_odds(self, draft: Draft) -> float: ...                             # for blue; open slots allowed
    def candidates(self, draft: Draft, slot: int | str) -> np.ndarray: ...     # change in blue's log-odds, every champion
    def terms(self, draft: Draft) -> list[Term]: ...                           # contributions that sum to log_odds
    def support(self, draft: Draft, slot: int | str) -> Support: ...           # games behind each candidate, and its error
```

To load the selected model and score a draft, run this from the project root:

```python
from src.engine import artifact, value

model = value.PairwiseModel(artifact.load_selected())
draft = model.draft({"blue mid": "Vex", "red mid": "Yasuo"}, patch="16.23", server="EUW1")
model.probability(draft)               # blue's win probability with eight slots open
model.candidates(draft, "blue adc")    # one number per champion code, NaN for Vex and Yasuo
model.support(draft, "blue adc")       # role games, fewest pair games, pairs never played, standard error
model.terms(draft)                     # baseline, two strengths, one pair, with the games behind each
```

What the caller must know:

- **Every score is for blue.** For a red slot, the best candidate has the most negative score.
- **The value model does not rank or filter.** It scores a champion with 12 games in the role like any other. The support floor of §8 belongs to the recommendation layer.
- **Bad input raises `ValueError`:** an unknown champion, slot, server or patch, and a champion picked twice.
- **An unplayed pair still has a value** (§6). `support()` counts it under `unseen_pairs`, and its term has `games` 0.

| Function | Built from | First version |
|---|---|---|
| `evaluate_draft(draft)` | `log_odds` | Phase 2 |
| `evaluate_partial_draft(draft)` | `log_odds` on the visible part, later a completion average (§7) | Phase 2 |
| `recommend_picks(draft, slot, pool=None)` | `candidates`, legality, the support floor, the player's pool | Phase 2 |
| `compare_candidates(draft, slot, champions)` | `candidates` and `terms` for each | Phase 2 |
| `explain_prediction(draft)` | `terms`, grouped | Phase 2, worded better in Phase 3 |
| `recommend_bans(draft, planned=None)` | Pick frequencies times `candidates` for the enemy (§7.4) | Phase 2 |
| `find_similar_champions(champion, role)` | Rows of the pair tables | Phase 3, with Q2's stability checks |

**Draft state.** Ten slots (side and role), each open or holding a champion, a set of bans, a patch and a server. It rejects duplicates and banned champions when they are entered, so no later layer checks again. The user assigns roles. Guessing enemy roles is a later problem.

**Replacing the model.** Any additive pairwise model is a new artifact and needs no code. A non-additive model would implement the same four methods. `candidates` would become a batch of 173 full evaluations, and `terms` an approximation that says so. The recommendation, API and frontend layers would not change. M6 found no reason to build one ([`research/Q1.4_M6.md`](research/Q1.4_M6.md), checkpoint A, for review).

## 3. The artifact

One folder per version, `outputs/models/<version>/`. [`src/engine/artifact.py`](../src/engine/artifact.py) writes and reads it. Git ignores the weights and keeps the manifests, the test vectors and `outputs/models/index.json`, which names the version the engine loads and the one it falls back to.

| File | Content | Size |
|---|---|---|
| `strength.f32` | (5 patches, 5 roles, 173 champions) | 17 KB |
| `pairs.f32` | (25 role pairs, 173, 173), equal to `L + R` for a hybrid, and to `L` alone for the engine's model. A lane is stored as the full antisymmetric matrix. | 3.0 MB |
| `support.u32` | Training games behind each pair cell | 3.0 MB |
| `strength_support.u32` | Training games behind each strength. Divided by its role's total, it is the pick frequency. | 17 KB |
| `shared.f32` | `L` alone, in the original M5.2F artifact only | 3.0 MB |
| `vectors.json` | 200 drafts with the log-odds the training code gave them, and no players or results. A second implementation, such as one in a browser, can check itself against them. | 15 KB |
| `manifest.json` | Version, model kind, champion, role, patch and server tables, side-and-server baseline, calibration slope, penalties, dataset and training hashes, code commit, configuration, validation metrics, and the SHA-256 of every file and of the manifest itself | 25 KB |

- **Export is parity-checked.** 10,000 validation drafts must give the training code's probability within 10⁻⁶.
- **Loading refuses a damaged folder.** `load()` checks every hash and shape, that all values are finite, and that lane tables are antisymmetric.
- **A version is never overwritten.** A format-1 name ends in a hash of the coefficients and the slope, and a format-2 name in a hash of the float32 strength and pair tables ([07](architecture/07-compression-and-export.md)). Saving the same content again returns the existing folder, and other content under the same name raises an error.
- **Calibration is two numbers beside the tables.** The slope multiplies strengths and pairs, never the baseline. The engine's model has slope 1. Its constant, 0.0150, is already added to `baseline.log_odds_by_server`, so a reader needs no extra step. The manifest also keeps the constant and the empirical values. The constant turns "blue's win rate over average drafts" into "blue's win rate for even drafts" ([why](research/Q1.4_engine_model.md#1-the-blue-side-offset)).
- **Tables are stored in the pick-weighted gauge** (`logistic.gauge_fix`). It changes no forecast, and §6 and §7 depend on it.
- **Strengths are separate from pair tables.** Strength is 4,325 numbers per patch set. Pair tables are pooled across patches and change more slowly (hypothesis). A later update could refresh strengths alone.

**Format 2: pair tables per patch** (2026-12-25, M6 checkpoint C, [§C4](research/Q1.4_M6.md#c4-the-export)). A model whose pair effects change by patch, such as the neural pair networks of M6, needs one pair table per patch. Format 2 gives `pairs.f32`, and `shared.f32` when present, a leading patch axis, `(5 patches, 25 role pairs, 173, 173)`, 15.0 MB instead of 3.0 MB. Nothing else changes: the support counts stay pooled, and the strengths already had a patch axis.

- `artifact.save()` writes format 1 whenever the pairs have no patch axis, so every format-1 artifact and every exporter that writes one is unchanged byte for byte.
- `artifact.load()` reads both formats, with the same hash, shape, finiteness and antisymmetry checks, lane by lane on every patch.
- `value.PairwiseModel` reads the pair tables at the draft's patch. A format-1 artifact keeps its one table in memory, so its scores, explanations and memory use do not change.
- A format-2 artifact stays in the pick-weighted gauge, patch by patch, with the pooled pair counts. An open slot still means an average pick, and a pair term still means the pair beyond its champions' averages.
- Scoring cost is the same as format 1: one extra index per lookup.

To rebuild the artifacts, run the `t_export` stage of [`plans/t.json`](../scripts/q1_4/plans/t.json), then `python -m scripts.q1_4.m5_engine`. The order matters, because both write `index.json` and the second names the engine's model.

## 4. Incremental scoring

The model's log-odds is a sum over slots and pairs:

$$\eta(D) = \alpha + \sum_i s_i\,S[c_i] + \sum_{i<j} s_{ij}\,T_{ij}[c_i, c_j]$$

Putting champion `c` into slot `s` changes only the terms that touch `s`:

$$\Delta_s(c) = \pm S[c] + \sum_{j \text{ visible}} \pm T_{sj}[c, c_j]$$

That is at most 10 lookups per candidate. Removing a champion subtracts the same terms, and replacing one does both. For every champion at once, `Δ_s` is a sum of at most ten table rows of length 173.

The incremental score agreed with full rescoring to 1.9 × 10⁻¹⁵ for every legal champion in 200 drafts (established).

## 5. What it costs

| Operation | Work | Measured, median (95th percentile) |
|---|---|---|
| Score every champion for one slot, nine picks visible | About 1,700 additions | 0.03 ms (0.05) |
| The same by rescoring ten-pick drafts | 173 full drafts | 0.35 ms (0.56) |
| Score every champion for one slot, averaged over 1,000 sampled completions of four open slots | About 2.4 million additions | 9.4 ms (11.0) |
| Every champion for all ten slots | Ten times the first row | 0.3 ms (arithmetic) |

At this size Python call overhead probably dominates the first row, so these are upper bounds on the arithmetic (inferred, not profiled). The built `PairwiseModel` agrees: on M5.2F a slot takes 0.026 ms (0.040), all ten slots 0.23 ms and a full explanation 0.07 ms. Loading and checking the 9.1 MB folder takes about 60 ms, and the process then uses about 45 MB of physical memory ([M5T R8](research/Q1.4_M5T.md#r8-the-exported-models)).

### Where inference runs

| Option | For | Against | Use |
|---|---|---|---|
| Python process serving one local page | Reuses tested code, no second implementation | Needs Python on the machine | Superseded by D-197. `src/engine/value.py` stays the reference implementation |
| **In the browser**, tables downloaded once | No server, no cost per user, works offline, instant | A second implementation, kept exact by parity files ([08](architecture/08-browser-inference.md#6-training-vs-inference-and-parity)) | **The product, built in Phase 2A** (D-197) |
| Hosted Python backend | One implementation | Hosting, latency and uptime for work a phone can do | Only if a later model is too large for a browser |

*Decided 2026-12-25 (D-197):* inference runs in the browser. The earlier recommendation, a Python page first and a browser port later, was overtaken when the product became a client-side website. The port took one TypeScript library with no runtime dependencies, and its answers equal Python's to the last bit of `exp`. No database, accounts, queue, container or inference server.

## 6. Explanations

In the pick-weighted gauge every term has a plain meaning:

- **Strength:** this champion against the average pick in its role on this patch.
- **Pair:** this pair against what the two champions' strengths predict.

The terms add up exactly to the log-odds. Near even odds, 0.04 log-odds is about one point of win probability.

*Example (established, [Q1.4 R5](research/Q1.4.md#the-briefs-worked-example-now-with-real-coefficients)).* Blue has Camille, Kha'Zix, Vex, Lucian and Nami against Riven, Sylas, Yasuo, Caitlyn and Sona on EUW, patch 16.19. LR3 gives blue 51.2%. The largest terms for blue are Lucian's strength (−0.108), Vex's strength (+0.086), red's Sylas with Yasuo (−0.081) and Vex against Yasuo (+0.071). The engine could say: "Vex is strong this patch and does well into Yasuo. Lucian is weak this patch, and Sylas with Yasuo is a strong pair for them."

**Rules.** Show the few largest terms and one line for the rest, so the parts always add up. Show games of support. Label a pair with no games as an estimate from the two champions, not as a record of the pair: the gauge puts each champion's average pair effect into its strength, and an unplayed pair gives that average back. Never call a residual a mechanic. Show a pair's whole effect, not its shared and residual parts, because the residual part does not measure what is special about a pair ([M5T R5](research/Q1.4_M5T.md#r5-shared-and-residual-parts), D-151).

## 7. Partial drafts

### 7.1 Four different questions

| Question | Quantity | Can our data answer it? |
|---|---|---|
| How does this complete draft stand? | `P(win │ D)` | Yes. This is LR3 or M5.2F. |
| How do drafts with these visible picks turn out? | `P(win │ V)` | Yes, for the population's usual behaviour. Hide slots in real games and check. |
| What is champion `c` worth here? | `P(win │ V, choose c)` | Only under assumptions. It is causal. |
| What is the best pick against an opponent who responds? | A value over sequences of turns | Not checkable. It needs pick order. |

The second and third look alike and are not. `P(win │ V, c)` describes games in which someone chose `c`. Those players may main `c`, may have seen a good matchup, or may be duoing. Choosing `c` because an engine said so is a different event. The highest observed win probability is therefore not automatically the best recommendation.

### 7.2 The mathematics

With visible picks `V` and open slots `O`, the population value is an average over completions:

$$P(\text{win} \mid V) = \sum_{c_O} \pi(c_O \mid V)\;\sigma\big(\eta(V, c_O)\big)$$

`π` is how people fill the open slots given what is visible. The additive form splits the log-odds into the visible part, one term per open slot, and one term per pair of open slots:

$$\eta(V, c_O) = \eta_V + \sum_{j \in O} \Delta_j(c_j) + \sum_{j<k \in O} \pm T_{jk}[c_j, c_k]$$

**The gauge gives a good baseline.** `gauge_fix` makes two averages zero (established, [Q1.4 §4.1](research/Q1.4.md#41-identifiability-what-a-coefficient-means)). A champion's pair terms average to zero over the partners it actually met. A role's strengths average to zero over that role's pick rates. So `η_V`, the visible terms alone, is a first-order estimate of the average log-odds. Those averages pool both sides, and the sides differ a little: over a whole draft the open slots are worth −0.016 to blue, 80% of it in top against top ([measured](research/Q1.4_engine_model.md#12-the-average-contributions)). The engine's constant corrects complete drafts, so an empty draft is forecast 0.38 points too high for blue. A single early top pick can be 1 to 2 points off, because the sides meet different opponents ([details](research/Q1.4_engine_model.md#5-what-this-means-for-phase-2)). Three more errors remain, measured here on the full-scale LR3 (`--part gauge`), over champions with at least 10,000 games in the role:

- **Partners are not picked at random.** The champions met beside a visible pick differ from the role's average. Their mean strength is at most 0.033 log-odds from zero, about 0.8 points of win probability, and typically under 0.009.
- **Several visible picks.** The averages are zero given one visible pick. Given several, people may choose differently, for example to counter. The size of this error is unknown (hypothesis: small).
- **Curvature.** The average of `σ` is not `σ` of the average. The draft part of the log-odds has a standard deviation of 0.316 over validation games. Even with that much spread still open, at a 60% forecast the correction is about 0.24 points (arithmetic, `½ σ″ × 0.1`).

A completion method must keep the same care. If it fills open slots from plain role pick rates and ignores who is visible, a champion's average pair term can be off by up to 0.099 log-odds, about 2.5 points. The worst table is ADC with support, where partners are chosen together. So level 1 below needs `π` to depend on the visible picks, at least within the bot lane. It also needs `π` to depend on the side for top against top, where red's picks answer blue's more often than the reverse.

### 7.3 Approaches

| Level | Method | Needs | Verdict |
|---|---|---|---|
| **0** | Visible terms only, `σ(η_V)` | Nothing new | **Build first** |
| **1** | Sample completions from an order-agnostic `π`, average | Role frequencies, then lifts for visible picks. Legal draws without duplicates or bans. | Build second, keep it if it beats level 0 on hidden-slot tests |
| **2** | Response range: the candidate's value if the enemy answers with a strong, common counter | Level 1's `π` | A separate "counterpick risk" number, never mixed into the main one |
| 3 | Expectimax over an assumed turn order | A turn order the data does not have | Phase 5, labelled speculative |
| | A model trained directly on masked drafts | A training study | Only if level 1 fails |

**Expected or worst case?** Use the expected value for ranking, because solo-queue opponents choose from their own pools and seldom play the best counter. Show level 2 beside it. A pure worst case would rank champions by their single worst matchup, which usually will not appear.

**The test for levels 0 and 1.** Take validation games, hide slots, forecast, and score log loss and calibration by number of visible picks. Level 1 replaces level 0 only if its paired gain has a lower bound above zero. The weak point is which slots to hide. The real order is unknown, so the test uses several masking patterns and reports each. It also compares the baseline constant as it is with one applied only once both top laners are visible.

### 7.4 Bans

At level 0 an average pick adds zero, so the value of banning `c` is how much `c` would help the enemy, times how likely it is to appear:

$$\text{ban}(c) = \sum_{j \text{ open, enemy}} \pi_j(c)\,\max\big(0, \text{enemy gain from } c \text{ in } j\big)$$

If the player enters a champion they plan to play, that gain includes its matchups. The list then answers "what should I ban to play Vex?". It ignores that a ban also removes `c` from your own team, which matters only if you wanted it.

### 7.5 What needs assumptions or data we lack

| Missing | What it blocks |
|---|---|
| Pick order | Whether a given pick was a counter or was countered. Any turn-by-turn search. How often each side meets its bad matchups is known on average, and it differs in top lane ([`Q1.4_engine_model.md`](research/Q1.4_engine_model.md#14-where-reds-advantage-comes-from)). |
| Who can play what | The value of `c` for this player. The pool filter is the honest substitute. |
| Why a pick was made | Separating the champion's effect from its player's (confounding by skill, comfort and duo queue) |
| Which player banned what | Ban advice stays at team level |
| Outcomes of followed advice | Any claim that the engine raises win rate |

**Path beyond the first version.** Off-policy evaluation with `π` as propensity (feasibility §9.3) for associational evidence on advice. Then Phase 4's within-player comparisons, which bound how much comfort matters. Then level 3, if levels 0 to 2 leave something worth searching for.

## 8. Engine acceptance (proposed)

Beyond the model gates of [`Q1.4_M5T.md`](research/Q1.4_M5T.md) §5:

| Check | Limit |
|---|---|
| Partial-draft calibration, for 2, 4, 6 and 8 visible picks | The reliability gate of [`Q1.4_M5T.md`](research/Q1.4_M5T.md) §5.1 on validation: in 20 equal-count bins, none whose 95% interval lies wholly more than 1 point from its forecast |
| Advice calibration: validation games whose pick in a slot was among the engine's five best plausible choices | Mean forecast within 1 point of the observed win rate |
| Support floor | No recommendation with under 1,000 training games in its role, and a visible warning under 10,000 |
| Explanations | Terms sum to the forecast's log-odds within 10⁻⁶ |
| Response time | Under 100 ms from click to ranking on this machine |

Advice calibration is the check I care about most. Rankings pick the largest of about 74 plausible scores, which is where a small bias in the model does the most harm. If it fails, the engine shows evaluations and explanations without rankings until we know why.

## 9. Build order

Each step ends in something you can run.

1. `src/engine/artifact.py`: export and load, with the parity check. **Done.**
2. `src/engine/value.py`: scoring, terms and support. **Done.** The browser bundle and the TypeScript library, with exact parity and benchmarks (Phase 2A). **Done.** `src/engine/draft.py`: bans, open slots, legality and undo.
3. The recommendation and explanation layers, with a small command-line view. The product needs them in the TypeScript library; the Phase 2B brief decides whether Python keeps a copy for the validation tests or reads the library's answers through fixtures.
4. The hidden-slot and advice-calibration tests on validation, which decide what the page may claim.
5. `apps/web/`: the local website on the TypeScript library (Phase 2D).
6. Swap in another artifact by changing `outputs/models/index.json`.

[`tests/test_engine_artifact.py`](../tests/test_engine_artifact.py) checks that `src/engine/` imports nothing outside itself, numpy and the standard library.

**Effort (extrapolated).** About 1 to 2 hours of my working time for the rest of steps 2 to 5, none of it on the GPU. The basis is the targeted study, a similar amount of code with its tests, which took under two hours. Your play-testing and design changes come on top, and I cannot estimate them.

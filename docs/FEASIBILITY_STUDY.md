# Feasibility study: six research directions on the collected draft data

*Written 2026-12-15 against `data/collector/drafts.sqlite` as last written on 2026-11-25 (collector stopped 2026-11-22 when the key expired). Branch: `data-collector`.*

This study asks which of six proposed research directions the collected data can support, what each one is missing, and in what order to build them. It is a scoping exercise. The numbers come from one read-only pass over the database plus counting-based analyses. No neural model was trained.

---

## 1. Summary

**The data is strong for draft-level questions and weak for player-level and time-series questions.** 11.6 million games is enough to measure lane matchups and most pair interactions inside a single patch. It is not enough to study mastery or meta evolution, because the window is only 61 days long, it covers four complete patches, and the crawled players were selected by their current rank.

**The headline finding reverses the conclusion from the 110k-game dataset.** Pair interactions now carry measurable predictive signal. A counting-only model (per-role champion strength plus shrunk pair residuals, no gradient training) improves test log loss over the constant model by 8.6 ×10⁻³ with 7.8M training games. Strength alone reaches 4.9 ×10⁻³. The pair gain was zero at 100k games and is still growing at 7.8M. It survives two leakage checks (§3.4).

**Substantial draft advantages are common once interactions count.** With pairs included, 12.5% of held-out games have a favourite at 60% or more, against 4.9% for strength alone. Predictions in that tail are calibrated. Games predicted at 0.62 won 62.4% of the time.

**Draft does not matter more at higher ranks in this data.** The strength signal is slightly larger in lobbies with few Diamond+ players (4.2 vs 3.0 ×10⁻³). Rank is only known per lobby, so this is weak evidence (§3.5).

| Rank | Direction | Data sufficiency now | Research potential | Practical use | Complexity | Verdict |
|---|---|---|---|---|---|---|
| 1 | 4. How much draft matters | High | High | Medium | Medium | Start now. It also produces the value model that every other direction needs. |
| 2 | 1. Drafting engine | Medium. No pick order. | Medium | High | High | Start after direction 4's value model. Order-agnostic policy first. |
| 3 | 2. Champion representations | Medium-high | High | Low-medium | Low-medium | Nearly free once directions 4 and 1 train embeddings. |
| 4 | 3. Champion mastery | Low now | High | High | High | Start collecting mastery and rank history immediately. Analyze in 3 to 6 months. |
| 5 | 5. Champion pool optimization | Low (needs direction 3) | Medium | Medium-high | Medium | An application layer on directions 1, 3 and 4. |
| 6 | 6. Meta evolution | Very low | Medium | Low-medium | Medium | Needs at least 6 months of uniform collection plus patch-note data. |

**Start collecting these now.** Each one either costs no extra API calls or is the bottleneck for a direction (§6):

1. The participant order of each match, a likely proxy for pick order.
2. Per-player laning and performance fields from the match JSON the collector already downloads.
3. An append-only daily rank snapshot table instead of the overwritten `roster`.
4. Periodic champion-mastery snapshots for crawled players.
5. The crawl source of each match, for sampling weights.

---

## 2. Method and how to rerun it

- `scripts/feasibility_audit/extract.py` reads `drafts.sqlite` read-only, once, in `rowid` order, and writes compact NumPy arrays (1.1 GB). It stores champions as indices, bans, a 32-bit hash per player, times, duration, outcome, rank counts and crawl source. It also checks every row for duplicate players, duplicate champions, banned-and-picked champions and malformed ban lists. The pass took 300 seconds.
- `analyze_games.py`, `analyze_players.py`, `followups.py`, `followup_leak.py` and `spread.py` run on those arrays. Their output is in `outputs/feasibility_audit/*.log`.
- Run every script with `PYTHONHASHSEED=0` so player hashes match across processes. For example: `PYTHONHASHSEED=0 .venv\Scripts\python scripts\feasibility_audit\extract.py data\collector\drafts.sqlite <outdir>`, then `... analyze_games.py <outdir>`.
- "Export-eligible" means 15 minutes or longer, matching `MIN_EXPORT_DURATION_SECONDS`. All analyses except the coverage counts use export-eligible games.

**What "signal SD" means in this report.** For a group of cells (for example, all top-vs-top champion pairs in one patch), the observed win rates vary for two reasons: true differences and binomial noise. The method-of-moments estimate subtracts the expected noise, `p(1-p)/n`, from the observed squared deviations. What remains estimates the variance of the true effects. Pair deviations are measured against what the two champions' marginal win rates predict, so a pair SD measures interaction beyond individual strength. "Pick-weighted" means the average is weighted by games, so it describes a typical game rather than a typical cell. Only meta cells count, meaning at least 1% of the role's picks in that patch. Patches 16.19-16.22 are used.

**Limits of these estimates.** They measure associations, not causal effects. A pair deviation also absorbs anything correlated with picking that pair, such as player skill, duo partners or rank mix. That is why §3.4 also tests whether the deviations predict held-out games.

---

## 3. What the data contains

### 3.1 Size, quality and coverage

| Fact | Value |
|---|---|
| Games (unique `match_id`) | 11,615,690 |
| Export-eligible (≥ 15 min) | 11,450,376 (98.6%) |
| Integrity failures (duplicate player, duplicate champion, banned and picked, malformed bans) | 0 in every row |
| Date range | 2026-09-24 to 2026-11-23 (61 days) |
| Median duration | 28.8 min (5th to 95th percentile: 15.7 to 39.6 min) |
| Blue-side win rate | 50.28% ± 0.03% (95% CI). The old 110k dataset had about 49%. |
| Distinct champions picked | 173 |
| Collection lag (stored minus played) | median 8.7 days, 95th percentile 36.6 days |

**Patch coverage.** Four complete patches, one partial.

| Patch | Games | Dates | Emerald-crawled share |
|---|---|---|---|
| 16.19 | 3,304,169 | 09-24 to 10-07 | 36% |
| 16.20 | 3,356,418 | 10-06 to 10-21 | 36% |
| 16.21 | 2,751,418 | 10-20 to 11-04 | 32% |
| 16.22 | 1,900,161 | 11-03 to 11-18 | 27% |
| 16.23 | 303,524 | 11-17 to 11-23 (first 6 days only) | 4% |

**Collection is not uniform over time.** Weekly volume falls steadily for both collectors. Diamond+-crawled games went from 1.17M in the first week to 0.59M in the last full week. Emerald-crawled games went from 0.63M to 0.18M. The cause is not established. Candidates are the crawl backlog (the median game was stored 8.7 days after it was played), key-expiry pauses, and the Emerald pack ending on 11-19. Two consequences follow. Daily game counts do not measure how many games were played. Any time-series analysis must use within-day shares, not volumes.

**Regional coverage.** 13 platforms in 4 routing regions: EUROPE 31.3%, ASIA 26.8%, AMERICAS 21.6%, SEA 20.3%. The largest platforms are KR (24.1%), EUW1 (19.8%), VN2 (13.6%), NA1 (11.9%) and EUN1 (7.6%). Every other platform is under 5%. ME1 (151 games) and RU (35) are incidental. Each routing region gets the same request budget (overview §4.2), so these shares reflect the collector, not each server's player count.

**Side advantage differs by server.** Blue wins 49.5% on EUW1 (± 0.07%) but 51.4% on VN2 (± 0.08%) and 51.8% on JP1 (± 0.18%). Blue also wins 50.7% in lobbies with 0 to 2 Diamond+ players and 49.7% with 8 to 10. A model needs a side term per region and rank, not one global constant.

### 3.2 Rank composition: most games are not Diamond+ lobbies

`n_diamond_plus` counts how many of the 10 players were on the Diamond+ roster at collection time.

| Diamond+ players in the lobby | 0 | 1 | 2 | 3-5 | 6-7 | 8-10 |
|---|---|---|---|---|---|---|
| Games | 3.30M | 2.15M | 0.85M | 1.34M | 0.83M | 3.15M |

- 54% of games have 0 to 2 Diamond+ players. Most of those are the Emerald pack (3.30M games with zero). Another 1.97M are Diamond+-crawled games where the crawled player was the only Diamond+ player.
- Only 27% are "Diamond+ lobbies" with 8 or more.
- No game has per-player rank at the time it was played. `roster` keeps one current row per player (924k Diamond, 107k Master, 6.7k Grandmaster, 2.8k Challenger) and overwrites it on each refresh.

### 3.3 Champions and bans

- **Meta size.** About 200 (role, champion) cells per patch have at least 1% of their role's picks: top 49-50, jungle 45-46, mid 40-42, ADC 27-29, support 38-39.
- **Single-champion sample sizes are large.** In 16.19 the median meta cell has 117,000 games and the 5th percentile has 40,000. Champion strength per patch is effectively known with no sampling noise.
- **Flex picks.** 60 champions have at least 15% of their picks in two or more roles. 5.3% of all picks are in a role that holds under 10% of that champion's picks. Roles come from Riot's `teamPosition`, which can be wrong.
- **Champion strength spread, pick-weighted.** The true SD of meta champions' win rates within a role is 1.1 (top) to 1.5 pp (ADC). Unweighted, with off-role cells included, it is 3 to 7 pp, because rare off-role picks are extreme.
- **Bans.** 9.47 of 10 ban slots are used on average, and 61.5% of games use all 10. In 34.8% of games both teams ban the same champion, which wastes a ban. The most-banned champions draw 0.25 to 0.33 bans per game, counting a champion banned by both teams twice. Bans are stored in `pickTurn` order per team, but nothing links a ban to a player or role.

### 3.4 Pair interactions: real, predictive, and now large enough to estimate

**Signal per pair group.** This table gives the pick-weighted true SD of pair effects beyond champion strength, in percentage points of win rate. `n50` is the number of games at which a single pair's estimate is half signal and half noise (`0.25 / tau²`). "Meta cells per patch" counts pairs of meta champions with at least 100 games.

| Group | Pairs | SD (pp) | n50 (games) | Meta cells per patch |
|---|---|---|---|---|
| Lane matchup | top vs top | 2.09 | ~570 | 1,187 |
| Lane matchup | mid vs mid | 1.78 | ~790 | 820 |
| Lane matchup | sup vs sup | 1.33 | ~1,400 | 712 |
| Lane matchup | jg vs jg | 1.27 | ~1,550 | 1,012 |
| Lane matchup | adc vs adc | 1.13 | ~1,950 | 371 |
| Cross-role enemy | adc vs enemy sup | 1.23 | ~1,650 | 1,060 |
| Cross-role enemy | jg vs enemy mid, jg vs enemy sup | 0.97-1.03 | ~2,500 | 1,700-1,900 |
| Cross-role enemy | other 7 role pairs | 0.59-0.86 | 3,400-7,200 | 1,100-2,200 |
| Ally synergy | adc + sup | 1.27 | ~1,550 | 1,059 |
| Ally synergy | jg + mid | 0.86 | ~3,400 | 1,858 |
| Ally synergy | other 8 role pairs | 0.39-0.60 | 7,000-16,000 | 1,100-2,200 |

How to read it:

- **Within one patch, lane matchups are estimable.** 70% to 89% of lane-pair occurrences fall in cells with at least 1,000 games. 72% to 89% fall in cells above `n50`.
- **Most cross-role and ally pairs are not estimable cell by cell inside one patch.** Leaving out the two ADC+support groups, the share of occurrences above `n50` ranges from 0% (ally top+support) to 73% (enemy jungle vs ADC), with a median near 45%. They need a shared low-rank model (factorization machine or embeddings) or pooling across patches.
- **The smallest groups set a floor.** Ally top+ADC (0.39 pp) and top+support (0.43 pp) have no obvious mechanism. Their SD likely shows how much any pair deviation absorbs from confounders such as player type and rank mix. Treat values near this floor as unproven.
- **The ally ADC+support figure is partly duo queue.** 11.7% of ADC+support slots belong to two players seen together on the same team at least 5 times (§3.6).

**Does pair information predict held-out games?** The counting-only learning curve answers this. Strength is per-patch shrunk role-champion win rates. The pair model adds empirical-Bayes shrunk residuals for all 35 role-pair groups. One slope is fitted on a validation split. The test set has 2.86M games, and the split is random within patches, as in overview §5. Values are test log-loss improvement over the constant model, ×10⁻³, ± 1.96 SE.

| Training games | Strength | + 5 lane matchups | + all 35 pair groups | Pair gain over strength |
|---|---|---|---|---|
| 100,000 | 1.70 | 1.72 | 1.74 | +0.03 ± 0.01 |
| 250,000 | 2.62 | 2.76 | 2.84 | +0.22 ± 0.01 |
| 500,000 | 3.29 | 3.63 | 3.81 | +0.52 ± 0.02 |
| 1,000,000 | 3.90 | 4.52 | 5.00 | +1.10 ± 0.04 |
| 2,000,000 | 4.39 | 5.36 | 6.22 | +1.82 ± 0.06 |
| 4,000,000 | 4.73 | 6.10 | 7.47 | +2.74 ± 0.08 |
| 7,786,069 | 4.94 | 6.68 | 8.62 | +3.68 ± 0.10 |

- **Strength is nearly saturated.** It gains only 0.2 ×10⁻³ from 4M to 7.8M games.
- **The pair gain grows by about 0.7 to 0.9 ×10⁻³ per doubling of training data and is still growing at 7.8M games.** The 110k-game result in the overview ("nothing beats the tier list") was a sample-size result, not a property of drafts.
- **From 4M games on, the fitted slopes are 0.97 to 1.02.** The pair terms are not over-counted.

**Leakage checks.** The same players appear in training and test games. A pair cell could memorize a duo or a one-trick's personal win rate instead of a champion interaction.

| Check | Pair gain (×10⁻³) |
|---|---|
| 4M training games, all pair cells with ≥ 50 games | +2.72 ± 0.08 |
| Same, pair cells restricted to ≥ 1,000 games (no single player is a meaningful share) | +1.97 ± 0.07 |
| Same, pair cells restricted to ≥ 5,000 games | +0.35 ± 0.03 |
| Train on 16.19-16.21 pooled (9.3M games), test on 16.22 | +5.88 ± 0.16 (strength 4.50, + pairs 10.38) |

72% of the gain survives with only large cells. Pair effects also transfer across patches: pooling three earlier patches predicts a later one better than per-patch tables do. Players overlap across patches too, so neither check is player-disjoint. Running a player-disjoint test is the first task in the roadmap (§7).

**How often is the draft lopsided?** This is the share of held-out games where the model's favourite is at or above each threshold. Calibration holds in every tail bin listed in `outputs/feasibility_audit/spread.log`.

| Model (7.8M training games) | Favourite ≥ 55% | ≥ 60% | ≥ 65% | ≥ 70% |
|---|---|---|---|---|
| Strength only | 29.6% | 4.9% | 0.6% | 0.06% |
| Strength + pairs | 44.2% | 12.5% | 2.2% | 0.25% |

These are lower bounds on how much draft matters, because a better model would separate more games. They are also observational. "60-40" means games with this draft won 60% of the time, which includes who tends to pick it.

### 3.5 Rank: draft signal does not grow with lobby rank

These are equal-size subsamples (815k games each), with the strength-only counting model averaged over 3 seeds. The SE per seed is about 0.2 ×10⁻³.

| Lobby (Diamond+ players) | Improvement over constant (×10⁻³) | Champion-strength SD |
|---|---|---|
| 0-2 | 4.16 | 2.44 pp |
| 3-5 | 3.32 | 2.39 pp |
| 6-7 | 3.30 | 2.37 pp |
| 8-10 | 3.04 | 2.26 pp |

Champion win rates agree strongly across rank groups. After correcting for split-half reliability (0.74 and 0.79), the correlation between lobbies with 8+ Diamond+ players and lobbies with 0-2 is 0.89. Lobby rank is confounded with region and crawl source: the 0-2 bucket is mostly Emerald-crawled, and blue wins 50.7% there. A clean rank analysis needs per-player rank at game time (§6).

### 3.6 Players and histories

Players are identified by a 32-bit hash of the PUUID. About 6,000 hash collisions are expected among 7.4M players, which is negligible.

| Fact | Value |
|---|---|
| Unique players | 7,378,095 |
| Crawled players (complete histories since 2026-09-24) | 440,237 in the data, 31.5% of appearances |
| Incidental players (seen only next to crawled players) | 6,937,858, 68.5% of appearances |
| Games per crawled player | median 48, 90th percentile 206, 99th percentile 434 |
| Games per incidental player | median 4, 90th percentile 28 |
| Crawled players' active span | median 46 days. 140k played in all 5 patches, 51k in only 1. |
| (player, champion) pairs | 40.65M. ≥ 20 games: 690k. ≥ 50: 158k. ≥ 100: 41k. ≥ 200: 6,796. Max 813. |
| Appearances on a champion the player plays ≥ 20, ≥ 50, ≥ 100 times in the window | 26.1%, 12.5%, 5.6% |
| Players per champion with ≥ 100 in-window games on it | median 218, 10th percentile 82 |
| New-champion pickups observed (crawled player, ≥ 20 earlier games, first game on the champion ≥ 14 days in, then ≥ 20 games on it) | 21,310 in total. Median 98 per champion, 10th percentile 41. |
| Crawled players with ≥ 100 games and ≥ 2 champions at ≥ 20 games each | 71,504 |

**Crawled players are selected by their outcomes.** `roster` is the current Diamond+ ladder, so a player enters the crawl because they reached Diamond. Their backfilled games are disproportionately the winning run that got them there. Crawled players win 51.7% of their games and incidental players win 49.2%. Crawled players' win rate also falls with games played, from 53.3% in their first observed game to 50.4% after 200. That is the pattern of players climbing into Diamond and then settling. This is the main threat to direction 3. It also means that "is this a crawled player" leaks the outcome into any player-aware model.

**The raw learning curve is confounded.** For crawled players, the win rate rises with prior in-window games on the same champion: 50.0% at 0, 51.5% at 3-4, 52.6% at 10-19, 53.2% at 20-49. It then falls to 51.9% at 200 or more. This mixes real learning with three biases. First, left-censoring: a "first" game in the window may be a player's 300th lifetime game on that champion. Second, the climb selection above. Third, stopping rules: players drop champions after losses, so survivors look better.

**One-tricks.** Define a one-trick as a player with at least 30 in-window games and at least 60% of them on one champion. One-tricks account for 9.2% of appearances and win 53.5%, against 49.7% for everyone else. For champions with at least 20k games, removing one-trick games changes the champion's win rate by 0.41 pp on average and by up to 1.42 pp (Nunu). Udyr, Briar, Fiddlesticks, Singed and Kled have the highest one-trick shares, 28% to 31%. Across champions, one-trick share and win-rate inflation correlate at 0.83. The definition uses the whole window, including games after the one being described, so this is descriptive only.

**Duo queue is detectable and matters.** 799,467 same-team player pairs appear together at least 5 times. The baseline is opposite-team pairs, which no one chooses: only 63,611 of those reach 5. So most repeated same-team pairs are premades. They are most common in ADC+support (11.7% of slots) and jungle+mid (6.8%). When only blue has a repeated pair, blue wins 53.0%. When only red has one, blue wins 47.9%. Part of that gap is the crawl selection above, because crawled players are the ones with many games. Match-v5 has no premade flag, so this repeated-pair proxy is the only handle on duos.

### 3.7 Meta dynamics in 61 days

- **Win rates persist within a patch.** First-half and second-half win rates of the same (role, champion) correlate at 0.87 to 0.91 for cells with at least 500 games in each half.
- **Players respond weakly to win rates.** First-half win rate vs the change in log pick rate correlates at −0.04, 0.16, 0.18 and 0.21 in the four complete patches. The SE is about 0.045 for roughly 500 cells.
- **Pick rates are very sticky across patch boundaries.** The log pick-rate correlation across the boundary is 0.997 to 0.998. Win-rate correlation across the boundary is 0.87 to 0.91.
- **Regions agree on what to pick.** Log pick-rate correlation is 0.99 between Americas and Europe and 0.92 to 0.95 for pairs involving Asia or SEA. Win-rate agreement is 0.66 to 0.82, but that is limited by noise at 300 or more games per regional cell.
- **Daily regional samples are thin.** A champion with a 3% pick rate in its role gets 1,200 to 2,000 games a day per region at median volume. A daily win rate per region therefore has an SE of 1.1 to 1.4 pp.

---

## 4. Problems that cut across every direction

**No pick order.** Match-v5 gives ban `pickTurn` but no pick sequence. The collector sorts participants into role order and stores no participant index (`team_by_role` in `scripts/collect_drafts.py`). So nobody can tell which picks were blind and which were counterpicks. Participant order within a team plausibly follows champion-select order in ranked, but that is unverified. Pick-order swaps between teammates would break it. Store `participantId` order from now on (§6), and check it against the League client's champion-select data for a few dozen of your own games.

**Champion choice is a decision, not a treatment.** Observed win rates mix the champion's effect with who picks it and why. Comfortable players pick their mains. Last-pickers counterpick knowingly. Duos pick together. Every "pick X gives you Y%" statement assumes you play X like the average person who chose it in that situation. Without randomization or a credible natural experiment, the recommender's claims stay associational. §9 suggests an off-policy evaluation to bound this.

**The sample is selected.**

- Crawled players were selected by their current rank (§3.6).
- Active players are crawled first.
- Each region gets the same budget regardless of its size.
- Recent weeks are under-collected (§3.1).

Draft models are fairly robust to this, because both teams come from the same games. Player-level, time-series and population-level claims ("champion X is played 3% of the time in Europe") are not robust. Store the crawl source so sampling weights can be computed (§6).

**Temporal leakage.**

- The within-patch random split suits the live recommender (overview §5) but gives optimistic results for patch-day performance and forecasting.
- Player features must use only games before the predicted game.
- A mastery snapshot taken after a game contains that game, which is a weak version of the original leak (overview §3).
- One-trick status defined on the full window is a leak.
- Forecasting needs strict as-of-date snapshots for every input.

**Players appear on both sides of every split.** A player-aware model evaluated on a random game split overstates how well it generalizes to a new user. Use a player-hash holdout for player-aware models: test only on games whose relevant player is in the holdout set, and train on games without them.

**Multiple comparisons.** There are about 370 to 2,200 meta cells per pair group per patch, across 35 groups. Any "this matchup is a counter" list needs hierarchical shrinkage and FDR control, or it will be mostly noise near `n50`.

**Patch drift.** Strength changes per patch. Pair effects transfer across patches well enough that pooling helps (§3.4). The 61-day window cannot show how fast they decay over many patches.

**Compute and environment.**

- The RTX 3060 (12 GB) is more than enough for every model discussed. 11.6M drafts take 116 MB as `uint8` champion indices, so the whole training set fits in GPU memory.
- The project's `.venv` has `torch 2.14.1+cpu`, and `torch.cuda.is_available()` returns `False`. Install a CUDA build first.
- The real limits are system RAM and disk. RAM is 16 GB, with about 2 GB free during this audit. Disk has 57 GB free and the database is 16.8 GB.
- A CSV export plus pandas will not scale to 11M rows on this machine. Neither will a scikit-learn sparse matrix with pair columns, which needs an estimated 10 GB. Train from memory-mapped arrays, like `extract.py` writes, with PyTorch on the GPU.

---

## 5. Assessment of each direction

### Direction 4. Quantifying how much draft matters (rank 1)

**What the data supports.** Everything except the player-proficiency term. Side, strength, lane matchups, cross-role enemy pairs and ally synergies all have enough data (§3.4), and their contributions can be measured by held-out log loss. The scaling ladder from 100k to 10M games is possible with 11.45M export-eligible games. The counting-only curve shows the decisive regime starts around 500k to 1M.

**Missing data.**

- Pick order, which is needed to measure counterpick value as distinct from matchup value.
- Per-player rank at game time, for the rank question.
- Proficiency, which is weak until direction 3's data exists.

**Approach.**

1. Build a ladder of nested symmetric models. Each one keeps the `score = side + h(blue, red) − h(red, blue)` form from overview §6.0 and warm-starts from the previous one:
   - side by region and rank
   - strength per role and patch
   - plus lane matchups
   - plus cross-role enemy pairs
   - plus ally pairs
   - a factorization machine with k from 8 to 32
   - a transformer over the 10 picks for higher-order effects
2. Report each step's gain with bootstrap CIs at 100k, 250k, 500k, 1M, 2M, 5M and 10M games, under three splits: within-patch, cross-patch forward, and player-disjoint.
3. Decompose by role pair to answer "which roles benefit most from counterpicking". The early evidence points to top and mid lane matchups (2.1 and 1.8 pp) and the ADC vs enemy support cross-role pair.
4. Report the distribution of predicted favourites (the 60-40 question) for each model.

**Compute.** The FM and transformer at this scale are a few minutes per epoch on the 3060. That is an estimate, not a measurement: about 11M games per epoch at batch 4,096 for a model under 1M parameters. The full scaling ladder with 3 seeds is about one to two days of GPU time, also an estimate.

**Statistical risks.**

- The estimates are associational.
- Rank is only known per lobby.
- The ally "synergy" estimate partly measures duos.
- The higher-order term will be small and hard to separate from noise.

Present higher-order gains only with player-disjoint CIs.

**Verdict.** The best fit between question and data, with a result already visible. It is publishable as a careful quantitative study. It also produces the value network that directions 1, 2 and 5 reuse.

### Direction 1. AI drafting engine (rank 2)

**What the data supports.**

- **A value network V(draft, context) → P(win).** Yes, from direction 4.
- **A policy network π(champion | role, visible picks and bans).** Yes, but order-agnostic. You can learn "which champion fills this role given the other nine picks and the bans" (masked-slot training over 11M drafts). You cannot learn "what does red pick third given blue's first pick" without pick order.
- **Ban evaluation.** Partly. Bans and ban rates exist (§3.3). Which player banned, and in which order relative to picks, does not.

**Missing data.**

- Pick order. Start storing participant order now (§6).
- Enemy role assignment during champion select. 60 flex champions make this a real inference problem.
- Proficiency, for personalization.

**Approach.**

1. Ship an order-agnostic policy plus value model first. It already supports ranking candidates for a slot, "blind pick" evaluation (the expected value of a candidate averaged over π's distribution of the enemy laner), and draft review (the gap between the chosen pick and the best candidate).
2. Add expectimax search over the standard solo-queue pick order (B1, R1-R2, B2-B3, R3-R4, B4-B5, R5) with roles assigned by π. A depth-4 search keeping the top 8 candidates per step is 4,096 leaves, which takes milliseconds on GPU.
3. Treat MCTS as unnecessary until a value model shows enough interaction structure to reward deep search.
4. Add bans as a pre-search step: the value of removing champion c is the change in expected V under π's distribution with c masked.

**Compute.** Trivial at inference. Policy training costs the same as the value model.

**Statistical risks.**

- **The policy imitates the population.** Its "likely enemy response" means "what people pick", not "what a strong opponent picks". That is the right opponent model for solo queue.
- **"Suboptimal pick" labels rest on associational V.** A pick the model calls a 3 pp mistake may be the player's comfort pick, which the model cannot see.
- **The model's best-vs-actual gaps are upper bounds** (overview §7.4, §10).
- **Evaluating whether recommendations work needs off-policy methods** (§9).

**Verdict.** The most useful direction in practice and the natural product of this project. It is limited by pick order and causal validity, not by sample size. Build it directly on direction 4's models.

### Direction 2. Champion representation learning (rank 3)

**What the data supports.** Three independent embedding sources are available now:

- **Outcome-based embeddings.** These are the FM or transformer champion vectors from directions 1 and 4. The pair signal is real (§3.4), so these embeddings are now identifiable rather than noise. Their strength is matchup and synergy structure, such as "beats tanks" or "needs engage".
- **Draft co-occurrence embeddings.** Who is picked with and against whom, across 11M drafts, analogous to word2vec. This signal is strong, but it mostly encodes role and pick context.
- **Player-pool embeddings.** These come from 40.65M (player, champion) pairs. "People who play Syndra also play Orianna" tracks kit similarity closely. This is the most likely source of recognizable archetypes such as control mages, enchanters and divers.

**Missing data.**

- No per-game playstyle signal (damage, gold share, vision, CC). The §6 fields would ground embeddings in what champions do, not only whether they win.
- No ability data, which is intended for this study.
- Only 5 patches, so "evolution across patches" means 4 transitions.

**Approach.**

1. Train the three embedding types.
2. Align them with Procrustes.
3. Visualize with UMAP. `umap-learn` is not installed, and 173 points take seconds.
4. Test whether embeddings encode more than popularity and win rate. Probe the hand labels in `src/champion_labels.py` from embeddings after regressing out pick rate and win rate. Compare against a baseline embedding built only from those two scalars.
5. Find unintuitive neighbours: pairs that are close in outcome space but far apart in player-pool space.

**Compute.** Trivial.

**Statistical risks.**

- **Embeddings are not identifiable up to rotation.** Compare neighbourhoods, not coordinates.
- **Cluster stories are easy to over-read.** Use bootstrap stability of nearest neighbours.
- **Per-patch embeddings are noisy.** Pool patches with a per-patch offset rather than fitting each patch separately.

**Verdict.** High research interest at low cost, because most of the work comes free with directions 4 and 1. Its practical value is low by itself.

### Direction 3. Champion mastery modelling (rank 4 now, rising as data accumulates)

**What the data supports now.** Not much.

- The window is 61 days.
- Only 6,796 player-champion pairs have at least 200 in-window games, and 41k have at least 100.
- Pre-window experience is unknown, which is left-censoring.
- The crawled players with complete histories were selected by climbing (§3.6).
- Only 21,310 clean "pickup" episodes exist, a median of 98 per champion.
- Pooled learning curves up to about 50 games are estimable but confounded. Per-champion curves and "200-game Syndra vs 15-game counterpick" are not answerable from this data.

**Missing data.**

- **Long-run proficiency.** The champion-mastery API provides points and last-play time per champion. Snapshots must be time-stamped and taken before the games they describe.
- **Rank at game time.** Use append-only daily roster snapshots.
- **A longer window**, at least 6 months.
- **Crawl provenance**, to model the selection.

**Approach.** Once that data exists:

1. Fit a hierarchical model of win probability with player random effects and champion-specific experience curves. Use monotone splines in log prior games, shrunk toward a pooled curve, plus mastery points.
2. Estimate within-player comparisons (fixed effects), which remove stable skill.
3. Run event studies around pickups.
4. Measure transfer: does experience on a direction-2 neighbour shorten a new champion's curve?
5. Answer "main into bad matchup vs fresh counterpick" by comparing the proficiency gap against lane matchup SDs of 1.1 to 2.1 pp. A 2-SD bad matchup costs roughly 3 to 4 pp. The raw proficiency gradient from 0 to 20-49 prior games is about 3 pp, but it is confounded. Both are the same order of magnitude, so the answer will depend on the champion.

**Compute.** Player effects for 7.4M players are 7.4M × 16 floats, about 470 MB. That fits on the GPU. Only about 1.35M players have at least 20 games.

**Statistical risks.** This direction carries the most risk:

- selection on climbing
- stopping-rule survivorship
- left-censoring
- time-varying form, such as tilt and streaks
- leakage from post-game snapshots

One-trick effects on champion win rates are measurable descriptively now (0.41 pp on average, up to 1.4 pp). Causal claims are not.

**Verdict.** High value and high potential, but bottlenecked by calendar time and missing fields, not by modelling. Start collecting immediately (§6) and revisit after about 3 to 6 months.

### Direction 5. Champion pool optimization (rank 5)

**What the data supports.** The opponent distribution (pick rates per role and patch), ban rates, and the value model. Learning costs and proficiency need direction 3.

**Approach.**

1. Define pool value as the expected V over enemy drafts sampled from π.
2. Account for the pool member being banned, using ban rates.
3. Account for blind vs counter position. This needs an assumed pick order until real order data exists.
4. Search. Exhaustive search covers 3- and 4-champion pools for one role (about 40 to 50 meta champions, so 19,600 and about 230,000 pools). Greedy search exploits diminishing returns for "best next champion".

**Back-of-envelope result (not measured).** A 3-champion pool used only when counterpicking gains about the expected maximum of 3 draws from the lane-matchup distribution. That is about 0.85 SD, or 1 to 1.8 pp, and only in the games where you pick after your lane opponent. The one-trick advantage in §3.6 is 3.8 pp, though confounded. So without proficiency data, a pool optimizer will mostly recommend matchup flexibility that proficiency costs may cancel. The direction becomes meaningful only after direction 3.

**Compute.** About 230,000 pools × 1,000 sampled drafts × 4 options is under 10⁹ small-network evaluations. That is minutes on the GPU (an estimate).

**Verdict.** A good application once the value model, policy and proficiency curves exist. On its own it is a thin study. Prototype it with strength and matchups only, and label the results "ignoring proficiency".

### Direction 6. Meta evolution (rank 6)

**What the data supports now.**

- 4 complete patch transitions and 61 days.
- Daily regional win-rate SE of 1.1 to 1.4 pp for a typical champion.
- Collection volume that falls over time (§3.1).
- Regions pick almost identically (r = 0.93 to 0.99), so differences in adoption timing will be small and hard to time.
- The one measurable effect is a weak within-patch response of pick rate to first-half win rate (r ≈ 0.16 to 0.21).

**Missing data.**

- Months of continuous, uniformly sampled collection.
- Patch notes as covariates (buffs and nerfs per champion), parsed from Riot's patch notes or Data Dragon diffs.
- Patch-day coverage.
- Pro-play data, if "discovery" is meant to include pro influence.

**Approach (later).**

1. Hierarchical state-space models of pick share and win rate per (region, role, champion).
2. Lead-lag between regions estimated from many adoption events, not single ones.
3. Strict as-of-date backtests of "pick undervalued champions" strategies, with the off-policy caveats of direction 1.

**Verdict.** Interesting, but the current data cannot support it. Revisit after 6 or more months of collection.

---

## 6. Data to begin collecting now

Ordered by value per cost. The first three add no API calls, because the collector already downloads the full match JSON and the full ladder.

1. **Participant order per team.** Store each player's `participantId` (or its index in `info.participants`) next to the role-ordered columns. This is the likely pick-order proxy for direction 1. Verify it against the League client for your own games. Cost: 10 small integers per game.
2. **Per-player fields from the match JSON, compact.** These are all in the match JSON the collector already fetches. Verify exact field names against a live response.
   - `individualPosition` alongside `teamPosition`
   - summoner spells
   - keystone, primary and secondary rune trees
   - kills, deaths, assists
   - `totalDamageDealtToChampions`, gold, CS, vision score
   - `champLevel`, `summonerLevel`
   - surrender flags
   - the `challenges` laning fields: `laningPhaseGoldExpAdvantage`, `earlyLaningPhaseGoldExpAdvantage`, `maxCsAdvantageOnLaneOpponent`

   Laning outcomes are a much less noisy target than the game result for lane matchups, which helps direction 4. Performance profiles ground direction 2. Disk cost is about 100 to 200 bytes per player if stored as packed integers (an estimate). That is 1 to 2 KB per game, or about 11 to 23 GB per 11M games. Disk has 57 GB free, so use a compact separate table or file, not JSON text.
3. **Append-only rank history.** Keep each daily ladder download as `(date, platform, puuid, tier, division, lp, wins, losses)` instead of overwriting `roster`. This gives rank at game time for Diamond+ players and shows when each player entered the crawl, which is needed to model the climb selection. Cost: about 1M rows a day, roughly 30 to 50 MB a day uncompressed (an estimate).
4. **Crawl provenance.** For each stored match, record the crawled player whose match list surfaced it, and that player's tier at crawl time. This enables sampling weights. Cost: one more column.
5. **Champion-mastery snapshots.** Call `champion-mastery-v4` by PUUID for crawled players, weekly, with a timestamp. This endpoint uses the platform rate limit, separate from match-v5, so it does not slow match collection. It costs about 500k calls per sweep across 13 platforms. Use only snapshots taken before a game as features for that game. This is the main input for direction 3.
6. **Continuous collection with a personal key.** A personal key removes the daily renewal (overview gap 15). Months of uninterrupted data drive directions 3 and 6. Keep the 14-day lookback so patch days are covered.
7. **Patch-note covariates.** A per-patch table of champions buffed, nerfed or reworked, from patch notes or Data Dragon diffs. This needs no Riot API quota.

Not recommended broadly: the match timeline endpoint (gold at 10 and 15 minutes). It costs one extra match-v5 call per game, which halves throughput. Item 2 covers most of what it gives. If needed, sample it for about 5% of games.

---

## 7. Roadmap

Every step ends in a check that can be rerun, and the steps run in this order.

| Phase | Weeks | Work | Ends with |
|---|---|---|---|
| 0 | 0-1 | Collector changes from §6 items 1-4, restart with a personal key, CUDA PyTorch, a memmap data layer (generalize `extract.py`), and a split registry: within-patch, cross-patch forward, player-hash holdout. | New fields present in fresh rows. Extract and split tests pass. |
| 1 | 1-4 | Direction 4. Player-disjoint leakage test of the pair gain, then the nested model ladder at 100k to 10M, decomposition by role pair, draft spread, rank and region analysis with caveats. | A results section replacing overview §7, and value model v1. |
| 2 | 3-8 | Direction 1. Order-agnostic policy network, recommender with per-candidate uncertainty, ban evaluation, expectimax over the standard pick order, draft review. Validate participant order as pick order. | `recommend.py` backed by V and π. Off-policy evaluation report (§9). |
| 3 | 4-8 (parallel) | Direction 2 on the embeddings from phases 1 and 2, plus player-pool embeddings. UMAP, probes against `src/champion_labels.py`, neighbour stability. | A short analysis note with figures. |
| 4 | Month 3-6 | Direction 3 once mastery snapshots and rank history cover about 3 months. Then personalization in direction 1 and direction 5. | Learning-curve estimates with player-disjoint CIs. Pool optimizer v1. |
| 5 | Month 6+ | Direction 6 with patch-note covariates and as-of-date backtests. | Backtest report. |

---

## 8. Integrating the directions into one project

The directions share most of their machinery. Build these once and reuse them:

- **Data layer.** Use one extractor from SQLite to typed memory-mapped arrays (as in `extract.py`), plus a side table for the new per-player fields. Every model and analysis reads from it. No CSV round-trips.
- **Split and evaluation registry.** Define named splits (within-patch, cross-patch forward, player-hash holdout, as-of-date for forecasting), the common metrics (log-loss improvement with bootstrap CIs, calibration including tails), and leakage tests that every model must pass.
- **Shared champion representation.** Per-(champion, role) strength and an embedding vector, with per-patch offsets. The value net, the policy net and direction 2 all train or read the same tables.
- **Value network V.** Symmetric score with strength, pair (FM) and transformer terms. Context inputs are side by region and rank, patch, and later proficiency features. Direction 4 is the study of V's ablations.
- **Policy network π.** Masked-slot model over picks and bans. It is the opponent model for search, pool optimization and ban evaluation, and a source of co-occurrence embeddings for direction 2.
- **Player model.** Time-indexed proficiency features (prior games, mastery snapshot, role comfort) computed strictly from the past. It feeds V for personalization (directions 1 and 5) and is the object of study in direction 3.
- **Planner.** Expectimax using π and V. It powers recommendations, blind-pick evaluation, ban evaluation, draft review and pool optimization (direction 5 is the planner run over many sampled drafts).
- **Meta monitor.** Daily within-day shares per region from the same data layer, with as-of-date snapshots. It is direction 6, and it also tells the live tool when its training data is stale.

---

## 9. Additional research ideas

1. **Duo-aware draft and synergy estimates.** Repeated same-team pairs outnumber the opposite-team baseline by 12.6 to 1 at 5 or more games together. Teams with a detected duo win about 2.5 pp more (§3.6). Separate coordination from champion synergy, especially for ADC+support and jungle+mid, and add a duo indicator to V. This is cheap with the current data, and it corrects a known bias in direction 4's synergy terms.
2. **Role comfort and autofill cost.** Players' role distributions are visible in their histories. Measure the win-rate cost of playing off one's main role, and which champions limit that cost ("safe autofill picks"). The data is available now for 440k crawled players. It is useful for the tool and is the simplest proficiency signal for direction 3.
3. **Off-policy evaluation of recommendations.** Overview gap 11 asks whether following the model wins more games. Use π as the propensity model. Compare games where the actual pick matched V's top-k choice with games where it did not, using inverse-propensity or doubly robust estimators, and restrict to slots with real choice (π not concentrated on one champion). This does not prove causation, but it is the best available check that the recommender's advice beats the population's own choices.

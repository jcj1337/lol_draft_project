# Project overview

*Last updated 2026-12-16, after stage 1.2 (roadmap D-030 to D-037). This file describes the code and data in use now. The earlier models, the retired collector and the overview that described them are in [`legacy/README.md`](../legacy/README.md). Where `docs/FEASIBILITY_STUDY.md` or an older roadmap entry cites "overview §N", it means a section of that archived overview.*

## 1. What we are building

**League of Legends** is a 5-versus-5 online game. Before each ranked game, the two teams take turns picking **champions** (playable characters) in a phase called **champion select** or the **draft**. There are about 170 champions, and each player plays one of five **roles** (positions).

The goal is a drafting engine, analogous to a chess engine, that suggests picks and bans and explains why they make sense. [`ROADMAP.md`](ROADMAP.md) §1 states the goal and the plan. The engine starts from one question: how much does the draft decide a game? Q1 in the roadmap answers it.

## 2. The fixed dataset and its arrays

The dataset is the 11,615,690 games in `data/collector/drafts.sqlite`, played from 2026-09-24 to 2026-11-23 on patches 16.19 to 16.23. The file is marked read-only. Roadmap §2 lists what it contains and what it never will. Two collectors built it, and both are now retired. Sections 4.2 and 4.3 of [`legacy/README.md`](../legacy/README.md) describe how they worked.

Stage P0 turned it into one NumPy array per field, in `data/arrays/`, which is git-ignored:

- `python -m scripts.p0.build` reads the database once, read-only, and writes the arrays and `data/arrays/manifest.json`. The manifest records:
  - the SHA-256 of the database and of every array;
  - the code tables (champion, patch, platform, and so on);
  - the integrity counts;
  - the code version, as a git commit and a hash of each code file.
- `python -m scripts.p0.build --verify` recomputes every hash and reports any difference.
- `python -m scripts.p0.audit` checks the arrays against the feasibility counts and writes [`outputs/p0/audit.md`](../outputs/p0/audit.md). That report covers integrity, reproductions, a profile and the coverage of players' histories.
- [`src/dataset.py`](../src/dataset.py) opens any field as a read-only memory map, as `load("champ")`. Its `FIELDS` table documents every field and when its value became known. The five classes are:
  - `draft`, known when champion select ends;
  - `identity`, which players took part;
  - `result`, known only after the game;
  - `collected`, recorded by the collector days later;
  - `audit`, collector bookkeeping that is never a model input and loads only with `audit=True`.

Per-game arrays have one row per game in SQLite rowid order, which is collection order, not time order. `champ` and `player` are (N, 10) arrays with columns blue top, jungle, mid, ADC and support, then red in the same order. Players are dense integer ids. Id *k* is position *k* in `player_hash`, the sorted 64-bit BLAKE2b hashes of the PUUIDs. [`research/P0.md`](research/P0.md) walks one game from its SQLite row to the arrays.

## 3. Q1's selection and record

Stage 1.2 defined which games Q1 analyses and what its models read. It stores no new data file. [`src/selection.py`](../src/selection.py) applies one rule to the P0 arrays:

- `mask()` keeps every game that lasted at least 15 minutes (`duration >= 900`), 11,450,376 of the 11,615,690 games.
- `load()` returns a `Games` record over those games, in rowid order. Its four arrays take 142 MiB:
  - `champ`, the draft: ten champion codes, blue top to support, then red;
  - `platform` and `patch`, the context;
  - `blue_win`, the target.
- `FIELD_USE` gives every P0 field one use in Q1: input, target, rule, metadata or unused. Only `champ`, `platform` and `patch` are inputs. Metadata such as `player` and `game_creation` is for splits and diagnostics. Align it with the record through `mask()`, as `dataset.load("player")[mask()]`.
- `swap()` exchanges the teams and flips the outcome. Tests use it to check the encoding. No dataset stores swapped copies.
- `role_counts()` and `rare_role()` define rare-role picks: a pick whose role holds under 1% of the champion's picks in the selection. A conventional draft is a game with none.

`python -m scripts.q1_2.select` writes the selection manifest, [`outputs/q1_2/selection.md`](../outputs/q1_2/selection.md) and `selection.json`. It pins the selection with the SHA-256 of the P0 arrays it reads and of the selection mask. It reconciles the counts with the feasibility study and the P0 audit, and recomputes every number in the Q1.2 brief. [`research/Q1.2.md`](research/Q1.2.md) explains each choice and walks one game from the arrays to its record.

## 4. How to run everything

One-time setup, on Windows, from the project root:

```
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

| Task | Command |
|---|---|
| Build the arrays from the fixed dataset (about 10 minutes) | `.venv\Scripts\python -m scripts.p0.build` (`--force` to replace a build) |
| Check that the database and arrays are unchanged | `.venv\Scripts\python -m scripts.p0.build --verify` |
| Audit the arrays | `.venv\Scripts\python -m scripts.p0.audit` |
| Print one game from the database and from the arrays | `.venv\Scripts\python -m scripts.p0.show_game` |
| Apply Q1's selection and write its manifest (about 6 seconds) | `.venv\Scripts\python -m scripts.q1_2.select` |
| Run the tests, as CI does ([`CI.md`](CI.md)) | `.venv\Scripts\python -m unittest discover -s tests -t .` |
| Rerun the feasibility audit | `$env:PYTHONHASHSEED = "0"; .venv\Scripts\python scripts\feasibility_audit\extract.py data\collector\drafts.sqlite <outdir>`, then `analyze_games.py <outdir>` and the other analyses ([`FEASIBILITY_STUDY.md`](FEASIBILITY_STUDY.md) §2) |

## 5. Repository map

| Path | What it is |
|---|---|
| `src/` | Reusable library code. |
| `src/dataset.py` | The field registry and the loader for the P0 arrays (§2). The P0 manifest records its hash. |
| `src/selection.py` | Q1's selection rule, field uses, record, team swap and rare-role definition (§3). |
| `src/champion_labels.py` | Hand-made champion labels: class, damage type, range and scaling. Q2 uses them only as a held-out probe (roadmap §8). |
| `scripts/` | Entry points, one folder per stage, run as `python -m scripts.<stage>.<name>`. |
| `scripts/p0/` | Build, verify and audit the P0 arrays, and print one game. The P0 manifest records the hash of `build.py`. |
| `scripts/q1_2/` | Write the Q1 selection manifest. |
| `scripts/feasibility_audit/` | The read-only extraction and the analyses behind the feasibility study. |
| `tests/` | Unit and integration tests on synthetic data, local-only checks against the real data, and the check that active code never imports `legacy/` ([`CI.md`](CI.md)). |
| `outputs/p0/`, `outputs/q1_2/`, `outputs/feasibility_audit/` | Generated reports, manifests and logs. |
| `data/collector/` | The fixed dataset `drafts.sqlite` (read-only), the collector log and old CSV exports. Git-ignored. |
| `data/arrays/` | The P0 arrays and their manifest. Git-ignored. |
| `docs/` | The roadmap, this overview, the frozen feasibility study, the CI guide, and `research/`, which holds one brief and report per stage. |
| `.github/workflows/ci.yml`, `requirements-ci.txt` | Continuous integration and the packages it installs. |
| `.claude/skills/verify-lol-draft/` | Drives the command-line tools end to end against scratch data. |
| `legacy/` | Archived v1 and v2 models and the retired collector ([`legacy/README.md`](../legacy/README.md)). Active code never imports it. |

A new stage puts reusable code in `src/`, entry points in `scripts/<stage>/`, tests in `tests/`, generated reports in `outputs/<stage>/` and its brief and report in `docs/research/<stage>.md`.

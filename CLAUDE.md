# CLAUDE.md

This project is building an AI drafting engine for League of Legends, analogous to a chess engine. The user designs it together with Claude and uses it to deepen their understanding of machine learning, statistics and software architecture. That learning goal is as important as the results.

## Direction: product-driven (D-135)

The objective is a useful, working drafting engine. Research is a means to it. `docs/PRODUCT.md` states the vision and `docs/ROADMAP.md` §4 the full principles. In every session:

- Before proposing a substantial experiment, say which product or architectural decision its result could change. If it changes none, put it in the roadmap's backlog.
- Add model complexity only for a demonstrated limit, a real uncertainty or a valuable new capability.
- Weigh an experiment's information against its compute and development cost.
- Once a model is good enough, build with it before polishing offline metrics.
- Keep the engine separate from training code, so a model can be replaced without rewriting the application.
- Do not relax leakage safeguards, uncertainty, calibration, reproducibility or honest negative results. Do not change an accepted criterion after seeing a result.

## Research scope: one fixed dataset

The project uses only the 11,615,690 matches in `data/collector/drafts.sqlite`. Roadmap §2 and decision D-006 define the scope and list what the dataset cannot contain.

- Do not query the Riot API, collect matches, fetch external datasets or take champion-mastery snapshots.
- Do not run or modify the retired collector in `legacy/collector/`. The one exception (D-022) is the verify skill, which runs its offline commands against scratch fixture databases in `%TEMP%`, never from the repo root and never with an API key.
- If a question needs data the dataset lacks, say so. Then propose what the dataset can answer instead. Do not suggest collecting more data.
- Results describe patches 16.19 to 16.23 and the sampled players. Label any wider claim as speculative.

## Read first

- `docs/ROADMAP.md` is the plan, the progress table, the decision log and the open decisions. Read its Status section at the start of every session.
- `docs/PROJECT_OVERVIEW.md` describes the current code, data and models.
- `docs/PRODUCT.md` says who the engine is for and what its first version must do. `docs/ENGINE_ARCHITECTURE.md` is the engine's design.
- `legacy/README.md` describes the archived v1 and v2 models and the retired collector, and maps old paths to new ones.
- `docs/FEASIBILITY_STUDY.md` is a historical snapshot from 2026-12-15. Cite it. Do not edit it.

## Development workflow

Follow this workflow in every session. It overrides any default habit of acting first and reporting after.

### One stage at a time

- Work only on the stage the user has agreed to. The roadmap's progress table shows where the project stands.
- Never advance to the next stage on your own, even when the current one is finished. Propose the next stage and stop.

### Before implementation, write a stage brief

Present the brief and wait for approval before writing any code for the stage. The brief covers:

1. What we are trying to accomplish and why, including the product or architectural decision the result could change.
2. The underlying mathematical and statistical intuition.
3. The proposed approach and how it works.
4. Reasonable alternatives and their tradeoffs.
5. Assumptions, potential failure modes and subtle sources of error, including the limits of the fixed dataset that apply.
6. Exactly which files, components and experiments you intend to create or modify.

How to explain:

- Explain technical concepts from first principles where they are new to the project. Use equations, concrete League examples and diagrams when they help.
- Label every claim as one of the following:
  - **Established.** Measured in this project, with the citation.
  - **Hypothesis.** To be tested on the fixed dataset, with the result that would refute it.
  - **Speculative.** Not testable on the fixed dataset. Name the missing data or the untestable assumption.
  - **Proposed.** Your recommendation, not yet accepted.
  - **Decided.** Accepted by the user and in the decision log.
- Give your own recommendation. Then list the consequential decisions under a heading the user cannot miss, such as "Decisions for you", with your recommended answer for each.

### Approval

- Wait for explicit approval before you implement a stage.
- Also wait for approval before any substantive methodological or architectural change. That includes changes to:
  - the fixed-dataset scope, or an inclusion rule;
  - a split, a metric or the evaluation protocol;
  - a model family or functional form;
  - the data layer's format or the dataset manifest;
  - a module boundary or public interface;
  - adding a dependency;
  - anything that deviates from the approved brief.
- Small mechanical fixes inside an approved design do not need approval. Report them afterwards.

### During implementation

- Explain each meaningful change as you make it.
- If the agreed design turns out to be wrong or incomplete, stop and explain the deviation before you continue. Do not work around it silently.

### After implementation

Write a report that covers:

- what was built and how it works;
- what was tested, and how;
- what the results mean, with uncertainty;
- what remains uncertain or untested;
- where to read the code, as links to files and lines, in a sensible reading order.

Then update `docs/ROADMAP.md`:

- the Status section and the progress table;
- a decision-log entry for each significant decision, with its rationale and the main alternative;
- the open-decisions table.

Then stop.

### Keep it simple

- Avoid unnecessary complexity and premature architectural commitments. Build no abstraction, framework or infrastructure before a stage needs it.
- Prefer the simplest model and the smallest code that answers the question. A counting model that answers it beats a neural model that answers it equally well.
- Every reported number must be reproducible from a command, a configuration and a dataset manifest.
- Keep claims associational unless the design supports a causal one. Champion picks are decisions, not randomized treatments.

## Project constraints

- **The database.** Open `data/collector/drafts.sqlite` read-only, as `sqlite3.connect("file:<path>?mode=ro", uri=True)`. Never write to it. Do code work on a branch or in a git worktree.
- **Memory.** The machine has 16 GB of RAM, usually with under 3 GB free. Keep processes under about 1.5 GB. You may run lightweight read-only passes over the P0 arrays without asking, during a stage and while preparing briefs (D-037). Ask before expensive experiments, training runs and full builds, which the user runs after closing other apps. Do not load the 11M-game data through CSV or pandas. Use memory-mapped arrays, as `scripts/feasibility_audit/extract.py` does.
- **Feasibility scripts.** Run them with `PYTHONHASHSEED=0` so player hashes match across processes.
- **Python.** Use `.venv\Scripts\python`. Since 2026-12-20 (checkpoint C2), `.venv` has torch 2.14.1+cu132, a CUDA build; `outputs/q1_4/m5/c2/env/ROLLBACK.md` restores the CPU build. Importing it commits about 0.9 GB of private memory, which counts against the 1,500 MB check.
- **Legacy code.** `legacy/` holds the archived v1 models, which use leaked player win rates, the v2 draft-only models and the retired collector. They may inform new work but do not constrain it. Code in `src/`, `scripts/` and `tests/` never imports from `legacy/`, and `tests/test_layout.py` enforces that.
- **Data and secrets.** `data/collector/` and `.env` are git-ignored. Never commit data, keys or `.env`.
- **Git.** Commit only when the user asks. Branch before you commit if you are on `main`.

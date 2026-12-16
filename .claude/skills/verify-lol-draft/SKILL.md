---
name: verify-lol-draft
description: Drive the lol_draft_project command-line tools for real and capture proof. Covers the archived v2 pick recommender (legacy.v2.recommend fit and rank), the retired collector's offline commands (legacy.collector.collect_drafts status, export, pack, merge) and the feasibility-audit extractor, all run against isolated scratch data. Use it to confirm that a change to the recommender, the collector, the data pipeline or src/ still works end to end, before reporting a stage as done.
---

# Verify lol_draft_project

The project has no server or UI. A user touches it through Python command-line tools run from the repo root: `.venv\Scripts\python -m legacy.v2.recommend`, `-m legacy.collector.collect_drafts` and `scripts\feasibility_audit\extract.py`. This skill runs those tools the way a user does, but from scratch directories with scratch data. It never writes to the real collector database or the repo working tree.

All commands below run from the repo root (`lol_draft_project`). They are written for PowerShell. In Git Bash, write `.venv/Scripts/python` and forward slashes.

## Launch

There is no long-running process to launch and no build step. The tools are short-lived CLIs, and `.venv` already holds their dependencies (`requirements.txt`). Each journey creates its own work directory under `%TEMP%\verify-lol-draft\<run-id>\<journey>\`, runs the tools there, and deletes the work directory when it finishes.

Isolation works because the collector resolves `data/collector/drafts.sqlite`, `.env` and `data/collector/exports/` relative to the current directory (`DATA_DIR` in `legacy/collector/collect_drafts.py`). A journey runs the collector with the work directory as its current directory and `PYTHONPATH` set to the repo, so the collector sees only the scratch database. The recommender gets absolute `--csv` and `--model` paths for the same reason. CLAUDE.md allows the retired collector to run only this way, through these journeys against scratch fixtures (roadmap D-022).

Scratch collector data comes from a fixture: a small database built with the collector's own `init_db` and filled with rows sampled read-only from `data/collector/drafts.sqlite`. The rows are evenly spaced by rowid, so they cover every patch and both crawl sources. To build one by hand:

```
.venv\Scripts\python .claude\skills\verify-lol-draft\scripts\verify.py fixture $env:TEMP\verify-lol-draft\manual --rows 3000
```

It prints a manifest with the match count, the export-eligible count (15 minutes or longer), the counts per crawl source, and the patches.

Opening the real database with `mode=ro` still updates the modification time of `drafts.sqlite-shm`, because SQLite needs the WAL index even for readers. The database file itself stays unchanged. Check `drafts.sqlite`, not the `-shm` file, when you confirm that a run did not write.

## Doctor

Run this first, and again whenever anything looks wrong. It only reads.

```
.venv\Scripts\python .claude\skills\verify-lol-draft\scripts\verify.py doctor
```

It exits 0 when the instance is worth driving. It checks:

- `.venv\Scripts\python.exe` exists, and numpy, pandas, scikit-learn, scipy and torch import. It also prints the torch version and whether CUDA is available.
- The committed dataset `legacy\v1\data\processed\draft_dataset_multiregion_diamondplus_110000.csv` exists.
- The real `data\collector\drafts.sqlite` exists. Only the fixture builder needs it.
- At least 1.5 GB of RAM is free. The machine has 16 GB and is usually near full.

It also prints three things without judging them: any running collector process (`collect_drafts` or `collect_emerald`) with its PID, leftover work directories, and the evidence location.

A running collector does not block verification, because journeys only read the real database. Never stop the collector yourself. It is the user's process.

## Drive

`verify.py run` drives one journey, or all of them, and checks the observable results.

```
.venv\Scripts\python .claude\skills\verify-lol-draft\scripts\verify.py run recommend
.venv\Scripts\python .claude\skills\verify-lol-draft\scripts\verify.py run all --run-id <id>
.venv\Scripts\python .claude\skills\verify-lol-draft\scripts\verify.py run pack-merge --keep
```

| Journey | Feature file | Time |
|---|---|---|
| `recommend` | [features/recommend.md](features/recommend.md) | About 20 s |
| `collector-status` | [features/collector-status.md](features/collector-status.md) | About 10 s |
| `export-to-recommend` | [features/export.md](features/export.md) | About 15 s |
| `pack-merge` | [features/pack-merge.md](features/pack-merge.md) | About 10 s |
| `feasibility-extract` | [features/feasibility-extract.md](features/feasibility-extract.md) | About 10 s |
| `collect-no-key` | [features/collect.md](features/collect.md) | About 5 s |

Each check prints `PASS` or `FAIL`. The run exits 0 only if every check passes and `git status --porcelain` is the same before and after the run. `--keep` leaves the work directory in place for inspection.

To drive a feature by hand, follow the commands in its feature file. A live crawl with `collect` calls the Riot API, so it has only a manual recipe that needs the user's key and consent. See [features/collect.md](features/collect.md).

## Evidence

Evidence goes to `outputs\verify\<run-id>\`, which `.gitignore` excludes. Each journey writes these files to `outputs\verify\<run-id>\<journey>\`:

- `transcript.txt` holds every command with its working directory, environment overrides, stdout, stderr, exit code and duration.
- `result.json` lists each check with its pass or fail status and detail.
- `fixture.json`, `model_meta.json` or `extract_meta.json` hold the data the checks compared against.

The run also writes `outputs\verify\<run-id>\summary.json` with every journey's result and the `git status` taken before and after.

Proof standards:

- Drive the real CLI entry points (`python -m legacy.v2.recommend`, `python -m legacy.collector.collect_drafts`, `scripts\feasibility_audit\extract.py`). Do not call internal functions or edit a pickle to make a check pass.
- Check the side effect as well as the printed message. Examples are the model file and its metadata, the CSV row count against the fixture, and the receiving database's row count after `merge`, read back read-only.
- Check counts against an independent source. The fixture manifest is computed in SQL, apart from the tool under test.
- A fixture is a sample of real collected games. Do not use invented drafts.
- If a journey fails, report the failing check and the transcript. Never loosen a check to make it pass. A missing precondition, such as no real database to sample, is a failure with its reason, not a skip.

## Cleanup

`run` deletes its work directory when it finishes, including after a failure, unless `--keep` was given. To remove leftovers from `--keep` runs or from crashed runs:

```
.venv\Scripts\python .claude\skills\verify-lol-draft\scripts\verify.py cleanup --run-id <id>
.venv\Scripts\python .claude\skills\verify-lol-draft\scripts\verify.py cleanup --all
```

Cleanup only removes `%TEMP%\verify-lol-draft\`. It never touches `outputs\verify\`, so the evidence survives. Journeys start no background processes, so there is nothing to kill. Never kill Python processes by name, because the user's collector may be one of them.

## Helpers

`scripts/verify.py` is the only helper. Its subcommands are `doctor`, `run <journey|all> [--run-id ID] [--keep]`, `fixture <dir> [--rows N]` and `cleanup [--run-id ID | --all]`. Run it with the project's `.venv` Python, because it imports `legacy.collector.collect_drafts` and unpickles models that reference `src`.

To add a journey, write a `journey_<name>(j)` function that runs the CLI through `j.sh(...)` and asserts with `j.check(...)`. Register it in `JOURNEYS`. Then add a feature file and a row to the table above.

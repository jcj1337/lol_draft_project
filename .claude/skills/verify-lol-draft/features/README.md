# lol_draft_project verification map

This directory is the maintained source for verifying the user-facing behaviour of lol_draft_project. Read this index before you drive a tool. Then use the matching feature file as the recipe.

## Baseline preconditions

- The current directory is the repo root, `lol_draft_project`.
- `.venv\Scripts\python .claude\skills\verify-lol-draft\scripts\verify.py doctor` exits 0.
- Collector commands run from a scratch directory that holds a fixture at `data\collector\drafts.sqlite`, with `PYTHONPATH` set to the repo root. Never run a collector command from the repo root during verification, because there it would open the real database for writing.
- The recommender gets absolute `--csv` and `--model` paths inside a scratch directory. Never let `fit` write the default `legacy\v2\outputs\recommender\model.pkl`, because that is the user's model.

## Driving conventions

- Start every recipe from a fresh scratch directory unless its preconditions say otherwise.
- Treat every command as literal. Keep quoted names and flags unchanged.
- Run automated journeys through `verify.py run <journey>`. Run manual steps through the same commands with the same working directory and `PYTHONPATH`.
- Champion names on the command line are Riot's internal names. `rank` accepts loose spellings such as `kha'zix` and `Wukong`.

## Proof and skip reporting

- CLI proof is the command, its working directory, stdout, stderr and exit code. `transcript.txt` holds all of them.
- Mutation proof includes a second, read-only view of the stored result, such as row counts in the receiving database or the saved model's metadata.
- Record the journey name and run ID with every artifact.
- Report an unreachable path with the command you tried and the unmet precondition.
- Do not report a feature as verified through a different entry point than the one named.

## Feature entry contract

Each feature file starts with an H1 title and one paragraph describing the behaviour a user sees. Then come exactly four H2 sections in this order.

1. `Sub-features` lists short IDs, one line per behaviour.
2. `How to get to it (user POV)` lists every user entry point.
3. `Driving it with verify.py` starts with `Preconditions:` and uses labelled bullets. Each bullet pairs a user action with an exact command and the observable result.
4. `Gotchas` lists traps that can waste or invalidate a verification run.

## Features

- [Pick recommendations](./recommend.md) covers training the recommender and ranking candidates for a slot, including the misspelled-name path.
- [Collection status](./collector-status.md) covers the summary of what the collector has stored.
- [Export for models](./export.md) covers exporting collected games to CSV and training the recommender on that export.
- [Pack and merge](./pack-merge.md) covers moving games from the Emerald collector into the main database, including the repeat-merge case.
- [Feasibility extract](./feasibility-extract.md) covers the read-only pass that turns the database into memory-mapped arrays.
- [Live collection](./collect.md) covers `collect`. The missing-key path is automated. A live crawl calls the Riot API and has only a manual recipe.

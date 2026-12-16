# Export for models

A user exports the collected games to a CSV that the modelling scripts read, optionally filtered by rank mix, and trains the recommender on it.

## Sub-features

- `export-default` writes every game of 15 minutes or more.
- `export-filter` applies `--min-diamond N` or `--min-emerald-plus N`.
- `export-to-fit` trains `legacy.v2.recommend fit` on the exported CSV.

## How to get to it (user POV)

- Run `.venv\Scripts\python -m legacy.collector.collect_drafts export [--min-diamond N] [--min-emerald-plus N] [--out <csv>]`.
- Then run `.venv\Scripts\python -m legacy.v2.recommend fit --csv <csv>`.

## Driving it with verify.py

Preconditions:

- `verify.py doctor` exits 0, and it reports the real database as present.

- **Whole journey.** Run `.venv\Scripts\python .claude\skills\verify-lol-draft\scripts\verify.py run export-to-recommend`. Every check prints `PASS`.
- **Export.** The journey runs `python -m legacy.collector.collect_drafts export --out <work>\export.csv` from `<work>`. Stdout reads `Exported <n> matches`, where `<n>` equals `export_eligible` in `fixture.json`.
- **Check the file.** The CSV has exactly `<n>` data rows and includes `match_id`, `patch`, `blue_top`, `red_sup` and `blue_win`.
- **Train on it.** The journey runs `python -m legacy.v2.recommend fit --csv <work>\export.csv --model <work>\model.pkl --gamma 0.7`. Stdout reads `Trained on <n> games`.
- **Rank with it.** The journey runs `rank --model <work>\model.pkl --side blue --role adc --top 5`. Exit code is 0, and a table with at least 3 candidates prints.
- **Proof.** Open `outputs\verify\<run-id>\export-to-recommend\transcript.txt` and `fixture.json`.

## Gotchas

- `export` without `--out` writes to `data\collector\exports\` under the current directory. Run from the repo root, that is the real exports folder.
- `export` loads the selected rows into pandas before it writes the CSV. On the full 11.6M-game database that is likely several GB of RAM. This is an estimate, not a measurement. Do not run it at full scale during verification.
- `export-filter` has no automated journey yet. A fixture's `n_diamond_plus` values are real, so `--min-diamond 8` on a fixture is a valid manual check. Compare the result with a SQL count on the fixture.

# Collection status

A user checks what the collector has stored: the database path, match counts by crawl source, platform and patch, games stored in the last 24 hours, the Diamond+ mix per game, skipped games, and roster and crawl progress.

## Sub-features

- `status-db` prints the absolute path of the database it read.
- `status-counts` prints match counts by crawl source, platform and patch.
- `status-progress` prints roster size and crawl progress per platform.

## How to get to it (user POV)

- Run `.venv\Scripts\python -m legacy.collector.collect_drafts status` from the repo root.

## Driving it with verify.py

Preconditions:

- `verify.py doctor` exits 0, and it reports the real database as present, because the fixture samples from it.

- **Whole journey.** Run `.venv\Scripts\python .claude\skills\verify-lol-draft\scripts\verify.py run collector-status`. Every check prints `PASS`.
- **Isolated status.** The journey builds a 3,000-game fixture in `<work>\data\collector\drafts.sqlite`, then runs `python -m legacy.collector.collect_drafts status` with `<work>` as the current directory and `PYTHONPATH=<repo>`. Stdout's first line is `Database: <work>\data\collector\drafts.sqlite`, not the real path.
- **Counts agree.** Under `Matches by ladder crawled:`, the counts for `diamond_plus` and `emerald` equal `by_crawled_from` in the evidence's `fixture.json`.
- **By hand.** Run `verify.py fixture $env:TEMP\verify-lol-draft\manual`. Then, in PowerShell, run `$env:PYTHONPATH = (Get-Location).Path; Push-Location $env:TEMP\verify-lol-draft\manual; & "$env:PYTHONPATH\.venv\Scripts\python" -m legacy.collector.collect_drafts status; Pop-Location; Remove-Item Env:PYTHONPATH`.
- **Proof.** Open `outputs\verify\<run-id>\collector-status\transcript.txt`.

## Gotchas

- `status` opens its database for writing and runs `init_db`. Run from the repo root, it touches the real 16.8 GB database. Verification always runs it from a scratch directory.
- `Stored in the last 24h` is 0 for a fixture, because fixture rows keep their original `collected_at`. That is expected.
- Fixture roster and progress rows are the first 500 of each table, unrelated to the sampled matches. The roster section shows that the query runs, not real coverage.

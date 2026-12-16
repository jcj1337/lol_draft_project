# Pack and merge

The person running the Emerald collector packs newly collected games into a small file. The main collector merges that file into its database, keeping games that both collectors found only once.

## Sub-features

- `pack-all` packs every game with `--all`.
- `pack-incremental` packs only games added since the last pack, and reports when there are none.
- `merge-new` adds the packed games to the receiving database.
- `merge-repeat` adds nothing when the same pack is merged again.

## How to get to it (user POV)

- On the second computer, run `.venv\Scripts\python -m legacy.collector.collect_emerald pack [--all] [--out <file>]`. That is the same `pack` code on the Emerald database.
- On the main computer, run `.venv\Scripts\python -m legacy.collector.collect_drafts merge <pack file>`.

## Driving it with verify.py

Preconditions:

- `verify.py doctor` exits 0, and it reports the real database as present.

- **Whole journey.** Run `.venv\Scripts\python .claude\skills\verify-lol-draft\scripts\verify.py run pack-merge`. Every check prints `PASS`.
- **Pack everything.** From `<work>\sender`, which holds a 1,000-game fixture, the journey runs `python -m legacy.collector.collect_drafts pack --all --out <work>\pack.sqlite`. Stdout reads `Packed 1000 games`.
- **Pack again.** The journey runs `pack --out <work>\pack2.sqlite` without `--all`. Stdout reads `No new games since the last pack.`
- **Merge.** From the empty `<work>\receiver`, the journey runs `python -m legacy.collector.collect_drafts merge <work>\pack.sqlite`. Stdout reads `Added 1000 of 1000 games`.
- **Merge again.** The same command reads `Added 0 of 1000 games (1000 were already here)`.
- **Second view.** The receiving database, opened read-only, holds exactly 1,000 matches.
- **Proof.** Open `outputs\verify\<run-id>\pack-merge\transcript.txt`.

## Gotchas

- `merge` from the repo root writes into the real database. It is meant to, but never during verification.
- `pack` records `packed_rowid:*` in the sender's `meta` table. A fixture starts with no such keys, so its first incremental pack would pack everything.
- `merge` refuses a pack made by an older collector that lacks newer columns. When P0 adds columns, add a journey that merges a pack built with the old schema and expects that refusal.
- The automated journey uses `collect_drafts pack`, not `collect_emerald pack`. The Emerald entry point only switches the ladder and the database file name.

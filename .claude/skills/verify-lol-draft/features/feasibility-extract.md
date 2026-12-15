# Feasibility extract

A user turns the collector database into compact memory-mapped NumPy arrays in one read-only pass, as the input for every feasibility-audit analysis. The pass also checks every row for integrity failures.

## Sub-features

- `extract-arrays` writes champion, ban, player-hash, time, duration, outcome, rank-count, crawl-source, patch and platform arrays.
- `extract-meta` writes `meta.json` with champion names, patches, platforms, versions, tiers and integrity counts.
- `extract-integrity` counts duplicate players, duplicate champions, banned-and-picked champions and malformed ban lists.

## How to get to it (user POV)

- In PowerShell, run `$env:PYTHONHASHSEED = "0"; .venv\Scripts\python scripts\feasibility_audit\extract.py <db> <outdir> [limit]`. The `limit` argument is optional.

## Driving it with verify.py

Preconditions:

- `verify.py doctor` exits 0, and it reports the real database as present.

- **Whole journey.** Run `.venv\Scripts\python .claude\skills\verify-lol-draft\scripts\verify.py run feasibility-extract`. Every check prints `PASS`.
- **Extract.** The journey runs `extract.py <work>\data\collector\drafts.sqlite <work>\arrays` with `PYTHONHASHSEED=0`. Exit code is 0, and stdout ends with `done {'dup_puuid_in_game': 0, ...}`.
- **Check the arrays.** `meta.json` reports `N` equal to the fixture's match count, and every integrity count is 0. `champ.npy` has shape `(N, 10)`, and no value is the 255 sentinel.
- **Proof.** Open `outputs\verify\<run-id>\feasibility-extract\extract_meta.json` and `transcript.txt`.

## Gotchas

- `extract.py` asserts `PYTHONHASHSEED=0` and exits with an `AssertionError` without it.
- On the full database, the pass takes about 5 minutes and writes about 1.1 GB. Verification runs it on a fixture.
- Champion indices are assigned in order of first appearance, so they differ between a fixture and the full database. Compare champion names through `meta.json`, not raw indices.

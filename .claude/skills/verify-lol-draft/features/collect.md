# Live collection

The collector downloads the ranked ladders once a day per platform, then crawls players' match lists and stores every new ranked solo game in `data\collector\drafts.sqlite`. It runs until Ctrl+C or `--max-minutes`, and it pauses when a key that worked expires, until `.env` holds a new one.

## Sub-features

- `collect-no-key` refuses to start without `RIOT_API_KEY` in `.env` in the current directory, and stores nothing.
- `collect-roster` refreshes the ladder roster per platform.
- `collect-crawl` lists new match IDs per player and stores match details.
- `collect-key-pause` pauses when a working key expires, and resumes when `.env` holds a valid one.
- `collect-limit` stops after `--max-minutes`, limited to the regions given by `--regions`.

## How to get to it (user POV)

- Run `.venv\Scripts\python -m legacy.collector.collect_drafts collect [--since YYYY-MM-DD] [--regions EUROPE ...] [--max-minutes N]`.
- Run `.venv\Scripts\python -m legacy.collector.collect_emerald` for the Emerald ladder.

## Driving it with verify.py

Preconditions:

- For `collect-no-key`, only that `verify.py doctor` exits 0.
- For every other sub-feature, the user has given a valid Riot API key and agreed to spend quota on a verification run. In addition, `verify.py doctor` reports no collector running, or the user has agreed to run a second one against a scratch database.

- **No key.** Run `.venv\Scripts\python .claude\skills\verify-lol-draft\scripts\verify.py run collect-no-key`. The journey runs `collect --regions EUROPE --max-minutes 0.2` from an empty work directory. Exit code is 1. Stderr ends with `RuntimeError: No RIOT_API_KEY found in <work>\.env`. The scratch database holds no matches. This makes no network calls.
- **Live crawl, manual only.** Build a fixture with `verify.py fixture $env:TEMP\verify-lol-draft\collect`. Copy the user's `.env` into that directory only with their consent. Run `collect --regions EUROPE --max-minutes 3` from there with `PYTHONPATH` set to the repo root. The scratch `data\collector\collector.log` shows a roster refresh, and the `matches` count, read with `mode=ro`, grows beyond the fixture's count.
- **Proof.** For `collect-no-key`, open `outputs\verify\<run-id>\collect-no-key\transcript.txt`. For a live crawl, keep the scratch `collector.log` and the before-and-after `matches` counts.

## Gotchas

- Never run `collect` from the repo root during verification. It writes to the real database and competes for the user's rate limit.
- A missing key is a crash at startup. Only a key that worked and then expired produces the pause. The pause has no offline journey.
- A fixture's `meta.since` is the real start date, 2026-09-24. Match lists from that date back to the 14-day lookback can be long, so keep `--max-minutes` small.
- When P0 changes the collector, the parser needs an offline journey. One option is to replay a saved match JSON through it without the network.

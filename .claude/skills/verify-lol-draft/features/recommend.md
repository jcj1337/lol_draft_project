# Pick recommendations

A user trains the draft-only recommender on a dataset, then gives the picks and bans so far plus their side and role, and gets a ranked list of champions with their team's win probability for each.

## Sub-features

- `rec-fit` trains the pairs logistic regression and saves a model file with metadata.
- `rec-rank` ranks every eligible candidate for one slot, sorted by win probability.
- `rec-exclude` leaves picked and banned champions out of the candidates.
- `rec-partial` accepts a partial draft. Missing picks are treated as an average champion.
- `rec-typo` rejects an unknown champion name with exit code 1 and suggests close names.

## How to get to it (user POV)

- Run `.venv\Scripts\python -m legacy.v2.recommend fit [--csv <csv>] [--model <path>] [--gamma 0.7]`.
- Run `.venv\Scripts\python -m legacy.v2.recommend rank --side <blue|red> --role <top|jg|mid|adc|sup> --blue role=Champ ... --red role=Champ ... --bans Champ ...`.

## Driving it with verify.py

Preconditions:

- `verify.py doctor` exits 0.
- `legacy\v1\data\processed\draft_dataset_multiregion_diamondplus_110000.csv` exists. It is committed to git.

- **Whole journey.** Run `.venv\Scripts\python .claude\skills\verify-lol-draft\scripts\verify.py run recommend`. Every check prints `PASS`.
- **Train.** The journey runs `python -m legacy.v2.recommend fit --csv <repo>\legacy\v1\data\processed\draft_dataset_multiregion_diamondplus_110000.csv --model <work>\model.pkl` from the work directory. Stdout reads `Trained on 109490 games (patches 16.1-16.6, gamma 1.0); saved to <work>\model.pkl`. `model_meta.json` in the evidence shows groups `champ_role`, `matchup` and `synergy`.
- **Rank a full slot.** The journey runs `rank --model <work>\model.pkl --side red --role mid --blue top=Gnar jg=Fizz mid=Ahri adc=Samira sup=Karma --red top=Urgot jg=Naafiri adc=Ezreal sup=Bard --bans Zed Yasuo`. Exit code is 0. Stdout reads `Ranking 39 mid options for red side`, then a table whose top 10 rows are sorted by `win_prob` with no Ahri, Zed or Yasuo.
- **Misspelled name.** The journey runs `rank --model <work>\model.pkl --side blue --role top --red top=Garren`. Exit code is 1 and the output reads `Unknown champion 'Garren'. Did you mean: Garen, Gwen, Gnar?`.
- **Proof.** Open `outputs\verify\<run-id>\recommend\transcript.txt` and `result.json`.

## Gotchas

- `fit` without `--model` overwrites `legacy\v2\outputs\recommender\model.pkl`, the user's working model. Always pass a scratch `--model`.
- `fit` without `--csv` uses a path relative to the current directory. From a scratch directory, pass the CSV's absolute path.
- The 110k dataset is from patches 16.1 to 16.6. Its rankings say nothing about the current meta. The journey checks behaviour, not ranking quality.
- `rank` prints the top `--top` rows plus the bottom 3. A row parser must not treat the bottom rows as part of the sorted top block.
- Loading a saved model needs the repo root on the import path, because the pickle references `legacy.v2.draft_features`. A model saved before the D-022 restructure references `src.draft_features` and no longer loads.

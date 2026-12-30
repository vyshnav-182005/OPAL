# OPAL

Opponent-aware Pokemon battle AI built on top of [metamon](https://github.com/jakegrigsby/metamon).

## Layout

```
OPAL/
  src/opal/             Python package (player model, two-player opponent model, data preprocessing)
  scripts/              One-off tools: diagnostics, replay inspection, dataloader example
  notebooks/            Exploration notebooks (outputs stripped on commit)
  docs/                 Design notes and write-ups
  tests/                Unit tests (`python -m unittest discover tests`)
  external/jg-metamon   Git submodule: our fork of jg-metamon (branch `opal`)
  requirements.txt      Python dependencies
```

Not in git (see `.gitignore`):

- `.venv/`: Python environment
- `opal_checkpoints/`: training outputs and `.pt` weights
- the metamon dataset cache, which lives outside the repo (`METAMON_CACHE_DIR`)

## Setup (WSL Ubuntu)

```bash
git clone --recursive https://github.com/vyshnav-182005/OPAL.git
cd OPAL
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e external/jg-metamon -e .
export METAMON_CACHE_DIR=/mnt/c/Users/vyshn/Projects/Datasets/metamon_cache
```

Already cloned without `--recursive`? Run `git submodule update --init`.

## Usage

```bash
python -m opal.data_preprocessing --test-only
python -m opal.player_model --epochs 10 --output-dir opal_checkpoints/opponent_model_v2
python -m opal.opponent_model prepare
python -m opal.opponent_model train --init-checkpoint opal_checkpoints/opponent_model_paired_v2/best_model.pt
python scripts/run_diagnostics.py
```

### Opponent model versions

| Version | Options | Scoring |
| --- | --- | --- |
| v1 | 8 moves + 6 switches | each option alone |
| v2 | 10 moves + 16 switches, better ranking | each option alone |
| v3 | same as v2 | adds battle calculations (`src/opal/battle_calc.py`) and a layer that compares the options |
| v4 | v3's, plus up to 3 moves and 8 Pokemon from similar past teams | v3's score combined with "team belief" (`src/opal/team_belief.py`) |

v3 needs its own cache (`opponent_pairs_v3`), so run `prepare` once before training. Any earlier opponent model or
the player model can be the starting point. `--no-calc` and `--no-compare` switch off one part, to measure the other.
Old v2 checkpoints can still be tested with `train --eval-only --checkpoint ...`.

v4 guesses hidden moves and Pokemon from the most similar past teams in the opponent memory (below). It uses the
trained v3 network unchanged, so there is no long training:

```bash
python -m opal.team_belief prepare     # validation battles -> $METAMON_CACHE_DIR/opal/team_belief_v1
python -m opal.team_belief evaluate --checkpoint opal_checkpoints/opponent_model_paired_v3/best_model.pt
```

It needs the opponent memory database and the v3 cache's usage table. `prepare --no-player-history --cache-dir ...`
leaves out the opponent's own past battles, which is closer to live play.

Sample test (2,000 validation battles, 91,410 turns), top-1:

| | v3 | v4 | v4, every opponent new |
| --- | --- | --- | --- |
| all | 50.71% | 52.10% | 51.35% |
| moves | 58.77% | 60.60% | 59.97% |
| switches | 21.77% | 21.57% | 20.41% |

## Opponent memory

`src/opal/opponent_memory.py` keeps one SQLite file of past opponents (Pokemon and moves they revealed, lead,
switch rate, result, plus totals per player) and finds the most similar ones. It needs no GPU.

```bash
python -m opal.opponent_memory build       # fill it from the training replays (validation battles stay out)
python -m opal.opponent_memory evaluate    # tune on training battles, then test on validation battles
python -m opal.opponent_memory lookup tyranitar:stoneedge skarmory
```

The database is `$METAMON_CACHE_DIR/opal/opponent_memory.sqlite`. During a battle it is only read; call
`OpponentMemory.add_record` once when the battle ends.

## Working on jg-metamon

`external/jg-metamon` is our fork (`vyshnav-182005/jg-metamon`, branch `opal`). Nothing is pushed to the original
`jakegrigsby/jg-metamon`. To change metamon:

```bash
cd external/jg-metamon
# edit, then
git commit -am "..." && git push      # pushes to the fork
cd ../.. && git add external/jg-metamon && git commit -m "Bump jg-metamon"
```

To pull upstream fixes: `git remote add upstream https://github.com/jakegrigsby/jg-metamon.git`,
then `git fetch upstream && git merge upstream/main` inside the submodule.

## Git hygiene

- Check `git status` before every commit; never commit data, checkpoints or the venv.
- Install the hooks once: `pip install pre-commit && pre-commit install`. They block files over 1 MB and strip notebook outputs.
- Share trained weights through GitHub Releases or the Hugging Face Hub, not through git.

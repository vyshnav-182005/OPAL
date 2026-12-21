# Opponent model review (2026-12-21)

## Verdict

The transformer is a reasonable choice, but the way the observation is fed into it throws away the information needed to pick an action. The 29% accuracy is close to the trivial baselines, which means the model mostly learned the action priors and not the battle.

## Baselines on gen4ou (1,500 random battles, ~41k labelled turns)

| Predictor | Top-1 accuracy |
|---|---|
| Uniform random over legal actions | 17.6% |
| Most common action overall, restricted to legal | 22.7% |
| Repeat previous action | 21.4% |
| Current trained model (hier checkpoint, epoch 17) | 27.8% val |

Action mix: moves 66% (each of the 4 move slots ~16.6%), switches 34%. About 9% of turns are "missing" and skipped. Average 6.9 legal actions per turn.

## Why it is stuck

1. **Token order is lost.** The trained checkpoint embeds the 87 text tokens (`text_embedding 1451x128`) and pools them into one vector. Each turn's text is a fixed-layout record: the 4 move slots, the 5 bench slots, the opponent's active Pokemon, weather, previous moves. After pooling, the model can't tell which move sits in slot 0 vs slot 3, so "move 2" has no meaning. That's why all four move F1s sit at ~0.3 and switch F1s are ~0.2.
2. **Only ~24k battles were used out of 345,346.** 82% of files are unrated (mapped to 1000 ELO), so `min_rating=1300` keeps only ~27k battles. Unrated games are still mostly real human play.
3. **The 48 numerical features alone can't identify actions.** They hold HP, stats, boosts and move power/accuracy/priority, not names or types (this is all the committed `opal_opponent_model.py` uses).
4. **Smaller issues.**
   - Focal loss (gamma 2, alpha 0.25) isn't needed: the classes are fairly balanced. It also distorts the probabilities that the planner/uncertainty module will consume. Use plain cross-entropy, optionally with label smoothing.
   - `random_split` is by file. Each battle exists twice (both players' views), so the same battle can land in train and val.
   - `_filter_valid_battles` fully parses every battle at startup, which won't scale to 345k battles.
   - The committed `opal_opponent_model.py` doesn't match the code that produced the checkpoint (no text embedding, no hierarchical heads, no focal loss).
5. **Deployment mismatch (matters for OPAL, not for accuracy).** In training, the "player" sees their own full team and movesets. When OPAL predicts a real opponent, it only knows what's been revealed. Train on a view where the predicted player's unrevealed info is masked, or fill it in with metamon's team predictor.

## Quick probe (scratch only, no project code changed)

Per-turn MLP with no battle history, 20k random battles (~543k turns), split by battle id, 8 epochs, about 5 minutes on the RTX 4060:

| Input encoding | Val top-1 | Val top-3 | Move turns | Switch turns |
|---|---|---|---|---|
| Pooled token embeddings + numbers (like now) | 33.3% | 71.3% | 40.9% | 18.8% |
| Per-position token embeddings, concatenated + numbers | **41.8%** | **78.0%** | 50.5% | 25.5% |

The only change is keeping the token positions, and that adds ~9 points with no history at all. (A third "candidate scoring" variant I tried had a bug and didn't train, so it isn't counted.)

## Recommended model

1. **Turn encoder.** Embed each of the 87 tokens, add a learned position-in-turn embedding (or concatenate them as in the probe), add the 48 numbers, and run a small transformer/MLP to get one vector per turn. This is how metamon's own agents read this observation.
2. **Battle-history transformer.** Run the current causal transformer over those turn vectors. Add the previous turn's action as an input embedding.
3. **Action head scored per candidate.** Score each legal action from its own content (the move's name/type/category/power, or the bench Pokemon's name/item/ability/moves) together with the state. Learning "Surf is likely here" then transfers across slots instead of learning slot ids.
4. **Data.** Use all ratings (or `min_rating` ~1000 plus a rating embedding or rating-weighted loss), split by battle id, and pre-tokenise once to `.npz`/memmap so the loader isn't the bottleneck.
5. **Loss and metrics.** Plain cross-entropy with a legal mask. Report top-1, top-3, NLL, and move-turn vs switch-turn accuracy. Top-3 and calibration matter more to the planner than top-1.

## Realistic target

Human choices are noisy: two strong players often pick differently in the same spot. A sensible goal is roughly 45-55% top-1 and 80%+ top-3 on gen4ou, not 80% top-1. This is my estimate, not a published figure; confirm it by training the recommended model on the full data.

# OPAL Opponent Behaviour Model: How It Works

This explains the current `opal_opponent_model.py` (on `main`), from the files on disk to the predicted action.

## The whole flow at a glance

```mermaid
flowchart TB
    A["gen4ou/*.json.lz4<br/>345,346 files<br/>one file = one battle from one player's side"] --> B["ParsedReplayDataset<br/>(metamon.data)<br/>filter by format/rating, read + decompress"]
    B --> C["UniversalState per turn<br/>(metamon.interface)"]
    C --> D["DefaultObservationSpace<br/>87 words + 48 numbers per turn"]
    D --> E["TokenizedObservationSpace + v1 tokenizer<br/>87 words -> 87 integer ids"]
    C --> F["DefaultActionSpace<br/>chosen action 0-12, legal set, missing flag"]
    E --> G["OpponentModelDataset (OPAL)<br/>tokens +1, numbers, actions, legal mask, valid mask"]
    F --> G
    G --> H["split_by_battle (OPAL)<br/>95% train / 5% val by battle id"]
    H --> I["collate_opponent_batch<br/>pad 32 battles to the same length"]
    I --> J["OpponentTransformer<br/>TurnEncoder -> causal Transformer -> action head"]
    J --> K["13 logits per turn<br/>illegal actions masked out"]
    K --> L["Cross-entropy on valid turns<br/>metrics: acc, top-3, move/switch acc, F1"]
```

---

## 1. How the data is stored on disk

**Folder:** `C:\Users\vyshn\Projects\Datasets\metamon_cache\parsed-replays\gen4ou\` (version v4, downloaded 2026-12-13).

**One file = one battle seen from one player's side.** Every Showdown battle has two players, so each battle appears twice: once as a WIN file and once as a LOSS file. 345,346 files ≈ 172k battles.

**Filename** (Metamon's parser uses this to filter without opening the file):

```
178628-gen4ou-2382426134 _ 1017 _ psychoshift67194 _vs_ doublekick88493 _ 06-10-2025 _ WIN .json.lz4
└──── battle id ───────┘  rating  └── this player ┘      └── opponent ┘    date        result
```

- **Rating:** 82% of files are "Unrated", which Metamon reads as 1000. Only ~27k files are rated 1300 or more, which is why the old `min_rating=1300` left so little data.
- **`.json.lz4`:** JSON compressed with LZ4. A typical file is ~6 KB on disk.

**Inside each file** there are two parallel lists, one entry per turn:

```json
{
  "states":  [ state_0, state_1, ..., state_N ],
  "actions": [ 2, 0, 6, 3, 3, 0, -1, 6, 1, 0, 4, 4, ... ]
}
```

Each **state** is what this player could see at that turn:

| Field | Example |
|---|---|
| `player_active_pokemon` | name, hp_pct, types, item, ability, status, boosts, base stats, its 4 moves (name, type, category, power, accuracy, priority, PP) |
| `available_switches` | the up-to-5 bench Pokémon, same fields |
| `opponent_active_pokemon` | same fields, but unknown info shows as `unknownitem` / `unknownability` |
| `player_prev_move`, `opponent_prev_move` | last move each side used |
| `weather`, `player_conditions`, `opponent_conditions`, `battle_field` | e.g. `noweather`, `stealthrock` |
| `opponents_remaining`, `forced_switch`, `battle_won/lost`, ... | flags |

Each **action** is the index of what this player did that turn:

| Index | Meaning |
|---|---|
| 0-3 | use move slot 1-4 of the active Pokémon |
| 4-8 | switch to bench slot 1-5 |
| 9-12 | Tera moves (Gen 9 only, never used in gen4ou) |
| -1 | missing: the replay didn't reveal what was chosen |

The player's own team is shown in full (they know it), while the opponent's is only what has been revealed. This matters later: see section 6.

---

## 2. How the model perceives a turn

Metamon turns every `state` into a fixed-size observation (`DefaultObservationSpace`). Moves and bench Pokémon are put in a consistent sorted order.

```mermaid
flowchart LR
    S["UniversalState<br/>(one turn)"] --> T["87 words"]
    S --> N["48 numbers"]
    T --> TK["v1 tokenizer<br/>word -> id (vocab 2,541)<br/>unknown -> -1"]
    TK --> P["OPAL: +1 shift<br/>unknown/pad -> 0"]
    S --> AC["chosen action + legal set + missing flag"]
```

### The 87 words (always in this exact order)

| Positions | Content |
|---|---|
| 0-1 | `<gen4ou>`, `<anychoice>` or `<forcedswitch>` |
| 2-9 | `<player>` active: name, item, ability, type1, type2, effect, status |
| 10-25 | 4 × (`<move>`, move name, move type, category), the active Pokémon's moves |
| 26-70 | 5 × (`<switch>`, name, item, ability, `<moveset>`, 4 move names), the bench |
| 71-78 | `<opponent>` active: name, item, ability, type1, type2, effect, status |
| 79-82 | `<conditions>`, weather, player-side conditions, opponent-side conditions |
| 83-86 | `<player_prev>` last move, `<opp_prev>` last move |

Example from a real turn: `... <move> firepunch fire physical <move> ironhead steel physical ... <switch> breloom toxicorb poisonheal <moveset> machpunch seedbomb spore superpower ...`

### The 48 numbers

| Index | Content |
|---|---|
| 0 | opponents remaining / 6 |
| 1-15 | own active: HP %, level, 6 base stats, 7 stat boosts |
| 16-27 | 4 moves × (power/200, accuracy, priority/5) |
| 28-32 | HP % of the 5 bench Pokémon |
| 33-47 | opponent active: HP %, level, 6 base stats, 7 boosts |

Empty slots are filled with `<blank>` / `-2.0`.

**Why position matters:** action 2 means "use whatever move is in slot 3". The model can only learn what action 2 is if it knows which move sits at positions 18-21. That's why OPAL embeds every word **together with its position**, instead of averaging all 87 words (the old checkpoint's mistake).

### What `OpponentModelDataset` returns per battle

| Tensor | Shape | Meaning |
|---|---|---|
| `tokens` | [T, 87] | word ids, shifted +1 so unknown = 0 |
| `numbers` | [T, 48] | numeric features |
| `actions` | [T] | chosen action per turn |
| `legal_mask` | [T, 13] | which actions were allowed (moves 0..n-1 unless a forced switch; switches 4..4+bench-1) |
| `valid_mask` | [T] | True if the action is known (not -1) and legal; only these turns are scored |

`T` is the number of turns. Battles longer than 256 turns are cut to a random 256-turn window (rare; the average is ~30 turns). `collate_opponent_batch` then pads 32 battles to the longest one, with an `attention_mask` marking real turns.

---

## 3. Train / validation split

```mermaid
flowchart LR
    F["345,346 files"] --> ID["battle id from filename<br/>178628-gen4ou-2382426134"]
    ID --> H["crc32(seed + battle id) mod 10000"]
    H -->|"< 500 (5%)"| V["Validation<br/>17,070 files"]
    H -->|"≥ 500 (95%)"| TR["Train<br/>328,276 files"]
```

- **The split is by battle, not by file.** The WIN and LOSS files of a battle share an id, so they always land on the same side. The old `random_split` could put one side in train and the other in val, which leaks information.
- **It's deterministic:** the same seed always gives the same split.
- **There is no separate test set yet.** Validation is used to pick the best checkpoint, so its accuracy is slightly optimistic. For a final number to report, hold out another slice (for example, later-dated battles) that is never used during training.
- Train batches are shuffled each epoch. Each training example is one whole battle (up to 256 turns), not one turn.

---

## 4. Model architecture

```mermaid
flowchart TB
    subgraph TE["TurnEncoder (applied to every turn independently)"]
        T1["87 token ids"] --> E1["Token embedding<br/>2,542 × 32"]
        E1 --> E2["+ slot embedding<br/>87 × 32 (position in the turn)"]
        E2 --> FL["flatten: 87 × 32 = 2,784"]
        N1["48 numbers"] --> CAT
        FL --> CAT["concat: 2,832"]
        CAT --> L1["Linear 2,832 → 512, GELU, Dropout 0.1"]
        L1 --> L2["Linear 512 → 256, LayerNorm"]
    end
    L2 --> PE["+ learned turn-position encoding<br/>(turn 0..255)"]
    PE --> TR["Causal Transformer encoder<br/>4 layers, 8 heads, d_model 256, FF 1024<br/>pre-norm, GELU, dropout 0.1<br/>turn t sees only turns 0..t"]
    TR --> LN["LayerNorm"]
    LN --> HD["Linear 256 → 13 action logits"]
    HD --> MK["illegal actions set to -1e9"]
    MK --> SM["softmax → probability of each action"]
```

- **TurnEncoder** answers "what does this turn look like?" It keeps every word in its slot, so "Surf in move slot 3" and "Surf in bench slot 2" are different inputs.
- **Causal Transformer** answers "given the battle so far, what will they do now?" The causal mask stops turn *t* from seeing the future, which is what we have at play time.
- **Size:** 4,894,893 parameters.

### Training setup

| Setting | Value |
|---|---|
| Loss | cross-entropy over legal actions, on valid turns only (optional `--label-smoothing`) |
| Optimiser | AdamW, lr 3e-4, weight decay 0.05, grad clip 1.0 |
| LR schedule | linear warm-up for 1,000 steps, then cosine decay |
| Precision | bf16 autocast on the GPU |
| Batch | 32 battles, ~10,259 batches per epoch |
| Model selection | best validation loss → `best_model.pt`; early stop after 3 epochs without improvement |
| Logged per epoch | loss, top-1, top-3, move-turn accuracy, switch-turn accuracy, per-action F1 (actions 0-8), written to `history.jsonl` |

---

## 5. Metamon packages used

| Metamon piece | Import | What OPAL uses it for |
|---|---|---|
| `ParsedReplayDataset` | `metamon.data` | finds files, filters by format/rating, decompresses, builds per-turn observations and action info, random 256-turn window |
| `UniversalState`, `UniversalAction` | `metamon.interface` (used inside the dataset) | standard state format; `maybe_valid_actions` gives the legal set |
| `DefaultObservationSpace` | `metamon.interface` | turns a state into 87 words + 48 numbers |
| `TokenizedObservationSpace` | `metamon.interface` | wraps it so the words become integer ids |
| `get_tokenizer("DefaultObservationSpace-v1")` | `metamon.tokenizer` | the fixed word → id vocabulary (2,541 words) |
| `DefaultActionSpace` | `metamon.interface` | the 13-way action numbering |
| `DefaultShapedReward` | `metamon.interface` | required by the dataset API; rewards are not used by this model |

OPAL's own code covers the dataset wrapper, battle-level split, padding, model, loss, metrics and training loop.

---

## 6. Known limits and next steps

1. **Train vs. play-time mismatch.** In training, the player being predicted has their full team and movesets visible. When OPAL predicts a real opponent, only revealed information is known. Next step: train on a view that hides the predicted player's unrevealed bench/moves, or fill them in with Metamon's team predictor.
2. **Slot-id head.** The head predicts "move slot 3" rather than "Surf". Scoring each legal action from its own move/Pokémon tokens should generalise better.
3. **Held-out test set,** as described in section 3.
4. **Data loading speed.** Every epoch re-decodes all 345k files. Pre-tokenising once into a `.npy` cache would make epochs much faster.

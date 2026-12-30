"""
OPAL Opponent Model (two-player, usage-stats aware)
===================================================
Predicts what the OTHER player will do this turn, using only what *you* can see.

For every battle Metamon stores two files, one per player. This module pairs them:

    input  = your view of the battle (same 87 tokens + 48 numbers per turn as opal.player_model)
    target = the opponent's real action on the same turn, taken from the opponent's own file

Because the opponent's full moveset and bench are hidden from you, the target is a *name*
("earthquake", "switch to tyranitar"), and the model chooses between candidates built only
from public information:

    moves    : moves the opponent's active Pokemon has revealed, then the most-used moves for
               that species from the previous month's Smogon usage stats (up to 10)
    switches : opponent Pokemon you have already seen (not fainted), then unseen Pokemon ranked by
               how common they are in that month's usage stats plus their teammate score with the
               Pokemon you have seen (up to 16)

The battle-reading part (turn encoder + causal transformer) starts from the player model
checkpoint; a new candidate-scoring head replaces its 13-slot action head.

v3 adds two things to v2. Both start with no effect, so training begins exactly at the v2 model:

    battle calculations : estimated damage, KO chance, speed order, ... for each option (opal.battle_calc)
    comparing options   : a small attention layer lets each option look at the others before scoring

Switch either off with --no-calc / --no-compare to measure what the other one adds.

Two steps (inside WSL, from the OPAL folder, with METAMON_CACHE_DIR set):

    python -m opal.opponent_model prepare                     # once: builds the paired cache
    python -m opal.opponent_model train \\
        --init-checkpoint opal_checkpoints/opponent_model_paired_v2/best_model.pt \\
        --output-dir opal_checkpoints/opponent_model_paired_v3
    python -m opal.opponent_model train --eval-only \\
        --checkpoint opal_checkpoints/opponent_model_paired_v3/best_model.pt
"""

import os
import sys
import json
import math
import time
import zlib
import pickle
import argparse
import datetime
from pathlib import Path
from collections import defaultdict
from multiprocessing import Pool
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("METAMON_ALLOW_ANY_POKE_ENV", "True")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

try:
    import lz4.frame
    from metamon.interface import (
        UniversalState, DefaultObservationSpace, TokenizedObservationSpace,
        consistent_move_order, consistent_pokemon_order,
    )
    from metamon.tokenizer import get_tokenizer
    from metamon.backend.replay_parser.str_parsing import pokemon_name, move_name
except ImportError as e:
    print(f"❌ Failed to import metamon: {e}")
    print("Install it first: pip install -e external/jg-metamon")
    sys.exit(1)

from opal.player_model import (
    PlayerTransformer, NUM_TEXT_TOKENS, NUM_NUMBERS, MASK_VALUE,
)

from opal.battle_calc import (
    N_CALC_FEATS, N_TURN_FEATS, SetGuesser, TurnCalculator, summarise_usage,
)

FORMAT = "gen4ou"
N_MOVE_CANDS = 10
N_SWITCH_CANDS = 16
N_CANDS = N_MOVE_CANDS + N_SWITCH_CANDS
N_CAND_FEATS = 4          # [revealed, usage (move: P(move | species), switch: P(species on a team)), teammate score, hp]
CACHE_VERSION = 3
# v1 -> v2: switch coverage was only ~67% because unseen Pokemon were ranked by Smogon "teammates"
# values alone (which metamon reads as |deviation from average|, not P(teammate)), and only 6 slots.
# Ranking by usage share + teammate score with 16 slots raises it to ~82% (moves 90% -> 95% with 10).
# v2 -> v3: same options in the same order, plus battle calculations (cand_calc, turn_calc).

# target codes stored per turn
T_NOT_TARGET = -2          # viewer forced switch / opponent action missing: not scored
T_NOT_COVERED = -1         # opponent action is not among the candidates: counts as a miss

# per-turn arrays written to the cache: name -> (dtype, shape after the turn axis)
ARRAYS = {
    "tokens": (np.int16, (NUM_TEXT_TOKENS,)),
    "numbers": (np.float16, (NUM_NUMBERS,)),
    "target": (np.int16, ()),
    "target_kind": (np.int8, ()),          # 0 = none, 1 = move, 2 = switch
    "cand_tok": (np.int16, (N_CANDS,)),
    "cand_feat": (np.float16, (N_CANDS, N_CAND_FEATS)),
    "cand_valid": (np.bool_, (N_CANDS,)),
    "baseline": (np.int8, ()),             # index of the most-used move candidate, -1 if none
    "cand_calc": (np.float16, (N_CANDS, N_CALC_FEATS)),   # per option, see opal.battle_calc
    "turn_calc": (np.float16, (N_TURN_FEATS,)),           # per turn: how threatened each side is
}


def default_cache_dir() -> str:
    cache = os.environ.get("METAMON_CACHE_DIR")
    if not cache:
        print("❌ METAMON_CACHE_DIR is not set.")
        sys.exit(1)
    return os.path.join(cache, "opal", f"opponent_pairs_v{CACHE_VERSION}")


def is_val_battle(battle_id: str, val_split: float, seed: int) -> bool:
    """Same rule as opal.player_model.split_by_battle, so the init checkpoint never saw val battles."""
    return zlib.crc32(f"{seed}:{battle_id}".encode()) % 10_000 < int(val_split * 10_000)


# ============================================================
# 1. USAGE STATS TABLE (precomputed once per month)
# ============================================================

def _usage_month(path_and_month):
    """Worker: load one month of gen4ou stats and keep only what the candidates need."""
    root, month = path_and_month
    from metamon.backend.team_prediction.usage_stats import get_usage_stats
    import logging
    logging.disable(logging.WARNING)
    d = datetime.date(int(month[:4]), int(month[5:7]), 1)
    stats = get_usage_stats(FORMAT, d, d)
    out = {}
    for species in list(stats._movesets.keys()):
        try:
            entry = stats._inclusive_search(species)
        except Exception:
            entry = None
        if not entry:
            continue
        moves = sorted(((move_name(k), float(v)) for k, v in entry.get("moves", {}).items()
                        if k not in ("Other", "Nothing", "")), key=lambda x: -x[1])[:16]
        mates = sorted(((pokemon_name(k), float(v)) for k, v in entry.get("teammates", {}).items()
                        if k not in ("Other", "Nothing", "")), key=lambda x: -x[1])[:40]
        out[pokemon_name(species)] = {"moves": moves, "teammates": mates, "sets": summarise_usage(entry)}
    # share of teams that use each species this month (6 Pokemon per team)
    with open(os.path.join(root, f"{month}.json")) as f:
        raw = json.load(f)
    total = sum(e.get("count", 0) for e in raw.values()) or 1
    share = {pokemon_name(k): min(6.0 * e.get("count", 0) / total, 1.0) for k, e in raw.items()}
    return month, {"species": out, "usage_share": share}


def build_usage_table(workers: int) -> Dict[str, Dict]:
    root = os.path.join(os.environ["METAMON_CACHE_DIR"], "usage-stats", "movesets_data", "gen4", "ou")
    months = sorted(f[:-5] for f in os.listdir(root) if f.endswith(".json"))
    print(f"📈 Building usage table from {len(months)} months ({months[0]} .. {months[-1]})")
    table = {}
    with Pool(min(workers, len(months))) as pool:
        for month, data in tqdm(pool.imap_unordered(_usage_month, [(root, m) for m in months]),
                                total=len(months), desc="Usage months"):
            table[month] = data
    return table


def usage_month_for(date: datetime.date, months: List[str]) -> str:
    """Latest month strictly before the battle's month (so a battle never sees its own month);
    falls back to the earliest month for battles older than the stats."""
    key = f"{date.year:04d}-{date.month:02d}"
    before = [m for m in months if m < key]
    return before[-1] if before else months[0]


# ============================================================
# 2. PAIRING + CANDIDATES (one battle -> two examples)
# ============================================================

_W = {}  # per-worker globals


def _init_worker(usage_table, tokenizer_name):
    _W["usage"] = usage_table
    _W["months"] = sorted(usage_table.keys())
    _W["guess"] = {}
    _W["tokenizer"] = get_tokenizer(tokenizer_name)
    _W["obs_space"] = TokenizedObservationSpace(DefaultObservationSpace(), tokenizer=_W["tokenizer"])


def _tok(word: str) -> int:
    t = _W["tokenizer"][word]
    return 0 if t < 0 else t + 1      # same +1 shift as the player model (unknown -> 0)


def _load(path):
    with lz4.frame.open(path, "rb") as f:
        return json.loads(f.read().decode("utf-8"))


def _battle_date(filename: str) -> datetime.date:
    s = os.path.basename(filename).split("_")[-2][:10]
    return datetime.datetime.strptime(s, "%m-%d-%Y").date()


def _actor_target(state: UniversalState, action: int) -> Tuple[int, Optional[str]]:
    """Convert the opponent's action number into (kind, name) using the opponent's own state."""
    if action is None or action < 0:
        return 0, None
    if action < 4:
        moves = consistent_move_order(state.player_active_pokemon.moves)
        return (1, moves[action].name) if action < len(moves) else (0, None)
    if action < 9:
        bench = consistent_pokemon_order(state.available_switches)
        k = action - 4
        return (2, bench[k].name) if k < len(bench) else (0, None)
    return 0, None   # tera actions (gen9 only)


def _build_side(viewer_path: str, actor_path: str, stats: Dict[str, Dict], guess: SetGuesser,
                observer=None) -> Optional[Dict[str, np.ndarray]]:
    """`observer` (see opal.team_belief) is shown every state and every turn's options, and can add arrays."""
    v_raw, a_raw = _load(viewer_path), _load(actor_path)
    # the final state has no action (the parser leaves a blank one)
    v_states = [UniversalState.from_dict(s) for s in v_raw["states"][:-1]]
    a_states = [UniversalState.from_dict(s) for s in a_raw["states"][:-1]]
    a_actions = a_raw["actions"][:-1]
    if not v_states:
        return None

    # align normal (non-forced) turns of both players one-to-one
    v_turns = [t for t, s in enumerate(v_states) if not s.forced_switch]
    a_turns = [t for t, s in enumerate(a_states) if not s.forced_switch]
    if len(v_turns) != len(a_turns):
        return "misaligned"
    for vt, at in zip(v_turns, a_turns):
        if v_states[vt].opponent_active_pokemon.name != a_states[at].player_active_pokemon.name:
            return "misaligned"
    actor_at = dict(zip(v_turns, a_turns))

    T = len(v_states)
    out = {k: np.zeros((T, *shape), dtype=dt) for k, (dt, shape) in ARRAYS.items()}
    out["target"][:] = T_NOT_TARGET
    out["baseline"][:] = -1

    obs_space = _W["obs_space"]
    obs_space.reset()
    seen_hp: Dict[str, float] = {}   # opponent Pokemon seen so far -> last known HP
    seen_order: List[str] = []
    calc = TurnCalculator(guess)

    for t, vs in enumerate(v_states):
        obs = obs_space.state_to_obs(vs)
        out["tokens"][t] = np.clip(np.asarray(obs["text_tokens"], dtype=np.int64) + 1, 0, None)
        out["numbers"][t] = np.asarray(obs["numbers"], dtype=np.float32)

        opp = vs.opponent_active_pokemon
        if opp.name not in seen_hp:
            seen_order.append(opp.name)
        fainted = opp.hp_pct <= 0 or opp.status == "fnt"
        seen_hp[opp.name] = 0.0 if fainted else float(opp.hp_pct)
        hazards = calc.observe(vs)
        if observer is not None:
            observer.state(vs)

        if t not in actor_at:
            continue
        at = actor_at[t]
        kind, name = _actor_target(a_states[at], a_actions[at])

        # ---- candidates from the viewer's information only ----
        names, kinds, feats = [], [], []
        species_stats, share = stats["species"], stats["usage_share"]
        mstats = species_stats.get(opp.name, {})
        usage_moves = dict(mstats.get("moves", []))
        for m in opp.moves:                                   # revealed moves first
            if m.name not in names and len(names) < N_MOVE_CANDS:
                names.append(m.name); kinds.append(1); feats.append((1.0, usage_moves.get(m.name, 0.0), 0.0, 0.0))
        for m, p in mstats.get("moves", []):                   # then most-used moves
            if len(names) >= N_MOVE_CANDS:
                break
            if m not in names:
                names.append(m); kinds.append(1); feats.append((0.0, p, 0.0, 0.0))
        n_moves = len(names)

        sw_names, sw_feats, mate_score = [], [], {}
        if vs.opponents_remaining > 1:                         # public: they still have a bench
            mate_score = defaultdict(float)
            for mon in seen_order:
                for mate, p in species_stats.get(mon, {}).get("teammates", []):
                    mate_score[mate] += p
            for mon in seen_order:                             # seen, not active, not fainted
                if mon != opp.name and seen_hp.get(mon, 0) > 0 and len(sw_names) < N_SWITCH_CANDS:
                    sw_names.append(mon)
                    sw_feats.append((1.0, share.get(mon, 0.0), min(mate_score.get(mon, 0.0), 1.0), seen_hp[mon]))
            unseen = {x for x in set(share) | set(mate_score) if x not in seen_hp}
            ranked = sorted(unseen, key=lambda x: -(share.get(x, 0.0) + mate_score.get(x, 0.0)))
            for mon in ranked:
                if len(sw_names) >= N_SWITCH_CANDS:
                    break
                sw_names.append(mon)
                sw_feats.append((0.0, share.get(mon, 0.0), min(mate_score.get(mon, 0.0), 1.0), 1.0))

        zero = (0.0,) * N_CAND_FEATS
        cand_names = names + [None] * (N_MOVE_CANDS - n_moves) + sw_names + [None] * (N_SWITCH_CANDS - len(sw_names))
        cand_feats = feats + [zero] * (N_MOVE_CANDS - n_moves) + sw_feats + [zero] * (N_SWITCH_CANDS - len(sw_names))
        for i, nm in enumerate(cand_names):
            if nm is not None:
                out["cand_tok"][t, i] = _tok(nm)
                out["cand_valid"][t, i] = True
        out["cand_feat"][t] = np.asarray(cand_feats, dtype=np.float32)
        move_calc, switch_calc, out["turn_calc"][t] = calc.turn(
            vs, names, [(nm, f[3]) for nm, f in zip(sw_names, sw_feats)], hazards)
        if move_calc:
            out["cand_calc"][t, :len(move_calc)] = move_calc
        if switch_calc:
            out["cand_calc"][t, N_MOVE_CANDS:N_MOVE_CANDS + len(switch_calc)] = switch_calc
        if n_moves:
            out["baseline"][t] = int(np.argmax([f[1] + 0.01 * f[0] for f in feats]))

        if observer is not None:
            observer.options(t, vs, cand_names, kind, name, seen_hp, calc, hazards, usage_moves, share, mate_score)
        if kind == 0:
            continue
        out["target_kind"][t] = kind
        lo, hi = (0, N_MOVE_CANDS) if kind == 1 else (N_MOVE_CANDS, N_CANDS)
        idx = [i for i in range(lo, hi) if cand_names[i] == name]
        out["target"][t] = idx[0] if idx else T_NOT_COVERED
    if observer is not None:
        out.update(observer.arrays(T))
    return out


def _build_battle(job):
    battle_id, files = job
    if len(files) != 2:
        return battle_id, [], "unpaired"
    try:
        month = usage_month_for(_battle_date(files[0]), _W["months"])
        stats = _W["usage"][month]   # {"species": {...}, "usage_share": {...}}
        guess = _W["guess"].setdefault(month, SetGuesser(stats["species"]))
        results = []
        for viewer, actor in ((files[0], files[1]), (files[1], files[0])):
            ex = _build_side(viewer, actor, stats, guess)
            if isinstance(ex, str):
                return battle_id, [], ex
            if ex is not None:
                results.append(ex)
        return battle_id, results, None
    except Exception as e:
        return battle_id, [], f"error: {type(e).__name__}: {e}"


def prepare(args):
    cache_dir = Path(args.cache_dir or default_cache_dir())
    cache_dir.mkdir(parents=True, exist_ok=True)
    replay_dir = os.path.join(os.environ["METAMON_CACHE_DIR"], "parsed-replays", FORMAT)

    usage_path = cache_dir / "usage_table.pkl"
    if usage_path.exists():
        usage_table = pickle.loads(usage_path.read_bytes())
        print(f"📈 Loaded usage table ({len(usage_table)} months) from {usage_path}")
    else:
        usage_table = build_usage_table(args.workers)
        usage_path.write_bytes(pickle.dumps(usage_table))

    by_battle = defaultdict(list)
    for f in os.listdir(replay_dir):
        if f.endswith(".json.lz4") or f.endswith(".json"):
            by_battle[f.split("_")[0]].append(os.path.join(replay_dir, f))
    jobs = sorted(by_battle.items())
    if args.max_battles:
        rng = np.random.default_rng(args.seed)
        jobs = [jobs[i] for i in sorted(rng.choice(len(jobs), min(args.max_battles, len(jobs)), replace=False))]
    print(f"⚔️  Pairing {len(jobs):,} battles with {args.workers} workers -> {cache_dir}")

    files = {k: open(cache_dir / f"{k}.bin", "wb") for k in ARRAYS}
    index = {"battle_id": [], "start": [], "length": [], "is_val": []}
    skipped = defaultdict(int)
    errors_shown = 0
    offset, t0 = 0, time.time()
    with Pool(args.workers, initializer=_init_worker, initargs=(usage_table, args.tokenizer)) as pool:
        for battle_id, examples, err in tqdm(pool.imap_unordered(_build_battle, jobs, chunksize=16),
                                            total=len(jobs), desc="Battles"):
            if err:
                skipped[err.split(":")[0]] += 1
                if err.startswith("error") and errors_shown < 5:
                    print(f"⚠️  {battle_id}: {err}")
                    errors_shown += 1
                continue
            for ex in examples:
                L = len(ex["tokens"])
                for k, (dt, _) in ARRAYS.items():
                    files[k].write(np.ascontiguousarray(ex[k], dtype=dt).tobytes())
                index["battle_id"].append(battle_id)
                index["start"].append(offset)
                index["length"].append(L)
                index["is_val"].append(is_val_battle(battle_id, args.val_split, args.seed))
                offset += L
    for f in files.values():
        f.close()

    np.savez(cache_dir / "index.npz",
             start=np.array(index["start"], np.int64), length=np.array(index["length"], np.int32),
             is_val=np.array(index["is_val"], bool), battle_id=np.array(index["battle_id"]))
    meta = {"version": CACHE_VERSION, "format": FORMAT, "tokenizer": args.tokenizer,
            "total_turns": offset, "examples": len(index["start"]), "val_split": args.val_split,
            "seed": args.seed, "skipped": dict(skipped),
            "arrays": {k: [np.dtype(dt).name, list(shape)] for k, (dt, shape) in ARRAYS.items()}}
    (cache_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"\n✅ Cache ready in {time.time() - t0:.0f}s: {meta['examples']:,} examples, "
          f"{offset:,} turns. Skipped battles: {dict(skipped) or 'none'}")
    print_cache_summary(cache_dir)


def print_cache_summary(cache_dir: Path):
    c = PairCache(cache_dir)
    kind, target = c.arr["target_kind"], c.arr["target"]
    scored = kind > 0
    n = int(scored.sum())
    if n == 0:
        print("No scored turns.")
        return
    covered = scored & (target >= 0)
    base_hit = scored & (kind == 1) & (target == c.arr["baseline"])
    print(f"   Scored opponent turns: {n:,} (moves {int((kind == 1).sum()):,}, switches {int((kind == 2).sum()):,})")
    print(f"   True action among candidates: {covered.sum() / n:.1%} "
          f"(moves {(covered & (kind == 1)).sum() / max((kind == 1).sum(), 1):.1%}, "
          f"switches {(covered & (kind == 2)).sum() / max((kind == 2).sum(), 1):.1%})")
    print(f"   'Most-used move' baseline accuracy on all scored turns: {base_hit.sum() / n:.1%}")


# ============================================================
# 3. DATASET OVER THE CACHE
# ============================================================

class PairCache:
    def __init__(self, cache_dir):
        cache_dir = Path(cache_dir)
        if not (cache_dir / "meta.json").exists():
            print(f"❌ No cache at {cache_dir}. Run `python -m opal.opponent_model prepare` first.")
            sys.exit(1)
        self.meta = json.loads((cache_dir / "meta.json").read_text())
        idx = np.load(cache_dir / "index.npz")
        self.start, self.length, self.is_val = idx["start"], idx["length"], idx["is_val"]
        if self.meta["version"] != CACHE_VERSION:
            print(f"❌ {cache_dir} is a v{self.meta['version']} cache, but this code needs v{CACHE_VERSION}. "
                  f"Run `python -m opal.opponent_model prepare` first.")
            sys.exit(1)
        T = self.meta["total_turns"]
        self.arr = {k: np.memmap(cache_dir / f"{k}.bin", dtype=dt, mode="r", shape=(T, *shape))
                    for k, (dt, shape) in ARRAYS.items()}


class PairDataset(Dataset):
    def __init__(self, cache: PairCache, examples: np.ndarray, max_seq_len: int, train: bool):
        self.c, self.examples, self.max_seq_len, self.train = cache, examples, max_seq_len, train

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, i):
        e = self.examples[i]
        s, L = int(self.c.start[e]), int(self.c.length[e])
        if L > self.max_seq_len:
            off = np.random.randint(0, L - self.max_seq_len + 1) if self.train else 0
            s, L = s + off, self.max_seq_len
        return {k: torch.from_numpy(np.array(v[s:s + L])) for k, v in self.c.arr.items()}


def collate_pairs(batch: List[Dict]) -> Dict:
    B, T = len(batch), max(len(b["tokens"]) for b in batch)
    out = {
        "tokens": torch.zeros(B, T, NUM_TEXT_TOKENS, dtype=torch.long),
        "numbers": torch.zeros(B, T, NUM_NUMBERS),
        "target": torch.full((B, T), T_NOT_TARGET, dtype=torch.long),
        "target_kind": torch.zeros(B, T, dtype=torch.long),
        "cand_tok": torch.zeros(B, T, N_CANDS, dtype=torch.long),
        "cand_feat": torch.zeros(B, T, N_CANDS, N_CAND_FEATS),
        "cand_valid": torch.zeros(B, T, N_CANDS, dtype=torch.bool),
        "baseline": torch.full((B, T), -1, dtype=torch.long),
        "cand_calc": torch.zeros(B, T, N_CANDS, N_CALC_FEATS),
        "turn_calc": torch.zeros(B, T, N_TURN_FEATS),
        "attention_mask": torch.zeros(B, T, dtype=torch.bool),
    }
    for i, b in enumerate(batch):
        L = len(b["tokens"])
        for k in ARRAYS:
            out[k][i, :L] = b[k].to(out[k].dtype)
        out["attention_mask"][i, :L] = True
    return out


# ============================================================
# 4. MODEL
# ============================================================

def _zero_linear(n_in: int, n_out: int) -> nn.Linear:
    layer = nn.Linear(n_in, n_out)
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


class CalcEncoder(nn.Module):
    """Battle calculations -> a correction to each option's vector. Moves and switches have different
    columns, so each gets its own first layer. The last layer starts at zero (no effect)."""
    def __init__(self, d_model: int, hidden: int = 64):
        super().__init__()
        self.move_in = nn.Linear(N_CALC_FEATS + N_TURN_FEATS, hidden)
        self.switch_in = nn.Linear(N_CALC_FEATS + N_TURN_FEATS, hidden)
        self.out = nn.Sequential(nn.GELU(), nn.Linear(hidden, d_model), nn.GELU(), _zero_linear(d_model, d_model))

    def forward(self, cand_calc, turn_calc, n_moves: int = N_MOVE_CANDS):      # [N, C, F], [N, G]
        x = torch.cat([cand_calc, turn_calc.unsqueeze(1).expand(-1, cand_calc.shape[1], -1)], -1)
        x = torch.cat([self.move_in(x[:, :n_moves]), self.switch_in(x[:, n_moves:])], 1)
        return self.out(x)


class CompareOptions(nn.Module):
    """Attention across the options of one turn, together with a summary of the battle so far.
    Returns a correction to each option's vector, which starts at zero (no effect)."""
    def __init__(self, d_model: int, n_heads: int, n_layers: int, dropout: float):
        super().__init__()
        layer = nn.TransformerEncoderLayer(d_model, n_heads, 2 * d_model, dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.state_proj = nn.Linear(d_model, d_model)
        self.in_norm = nn.LayerNorm(d_model)
        self.layers = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.out = nn.Sequential(nn.LayerNorm(d_model), _zero_linear(d_model, d_model))

    def forward(self, h, c, valid):                                            # [N, D], [N, C, D], [N, C]
        x = torch.cat([self.state_proj(h).unsqueeze(1), c], 1)
        pad = torch.cat([torch.zeros_like(valid[:, :1]), ~valid], 1)            # the summary is never masked
        return self.out(self.layers(self.in_norm(x), src_key_padding_mask=pad)[:, 1:])


class OpponentCandidateModel(nn.Module):
    """Player-model backbone (reads the battle from your side) + a head that scores each candidate
    move / switch by name, revealed flag, usage score and HP (v2), battle calculations and a comparison
    with the other options (v3)."""
    def __init__(self, backbone: PlayerTransformer, d_model: int, tok_dim: int, dropout: float = 0.1,
                 use_calc: bool = True, compare_layers: int = 2, n_heads: int = 8):
        super().__init__()
        self.backbone = backbone
        self.kind_emb = nn.Embedding(2, tok_dim)               # 0 = move slot, 1 = switch slot
        self.feat_proj = nn.Linear(N_CAND_FEATS, tok_dim)
        self.cand_proj = nn.Sequential(nn.Linear(2 * tok_dim, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.score = nn.Sequential(nn.Linear(3 * d_model, d_model), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model, 1))
        self.calc = CalcEncoder(d_model) if use_calc else None
        self.compare = CompareOptions(d_model, n_heads, compare_layers, dropout) if compare_layers > 0 else None

    def head_parameters(self):
        return [p for n, p in self.named_parameters() if not n.startswith("backbone.")]

    def forward(self, tokens, numbers, attention_mask, cand_tok, cand_feat, cand_valid, cand_calc, turn_calc):
        """Scores [B, T, C]. Turns without options (padding, forced switches) stay fully masked."""
        h = self.backbone.encode(tokens, numbers, attention_mask)             # [B, T, D]
        logits = torch.full(cand_valid.shape, MASK_VALUE, device=h.device)
        sel = cand_valid.any(-1)                                               # only real turns: [N]
        if sel.any():
            out = self.score_options(h[sel], cand_tok[sel], cand_feat[sel], cand_valid[sel],
                                     cand_calc[sel], turn_calc[sel])
            logits[sel] = out.float()
        return logits.masked_fill(~cand_valid, MASK_VALUE)

    def score_options(self, h, cand_tok, cand_feat, cand_valid, cand_calc, turn_calc, n_moves: int = N_MOVE_CANDS):
        """Options are `n_moves` moves followed by switches. The counts may differ from the cache's 10 + 16."""
        kind = (torch.arange(cand_tok.shape[1], device=cand_tok.device) >= n_moves).long()
        name = self.backbone.turn_encoder.tok_emb(cand_tok)                    # [N, C, tok] (shared, pretrained)
        c = self.cand_proj(torch.cat([name + self.kind_emb(kind), self.feat_proj(cand_feat)], -1))
        if self.calc is not None:
            c = c + self.calc(cand_calc, turn_calc, n_moves)
        if self.compare is not None:
            c = c + self.compare(h, c, cand_valid)
        hc = h.unsqueeze(1).expand_as(c)
        return self.score(torch.cat([hc, c, hc * c], -1)).squeeze(-1)          # [N, C]


def build_model(args, device) -> Tuple[OpponentCandidateModel, Dict]:
    src = args.checkpoint or args.init_checkpoint
    if src is None:
        print("❌ Pass --init-checkpoint (player model) or --checkpoint (opponent model).")
        sys.exit(1)
    ckpt = torch.load(src, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    bb_cfg = cfg.get("backbone", cfg)
    backbone = PlayerTransformer(
        vocab_size=bb_cfg["vocab_size"], action_dim=bb_cfg.get("action_dim", 13),
        d_model=bb_cfg["d_model"], n_heads=bb_cfg["n_heads"], n_layers=bb_cfg["n_layers"],
        d_ff=bb_cfg["d_model"] * 4, dropout=bb_cfg.get("dropout", 0.1),
        max_seq_len=bb_cfg["max_seq_len"], tok_dim=bb_cfg.get("tok_dim", 32),
    )
    if args.checkpoint:                       # v1/v2 checkpoints have no "head" entry: neither v3 part
        head = cfg.get("head", {"use_calc": False, "compare_layers": 0})
    else:
        head = {"use_calc": args.use_calc, "compare_layers": args.compare_layers}
    model = OpponentCandidateModel(backbone, bb_cfg["d_model"], bb_cfg.get("tok_dim", 32), args.dropout,
                                   n_heads=bb_cfg["n_heads"], **head)
    if args.checkpoint:                       # a saved opponent model
        model.load_state_dict(ckpt["model_state_dict"])
        print(f"📂 Loaded opponent model from {src} (epoch {ckpt.get('epoch')})")
    elif "backbone" in cfg:                   # start from an earlier opponent model (e.g. v1)
        own = model.state_dict()
        sd = {k: v for k, v in ckpt["model_state_dict"].items() if k in own and own[k].shape == v.shape}
        skipped = sorted(k for k in ckpt["model_state_dict"] if k not in sd)
        new = sorted({k.split(".")[0] for k in model.load_state_dict(sd, strict=False).missing_keys})
        print(f"📂 Initialised from opponent model {src} (epoch {ckpt.get('epoch')}); "
              f"new parts: {new or 'none'}; not reused: {skipped or 'none'}")
    else:                                     # start from the player model
        sd = {k: v for k, v in ckpt["model_state_dict"].items() if not k.startswith("action_head.")}
        missing, unexpected = backbone.load_state_dict(sd, strict=False)
        print(f"📂 Backbone initialised from player model {src} (epoch {ckpt.get('epoch')}); "
              f"new/unused keys: {missing} / {unexpected}")
    model.head_config = head
    return model.to(device), {k: bb_cfg[k] for k in ("vocab_size", "d_model", "n_heads", "n_layers", "max_seq_len")
                              if k in bb_cfg} | {"tok_dim": bb_cfg.get("tok_dim", 32), "action_dim": bb_cfg.get("action_dim", 13)}


# ============================================================
# 5. TRAIN / EVAL
# ============================================================

class Tracker:
    def __init__(self):
        self.loss_sum = 0.0
        self.c = defaultdict(int)

    @torch.no_grad()
    def update(self, loss_sum, n_loss, logits, target, kind, baseline):
        self.loss_sum += loss_sum
        self.c["n_loss"] += n_loss
        scored = kind > 0
        covered = scored & (target >= 0)
        pred = logits.argmax(-1)
        hit = covered & (pred == target)
        top3 = covered & (logits.topk(3, -1).indices == target.clamp(min=0).unsqueeze(-1)).any(-1)
        for name, m in (("all", scored), ("move", scored & (kind == 1)), ("switch", scored & (kind == 2))):
            self.c[f"{name}_n"] += int(m.sum())
            self.c[f"{name}_hit"] += int((hit & m).sum())
        self.c["covered"] += int(covered.sum())
        self.c["top3"] += int(top3.sum())
        sw = scored & (kind == 2)
        sw_cov = sw & (target >= 0)
        self.c["sw_pred_switch"] += int((sw & (pred >= N_MOVE_CANDS)).sum())
        self.c["mv_pred_switch"] += int((scored & (kind == 1) & (pred >= N_MOVE_CANDS)).sum())
        self.c["sw_covered"] += int(sw_cov.sum())
        best_sw = logits[..., N_MOVE_CANDS:].argmax(-1) + N_MOVE_CANDS
        self.c["sw_pick_hit"] += int((sw_cov & (best_sw == target)).sum())
        self.c["base_hit"] += int((scored & (kind == 1) & (baseline == target)).sum())

    def summary(self):
        c, n = self.c, max(self.c["all_n"], 1)
        return {
            "loss": self.loss_sum / max(c["n_loss"], 1),
            "accuracy": c["all_hit"] / n,                 # uncovered turns count as wrong
            "top3_accuracy": c["top3"] / n,
            "move_accuracy": c["move_hit"] / max(c["move_n"], 1),
            "switch_accuracy": c["switch_hit"] / max(c["switch_n"], 1),
            "coverage": c["covered"] / n,
            "accuracy_when_covered": c["all_hit"] / max(c["covered"], 1),
            "baseline_most_used_move": c["base_hit"] / n,
            # switch breakdown: did it see the switch coming / was the right Pokemon an option / did it pick it
            "switch_detected": c["sw_pred_switch"] / max(c["switch_n"], 1),
            "false_switch_on_move_turns": c["mv_pred_switch"] / max(c["move_n"], 1),
            "switch_coverage": c["sw_covered"] / max(c["switch_n"], 1),
            "switch_pick_when_covered": c["sw_pick_hit"] / max(c["sw_covered"], 1),
            "turns": c["all_n"],
        }


def fmt(m):
    return (f"Loss={m['loss']:.4f} Acc={m['accuracy']:.4f} Top3={m['top3_accuracy']:.4f} "
            f"MoveAcc={m['move_accuracy']:.4f} SwitchAcc={m['switch_accuracy']:.4f} "
            f"Coverage={m['coverage']:.4f} | baseline={m['baseline_most_used_move']:.4f}\n"
            f"         switches: detected={m['switch_detected']:.3f} coverage={m['switch_coverage']:.3f} "
            f"pick-when-covered={m['switch_pick_when_covered']:.3f} false-switch-on-moves={m['false_switch_on_move_turns']:.3f}")


def run_epoch(model, loader, device, args, optimizer=None, scheduler=None):
    train = optimizer is not None
    model.train(train)
    tr = Tracker()
    use_amp = args.amp and device.type == "cuda"
    for batch in tqdm(loader, desc="Training" if train else "Evaluating", leave=False):
        b = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with torch.set_grad_enabled(train), torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            logits = model(b["tokens"], b["numbers"], b["attention_mask"],
                           b["cand_tok"], b["cand_feat"], b["cand_valid"], b["cand_calc"], b["turn_calc"])
        logits = logits.float()
        sel = b["target"] >= 0
        if sel.any():
            loss = F.cross_entropy(logits[sel], b["target"][sel], label_smoothing=args.label_smoothing)
        else:
            loss = logits.sum() * 0.0
        if train:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            scheduler.step()
        n = int(sel.sum())
        tr.update(loss.item() * n, n, logits.detach(), b["target"], b["target_kind"], b["baseline"])
    return tr.summary()


def train(args):
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else
                          (args.device if args.device != "auto" else "cpu"))
    print(f"🖥️  Device: {device}")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    cache_dir = Path(args.cache_dir or default_cache_dir())
    cache = PairCache(cache_dir)
    ex = np.arange(len(cache.start))
    tr_ex, va_ex = ex[~cache.is_val], ex[cache.is_val]
    if args.max_examples:
        tr_ex = np.random.default_rng(args.seed).permutation(tr_ex)[:args.max_examples]
    print(f"📊 Cache {cache_dir}: {len(tr_ex):,} train / {len(va_ex):,} val examples "
          f"({cache.meta['total_turns']:,} turns total)")

    model, bb_cfg = build_model(args, device)
    max_len = bb_cfg["max_seq_len"]
    common = dict(batch_size=args.batch_size, collate_fn=collate_pairs, num_workers=args.num_workers,
                  pin_memory=True, persistent_workers=args.num_workers > 0)
    train_loader = DataLoader(PairDataset(cache, tr_ex, max_len, True), shuffle=True, **common)
    val_loader = DataLoader(PairDataset(cache, va_ex, max_len, False), shuffle=False, **common)
    print(f"🧠 Model: {sum(p.numel() for p in model.parameters()):,} parameters")

    if args.eval_only:
        m = run_epoch(model, val_loader, device, args)
        print(f"📊 Val: {fmt(m)}")
        print(json.dumps(m, indent=2))
        return

    # backbone gets lr 0 during the first --freeze-epochs (only the new head learns), then a lower lr
    head_ids = {id(p) for p in model.head_parameters()}
    backbone_params = [p for p in model.parameters() if id(p) not in head_ids]
    optimizer = torch.optim.AdamW([
        {"params": model.head_parameters(), "lr": args.lr},
        {"params": backbone_params, "lr": args.backbone_lr},
    ], weight_decay=args.weight_decay)
    steps_per_epoch = max(len(train_loader), 1)
    total = steps_per_epoch * args.epochs
    freeze_steps = steps_per_epoch * args.freeze_epochs
    warm = min(args.warmup_steps, total // 10 + 1)

    def cosine(step, start):
        if step < start:
            return 0.0
        s = step - start
        if s < warm:
            return (s + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * min((s - warm) / max(total - start - warm, 1), 1.0)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, [lambda s: cosine(s, 0), lambda s: cosine(s, freeze_steps)])

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    config = {k: v for k, v in vars(args).items() if k != "func"}
    config["backbone"] = bb_cfg
    config["head"] = model.head_config
    config["cache"] = {k: cache.meta[k] for k in ("version", "tokenizer", "total_turns", "examples")}
    (out / "config.json").write_text(json.dumps(config, indent=2, default=str))

    best, patience_left = float("inf"), args.patience
    for epoch in range(args.epochs):
        frozen = epoch < args.freeze_epochs
        print(f"\n{'=' * 50}\nEpoch {epoch + 1}/{args.epochs}{' (backbone frozen)' if frozen else ''}\n{'=' * 50}")
        trm = run_epoch(model, train_loader, device, args, optimizer, scheduler)
        vam = run_epoch(model, val_loader, device, args)
        print(f"📈 Train: {fmt(trm)}")
        print(f"📉 Val:   {fmt(vam)}")
        state = {"epoch": epoch, "model_state_dict": model.state_dict(), "config": config,
                 "metrics": {"train": trm, "val": vam}}
        torch.save(state, out / "latest_model.pt")
        with open(out / "history.jsonl", "a") as f:
            f.write(json.dumps({"epoch": epoch, "train": trm, "val": vam}, default=str) + "\n")
        if vam["loss"] < best - 1e-4:
            best, patience_left = vam["loss"], args.patience
            torch.save(state, out / "best_model.pt")
            print(f"🏆 New best val loss {best:.4f} -> {out / 'best_model.pt'}")
        elif not frozen:
            patience_left -= 1
            if patience_left <= 0:
                print("⏹️  Early stopping: val loss stopped improving.")
                break
    print(f"\n🏁 Done. Best val loss {best:.4f}. Checkpoints in {out}")


# ============================================================
# 6. CLI
# ============================================================

def main():
    p = argparse.ArgumentParser(description="OPAL two-player opponent model")
    sub = p.add_subparsers(dest="cmd", required=True)

    pp = sub.add_parser("prepare", help="Pair both players' files and build the training cache (run once)")
    pp.add_argument("--cache-dir", type=str, default=None,
                    help=f"Default: $METAMON_CACHE_DIR/opal/opponent_pairs_v{CACHE_VERSION}")
    pp.add_argument("--workers", type=int, default=8)
    pp.add_argument("--max-battles", type=int, default=None, help="Only pair a random subset (quick test)")
    pp.add_argument("--tokenizer", type=str, default="DefaultObservationSpace-v1")
    pp.add_argument("--val-split", type=float, default=0.05, help="Must match the player model run")
    pp.add_argument("--seed", type=int, default=42, help="Must match the player model run")
    pp.set_defaults(func=prepare)

    pt = sub.add_parser("train", help="Train / evaluate the opponent model from the cache")
    pt.add_argument("--cache-dir", type=str, default=None)
    pt.add_argument("--init-checkpoint", type=str, default=None,
                    help="Player model or earlier opponent model checkpoint to start from")
    pt.add_argument("--checkpoint", type=str, default=None, help="Opponent model checkpoint (for --eval-only)")
    pt.add_argument("--output-dir", type=str, default="opal_checkpoints/opponent_model_paired_v3")
    pt.add_argument("--no-calc", dest="use_calc", action="store_false", help="Leave out the battle calculations")
    pt.add_argument("--compare-layers", type=int, default=2, help="Attention layers that compare the options")
    pt.add_argument("--no-compare", dest="compare_layers", action="store_const", const=0,
                    help="Score every option on its own, as v2 does")
    pt.add_argument("--epochs", type=int, default=6)
    pt.add_argument("--freeze-epochs", type=int, default=1, help="Epochs where only the new head trains")
    pt.add_argument("--batch-size", type=int, default=32)
    pt.add_argument("--lr", type=float, default=1e-3, help="Head learning rate")
    pt.add_argument("--backbone-lr", type=float, default=1e-4, help="Backbone learning rate after unfreezing")
    pt.add_argument("--weight-decay", type=float, default=0.05)
    pt.add_argument("--warmup-steps", type=int, default=500)
    pt.add_argument("--grad-clip", type=float, default=1.0)
    pt.add_argument("--label-smoothing", type=float, default=0.0)
    pt.add_argument("--dropout", type=float, default=0.1)
    pt.add_argument("--patience", type=int, default=2)
    pt.add_argument("--max-examples", type=int, default=None, help="Train on a subset (quick test)")
    pt.add_argument("--num-workers", type=int, default=4)
    pt.add_argument("--no-amp", dest="amp", action="store_false")
    pt.add_argument("--device", type=str, default="auto")
    pt.add_argument("--seed", type=int, default=42)
    pt.add_argument("--eval-only", action="store_true")
    pt.set_defaults(func=train)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

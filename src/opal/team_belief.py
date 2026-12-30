"""
OPAL Opponent Model v4: team belief on top of v3
================================================
v3 scores the opponent's options from this battle only. Hidden moves and Pokemon are ranked by monthly usage
stats, which describe the average player. v4 also asks the opponent memory: "which past teams look like what
this opponent has shown so far, and what else did they have?"

    1. belief : every past team gets a weight that grows with each shared Pokemon, shared move, the same lead
                and the same player (Bayes' rule with a hand-set likelihood). The weighted share of teams that
                had a Pokemon or move is the belief that this opponent has it too.
    2. options: likely moves and Pokemon that v3 did not list are added (up to 3 moves and 8 Pokemon).
    3. score  : a small softmax layer (about a dozen numbers) combines v3's score with the beliefs.

The v3 network is used as it is and never retrained, so there is no long training. Only teams dated strictly
before the battle are used, and validation battles are never in the memory.

    python -m opal.team_belief prepare          # validation battles -> cache with options and beliefs
    python -m opal.team_belief evaluate \\
        --checkpoint opal_checkpoints/opponent_model_paired_v3/best_model.pt

`evaluate` fits the layer on one half of the battles and tests on the other half, both ways round, so every turn
is scored by a layer that never saw its battle. It then fits on all of them and saves that layer for live use.
"""

import argparse
import datetime
import json
import os
import sqlite3
import sys
import time
import zlib
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from opal import opponent_model as om
from opal.battle_calc import N_CALC_FEATS, SetGuesser
from opal.opponent_memory import OpponentView, default_db_path, parse_filename
from opal.player_model import NUM_NUMBERS, NUM_TEXT_TOKENS

N_EXTRA_MOVES, N_EXTRA_SWITCHES = 3, 8
N_EXTRA = N_EXTRA_MOVES + N_EXTRA_SWITCHES
N_WIDE = om.N_CANDS + N_EXTRA                 # v3's 26 options first, then extra moves, then extra switches
WIDE_KIND = np.array([0] * om.N_MOVE_CANDS + [1] * om.N_SWITCH_CANDS + [0] * N_EXTRA_MOVES + [1] * N_EXTRA_SWITCHES)
# the network wants moves before switches
NET_ORDER = np.argsort(WIDE_KIND, kind="stable")
BELIEF_CACHE_VERSION = 1

BELIEF_ARRAYS = {
    "wide_target": (np.int16, ()),            # like "target", but over all N_WIDE options
    "x_tok": (np.int16, (N_EXTRA,)),
    "x_feat": (np.float16, (N_EXTRA, om.N_CAND_FEATS)),
    "x_valid": (np.bool_, (N_EXTRA,)),
    "x_calc": (np.float16, (N_EXTRA, N_CALC_FEATS)),
    "belief": (np.float32, (N_WIDE,)),        # P(opponent has it); 1 for revealed moves and seen Pokemon
    "known": (np.bool_, (N_WIDE,)),           # already revealed / seen
    "own_share": (np.float32, ()),            # share of the belief that comes from this player's own battles
    "rate_dev": (np.float32, ()),             # this player's usual switch rate minus the average (0 if new)
}
ALL_ARRAYS = {**om.ARRAYS, **BELIEF_ARRAYS}


# ============================================================
# 1. BELIEFS FROM PAST TEAMS
# ============================================================

@dataclass
class BeliefConfig:
    species: float = 3.0          # log-weight per shared Pokemon
    moves: float = 1.5            # per shared move
    lead: float = 1.0             # same lead
    same_player: float = 3.0      # same username
    top: int = 300                # past teams used
    use_player: bool = True       # False: leave out the opponent's own past battles, as if they were new


@dataclass
class Belief:
    pokemon: Dict[str, float]
    moves: Dict[Tuple[str, str], float]       # (pokemon, move) -> P(move | that Pokemon is on the team)
    own_share: float
    rate_dev: float


class TeamBelief:
    """All past teams as flat number arrays, so worker processes share one copy and a lookup takes ms."""

    def __init__(self, db_path: str, config: Optional[BeliefConfig] = None):
        self.config = config or BeliefConfig()
        if not os.path.exists(db_path):
            sys.exit(f"❌ No opponent memory at {db_path}. Run `python -m opal.opponent_memory build` first.")
        db = sqlite3.connect(f"file:{Path(db_path).absolute().as_posix()}?mode=ro&immutable=1", uri=True)
        self.mon_id, self.move_id, self.player_id = {}, {}, {}
        dates, players, leads, rates = [], [], [], []
        mons, mon_rec, moves, move_rec = [], [], [], []
        for i, (player, date, lead, rate, team) in enumerate(db.execute(
                "SELECT opponent, date, lead, switch_rate, team FROM battle_records ORDER BY date, id")):
            dates.append(datetime.date.fromisoformat(date).toordinal())
            players.append(self.player_id.setdefault(player, len(self.player_id)))
            leads.append(self.mon_id.setdefault(lead, len(self.mon_id)))
            rates.append(np.nan if rate is None else rate)
            for mon, known in json.loads(team).items():
                mons.append(self.mon_id.setdefault(mon, len(self.mon_id)))
                mon_rec.append(i)
                for m in known:
                    moves.append(self.move_id.setdefault((mon, m), len(self.move_id)))
                    move_rec.append(i)
        db.close()
        self.date = np.asarray(dates, np.int32)
        self.rate = np.asarray(rates, np.float32)
        self.mean_rate = float(np.nanmean(self.rate)) if len(self.rate) else 0.0
        n = len(self.date)
        self.by_player = self._invert(np.asarray(players, np.int32), np.arange(n, dtype=np.int32), len(self.player_id))
        self.by_lead = self._invert(np.asarray(leads, np.int32), np.arange(n, dtype=np.int32), len(self.mon_id))
        self.mons, self.moves = np.asarray(mons, np.int32), np.asarray(moves, np.int32)
        mon_rec, move_rec = np.asarray(mon_rec, np.int32), np.asarray(move_rec, np.int32)
        self.by_mon = self._invert(self.mons, mon_rec, len(self.mon_id))
        self.by_move = self._invert(self.moves, move_rec, len(self.move_id))
        self.mon_start = np.searchsorted(mon_rec, np.arange(n + 1))
        self.move_start = np.searchsorted(move_rec, np.arange(n + 1))
        self.mon_names = list(self.mon_id)
        self.move_names = list(self.move_id)
        self.move_mon = np.array([self.mon_id[mon] for mon, _ in self.move_names], np.int32)

    def __len__(self):
        return len(self.date)

    @staticmethod
    def _invert(keys, recs, n_keys):
        """key -> sorted record numbers, stored as one array plus start positions."""
        order = np.argsort(keys, kind="stable")
        return recs[order], np.searchsorted(keys[order], np.arange(n_keys + 1))

    @staticmethod
    def _hits(table, key, n):
        if key is None:
            return np.empty(0, np.int32)
        recs, start = table
        r = recs[start[key]:start[key + 1]]
        return r[:np.searchsorted(r, n)]

    @staticmethod
    def _gather(values, start, picked):
        """Values of the picked records, and which pick each one belongs to."""
        sizes = start[picked + 1] - start[picked]
        owner = np.repeat(np.arange(len(picked)), sizes)
        offset = np.arange(sizes.sum()) - np.repeat(np.cumsum(sizes) - sizes, sizes)
        return values[np.repeat(start[picked], sizes) + offset], owner

    def query(self, view: OpponentView, before: str) -> Belief:
        """What the opponent in `view` probably has. Only teams dated strictly before `before` count."""
        c = self.config
        n = int(np.searchsorted(self.date, datetime.date.fromisoformat(before).toordinal(), side="left"))
        if n == 0 or not view.team:
            return Belief({}, {}, 0.0, 0.0)
        score = np.linspace(0, 1e-3, n, dtype=np.float32)          # equal matches: prefer the newer team
        for mon, known in view.team.items():
            score[self._hits(self.by_mon, self.mon_id.get(mon), n)] += c.species
            for m in known:
                score[self._hits(self.by_move, self.move_id.get((mon, m)), n)] += c.moves
        score[self._hits(self.by_lead, self.mon_id.get(view.lead), n)] += c.lead
        own = self._hits(self.by_player, self.player_id.get(view.opponent), n)
        score[own] += c.same_player if c.use_player else -np.inf

        picked = np.argpartition(-score, c.top - 1)[:c.top] if n > c.top else np.arange(n)
        picked = picked[np.isfinite(score[picked])]
        if not c.use_player:
            own = own[:0]
        if not len(picked):
            return Belief({}, {}, 0.0, 0.0)
        w = np.exp(score[picked] - score[picked].max()).astype(np.float64)
        w /= w.sum()
        mons, owner = self._gather(self.mons, self.mon_start, picked)
        p_mon = np.bincount(mons, w[owner], minlength=len(self.mon_names))
        moves, owner = self._gather(self.moves, self.move_start, picked)
        p_move = np.bincount(moves, w[owner], minlength=len(self.move_names))
        rate_dev = 0.0
        if len(own):
            r = self.rate[own]
            r = r[~np.isnan(r)]
            rate_dev = float((r - self.mean_rate).sum() / (len(r) + 2))     # few battles: stay near the average
        return Belief({self.mon_names[i]: float(p_mon[i]) for i in np.nonzero(p_mon)[0]},
                      {self.move_names[i]: float(p_move[i] / p_mon[self.move_mon[i]]) for i in np.nonzero(p_move)[0]},
                      float(w[np.isin(picked, own)].sum()), rate_dev)


class BeliefObserver:
    """Follows one battle for opponent_model._build_side and records beliefs and extra options per turn."""
    MIN_POKEMON, MIN_MOVE = 0.02, 0.03

    def __init__(self, beliefs: TeamBelief, opponent: str, date: str):
        self.beliefs = beliefs
        self.view = OpponentView(opponent=opponent, date=date)
        self.rows: Dict[int, Dict] = {}
        self._key, self._belief = None, None

    def state(self, vs):
        self.view.update_from_state(vs)

    def belief(self) -> Belief:
        key = [(mon, tuple(ms)) for mon, ms in self.view.team.items()]
        if key != self._key:                                      # only look again after something new is revealed
            self._key, self._belief = key, self.beliefs.query(self.view, self.view.date)
        return self._belief

    def options(self, t, vs, cand_names, kind, name, seen_hp, calc, hazards, usage_moves, share, mate_score):
        b, active = self.belief(), vs.opponent_active_pokemon
        revealed = {m.name for m in active.moves}
        moves = {} if len(revealed) >= 4 else {m: p for (mon, m), p in b.moves.items()
                                               if mon == active.name and m not in revealed}
        mons = {} if len(seen_hp) >= 6 else {mon: p for mon, p in b.pokemon.items() if mon not in seen_hp}
        listed_moves = cand_names[:om.N_MOVE_CANDS]
        listed_mons = cand_names[om.N_MOVE_CANDS:]
        top = lambda probs, skip, low, k: sorted((x for x, p in probs.items() if p > low and x not in skip),
                                                 key=lambda x: (-probs[x], x))[:k]
        x_moves = top(moves, listed_moves, self.MIN_MOVE, N_EXTRA_MOVES)
        x_mons = top(mons, listed_mons, self.MIN_POKEMON, N_EXTRA_SWITCHES) if vs.opponents_remaining > 1 else []
        extra = x_moves + [None] * (N_EXTRA_MOVES - len(x_moves)) + x_mons + [None] * (N_EXTRA_SWITCHES - len(x_mons))
        wide = list(cand_names) + extra

        row = {k: np.zeros(shape, dtype=dt) for k, (dt, shape) in BELIEF_ARRAYS.items()}
        for i, x in enumerate(wide):
            if x is None:
                continue
            if WIDE_KIND[i] == 0:
                row["known"][i], p = x in revealed, moves.get(x, 0.0)
            else:
                row["known"][i], p = x in seen_hp, mons.get(x, 0.0)
            row["belief"][i] = 1.0 if row["known"][i] else p
        for i, x in enumerate(extra):
            if x is not None:
                row["x_tok"][i], row["x_valid"][i] = om._tok(x), True
                row["x_feat"][i] = ((0.0, usage_moves.get(x, 0.0), 0.0, 0.0) if i < N_EXTRA_MOVES else
                                    (0.0, share.get(x, 0.0), min(mate_score.get(x, 0.0), 1.0), 1.0))
        move_calc, switch_calc, _ = calc.turn(vs, x_moves, [(x, 1.0) for x in x_mons], hazards)
        if move_calc:
            row["x_calc"][:len(move_calc)] = move_calc
        if switch_calc:
            row["x_calc"][N_EXTRA_MOVES:N_EXTRA_MOVES + len(switch_calc)] = switch_calc
        row["own_share"], row["rate_dev"] = b.own_share, b.rate_dev
        hit = [i for i, x in enumerate(wide) if x is not None and x == name and WIDE_KIND[i] == kind - 1]
        row["wide_target"] = om.T_NOT_TARGET if kind == 0 else hit[0] if hit else om.T_NOT_COVERED
        self.rows[t] = row

    def arrays(self, T: int) -> Dict[str, np.ndarray]:
        out = {k: np.zeros((T, *shape), dtype=dt) for k, (dt, shape) in BELIEF_ARRAYS.items()}
        out["wide_target"][:] = om.T_NOT_TARGET
        for t, row in self.rows.items():
            for k, v in row.items():
                out[k][t] = v
        return out


# ============================================================
# 2. CACHE: VALIDATION BATTLES WITH OPTIONS AND BELIEFS
# ============================================================

_B = {}      # the beliefs, loaded before the pool starts so forked workers share them


def default_belief_dir() -> str:
    return os.path.join(os.path.dirname(om.default_cache_dir()), f"team_belief_v{BELIEF_CACHE_VERSION}")


def _belief_worker(job):
    battle_id, files = job
    if len(files) != 2:
        return battle_id, [], "unpaired"
    try:
        month = om.usage_month_for(om._battle_date(files[0]), om._W["months"])
        stats = om._W["usage"][month]
        guess = om._W["guess"].setdefault(month, SetGuesser(stats["species"]))
        out = []
        for viewer, actor in (files, files[::-1]):
            info = parse_filename(viewer)
            ex = om._build_side(viewer, actor, stats, guess,
                                BeliefObserver(_B["beliefs"], info["opponent"], info["date"]))
            if isinstance(ex, str):
                return battle_id, [], ex
            if ex is not None:
                out.append(ex)
        return battle_id, out, None
    except Exception as e:
        return battle_id, [], f"error: {type(e).__name__}: {e}"


def prepare(args):
    from multiprocessing import get_context
    cache_dir = Path(args.cache_dir or default_belief_dir())
    usage_path = Path(args.usage_table or os.path.join(om.default_cache_dir(), "usage_table.pkl"))
    if not usage_path.exists():
        sys.exit(f"❌ No usage table at {usage_path}. Run `python -m opal.opponent_model prepare` first (v3 cache).")
    import pickle
    usage = pickle.loads(usage_path.read_bytes())
    config = BeliefConfig(use_player=not args.no_player_history)
    t0 = time.time()
    _B["beliefs"] = TeamBelief(args.db or default_db_path(), config)
    print(f"🧠 {len(_B['beliefs']):,} past teams loaded in {time.time() - t0:.0f}s")

    root = os.path.join(os.environ["METAMON_CACHE_DIR"], "parsed-replays", om.FORMAT)
    by_battle = defaultdict(list)
    for f in os.listdir(root):
        battle_id = f.split("_")[0]
        if ".json" in f and om.is_val_battle(battle_id, args.val_split, args.seed):
            by_battle[battle_id].append(os.path.join(root, f))
    jobs = [(b, sorted(fs)) for b, fs in sorted(by_battle.items())]
    if args.max_battles and args.max_battles < len(jobs):
        rng = np.random.default_rng(args.seed)
        jobs = [jobs[i] for i in sorted(rng.choice(len(jobs), args.max_battles, replace=False))]
    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / "meta.json").unlink(missing_ok=True)             # only a finished cache has one
    print(f"⚔️  {len(jobs):,} validation battles with {args.workers} workers -> {cache_dir}")

    files = {k: open(cache_dir / f"{k}.bin", "wb") for k in ALL_ARRAYS}
    ids, start, length, skipped, shown, offset = [], [], [], defaultdict(int), 0, 0
    with get_context("fork").Pool(args.workers, om._init_worker, (usage, args.tokenizer)) as pool:
        for battle_id, sides, err in tqdm(pool.imap(_belief_worker, jobs, chunksize=4), total=len(jobs), desc="Battles"):
            if err:
                skipped[err.split(":")[0]] += 1
                if err.startswith("error") and shown < 5:
                    print(f"⚠️  {battle_id}: {err}")
                    shown += 1
                continue
            for ex in sides:
                for k, (dt, _) in ALL_ARRAYS.items():
                    files[k].write(np.ascontiguousarray(ex[k], dtype=dt).tobytes())
                ids.append(battle_id); start.append(offset); length.append(len(ex["tokens"]))
                offset += length[-1]
    for f in files.values():
        f.close()
    np.savez(cache_dir / "index.npz", start=np.array(start, np.int64), length=np.array(length, np.int32),
             battle_id=np.array(ids))
    (cache_dir / "meta.json").write_text(json.dumps({
        "version": BELIEF_CACHE_VERSION, "total_turns": offset, "examples": len(ids), "skipped": dict(skipped),
        "belief": asdict(config), "past_teams": len(_B["beliefs"])}, indent=2))
    print(f"✅ {len(ids):,} examples, {offset:,} turns in {time.time() - t0:.0f}s. Skipped: {dict(skipped) or 'none'}")


class BeliefCache:
    def __init__(self, cache_dir):
        cache_dir = Path(cache_dir)
        if not (cache_dir / "meta.json").exists():
            sys.exit(f"❌ No finished cache at {cache_dir}. Run `python -m opal.team_belief prepare` first.")
        self.meta = json.loads((cache_dir / "meta.json").read_text())
        if self.meta["version"] != BELIEF_CACHE_VERSION:
            sys.exit(f"❌ {cache_dir} was made by another version. Run `python -m opal.team_belief prepare` again.")
        idx = np.load(cache_dir / "index.npz")
        self.start, self.length, self.battle_id = idx["start"], idx["length"], idx["battle_id"]
        self.arr = {k: np.memmap(cache_dir / f"{k}.bin", dtype=dt, mode="r", shape=(self.meta["total_turns"], *shape))
                    for k, (dt, shape) in ALL_ARRAYS.items()}


# ============================================================
# 3. V3 SCORES + THE SMALL LAYER
# ============================================================

@torch.no_grad()
def network_scores(model, batch) -> torch.Tensor:
    """Log-scores [N, N_WIDE] for turns with options. v3's own options keep exactly v3's scores; the extra ones
    are scored in a second pass, next to v3's options."""
    h = model.backbone.encode(batch["tokens"], batch["numbers"], batch["mask"])[batch["turns"]]
    base = (batch["cand_tok"], batch["cand_feat"], batch["cand_valid"], batch["cand_calc"])
    extra = (batch["x_tok"], batch["x_feat"], batch["x_valid"], batch["x_calc"])
    first = model.score_options(h, *base, batch["turn_calc"]).float().masked_fill(~base[2], -torch.inf)
    order = torch.as_tensor(NET_ORDER, device=h.device)
    wide = [torch.cat([a, b], 1)[:, order] for a, b in zip(base, extra)]
    second = torch.empty(len(h), N_WIDE, device=h.device)
    second[:, order] = model.score_options(h, *wide, batch["turn_calc"], om.N_MOVE_CANDS + N_EXTRA_MOVES).float()
    second = second[:, om.N_CANDS:].masked_fill(~extra[2], -torch.inf)
    return torch.cat([first, second], 1) - first.logsumexp(1, keepdim=True)


def score_cache(model, cache: BeliefCache, max_len: int, device, batch_size: int, amp: bool):
    """Run v3 once over the cache -> flat arrays, one row per scored turn."""
    keep = ("cand_tok", "cand_feat", "cand_valid", "cand_calc", "turn_calc", "x_tok", "x_feat", "x_valid", "x_calc")
    rows, scores = [], []
    order = np.argsort(cache.length, kind="stable")
    side = np.empty(cache.meta["total_turns"], np.int32)
    for i, (s, n) in enumerate(zip(cache.start, cache.length)):
        side[s:s + n] = i
    for lo in tqdm(range(0, len(order), batch_size), desc="v3"):
        ex = order[lo:lo + batch_size]
        lens = np.minimum(cache.length[ex], max_len)              # same cut as opponent_model's evaluation
        T = int(lens.max())
        tokens = torch.zeros(len(ex), T, NUM_TEXT_TOKENS, dtype=torch.long)
        numbers = torch.zeros(len(ex), T, NUM_NUMBERS)
        mask = torch.zeros(len(ex), T, dtype=torch.bool)
        turns = torch.zeros(len(ex), T, dtype=torch.bool)
        flat = []
        for i, (e, L) in enumerate(zip(ex, lens)):
            s = int(cache.start[e])
            tokens[i, :L] = torch.from_numpy(cache.arr["tokens"][s:s + L].astype(np.int64))
            numbers[i, :L] = torch.from_numpy(cache.arr["numbers"][s:s + L].astype(np.float32))
            mask[i, :L] = True
            sel = (cache.arr["target_kind"][s:s + L] > 0) & cache.arr["cand_valid"][s:s + L].any(-1)
            turns[i, :L] = torch.from_numpy(sel)
            flat.append(s + np.nonzero(sel)[0])
        flat = np.concatenate(flat)
        if not len(flat):
            continue
        b = {k: torch.from_numpy(cache.arr[k][flat]) for k in keep}
        b = {k: v.long() if k.endswith("tok") else v if v.dtype == torch.bool else v.float() for k, v in b.items()}
        b = {k: v.to(device) for k, v in {**b, "tokens": tokens, "numbers": numbers, "mask": mask, "turns": turns}.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp and device.type == "cuda"):
            scores.append(network_scores(model, b).cpu().numpy())
        rows.append(flat)
    rows, scores = np.concatenate(rows), np.concatenate(scores)
    back = np.argsort(rows)
    rows, scores = rows[back], scores[back]
    out = {k: np.array(cache.arr[k][rows]) for k in ("target_kind", "target", "wide_target", "belief", "known",
                                                     "own_share", "rate_dev")}
    out["battle"] = cache.battle_id[side[rows]]
    out["score"] = scores
    return out


FEATURES = ("v3 score", "hidden Pokemon: log belief", "hidden move: log belief",
            "hidden Pokemon: log belief x own share", "hidden move: log belief x own share",
            "hidden Pokemon", "hidden move", "hidden Pokemon x own share", "hidden move x own share",
            "switch", "switch x player's switch rate", "added Pokemon", "added move")


def features(d: Dict[str, np.ndarray]) -> Tuple[torch.Tensor, torch.Tensor]:
    """-> numbers per option [N, N_WIDE, F], and which options exist [N, N_WIDE]."""
    valid = np.isfinite(d["score"])
    switch = np.broadcast_to(WIDE_KIND == 1, valid.shape)
    added = np.broadcast_to(np.arange(N_WIDE) >= om.N_CANDS, valid.shape)
    hidden_mon, hidden_move = switch & ~d["known"], ~switch & ~d["known"]
    log_mon = np.log(d["belief"] + 0.01) * hidden_mon
    log_move = np.log(d["belief"] + 0.02) * hidden_move
    own = d["own_share"][:, None]
    columns = (np.where(valid, d["score"], 0.0), log_mon, log_move, log_mon * own, log_move * own,
               hidden_mon, hidden_move, hidden_mon * own, hidden_move * own,
               switch, switch * d["rate_dev"][:, None], added & switch, added & ~switch)
    x = np.empty((*valid.shape, len(columns)), np.float32)        # filled in place: this is the largest array
    for i, c in enumerate(columns):
        x[..., i] = c * valid
    return torch.from_numpy(x), torch.from_numpy(valid)


class BeliefLayer:
    """score = v3 score * w0 + beliefs * w. With w = (1, 0, 0, ...) and no added options it is exactly v3."""

    def __init__(self, weights: Optional[torch.Tensor] = None):
        self.weights = weights if weights is not None else torch.tensor([1.0] + [0.0] * (len(FEATURES) - 1))

    def scores(self, x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        return (x @ self.weights).masked_fill(~valid, -torch.inf)

    def fit(self, x, valid, target, l2: float = 1e-4, max_turns: int = 100_000) -> "BeliefLayer":
        """`max_turns` random turns are plenty for this few numbers and keep memory use low."""
        ok = torch.nonzero(target >= 0)[:, 0]
        if len(ok) > max_turns:
            ok = ok[torch.randperm(len(ok), generator=torch.Generator().manual_seed(0))[:max_turns]]
        x, valid, target = x[ok], valid[ok], target[ok]
        w = self.weights.clone().requires_grad_(True)
        start = self.weights.clone()
        opt = torch.optim.LBFGS([w], max_iter=60, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = F.cross_entropy((x @ w).masked_fill(~valid, -torch.inf), target) + l2 * ((w - start) ** 2).sum()
            loss.backward()
            return loss
        opt.step(closure)
        return BeliefLayer(w.detach())

    def save(self, path, **info):
        Path(path).write_text(json.dumps({"features": FEATURES, "weights": self.weights.tolist(), **info}, indent=2))

    @classmethod
    def load(cls, path) -> "BeliefLayer":
        d = json.loads(Path(path).read_text())
        if tuple(d["features"]) != FEATURES:
            raise ValueError(f"{path} was saved with other features. Run `python -m opal.team_belief evaluate` again.")
        return cls(torch.tensor(d["weights"]))


# ============================================================
# 4. TEST: V4 AGAINST V3
# ============================================================

def fold_of(battle_ids: np.ndarray, seed: int) -> np.ndarray:
    return np.array([zlib.crc32(f"belief:{seed}:{b}".encode()) % 2 for b in battle_ids])


def turn_results(scores: torch.Tensor, target: torch.Tensor) -> Dict[str, np.ndarray]:
    """Per turn. An action that is not among the options counts as wrong and has no loss."""
    safe = target.clamp(min=0)
    ok = target >= 0
    top3 = scores.topk(3, -1).indices
    hit3 = (top3 == safe[:, None]) & torch.isfinite(scores.gather(1, top3))
    loss = -scores.log_softmax(-1).gather(1, safe[:, None])[:, 0]
    return {"top1": ((scores.argmax(-1) == target) & ok).numpy().astype(float),
            "top3": (hit3.any(-1) & ok).numpy().astype(float), "covered": ok.numpy().astype(float),
            "loss": np.where(ok, loss, np.nan)}


def bootstrap(diff: np.ndarray, battles: np.ndarray, seed: int, n: int = 2000) -> Tuple[float, float]:
    """95% interval of the mean difference; whole battles are resampled because their turns are related."""
    _, b = np.unique(battles, return_inverse=True)
    total, count = np.bincount(b, diff), np.bincount(b)
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(n):
        i = rng.integers(0, len(total), len(total))
        means.append(total[i].sum() / count[i].sum())
    return tuple(np.percentile(means, [2.5, 97.5]))


def compare(d: Dict[str, np.ndarray], seed: int) -> Tuple[Dict, BeliefLayer, torch.Tensor]:
    x, valid = features(d)
    target = torch.from_numpy(d["wide_target"].astype(np.int64))
    fold = fold_of(d["battle"], seed)
    v4 = torch.empty(len(x), N_WIDE)
    for f in (0, 1):
        test = torch.from_numpy(fold == f)
        layer = BeliefLayer().fit(x, valid, target.masked_fill(test, om.T_NOT_TARGET))
        v4[test] = layer.scores(x[test], valid[test])
    v3 = torch.from_numpy(d["score"]).clone()
    v3[:, om.N_CANDS:] = -torch.inf
    a = turn_results(v3, torch.from_numpy(d["target"].astype(np.int64)))
    b = turn_results(v4, target)
    kind, own = d["target_kind"], d["own_share"] > 0
    groups = {"all": np.ones(len(x), bool), "moves": kind == 1, "switches": kind == 2,
              "player in memory": own, "new player": ~own}
    both = (a["covered"] * b["covered"]) > 0                      # same turns for both, or the loss is not comparable
    report = {"turns": len(x), "battles": len(np.unique(d["battle"])),
              "loss_same_turns": [float(a["loss"][both].mean()), float(b["loss"][both].mean())]}
    for name, g in groups.items():
        if g.any():
            lo, hi = bootstrap((b["top1"] - a["top1"])[g], d["battle"][g], seed)
            report[name] = {"turns": int(g.sum()), "gain_95": [100 * lo, 100 * hi],
                            **{m: [100 * a[m][g].mean(), 100 * b[m][g].mean()] for m in ("top1", "top3", "covered")}}
    return report, BeliefLayer().fit(x, valid, target), v4


def print_report(r: Dict):
    print(f"\n📊 {r['turns']:,} turns from {r['battles']:,} validation battles")
    print(f"{'':18}{'turns':>9}{'v3 top-1':>10}{'v4 top-1':>10}{'gain (95% range)':>24}{'v3 top-3':>10}{'v4 top-3':>10}"
          f"{'v3 cov.':>9}{'v4 cov.':>9}")
    for name in ("all", "moves", "switches", "player in memory", "new player"):
        if name in r:
            g = r[name]
            gain = f"{g['top1'][1] - g['top1'][0]:+.2f} ({g['gain_95'][0]:+.2f} to {g['gain_95'][1]:+.2f})"
            print(f"{name:18}{g['turns']:>9,}{g['top1'][0]:>10.2f}{g['top1'][1]:>10.2f}{gain:>24}"
                  f"{g['top3'][0]:>10.2f}{g['top3'][1]:>10.2f}{g['covered'][0]:>9.1f}{g['covered'][1]:>9.1f}")
    print(f"Loss on turns both versions can get right: v3 {r['loss_same_turns'][0]:.4f}, v4 {r['loss_same_turns'][1]:.4f}")


def evaluate(args):
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    print(f"🖥️  Device: {device}")
    cache = BeliefCache(args.cache_dir or default_belief_dir())
    model, cfg = om.build_model(argparse.Namespace(checkpoint=args.checkpoint, init_checkpoint=None, dropout=0.0), device)
    d = score_cache(model.eval(), cache, cfg["max_seq_len"], device, args.batch_size, args.amp)
    report, layer, _ = compare(d, args.seed)
    print_report(report)
    print("\nLayer fitted on all of these battles:")
    for name, w in zip(FEATURES, layer.weights.tolist()):
        print(f"   {name:42}{w:+.3f}")
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    layer.save(out / "belief_layer.json", belief=cache.meta["belief"], v3_checkpoint=str(args.checkpoint))
    (out / "eval.json").write_text(json.dumps({**report, "belief": cache.meta["belief"]}, indent=2))
    if args.save_scores:
        np.savez(out / "scores.npz", **d)
    print(f"\n💾 {out / 'belief_layer.json'} and eval.json")


def main():
    p = argparse.ArgumentParser(description="OPAL opponent model v4: team belief on top of v3")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("prepare", help="Validation battles -> cache with options and beliefs")
    a.add_argument("--cache-dir", default=None, help="Default: $METAMON_CACHE_DIR/opal/team_belief_v1")
    a.add_argument("--db", default=None, help="Opponent memory. Default: $METAMON_CACHE_DIR/opal/opponent_memory.sqlite")
    a.add_argument("--usage-table", default=None, help="Default: the one in the v3 cache")
    a.add_argument("--workers", type=int, default=8)
    a.add_argument("--max-battles", type=int, default=None)
    a.add_argument("--no-player-history", action="store_true", help="Treat every opponent as new, as in live play")
    a.add_argument("--tokenizer", default="DefaultObservationSpace-v1")
    a.add_argument("--val-split", type=float, default=0.05, help="Must match the other parts")
    a.add_argument("--seed", type=int, default=42, help="Must match the other parts")
    a.set_defaults(func=prepare)
    e = sub.add_parser("evaluate", help="Compare v4 with v3 and save the layer")
    e.add_argument("--checkpoint", required=True, help="Trained v3 model")
    e.add_argument("--cache-dir", default=None)
    e.add_argument("--output-dir", default="opal_checkpoints/opponent_model_v4")
    e.add_argument("--batch-size", type=int, default=64)
    e.add_argument("--no-amp", dest="amp", action="store_false")
    e.add_argument("--device", default="auto")
    e.add_argument("--seed", type=int, default=42)
    e.add_argument("--save-scores", action="store_true", help="Also keep every turn's scores, for experiments")
    e.set_defaults(func=evaluate)
    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

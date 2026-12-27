"""
OPAL Opponent Memory
====================
One SQLite file that remembers opponents between battles, plus a search for the most similar ones.

    battle_records   one row per opponent per battle: Pokemon and moves they revealed, lead,
                     switch rate, result
    player_profiles  the same facts added up per username

During a battle the memory is only read. Keep an `OpponentView` in RAM, update it every turn, and
call `OpponentMemory.search(view)`. Write one record with `add_record(...)` when the battle ends.

Everything is built from what the *other* player could see, never from the opponent's own file.
Validation battles (same split rule as the player and opponent models) are never stored, and the
test only searches battles dated strictly before the one being tested.

    python -m opal.opponent_memory build                  # once: fill the database from replays
    python -m opal.opponent_memory evaluate               # does it beat usage stats alone?
    python -m opal.opponent_memory lookup tyranitar:stoneedge skarmory --lead tyranitar

Needs only numpy, lz4 and tqdm (no torch, no GPU, no metamon import).
"""

import os
import re
import sys
import json
import time
import zlib
import sqlite3
import argparse
import datetime
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field, replace
from multiprocessing import get_context
from multiprocessing.pool import Pool
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

FORMAT = "gen4ou"
SCHEMA = """
CREATE TABLE IF NOT EXISTS battle_records (
    id          INTEGER PRIMARY KEY,
    battle_id   TEXT NOT NULL,
    opponent    TEXT NOT NULL,
    date        TEXT NOT NULL,      -- YYYY-MM-DD
    rating      INTEGER,            -- NULL when unrated
    won         INTEGER NOT NULL,   -- 1 if this opponent won the battle
    turns       INTEGER NOT NULL,
    lead        TEXT NOT NULL,
    switch_rate REAL,               -- voluntary switches / turns, NULL if the battle had one turn
    team        TEXT NOT NULL,      -- JSON {pokemon: [revealed moves]} in order of appearance
    source      TEXT NOT NULL,      -- 'replay' or 'live'
    UNIQUE (battle_id, opponent)
);
CREATE INDEX IF NOT EXISTS idx_records_opponent ON battle_records (opponent, date);
CREATE TABLE IF NOT EXISTS player_profiles (
    opponent    TEXT PRIMARY KEY,
    battles     INTEGER NOT NULL,
    wins        INTEGER NOT NULL,
    first_seen  TEXT NOT NULL,
    last_seen   TEXT NOT NULL,
    switch_rate REAL,               -- mean over the switch_n battles that have one
    switch_n    INTEGER NOT NULL,
    leads       TEXT NOT NULL,      -- JSON {pokemon: battles}
    pokemon     TEXT NOT NULL,      -- JSON {pokemon: battles}
    moves       TEXT NOT NULL       -- JSON {"pokemon:move": battles}
);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


def cache_root() -> str:
    cache = os.environ.get("METAMON_CACHE_DIR")
    if not cache:
        sys.exit("❌ METAMON_CACHE_DIR is not set.")
    return cache


def default_db_path() -> str:
    return os.path.join(cache_root(), "opal", "opponent_memory.sqlite")


def clean(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def is_val_battle(battle_id: str, val_split: float, seed: int) -> bool:
    """Same rule as the player and opponent models, so all parts share one validation set."""
    return zlib.crc32(f"{seed}:{battle_id}".encode()) % 10_000 < int(val_split * 10_000)


# ============================================================
# 1. WHAT THE OPPONENT HAS SHOWN SO FAR (lives in RAM)
# ============================================================

@dataclass
class OpponentView:
    """Call `update` once per state, in order. The database and the search both use this class, so
    a finished battle and a battle in progress are always described in the same way."""
    opponent: Optional[str] = None
    date: Optional[str] = None                       # YYYY-MM-DD
    team: Dict[str, List[str]] = field(default_factory=dict)   # pokemon -> revealed moves
    lead: Optional[str] = None
    turns: int = 0
    switches: int = 0
    _active: Optional[str] = None
    _remaining: int = 6

    def update(self, active: str, moves: Iterable[str], remaining: int):
        if self.lead is None:
            self.lead = active
        else:
            self.turns += 1
            # replacing a fainted Pokemon is not a choice to switch
            if active != self._active and remaining >= self._remaining:
                self.switches += 1
        known = self.team.setdefault(active, [])
        known.extend(m for m in moves if m not in known)
        self._active, self._remaining = active, remaining

    def update_from_state(self, state):
        """`state` is a metamon UniversalState, or the same thing as a dict from a replay file."""
        if isinstance(state, dict):
            mon = state["opponent_active_pokemon"]
            self.update(mon["name"], [m["name"] for m in mon["moves"]], state["opponents_remaining"])
        else:
            mon = state.opponent_active_pokemon
            self.update(mon.name, [m.name for m in mon.moves], state.opponents_remaining)

    @property
    def switch_rate(self) -> Optional[float]:
        return self.switches / self.turns if self.turns else None


# ============================================================
# 2. DATABASE + SEARCH
# ============================================================

@dataclass
class SearchConfig:
    species: float = 0.6        # shared Pokemon / Pokemon seen so far
    moves: float = 0.2          # shared moves / moves seen so far
    switch: float = 0.0         # closeness of the switch rates (no help in the first sample test)
    lead: float = 0.2           # same lead
    recency: float = 0.05       # newer battles win ties (halves every year)
    k: int = 5                  # matches used for guessing hidden Pokemon
    blend: float = 2.0          # weight of the matches next to the usage stats
    own_boost: float = 3.0      # extra weight of battles by the same player


@dataclass
class Match:
    battle_id: str
    opponent: str
    date: str
    won: bool
    lead: str
    switch_rate: Optional[float]
    team: Dict[str, List[str]]
    score: float
    same_player: bool


class OpponentMemory:
    OWN_MIN_OVERLAP = 0.5       # skip a player's old battle if it shares under half of the team seen now

    def __init__(self, path: str):
        self.path = str(path)
        self.db = sqlite3.connect(self.path)
        self.db.executescript(SCHEMA)
        self._index = None
        row = self.db.execute("SELECT value FROM meta WHERE key = 'search_config'").fetchone()
        self.config = SearchConfig(**json.loads(row[0])) if row else SearchConfig()

    def close(self):
        self.db.close()

    def __len__(self):
        return self.db.execute("SELECT COUNT(*) FROM battle_records").fetchone()[0]

    def save_config(self, config: SearchConfig):
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO meta VALUES ('search_config', ?)", (json.dumps(asdict(config)),))
        self.config = config

    # ---------------- writing ----------------

    def _insert(self, r: Dict) -> bool:
        cur = self.db.execute(
            "INSERT OR IGNORE INTO battle_records (battle_id, opponent, date, rating, won, turns, lead, "
            "switch_rate, team, source) VALUES (?,?,?,?,?,?,?,?,?,?)",
            (r["battle_id"], r["opponent"], r["date"], r["rating"], int(r["won"]), r["turns"], r["lead"],
             r["switch_rate"], json.dumps(r["team"], separators=(",", ":")), r["source"]))
        return cur.rowcount == 1

    def add_record(self, view: OpponentView, battle_id: str, won: bool, rating: Optional[int] = None,
                   source: str = "live") -> bool:
        """Save one finished battle and update that player's profile. False if it was already saved."""
        if not view.opponent or not view.date or view.lead is None:
            raise ValueError("The view needs an opponent name, a date and at least one update.")
        r = make_record(view, battle_id, won, rating, source)
        with self.db:
            if not self._insert(r):
                return False
            p = self.profile(r["opponent"])
            self._write_profile(r["opponent"], _add_to_profile(p, r))
        self._index = None                    # the next search reloads the records
        return True

    def add_many(self, records: Iterable[Dict]) -> int:
        """Bulk insert without touching profiles; call rebuild_profiles() afterwards."""
        with self.db:
            n = sum(self._insert(r) for r in records)
        self._index = None
        return n

    def rebuild_profiles(self) -> int:
        profiles: Dict[str, Dict] = {}
        for r in self._rows():
            profiles[r["opponent"]] = _add_to_profile(profiles.get(r["opponent"]), r)
        with self.db:
            self.db.execute("DELETE FROM player_profiles")
            for name, p in profiles.items():
                self._write_profile(name, p)
        return len(profiles)

    def _write_profile(self, name: str, p: Dict):
        self.db.execute(
            "INSERT OR REPLACE INTO player_profiles VALUES (?,?,?,?,?,?,?,?,?,?)",
            (name, p["battles"], p["wins"], p["first_seen"], p["last_seen"], p["switch_rate"], p["switch_n"],
             json.dumps(p["leads"]), json.dumps(p["pokemon"]), json.dumps(p["moves"])))

    # ---------------- reading ----------------

    def _rows(self, parse_team: bool = True) -> Iterable[Dict]:
        cur = self.db.execute("SELECT battle_id, opponent, date, rating, won, turns, lead, switch_rate, team, source "
                              "FROM battle_records ORDER BY date, id")
        names = [c[0] for c in cur.description]
        for row in cur:
            r = dict(zip(names, row))
            if parse_team:
                r["team"] = json.loads(r["team"])
            yield r

    def profile(self, opponent: str) -> Optional[Dict]:
        cur = self.db.execute("SELECT * FROM player_profiles WHERE opponent = ?", (opponent,))
        row = cur.fetchone()
        if row is None:
            return None
        p = dict(zip([c[0] for c in cur.description], row))
        for key in ("leads", "pokemon", "moves"):
            p[key] = json.loads(p[key])
        return p

    def _load_index(self) -> Dict:
        """Everything the search needs, in RAM and sorted by date. For each Pokemon and each
        Pokemon + move there is a list of the records that contain it."""
        species, moves, leads, own = (defaultdict(list) for _ in range(4))
        ids, players, player_ids, dates, rates, teams = [], [], {}, [], [], []
        for i, r in enumerate(self._rows(parse_team=False)):
            ids.append((r["battle_id"], r["opponent"], r["date"], bool(r["won"]), r["lead"], r["switch_rate"]))
            players.append(player_ids.setdefault(r["opponent"], len(player_ids)))
            own[r["opponent"]].append(i)
            dates.append(datetime.date.fromisoformat(r["date"]).toordinal())
            rates.append(np.nan if r["switch_rate"] is None else r["switch_rate"])
            leads[r["lead"]].append(i)
            teams.append(r["team"])            # kept as JSON text: parsed only for the matches returned
            for mon, known in json.loads(r["team"]).items():
                species[mon].append(i)
                for m in known:
                    moves[(mon, m)].append(i)
        as_arrays = lambda d: {k: np.asarray(v, np.int32) for k, v in d.items()}
        return {"ids": ids, "teams": teams, "player": np.asarray(players, np.int32), "own": as_arrays(own),
                "date": np.asarray(dates, np.int32), "rate": np.asarray(rates, np.float32),
                "species": as_arrays(species), "moves": as_arrays(moves), "leads": as_arrays(leads)}

    @property
    def index(self) -> Dict:
        if self._index is None:
            self._index = self._load_index()
        return self._index

    def search(self, view: OpponentView, k: int = 5, config: Optional[SearchConfig] = None,
               before: Optional[str] = None) -> List[Match]:
        """The k most similar past battles. The same player's own battles come first; after that,
        at most one battle per player, so one very active player cannot fill the list.
        `before` (YYYY-MM-DD) hides every battle from that day on."""
        c, ix = config or self.config, self.index
        n = len(ix["ids"])
        today = datetime.date.fromisoformat(before or view.date or datetime.date.today().isoformat()).toordinal()
        if before:
            n = int(np.searchsorted(ix["date"], today, side="left"))
        if n == 0 or not view.team:
            return []

        def count(table, keys):
            out = np.zeros(n, np.float32)
            for key in keys:
                hits = table.get(key)
                if hits is not None:
                    out[hits[:np.searchsorted(hits, n)]] += 1
            return out

        shared = count(ix["species"], view.team) / len(view.team)
        score = c.species * shared + c.lead * count(ix["leads"], [view.lead])
        seen_moves = [(mon, m) for mon, known in view.team.items() for m in known]
        if seen_moves and c.moves:
            score += c.moves * count(ix["moves"], seen_moves) / len(seen_moves)
        if view.switch_rate is not None and c.switch:
            score += c.switch * (1 - np.abs(np.nan_to_num(ix["rate"][:n], nan=0.5) - view.switch_rate))
        if c.recency:
            score += c.recency * np.exp2(-np.maximum(today - ix["date"][:n], 0) / 365.0)

        picked = []
        own = ix["own"].get(view.opponent)
        if own is not None:
            own = own[:np.searchsorted(own, n)]
            own = own[shared[own] >= self.OWN_MIN_OVERLAP]
            own = own[np.argsort(-score[own], kind="stable")][:k]
            picked = [(int(i), True) for i in own]
        skip = {int(ix["player"][i]) for i, _ in picked}
        if view.opponent in ix["own"]:
            skip.add(int(ix["player"][ix["own"][view.opponent][0]]))
        pool = min(n, 8 * k + 64)
        while len(picked) < k:
            order = np.argpartition(-score, pool - 1)[:pool]
            order = order[np.argsort(-score[order], kind="stable")]
            others, used = [], set(skip)
            for i in order:
                p = int(ix["player"][i])
                if p not in used and shared[i] > 0:
                    used.add(p)
                    others.append((int(i), False))
                    if len(picked) + len(others) == k:
                        break
            if len(picked) + len(others) == k or pool == n:
                picked += others
                break
            pool = min(n, pool * 4)            # one player filled the pool: look further down
        return [Match(*ix["ids"][i], team=json.loads(ix["teams"][i]), score=float(score[i]), same_player=own_)
                for i, own_ in picked]


def make_record(view: OpponentView, battle_id: str, won: bool, rating: Optional[int], source: str) -> Dict:
    return {"battle_id": battle_id, "opponent": view.opponent, "date": view.date, "rating": rating, "won": won,
            "turns": view.turns, "lead": view.lead, "switch_rate": view.switch_rate,
            "team": view.team, "source": source}


def _add_to_profile(p: Optional[Dict], r: Dict) -> Dict:
    p = p or {"battles": 0, "wins": 0, "first_seen": r["date"], "last_seen": r["date"], "switch_rate": None,
              "switch_n": 0, "leads": {}, "pokemon": {}, "moves": {}}
    p["battles"] += 1
    p["wins"] += int(r["won"])
    p["first_seen"], p["last_seen"] = min(p["first_seen"], r["date"]), max(p["last_seen"], r["date"])
    if r["switch_rate"] is not None:
        p["switch_n"] += 1
        old = p["switch_rate"] or 0.0
        p["switch_rate"] = old + (r["switch_rate"] - old) / p["switch_n"]
    p["leads"][r["lead"]] = p["leads"].get(r["lead"], 0) + 1
    for mon, known in r["team"].items():
        p["pokemon"][mon] = p["pokemon"].get(mon, 0) + 1
        for m in known:
            p["moves"][f"{mon}:{m}"] = p["moves"].get(f"{mon}:{m}", 0) + 1
    return p


# ============================================================
# 3. TURNING MATCHES INTO GUESSES AND A SUMMARY
# ============================================================

def vote(matches: List[Match], seen: Iterable[str], own_boost: float) -> Dict[str, float]:
    """Share of the matches (weighted by similarity) that had each Pokemon not seen yet."""
    weights = [m.score * (own_boost if m.same_player else 1.0) for m in matches]
    total, seen, out = sum(weights), set(seen), defaultdict(float)
    for m, w in zip(matches, weights):
        for mon in m.team:
            if mon not in seen:
                out[mon] += w / total
    return out


def summarize(memory: OpponentMemory, view: OpponentView, matches: List[Match], before: Optional[str] = None) -> str:
    """Short plain-text summary for the strategist."""
    if not matches:
        return "No similar past opponents in memory."
    lines, own = [], [m for m in matches if m.same_player]
    p = memory.profile(view.opponent) if view.opponent and not before else None   # profiles cover all dates
    if p:
        lead, n_lead = max(p["leads"].items(), key=lambda x: x[1])
        rate = "" if p["switch_rate"] is None else f", switches on {p['switch_rate']:.0%} of turns"
        lines.append(f"You have met {view.opponent} in {p['battles']} saved battle(s): won {p['wins']}, "
                     f"most common lead {lead} ({n_lead}){rate}.")
    if own:
        lines.append(f"{len(own)} of the {len(matches)} matches below are this player's own battles.")
    n = len(matches)
    unseen = Counter(mon for m in matches for mon in m.team if mon not in view.team)
    likely = [(mon, c) for mon, c in unseen.most_common(4) if c >= 2]
    if likely:
        lines.append("Not seen yet: " + ", ".join(f"{c} of {n} similar teams also had {mon}" for mon, c in likely) + ".")
    for mon, known in view.team.items():
        with_mon = [m.team[mon] for m in matches if mon in m.team]
        extra = Counter(mv for ms in with_mon for mv in ms if mv not in known)
        likely = [(mv, c) for mv, c in extra.most_common(4 - len(known)) if c >= 2] if len(known) < 4 else []
        if likely:
            lines.append(f"{mon} may also have " + ", ".join(f"{mv} ({c} of {len(with_mon)})" for mv, c in likely) + ".")
    return "\n".join(lines) or f"{n} similar battles found, but they have nothing in common beyond what you have seen."


class UsageStats:
    """Smogon monthly usage stats: the baseline the memory has to beat (same score that
    opal.opponent_model uses to order unseen switches)."""
    def __init__(self, root: str):
        self.root = root
        self.months = sorted(f[:-5] for f in os.listdir(root) if f.endswith(".json"))
        self._cache = {}

    def month_for(self, date: str) -> Tuple[str, bool]:
        """Latest month before the battle's month, and whether there was one."""
        earlier = [m for m in self.months if m < date[:7]]
        return (earlier[-1], True) if earlier else (self.months[0], False)

    def scores(self, date: str, seen: Iterable[str]) -> Dict[str, float]:
        month, _ = self.month_for(date)
        if month not in self._cache:
            with open(os.path.join(self.root, f"{month}.json")) as f:
                raw = json.load(f)
            total = sum(e.get("count", 0) for e in raw.values()) or 1
            share = {clean(k): min(6.0 * e.get("count", 0) / total, 1.0) for k, e in raw.items()}
            mates = {clean(k): {clean(m): float(v) for m, v in e.get("teammates", {}).items()
                                if m not in ("Other", "Nothing", "")} for k, e in raw.items()}
            self._cache[month] = share, mates
        share, mates = self._cache[month]
        seen, out = set(seen), dict(share)
        for mon in seen:
            for mate, v in mates.get(mon, {}).items():
                out[mate] = out.get(mate, 0.0) + v
        return {mon: s for mon, s in out.items() if mon not in seen}


# ============================================================
# 4. BUILD FROM REPLAYS
# ============================================================

def parse_filename(path: str) -> Dict:
    """{battle id}_{rating}_{player}_vs_{opponent}_{MM-DD-YYYY}_{WIN/LOSS}.json[.lz4]"""
    head, date, result = os.path.basename(path).split(".json")[0].rsplit("_", 2)
    battle_id, rating, names = head.split("_", 2)
    return {"battle_id": battle_id, "rating": int(rating) if rating.isdigit() else None,
            "opponent": names.split("_vs_", 1)[1], "opponent_won": result == "LOSS",
            "date": datetime.datetime.strptime(date, "%m-%d-%Y").date().isoformat()}


def load_states(path: str) -> List[Dict]:
    if path.endswith(".lz4"):
        import lz4.frame
        with lz4.frame.open(path, "rb") as f:
            return json.loads(f.read())["states"]
    with open(path) as f:
        return json.load(f)["states"]


def _record_worker(path: str):
    try:
        info, view = parse_filename(path), OpponentView()
        view.opponent, view.date = info["opponent"], info["date"]
        for s in load_states(path):
            view.update_from_state(s)
        if view.lead is None:
            return None, "empty"
        return make_record(view, info["battle_id"], info["opponent_won"], info["rating"], "replay"), None
    except Exception as e:
        return None, f"{type(e).__name__}: {e} ({os.path.basename(path)})"


def list_replays(val: bool, args) -> List[str]:
    root = os.path.join(cache_root(), "parsed-replays", FORMAT)
    by_battle = defaultdict(list)
    for f in os.listdir(root):
        if ".json" in f:
            by_battle[f.split("_")[0]].append(os.path.join(root, f))
    battles = sorted(b for b in by_battle if is_val_battle(b, args.val_split, args.seed) == val)
    if args.max_battles and args.max_battles < len(battles):
        rng = np.random.default_rng(args.seed)
        battles = [battles[i] for i in sorted(rng.choice(len(battles), args.max_battles, replace=False))]
    return [f for b in battles for f in sorted(by_battle[b])]


def build(args):
    from tqdm import tqdm
    db = Path(args.db or default_db_path())
    if db.exists():
        if not args.overwrite:
            sys.exit(f"❌ {db} already exists. Pass --overwrite to rebuild it (this also drops saved live battles).")
        db.unlink()
    db.parent.mkdir(parents=True, exist_ok=True)
    files = list_replays(False, args)
    print(f"🧠 Building {db} from {len(files):,} training files with {args.workers} workers")
    memory, t0, skipped, batch, added = OpponentMemory(str(db)), time.time(), [], [], 0
    with get_context("fork").Pool(args.workers) as pool:
        for record, err in tqdm(pool.imap(_record_worker, files, chunksize=32), total=len(files), desc="Replays"):
            if err:
                skipped.append(err)
                continue
            batch.append(record)
            if len(batch) >= 5000:
                added += memory.add_many(batch)
                batch = []
    added += memory.add_many(batch)
    players = memory.rebuild_profiles()
    with memory.db:
        memory.db.execute("INSERT OR REPLACE INTO meta VALUES ('build', ?)", (json.dumps(
            {"files": len(files), "records": added, "skipped": len(skipped), "val_split": args.val_split,
             "seed": args.seed, "max_battles": args.max_battles}),))
    print(f"✅ {added:,} battle records, {players:,} players, {db.stat().st_size / 1e6:.0f} MB, "
          f"{time.time() - t0:.0f}s. Skipped files: {len(skipped)}")
    for err in skipped[:5]:
        print(f"   ⚠️  {err}")


# ============================================================
# 5. TEST: HIDDEN POKEMON, MEMORY vs USAGE STATS
# ============================================================

def _query_worker(path: str):
    """One question each time the opponent reveals a new Pokemon: which others will they show later?
    Answers come from the same (viewer's) file, so team slots that metamon filled in are not used."""
    try:
        info, view, questions = parse_filename(path), OpponentView(), []
        view.opponent, view.date = info["opponent"], info["date"]
        for s in load_states(path):
            n = len(view.team)
            view.update_from_state(s)
            if len(view.team) > n:
                questions.append(replace(view, team={mon: list(ms) for mon, ms in view.team.items()}))
        return info["battle_id"], [(q, set(view.team) - set(q.team)) for q in questions
                                   if len(q.team) < len(view.team)], None
    except Exception as e:
        return None, [], f"{type(e).__name__}: {e} ({os.path.basename(path)})"


def load_questions(files: List[str], workers: int, desc: str):
    from tqdm import tqdm
    out, errors = [], 0
    with get_context("fork").Pool(workers) as pool:
        for battle_id, qs, err in tqdm(pool.imap(_query_worker, files, chunksize=32), total=len(files), desc=desc):
            errors += err is not None
            out += [(battle_id, view, hidden) for view, hidden in qs]
    if errors:
        print(f"   ⚠️  {errors} files could not be read")
    return out


def rank(scores: Dict[str, float], extra: Dict[str, float], blend: float) -> List[str]:
    total = {m: scores.get(m, 0.0) + blend * extra.get(m, 0.0) for m in set(scores) | set(extra)}
    return sorted(total, key=lambda m: (-total[m], m))


def grade(guesses: List[str], hidden: set) -> Tuple[float, float]:
    return float(guesses[0] in hidden), len(set(guesses[:5]) & hidden) / min(len(hidden), 5)


SEARCH_GRID = [dict(species=s, moves=m, switch=w, lead=l) for s, m, w, l in (
    (.5, .3, .2, 0), (.7, .3, 0, 0), (.6, .3, .1, 0), (.5, .3, 0, .2), (.4, .5, 0, .1),
    (.6, .2, 0, .2), (.4, .3, 0, .3), (.45, .3, .05, .2))]
K_GRID, BLEND_GRID, BOOST_GRID = (5, 10, 25, 50), (1.0, 2.0, 4.0, 8.0, 16.0), (1.0, 3.0, 10.0)

_S = {}     # memory, usage stats and questions; set before the pool starts, so forked workers share them


def _pool(workers: int, **shared) -> Pool:
    shared["memory"].index                                 # load once, in the parent
    _S.update(shared)
    return get_context("fork").Pool(workers)


def _tune_worker(weights: Dict) -> List[Tuple[float, SearchConfig]]:
    memory, questions, base = _S["memory"], _S["questions"], _S["base"]
    c, results = replace(SearchConfig(), **weights), []
    found = [memory.search(v, k=max(K_GRID), config=c, before=v.date) for _, v, _ in questions]
    for k in K_GRID:
        for boost in BOOST_GRID:
            votes = [vote(ms[:k], v.team, boost) if ms else {} for ms, (_, v, _) in zip(found, questions)]
            for blend in BLEND_GRID:
                top5 = np.mean([grade(rank(b, vt, blend), h)[1] for b, vt, (_, _, h) in zip(base, votes, questions)])
                results.append((float(top5), replace(c, k=k, blend=blend, own_boost=boost)))
    return results


def tune(memory: OpponentMemory, usage: UsageStats, questions, workers: int) -> Tuple[SearchConfig, SearchConfig]:
    """Pick the weights on training battles only. Returns the best overall and the best with k=5."""
    from tqdm import tqdm
    base = [usage.scores(v.date, v.team) for _, v, _ in questions]
    with _pool(workers, memory=memory, questions=questions, base=base) as pool:
        results = [r for rs in tqdm(pool.imap(_tune_worker, SEARCH_GRID), total=len(SEARCH_GRID),
                                    desc="Tuning on training battles") for r in rs]
    pick = lambda rs: max(rs, key=lambda x: x[0])[1]
    return pick(results), pick([r for r in results if r[1].k == 5])


def _test_worker(i: int):
    memory, usage, best, best5 = _S["memory"], _S["usage"], _S["best"], _S["best5"]
    _, v, hidden = _S["questions"][i]
    base = usage.scores(v.date, v.team)
    found = memory.search(v, k=best.k, config=best, before=v.date)
    found5 = memory.search(v, k=5, config=best5, before=v.date)
    own = [m for m in found if m.same_player]
    votes = [({}, 0.0), (vote(own, v.team, 1.0), best.blend), (vote(found5, v.team, best5.own_boost), best5.blend),
             (vote(found, v.team, best.own_boost), best.blend)]
    return ([grade(rank(base, vt, blend), hidden) for vt, blend in votes],
            (len(v.team), bool(own), usage.month_for(v.date)[1]))


def evaluate(args):
    from tqdm import tqdm
    path = args.db or default_db_path()
    if not os.path.exists(path):
        sys.exit(f"❌ No database at {path}. Run `python -m opal.opponent_memory build` first.")
    memory = OpponentMemory(path)
    built = json.loads(memory.db.execute("SELECT value FROM meta WHERE key = 'build'").fetchone()[0])
    if (built["val_split"], built["seed"]) != (args.val_split, args.seed):
        sys.exit(f"❌ The database was built with val_split={built['val_split']}, seed={built['seed']}. Use the same.")
    usage = UsageStats(os.path.join(cache_root(), "usage-stats", "movesets_data", "gen4", "ou"))
    print(f"🧠 {path}: {len(memory):,} records")

    if args.tune_battles:
        # self-matches are impossible: a battle only searches earlier days
        tune_args = argparse.Namespace(**{**vars(args), "max_battles": args.tune_battles})
        qs = load_questions(list_replays(False, tune_args), args.workers, "Reading tuning battles")
        best, best5 = tune(memory, usage, qs, args.workers)
        memory.save_config(best)
        print(f"🔧 Best weights (saved in the database): {best}\n🔧 Best with 5 matches: {best5}")
    else:
        best = memory.config
        best5 = replace(best, k=5)

    questions = load_questions(list_replays(True, args), args.workers, "Reading validation battles")
    methods = ["usage stats alone", "+ own past battles only", "+ 5 matches", f"+ {best.k} matches (tuned)"]
    with _pool(args.workers, memory=memory, usage=usage, questions=questions, best=best, best5=best5) as pool:
        results = list(tqdm(pool.imap(_test_worker, range(len(questions)), chunksize=64), total=len(questions),
                            desc="Testing"))
    rows, groups = zip(*results)
    x = np.asarray(rows)                                   # [questions, methods, (top-1, recall@5)]
    ids = np.unique([q[0] for q in questions], return_inverse=True)[1]
    seen_n, met, has_usage = (np.asarray(g) for g in zip(*groups))

    def gain(mask, method, metric):
        """Mean gain over usage stats with a 95% interval, resampling whole battles."""
        d = x[mask, method, metric] - x[mask, 0, metric]
        sums, counts = np.bincount(ids[mask], d), np.bincount(ids[mask])
        sums, counts = sums[counts > 0], counts[counts > 0]
        draws = np.random.default_rng(0).integers(0, len(sums), (1000, len(sums)))
        boot = sums[draws].sum(1) / counts[draws].sum(1)
        return d.mean(), *np.percentile(boot, (2.5, 97.5))

    slices = [("ALL", np.ones(len(x), bool)), ("met this player before", met), ("new player", ~met),
              ("battles with earlier usage stats", has_usage), ("battles older than the usage stats", ~has_usage)]
    slices += [(f"{n} Pokemon seen", seen_n == n) for n in range(1, 6)]
    report = {"config": asdict(best), "config_5_matches": asdict(best5), "records": len(memory), "slices": {}}
    print("\nHidden Pokemon the opponent showed later in the battle. Gains are vs usage stats alone [95% interval].")
    print("top-1 = the first guess was right; top-5 = share of the hidden Pokemon found in five guesses")
    for name, mask in slices:
        if not mask.any():
            continue
        print(f"\n{name} ({int(mask.sum()):,} questions, {len(np.unique(ids[mask])):,} battles)")
        report["slices"][name] = {"questions": int(mask.sum())}
        for i, method in enumerate(methods):
            if i == 2 and best == best5:
                continue                       # same as the tuned row
            cells = []
            for j, metric in enumerate(("top1", "top5")):
                value = float(x[mask, i, j].mean())
                d, lo, hi = gain(mask, i, j) if i else (0.0, 0.0, 0.0)
                report["slices"][name].setdefault(method, {})[metric] = {"value": value, "gain": float(d),
                                                                         "low": float(lo), "high": float(hi)}
                cells.append(f"{value:6.1%}" + (f" ({d * 100:+5.1f} [{lo * 100:+.1f}, {hi * 100:+.1f}])" if i else " " * 22))
            print(f"   {method:26s} top-1 {cells[0]}   top-5 {cells[1]}")
    out = Path(path).with_name("opponent_memory_eval.json")
    out.write_text(json.dumps(report, indent=2))
    new = report["slices"].get("new player", {}).get(methods[3], {}).get("top5")
    if new:
        print("\n➡️  " + ("Similar opponents help even against new players: use the full memory." if new["low"] > 0 else
                          "No clear gain against new players: use memory for repeat opponents only."))
    print(f"📝 Saved to {out}")


def lookup(args):
    memory = OpponentMemory(args.db or default_db_path())
    view = OpponentView(opponent=args.opponent, date=args.date)
    for item in args.seen:
        mon, _, ms = item.partition(":")
        view.team[clean(mon)] = [clean(m) for m in ms.split(",") if m]
    view.lead = clean(args.lead) if args.lead else next(iter(view.team))
    matches = memory.search(view, k=args.k, before=args.date)
    for m in matches:
        print(f"{m.score:.2f} {m.date} {m.opponent}{' (same player)' if m.same_player else ''}: {', '.join(m.team)}")
    print("\n" + summarize(memory, view, matches, before=args.date))


def main():
    p = argparse.ArgumentParser(description="OPAL opponent memory")
    sub = p.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--db", default=None, help="Default: $METAMON_CACHE_DIR/opal/opponent_memory.sqlite")
    split = argparse.ArgumentParser(add_help=False)
    split.add_argument("--workers", type=int, default=8)
    split.add_argument("--max-battles", type=int, default=None, help="Only use a random subset (quick test)")
    split.add_argument("--val-split", type=float, default=0.05, help="Must match the model runs")
    split.add_argument("--seed", type=int, default=42, help="Must match the model runs")

    pb = sub.add_parser("build", parents=[common, split], help="Fill the database from the training replays")
    pb.add_argument("--overwrite", action="store_true")
    pb.set_defaults(func=build)
    pe = sub.add_parser("evaluate", parents=[common, split], help="Compare with usage stats on validation battles")
    pe.add_argument("--tune-battles", type=int, default=500,
                    help="Training battles used to choose the weights; 0 keeps the saved ones")
    pe.set_defaults(func=evaluate)
    pl = sub.add_parser("lookup", parents=[common], help="Try a search by hand")
    pl.add_argument("seen", nargs="+", help="pokemon or pokemon:move1,move2")
    pl.add_argument("--opponent", default=None)
    pl.add_argument("--lead", default=None, help="Default: the first Pokemon listed")
    pl.add_argument("--date", default=None, help="Only search battles before this day (YYYY-MM-DD)")
    pl.add_argument("-k", type=int, default=5)
    pl.set_defaults(func=lookup)
    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

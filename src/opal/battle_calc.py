"""
OPAL battle calculations (Gen 4)
================================
Quick estimates of what an action would do: type advantage, damage, knockout chance, speed order and
entry-hazard damage. opal.opponent_model uses them to describe each option the opponent has.

Hidden details (stats, items, abilities) are never read from the opponent's file. They are estimated from
the usage stats that opal.opponent_model already picks for the battle's date, so the results are averages
over common sets, not exact values:

    stats   : average over the species' common EV spreads and natures
    items   : the revealed item, otherwise the average effect of its common items
    ability : the revealed ability, otherwise its most common one

Metamon's game data (moves, types, base stats) is used for everything else.
"""

import math
import os
from functools import lru_cache
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

os.environ.setdefault("METAMON_ALLOW_ANY_POKE_ENV", "True")

from metamon.backend.replay_parser.str_parsing import clean_name, move_name, pokemon_name
from metamon.backend.showdown_dex.dex import Dex

GEN = 4
DEX = Dex.from_gen(GEN)
STATS = ("hp", "atk", "def", "spa", "spd", "spe")
DEFAULT_SPREAD = ("Serious", (84, 84, 84, 84, 84, 84))
HAZARDS = ("stealthrock", "spikes", "toxicspikes")

TYPE_ITEMS = {
    "blackbelt": "fighting", "blackglasses": "dark", "charcoal": "fire", "dragonfang": "dragon",
    "hardstone": "rock", "magnet": "electric", "metalcoat": "steel", "miracleseed": "grass",
    "mysticwater": "water", "nevermeltice": "ice", "poisonbarb": "poison", "sharpbeak": "flying",
    "silkscarf": "normal", "silverpowder": "bug", "softsand": "ground", "spelltag": "ghost",
    "twistedspoon": "psychic", "seaincense": "water", "waveincense": "water", "oddincense": "psychic",
    "rockincense": "rock", "roseincense": "grass",
    "dracoplate": "dragon", "dreadplate": "dark", "earthplate": "ground", "fistplate": "fighting",
    "flameplate": "fire", "icicleplate": "ice", "insectplate": "bug", "ironplate": "steel",
    "meadowplate": "grass", "mindplate": "psychic", "skyplate": "flying", "splashplate": "water",
    "spookyplate": "ghost", "stoneplate": "rock", "toxicplate": "poison", "zapplate": "electric",
}
RESIST_BERRIES = {
    "babiriberry": "steel", "chartiberry": "rock", "chilanberry": "normal", "chopleberry": "fighting",
    "cobaberry": "flying", "colburberry": "dark", "habanberry": "dragon", "kasibberry": "ghost",
    "kebiaberry": "poison", "occaberry": "fire", "passhoberry": "water", "payapaberry": "psychic",
    "rindoberry": "grass", "shucaberry": "ground", "tangaberry": "bug", "wacanberry": "electric",
    "yacheberry": "ice",
}
IMMUNE_ABILITIES = {
    "levitate": "ground", "flashfire": "fire", "voltabsorb": "electric", "motordrive": "electric",
    "waterabsorb": "water", "dryskin": "water",
}
PINCH_ABILITIES = {"overgrow": "grass", "blaze": "fire", "torrent": "water", "swarm": "bug"}
FIXED_POWER = {"return": 102, "frustration": 102, "hiddenpower": 70, "magnitude": 71, "naturalgift": 80,
               "punishment": 60, "fling": 30, "trumpcard": 50, "present": 52, "triplekick": 20}
FIXED_DAMAGE = {"dragonrage": 40, "sonicboom": 20}
SELF_HEAL = {"healorder", "milkdrink", "moonlight", "morningsun", "recover", "rest", "roost", "slackoff",
             "softboiled", "synthesis", "wish"}


class Move(NamedTuple):
    name: str
    type: str
    category: str        # physical / special / status
    power: int
    accuracy: float
    priority: int
    status: Optional[str]
    hits: float


class Mon(NamedTuple):
    """One Pokemon as the calculator sees it. Hashable, so results can be cached."""
    name: str
    types: Tuple[str, ...]
    level: int
    stats: Tuple[int, ...]                          # estimated final stats, order of STATS
    items: Tuple[Tuple[str, float], ...]            # ((item, probability), ...)
    ability: str
    speeds: Tuple[Tuple[int, float], ...]           # ((speed without boosts, probability), ...)
    boosts: Tuple[int, int, int, int, int] = (0, 0, 0, 0, 0)     # atk, def, spa, spd, spe
    status: str = "nostatus"


# ============================================================
# Game data
# ============================================================

@lru_cache(None)
def get_move(name: str, hidden_power_type: str = "normal") -> Optional[Move]:
    entry = DEX.moves.get(name) or (DEX.moves.get("vicegrip") if name == "visegrip" else None)
    if entry is None:
        return None
    acc = entry["accuracy"]
    hits = entry.get("multihit", 1)
    hits = 3.0 if isinstance(hits, list) else float(hits)
    category = entry["category"].lower()
    return Move(
        name=name,
        type=hidden_power_type if name == "hiddenpower" else entry["type"].lower(),
        category=category,
        power=FIXED_POWER.get(name, entry["basePower"]) if category != "status" else 0,
        accuracy=1.0 if acc is True else acc / 100.0,
        priority=entry.get("priority", 0),
        status=entry.get("status") if category == "status" else None,
        hits=2.0 if name == "triplekick" else hits,
    )


@lru_cache(None)
def dex_entry(species: str) -> Optional[Dict]:
    return DEX.pokedex.get(species)


@lru_cache(None)
def effectiveness(move_type: str, types: Tuple[str, ...]) -> float:
    mult = 1.0
    for t in types:
        row = DEX.type_chart.get(t.upper())
        if row is not None:
            mult *= row.get(move_type.upper(), 1.0)
    return mult


def final_stat(stat: str, base: int, ev: float, nature: float, level: int, iv: int = 31) -> int:
    core = (2 * base + iv + int(ev) // 4) * level // 100
    if stat == "hp":
        return 1 if base == 1 else core + level + 10
    return int((core + 5) * nature)


def boost_mult(stage: int) -> float:
    stage = max(-6, min(6, stage))
    return (2 + stage) / 2 if stage >= 0 else 2 / (2 - stage)


# ============================================================
# Usage stats -> estimated sets
# ============================================================

def parse_spread(text: str) -> Optional[Tuple[str, Tuple[int, ...]]]:
    """'Jolly:0/252/0/0/4/252' -> ('Jolly', (0, 252, 0, 0, 4, 252)); None for 'Other' and 'Nothing'."""
    nature, _, evs = text.partition(":")
    parts = evs.split("/")
    if len(parts) != 6 or nature.lower() not in DEX.natures:
        return None
    return nature, tuple(int(p) for p in parts)


def _known(dist: Optional[Dict[str, float]]) -> List[Tuple[str, float]]:
    items = [(k, float(v)) for k, v in (dist or {}).items() if k not in ("Other", "Nothing", "") and v > 0]
    total = sum(v for _, v in items)
    return [(k, v / total) for k, v in sorted(items, key=lambda x: -x[1])] if total else []


def summarise_usage(entry: Dict) -> Dict:
    """The part of one species' usage stats that the calculations need (stored in the usage table)."""
    spreads: Dict = {}
    for text, p in (entry.get("spreads") or {}).items():
        s = parse_spread(text)
        if s is not None and p > 0:
            spreads[s] = spreads.get(s, 0.0) + float(p)
    top = sorted(spreads.items(), key=lambda x: -x[1])[:8]
    total = sum(p for _, p in top)
    hp_types = _known({k.split()[-1].lower(): v for k, v in (entry.get("moves") or {}).items()
                       if k.lower().startswith("hidden power ")})
    return {
        "spreads": [(nature, evs, p / total) for (nature, evs), p in top],
        "items": [(clean_name(k), p) for k, p in _known(entry.get("items"))[:8]],
        "abilities": [(clean_name(k), p) for k, p in _known(entry.get("abilities"))[:3]],
        "hidden_power": hp_types[0][0] if hp_types else "normal",
    }


class SetGuesser:
    """Builds `Mon` objects for one month of usage stats, filling hidden details with common ones."""

    def __init__(self, species_stats: Dict[str, Dict]):
        self.stats = species_stats
        self._sets: Dict = {}

    def usage(self, species: str) -> Dict:
        return (self.stats.get(species) or {}).get("sets") or {}

    def hidden_power_type(self, species: str) -> str:
        return self.usage(species).get("hidden_power", "normal")

    def move(self, name: str, species: str) -> Optional[Move]:
        return get_move(name, self.hidden_power_type(species) if name == "hiddenpower" else "normal")

    def _estimate(self, species: str, level: int):
        key = (species, level)
        if key not in self._sets:
            entry = dex_entry(species)
            if entry is None:
                self._sets[key] = None
            else:
                base = entry["baseStats"]
                spreads = self.usage(species).get("spreads") or [(*DEFAULT_SPREAD, 1.0)]
                mean, speeds = [0.0] * 6, {}
                for nature, evs, p in spreads:
                    nat = DEX.natures[nature.lower()]
                    row = [final_stat(s, base[s], evs[i], nat.get(s, 1), level) for i, s in enumerate(STATS)]
                    mean = [m + p * x for m, x in zip(mean, row)]
                    speeds[row[5]] = speeds.get(row[5], 0.0) + p
                self._sets[key] = (tuple(max(1, round(m)) for m in mean), tuple(speeds.items()),
                                   tuple(t.lower() for t in entry["types"]))
        return self._sets[key]

    def build(self, species: str, level: int = 100, item: Optional[str] = None, ability: Optional[str] = None,
              types: Optional[Sequence[str]] = None, boosts=(0, 0, 0, 0, 0), status: str = "nostatus") -> Optional[Mon]:
        est = self._estimate(species, level)
        if est is None:
            return None
        stats, speeds, dex_types = est
        use = self.usage(species)
        if item in (None, "unknownitem"):
            items = tuple(use.get("items") or (("noitem", 1.0),))
        else:
            items = ((item, 1.0),)
        if ability in (None, "unknownability"):
            common = use.get("abilities")
            ability = common[0][0] if common else clean_name(dex_entry(species)["abilities"]["0"])
        real = tuple(t for t in (types or ()) if t != "notype")
        return Mon(species, real or dex_types, level, stats, items, ability, speeds, tuple(boosts), status)


# ============================================================
# Damage
# ============================================================

def move_power(move: Move, atk: Mon, dfn: Mon, atk_hp: float, dfn_hp: float) -> float:
    n = move.name
    if n == "gyroball":
        ratio = _speed(dfn, dfn.speeds[0][0]) / max(_speed(atk, atk.speeds[0][0]), 1)
        return min(150.0, 1 + 25 * ratio)
    if n in ("grassknot", "lowkick"):
        kg = (dex_entry(dfn.name) or {}).get("weightkg", 50)
        return next(p for limit, p in ((10, 20), (25, 40), (50, 60), (100, 80), (200, 100), (1e9, 120)) if kg < limit)
    if n in ("eruption", "waterspout"):
        return max(1.0, 150 * atk_hp)
    if n in ("crushgrip", "wringout"):
        return 1 + 120 * dfn_hp
    if n in ("flail", "reversal"):
        x = atk_hp * 64
        return next(p for limit, p in ((2, 200), (6, 150), (13, 100), (22, 80), (43, 40), (1e9, 20)) if x < limit)
    if n == "facade" and atk.status in ("brn", "psn", "tox", "par"):
        return 140.0
    if n == "brine" and dfn_hp <= 0.5:
        return 130.0
    return float(move.power)


def _attack_item(item: str, move: Move, eff: float, species: str) -> float:
    if item == "lifeorb":
        return 1.3
    if item == "choiceband":
        return 1.5 if move.category == "physical" else 1.0
    if item == "choicespecs":
        return 1.5 if move.category == "special" else 1.0
    if item == "expertbelt":
        return 1.2 if eff > 1 else 1.0
    if TYPE_ITEMS.get(item) == move.type:
        return 1.2
    if item == "muscleband":
        return 1.1 if move.category == "physical" else 1.0
    if item == "wiseglasses":
        return 1.1 if move.category == "special" else 1.0
    if item == "lightball" and species == "pikachu":
        return 2.0
    if item == "thickclub" and species in ("marowak", "cubone") and move.category == "physical":
        return 2.0
    return 1.0


def _defend_item(item: str, move: Move, eff: float) -> float:
    return 0.5 if RESIST_BERRIES.get(item) == move.type and (eff > 1 or move.type == "normal") else 1.0


def type_multiplier(move: Move, atk: Mon, dfn: Mon) -> float:
    """Type advantage including the abilities that change it. 0 = no effect."""
    types = dfn.types
    if atk.ability == "scrappy" and move.type in ("normal", "fighting"):
        types = tuple(t for t in types if t != "ghost")
    eff = effectiveness(move.type, types)
    if atk.ability != "moldbreaker":
        if IMMUNE_ABILITIES.get(dfn.ability) == move.type:
            return 0.0
        if dfn.ability == "wonderguard" and eff <= 1 and move.category != "status":
            return 0.0
    return eff


@lru_cache(maxsize=2 ** 18)
def max_roll(move: Move, atk: Mon, dfn: Mon, atk_hp: float, dfn_hp: float, weather: str, screen: str) -> float:
    """Highest non-critical damage as a share of the target's full HP. The lowest roll is 85% of it."""
    eff = type_multiplier(move, atk, dfn)
    if move.category == "status" or eff == 0:
        return 0.0
    hp = dfn.stats[0]
    if move.name in ("seismictoss", "nightshade"):
        return atk.level / hp
    if move.name in FIXED_DAMAGE:
        return FIXED_DAMAGE[move.name] / hp
    if move.name == "superfang":
        return 0.5 * dfn_hp
    if move.name == "endeavor":
        return max(0.0, dfn_hp - atk_hp * atk.stats[0] / hp)
    power = move_power(move, atk, dfn, atk_hp, dfn_hp)
    if power <= 0:
        return 0.0

    physical = move.category == "physical"
    a = atk.stats[1 if physical else 3] * boost_mult(atk.boosts[0 if physical else 2])
    d = dfn.stats[2 if physical else 4] * boost_mult(dfn.boosts[1 if physical else 3])
    statused = atk.status not in ("nostatus", "fnt")
    breaks = atk.ability == "moldbreaker"

    if atk.ability == "technician" and power <= 60:
        power *= 1.5
    if atk.ability == "ironfist" and "punch" in move.name and move.name != "suckerpunch":
        power *= 1.2
    if atk.ability == "reckless" and move.name in ("bravebird", "doubleedge", "flareblitz", "headsmash", "submission",
                                                   "takedown", "volttackle", "woodhammer", "jumpkick", "highjumpkick"):
        power *= 1.2
    if PINCH_ABILITIES.get(atk.ability) == move.type and atk_hp <= 1 / 3:
        power *= 1.5
    if physical:
        if atk.ability in ("hugepower", "purepower"):
            a *= 2
        elif atk.ability == "hustle" or (atk.ability == "guts" and statused):
            a *= 1.5
    if move.name in ("explosion", "selfdestruct"):
        d *= 0.5
    if physical and dfn.ability == "marvelscale" and dfn.status not in ("nostatus", "fnt") and not breaks:
        d *= 1.5
    if not physical and weather == "sandstorm" and "rock" in dfn.types:
        d *= 1.5
    if not breaks:
        if dfn.ability == "thickfat" and move.type in ("fire", "ice"):
            a *= 0.5
        elif dfn.ability == "heatproof" and move.type == "fire":
            power *= 0.5
        elif dfn.ability == "dryskin" and move.type == "fire":
            power *= 1.25

    dmg = math.floor(2 * atk.level / 5 + 2) * power * a / max(d, 1) / 50
    if physical and atk.status == "brn" and atk.ability != "guts":
        dmg *= 0.5
    if (screen == "reflect" and physical) or (screen == "lightscreen" and not physical):
        if move.name != "brickbreak":
            dmg *= 0.5
    if (weather, move.type) in (("raindance", "water"), ("sunnyday", "fire")):
        dmg *= 1.5
    elif (weather, move.type) in (("raindance", "fire"), ("sunnyday", "water")):
        dmg *= 0.5
    if move.name == "solarbeam" and weather in ("raindance", "sandstorm", "hail"):
        dmg *= 0.5
    dmg += 2

    if move.type in atk.types:
        dmg *= 2.0 if atk.ability == "adaptability" else 1.5
    dmg *= eff
    if eff > 1 and dfn.ability in ("solidrock", "filter") and not breaks:
        dmg *= 0.75
    if eff < 1 and atk.ability == "tintedlens":
        dmg *= 2
    dmg *= sum(p * _attack_item(i, move, eff, atk.name) for i, p in atk.items)
    dmg *= sum(p * _defend_item(i, move, eff) for i, p in dfn.items)
    return dmg * move.hits / hp


def ko_chance(top: float, hp: float) -> float:
    """Chance that a hit rolled evenly between 85% and 100% of `top` removes `hp` (both shares of full HP)."""
    if top <= 0 or hp <= 0:
        return 0.0
    return min(1.0, max(0.0, (top - hp) / (0.15 * top)))


# ============================================================
# Speed and hazards
# ============================================================

def _speed(mon: Mon, raw: int, item: str = "") -> float:
    s = raw * boost_mult(mon.boosts[4])
    if item == "choicescarf":
        s *= 1.5
    elif item in ("ironball", "machobrace"):
        s *= 0.5
    return s * 0.25 if mon.status == "par" and mon.ability != "quickfeet" else s


@lru_cache(maxsize=2 ** 17)
def outspeed_chance(a: Mon, b: Mon, weather: str, trick_room: bool) -> float:
    """Chance that `a` moves before `b` when both use moves of equal priority. Ties count as half."""
    def dist(m):
        fast = (weather, m.ability) in (("raindance", "swiftswim"), ("sunnyday", "chlorophyll"))
        scarf = sum(p for i, p in m.items if i == "choicescarf")
        slow = sum(p for i, p in m.items if i in ("ironball", "machobrace"))
        for raw, p in m.speeds:
            for item, q in (("choicescarf", scarf), ("ironball", slow), ("", 1 - scarf - slow)):
                if q > 0:
                    yield int(_speed(m, raw, item) * (2 if fast else 1)), p * q
    other = list(dist(b))
    win = sum(p * q * (1.0 if x > y else 0.5 if x == y else 0.0) for x, p in dist(a) for y, q in other)
    return 1 - win if trick_room else win


@lru_cache(maxsize=2 ** 15)
def hazard_damage(types: Tuple[str, ...], ability: str, hazards: Tuple[str, ...]) -> float:
    """Share of full HP lost when switching in. Spikes layers are not in the data, so one layer is assumed."""
    if ability == "magicguard":
        return 0.0
    dmg = effectiveness("rock", types) / 8 if "stealthrock" in hazards else 0.0
    if "spikes" in hazards and "flying" not in types and ability != "levitate":
        dmg += 1 / 8
    return dmg


class HazardTracker:
    """Metamon stores only the newest condition on each side. This remembers hazards set earlier
    until the side is reported clear again."""

    def __init__(self):
        self.active: set = set()

    def update(self, condition: str) -> Tuple[str, ...]:
        if condition == "noconditions":
            self.active.clear()
        elif condition in HAZARDS:
            self.active.add(condition)
        return tuple(sorted(self.active))


# ============================================================
# Features for one turn
# ============================================================

N_CALC_FEATS = 10
# moves    : [type advantage, damage, KO chance, moves first, accuracy, priority, status move, no effect, heals, 0]
# switches : [type risk, damage taken from the best answer, KO chance of that answer, damage taken from the move that
#             is best against the current Pokemon, entry-hazard damage, takes nothing from it, damage it can deal back,
#             KO chance of that, outspeeds the viewer, HP on arrival]
N_TURN_FEATS = 6
# [viewer's best damage on the active Pokemon, its KO chance, viewer moves first, opponent's best damage on the viewer,
#  its KO chance, viewer's best damage as a share of the HP left]


def log_eff(eff: float) -> float:
    """Type advantage on an even scale: 4x -> 1, 2x -> 0.5, 1x -> 0, 0.5x -> -0.5, 0.25x -> -1, immune -> -2."""
    return -2.0 if eff <= 0 else math.log2(eff) / 2


def _mon_from_state(guess: SetGuesser, p) -> Optional[Mon]:
    boosts = (p.atk_boost, p.def_boost, p.spa_boost, p.spd_boost, p.spe_boost)
    return guess.build(p.name, p.lvl, p.item, p.ability, p.types.split(), boosts, p.status)


def _move_fails(move: Move, target: Mon, target_types: Tuple[str, ...], hazards_on_target: Tuple[str, ...]) -> bool:
    """Common cases where a status move does nothing (or attacks have no effect)."""
    if move.name in ("stealthrock",) and "stealthrock" in hazards_on_target:
        return True
    if move.status is None:
        return False
    if target.status != "nostatus":
        return True
    if move.status in ("psn", "tox"):
        return "steel" in target_types or "poison" in target_types or target.ability == "immunity"
    if move.status == "brn":
        return "fire" in target_types
    if move.name == "thunderwave":
        return effectiveness("electric", target_types) == 0 or target.ability in ("voltabsorb", "motordrive")
    return False


class TurnCalculator:
    """Calculations for one viewer in one battle. Call `turn` once per state, in order."""

    def __init__(self, guess: SetGuesser):
        self.guess = guess
        self.viewer_side = HazardTracker()
        self.opponent_side = HazardTracker()
        self.known: Dict[str, Dict] = {}         # opponent species -> what has been revealed so far

    def observe(self, state) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
        """Record public information from this state. Must also be called on turns that are not scored."""
        opp = state.opponent_active_pokemon
        info = self.known.setdefault(opp.name, {"moves": []})
        info.update(item=opp.item, ability=opp.ability, level=opp.lvl, status=opp.status)
        for m in opp.moves:
            if m.name not in info["moves"]:
                info["moves"].append(m.name)
        return self.viewer_side.update(state.player_conditions), self.opponent_side.update(state.opponent_conditions)

    def _likely_moves(self, species: str, revealed: Sequence[str], n: int = 6) -> List[Move]:
        names = list(revealed)
        for name, _ in (self.guess.stats.get(species) or {}).get("moves", []):
            if len(names) >= n:
                break
            if name not in names:
                names.append(name)
        return [m for m in (self.guess.move(x, species) for x in names) if m is not None]

    def turn(self, state, move_names: Sequence[str], switches: Sequence[Tuple[str, float]], hazards):
        """-> (one row per move option, one row per switch option, turn row)."""
        zero = (0.0,) * N_CALC_FEATS
        viewer_hazards, opp_hazards = hazards
        me_p, opp_p = state.player_active_pokemon, state.opponent_active_pokemon
        me, opp = _mon_from_state(self.guess, me_p), _mon_from_state(self.guess, opp_p)
        if me is None or opp is None:
            return [zero] * len(move_names), [zero] * len(switches), (0.0,) * N_TURN_FEATS
        weather, room = state.weather, state.battle_field == "trickroom"
        my_screen = state.player_conditions
        opp_screen = state.opponent_conditions
        me_hp, opp_hp = round(float(me_p.hp_pct), 2), round(float(opp_p.hp_pct), 2)

        # what the opponent's active Pokemon can do to the viewer
        opp_first = outspeed_chance(opp, me, weather, room)
        move_rows, best_opp, best_opp_ko = [], 0.0, 0.0
        for name in move_names:
            m = self.guess.move(name, opp.name)
            if m is None:
                move_rows.append(zero)
                continue
            top = max_roll(m, opp, me, opp_hp, me_hp, weather, my_screen)
            ko = ko_chance(top, me_hp) * m.accuracy
            best_opp, best_opp_ko = max(best_opp, top), max(best_opp_ko, ko)
            attack = m.category != "status"
            first = 1.0 if m.priority > 0 else 0.0 if m.priority < 0 else opp_first
            eff = type_multiplier(m, opp, me) if attack else 1.0
            fails = eff == 0 if attack else _move_fails(m, me, me.types, viewer_hazards)
            move_rows.append((log_eff(eff), min(top * 0.925, 2.0), ko, first, m.accuracy, m.priority / 5,
                              float(not attack), float(fails), float(m.name in SELF_HEAL), 0.0))

        # what the viewer can do to the active Pokemon and to every possible switch-in
        mine = [m for m in (self.guess.move(x.name, me.name) for x in me_p.moves) if m is not None]
        attacks = [m for m in mine if m.category != "status"]
        rolls = [(max_roll(m, me, opp, me_hp, opp_hp, weather, opp_screen), m) for m in attacks]
        best_top, best_move = max(rolls, key=lambda x: x[0]) if rolls else (0.0, None)
        best_ko = max((ko_chance(top, opp_hp) * m.accuracy for top, m in rolls), default=0.0)

        switch_rows = []
        for species, hp in switches:
            info = self.known.get(species, {})
            target = self.guess.build(species, info.get("level", 100), info.get("item"), info.get("ability"),
                                      status=info.get("status") or "nostatus")
            if target is None:
                switch_rows.append(zero)
                continue
            hp = round(float(hp), 2)
            entry = hazard_damage(target.types, target.ability, opp_hazards)
            left = max(hp - entry, 0.0)
            tops = [(max_roll(m, me, target, me_hp, left, weather, opp_screen), m) for m in attacks]
            worst = max((top for top, _ in tops), default=0.0)
            worst_ko = max((ko_chance(top, left) * m.accuracy for top, m in tops), default=0.0)
            aimed = next((top for top, m in tops if m is best_move), 0.0)
            risk = max((type_multiplier(m, me, target) for m in attacks), default=1.0)
            back = [(max_roll(m, target, me, left, me_hp, weather, my_screen), m)
                    for m in self._likely_moves(species, info.get("moves", ()))]
            back_top = max((top for top, _ in back), default=0.0)
            back_ko = max((ko_chance(top, me_hp) * m.accuracy for top, m in back), default=0.0)
            switch_rows.append((log_eff(risk), min(worst * 0.925, 2.0), worst_ko, min(aimed * 0.925, 2.0), entry,
                                float(best_move is not None and aimed == 0), min(back_top * 0.925, 2.0), back_ko,
                                outspeed_chance(target, me, weather, room), left))

        turn_row = (min(best_top * 0.925, 2.0), best_ko, 1 - opp_first, min(best_opp * 0.925, 2.0), best_opp_ko,
                    min(best_top * 0.925 / max(opp_hp, 0.01), 2.0))
        return move_rows, switch_rows, turn_row

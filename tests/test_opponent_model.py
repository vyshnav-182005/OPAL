"""Tests for the battle calculations and the v3 opponent model. Needs torch and metamon, no dataset.
Run: python -m unittest tests.test_opponent_model"""

import unittest

import torch

from opal import battle_calc as bc
from opal import opponent_model as om
from opal.player_model import MASK_VALUE, NUM_NUMBERS, NUM_TEXT_TOKENS, PlayerTransformer


def usage(spread, item="Leftovers", ability=None):
    entry = {"spreads": {spread: 1.0}, "items": {item: 1.0}}
    if ability:
        entry["abilities"] = {ability: 1.0}
    return {"sets": bc.summarise_usage(entry), "moves": []}


GUESS = bc.SetGuesser({
    "tyranitar": usage("Adamant:0/252/0/0/4/252"),
    "gengar": usage("Timid:0/0/0/252/4/252", "Life Orb"),
    "skarmory": usage("Impish:252/0/252/0/4/0"),
    "gliscor": usage("Jolly:252/0/0/0/4/252"),
})


def top(move, attacker, defender, **kw):
    weather = kw.pop("weather", "noweather")
    return bc.max_roll(GUESS.move(move, attacker), GUESS.build(attacker, **kw), GUESS.build(defender),
                       1.0, 1.0, weather, "noconditions")


class TestBattleCalc(unittest.TestCase):
    def test_type_advantage(self):
        self.assertEqual(bc.effectiveness("dark", ("ghost", "poison")), 2)
        self.assertEqual(bc.effectiveness("ground", ("steel", "flying")), 0)
        self.assertEqual(bc.effectiveness("rock", ("fire", "flying")), 4)

    def test_known_stats(self):
        # Tyranitar 252 EV Adamant Attack is 403, Gengar 252 EV Timid Speed is 350
        self.assertEqual(GUESS.build("tyranitar").stats[1], 403)
        self.assertEqual(GUESS.build("gengar").stats[5], 350)

    def test_crunch_gengar_or_skarmory(self):
        gengar, skarmory = top("crunch", "tyranitar", "gengar"), top("crunch", "tyranitar", "skarmory")
        self.assertGreater(gengar * 0.85, 1.0)          # always a knockout
        self.assertLess(skarmory, 0.3)
        self.assertEqual(bc.ko_chance(gengar, 1.0), 1.0)
        self.assertEqual(bc.ko_chance(skarmory, 1.0), 0.0)

    def test_immunities_and_items(self):
        self.assertEqual(top("earthquake", "tyranitar", "gengar"), 0)          # Levitate
        band = top("crunch", "tyranitar", "skarmory", item="choiceband")
        self.assertAlmostEqual(band / top("crunch", "tyranitar", "skarmory", item="leftovers"), 1.5, places=5)

    def test_speed(self):
        ttar, gengar = GUESS.build("tyranitar"), GUESS.build("gengar")
        self.assertEqual(bc.outspeed_chance(gengar, ttar, "noweather", False), 1.0)
        self.assertEqual(bc.outspeed_chance(gengar, ttar, "noweather", True), 0.0)
        scarf = GUESS.build("tyranitar", item="choicescarf", boosts=(0, 0, 0, 0, 1))
        self.assertEqual(bc.outspeed_chance(scarf, gengar, "noweather", False), 1.0)

    def test_hazards(self):
        t = bc.HazardTracker()
        t.update("stealthrock")
        self.assertEqual(t.update("spikes"), ("spikes", "stealthrock"))
        self.assertEqual(t.update("noconditions"), ())
        self.assertEqual(bc.hazard_damage(("fire", "flying"), "blaze", ("stealthrock",)), 0.5)
        self.assertEqual(bc.hazard_damage(("steel", "flying"), "sturdy", ("spikes",)), 0.0)


def batch(B=2, T=5):
    torch.manual_seed(0)
    valid = torch.rand(B, T, om.N_CANDS) > 0.3
    valid[:, -1] = False                                 # a turn without options
    return dict(tokens=torch.randint(0, 50, (B, T, NUM_TEXT_TOKENS)), numbers=torch.randn(B, T, NUM_NUMBERS),
                attention_mask=torch.ones(B, T, dtype=torch.bool), cand_tok=torch.randint(1, 50, (B, T, om.N_CANDS)),
                cand_feat=torch.rand(B, T, om.N_CANDS, om.N_CAND_FEATS), cand_valid=valid,
                cand_calc=torch.rand(B, T, om.N_CANDS, bc.N_CALC_FEATS), turn_calc=torch.rand(B, T, bc.N_TURN_FEATS))


def model(**kw):
    torch.manual_seed(1)
    backbone = PlayerTransformer(50, 13, d_model=32, n_heads=4, n_layers=1, d_ff=64, max_seq_len=16, tok_dim=8)
    return om.OpponentCandidateModel(backbone, 32, 8, n_heads=4, **kw).eval()


class TestModel(unittest.TestCase):
    def test_starts_exactly_as_v2(self):
        v2, v3 = model(use_calc=False, compare_layers=0), model()
        v3.load_state_dict(v2.state_dict(), strict=False)
        b = batch()
        with torch.no_grad():
            torch.testing.assert_close(v2(**b), v3(**b))

    def test_masks_and_gradients(self):
        m, b = model(), batch()
        out = m(**b)
        self.assertTrue((out[~b["cand_valid"]] == MASK_VALUE).all())
        self.assertTrue(torch.isfinite(out).all())
        out[b["cand_valid"]].sum().backward()
        for part in (m.calc.out[-1], m.compare.out[-1]):
            self.assertGreater(part.weight.grad.abs().sum().item(), 0)

    def test_hidden_options_do_not_leak(self):
        m, b = model(), batch()
        torch.nn.init.normal_(m.compare.out[-1].weight)
        torch.nn.init.normal_(m.calc.out[-1].weight)
        with torch.no_grad():
            before = m(**b)
            b["cand_calc"][~b["cand_valid"]] = 99.0
            b["cand_tok"][~b["cand_valid"]] = 7
            torch.testing.assert_close(before, m(**b))


if __name__ == "__main__":
    unittest.main()

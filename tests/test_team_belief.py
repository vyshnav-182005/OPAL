"""Tests for opponent model v4 (team belief). Needs torch and metamon, no dataset.
Run: python -m unittest tests.test_team_belief"""

import os
import tempfile
import unittest

import numpy as np
import torch

from opal import battle_calc as bc
from opal import opponent_model as om
from opal import team_belief as tb
from opal.opponent_memory import OpponentMemory, OpponentView
from tests.test_opponent_model import batch, model


def view(player, date, team):
    v = OpponentView(opponent=player, date=date)
    for mon, moves in team.items():
        v.update(mon, moves, 6)
    return v


class TestBelief(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        path = os.path.join(self.dir.name, "m.sqlite")
        memory = OpponentMemory(path)
        rows = [("ann", "2020-01-01", {"tyranitar": ["crunch"], "skarmory": ["spikes"]}),
                ("bob", "2020-01-02", {"tyranitar": ["crunch", "pursuit"], "gengar": ["shadowball"]}),
                ("cat", "2020-01-03", {"jirachi": ["ironhead"], "gengar": ["shadowball"]}),
                ("dan", "2020-02-01", {"tyranitar": ["crunch"], "starmie": ["surf"]})]
        for i, (p, d, t) in enumerate(rows):
            memory.add_record(view(p, d, t), f"b{i}", won=False)
        memory.close()
        self.path = path

    def tearDown(self):
        self.dir.cleanup()

    def query(self, player="zed", date="2020-02-01", team=None, **config):
        return tb.TeamBelief(self.path, tb.BeliefConfig(**config)).query(
            view(player, date, team or {"tyranitar": ["crunch"]}), date)

    def test_matches_bayes_rule_by_hand(self):
        b = self.query()
        # ann and bob share Pokemon, move and lead (5.5 more than cat); each is about half of the weight
        cat = np.exp(-5.5)
        self.assertAlmostEqual(b.pokemon["skarmory"], 1 / (2 + cat), places=2)
        self.assertAlmostEqual(b.pokemon["jirachi"], cat / (2 + cat), places=3)
        self.assertAlmostEqual(b.moves[("tyranitar", "pursuit")], 0.5, places=2)

    def test_only_strictly_earlier_battles(self):
        self.assertNotIn("starmie", self.query(date="2020-02-01").pokemon)
        self.assertIn("starmie", self.query(date="2020-02-02").pokemon)
        self.assertEqual(self.query(date="2019-01-01").pokemon, {})

    def test_player_history(self):
        known, off = self.query("ann"), self.query("ann", use_player=False)
        self.assertGreater(known.pokemon["skarmory"], 0.9)
        self.assertGreater(known.own_share, 0.9)
        self.assertNotIn("skarmory", off.pokemon)            # only ann had it, and her battles are left out
        self.assertIn("gengar", off.pokemon)
        self.assertEqual((off.own_share, off.rate_dev), (0.0, 0.0))


def wide_batch():
    b = batch()
    N = b["cand_valid"].any(-1)
    n = int(N.sum())
    flat = {k: b[k][N] for k in ("cand_tok", "cand_feat", "cand_valid", "cand_calc", "turn_calc")}
    return b, dict(flat, tokens=b["tokens"], numbers=b["numbers"], mask=b["attention_mask"], turns=N,
                   x_tok=torch.randint(1, 50, (n, tb.N_EXTRA)), x_feat=torch.rand(n, tb.N_EXTRA, om.N_CAND_FEATS),
                   x_valid=torch.rand(n, tb.N_EXTRA) > 0.5, x_calc=torch.rand(n, tb.N_EXTRA, bc.N_CALC_FEATS))


class TestScores(unittest.TestCase):
    def test_v3_options_keep_v3_scores(self):
        m = model()
        for part in (m.calc.out[-1], m.compare.out[-1]):
            torch.nn.init.normal_(part.weight, std=0.1)
        b, wide = wide_batch()
        with torch.no_grad():
            v3 = m(**b)[wide["turns"]]
        s = tb.network_scores(m, wide)
        ok = wide["cand_valid"]
        torch.testing.assert_close(s[:, :om.N_CANDS].log_softmax(-1)[ok], v3.log_softmax(-1)[ok], atol=1e-4, rtol=1e-4)
        self.assertTrue(torch.equal(torch.isfinite(s), torch.cat([ok, wide["x_valid"]], 1)))

    def fake_turns(self, n=4000):
        """v3 knows nothing; the opponent always uses the hidden move with the highest belief."""
        rng = np.random.default_rng(0)
        score = np.full((n, tb.N_WIDE), -np.inf, np.float32)
        score[:, :6] = np.log(1 / 6)
        belief = np.zeros((n, tb.N_WIDE), np.float32)
        belief[:, :6] = rng.random((n, 6))
        best = belief[:, :6].argmax(1)
        return dict(score=score, belief=belief, known=np.zeros((n, tb.N_WIDE), bool), own_share=np.zeros(n, np.float32),
                    rate_dev=np.zeros(n, np.float32), target=best, wide_target=best, target_kind=np.ones(n, int),
                    battle=np.array([f"b{i // 20}" for i in range(n)]))

    def test_layer_learns_from_beliefs_and_saves(self):
        d = self.fake_turns()
        report, layer, _ = tb.compare(d, seed=0)
        self.assertLess(report["all"]["top1"][0], 30)
        self.assertGreater(report["all"]["top1"][1], 95)
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "layer.json")
            layer.save(path)
            torch.testing.assert_close(tb.BeliefLayer.load(path).weights, layer.weights)

    def test_unfitted_layer_is_v3(self):
        d = self.fake_turns(50)
        x, valid = tb.features(d)
        torch.testing.assert_close(tb.BeliefLayer().scores(x, valid), torch.from_numpy(d["score"]))


if __name__ == "__main__":
    unittest.main()

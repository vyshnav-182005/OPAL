"""Run with: python -m unittest discover tests"""
import os
import tempfile
import unittest

from opal.opponent_memory import OpponentMemory, OpponentView, parse_filename, summarize


def view(name, date, turns):
    v = OpponentView(opponent=name, date=date)
    for active, moves, remaining in turns:
        v.update(active, moves, remaining)
    return v


class OpponentMemoryTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.dir.name, "m.sqlite")
        self.m = OpponentMemory(self.path)

    def tearDown(self):
        self.m.close()
        self.dir.cleanup()

    def add(self, battle, name, date, mons, won=False):
        return self.m.add_record(view(name, date, [(x, [], 6) for x in mons]), battle, won)

    def test_switch_rate_ignores_fainted_replacements(self):
        v = view("a", "2020-01-01", [("tyranitar", [], 6), ("skarmory", [], 6), ("scizor", [], 5), ("scizor", [], 5)])
        self.assertEqual((v.switches, v.turns, v.lead), (1, 3, "tyranitar"))

    def test_survives_reopening_and_ignores_duplicates(self):
        self.assertTrue(self.add("b1", "ann", "2020-01-01", ["tyranitar", "scizor"], won=True))
        self.assertFalse(self.add("b1", "ann", "2020-01-01", ["tyranitar", "scizor"], won=True))
        self.assertTrue(self.add("b2", "ann", "2020-01-03", ["tyranitar"]))
        self.m.close()
        self.m = OpponentMemory(self.path)
        p = self.m.profile("ann")
        self.assertEqual((len(self.m), p["battles"], p["wins"], p["pokemon"]), (2, 2, 1, {"tyranitar": 2, "scizor": 1}))
        self.m.rebuild_profiles()
        self.assertEqual(self.m.profile("ann"), p)

    def test_search_order_dates_and_one_battle_per_player(self):
        for i in range(200):
            self.add(f"busy{i}", "busy", "2020-01-01", ["tyranitar", "scizor"])
        self.add("x", "xavier", "2020-01-01", ["tyranitar", "scizor", "latias"])
        self.add("a", "ann", "2020-01-02", ["tyranitar", "blissey"])
        self.add("late", "zoe", "2020-02-01", ["tyranitar", "scizor"])
        now = view("ann", "2020-02-01", [("tyranitar", [], 6), ("scizor", [], 6)])
        found = self.m.search(now, k=5, before="2020-02-01")
        self.assertEqual(found[0].opponent, "ann")
        self.assertTrue(found[0].same_player)
        self.assertEqual(sorted(m.opponent for m in found[1:]), ["busy", "xavier"])
        self.assertEqual(self.m.search(now, before="2020-01-01"), [])

    def test_summary(self):
        for i in range(3):
            self.add(f"b{i}", f"p{i}", "2020-01-01", ["tyranitar", "scizor"])
        now = view("new", "2020-02-01", [("tyranitar", [], 6)])
        self.assertIn("3 of 3 similar teams also had scizor", summarize(self.m, now, self.m.search(now)))

    def test_filename(self):
        f = parse_filename("smogtours-gen4ou-1_Unrated_a_vs_b_05-31-2025_LOSS.json.lz4")
        self.assertEqual((f["battle_id"], f["rating"], f["opponent"], f["opponent_won"], f["date"]),
                         ("smogtours-gen4ou-1", None, "b", True, "2025-05-31"))


if __name__ == "__main__":
    unittest.main()

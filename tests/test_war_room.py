import unittest
from war_room import outcome_odds, best_singles_lineups, draft_options, partnership_partitions, partnership_plan

class WarRoomTests(unittest.TestCase):
    def setUp(self):
        self.h = {str(i): 10 for i in range(12)}
        self.a = list(self.h)[:6]
        self.b = list(self.h)[6:]
        self.w = {"w_winprob":1, "w_ev_margin":.85, "w_variance":.85}

    def test_equal_field_symmetric_odds(self):
        fixtures = [((a,), (b,), "singles") for a,b in zip(self.a,self.b)]
        o = outcome_odds(fixtures,self.h,score_a=27,score_b=27)
        self.assertAlmostEqual(o["a_win"],o["b_win"])
        self.assertAlmostEqual(o["a_win"]+o["b_win"]+o["tie"],1)
        self.assertAlmostEqual(o["a_points"]+o["b_points"],108)

    def test_lead_increases_win_probability(self):
        fixtures = [((a,), (b,), "singles") for a,b in zip(self.a,self.b)]
        self.assertGreater(outcome_odds(fixtures,self.h,score_a=31,score_b=23)["a_win"],
                           outcome_odds(fixtures,self.h,score_a=27,score_b=27)["a_win"])

    def test_draft_replay_and_completion(self):
        teams,turn,options=draft_options(["0","1"],self.h,None,"A",["2","3","4"],self.w,self.w)
        self.assertEqual(teams,{"A":["0","2"],"B":["1","3","4"]})
        self.assertEqual(turn,"A")
        self.assertEqual(len(options),7)
        for option in options:
            self.assertEqual(len(option["teams"]["A"]),6)
            self.assertEqual(len(option["teams"]["B"]),6)
            self.assertEqual(set(option["teams"]["A"]+option["teams"]["B"]),set(self.h))
            self.assertIn(option["player"],option["teams"]["A"])

    def test_all_singles_lineups(self):
        rows=best_singles_lineups(self.a,self.b,self.h,None,27,27)
        self.assertEqual(len(rows),720)
        self.assertEqual(len({tuple(r["pairs"]) for r in rows}),720)
        for r in rows:
            self.assertAlmostEqual(r["a_points"]+r["b_points"],108)
            self.assertAlmostEqual(r["a_win"],r["b_win"])


    def test_partnership_partitions_unique(self):
        partitions = list(partnership_partitions(self.a))
        self.assertEqual(len(partitions),15)
        canonical = {frozenset(frozenset(p) for p in lineup) for lineup in partitions}
        self.assertEqual(len(canonical),15)
        for lineup in partitions:
            self.assertEqual(len(lineup),3)
            self.assertEqual(sorted(p for pair in lineup for p in pair),sorted(self.a))

    def test_partnership_equal_field(self):
        plans = partnership_plan(self.a,self.b,self.h)
        self.assertEqual(len(plans),15)
        for plan in plans:
            self.assertAlmostEqual(plan["average"],27)
            self.assertAlmostEqual(plan["worst"]["combined"],27)
            self.assertAlmostEqual(plan["best"]["combined"],27)
            self.assertAlmostEqual(plan["average_scramble"]+plan["average_alt"],27)

    def test_partnership_rank_and_bounds(self):
        h = dict(zip(self.h,[0,10,15,20,25,30,5,12,17,19,24,30]))
        plans = partnership_plan(self.a,self.b,h)
        for plan in plans:
            self.assertLessEqual(plan["worst"]["combined"],plan["average"]+1e-9)
            self.assertLessEqual(plan["average"],plan["best"]["combined"]+1e-9)
            for case in (plan["worst"],plan["best"]):
                self.assertEqual(sorted(p for m in case["matches"] for p in m["own"]),sorted(self.a))
                self.assertEqual(sorted(p for m in case["matches"] for p in m["opponent"]),sorted(self.b))
                self.assertAlmostEqual(case["combined"],sum(m["combined"] for m in case["matches"]))
                self.assertAlmostEqual(case["combined"],case["scramble"]+case["alt"])
        self.assertAlmostEqual(plans[0]["worst"]["combined"],max(p["worst"]["combined"] for p in plans))

    def test_partnership_rejects_overlap(self):
        with self.assertRaises(ValueError):
            partnership_plan(self.a,self.a,self.h)

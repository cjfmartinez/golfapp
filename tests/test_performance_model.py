import random
import unittest

from performance_model import (
    RELATIVE_SCORES, hole_distribution, matchup_statistics, sample_strokes,
)


class PerformanceTests(unittest.TestCase):
    def setUp(self):
        self.handicaps = {"Low": 5, "High": 28, "Peer": 5, "Other": 28}

    def test_each_format_has_normalized_non_degenerate_distribution(self):
        for fmt, golfers in (("singles", ("Low",)), ("scramble", ("Low", "High")),
                             ("alt", ("Low", "High"))):
            with self.subTest(format=fmt):
                weights = hole_distribution(golfers, self.handicaps, fmt)
                self.assertAlmostEqual(sum(weights), 1.0)
                self.assertTrue(all(p >= 0 for p in weights))
                self.assertGreater(sum(p > 0.001 for p in weights), 1)

    def test_lower_handicap_has_positive_expected_margin(self):
        stats = matchup_statistics(("Low",), ("High",), self.handicaps, "singles")
        self.assertGreater(stats["exp_margin"], 0)
        self.assertGreater(stats["win_prob"], 0.5)

    def test_equally_skilled_players_have_zero_expected_margin_not_zero_variance(self):
        stats = matchup_statistics(("Low",), ("Peer",), self.handicaps, "singles")
        self.assertAlmostEqual(stats["exp_margin"], 0)
        self.assertGreater(stats["variance"], 0)
        self.assertLess(stats["win_prob"], 0.5)  # ties consume some probability

    def test_consistency_changes_score_distribution(self):
        def variance(weights):
            mean = sum(x*p for x,p in zip(RELATIVE_SCORES, weights))
            return sum((x-mean)**2*p for x,p in zip(RELATIVE_SCORES, weights))
        steady = hole_distribution(("Low",), self.handicaps, "singles", {"Low":0.5})
        volatile = hole_distribution(("Low",), self.handicaps, "singles", {"Low":1.5})
        self.assertGreater(variance(volatile), variance(steady))

    def test_scramble_proxy_improves_on_individual_gross_scores(self):
        solo = hole_distribution(("Low",), self.handicaps, "singles")
        pair = hole_distribution(("Low","High"), self.handicaps, "scramble")
        expected = lambda weights: sum(x*p for x,p in zip(RELATIVE_SCORES, weights))
        self.assertLess(expected(pair), expected(solo))

    def test_sampling_is_repeatable_with_explicit_seed(self):
        def draw():
            rng = random.Random(42)
            return [sample_strokes(("Low",), self.handicaps, "singles", 4, rng=rng)
                    for _ in range(50)]
        self.assertEqual(draw(), draw())
        self.assertGreater(len(set(draw())), 1)
        self.assertTrue(all(2 <= s <= 10 for s in draw()))

    def test_boom_or_bust_increases_par_or_better_and_blowups(self):
        h = {"Player": 30}
        steady = hole_distribution(("Player",), h, "singles", {"Player": 0.7})
        volatile = hole_distribution(("Player",), h, "singles", {"Player": 1.5})
        par_or_better = lambda w: sum(p for x,p in zip(RELATIVE_SCORES,w) if x <= 0)
        blowups = lambda w: sum(p for x,p in zip(RELATIVE_SCORES,w) if x >= 4)
        self.assertGreater(par_or_better(volatile), par_or_better(steady))
        self.assertGreater(blowups(volatile), blowups(steady))
        self.assertGreater(blowups(volatile), 0)
        self.assertEqual(max(RELATIVE_SCORES), 6)

    def test_swap_reverses_margin(self):
        a = matchup_statistics(("Low",), ("High",), self.handicaps, "singles")
        b = matchup_statistics(("High",), ("Low",), self.handicaps, "singles")
        self.assertAlmostEqual(a["exp_margin"], -b["exp_margin"])
        self.assertAlmostEqual(a["variance"], b["variance"])


if __name__ == "__main__":
    unittest.main()

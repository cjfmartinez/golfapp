"""Executable 2027 tournament contract (stdlib unittest).

These tests are deliberately written *before* tournament_rules.py exists.
They should be RED until the pure rules layer is implemented. They do not
import or launch Streamlit, and they must not mutate the original golfapp.py.

Run: python -m unittest discover -s tests -v

Required public functions in tournament_rules.py:
- score_round(matches) -> (points_a, points_b)
- score_tournament(rounds) -> (points_a, points_b)
- validate_team_matchups(team_a, team_b, matchups, players_per_match) -> True
- validate_locked_matchups(round1, round2) -> True
- winning_threshold(total_points) -> float
- result_for_scores(points_a, points_b) -> "A" | "B" | "TIE"
- hole_winner_from_strokes(strokes_a, strokes_b) -> "A" | "B" | "TIE"

Data contracts:
- match is {"hole_winners": list[str]} with nine entries, each A/B/TIE.
- For EACH hole, lower strokes wins 1 point; equal strokes yield 0.5 points
  to EACH team. This rule applies equally in scramble, alternate shot and singles.
  Example: par 4 versus par 4 on hole 1 is TIE -> (0.5, 0.5).
- A tied hole MUST NOT score (0, 0), and there is no bonus for match wins.
- round is a list of match dictionaries.
- tournament is [scramble_round, alternate_round, singles_round].
- matchup is (tuple[team_a_players], tuple[team_b_players]).
- invalid scores/holes/participants raise ValueError.
"""
import unittest

from tournament_rules import (
    result_for_scores,
    hole_winner_from_strokes,
    score_round,
    score_tournament,
    validate_locked_matchups,
    validate_team_matchups,
    winning_threshold,
)


TEAM_A = tuple(f"A{i}" for i in range(1, 7))
TEAM_B = tuple(f"B{i}" for i in range(1, 7))
PAIRS = [
    (("A1", "A2"), ("B1", "B2")),
    (("A3", "A4"), ("B3", "B4")),
    (("A5", "A6"), ("B5", "B6")),
]
SINGLES = [((a,), (b,)) for a, b in zip(TEAM_A, TEAM_B)]


def match(*winners):
    return {"hole_winners": list(winners)}


def all_holes(winner):
    return match(*([winner] * 9))


class ScoringTests(unittest.TestCase):
    def test_win_and_halved_hole_scoring(self):
        self.assertEqual(
            score_round([match("A", "B", "TIE", "A", "TIE", "B", "A", "B", "TIE")]),
            (4.5, 4.5),
        )

    def test_equal_pars_split_one_hole_point_in_every_format(self):
        # A and B both make par on a par 4. The same rule is used in all
        # three formats; only how strokes are produced changes.
        for format_name in ("scramble", "alternate_shot", "singles"):
            with self.subTest(format=format_name):
                result = hole_winner_from_strokes(4, 4)
                self.assertEqual(result, "TIE")
                # Eight remaining holes also halved for an easy whole-match
                # assertion. Nine tied holes = 4.5 points per side.
                self.assertEqual(score_round([all_holes(result)]), (4.5, 4.5))

    def test_lower_score_receives_full_hole_point(self):
        self.assertEqual(hole_winner_from_strokes(3, 4), "A")
        self.assertEqual(hole_winner_from_strokes(5, 4), "B")

    def test_each_nine_hole_match_distributes_nine_points(self):
        for winner in ("A", "B", "TIE"):
            a, b = score_round([all_holes(winner)])
            self.assertEqual(a + b, 9.0)

    def test_scramble_and_alternate_each_have_27_available_points(self):
        for round_ in ([all_holes("A")] * 3, [all_holes("TIE")] * 3):
            a, b = score_round(round_)
            self.assertEqual(a + b, 27.0)

    def test_singles_have_54_available_points(self):
        a, b = score_round([all_holes("B")] * 6)
        self.assertEqual((a, b), (0.0, 54.0))

    def test_complete_tournament_distributes_exactly_108_points(self):
        rounds = [
            [all_holes("A")] * 3,
            [all_holes("B")] * 3,
            [all_holes("TIE")] * 6,
        ]
        self.assertEqual(score_tournament(rounds), (54.0, 54.0))

    def test_final_outcome_uses_hole_points_not_match_victories(self):
        # Team A wins the first two matches 9-0 each; B narrowly wins the
        # other ten matches 5-4. B wins more matches, A wins more HOLE POINTS.
        rounds = [
            [all_holes("A"), all_holes("A"), match(*(["B"] * 5 + ["A"] * 4))],
            [match(*(["B"] * 5 + ["A"] * 4)) for _ in range(3)],
            [match(*(["B"] * 5 + ["A"] * 4)) for _ in range(6)],
        ]
        a, b = score_tournament(rounds)
        self.assertEqual((a, b), (58.0, 50.0))
        self.assertEqual(result_for_scores(a, b), "A")

    def test_clinching_threshold_and_exact_tie(self):
        self.assertEqual(winning_threshold(108), 54.5)
        self.assertEqual(result_for_scores(54.5, 53.5), "A")
        self.assertEqual(result_for_scores(53.5, 54.5), "B")
        self.assertEqual(result_for_scores(54.0, 54.0), "TIE")

    def test_rejects_incomplete_nine_hole_match(self):
        with self.assertRaises(ValueError):
            score_round([match(*(["A"] * 8))])

    def test_rejects_unknown_hole_result(self):
        with self.assertRaises(ValueError):
            score_round([match(*(["A"] * 8 + ["HALVE?"]))])

    def test_rejects_wrong_tournament_round_counts(self):
        with self.assertRaises(ValueError):
            score_tournament([[all_holes("A")] * 2, [all_holes("B")] * 3, [all_holes("TIE")] * 6])


class MatchupTests(unittest.TestCase):
    def test_three_two_vs_two_matches_cover_all_twelve_once(self):
        self.assertTrue(validate_team_matchups(TEAM_A, TEAM_B, PAIRS, players_per_match=2))

    def test_six_singles_matches_cover_all_twelve_once(self):
        self.assertTrue(validate_team_matchups(TEAM_A, TEAM_B, SINGLES, players_per_match=1))

    def test_rejects_duplicate_golfer_in_pairs(self):
        invalid = PAIRS[:2] + [(("A1", "A6"), ("B5", "B6"))]
        with self.assertRaises(ValueError):
            validate_team_matchups(TEAM_A, TEAM_B, invalid, players_per_match=2)

    def test_rejects_missing_or_extra_matchup(self):
        with self.assertRaises(ValueError):
            validate_team_matchups(TEAM_A, TEAM_B, PAIRS[:2], players_per_match=2)

    def test_rejects_player_on_opposing_team(self):
        invalid = [(("B1", "A2"), ("A1", "B2"))] + PAIRS[1:]
        with self.assertRaises(ValueError):
            validate_team_matchups(TEAM_A, TEAM_B, invalid, players_per_match=2)

    def test_alternate_shot_preserves_exact_round_one_partners_and_opponents(self):
        self.assertTrue(validate_locked_matchups(PAIRS, list(reversed(PAIRS))))
        changed = [
            (("A1", "A3"), ("B1", "B2")),
            (("A2", "A4"), ("B3", "B4")),
            PAIRS[2],
        ]
        with self.assertRaises(ValueError):
            validate_locked_matchups(PAIRS, changed)

    def test_pairing_validation_never_changes_input(self):
        before = list(PAIRS)
        validate_team_matchups(TEAM_A, TEAM_B, PAIRS, players_per_match=2)
        self.assertEqual(PAIRS, before)


if __name__ == "__main__":
    unittest.main()

"""Integration checks against the actual Streamlit simulator functions.

Load the engine definitions via AST without executing Streamlit UI code.
This is a transitional harness until the engine is extracted into a module.
Run from repository root: python -m unittest discover -s tests -v
"""
import ast
import random
import unittest
from pathlib import Path
from types import SimpleNamespace

from tournament_rules import validate_team_matchups, validate_locked_matchups


def load_engine():
    path = Path(__file__).resolve().parents[1] / "golfapp.py"
    source = ast.parse(path.read_text(encoding="utf-8").split("# STREAMLIT UI", 1)[0])
    # Skip Streamlit initialization and rendering while keeping imports,
    # constants and function/class definitions from the real app.
    nodes = []
    for node in source.body:
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            if isinstance(node.value.func, ast.Attribute) and isinstance(node.value.func.value, ast.Name) and node.value.func.value.id == "st" and node.value.func.attr == "title":
                break
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.ClassDef, ast.Assign)):
            nodes.append(node)
    namespace = {"__name__": "golfapp_engine_test"}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    namespace["st"] = SimpleNamespace(session_state=SimpleNamespace(
        strategy_profile="Balanced", strategy_overrides={}))
    return namespace


class SimulatorIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = load_engine()
        cls.roster = {f"Golfer {i+1}": 5 + 2*i for i in range(12)}

    def test_full_tournament_invariants(self):
        for seed in (17, 42):
            with self.subTest(seed=seed):
                random.seed(seed)
                data = self.engine["run_full_tournament"](self.roster)
                a, b = data["team_a"], data["team_b"]
                self.assertEqual(len(a), 6)
                self.assertEqual(len(b), 6)
                self.assertEqual(set(a+b), set(self.roster))
                self.assertEqual(len(set(a+b)), 12)
                self.assertTrue(validate_team_matchups(a, b, data["r1"][0], 2))
                self.assertTrue(validate_locked_matchups(data["r1"][0], data["r2"][0]))
                self.assertTrue(validate_team_matchups(a, b, [((x,), (y,)) for x,y in data["r3"][3]], 1))
                self.assertEqual(sum(data["r1"][1:3]), 27)
                self.assertEqual(sum(data["r2"][1:3]), 27)
                self.assertEqual(sum(data["r3"][1:3]), 54)
                self.assertEqual(sum(data["final"]), 108)
                self.assertEqual(data["final"], data["tournament_points"])
                score_a, score_b = data["final"]
                expected = "Team A" if score_a > score_b else "Team B" if score_b > score_a else "Tie"
                self.assertEqual(data["winner"], expected)
                lead_a = data["r1"][1] + data["r2"][1]
                lead_b = data["r1"][2] + data["r2"][2]
                self.assertEqual(data["round2_leader"], "A" if lead_a > lead_b else "B" if lead_b > lead_a else "TIE")
                if lead_a != lead_b:
                    self.assertEqual(data["round3_first_picker"], data["round2_leader"])

    def test_equal_actual_strokes_split_all_nine_points(self):
        from unittest.mock import patch
        with patch.dict(self.engine, {"sample_strokes": lambda *args, **kwargs: 4}):
            a, b, holes, _ = self.engine["play_match"](("A",), ("B",), {"A":10,"B":10}, "singles")
        self.assertEqual((a,b), (4.5,4.5))
        self.assertEqual(len(holes), 9)

    def test_equal_handicaps_do_not_force_equal_scores(self):
        random.seed(42)
        outcomes = [self.engine["play_match"](("A",), ("B",), {"A":10,"B":10}, "singles")[0]
                    for _ in range(20)]
        self.assertGreater(len(set(outcomes)), 1)

    def test_draft_allocates_ten_non_captains(self):
        names = list(self.roster)
        teams, unused = self.engine["snake_team_draft"](names[:2], self.roster)
        self.assertEqual([len(t) for t in teams], [6,6])
        self.assertEqual(unused, [])
        self.assertEqual(len(set(teams[0]+teams[1])), 12)

    def test_manual_captains_and_reversed_draft_priority(self):
        names = list(self.roster)
        captains = [names[0], names[-1]]
        data = self.engine["run_full_tournament"](self.roster, captains=captains, draft_first="B")
        self.assertEqual(data["captains"], captains)
        self.assertIn(captains[0], data["team_a"])
        self.assertIn(captains[1], data["team_b"])
        self.assertEqual(sum(data["final"]), 108)

    def test_locked_scenario_keeps_teams_and_fixtures(self):
        random.seed(42)
        run = self.engine["run_full_tournament"]
        baseline = run(self.roster)
        for seed in (1, 2, 3):
            random.seed(seed)
            result = run(self.roster, captains=baseline["captains"],
                         teams=(baseline["team_a"], baseline["team_b"]),
                         locked_pairs=baseline["r1"][0],
                         locked_singles=baseline["r3"][3])
            self.assertEqual(result["team_a"], baseline["team_a"])
            self.assertEqual(result["team_b"], baseline["team_b"])
            self.assertEqual(result["r1"][0], baseline["r1"][0])
            self.assertEqual(result["r2"][0], baseline["r1"][0])
            self.assertEqual(result["r3"][3], baseline["r3"][3])
            self.assertEqual(sum(result["final"]), 108)

    def test_fixed_teams_with_mismatched_captains_rejected(self):
        names = list(self.roster)
        with self.assertRaises(ValueError):
            self.engine["run_full_tournament"](
                self.roster, captains=[names[-1], names[0]],
                teams=(names[:6], names[6:]))

    def test_draft_uses_independent_strategy_weights(self):
        names = list(self.roster)
        draft = self.engine["snake_team_draft"]
        profiles = self.engine["DEFAULT_STRATEGY_PROFILES"]
        for first in ("A", "B"):
            teams, pool = draft(names[:2], self.roster, first=first,
                consistency={p: 0.5 if i % 2 else 2.0 for i, p in enumerate(names)},
                strategy_a=profiles["Conservative"], strategy_b=profiles["Aggressive"])
            self.assertEqual([len(t) for t in teams], [6, 6])
            self.assertEqual(set(teams[0]+teams[1]), set(names))
            self.assertEqual(pool, [])

    def test_pairing_priority_b_preserves_scoring(self):
        data = self.engine["run_full_tournament"](self.roster, pairing_first="B")
        self.assertEqual(sum(data["final"]), 108)
        self.assertTrue(validate_locked_matchups(data["r1"][0], data["r2"][0]))

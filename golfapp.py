from statistics import variance
from performance_model import sample_strokes, matchup_statistics
from tournament_rules import (hole_winner_from_strokes, score_round, score_tournament,
    result_for_scores, validate_team_matchups, validate_locked_matchups, winning_threshold)
import streamlit as st
import random
import itertools
import copy
import pandas as pd
import plotly.express as px
from dataclasses import dataclass
from typing import Optional, Dict, Any  

# ---------------------------
# CONFIG & STATE
# ---------------------------
if 'seed' not in st.session_state:
    st.session_state.seed = 42

st.set_page_config(page_title="Golf Tourney Sim", layout="wide")
# ---------------------------
# STRATEGY / VARIANCE KNOBS
# ---------------------------
DEFAULT_STRATEGY_PROFILES = {
    "Conservative": {
        "w_winprob": 1.00,
        "w_ev_margin": 0.60,
        "w_variance": 1.25,     # penalize variance
        "w_downside": 1.10,     # penalize worst-case outcomes
        "lead_protect": 1.15,   # amplify risk control when leading
        "trail_chase": 0.90,    # reduce risk chasing when trailing
    },
    "Balanced": {
        "w_winprob": 1.00,
        "w_ev_margin": 0.85,
        "w_variance": 0.85,
        "w_downside": 0.85,
        "lead_protect": 1.00,
        "trail_chase": 1.00,
    },
    "Aggressive": {
        "w_winprob": 1.00,
        "w_ev_margin": 1.15,    # reward expected margin more
        "w_variance": 0.40,     # tolerate variance
        "w_downside": 0.55,     # tolerate downside more
        "lead_protect": 0.85,   # less protection when leading
        "trail_chase": 1.20,    # chase upside when trailing
    },
}

if "strategy_profile" not in st.session_state:
    st.session_state.strategy_profile = "Balanced"

if "strategy_overrides" not in st.session_state:
    st.session_state.strategy_overrides = {}  # optional slider overrides

def get_strategy():
    base = DEFAULT_STRATEGY_PROFILES[st.session_state.strategy_profile].copy()
    base.update(st.session_state.strategy_overrides or {})
    return base

# Default Players
DEFAULT_PLAYERS = {
    "Trent": 10, "Jordan": 10, "Aaron": 15, "Tony": 18,
    "Frank": 20, "Cameron": 25, "Carlos": 30, "Jeff": 30,
    "Player 9": 15, "Player 10": 20, "Player 11": 25, "Player 12": 30
}
VOTER_MODES = ["Rational", "Reverse", "Chaotic", "Random"]
HOLES_PER_MATCH = 9
MAX_STROKES_OVER_PAR = 3  # Triple bogey cap
SCRAMBLE_VARIANCE = 0.6   # dampens scramble chaos
HOLE_PARS = [4, 5, 4, 3, 5, 3, 4, 4, 4]

# ---------------------------
# LOGIC FUNCTIONS (Ported from your script)
# ---------------------------

# ---------------------------
# GAME THEORY CORE (Step 1)
# ---------------------------

class Agent:
    def __init__(self, name, risk_aversion=0.5, utility_weights=None):
        self.name = name
        self.risk_aversion = risk_aversion
        self.utility_weights = utility_weights or {
            "win_prob": 1.0,
            "margin": 0.2,
            "variance": 0.5
        }

@dataclass
class StrategyProfile:
    """
    Explicit utility weights for decision-making.
    Utility is computed over simulated matchup outcomes (per-hole tournament points).
    """
    win_weight: float = 1.0          # weight on win probability of the matchup
    point_margin_weight: float = 1.0 # weight on expected tournament point margin
    variance_weight: float = 0.5     # penalty weight on variance of margin
    base_risk_aversion: float = 0.5  # baseline risk aversion (0 = risk neutral, 1 = highly averse)

    # Score awareness (leading/trailing effects)
    lead_risk_shift: float = 0.3     # increase risk aversion when leading
    trail_risk_shift: float = 0.3    # decrease risk aversion when trailing


def tournament_points_from_hole_scorecard(hole_scorecard):
    """
    Compute per-hole tournament points from an existing hole_scorecard.
    Returns: (pts_a, pts_b) where pts_a + pts_b == number_of_holes
    """
    a, b = 0.0, 0.0
    for h in hole_scorecard:
        pa, pb = points_from_winner(h["hole_winner"])
        a += pa
        b += pb
    return a, b


def adjusted_risk_aversion(profile: StrategyProfile, score_diff: float) -> float:
    """
    score_diff: positive means Team A is leading, negative means Team A is trailing.
    """
    ra = profile.base_risk_aversion
    if score_diff > 0:
        return min(1.0, ra + profile.lead_risk_shift)
    if score_diff < 0:
        return max(0.0, ra - profile.trail_risk_shift)
    return ra


def utility_from_margins(margins, agent):
    """
    margins: list of (Team A final - Team B final)
    """
    if len(margins) == 0:
        return 0

    s = pd.Series(margins)
    win_prob = (s > 0).mean()
    exp_margin = s.mean()
    variance = s.var() if len(s) > 1 else 0

    return (
        agent.utility_weights["win_prob"] * win_prob +
        agent.utility_weights["margin"] * exp_margin -
        agent.risk_aversion * agent.utility_weights["variance"] * variance
    )
def evaluate_draft_pick(
    candidate,
    team_self,
    team_opp,
    handicaps,
    agent
):
    """
    Utility proxy for draft decisions (non-recursive).
    """

    # Build hypothetical teams
    sim_team_self = team_self + [candidate]

    # Simple team strength metrics
    self_strength = sum(handicaps[p] for p in sim_team_self)
    opp_strength = sum(handicaps[p] for p in team_opp) if team_opp else self_strength

    # Margin proxy (lower handicap total = stronger)
    margin = opp_strength - self_strength

    # Variance proxy: higher spread = riskier
    self_variance = pd.Series([handicaps[p] for p in sim_team_self]).var()
    self_variance = 0 if pd.isna(self_variance) else self_variance

    margins = [margin]  # single-sample proxy

    return utility_from_margins(margins, agent) - agent.risk_aversion * self_variance

def adjust_risk_aversion(base_risk, score_diff):
    """
    score_diff: positive means this team is leading
    """
    if score_diff > 0:
        # Leading → reduce variance exposure
        return min(1.0, base_risk + 0.3)
    elif score_diff < 0:
        # Trailing → seek variance
        return max(0.0, base_risk - 0.3)
    return base_risk

def evaluate_singles_pick(
    candidate,
    self_pool,
    opp_pool,
    handicaps,
    agent,
    score_diff
):
    """
    Utility proxy for singles draft decisions.
    score_diff: positive means agent's team is leading
    """

    # Adjust risk based on score
    agent.risk_aversion = adjust_risk_aversion(
        agent.risk_aversion,
        score_diff
    )

    # --- SAFE opponent average ---
    if len(opp_pool) > 0:
        opp_avg = sum(handicaps[p] for p in opp_pool) / len(opp_pool)
    else:
        # No opponents left → neutral baseline
        opp_avg = handicaps[candidate]

    # Expected margin proxy
    margin = opp_avg - handicaps[candidate]

    # Variance proxy (singles are volatile)
    variance = abs(handicaps[candidate] - opp_avg)

    margins = [margin]

    return utility_from_margins(margins, agent) - agent.risk_aversion * variance
def evaluate_pairing_utility(
    pair_self,
    pair_opp,
    handicaps,
    agent,
    match_type,
    score_diff,
    profile: Optional[StrategyProfile] = None,
    n_sims: int = 15,
    return_components: bool = False,
    consistency=None
):
    """
    Explicit utility for a matchup based on *per-hole tournament points*.

    Utility components:
      - win probability of the matchup (by tournament points)
      - expected tournament-point margin
      - variance penalty (risk-adjusted)

    score_diff: positive means Team A is leading; negative means Team A is trailing.
    """
    profile = profile or StrategyProfile()

    # Use the explicit profile to set agent risk aversion
    agent.risk_aversion = adjusted_risk_aversion(profile, score_diff)
    ra = agent.risk_aversion

    stats = matchup_statistics(pair_self, pair_opp, handicaps, match_type, consistency)
    win_prob = stats["win_prob"]
    exp_margin = stats["exp_margin"]
    variance = stats["variance"]

    utility = (
        profile.win_weight * win_prob +
        profile.point_margin_weight * exp_margin -
        ra * profile.variance_weight * variance
    )

    if return_components:
        return utility, {
            "win_prob": win_prob,
            "exp_margin": exp_margin,
            "variance": variance,
            "risk_aversion": ra,
            "weights": {
                "win_weight": profile.win_weight,
                "point_margin_weight": profile.point_margin_weight,
                "variance_weight": profile.variance_weight
            }
        }

    return utility

def assign_voter_modes(players):
    return {p: random.choice(VOTER_MODES) for p in players}

def vote_for_captains(modes, h):
    votes = {p: 0 for p in h}
    names = list(h.keys())
    for voter, mode in modes.items():
        if mode == "Rational": picks = sorted(names, key=lambda x: (h[x], x))[:2]
        elif mode == "Reverse": picks = sorted(names, key=lambda x: (-h[x], x))[:2]
        elif mode == "Chaotic":
            s = sorted(names, key=lambda x: (h[x], x))
            picks = [s[0], s[-1]]
        else: picks = random.sample(names, 2)
        for p in picks: votes[p] += 1
    ranked = sorted(votes.items(), key=lambda x: (-x[1], h[x[0]], x[0]))
    return [ranked[0][0], ranked[1][0]], votes

def snake_team_draft(captains, handicaps):
    if len(handicaps) != 12 or len(captains) != 2 or len(set(captains)) != 2 or not set(captains) <= set(handicaps):
        raise ValueError("Expected 12 golfers and two distinct captains")
    pool = [p for p in handicaps if p not in captains]

    team_a = [captains[0]]
    team_b = [captains[1]]

    agent_a = Agent(captains[0])
    agent_b = Agent(captains[1])

    expected_score_diff = handicaps[captains[1]] - handicaps[captains[0]]

    # Snake order: A, B, B, A, A, B
    order = [("A", "B", "B", "A")[i % 4] for i in range(len(pool))]

    for turn in order:
        if turn == "A":
            best_pick = None
            best_u = -float("inf")

            agent_a.risk_aversion = adjust_risk_aversion(
                agent_a.risk_aversion,
                expected_score_diff
            )

            for candidate in pool:
                u = evaluate_draft_pick(
                    candidate,
                    team_a,
                    team_b,
                    handicaps,
                    agent_a
                )
                if u > best_u:
                    best_u = u
                    best_pick = candidate

            team_a.append(best_pick)
            pool.remove(best_pick)

        else:
            best_pick = None
            best_u = -float("inf")

            agent_b.risk_aversion = adjust_risk_aversion(
                agent_b.risk_aversion,
                -expected_score_diff
            )
            
            for candidate in pool:
                u = evaluate_draft_pick(
                    candidate,
                    team_b,
                    team_a,
                    handicaps,
                    agent_b
                )
                if u > best_u:
                    best_u = u
                    best_pick = candidate

            team_b.append(best_pick)
            pool.remove(best_pick)

    return [team_a, team_b], pool


# Gross-score sampling now lives in performance_model.py.

def make_unique_columns(cols):
    counts = {}
    out = []
    for c in cols:
        n = counts.get(c, 0)
        if n == 0:
            out.append(c)
        else:
            out.append(f"{c}_{n}")
        counts[c] = n +1
    return out

def generate_pars(num_holes):
    """
    Generate a realistic par distriubution for a 9-hole side. 
    Default: 2x Par 3 5x Par 4, 2x Par 5
    """
    if num_holes == 9:
        pars = [3,3,4,4,4,4,4,5,5]
        random.shuffle(pars)
        return pars
    pars = []
    n3 = round(num_holes * (2/9))
    n5 = round(num_holes * (2/9))
    n4 = max(0, num_holes - n3 - n5)
    pars = ([3] * n3) + ([4] * n4) + ([5] * n5)
    random.shuffle(pars)
    return pars[ :num_holes]

def play_match(pair_a, pair_b, handicaps, match_type="scramble", consistency=None):
    pars = generate_pars(HOLES_PER_MATCH)

    match_score = 0  # + = Team A up, - = Team B up
    hole_scorecard = []

    for i, par in enumerate(pars, start=1):

        strokes_a = sample_strokes(pair_a, handicaps, match_type, par, consistency)
        strokes_b = sample_strokes(pair_b, handicaps, match_type, par, consistency)

        # --- Determine hole result ---
        outcome = hole_winner_from_strokes(strokes_a, strokes_b)
        hole_winner = "HALVE" if outcome == "TIE" else outcome
        match_score += 1 if outcome == "A" else -1 if outcome == "B" else 0

        hole_scorecard.append({
            "hole": i,
            "par": par,
            "strokes_a": strokes_a,
            "strokes_b": strokes_b,
            "hole_winner": hole_winner,
            "match_score": match_score
        })
    pts_a, pts_b = score_round([{"hole_winners": [
        "TIE" if h["hole_winner"] == "HALVE" else h["hole_winner"]
        for h in hole_scorecard]}])

    return pts_a, pts_b, hole_scorecard, None

def points_from_winner(w):
    if w == "A": 
        return 1, 0.0
    if w == "B": 
        return 0.0, 1.0
    return 0.5, 0.5

def sum_round_points(round_holes):
    a, b = 0.0, 0.0
    for match in round_holes:
        for h in match["hole_scorecard"]:
            pa, pb = points_from_winner(h["hole_winner"])
            a += pa
            b += pb
    return a, b
def compute_round_tournament_points(round_holes, expected_matches=None, expected_holes=HOLES_PER_MATCH):
    pts_a, pts_b = sum_round_points(round_holes)
    if expected_matches is not None:
        expected_total = expected_matches * expected_holes
        actual_total = pts_a + pts_b
        if abs(actual_total - expected_total) > 1e-9:
            st.warning(
                f"⚠️ Tournament points validation failed: expected {expected_total} total points, "
                f"got {actual_total:.1f}. (Matches={expected_matches}, holes/match={expected_holes})"
            )

    return pts_a, pts_b
def fmt_pair(p):
    if isinstance(p, (list, tuple)): return " & ".join(p)
    return str(p)

def format_debug_df(df):
    """
    Cleans and formats decision-debug tables for readability.
    """
    df = df.copy()

    # Rename columns to human-friendly labels
    rename_map = {
        "A_pair": "Team A Pair",
        "B_pair": "Team B Pair",
        "worst_case_B_response": "Worst B Response",
        "utility(worst_case)": "Decision Score (Worst Case)",
        "utility": "Decision Score",
        "win_prob": "Win %",
        "exp_margin": "Expected Margin",
        "variance": "Variance",
        "risk_aversion": "Risk Aversion"
    }
    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})

    # Convert win probability to %
    if "Win %" in df.columns:
        df["Win %"] = (df["Win %"] * 100).round(1)

    # Round numeric columns
    for col in df.select_dtypes(include="number").columns:
        if col != "Win %":
            df[col] = df[col].round(2)

    return df

def snake_draft_singles_matchups(team_a, team_b, handicaps, leader="A", consistency=None):
    """Initiating captain chooses a complete head-to-head matchup, in snake order.

    Provisional heuristic: maximize expected immediate point margin using the
    existing singles stroke model. This is not a full strategic lookahead.
    """
    if leader not in ("A", "B"):
        raise ValueError("Draft initiator must be A or B")
    pool_a, pool_b = list(team_a), list(team_b)
    other = "B" if leader == "A" else "A"
    matchups = []
    for index in range(len(team_a)):
        initiator = (leader, other, other, leader)[index % 4]
        def utility(pair):
            a, b = pair
            diff = matchup_statistics((a,), (b,), handicaps, "singles", consistency)["exp_margin"]
            return diff if initiator == "A" else -diff
        a_pick, b_pick = max(itertools.product(pool_a, pool_b), key=utility)
        matchups.append((a_pick, b_pick))
        pool_a.remove(a_pick)
        pool_b.remove(b_pick)
    validate_team_matchups(team_a, team_b, [((a,), (b,)) for a, b in matchups], 1)
    return matchups

def simulate_round3_singles_snake(team_a, team_b, handicaps, leader="A", consistency=None):
    """
    Runs Round 3 singles using snake-drafted head-to-head matchups.

    Returns:
      r3_results: list of tuples (Player A, Player B, pts_a, pts_b)
      total_pts_a: float
      total_pts_b: float
      matchups: list of tuples (Player A, Player B)
      r3_holes: list of dicts, each dict has:
          {"pair_a": (a,), "pair_b": (b,), "hole_scorecard": [...]}
    """
    matchups = snake_draft_singles_matchups(team_a, team_b, handicaps, leader, consistency)

    total_a, total_b = 0.0, 0.0
    r3_results = []
    r3_holes = []
    
    for a_player, b_player in matchups:
        pts_a, pts_b, hole_scorecard, _ = play_match(
            (a_player,), (b_player,), handicaps, match_type="singles", consistency=consistency
        )
        total_a += pts_a
        total_b += pts_b
        r3_results.append((a_player, b_player, pts_a, pts_b))
        r3_holes.append({
            "pair_a": (a_player,), "pair_b": (b_player,),
            "hole_scorecard": hole_scorecard
    
        })

    return r3_results, total_a, total_b, matchups, r3_holes
def total_points_from_round_holes(round_holes):
    a_total, b_total = 0, 0
    for match in round_holes:
        for h in match["hole_scorecard"]:
            pa, pb = points_from_winner(h["hole_winner"])
            a_total += pa
            b_total += pb

    return a_total, b_total

def total_points_from_r3_results(r3_results):
    a_total, b_total = 0.0, 0.0
    for _, _, _, _, hole_scorecard in r3_results:
        for h in hole_scorecard:
            pa, pb = points_from_winner(h["hole_winner"])
            a_total += pa
            b_total += pb
    return a_total, b_total



def play_locked_matchups(matchups, handicaps, match_type, consistency=None):
    total_a, total_b = 0, 0
    all_hole_cards = []
    for (pair_a, pair_b) in matchups:
        pts_a, pts_b, hole_scorecard, _ = play_match(
    pair_a, pair_b, handicaps, match_type, consistency)
        total_a += pts_a
        total_b += pts_b
        all_hole_cards.append({
            "pair_a": pair_a, "pair_b": pair_b,
            "hole_scorecard": hole_scorecard
        })
    return total_a, total_b, all_hole_cards
def solve_round_pairings(
    team_a, team_b, handicaps, match_type="scramble", initiative="A",
    score_diff=0, profile_a=None, profile_b=None, strategy=None,
    decision_debug=None, consistency=None
):
    """Sequential maximin selection with best-response counters.

    Candidate evaluations are local to a fixture; no whole-lineup lookahead.
    Both sides use a consistent perspective and scoring scale.
    """
    if initiative not in ("A", "B"):
        raise ValueError("Initiative must be A or B")
    strategy = strategy or DEFAULT_STRATEGY_PROFILES["Balanced"]
    agents = {"A": Agent("Team A"), "B": Agent("Team B")}
    profiles = {"A": profile_a or StrategyProfile(), "B": profile_b or StrategyProfile()}
    remaining = {"A": list(team_a), "B": list(team_b)}
    if decision_debug is not None:
        decision_debug.clear()
        decision_debug.update(match_type=match_type, initiative=initiative, score_diff=score_diff)
    matchups = []
    for index in range(3):
        first = initiative if index % 2 == 0 else ("B" if initiative == "A" else "A")
        second = "B" if first == "A" else "A"
        first_pairs = list(itertools.combinations(remaining[first], 2))
        second_pairs = list(itertools.combinations(remaining[second], 2))
        def evaluate(side, own, opponent):
            diff = score_diff if side == "A" else -score_diff
            _, components = evaluate_pairing_utility(
                own, opponent, handicaps, agents[side], match_type, diff,
                profile=profiles[side], return_components=True, consistency=consistency)
            score = (strategy["w_winprob"] * components["win_prob"]
                     + strategy["w_ev_margin"] * components["exp_margin"]
                     - strategy["w_variance"] * components["variance"] * 10.0)
            return score, components
        candidates = []
        for own in first_pairs:
            worst = min(((opponent, *evaluate(first, own, opponent))
                         for opponent in second_pairs), key=lambda item: item[1])
            candidates.append((own, *worst))
        chosen_first, _, _, _ = max(candidates, key=lambda item: item[2])
        responses = [(opponent, *evaluate(second, opponent, chosen_first))
                     for opponent in second_pairs]
        chosen_second, _, _ = max(responses, key=lambda item: item[1])
        chosen = {first: chosen_first, second: chosen_second}
        matchups.append((chosen["A"], chosen["B"]))
        for side in ("A", "B"):
            remaining[side] = [p for p in remaining[side] if p not in chosen[side]]
        if index == 0 and first == "A" and decision_debug is not None:
            decision_debug["first_match"] = {
                "A_candidates_top3": [
                    {"Team A Pair": " & ".join(p), "Worst B Response": " & ".join(q),
                     "Decision Score (Worst Case)": u, "Win %": c["win_prob"],
                     "Expected Margin": c["exp_margin"], "Variance": c["variance"]}
                    for p, q, u, c in sorted(candidates, key=lambda x: x[2], reverse=True)[:3]],
                "A_chosen": " & ".join(chosen["A"]),
                "B_best_response_top3": [
                    {"Team B Pair": " & ".join(p), "Decision Score": u,
                     "Win %": c["win_prob"], "Expected Margin": c["exp_margin"],
                     "Variance": c["variance"]}
                    for p, u, c in sorted(responses, key=lambda x: x[1], reverse=True)[:3]],
                "B_chosen": " & ".join(chosen["B"])
            }
    validate_team_matchups(team_a, team_b, matchups, 2)
    total_a, total_b, all_hole_scores = play_locked_matchups(matchups, handicaps, match_type, consistency)
    return matchups, total_a, total_b, all_hole_scores

# Legacy singles draft removed: simulate_round3_singles_snake is the single active path.

# ---------------------------
# WRAPPER FOR FULL TOURNAMENT
# ---------------------------
def run_full_tournament(handicaps, consistency=None):
    # 1. Vote
    modes = assign_voter_modes(list(handicaps.keys()))
    captains, votes = vote_for_captains(modes, handicaps)
    # TEMP: create agents for captains (not used yet)
    agent_a = Agent(captains[0])
    agent_b = Agent(captains[1])

    # 2. Draft
    teams, _ = snake_team_draft(captains, handicaps)
    team_a, team_b = teams[0], teams[1]

        # Utility profiles (hard-coded for now; UI dials come next)
    profile_a = StrategyProfile(
        win_weight=1.0,
        point_margin_weight=1.0,
        variance_weight=0.6,
        base_risk_aversion=0.5,
        lead_risk_shift=0.3,
        trail_risk_shift=0.3
    )
    profile_b = StrategyProfile(
        win_weight=1.0,
        point_margin_weight=1.0,
        variance_weight=0.6,
        base_risk_aversion=0.5,
        lead_risk_shift=0.3,
        trail_risk_shift=0.3
    )
    
    # 3. Round 1 (Scramble) — pairing selection uses explicit utility
    decision_debug_r1 = {}
    r1_matchups, r1_pts_a, r1_pts_b, r1_holes = solve_round_pairings(
        team_a, team_b, handicaps,
        match_type="scramble",
        initiative="A",
        score_diff=0,
        profile_a=profile_a,
        profile_b=profile_b,
        strategy=get_strategy(),
        decision_debug=decision_debug_r1,
        consistency=consistency
    )


    # 4. Round 2 (Alt)
    r2_pts_a, r2_pts_b, r2_holes = play_locked_matchups(
    r1_matchups, handicaps,
    match_type="alt", consistency=consistency,
)


    # 5. Check winner for R3 draft advantage
    curr_a = r1_pts_a + r2_pts_a
    curr_b = r1_pts_b + r2_pts_b
    leader = result_for_scores(curr_a, curr_b)
    # Provisional policy: leading captain chooses to initiate; a tie uses a coin flip.
    first_picker = random.choice(("A", "B")) if leader == "TIE" else leader

    # 6. Round 3 (Singles)
    r3_results, r3_pts_a, r3_pts_b, r3_matchups, r3_holes = simulate_round3_singles_snake(
        team_a, team_b, handicaps, first_picker, consistency
    )

    validate_team_matchups(team_a, team_b, r1_matchups, 2)
    r2_matchups = [(m["pair_a"], m["pair_b"]) for m in r2_holes]
    validate_team_matchups(team_a, team_b, r2_matchups, 2)
    validate_locked_matchups(r1_matchups, r2_matchups)
    validate_team_matchups(team_a, team_b, [((a,), (b,)) for a, b in r3_matchups], 1)
    def scoring_cards(round_holes):
        return [{"hole_winners": [
            "TIE" if h["hole_winner"] == "HALVE" else h["hole_winner"]
            for h in match["hole_scorecard"]]} for match in round_holes]
    total_a, total_b = score_tournament([scoring_cards(r) for r in (r1_holes, r2_holes, r3_holes)])
    if (total_a, total_b) != (curr_a + r3_pts_a, curr_b + r3_pts_b):
        raise ValueError("Round points disagree with tournament score")
    tournament_pts_a, tournament_pts_b = total_a, total_b
    outcome = result_for_scores(total_a, total_b)

    return {
        "team_a": team_a, "team_b": team_b,
        "captains": captains,
        "r1": (r1_matchups, r1_pts_a, r1_pts_b, r1_holes),
        "r2": (r1_matchups, r2_pts_a, r2_pts_b, r2_holes),
        "r3": (r3_results, r3_pts_a, r3_pts_b, r3_matchups, r3_holes),
        "tournament_points": (tournament_pts_a, tournament_pts_b),
        "decision_debug": {
            "r1": decision_debug_r1
        },
        "final": (total_a, total_b),
        "round3_first_picker": first_picker,
        "round2_leader": leader,
        "winner": {"A": "Team A", "B": "Team B", "TIE": "Tie"}[outcome]
        
    }

# ---------------------------
# STREAMLIT UI
# ---------------------------
st.title("⛳ 2027 Invitational Strategy Simulator")
st.caption(f"12 golfers · 108 points available · {winning_threshold(108):g} to win outright")

# --- SIDEBAR CONFIG ---
st.sidebar.header("Configuration")
with st.sidebar:
    with st.expander("### Edit Players"):
        custom_handicaps = {}
        custom_consistency = {}
        st.caption(
            "Think about your last five rounds on similar courses. "
            "If you typically shoot around 87, are your scores usually close "
            "to 87, or do you have big swings between good and bad days?"
        )
        consistency_levels = {
            "Very consistent": (0.5, "Scores are usually tightly clustered."),
            "Consistent": (0.7, "Scores stay fairly close to your usual round."),
            "Typical": (1.0, "A normal mix of good and bad rounds."),
            "Volatile": (1.5, "Scores often swing substantially."),
            "Very volatile": (2.0, "Big swings between your best and worst rounds."),
        }
        st.caption("Left = consistent · Right = volatile. Choose the closest description.")
        for p, h in DEFAULT_PLAYERS.items():
            name = st.text_input(f"Player name ({p})", value=p, key=f"name_{p}").strip()
            handicap = st.number_input(f"Handicap ({p})", value=h, step=1, key=f"hcp_{p}")
            level = st.select_slider(
                f"Scoring consistency ({p})",
                options=list(consistency_levels),
                value="Typical",
                key=f"consistency_level_{p}",
            )
            spread, description = consistency_levels[level]
            st.caption(f"{level} — {description}")
            if name and name not in custom_handicaps:
                custom_handicaps[name] = handicap
                custom_consistency[name] = spread
    st.markdown("## Strategy")
    st.session_state.strategy_profile = st.expander(
        "Variance profile", expanded=False).selectbox(
        "Select Strategy Profile",
        options=list(DEFAULT_STRATEGY_PROFILES.keys()),
        index=list(DEFAULT_STRATEGY_PROFILES.keys()).index(st.session_state.strategy_profile),
        help="Controls the game-theory weighting between win probability, expected margin, and variance."
    )

    with st.expander("Advanced variance knobs", expanded=False):
        s = get_strategy()
        w_variance = st.slider("Variance penalty", 0.0, 2.0, float(s["w_variance"]), 0.05)
        w_downside = st.slider("Downside penalty", 0.0, 2.0, float(s["w_downside"]), 0.05)
        w_ev_margin = st.slider("Expected margin weight", 0.0, 2.0, float(s["w_ev_margin"]), 0.05)
        lead_protect = st.slider("Protect lead multiplier", 0.5, 1.5, float(s["lead_protect"]), 0.05)
        trail_chase = st.slider("Chase upside multiplier", 0.5, 1.5, float(s["trail_chase"]), 0.05)

        st.session_state.strategy_overrides = {
            "w_variance": w_variance,
            "w_downside": w_downside,
            "w_ev_margin": w_ev_margin,
            "lead_protect": lead_protect,
            "trail_chase": trail_chase,
        }    
    run_btn = st.button("Run Single Simulation")


st.sidebar.markdown("---")
st.sidebar.write("### Monte Carlo Mode")
num_sims = st.sidebar.number_input("Simulations", value=100, step=50)
run_multi_btn = st.sidebar.button("Run Monte Carlo")

# --- MAIN DISPLAY ---
tab1, tab2 = st.tabs(["Single Match View", "Monte Carlo Analysis"])

# TAB 1: SINGLE MATCH
with tab1:
    if run_btn:
        random.seed(random.randint(0, 10000)) # New seed every click
        if len(custom_handicaps) != 12:
            st.error("Enter 12 unique, nonempty player names.")
            st.stop()
        data = run_full_tournament(custom_handicaps, custom_consistency)
        
        r1_matchups, r1_pts_a, r1_pts_b, r1_holes = data['r1']
        r2_matches, r2_pts_a, r2_pts_b, r2_holes = data['r2']
        r3_res, r3a, r3b, r3_matchups, r3_holes = data['r3']
        r1_score_lookup = {}
        for match in r1_holes:
            pair_a = match["pair_a"]
            pair_b = match["pair_b"]

            final_match_score = match["hole_scorecard"][-1]["match_score"]

            r1_score_lookup[pair_a] = final_match_score
            r1_score_lookup[pair_b] = -final_match_score
        # Display Teams
        st.subheader(f"Captains: {data['captains'][0]} (Team A) vs {data['captains'][1]} (Team B)")
        col1, col2 = st.columns(2)
        with col1:
            st.info(f"**Team A**\n\n" + ", ".join(data['team_a']))
        with col2:
            st.success(f"**Team B**\n\n" + ", ".join(data['team_b']))


        # Round 1
        st.subheader("Round 1 – Scramble")
        # --- Decision Debug (Round 1) ---
        dbg = data.get("decision_debug", {}).get("r1", {})
        if dbg.get("first_match"):
            with st.expander("Decision Debug: Round 1 Pairing Selection (Match 1)"):
                fm = dbg["first_match"]

                st.markdown(
                    f"**Initiative:** {dbg.get('initiative')}  \n"
                    f"**Match type:** {dbg.get('match_type')}  \n"
                    f"**Score diff entering pairing:** {dbg.get('score_diff')}"
                )
                with st.popover("What is Decision Score?"):
                    st.markdown(
                        "- **Decision Score** is the model’s ranking for pairing options (higher = better).\n"
                        "- It’s based on simulated outcomes: **win chance** and **expected point margin**, with a penalty for **risk/volatility**.\n"
                        "- When a team is ahead, the model typically prefers **lower-risk** options; when behind, it tolerates **more risk**."
                    )
 
                st.markdown("#### Team A: Top 3 candidate pairs (maximin / worst-case utility)")
                df_a = format_debug_df(pd.DataFrame(fm["A_candidates_top3"]))
                if df_a.columns.duplicated().any():
                    df_a.columns = make_unique_columns(df_a.columns)
                
                def unique_preserve_order(items):
                    seen = set()
                    out = []
                    for x in items:
                        if x not in seen:
                            out.append(x)
                            seen.add(x)
                    return out
                
                cols_a = ["Team A Pair", "Worst B Response", "Decision Score (Worst Case)", "Win %", "Expected Margin", "Variance"]
                cols_a = [c for c in cols_a if c in df_a.columns]

                st.dataframe(df_a[cols_a], hide_index=True, use_container_width=True)
                st.success(f"Chosen Team A pair: {fm['A_chosen']}")

                st.markdown("#### Team B: Top 3 responses vs chosen Team A pair")
                df_b = format_debug_df(pd.DataFrame(fm["B_best_response_top3"]))

                if df_b.columns.duplicated().any():
                    df_b.columns = make_unique_columns(df_b.columns)
                cols_b = ["Team B Pair", "Decision Score", "Win %", "Expected Margin", "Variance"]
                cols_b = [c for c in cols_b if c in df_b.columns]
                st.dataframe(df_b[cols_b], hide_index=True, use_container_width=True)
                st.info(f"Chosen Team B pair: {fm['B_chosen']}")
                
                
                from collections import Counter
                dupe_cols_a = [c for c, k in Counter(cols_a).items() if k > 1]
                if dupe_cols_a:
                    st.warning(f"Duplicate cols_a entries: {dupe_cols_a}")

                st.dataframe(df_a[cols_a], hide_index=True, use_container_width=True)
                st.success(f"Chosen Team A pair: {fm['A_chosen']}")

                st.markdown("#### Team B: Top 3 responses vs chosen Team A pair")
                df_b = format_debug_df(pd.DataFrame(fm["B_best_response_top3"]))

                cols_b = ["Team B Pair", "Decision Score", "Win %", "Expected Margin", "Variance"]
                cols_b = [c for c in cols_b if c in df_b.columns]
                st.dataframe(df_b[cols_b], hide_index=True, use_container_width=True)
                st.info(f"Chosen Team B pair: {fm['B_chosen']}")

                st.caption(
                    "How to read this: When picking pairings, captains weigh win odds and scoring potential. "
                    "If they’re ahead, they play it safe; if they’re behind, they’re willing to take risks."
                )

        for match_idx, match in enumerate(r1_holes):
            pair_a = match["pair_a"]
            pair_b = match["pair_b"]
            hole_scorecard = match["hole_scorecard"]
            st.markdown(
                f"**Match {match_idx + 1}: "
                f"{pair_a[0]} & {pair_a[1]} vs {pair_b[0]} & {pair_b[1]}**"
            )

            rows = []
            match_pts_a = 0.0
            match_pts_b = 0.0

            for h in hole_scorecard:
                pa, pb = points_from_winner(h["hole_winner"])
                match_pts_a += pa
                match_pts_b += pb
                rows.append({
                    "Hole": h["hole"],
                    "Par": h["par"],
                    f"({pair_a[0]} & {pair_a[1]})": h["strokes_a"],
                    f"({pair_b[0]} & {pair_b[1]})": h["strokes_b"],
                    "Result:": (
                        "½" if h["hole_winner"] == "HALVE"
                        else f"Team {h['hole_winner']}"),
                    
                    "Match": (
                            "AS" if h["match_score"] == 0
                            else f"A +{h['match_score']}" if h["match_score"] > 0
                            else f"B +{abs(h['match_score'])}"
                    )
            
                })
            df = pd.DataFrame(rows)
            st.dataframe(df, hide_index=True, use_container_width=True)

        # Round 2
        st.markdown("### Round 2: Alt Shot")
        
        r2_data = []
        for (pair_a, pair_b) in r2_matches:
            r2_data.append({"Team A Pair": " & ".join(pair_a), "Team B Pair": " & ".join(pair_b)})
        st.dataframe(pd.DataFrame(r2_data), hide_index=True, use_container_width=True)

        total_score_a = r1_pts_a + r2_pts_a
        total_score_b = r1_pts_b + r2_pts_b
        st.caption(f"Score after R2: Team A {total_score_a} - {total_score_b} Team B")
        
        st.markdown("#### Round 2 Hole-by-Hole Scores")

        for match_idx, match in enumerate(r2_holes):
            pair_a = match["pair_a"]
            pair_b = match["pair_b"]
            hole_scorecard = match["hole_scorecard"]

            st.markdown(
                f"**Match {match_idx + 1}: "
                f"{pair_a[0]} & {pair_a[1]} vs {pair_b[0]} & {pair_b[1]}**"
            )
            col_a = f"{pair_a[0]} & {pair_a[1]}"
            col_b = f"{pair_b[0]} & {pair_b[1]}"
            df = pd.DataFrame(hole_scorecard)
            df = df.rename(columns={
                "hole": "Hole",
                "par": "Par",
                "strokes_a": col_a,
                "strokes_b": col_b,
                "hole_winner": "Result",
                "match_score": "Match"
            })

            def format_result(x):
                if x == "HALVE": return "½"
                if x == "A": return "A"
                if x == "B": return "B"
                return x
            df["Result"] = df["Result"].map({"A": "A", "B": "B", "HALVE": "½"}).fillna(df["Result"])

            def format_match(ms):
                if ms == 0: return "AS"
                if ms > 0: return f"A +{ms}"
                return f"B +{abs(ms)}"
            df["Match"] = df["Match"].apply(format_match)
            st.dataframe(
                df[["Hole", "Par", col_a, col_b,
                    "Result",
                    "Match"]],
                hide_index=True,
                use_container_width=True
            )
        
        # Round 3
        st.markdown("### Round 3: Singles")
        st.markdown("### Drafted Round 3 Matchups")
        st.caption(f"Round 2 leader: {data['round2_leader']} · First pick: Team {data['round3_first_picker']}")
        st.dataframe(
            pd.DataFrame(
                [{"Match": i + 1, "Team A": a, "Team B": b} for i, (a, b) in enumerate(r3_matchups)]
            ),
            hide_index=True,
            use_container_width=True
        )
        st.markdown("### Round 3 Hole-by-Hole Scores")
        for i, match in enumerate(r3_holes):
            a_name = match["pair_a"][0]
            b_name = match["pair_b"][0] # Singles, so only one name per pair
            st.markdown(f"**Match {i + 1}: {a_name} vs {b_name}**")
            df = pd.DataFrame(match["hole_scorecard"]).rename(columns={
                "hole": "Hole",
                "par": "Par",
                "strokes_a": a_name,
                "strokes_b": b_name,
                "hole_winner": "Result",
                "match_score": "Match"
            })

            df["Result"] = df["Result"].map({"A": "A", "B": "B", "HALVE": "½"}).fillna(df["Result"])

            def format_match(ms):
                if ms == 0: return "AS"
                if ms > 0: return f"A +{ms}"
                return f"B +{abs(ms)}"
            df["Match"] = df["Match"].apply(format_match)

            st.dataframe(
                df[["Hole", "Par", a_name, b_name, "Result", "Match"]],
                hide_index=True,
                use_container_width=True
            )
       
        # Final
        fa, fb = data['final']
        tp_a, tp_b = data["tournament_points"]
        
        
        st.divider()
        st.subheader("Final Scores")
        m1, m2, m3 = st.columns(3)
        m1.metric("Team A Final", tp_a)
        m2.metric("Team B Final", tp_b)
        m3.write(f"### Winner: {data['winner']}")

# TAB 2: MONTE CARLO
with tab2:
    if run_multi_btn:
        if len(custom_handicaps) != 12:
            st.error("Enter 12 unique, nonempty player names.")
            st.stop()
        st.write(f"Running {num_sims} simulations...")
        progress_bar = st.progress(0)
        
        results = []
        winners = []
        margin = []

        for i in range(num_sims):
            # No fixed seed here, we want variance
            res = run_full_tournament(custom_handicaps, custom_consistency)
            diff = res['final'][0] - res['final'][1] # A - B
            results.append(res)
            winners.append(res['winner'])
            margin.append(diff)
            progress_bar.progress((i + 1) / num_sims)
        
        # Analytics
        df_res = pd.DataFrame({"Winner": winners, "Margin (A - B)": margin})
        
        st.subheader("Win Distribution")
        fig = px.histogram(df_res, x="Margin (A - B)", color="Winner", nbins=20, 
                           title="Distribution of Point Margins (Positive = A Wins)")
        st.plotly_chart(fig, use_container_width=True)
        
        win_counts = df_res['Winner'].value_counts()
        st.write("### Win Counts")
        st.bar_chart(win_counts)

        st.dataframe(win_counts)
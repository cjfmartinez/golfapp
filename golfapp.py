from statistics import variance
from html import escape
from performance_model import sample_strokes, matchup_statistics, hole_distribution, RELATIVE_SCORES
from war_room import outcome_odds, best_singles_lineups, draft_options, partnership_plan, points_distribution
from tournament_rules import (hole_winner_from_strokes, score_round, score_tournament,
    result_for_scores, validate_team_matchups, validate_locked_matchups, winning_threshold)
import streamlit as st
from streamlit.components.v1 import html as draft_clock_component
import random
import time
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

st.set_page_config(page_title="Insertion Invitational", page_icon="⛳", layout="wide", initial_sidebar_state="collapsed")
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
    "Frank": 20, "Gus": 20, "Erik": 20, "Willis": 25,
    "Carlos": 30, "Jeff": 30, "Bo": 30, "Cameron": 32
}
VOTER_MODES = ["Rational", "Reverse", "Chaotic", "Random"]
HOLES_PER_MATCH = 9
MAX_STROKES_OVER_PAR = 6  # Model blow-up hole cap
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

def snake_team_draft(captains, handicaps, first="A", consistency=None,
                     strategy_a=None, strategy_b=None):
    """Greedy draft using field-relative singles strength and scoring risk.

    This is a transparent heuristic, not a full tournament draft optimizer.
    Each captain independently chooses a risk preference.
    """
    if len(handicaps) != 12 or len(captains) != 2 or len(set(captains)) != 2 or not set(captains) <= set(handicaps):
        raise ValueError("Expected 12 golfers and two distinct captains")
    if first not in ("A", "B"):
        raise ValueError("Invalid draft priority")
    pool = [p for p in handicaps if p not in captains]
    teams = {"A": [captains[0]], "B": [captains[1]]}
    strategies = {"A": strategy_a or DEFAULT_STRATEGY_PROFILES["Balanced"],
                  "B": strategy_b or DEFAULT_STRATEGY_PROFILES["Balanced"]}
    ratings = {}
    for p in pool:
        stats = [matchup_statistics((p,), (q,), handicaps, "singles", consistency)
                 for q in handicaps if q != p]
        ratings[p] = tuple(sum(v[k] for v in stats)/len(stats)
                           for k in ("win_prob", "exp_margin", "variance"))
    other = "B" if first == "A" else "A"
    order = [(first, other, other, first)[i % 4] for i in range(len(pool))]
    for side in order:
        w = strategies[side]
        def value(p):
            win, margin, var = ratings[p]
            return w["w_winprob"] * win + w["w_ev_margin"] * margin - w["w_variance"] * var ** 0.5
        pick = max(pool, key=value)
        teams[side].append(pick)
        pool.remove(pick)
    return [teams["A"], teams["B"]], pool


def draft_pick_commentary(sequence, order, captains, handicaps, consistency, profiles, simulated=True, seed=None):
    """Varied clubhouse commentary grounded in the available field and actual picks."""
    pool=[p for p in handicaps if p not in captains]
    ratings={}
    for p in pool:
        stats=[matchup_statistics((p,),(q,),handicaps,"singles",consistency) for q in handicaps if q!=p]
        ratings[p]=tuple(sum(v[k] for v in stats)/len(stats) for k in ("win_prob","exp_margin","variance"))
    names=dict(zip(("A","B"),captains))
    rng=random.Random(repr((seed,sequence,order,captains,profiles,simulated)))
    used=set()
    def line(*options):
        fresh=[x for x in options if x not in used]
        chosen=rng.choice(fresh or options)
        used.add(chosen)
        return chosen
    notes=[]
    for i,(side,pick) in enumerate(zip(order,sequence)):
        captain=names[side]
        rival=names["B" if side=="A" else "A"]
        profile=profiles[0 if side=="A" else 1]
        previous=sequence[i-1] if i else None
        if len(pool)==1:
            notes.append(line(
                f"{captain} gets {pick}, the last golfer standing. No scouting genius required. Save the excuses for the course.",
                f"And {pick} rounds out Team {captain}. Not exactly a bidding war, but the last pick still has points to win.",
                f"{pick} goes to {captain}. The draft board is empty and the excuses are already in midseason form.",
                f"With the final pick, {captain} gets {pick}. Everybody has a team. Nobody has a good alibi."))
            pool.remove(pick)
            continue
        if i==0:
            intro=line(f"{captain} comes out swinging with {pick}.",f"First off the board: {pick}, courtesy of {captain}.",f"{captain} sets the tone by grabbing {pick}.")
        elif order[i-1]==side:
            intro=line(f"{captain} doubles up: {previous}, then {pick}.",
                f"Still on the clock, {captain} adds {pick} to the haul.",
                f"{rival} has to sit and watch {captain} grab {pick} too.",
                f"{captain} follows {previous} with {pick}. Two picks, no intermission.")
        else:
            intro=line(f"After {rival} takes {previous}, {captain} answers with {pick}.",
                f"{previous} is gone. {captain} counters with {pick}.",
                f"{captain} fires back at {rival} with {pick}.",
                f"The board turns over and {captain} grabs {pick}.",
                f"{rival} got {previous}; {captain} gets {pick}.")
        low=min(handicaps[p] for p in pool)
        lowest=[p for p in pool if handicaps[p]==low]
        spread=(consistency or {}).get(pick,1.0)
        if not simulated:
            reason=line("That's your call, not the computer's. Let's see whether it ages well.",
                "A human made this decision. Keep that in mind when the complaints start.",
                "No algorithm to blame for this one. Enjoy the responsibility.")
        elif pick in lowest:
            if len(lowest)==1:
                reason=line("Lowest handicap left means best golfer on paper. Yes, that's how handicaps work.",
                    "The best remaining handicap is off the board. Apparently someone did the homework.",
                    "The lowest handicap available. Not a bad time to remember that lower is better.",
                    "That's the best golfer left by handicap. No need to get a calculator out.")
            else:
                reason=line("One of the best handicaps still available. The model ranks players by scoring and risk.",
                    "Plenty of golfers at that handicap; the model likes this one's scoring profile.",
                    "He's taking one of the lowest handicaps left. Not much of a mystery, is it?")
            if spread>=1.5:
                reason+=" "+line("Could be fireworks. Could be a crime scene on the scorecard.",
                    "The scoring can get wild, so don't start counting points yet.")
            elif spread<=.7:
                reason+=" "+line("A steady hand wouldn't hurt around here.","Less drama on the scorecard. Allegedly.")
            elif profile=="Conservative":
                reason+=" "+line("His strategy isn't looking for unnecessary drama.","Steady points beat a highlight reel in this playbook.")
            elif profile=="Aggressive":
                reason+=" "+line("He's here for points, not participation trophies.","This strategy likes scoring upside more than playing it safe.")
        else:
            alternative=max(lowest,key=lambda p:ratings[p][1])
            if ratings[pick][2]<ratings[alternative][2] and ratings[pick][1]<ratings[alternative][1]:
                reason=line(f"He leaves lower-handicap {alternative} available for a steadier projected matchup. Less chaos, fewer apologies.",
                    f"{alternative} has the better handicap, but {pick} offers a tighter projected scoring margin. Someone values their blood pressure.",
                    f"A little less expected scoring strength than {alternative}, but also less matchup volatility. Boring can be beautiful.")
            elif ratings[pick][1]>ratings[alternative][1]:
                reason=line(f"Lower-handicap {alternative} is still there, but the model expects more hole points from {pick}. Read that twice if necessary.",
                    f"The handicap says {alternative}; the scoring model likes {pick} for points. That's why we don't just sort a list.",
                    f"{pick} projects to earn more points across the field than {alternative}, despite the higher handicap. Go figure.")
            else:
                reason=line(f"He passes on lower-handicap {alternative}. The {profile.lower()} strategy prefers {pick}'s mix of scoring and risk. Save the receipts.",
                    f"{alternative} has the better handicap, but the model ranks {pick} higher on this captain's strategy. Bold call.",
                    f"Interesting one: {alternative} stays on the board. {pick} gets the nod on the overall scoring-and-risk rating.")
        if simulated and i in (2,4,6,8) and i+1<len(sequence) and order[i+1]!=side and len(reason.split())<19:
            reason+=" "+line(f"Over to {rival}.",f"{rival} is back on the clock.",f"Your move, {rival}.")
        notes.append(intro+" "+reason)
        pool.remove(pick)
    return notes


def draft_clock_markup(pick, team, handicap, index, side, playing, phase_remaining, deadline_epoch_ms):
    """Stable iframe markup: the browser paints the clock, not Streamlit reruns."""
    color="#D5BB83" if side=="B" else "#123C2C"
    ink="#123C2C" if side=="B" else "#FFFDF7"
    accent="#123C2C" if side=="B" else "#DEC58C"
    return f"""<!doctype html><html><head><meta name="viewport" content="width=device-width, initial-scale=1">
<style>
* {{box-sizing:border-box}}
html,body {{margin:0;padding:0;overflow:hidden;background:transparent;}}
.card {{position:relative;height:150px;margin:2px 2px 3px;border-radius:11px;background:{color};color:{ink};text-align:center;font-family:system-ui,-apple-system,sans-serif;display:flex;flex-direction:column;justify-content:center;align-items:center;gap:4px;padding:10px 8px;}}
svg {{position:absolute;inset:0;width:100%;height:100%;pointer-events:none;overflow:visible;}}
path {{fill:none;stroke-width:3;stroke-linecap:butt;}}
#track {{stroke:{accent};opacity:.20;}}
#sweep {{stroke:{accent};}}
small {{font-size:11px;letter-spacing:.07em;color:{accent};font-weight:600;}}
strong {{font:600 30px/1.1 Georgia,serif;max-width:96%;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;}}
.detail {{font-size:12px;color:{accent};}}
#clock {{margin-top:4px;background:rgba(127,127,127,.14);border-radius:5px;padding:4px 10px;font-size:11px;font-weight:700;letter-spacing:.08em;font-variant-numeric:tabular-nums;}}
</style></head><body>
<div class="card" id="card">
<svg id="outline" aria-hidden="true"><path id="track"/><path id="sweep"/></svg>
<small>PICK {index+1} OF 10 · {escape(team)}</small><strong>{escape(pick)}</strong>
<div class="detail">{handicap:g} HCP · {escape(team)} selects</div><div id="clock"></div>
</div>
<script>
const duration=7, playing={str(bool(playing)).lower()}, initial={float(phase_remaining):.6f}, deadline={int(deadline_epoch_ms or 0)}, lastPick={str(index==9).lower()};
const card=document.getElementById('card'), svg=document.getElementById('outline'), track=document.getElementById('track'), sweep=document.getElementById('sweep'), clock=document.getElementById('clock');
let length=0, shown=-1, frame=0;
const reduced=window.matchMedia('(prefers-reduced-motion: reduce)').matches;
// Use a single browser timeline. If device and server clocks disagree,
// fall back to the phase duration rather than letting the clock jump.
const wallRemaining=(deadline-Date.now())/1000;
const startRemaining=playing && Math.abs(wallRemaining-initial)<2 ? Math.max(0,Math.min(initial,wallRemaining)) : initial;
const started=performance.now();
function remaining(now) {{return playing ? Math.max(0,startRemaining-(now-started)/1000) : initial;}}
function geometry() {{
  const w=card.clientWidth,h=card.clientHeight,p=2,r=10,c=w/2;
  if(w<30 || h<30)return;
  svg.setAttribute('viewBox','0 0 '+w+' '+h);
  // Closed path starts at top center, follows the actual rounded rectangle,
  // and finishes at precisely the same point, without stretching the corners.
  const d='M '+c+' '+p+' H '+(w-p-r)+' Q '+(w-p)+' '+p+' '+(w-p)+' '+(p+r)+' V '+(h-p-r)+' Q '+(w-p)+' '+(h-p)+' '+(w-p-r)+' '+(h-p)+' H '+(p+r)+' Q '+p+' '+(h-p)+' '+p+' '+(h-p-r)+' V '+(p+r)+' Q '+p+' '+p+' '+(p+r)+' '+p+' Z';
  track.setAttribute('d',d);sweep.setAttribute('d',d);length=sweep.getTotalLength();
}}
function paint(now) {{
  const left=remaining(now), seconds=Math.ceil(left);
  const fraction=(reduced ? Math.ceil(left) : left)/duration;
  if(length) {{
    sweep.setAttribute('stroke-dasharray',(length*Math.min(1,fraction))+' '+(length+1));
    sweep.style.visibility=left>0?'visible':'hidden';
  }}
  if(seconds!==shown) {{
    shown=seconds;
    clock.textContent=left<=0 && lastPick?'DRAFT COMPLETE':(!playing?'PAUSED · ':lastPick?'DRAFT COMPLETE IN · ':'NEXT PICK · ')+seconds+'s';
  }}
}}
function animate(now) {{paint(now);if(playing && remaining(now)>0)frame=requestAnimationFrame(animate);}}
geometry();paint(performance.now());
if(window.ResizeObserver)new ResizeObserver(()=>{{geometry();paint(performance.now());}}).observe(card);
else window.addEventListener('resize',()=>{{geometry();paint(performance.now());}});
if(playing)frame=requestAnimationFrame(animate);
window.addEventListener('pagehide',()=>cancelAnimationFrame(frame));
</script></body></html>"""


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
    decision_debug=None, consistency=None, strategy_b=None, select_only=False
):
    """Sequential maximin selection with best-response counters.

    Candidate evaluations are local to a fixture; no whole-lineup lookahead.
    Both sides use a consistent perspective and scoring scale.
    """
    if initiative not in ("A", "B"):
        raise ValueError("Initiative must be A or B")
    strategy = strategy or DEFAULT_STRATEGY_PROFILES["Balanced"]
    strategies = {"A": strategy, "B": strategy_b or strategy}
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
            weights = strategies[side]
            if match_type == "scramble":
                alt = matchup_statistics(own, opponent, handicaps, "alt", consistency)
                components = dict(components)
                components["win_prob"] = (components["win_prob"] + alt["win_prob"]) / 2
                components["exp_margin"] += alt["exp_margin"]
                components["variance"] += alt["variance"]
            score = (weights["w_winprob"] * components["win_prob"]
                     + weights["w_ev_margin"] * components["exp_margin"]
                     - weights["w_variance"] * components["variance"] ** 0.5)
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
    if select_only:
        return matchups, None, None, None
    total_a, total_b, all_hole_scores = play_locked_matchups(matchups, handicaps, match_type, consistency)
    return matchups, total_a, total_b, all_hole_scores

# Legacy singles draft removed: simulate_round3_singles_snake is the single active path.

# ---------------------------
# WRAPPER FOR FULL TOURNAMENT
# ---------------------------
def run_full_tournament(handicaps, consistency=None, *, captains=None, teams=None,
                        draft_first="A", pairing_first="A", strategy_a=None,
                        strategy_b=None, locked_pairs=None, locked_singles=None):
    # 1. Vote
    if len(handicaps) != 12:
        raise ValueError("Exactly twelve golfers are required")
    if captains is None:
        modes = assign_voter_modes(list(handicaps.keys()))
        captains, votes = vote_for_captains(modes, handicaps)
    else:
        captains = list(captains)
    if len(captains) != 2 or len(set(captains)) != 2 or not set(captains) <= set(handicaps):
        raise ValueError("Select two distinct captains from the field")
    # TEMP: create agents for captains (not used yet)
    agent_a = Agent(captains[0])
    agent_b = Agent(captains[1])

    # 2. Draft
    if teams is None:
        teams, _ = snake_team_draft(captains, handicaps, first=draft_first,
            consistency=consistency, strategy_a=strategy_a, strategy_b=strategy_b)
    team_a, team_b = list(teams[0]), list(teams[1])
    if (len(team_a) != 6 or len(team_b) != 6 or set(team_a + team_b) != set(handicaps)
            or captains[0] not in team_a or captains[1] not in team_b):
        raise ValueError("Teams must partition the field and contain their respective captains")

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
    if locked_pairs is None:
        r1_matchups, r1_pts_a, r1_pts_b, r1_holes = solve_round_pairings(
            team_a, team_b, handicaps, match_type="scramble",
            initiative=pairing_first, score_diff=0, profile_a=profile_a,
            profile_b=profile_b, strategy=strategy_a or get_strategy(),
            strategy_b=strategy_b, decision_debug=decision_debug_r1,
            consistency=consistency)
    else:
        r1_matchups = list(locked_pairs)
        validate_team_matchups(team_a, team_b, r1_matchups, 2)
        r1_pts_a, r1_pts_b, r1_holes = play_locked_matchups(
            r1_matchups, handicaps, "scramble", consistency)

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
    if locked_singles is None:
        r3_results, r3_pts_a, r3_pts_b, r3_matchups, r3_holes = simulate_round3_singles_snake(
            team_a, team_b, handicaps, first_picker, consistency)
    else:
        r3_matchups = list(locked_singles)
        fixtures = [((a,), (b,)) for a, b in r3_matchups]
        validate_team_matchups(team_a, team_b, fixtures, 1)
        r3_pts_a, r3_pts_b, r3_holes = play_locked_matchups(
            fixtures, handicaps, "singles", consistency)
        r3_results = [(m["pair_a"][0], m["pair_b"][0],
                       *tournament_points_from_hole_scorecard(m["hole_scorecard"]))
                      for m in r3_holes]

    return assemble_tournament(captains, team_a, team_b,
        (r1_matchups, r1_pts_a, r1_pts_b, r1_holes),
        (r1_matchups, r2_pts_a, r2_pts_b, r2_holes),
        (r3_results, r3_pts_a, r3_pts_b, r3_matchups, r3_holes),
        first_picker, decision_debug_r1)


def assemble_tournament(captains, team_a, team_b, r1, r2, r3, first_picker, decision_debug_r1):
    """Combine completed rounds without replaying any previously scored holes."""
    r1_matchups, r1_pts_a, r1_pts_b, r1_holes = r1
    _, r2_pts_a, r2_pts_b, r2_holes = r2
    r3_results, r3_pts_a, r3_pts_b, r3_matchups, r3_holes = r3
    curr_a, curr_b = r1_pts_a+r2_pts_a, r1_pts_b+r2_pts_b
    leader = result_for_scores(curr_a,curr_b)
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

def finish_saved_singles(settings, teams, r1, r2, matches, first_picker, debug=None):
    """Score only singles and preserve the two locked team rounds."""
    ta,tb=teams
    fixtures=[((a,), (b,)) for a,b in matches]
    validate_team_matchups(ta,tb,fixtures,1)
    pa,pb,holes=play_locked_matchups(fixtures,settings["handicaps"],"singles",settings["consistency"])
    results=[(m["pair_a"][0],m["pair_b"][0],*tournament_points_from_hole_scorecard(m["hole_scorecard"])) for m in holes]
    return assemble_tournament(settings["captains"],ta,tb,r1,r2,(results,pa,pb,matches,holes),first_picker,debug or {})


def singles_comeback_analysis(team_a, team_b, h, c, score_a, score_b, current, target, trials=100, seed=2027):
    """Rank all fixed lineups by exact model win probability; sample current and best."""
    if target not in ("A","B") or trials<1:
        raise ValueError("Invalid comeback analysis")
    validate_team_matchups(team_a,team_b,[((a,),(b,)) for a,b in current],1)
    win_key=target.lower()+"_win"
    points_key=target.lower()+"_points"
    ranked=sorted(best_singles_lineups(list(team_a),list(team_b),h,c,score_a,score_b),
                  key=lambda row:(row[win_key],row[points_key]),reverse=True)
    def evaluate(pairs):
        fixtures=[((a,),(b,),"singles") for a,b in pairs]
        odds=outcome_odds(fixtures,h,c,score_a,score_b)
        dist=points_distribution(fixtures,h,c)
        rng=random.Random(seed)
        draws=rng.choices(range(len(dist)),weights=dist,k=trials)
        # Each draw is the sum of all 54 independent hole-point outcomes.
        wins=sum((2*score_a+x>108 if target=="A" else 2*score_a+x<108) for x in draws)
        ties=sum(2*score_a+x==108 for x in draws)
        return {"pairs":list(pairs),"odds":odds,"wins":wins,"ties":ties,"losses":trials-wins-ties}
    best=evaluate(ranked[0]["pairs"])
    return {"target":target,"trials":trials,"current":evaluate(current),"best":best,
            "count":len(ranked)}


RESULT_ROUNDS=(("r1","Scramble",3),("r2","Alternate shot",3),("r3","Singles",4))


def result_player_rankings(data):
    """Award each golfer their full shared match points, plus their singles points."""
    points={p:[0.0,0.0,0.0] for p in list(data["team_a"])+list(data["team_b"])}
    for round_idx,(key,_,card_idx) in enumerate(RESULT_ROUNDS):
        for match in data[key][card_idx]:
            pa,pb=tournament_points_from_hole_scorecard(match["hole_scorecard"])
            for p in match["pair_a"]:
                points[p][round_idx]+=pa
            for p in match["pair_b"]:
                points[p][round_idx]+=pb
    ranked=[]
    for team in (data["team_a"],data["team_b"]):
        players=sorted(team,key=lambda p:(-sum(points[p]),p.casefold()))
        rows=[]
        last_total=None
        rank=0
        for idx,p in enumerate(players,1):
            total=sum(points[p])
            if total!=last_total:
                rank=idx
            rows.append({"rank":rank,"player":p,"rounds":tuple(points[p]),"total":total})
            last_total=total
        ranked.append(rows)
    return ranked


def result_leaderboard_markup(data,handicaps):
    """Compact after-action scoreboard, split by team; includes the final rosters."""
    teams=result_player_rankings(data)
    cards=[]
    score_a,score_b=data["final"]
    for idx,rows in enumerate(teams):
        captain=data["captains"][idx]
        team_name=f"Team {captain}"
        status="TIED" if score_a==score_b else "WINNER" if data["final"][idx]>data["final"][1-idx] else "FINAL"
        body=[]
        for row in rows:
            p=row["player"]
            detail=f"{handicaps[p]:g} HCP"+(" · Captain" if p==captain else "")
            a,b,c=row["rounds"]
            leader=' class="leader"' if row["rank"]==1 else ""
            body.append(f'<tr{leader}><td>{row["rank"]}</td><td><strong>{escape(p)}</strong><small>{escape(detail)}</small></td>'
                        f'<td>{a:g}</td><td>{b:g}</td><td>{c:g}</td><td>{row["total"]:g}</td></tr>')
        color=" gold" if idx else ""
        cards.append(f'<section class="inv-leaderboard-card{color}"><div class="inv-leaderboard-team">'
                     f'<strong>{escape(team_name)}</strong><small>{status}</small></div>'
                     f'<table class="inv-leaderboard-table" aria-label="{escape(team_name)} player points leaderboard">'
                     '<thead><tr><th scope="col">#</th><th scope="col">Golfer</th><th scope="col" title="Scramble">SCR</th>'
                     '<th scope="col" title="Alternate shot">ALT</th><th scope="col" title="Singles">SGL</th><th scope="col">PTS</th></tr></thead>'
                     '<tbody>'+"".join(body)+'</tbody></table></section>')
    return ('<div class="inv-leaderboard"><h2>Player leaderboard</h2><div class="inv-leaderboard-grid">'
            +"".join(cards)+'</div><p>SCR = Scramble · ALT = Alternate shot · SGL = Singles. '
            'Both partners receive all of their shared match points in the first two rounds; player totals do not add up to the team score.</p></div>')


def result_match_scorecard_markup(match,name_a,name_b):
    """Display the saved gross strokes and actual per-hole points for a single matchup."""
    holes=match["hole_scorecard"]
    pa,pb=tournament_points_from_hole_scorecard(holes)
    title_a=" & ".join(match["pair_a"])
    title_b=" & ".join(match["pair_b"])
    body=[]
    for h in holes:
        a,b=points_from_winner(h["hole_winner"])
        cls_a=' class="hole-green"' if a==1 else ""
        cls_b=' class="hole-gold"' if b==1 else ""
        body.append(f'<tr><td>{h["hole"]:g}</td><td>{h["par"]:g}</td><td{cls_a}>{h["strokes_a"]:g}</td>'
                    f'<td{cls_b}>{h["strokes_b"]:g}</td><td>{a:g} – {b:g}</td></tr>')
    strokes_a=sum(h["strokes_a"] for h in holes)
    strokes_b=sum(h["strokes_b"] for h in holes)
    par_total=sum(h["par"] for h in holes)
    return (f'<div class="inv-card-match"><div><small>{escape(name_a)}</small><strong>{escape(title_a)}</strong><b>{pa:g} pts</b></div>'
            f'<div class="gold"><small>{escape(name_b)}</small><strong>{escape(title_b)}</strong><b>{pb:g} pts</b></div></div>'
            '<table class="inv-hole-table" aria-label="Hole-by-hole gross strokes and tournament points">'
            '<thead><tr><th scope="col">Hole</th><th scope="col">Par</th><th scope="col">Green strokes</th>'
            '<th scope="col">Gold strokes</th><th scope="col">Pts (L–R)</th></tr></thead><tbody>'
            +"".join(body)+f'</tbody><tfoot><tr><td>Total</td><td>{par_total:g}</td><td>{strokes_a:g}</td>'
            f'<td>{strokes_b:g}</td><td>{pa:g} – {pb:g}</td></tr></tfoot></table>')


def open_result_round_scorecard(data,key,label,card_idx,name_a,name_b,version):
    """Open a native dialog for the selected round; changing matchups never replays holes."""
    @st.dialog(f"{label} scorecards",width="large")
    def scorecard_dialog():
        round_data=data[key]
        cards=round_data[card_idx]
        st.html(f'<div class="inv-card-round-total"><div><small>{escape(name_a)}</small><strong>{round_data[1]:g}</strong></div>'
                f'<div class="gold"><small>{escape(name_b)}</small><strong>{round_data[2]:g}</strong></div></div>')
        debug=data.get("decision_debug",{}).get("r1",{}).get("first_match") if key=="r1" else None
        if debug:
            view=st.radio("View",["Scorecards","Captain reasoning"],horizontal=True,
                          label_visibility="collapsed",key=f"result_card_view_{version}_{key}")
            if view=="Captain reasoning":
                st.markdown("**Why the captains chose the opening matchup**")
                st.caption("The heuristic weighs combined expected points, match win probability and scoring variance across both team rounds.")
                st.markdown(f"**{name_a} · Opening options**")
                st.dataframe(format_debug_df(pd.DataFrame(debug["A_candidates_top3"])),hide_index=True,width="stretch")
                st.markdown(f"**{name_b} · Best responses**")
                st.dataframe(format_debug_df(pd.DataFrame(debug["B_best_response_top3"])),hide_index=True,width="stretch")
                return
        if key=="r2":
            st.caption("Partners and opponents are locked from the scramble.")
        if key=="r3":
            side_names={"A":name_a,"B":name_b,"TIE":"Tie"}
            st.caption(f"Leader after Round 2: {side_names.get(data['round2_leader'],data['round2_leader'])} · First pick: {side_names.get(data['round3_first_picker'],data['round3_first_picker'])}")
        # Numbered matchup buttons avoid a dropdown and keep all six singles choices visible.
        match_idx=st.radio("Choose a matchup",list(range(len(cards))),format_func=lambda idx:str(idx+1),
                           horizontal=True,key=f"result_card_match_{version}_{key}")
        st.html(result_match_scorecard_markup(cards[match_idx],name_a,name_b))
        st.caption("Lower gross strokes win 1 point. Ties earn ½ point per side; all nine holes count.")
    scorecard_dialog()


# ---------------------------
# STREAMLIT UI
# ---------------------------
# Scoped responsive header: no global overrides to Streamlit widgets.
# Keep the welcome reference off the player workspace to preserve mobile space.
player_workspace = (
    st.session_state.get("sim_entry") in ("players","captains","draft","pairings","singles_intro","singles")
    and st.session_state.get("invitational_active_tab", "Simulator") == "Simulator"
    and (not st.session_state.get("baseline_scenario") or st.session_state.get("sim_show_setup", False))
)

st.markdown("""
<style>
.block-container { max-width: 1150px; padding-top: 4.5rem; padding-bottom: 4rem; }
.inv-header { display:flex; flex-direction:column; align-items:center; justify-content:center; text-align:center; box-sizing:border-box; width:100%; background:#123C2C; color:#F7F3E9; border:1px solid #BDA46A; border-radius:10px; padding:.95rem .5rem; margin:0 auto .25rem; }
.inv-header .inv-title { display:block; width:100%; text-align:center; color:#F7F3E9; font-family:Georgia,serif; font-size:clamp(1.65rem,4.5vw,2.5rem); font-weight:600; line-height:1.1; letter-spacing:.025em; padding-left:.025em; margin:0; }
.inv-header .inv-wordmark { display:block; width:100%; text-align:center; color:#DEC58C; font-family:Georgia,serif; font-size:clamp(.9rem,3vw,1.25rem); letter-spacing:.15em; padding-left:.15em; line-height:1.2; margin:.25rem 0 .4rem; }
.inv-header .inv-location { width:100%; text-align:center; color:#F7F3E9; font-size:.72rem; letter-spacing:.08em; padding-left:.08em; margin:0; }
.inv-header .inv-tagline { width:100%; text-align:center; font-size:.83rem; margin:.4rem 0 0; }
.inv-section { background:#E6EBDD; border-left:4px solid #A98945; border-radius:5px; padding:.75rem 1rem; margin:.9rem 0 .5rem; }
.inv-section strong { display:block; font-size:1.1rem; color:#173D2C; }
.inv-section span { font-size:.9rem; color:#354C3D; }
[data-testid="stVerticalBlockBorderWrapper"] { border-color:#CBBE9F !important; }
[data-testid="stWidgetLabel"] p { font-weight:600; font-size:.92rem; }
[data-testid="stTextInput"] input, [data-testid="stNumberInput"] input { background:#FFFDF7; }
[data-baseweb="select"] > div { background:#FFFDF7; border-color:#B8AF98; }
[data-testid="stTextInput"] [data-baseweb="input"], [data-testid="stNumberInput"] [data-baseweb="input"] { border-color:#B8AF98; }
[data-testid="stTabs"] [role="tablist"] { display:flex; gap:.2rem; flex-wrap:nowrap; border-bottom:1px solid #CBBE9F; }
[data-testid="stTabs"] [role="tab"] { flex:1 1 0; min-width:0; justify-content:center; padding:.6rem .4rem; border-radius:6px 6px 0 0; font-weight:600; white-space:nowrap; }
[data-testid="stTabs"] [role="tab"][aria-selected="true"] { background:#123C2C; color:#FFFDF7; }
[data-testid="stTabs"] [role="tab"][aria-selected="true"] p { color:#FFFDF7; }
[data-testid="stMetric"] { background:#FFFDF7; border:1px solid #CBBE9F; border-radius:8px; padding:.8rem; }
[data-testid="stExpander"] details { background:#FFFDF7; border-color:#CBBE9F; }
.inv-teams { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:.75rem; margin:.5rem 0 1rem; }
.inv-team { background:#FFFDF7; border:1px solid #CBBE9F; border-radius:8px; overflow:hidden; }
.inv-team h4 { padding:.65rem .8rem; margin:0; background:#123C2C; color:#FFFDF7; font-size:1rem; }
.inv-team.gold h4 { background:#D5BB83; color:#21372C; }
.inv-team ul { list-style:none; padding:.4rem .8rem; margin:0; }
.inv-team li { padding:.25rem 0; border-bottom:1px solid #E9E2D2; overflow-wrap:anywhere; }
.inv-team li:last-child { border:0; }
@media(max-width:600px) {
 .block-container { padding:4.5rem .75rem 3rem; }
 .inv-header { padding:.65rem .35rem; }
 .inv-header .inv-tagline { display:none; }
 [data-testid="stTabs"] [role="tab"] { padding:.5rem .15rem; }
 [data-testid="stTabs"] [role="tab"] p { font-size:clamp(.68rem,3vw,.85rem); }
 .inv-team h4 { font-size:.85rem; }
 .inv-team li { font-size:.85rem; }
}
.inv-summary { text-align:center; background:#FFFDF7; border:1px solid #CBBE9F; border-radius:8px; padding:.55rem .55rem .45rem; }
.inv-summary .inv-meta { font-size:.76rem; margin:0 0 .4rem; }
.inv-summary .inv-key { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:.3rem; }
.inv-summary .inv-key div { background:#E6EBDD; border-radius:5px; padding:.3rem .1rem; }
.inv-summary .inv-key div:last-child { background:#E4D3A8; }
.inv-summary .inv-key strong { display:block; font-size:clamp(.95rem,3.9vw,1.35rem); line-height:1.25; margin:.2rem 0; }
.inv-summary .inv-key .inv-round-points { font-size:.85rem; font-weight:500; font-variant-numeric:tabular-nums; }
.inv-summary .inv-key span { display:block; font-size:.73rem; }
.inv-summary .inv-hole { font-size:.75rem; margin:.35rem 0 0; }
.inv-rules { max-width:1100px; margin:0 auto; text-align:center; }
.inv-rules table { width:100%; table-layout:fixed; border-collapse:collapse; font-size:clamp(.78rem, 1.5vw, 1rem); }
.inv-rules th, .inv-rules td { text-align:center; vertical-align:middle; padding:.65rem .35rem; border-bottom:1px solid rgba(128,128,128,.25); overflow-wrap:break-word; }
.inv-rules th { font-weight:600; background:#123C2C; color:#FFFDF7; }
.inv-rules tbody tr { background:#FFFDF7; }
.inv-rules tbody tr:last-child { background:#E9E2D2; }
.inv-points { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:.5rem; margin:1rem 0; }
.inv-points div { text-align:center; background:#E6EBDD; border:1px solid #CBBE9F; border-radius:8px; padding:.45rem .25rem; }
.inv-points div:last-child { background:#E4D3A8; }
.inv-points strong { display:block; font-size:clamp(1.15rem,2.6vw,1.7rem); }
.inv-points span { display:block; font-size:.85rem; }
.inv-draft { font-size:.9rem; margin:.5rem 0; }
@media(max-width:600px) {
 .inv-summary .inv-key span { font-size:.68rem; }
 .inv-rules th,.inv-rules td { padding:.5rem .2rem; }
 .inv-points { gap:.25rem; }
 .inv-points span { font-size:.75rem; }
 .inv-draft { font-size:.82rem; }
}
[class*="st-key-war_tile_"] { background:#E6EBDD; border-radius:9px; }
[class*="st-key-war_tile_Singles"] { background:#E4D3A8; }
[class*="st-key-player_tile_"] button {background:#FFFDF7!important;border:1px solid #D9CEB7!important;border-radius:10px!important;min-height:9.1rem;padding:.55rem .2rem;display:flex;align-items:center;justify-content:center;color:#123C2C!important;}
[class*="st-key-player_tile_"] button [data-testid="stMarkdownContainer"] {width:100%;text-align:center;}
[class*="st-key-player_tile_"] button p {text-align:center;font-size:.8rem;line-height:1.25;color:#354C3D;margin:0;overflow-wrap:anywhere;}
[class*="st-key-player_tile_"] button strong:first-child {display:inline-flex;align-items:center;justify-content:center;width:2.35rem;height:2.35rem;border-radius:50%;background:#123C2C;color:#DEC58C;font-family:Georgia,serif;font-size:1.1rem;line-height:1;margin:0 0 .3rem;}
[class*="st-key-player_tile_"] button strong:not(:first-child) {display:inline-block;font-size:1.6rem;color:#123C2C;line-height:1.1;margin:.25rem 0 .05rem;}
[class*="st-key-player_tile_"][class*="_edited"] button {background:#E6EBDD!important;border-color:#A98945!important;}
[class*="st-key-player_tile_"] button:hover,[class*="st-key-player_tile_"] button:focus-visible {border-color:#A98945!important;outline:1px solid #A98945;}
.st-key-player_editor [data-baseweb="slider"] [role="slider"] {width:24px;height:24px;}
.st-key-player_editor [data-baseweb="slider"] {padding:1rem .4rem;}
@media(max-width:600px) {
 [data-testid="stHorizontalBlock"]:has([class*="st-key-player_tile_"]) {flex-wrap:nowrap!important;gap:.4rem!important;}
 [data-testid="stHorizontalBlock"]:has([class*="st-key-player_tile_"]) > [data-testid="stColumn"] {flex:1 1 0!important;min-width:0!important;width:0!important;}
 [class*="st-key-player_tile_"] button {padding:.5rem .15rem;min-height:9.1rem;}
 [class*="st-key-player_tile_"] button p {font-size:.75rem;}
}
.inv-rules-heading {font-size:.76rem;letter-spacing:.09em;color:#123C2C;font-weight:700;margin:.35rem 0 .45rem;text-align:left;}
.inv-start-title {text-align:center;margin:.1rem 0 .65rem;}
.inv-start-title strong {font-family:Georgia,serif;display:block;font-size:clamp(1.85rem,5.7vw,2.2rem);line-height:1.15;color:#123C2C;}
.inv-start-title span {display:block;font-size:.85rem;color:#354C3D;margin-top:.15rem;}
[class*="st-key-entry_tile_"] button {background:#E6EBDD!important;border:1px solid #B8C4B3!important;border-radius:10px!important;color:#123C2C!important;min-height:10rem;padding:.9rem .7rem;justify-content:flex-start;align-items:stretch;white-space:normal;}
[class*="st-key-entry_tile_"] button [data-testid="stMarkdownContainer"] {width:100%;text-align:left;}
[class*="st-key-entry_tile_"] button p {text-align:left;font-size:.85rem;line-height:1.4;white-space:pre-line;color:#354C3D;margin:0;}
[class*="st-key-entry_tile_"] button strong {display:block;font-size:1.05rem;line-height:1.25;color:#123C2C;margin-bottom:.45rem;}
[class*="st-key-entry_tile_"] button strong:last-child {font-size:.84rem;margin:.8rem 0 0;padding:.45rem .25rem;text-align:center;background:#FFFDF7;border-radius:6px;border:1px solid #CBBE9F;}
[class*="st-key-entry_tile_"][class*="_selected"] button {background:#123C2C!important;border-color:#BDA46A!important;color:#FFFDF7!important;}
[class*="st-key-entry_tile_"][class*="_selected"] button p,[class*="st-key-entry_tile_"][class*="_selected"] button strong {color:#FFFDF7;}
[class*="st-key-entry_tile_"][class*="_selected"] button strong:last-child {background:#DEC58C;color:#123C2C;border-color:#DEC58C;}
[class*="st-key-entry_tile_"] button:focus-visible {outline:2px solid #A98945;outline-offset:2px;}
@media(max-width:600px) {
 [data-testid="stHorizontalBlock"]:has([class*="st-key-entry_tile_"]) {flex-wrap:nowrap!important;gap:.5rem!important;}
 [data-testid="stHorizontalBlock"]:has([class*="st-key-entry_tile_"]) > [data-testid="stColumn"] {flex:1 1 0!important;min-width:0!important;width:0!important;}
 [class*="st-key-entry_tile_"] button {min-height:10.5rem;padding:.7rem .55rem;}
 [class*="st-key-entry_tile_"] button p {font-size:.8rem;}
}
.inv-header.inv-masthead {background:transparent;border:0;border-radius:0;padding:.45rem .5rem .7rem;margin:0 auto .15rem;color:#123C2C;}
.inv-masthead .inv-title {color:#123C2C;}
.inv-masthead .inv-wordmark {color:#80642F;}
.inv-masthead .inv-location {color:#354C3D;}
.inv-masthead .inv-tagline {color:#354C3D;}
.inv-masthead .inv-rules-heading {width:100%;text-align:center;border-top:1px solid #CBBE9F;margin:.8rem 0 0;padding:.55rem 0 0;letter-spacing:.11em;color:#6D644F;font-size:.72rem;}
/* Home scorecard: rich clubhouse green, warm gold and more breathing room. */
.inv-summary {box-sizing:border-box;background:#123C2C;border:1px solid #BDA46A;border-radius:10px;padding:1.05rem .75rem 1rem;color:#F7F3E9;margin:0 0 .3rem;}
.inv-summary .inv-meta {font-size:.83rem;line-height:1.4;color:#F7F3E9;margin:0 0 .7rem;}
.inv-summary .inv-key {gap:0;}
.inv-summary .inv-key div,.inv-summary .inv-key div:last-child {background:transparent;border-radius:0;padding:.65rem .15rem;}
.inv-summary .inv-key div + div {border-left:1px solid #557565;}
.inv-summary .inv-key span {font-size:.72rem;color:#DCE8DC;}
.inv-summary .inv-key strong {font-size:clamp(.94rem,3.7vw,1.25rem);color:#FFFDF7;margin:.35rem 0;}
.inv-summary .inv-key .inv-round-points {color:#DEC58C;font-size:.95rem;font-weight:600;}
.inv-summary .inv-hole {color:#DCE8DC;font-size:.8rem;line-height:1.35;margin:.55rem 0 0;}
.inv-summary .inv-hole strong {color:#FFFDF7;}
.inv-summary .inv-total {border-top:1px solid #557565;padding:.65rem 0 0;margin:.65rem 0 0;font-size:1rem;}
.inv-summary .inv-total strong {color:#DEC58C;}
.inv-start-title {margin:0 0 .65rem;padding-top:.85rem;}
@media(max-width:600px) {
 .inv-header.inv-masthead {padding:.35rem .25rem .35rem;}
 .inv-masthead .inv-rules-heading {margin:.6rem 0 0;padding:.45rem 0 0;}
 .inv-summary {padding:1rem .65rem .95rem;}
 .inv-summary .inv-key strong {font-size:clamp(.9rem,3.7vw,1.15rem);}
 .inv-start-title {padding-top:1rem;}
}
.inv-summary .inv-rules-heading {text-align:center;color:#DEC58C;font-size:.79rem;letter-spacing:.1em;font-weight:700;margin:.05rem 0 .75rem;padding:.2rem 0 .65rem;border-bottom:1px solid #557565;}
/* Compact roster workspace: preserve toolbar clearance and touch targets. */
.inv-player-heading {display:flex;flex-direction:column;gap:.25rem;box-sizing:border-box;padding:.5rem .7rem;margin:0;}
.inv-player-heading strong {font-size:1rem;line-height:1.3;}
.inv-player-heading span {display:block;font-size:.78rem;line-height:1.3;}
.st-key-player_roster [data-testid="stElementContainer"]:has(.inv-player-heading) {padding-bottom:.65rem;}
.st-key-player_roster, .st-key-player_roster [data-testid="stVerticalBlock"] {gap:.6rem;}
.st-key-player_roster [data-testid="stElementContainer"]:has(.st-key-players_continue), .st-key-players_continue {margin-top:.2rem;}
.st-key-player_roster [data-testid="stButton"] button {min-height:2.5rem;}
@media(max-width:600px) {
 .block-container:has(.st-key-player_roster) {padding-top:3.9rem;}
 .st-key-player_roster [class*="st-key-player_tile_"] button {min-height:8rem;padding:.35rem .15rem;}
 .st-key-player_roster [class*="st-key-player_tile_"] button strong:first-child {width:2rem;height:2rem;font-size:1rem;margin-bottom:.15rem;}
 .st-key-player_roster [class*="st-key-player_tile_"] button strong:not(:first-child) {font-size:1.45rem;margin:.15rem 0 0;}
 .st-key-player_roster [class*="st-key-player_tile_"] button p {line-height:1.16;}
}
.inv-captain-card {text-align:center;background:#123C2C;color:#FFFDF7;border:1px solid #BDA46A;border-radius:10px;padding:.8rem .35rem;}
.inv-captain-card.gold {background:#D5BB83;color:#21372C;}
.inv-captain-card span,.inv-captain-card small {display:block;font-size:.75rem;}
.inv-captain-card strong {display:block;font:600 1.6rem Georgia,serif;margin:.3rem 0;}
/* Native clickable captain cards; no dropdown, keyboard or page transition. */
[class*="st-key-captain_edit_card_"] button {display:flex!important;align-items:center!important;justify-content:center!important;min-height:8.2rem!important;height:auto!important;padding:.65rem .25rem!important;border:1px solid #BDA46A!important;border-radius:10px!important;box-shadow:none!important;}
[class*="st-key-captain_edit_card_"] button [data-testid="stMarkdownContainer"] {width:100%;text-align:center;}
[class*="st-key-captain_edit_card_"] button p {margin:0!important;text-align:center;font-size:.76rem;line-height:1.35;overflow-wrap:anywhere;}
[class*="st-key-captain_edit_card_"] button strong {display:inline-block;font:600 clamp(1.15rem,5vw,1.6rem)/1.15 Georgia,serif;margin:.3rem 0;}
[class*="st-key-captain_edit_card_"][class*="_green"] button {background:#123C2C!important;color:#FFFDF7!important;}
[class*="st-key-captain_edit_card_"][class*="_green"] button p,[class*="st-key-captain_edit_card_"][class*="_green"] button strong {color:#FFFDF7!important;}
[class*="st-key-captain_edit_card_"][class*="_gold"] button {background:#D5BB83!important;color:#21372C!important;}
[class*="st-key-captain_edit_card_"][class*="_gold"] button p,[class*="st-key-captain_edit_card_"][class*="_gold"] button strong {color:#21372C!important;}
[class*="st-key-captain_edit_card_"][class*="_active"] button {box-shadow:inset 0 0 0 3px #FFFDF7,0 0 0 2px #80642F!important;}
[class*="st-key-captain_edit_card_"] button:focus-visible {outline:2px solid #80642F!important;outline-offset:2px;}
.inv-captain-replace-heading {background:#E6EBDD;border-left:3px solid #BDA46A;border-radius:5px;padding:.55rem .65rem;font-size:.85rem;color:#123C2C;}
.st-key-captain_workspace .inv-section {margin:0 0 .4rem;}
@media(max-width:600px) {
 .block-container:has(.st-key-captain_workspace) {padding-top:4rem;}
 .st-key-captain_workspace [data-testid="stHorizontalBlock"] {flex-wrap:nowrap!important;gap:.5rem!important;}
 .st-key-captain_workspace [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {flex:1 1 0!important;min-width:0!important;width:0!important;}
 .st-key-captain_workspace [data-testid="stHorizontalBlock"] button {min-height:5.5rem;}
}
[class*="st-key-captain_tile_"] button {background:#FFFDF7!important;border:1px solid #D9CEB7!important;border-radius:10px!important;min-height:5.8rem;padding:.4rem .15rem;justify-content:center;color:#123C2C!important;}
[class*="st-key-captain_tile_"] button [data-testid="stMarkdownContainer"] {width:100%;}
[class*="st-key-captain_tile_"] button p {text-align:center;font-size:.8rem;line-height:1.25;color:#354C3D;margin:0;overflow-wrap:anywhere;}
[class*="st-key-captain_tile_"] button strong:first-child {display:inline-flex;align-items:center;justify-content:center;width:1.9rem;height:1.9rem;border-radius:50%;background:#123C2C;color:#DEC58C;font-family:Georgia,serif;font-size:1rem;margin-bottom:.15rem;}
[class*="st-key-captain_tile_"][class*="_green"] button {background:#123C2C!important;border-color:#BDA46A!important;}
[class*="st-key-captain_tile_"][class*="_green"] button p {color:#FFFDF7;}
[class*="st-key-captain_tile_"][class*="_green"] button strong:first-child {background:#DEC58C;color:#123C2C;}
[class*="st-key-captain_tile_"][class*="_gold"] button {background:#D5BB83!important;border-color:#A98945!important;}
[class*="st-key-captain_tile_"][class*="_gold"] button p {color:#21372C;}
@media(max-width:600px) {
 .st-key-captain_workspace:has([class*="st-key-captain_tile_"]) [data-testid="stVerticalBlock"] {gap:.45rem;}
 .st-key-captain_workspace:has([class*="st-key-captain_tile_"]) .inv-section {padding:.45rem .7rem;margin:0;}
 .st-key-captain_workspace [class*="st-key-captain_tile_"] button {min-height:5.8rem;padding:.3rem .15rem;}
}
.inv-matchup {background:#FFFDF7;border:1px solid #D9CEB7;border-radius:9px;padding:.45rem .6rem;text-align:center;margin:.15rem 0;}
.inv-matchup small {display:block;color:#6D644F;font-size:.73rem;}
.inv-matchup > div {display:grid;grid-template-columns:1fr auto 1fr;gap:.4rem;align-items:center;margin:.3rem 0;}
.inv-matchup > div strong {color:#123C2C;font-size:.9rem;overflow-wrap:anywhere;}
.inv-matchup > div span {color:#80642F;font-size:.7rem;}
.inv-live-score {display:grid;grid-template-columns:1fr 1fr;gap:.5rem;}
.inv-live-score > div {background:#123C2C;color:#FFFDF7;text-align:center;border-radius:9px;padding:.65rem .25rem;}
.inv-live-score > div:last-child {background:#D5BB83;color:#123C2C;}
.inv-live-score strong {display:block;font:600 2rem Georgia,serif;}
.inv-live-score small {display:block;font-size:.8rem;}
.inv-team-matchup {padding:.4rem .45rem;}
.inv-team-matchup > div {grid-template-columns:minmax(0,1fr) auto minmax(0,1fr);gap:.3rem;}
.inv-pair-side {border-radius:6px;padding:.5rem .25rem;align-self:stretch;display:flex;flex-direction:column;justify-content:center;gap:.18rem;}
.inv-pair-side.green {background:#123C2C;color:#FFFDF7;}
.inv-pair-side.gold {background:#E4D3A8;color:#123C2C;}
.inv-team-matchup .inv-pair-side.green strong,.inv-team-matchup .inv-pair-side.green small {color:#FFFDF7;}
.inv-team-matchup .inv-pair-side.gold strong,.inv-team-matchup .inv-pair-side.gold small {color:#123C2C;}
.inv-team-matchup .inv-pair-side small {font-size:.69rem;line-height:1.25;}
.inv-team-matchup .inv-pair-side strong {font-size:.9rem;line-height:1.3;}
.inv-singles-slot .inv-pair-side.pending {background:#EEE9DE;border:1px dashed #CBBE9F;color:#6D644F;}
.inv-singles-slot .inv-pair-side.pending strong {color:#6D644F;}
[class*="st-key-singles_choice_"] button {min-height:3rem!important;padding:.35rem .2rem;background:#FFFDF7!important;border:1px solid #D9CEB7!important;}
[class*="st-key-singles_choice_"] button p {font-size:.8rem;text-align:center;line-height:1.25;}
[class*="st-key-singles_choice_"][class*="_green"] button {background:#123C2C!important;color:#FFFDF7!important;}
[class*="st-key-singles_choice_"][class*="_green"] button p {color:#FFFDF7!important;}
[class*="st-key-singles_choice_"][class*="_gold"] button {background:#D5BB83!important;color:#123C2C!important;}
@media(max-width:600px) {
 .st-key-singles_picker [data-testid="stHorizontalBlock"] {flex-wrap:nowrap!important;gap:.4rem!important;}
 .st-key-singles_picker [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {flex:1 1 0!important;min-width:0!important;width:0!important;}
}
/* The election entry is the first tournament decision, not a form to confirm. */
.inv-election-entry {background:#123C2C;color:#FFFDF7;border:1px solid #BDA46A;border-radius:12px;padding:1.35rem 1rem 1.05rem;margin:0 0 .35rem;}
.inv-election-entry h2 {font:600 clamp(1.65rem,6.5vw,2.25rem)/1.12 Georgia,serif;color:#FFFDF7!important;margin:0 0 .6rem;padding:0;}
.inv-election-entry p {color:#F1F2E9;font-size:1rem;line-height:1.5;margin:0;padding:0;}
.inv-election-entry small {display:block;border-top:1px solid #557565;margin:.95rem 0 0;padding:.7rem 0 0;color:#E4D3A8;font-size:.78rem;line-height:1.35;}
/* Decision screens: a page heading and direct instruction, not a notification banner. */
.inv-decision-heading {margin:.3rem 0 .8rem;padding:.25rem 0 .85rem;border-bottom:1px solid #CBBE9F;color:#123C2C;}
.inv-decision-heading h2 {font:600 clamp(1.65rem,6.5vw,2.25rem)/1.14 Georgia,serif;color:#123C2C!important;margin:0 0 .6rem;padding:0;}
.inv-decision-heading p {color:#354C3D;font-size:1rem;line-height:1.5;margin:0;padding:0;}
.st-key-election_entry_options [class*="st-key-election_method_"] button {display:flex!important;align-items:center!important;justify-content:flex-start!important;background:#FFFDF7!important;color:#123C2C!important;border:1px solid #BDA46A!important;border-radius:11px!important;min-height:8rem;height:auto!important;width:100%;padding:1rem .95rem!important;text-align:left!important;}
.st-key-election_entry_options [class*="st-key-election_method_"] button [data-testid="stMarkdownContainer"] {width:100%;text-align:left;}
.st-key-election_entry_options [class*="st-key-election_method_"] button p {color:#354C3D!important;margin:0!important;text-align:left;font-size:.92rem;line-height:1.45;overflow-wrap:anywhere;}
.st-key-election_entry_options [class*="st-key-election_method_"] button strong:first-of-type {display:inline-block;color:#123C2C!important;font:600 1.35rem/1.2 Georgia,serif;margin:0 0 .4rem;}
.st-key-election_entry_options [class*="st-key-election_method_"] button strong:last-of-type {display:block;box-sizing:border-box;width:100%;margin:.85rem 0 0;padding:.65rem .45rem;border-radius:7px;font:600 .95rem/1.3 sans-serif;text-align:center;}
.st-key-election_entry_options .st-key-election_method_simulate button strong:last-of-type {background:#123C2C;color:#FFFDF7!important;border:1px solid #123C2C;}
.st-key-election_entry_options .st-key-election_method_manual button strong:last-of-type {background:#F7F3E9;color:#123C2C!important;border:1px solid #BDA46A;}
.st-key-election_entry_options [class*="st-key-election_method_"] button:hover {border-color:#80642F!important;box-shadow:0 1px 4px #123C2C14;}
.st-key-election_entry_options [class*="st-key-election_method_"] button:focus-visible {outline:2px solid #80642F!important;outline-offset:2px;}
[class*="st-key-draft_tile_"] button {background:#E6EBDD!important;color:#123C2C!important;border:1px solid #B8C4B3!important;border-radius:9px;min-height:5.2rem;padding:.5rem .25rem;width:100%;}
[class*="st-key-draft_tile_"] button p {color:#123C2C;font-size:.85rem;line-height:1.35;}
[class*="st-key-draft_tile_"][class*="_selected"] button {background:#123C2C!important;border-color:#BDA46A!important;color:#FFFDF7!important;}
[class*="st-key-draft_tile_"][class*="_selected"] button p {color:#FFFDF7;}
/* Draft order: the team tiles are the action, not a separate captain-selection screen. */
[class*="st-key-draft_tile_first_"] button {display:flex!important;align-items:center!important;justify-content:center!important;min-height:8.8rem!important;height:auto!important;padding:.75rem .3rem!important;border-radius:10px!important;box-shadow:none!important;}
[class*="st-key-draft_tile_first_"] button [data-testid="stMarkdownContainer"] {width:100%;text-align:center;}
[class*="st-key-draft_tile_first_"] button p {margin:0!important;font-size:.77rem;line-height:1.4;text-align:center;overflow-wrap:anywhere;}
[class*="st-key-draft_tile_first_"] button strong:first-of-type {display:inline-block;font:600 clamp(1.05rem,4.4vw,1.55rem)/1.15 Georgia,serif;margin:.15rem 0 .35rem;}
[class*="st-key-draft_tile_first_"] button strong:last-of-type {display:block;width:100%;box-sizing:border-box;font:600 .83rem/1.3 sans-serif;margin:.55rem 0 0;padding:.48rem .2rem;border-radius:6px;}
[class*="st-key-draft_tile_first_"][class*="_green"] button {background:#123C2C!important;color:#FFFDF7!important;border-color:#BDA46A!important;}
[class*="st-key-draft_tile_first_"][class*="_green"] button p,[class*="st-key-draft_tile_first_"][class*="_green"] button strong:first-of-type {color:#FFFDF7!important;}
[class*="st-key-draft_tile_first_"][class*="_green"] button strong:last-of-type {background:#DEC58C;color:#123C2C!important;}
[class*="st-key-draft_tile_first_"][class*="_gold"] button {background:#D5BB83!important;color:#123C2C!important;border-color:#BDA46A!important;}
[class*="st-key-draft_tile_first_"][class*="_gold"] button p,[class*="st-key-draft_tile_first_"][class*="_gold"] button strong:first-of-type {color:#123C2C!important;}
[class*="st-key-draft_tile_first_"][class*="_gold"] button strong:last-of-type {background:#123C2C;color:#FFFDF7!important;}
[class*="st-key-draft_tile_first_"] button:focus-visible {outline:2px solid #80642F!important;outline-offset:2px;}
.st-key-draft_coin_action button {background:#FFFDF7!important;color:#123C2C!important;border:1px solid #BDA46A!important;border-radius:9px!important;min-height:2.8rem;}
.st-key-draft_coin_action button p {color:#123C2C;font-weight:600;}
/* A solid, reeded gold commemorative coin; team colors stay in the legend. */
.inv-coin-toss {box-sizing:border-box;text-align:center;background:#FFFDF7;border:1px solid #BDA46A;border-radius:10px;padding:.65rem .55rem .75rem;color:#123C2C;}
.inv-coin-legend {display:grid;grid-template-columns:1fr 1fr;gap:.4rem;font-size:.7rem;line-height:1.3;}
.inv-coin-legend > div {min-width:0;overflow-wrap:anywhere;padding:.2rem;}
.inv-coin-legend strong {display:block;font-size:.77rem;color:#123C2C;}
.inv-coin-dot {display:inline-block;width:.6rem;height:.6rem;border:1px solid #BDA46A;border-radius:50%;margin-right:.25rem;background:#123C2C;}
.inv-coin-dot.gold {background:#D5BB83;}
.inv-coin-stage {position:relative;display:grid;place-items:center;height:9.4rem;overflow:hidden;}
.inv-coin-shadow {position:absolute;bottom:.45rem;width:4.3rem;height:.5rem;border-radius:50%;background:#57390850;filter:blur(3px);animation:inv-coin-shadow 1.85s ease-in-out both;}
.inv-coin-lift {width:5.9rem;height:5.9rem;perspective:560px;animation:inv-coin-lift 1.85s ease-in-out both;}
.inv-coin-spin {position:relative;width:100%;height:100%;transform-style:preserve-3d;-webkit-transform-style:preserve-3d;animation:inv-coin-spin 1.85s cubic-bezier(.25,.5,.35,1) both;}
/* 64 physical edge facets make the coin visibly thick even between face-on views. */
.inv-coin-edge {position:absolute;top:50%;left:50%;width:.31rem;height:.46rem;margin-left:-.155rem;margin-top:-.23rem;transform:rotateZ(var(--facet-angle)) translateY(-2.94rem) rotateX(90deg);background:linear-gradient(0deg,#754308 0%,#C18A27 12%,#F5D16C 38%,#AE7418 82%,#6C4009 100%);border-left:1px solid #71430B;box-sizing:border-box;backface-visibility:hidden;-webkit-backface-visibility:hidden;}
.inv-coin-face {position:absolute;inset:0;box-sizing:border-box;display:flex;flex-direction:column;justify-content:center;align-items:center;gap:.16rem;border-radius:50%;overflow:hidden;border:.16rem solid #DDAA43;color:#875817;
 background:radial-gradient(ellipse at 27% 17%,#FFF8CF 0%,#FFE894A6 17%,transparent 44%),conic-gradient(from 25deg,#B77D18,#EEC35D 14%,#FFF4BE 23%,#C58B24 35%,#F4D47C 51%,#9C6311 65%,#E8B946 80%,#FFF1AF 93%,#B77D18);
 box-shadow:inset 0 0 0 1px #FFF3AF,inset 0 0 0 .25rem #A96E1860,inset 0 .2rem .4rem #FFEFAB,inset 0 -.3rem .6rem #79490882;
 backface-visibility:hidden;-webkit-backface-visibility:hidden;}
.inv-coin-face::before {content:"";position:absolute;inset:.38rem;border:2px dotted #A26D1C;border-radius:50%;box-shadow:0 0 0 1px #FCE3A0,inset 0 0 0 1px #E4BD64;pointer-events:none;}
.inv-coin-face::after {content:"";position:absolute;inset:0;border-radius:50%;background:linear-gradient(115deg,transparent 22%,#FFFDE88A 42%,#FFF7D344 49%,transparent 64%);background-size:230% 100%;animation:inv-coin-glint 1.85s ease-out both;pointer-events:none;}
.inv-coin-face.heads {transform:translateZ(.23rem);}
.inv-coin-face.tails {transform:rotateX(180deg) translateZ(.23rem);}
.inv-coin-face strong,.inv-coin-face small {position:relative;z-index:1;text-shadow:0 1px 0 #FFF1AA,0 -1px 0 #805011;}
.inv-coin-face strong {font:600 2.05rem/1 Georgia,serif;letter-spacing:.025em;color:#A16C1B;}
.inv-coin-face.tails strong {font-size:1.4rem;}
.inv-coin-face small {font:700 .59rem/1.1 sans-serif;letter-spacing:.12em;color:#885411;}
.inv-coin-result {font:600 1rem/1.3 Georgia,serif;overflow-wrap:anywhere;animation:inv-coin-reveal .25s ease 1.85s both;}
.inv-coin-result small {display:block;font:600 .68rem/1.4 sans-serif;letter-spacing:.05em;color:#80642F;margin-bottom:.2rem;}
.inv-coin-result strong {display:block;color:#123C2C;}
@keyframes inv-coin-lift {0%,100%{transform:translateY(.55rem);}36%{transform:translateY(-1.25rem);}70%{transform:translateY(-.5rem);}86%{transform:translateY(.7rem);}93%{transform:translateY(.3rem);}}
@keyframes inv-coin-shadow {0%,100%{transform:scale(1);opacity:.75;}36%{transform:scale(.62);opacity:.3;}70%{transform:scale(.8);opacity:.5;}}
@keyframes inv-coin-spin {from{transform:rotateX(0deg) rotateY(-12deg) rotateZ(-12deg);}to{transform:rotateX(var(--coin-stop)) rotateY(15deg) rotateZ(-5deg);}}
@keyframes inv-coin-glint {0%{background-position:100% 50%;opacity:.5;}55%{opacity:.9;}100%{background-position:0 50%;opacity:.6;}}
@keyframes inv-coin-reveal {from{opacity:0;visibility:hidden;transform:translateY(3px);}to{opacity:1;visibility:visible;transform:translateY(0);}}
@media(prefers-reduced-motion:reduce) {
 .inv-coin-lift,.inv-coin-shadow,.inv-coin-result,.inv-coin-face::after {animation:none!important;}
 .inv-coin-spin {animation:none!important;transform:rotateX(var(--coin-stop)) rotateY(15deg) rotateZ(-5deg);}
}
.inv-first-pick {display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:.25rem .7rem;background:#123C2C;color:#FFFDF7;padding:.65rem .75rem;border:1px solid #BDA46A;border-radius:9px;}
.inv-first-pick.gold {background:#D5BB83;color:#123C2C;}
.inv-first-pick small {font-size:.72rem;font-weight:600;letter-spacing:.045em;}
.inv-first-pick strong {font:600 1.15rem Georgia,serif;overflow-wrap:anywhere;min-width:0;}
.inv-draft-order-summary {background:#FFFDF7;border:1px solid #CBBE9F;border-radius:10px;padding:.65rem .55rem;text-align:center;color:#123C2C;}
.inv-draft-order-summary > strong {display:block;font-size:.8rem;font-weight:700;margin:0 0 .55rem;}
.inv-draft-order-teams {display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:.5rem;}
.inv-draft-order-team {min-width:0;background:#123C2C;color:#FFFDF7;border:1px solid #BDA46A;border-radius:7px;padding:.75rem .25rem;font-size:.72rem;line-height:1.25;text-align:center;}
.inv-draft-order-team.gold {background:#D5BB83;color:#123C2C;}
.inv-draft-order-team strong {display:block;font:600 clamp(1rem,4vw,1.4rem)/1.15 Georgia,serif;overflow-wrap:anywhere;margin:.28rem 0;}
.inv-draft-order-team small {display:block;font-size:.7rem;}
.inv-draft-order-summary > small {display:block;text-align:center;margin:.65rem 0 .05rem;color:#354C3D;font-size:.73rem;line-height:1.3;}
.st-key-draft_method_options [class*="st-key-draft_tile_"] button {background:#FFFDF7!important;color:#123C2C!important;border:1px solid #BDA46A!important;border-radius:9px!important;text-align:left;min-height:6rem;justify-content:flex-start;padding:.7rem .8rem;}
.st-key-draft_method_options [class*="st-key-draft_tile_"] button [data-testid="stMarkdownContainer"] {width:100%;text-align:left;}
.st-key-draft_method_options [class*="st-key-draft_tile_"] button p {font-size:.83rem;line-height:1.35;text-align:left;color:#354C3D;margin:0;}
.st-key-draft_method_options [class*="st-key-draft_tile_"] button strong:first-of-type {display:inline-block;font-size:1.04rem;color:#123C2C;margin:0 0 .25rem;}
.st-key-draft_method_options [class*="st-key-draft_tile_"] button strong:last-of-type {display:inline-block;color:#123C2C;font-size:.8rem;margin:.45rem 0 0;}
/* Simulated draft setup: a status masthead, followed by unmistakable action rows. */
.inv-draft-setup-header {background:#123C2C;color:#FFFDF7;border:1px solid #BDA46A;border-radius:10px;padding:1rem .85rem 1.05rem;}
.inv-draft-setup-header h2 {font:600 clamp(1.5rem,5.5vw,2rem)/1.15 Georgia,serif;color:#FFFDF7!important;margin:0 0 .4rem;padding:0;}
.inv-draft-setup-header p {font-size:.84rem;line-height:1.4;color:#DCE8DC;margin:0;padding:0;}
.inv-draft-setup-header .inv-draft-setup-first {display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:.25rem .6rem;border-top:1px solid #557565;margin:.8rem 0 0;padding:.65rem 0 0;}
.inv-draft-setup-first span {font-size:.76rem;color:#DEC58C;font-weight:600;}
.inv-draft-setup-first strong {font:600 1.15rem/1.25 Georgia,serif;color:#FFFDF7;min-width:0;overflow-wrap:anywhere;}
.inv-draft-view-head {margin:.65rem 0 0;color:#123C2C;}
.inv-draft-view-head strong {display:block;font:600 1.25rem/1.2 Georgia,serif;margin:0 0 .22rem;}
.inv-draft-view-head span {display:block;color:#53695B;font-size:.79rem;line-height:1.35;}
.st-key-draft_view_options [class*="st-key-draft_tile_"] button {background:#FFFDF7!important;color:#123C2C!important;border:1px solid #BDA46A!important;border-radius:10px!important;text-align:left;min-height:6.5rem;justify-content:flex-start;padding:.8rem .85rem;}
.st-key-draft_view_options [class*="st-key-draft_tile_"] button [data-testid="stMarkdownContainer"] {width:100%;text-align:left;}
.st-key-draft_view_options [class*="st-key-draft_tile_"] button p {margin:0;text-align:left;color:#354C3D;line-height:1.35;font-size:.84rem;overflow-wrap:anywhere;}
.st-key-draft_view_options [class*="st-key-draft_tile_"] button strong:first-of-type {display:inline-block;color:#123C2C;font:600 1.15rem/1.2 Georgia,serif;margin:0 0 .28rem;}
.st-key-draft_view_options [class*="st-key-draft_tile_"] button strong:last-of-type {display:block;text-align:center;box-sizing:border-box;width:100%;margin:.65rem 0 0;padding:.48rem .35rem;border-radius:6px;font:600 .85rem/1.25 sans-serif;}
.st-key-draft_view_options [class*="st-key-draft_tile_watch_"] button strong:last-of-type {background:#123C2C;color:#FFFDF7;border:1px solid #123C2C;}
.st-key-draft_view_options [class*="st-key-draft_tile_quick_"] button {border-color:#CBBE9F!important;}
.st-key-draft_view_options [class*="st-key-draft_tile_quick_"] button strong:last-of-type {background:#F7F3E9;color:#123C2C;border:1px solid #BDA46A;}
.st-key-draft_view_options [class*="st-key-draft_tile_"] button:focus-visible {outline:2px solid #80642F!important;outline-offset:2px;}
.inv-draft-reveal {text-align:center;background:#123C2C;color:#FFFDF7;border:1px solid #BDA46A;border-radius:10px;padding:1rem .5rem;}
.inv-draft-reveal small,.inv-draft-reveal span {display:block;color:#DEC58C;font-size:.8rem;}
.inv-draft-reveal strong {display:block;font:600 2rem Georgia,serif;margin:.4rem 0;}
@media(max-width:600px) {
 .block-container:has(.st-key-draft_workspace) {padding-top:4rem;}
 .st-key-draft_workspace [data-testid="stHorizontalBlock"]:has([class*="st-key-draft_tile_"]), .st-key-draft_workspace [data-testid="stHorizontalBlock"]:has(.inv-captain-card) {flex-wrap:nowrap!important;gap:.5rem!important;}
 .st-key-draft_workspace [data-testid="stHorizontalBlock"]:has([class*="st-key-draft_tile_"]) > [data-testid="stColumn"], .st-key-draft_workspace [data-testid="stHorizontalBlock"]:has(.inv-captain-card) > [data-testid="stColumn"] {flex:1 1 0!important;min-width:0!important;width:0!important;}
}
.inv-draft-reveal.gold {background:#D5BB83;color:#123C2C;}
.inv-draft-reveal.gold small,.inv-draft-reveal.gold span {color:#21372C;}
.inv-draft-reveal {position:relative;isolation:isolate;border:0;padding:1rem .65rem .85rem;}
.inv-draft-reveal-content {position:relative;z-index:1;}
.inv-draft-outline {position:absolute;inset:0;width:100%;height:100%;pointer-events:none;overflow:visible;}
.inv-draft-outline path {fill:none;stroke-width:3;vector-effect:non-scaling-stroke;stroke-linecap:butt;}
.inv-draft-outline-track {stroke:rgba(222,197,140,.22);}
.inv-draft-outline-fill {stroke:#DEC58C;animation:inv-draft-drain var(--clock-duration) linear forwards;}
.inv-draft-reveal.gold .inv-draft-outline-track {stroke:rgba(18,60,44,.18);}
.inv-draft-reveal.gold .inv-draft-outline-fill {stroke:#123C2C;}
.inv-draft-clock {display:inline-block;margin-top:.65rem;padding:.2rem .6rem;border-radius:4px;background:rgba(255,255,255,.10);font-size:.73rem;letter-spacing:.08em;font-weight:700;font-variant-numeric:tabular-nums;color:#F7F3E9;}
.inv-draft-reveal.gold .inv-draft-clock {background:rgba(18,60,44,.09);color:#123C2C;}
@keyframes inv-draft-drain {from {stroke-dashoffset:var(--clock-from);} to {stroke-dashoffset:var(--clock-to);}}
@media(prefers-reduced-motion:reduce) {.inv-draft-outline-fill {animation:none;}}
.inv-draft-commentary {background:#FFFDF7;border:1px solid #D9CEB7;border-radius:9px;padding:.7rem .8rem;margin:.5rem 0;}
.inv-draft-commentary small {display:block;color:#80642F;font-weight:700;letter-spacing:.06em;font-size:.72rem;margin-bottom:.3rem;}
.inv-draft-commentary p {color:#21372C;font-size:.9rem;line-height:1.45;margin:0;}
/* Dedicated final-nine opener and a compact live score strip for the lineup editor. */
.inv-round3-hero {background:#123C2C;color:#FFFDF7;border:1px solid #BDA46A;border-radius:11px;padding:1rem .65rem .85rem;text-align:center;}
.inv-round3-hero > small {display:block;color:#DEC58C;font-size:.72rem;letter-spacing:.09em;font-weight:600;}
.inv-round3-hero h2 {font:600 clamp(1.6rem,6vw,2.25rem)/1.13 Georgia,serif;color:#FFFDF7!important;margin:.35rem 0 .48rem;padding:0;}
.inv-round3-hero > p {font-size:.84rem;color:#DCE8DC;margin:.15rem 0 .68rem;line-height:1.35;}
.inv-round3-hero .inv-round3-stakes {display:flex;align-items:center;justify-content:center;gap:.6rem;padding:.65rem .2rem .1rem;margin:.6rem 0 0;border-top:1px solid #557565;}
.inv-round3-stakes strong {font:600 2.15rem/1 Georgia,serif;color:#DEC58C;}
.inv-round3-stakes div {text-align:left;font-size:.8rem;line-height:1.3;color:#FFFDF7;}
.inv-round3-stakes small {display:block;color:#DCE8DC;font-size:.7rem;}
.inv-round3-scoregrid {display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:.5rem;}
.inv-round3-score {min-width:0;border-radius:8px;border:1px solid #BDA46A;background:#1C503A;color:#FFFDF7;padding:.8rem .25rem;text-align:center;overflow-wrap:anywhere;}
.inv-round3-score.gold {background:#D5BB83;color:#123C2C;}
.inv-round3-score span {font-size:.85rem;line-height:1.25;display:block;}
.inv-round3-score strong {font:600 2.6rem/1.06 Georgia,serif;display:block;margin:.22rem 0 .3rem;font-variant-numeric:tabular-nums;}
.inv-round3-score small {display:block;font-size:.75rem;line-height:1.25;}
.inv-round3-breakdown {background:#FFFDF7;border:1px solid #CBBE9F;border-radius:9px;padding:.65rem .6rem;text-align:center;color:#123C2C;margin-top:.55rem;}
.inv-round3-breakdown > strong {display:block;font:600 1.08rem/1.2 Georgia,serif;margin:0 0 .4rem;}
.inv-round3-row {display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.5fr) minmax(0,1fr);gap:.3rem;align-items:center;padding:.45rem 0;border-bottom:1px solid #E9E2D2;}
.inv-round3-row:last-of-type {border-bottom:0;}
.inv-round3-row span {font-size:.78rem;}
.inv-round3-row strong {font-size:.98rem;font-variant-numeric:tabular-nums;}
.inv-round3-breakdown > small {display:block;border-top:1px solid #E9E2D2;padding-top:.45rem;margin-top:.25rem;color:#53695B;font-size:.72rem;line-height:1.3;}
.inv-round3-pick {background:#FFFDF7;border:1px solid #BDA46A;border-radius:8px;padding:.65rem .75rem;color:#123C2C;line-height:1.35;}
.inv-round3-pick strong {display:block;font:600 1.08rem/1.2 Georgia,serif;margin-bottom:.18rem;}
.inv-round3-pick span {font-size:.82rem;display:block;}
.inv-round3-strip .inv-round3-score {padding:.52rem .25rem;background:#123C2C;}
.inv-round3-strip .inv-round3-score.gold {background:#D5BB83;}
.inv-round3-strip .inv-round3-score span {font-size:.76rem;}
.inv-round3-strip .inv-round3-score strong {font-size:1.85rem;margin:.12rem 0;}
.inv-round3-strip .inv-round3-score small {font-size:.72rem;}
.inv-round3-odds {background:#FFFDF7;border:1px solid #CBBE9F;border-radius:9px;padding:.55rem .45rem;text-align:center;color:#123C2C;}
.inv-round3-odds > strong {font-size:.79rem;display:block;margin-bottom:.38rem;}
.inv-round3-odds-grid {display:grid;grid-template-columns:minmax(0,1fr) minmax(0,.65fr) minmax(0,1fr);gap:.35rem;}
.inv-round3-odds-grid > div {min-width:0;overflow-wrap:anywhere;border-radius:6px;padding:.38rem .16rem;background:#EEE9DE;color:#123C2C;}
.inv-round3-odds-grid > div:first-child {background:#123C2C;color:#FFFDF7;}
.inv-round3-odds-grid > div:last-child {background:#D5BB83;color:#123C2C;}
.inv-round3-odds-grid small {display:block;font-size:.68rem;line-height:1.25;}
.inv-round3-odds-grid strong {display:block;font:600 1.24rem/1.2 Georgia,serif;margin:.15rem 0;font-variant-numeric:tabular-nums;}
.inv-round3-odds > small {display:block;font-size:.69rem;color:#53695B;margin:.45rem 0 0;}
.inv-swap-heading {margin:0 0 .2rem;}
.inv-swap-heading small {font-size:.72rem;letter-spacing:.09em;color:#80642F;font-weight:600;}
.inv-swap-heading h2 {font:600 1.55rem/1.2 Georgia,serif;color:#123C2C;margin:.25rem 0;}
.inv-swap-heading p {font-size:.86rem;color:#354C3D;margin:0;}
.inv-swap-status {font-size:.8rem;color:#354C3D;background:#EEE9DE;border-radius:5px;padding:.4rem .65rem;min-height:1.35rem;}
/* Completed draft: compact roster lists with native touch targets and locked captains. */
.st-key-draft_roster_grid [data-testid="stHorizontalBlock"] {flex-wrap:nowrap!important;gap:.5rem!important;align-items:stretch!important;}
.st-key-draft_roster_grid [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {min-width:0!important;width:0!important;flex:1 1 0!important;}
.st-key-draft_roster_grid [data-testid="stVerticalBlock"],.st-key-draft_roster_grid [class*="st-key-draft_roster_card_"] {gap:.2rem!important;}
[class*="st-key-draft_roster_card_"] {box-sizing:border-box;min-width:0;}
[data-testid="stVerticalBlockBorderWrapper"]:has(> [class*="st-key-draft_roster_card_"]) {background:#FFFDF7;border-radius:9px;}
.inv-draft-roster-title {padding:.5rem .25rem;background:#123C2C;color:#FFFDF7;font:600 clamp(.92rem,3.9vw,1.2rem)/1.2 Georgia,serif;text-align:center;border-radius:6px;overflow-wrap:anywhere;}
.inv-draft-roster-title.gold {background:#D5BB83;color:#123C2C;}
.inv-draft-roster-captain {border-bottom:1px solid #D9CEB7;padding:.4rem .15rem .5rem;color:#123C2C;text-align:center;font-size:.8rem;line-height:1.3;overflow-wrap:anywhere;}
.inv-draft-roster-captain small {display:block;color:#80642F;font-size:.65rem;font-weight:600;}
[class*="st-key-draft_roster_row_"] button {min-height:2.4rem!important;height:auto!important;padding:.25rem .15rem!important;justify-content:center!important;text-align:center!important;white-space:normal!important;border:1px solid transparent!important;border-bottom-color:#D9CEB7!important;border-radius:4px!important;background:transparent!important;color:#123C2C!important;box-shadow:none!important;}
[class*="st-key-draft_roster_row_"] button p {color:#123C2C!important;font-size:.82rem;line-height:1.25;overflow-wrap:anywhere;margin:0!important;text-align:center;}
[class*="st-key-draft_roster_row_"] button:hover {background:#E6EBDD!important;border-color:#B8C4B3!important;}
[class*="st-key-draft_roster_row_"][class*="_selected"] button {background:#123C2C!important;border-color:#BDA46A!important;}
[class*="st-key-draft_roster_row_"][class*="_selected"] button p {color:#FFFDF7!important;}
[class*="st-key-draft_roster_row_"][class*="_candidate"] button {background:#FFFDF7!important;border:1px dashed #A98945!important;}
[class*="st-key-draft_roster_row_"] button:focus-visible {outline:2px solid #80642F!important;outline-offset:1px;}
.inv-draft-roster-status {font-size:.8rem;line-height:1.35;color:#123C2C;background:#E6EBDD;border-radius:6px;padding:.5rem .65rem;}
.inv-draft-roster-status strong {color:#123C2C;}
.inv-replay-meter {width:100%;height:.22rem;background:#D9CEB7;border-radius:3px;overflow:hidden;margin:.4rem 0 0;}
.inv-replay-meter span {display:block;height:100%;background:#A98945;border-radius:3px;}
/* Let Streamlit's native bordered container measure its children. Do not
   paint a second border on the inner flex block or override its layout gap. */
[class*="st-key-pair_swap_card_"] {box-sizing:border-box;min-width:0;}
[data-testid="stVerticalBlockBorderWrapper"]:has(> [class*="st-key-pair_swap_card_"]) {background:#FFFDF7;border-radius:9px;}
.inv-swap-match-label {font-size:.72rem;color:#6D644F;text-align:center;font-weight:600;line-height:1.25;}
[class*="st-key-pair_swap_card_"] [data-testid="stHorizontalBlock"] {position:relative;align-items:stretch!important;gap:1.25rem!important;flex-wrap:nowrap!important;}
[class*="st-key-pair_swap_card_"] [data-testid="stHorizontalBlock"]::after {content:"VS";position:absolute;left:50%;top:50%;transform:translate(-50%,-50%);font-size:.62rem;color:#80642F;pointer-events:none;}
[class*="st-key-pair_swap_card_"] [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {min-width:0!important;width:0!important;flex:1 1 0!important;}
[class*="st-key-pair_swap_panel_"] {border-radius:6px;box-sizing:border-box;min-width:0;}
.inv-swap-team {padding:.45rem .2rem .1rem;}
[class*="st-key-pair_swap_panel_"] [data-testid="stButton"] {padding:0 .25rem .2rem;box-sizing:border-box;}
[class*="st-key-pair_swap_panel_"][class*="_green"] {background:#123C2C;color:#FFFDF7;}
[class*="st-key-pair_swap_panel_"][class*="_gold"] {background:#E4D3A8;color:#123C2C;}
.inv-swap-team {text-align:center;font-size:.68rem;line-height:1.2;color:#123C2C;}
[class*="st-key-pair_swap_panel_"][class*="_green"] .inv-swap-team {color:#FFFDF7;}
.inv-swap-score-footer {display:grid;grid-template-columns:minmax(0,1fr) auto minmax(0,1fr);align-items:center;gap:.45rem;box-sizing:border-box;width:100%;min-height:2.1rem;margin:0;padding:.35rem .25rem .45rem;border-top:1px solid #E9E2D2;text-align:center;line-height:1.3;color:#123C2C;}
.inv-swap-score-footer span {display:block;font-weight:600;font-size:.83rem;font-variant-numeric:tabular-nums;line-height:1.3;}
.inv-swap-score-footer small {font-size:.60rem;letter-spacing:.06em;color:#80642F;}
[class*="st-key-pair_swap_player_"] button {display:flex!important;align-items:center!important;justify-content:center!important;min-height:2rem!important;height:auto!important;padding:.22rem .1rem!important;background:transparent!important;border:1px solid transparent!important;border-radius:4px!important;box-shadow:none!important;white-space:normal!important;}
[class*="st-key-pair_swap_player_"] button p {font-size:.8rem;line-height:1.2;margin:0!important;text-align:center;overflow-wrap:anywhere;}
[class*="st-key-pair_swap_panel_"][class*="_green"] button,[class*="st-key-pair_swap_panel_"][class*="_green"] button p {color:#FFFDF7!important;}
[class*="st-key-pair_swap_panel_"][class*="_gold"] button,[class*="st-key-pair_swap_panel_"][class*="_gold"] button p {color:#123C2C!important;}
[class*="st-key-pair_swap_player_"][class*="_selected"] button {outline:0!important;background:#FFFDF7!important;border:1px solid #BDA46A!important;}
[class*="st-key-pair_swap_panel_"] [class*="st-key-pair_swap_player_"][class*="_selected"] button,[class*="st-key-pair_swap_panel_"] [class*="st-key-pair_swap_player_"][class*="_selected"] button p {color:#123C2C!important;}
[class*="st-key-pair_swap_player_"][class*="_candidate"] button {border:1px dashed #BDA46A!important;}
@media(max-width:600px) {
 .block-container:has(.inv-swap-heading) {padding-top:4rem;}
 [class*="st-key-pair_swap_card_"] [data-testid="stHorizontalBlock"] {gap:1.05rem!important;}
}
.inv-results-heading {text-align:center;margin:.1rem 0 .3rem;}
.inv-results-heading small {font-size:.7rem;letter-spacing:.1em;color:#80642F;font-weight:600;}
.inv-results-heading h2 {font:600 1.75rem/1.2 Georgia,serif;color:#123C2C;margin:.3rem 0;}
.inv-results-heading p {font-size:.8rem;color:#6D796F;margin:0;}
.inv-results-winner {text-align:center;font:600 1.05rem/1.3 Georgia,serif;color:#123C2C;padding:.5rem;background:#E6EBDD;border-radius:6px;}
.inv-final-score strong {font-size:2.5rem;}
.inv-results-round-title {text-align:center;color:#123C2C;padding:.1rem 0 .2rem;}
.inv-results-round-title strong {display:block;font-size:.77rem;letter-spacing:.09em;color:#80642F;}
.inv-results-round-title small {display:block;font-size:.74rem;line-height:1.35;color:#53695B;margin:.25rem 0 0;}
.st-key-result_round_table [data-testid="stVerticalBlock"],.st-key-result_round_table {gap:.15rem!important;}
[data-testid="stVerticalBlockBorderWrapper"]:has(> .st-key-result_round_table) {background:#FFFDF7;border-radius:8px;}
.st-key-result_round_table [class*="st-key-result_round_row_"] button {width:100%;height:auto!important;min-height:2.65rem!important;display:flex!important;justify-content:center!important;align-items:center!important;background:transparent!important;border:1px solid transparent!important;border-bottom-color:#D9CEB7!important;border-radius:4px!important;padding:.35rem .1rem!important;color:#123C2C!important;box-shadow:none!important;}
.st-key-result_round_table [class*="st-key-result_round_row_"] button [data-testid="stMarkdownContainer"] {width:100%;min-width:0;}
.st-key-result_round_table [class*="st-key-result_round_row_"] button p {display:grid!important;grid-template-columns:minmax(0,1fr) minmax(0,2.2fr) minmax(0,1fr);align-items:center;gap:.25rem;line-height:1.3;text-align:center;margin:0!important;color:#123C2C!important;}
.st-key-result_round_table [class*="st-key-result_round_row_"] button p br {display:none;}
.st-key-result_round_table [class*="st-key-result_round_row_"] button p strong {font-size:1.05rem;font-variant-numeric:tabular-nums;}
.st-key-result_round_table [class*="st-key-result_round_row_"] button p em {font-style:normal;font-size:.85rem;text-decoration:underline;text-decoration-color:#BDA46A;text-underline-offset:.2em;}
.st-key-result_round_table .st-key-result_round_row_r3 button {border-bottom-color:transparent!important;}
.st-key-result_round_table [class*="st-key-result_round_row_"] button:hover {background:#E6EBDD!important;border-color:#B8C4B3!important;}
.st-key-result_round_table [class*="st-key-result_round_row_"] button:focus-visible {outline:2px solid #80642F!important;outline-offset:1px;}
/* Post-tournament leaderboard. Team-round points are shared, not individual strokes. */
.inv-leaderboard {margin:.3rem 0 .45rem;color:#123C2C;}
.inv-leaderboard > h2 {font:600 clamp(1.4rem,5vw,1.8rem)/1.15 Georgia,serif;margin:0 0 .4rem;padding:0;color:#123C2C;}
.inv-leaderboard-grid {display:grid;grid-template-columns:minmax(0,1fr);gap:.65rem;}
@media(min-width:850px){.inv-leaderboard-grid {grid-template-columns:repeat(2,minmax(0,1fr));}}
.inv-leaderboard-card {min-width:0;background:#123C2C;border:1px solid #BDA46A;border-radius:9px;overflow:hidden;color:#FFFDF7;}
.inv-leaderboard-team {display:flex;justify-content:space-between;align-items:center;gap:.4rem;background:#214D3B;padding:.65rem .6rem;border-bottom:1px solid #527363;}
.inv-leaderboard-card.gold .inv-leaderboard-team {background:#D5BB83;color:#123C2C;border-color:#BDA46A;}
.inv-leaderboard-team strong {font:600 clamp(1rem,4vw,1.25rem)/1.2 Georgia,serif;color:inherit;overflow-wrap:anywhere;}
.inv-leaderboard-team small {font-size:.68rem;color:inherit;white-space:nowrap;font-weight:600;}
.inv-leaderboard-table {width:100%;border-collapse:collapse;table-layout:fixed;font-size:.8rem;font-variant-numeric:tabular-nums;}
.inv-leaderboard-table th,.inv-leaderboard-table td {border:0;color:#FFFDF7;padding:.38rem .08rem;text-align:center;line-height:1.2;vertical-align:middle;overflow-wrap:anywhere;}
.inv-leaderboard-table thead th {background:#0D3023;color:#DCE8DC;font-size:.64rem;font-weight:600;letter-spacing:.02em;padding:.45rem .08rem;}
.inv-leaderboard-table th:nth-child(1) {width:9%;}
.inv-leaderboard-table th:nth-child(2) {width:35%;text-align:left;}
.inv-leaderboard-table th:nth-child(3),.inv-leaderboard-table th:nth-child(4),.inv-leaderboard-table th:nth-child(5) {width:13%;}
.inv-leaderboard-table th:nth-child(6) {width:17%;}
.inv-leaderboard-table tbody tr {border-top:1px solid #315646;background:#123C2C;}
.inv-leaderboard-table tbody tr:nth-child(even) {background:#194532;}
.inv-leaderboard-table tbody tr.leader {background:#315746;box-shadow:inset 3px 0 #DEC58C;}
.inv-leaderboard-table tbody td:nth-child(2) {text-align:left;padding-right:.2rem;}
.inv-leaderboard-table tbody td:nth-child(2) strong {display:block;color:#FFFDF7;font-size:.82rem;}
.inv-leaderboard-table tbody td:nth-child(2) small {display:block;color:#C9D9CA;font-size:.63rem;margin-top:.12rem;}
.inv-leaderboard-table tbody td:first-child {color:#D5BB83;font-weight:600;}
.inv-leaderboard-table tbody td:last-child {color:#DEC58C;font-size:1rem;font-weight:700;}
.inv-leaderboard > p {font-size:.73rem;line-height:1.35;color:#53695B;margin:.55rem 0 0;}
/* Round drill-down: one nine-hole match card per view, not a wide dataframe. */
.inv-card-round-total {display:grid;grid-template-columns:1fr 1fr;gap:.35rem;margin:0 0 .2rem;}
.inv-card-round-total > div,.inv-card-match > div {min-width:0;text-align:center;border-radius:6px;padding:.45rem .25rem;background:#123C2C;color:#FFFDF7;overflow-wrap:anywhere;}
.inv-card-round-total > div.gold,.inv-card-match > div.gold {background:#D5BB83;color:#123C2C;}
.inv-card-round-total small,.inv-card-match small {display:block;font-size:.73rem;line-height:1.2;color:inherit;}
.inv-card-round-total strong {display:block;font:600 1.35rem/1.2 Georgia,serif;color:inherit;}
.inv-card-match {display:grid;grid-template-columns:1fr 1fr;gap:.35rem;margin:.1rem 0 .4rem;}
.inv-card-match strong {display:block;font-size:.9rem;margin:.18rem 0;line-height:1.25;color:inherit;}
.inv-card-match b {display:block;font:600 1.2rem/1.2 Georgia,serif;color:inherit;}
.inv-hole-table {width:100%;table-layout:fixed;border-collapse:collapse;color:#123C2C;background:#FFFDF7;font-size:.77rem;line-height:1.25;font-variant-numeric:tabular-nums;}
.inv-hole-table th,.inv-hole-table td {border:0;text-align:center;padding:.38rem .08rem;overflow-wrap:anywhere;vertical-align:middle;}
.inv-hole-table th {font-size:.68rem;color:#123C2C;background:#EEE9DE;line-height:1.2;}
.inv-hole-table th:nth-child(1),.inv-hole-table th:nth-child(2) {width:15%;}
.inv-hole-table th:nth-child(3),.inv-hole-table th:nth-child(4) {width:22%;}
.inv-hole-table th:nth-child(5) {width:26%;}
.inv-hole-table tbody tr {border-bottom:1px solid #E9E2D2;}
.inv-hole-table td.hole-green {background:#DDEBDD;color:#123C2C;font-weight:700;}
.inv-hole-table td.hole-gold {background:#EADAB1;color:#123C2C;font-weight:700;}
.inv-hole-table tfoot {font-weight:700;border-top:2px solid #BDA46A;background:#EEE9DE;}
[class*="st-key-result_destination_"] button {background:#E6EBDD!important;border:1px solid #B8C4B3!important;color:#123C2C!important;justify-content:flex-start;text-align:left;padding:.55rem .75rem;}
[class*="st-key-result_destination_"] button p {text-align:left;font-size:.82rem;color:#123C2C;line-height:1.4;}
[class*="st-key-result_destination_"] button strong {display:block;font-size:1rem;}
[class*="st-key-war_scout_tile_"] button {background:#FFFDF7!important;border:1px solid #D9CEB7!important;border-radius:8px!important;min-height:5.9rem;padding:.35rem .15rem;color:#123C2C!important;}
[class*="st-key-war_scout_tile_"] button p {font-size:.8rem;line-height:1.2;text-align:center;color:#123C2C;margin:0;}
[class*="st-key-war_scout_tile_"] button strong {display:inline-flex;align-items:center;justify-content:center;width:1.8rem;height:1.8rem;border-radius:50%;background:#123C2C;color:#DEC58C;font:600 .9rem Georgia,serif;margin-bottom:.15rem;}
.inv-scout-profile {background:#123C2C;border:1px solid #BDA46A;border-radius:9px;color:#FFFDF7;padding:.7rem;text-align:center;}
.inv-scout-profile small,.inv-scout-profile span {display:block;color:#DEC58C;font-size:.75rem;}
.inv-scout-profile strong {display:block;font:600 1.6rem Georgia,serif;margin:.25rem 0;}
@media(max-width:600px) {
 .st-key-war_scout_grid [data-testid="stHorizontalBlock"] {flex-wrap:nowrap!important;gap:.4rem!important;}
 .st-key-war_scout_grid [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {min-width:0!important;width:0!important;flex:1 1 0!important;}
}
</style>
""" + ("" if player_workspace or st.session_state.get("baseline_scenario") else """
<div class="inv-header inv-masthead">
<div class="inv-title" role="heading" aria-level="1">INSERTION</div>
<div class="inv-wordmark">INVITATIONAL</div>
<div class="inv-location">MESQUITE, NEVADA · 2027</div>
</div>
"""), unsafe_allow_html=True)

CONSISTENCY_LEVELS = {"Very steady": 0.5, "Steady": 0.7,
                      "Balanced": 1.0, "Boom or bust": 1.5, "Highly unpredictable": 2.0}
DEFAULT_SCORING_STYLES = {"Carlos": "Boom or bust", "Jeff": "Boom or bust", "Willis": "Steady"}
LEGACY_SCORING_STYLES = dict(zip(["Very consistent","Consistent","Typical","Volatile","Very volatile"], CONSISTENCY_LEVELS))
PROFILE_NAMES = list(DEFAULT_STRATEGY_PROFILES)

def section_heading(title, description=""):
    st.markdown(f'<div class="inv-section"><strong>{escape(title)}</strong><span>{escape(description)}</span></div>', unsafe_allow_html=True)

def team_cards_html(team_a, team_b, captains=None, handicaps=None):
    cards = []
    for idx, team in enumerate((team_a, team_b)):
        side = "AB"[idx]
        title = f"Team {captains[idx]}" if captains else f"Team {side}"
        members = []
        for p in team:
            suffix = f" · {handicaps[p]:g} HCP" if handicaps is not None else ""
            if captains and p == captains[idx]:
                suffix += " · Captain"
            members.append(f"<li>{escape(str(p)+suffix)}</li>")
        cards.append(f'<div class="inv-team {"gold" if idx else ""}"><h4>{escape(title)}</h4><ul>{"".join(members)}</ul></div>')
    return '<div class="inv-teams">'+"".join(cards)+"</div>"


def simulate_captain_election(names, handicaps, field_signature):
    captains,votes=vote_for_captains(assign_voter_modes(names),handicaps)
    return {"field":field_signature,"captains":captains,"elected_captains":list(captains),
            "votes":votes,"first":random.choice(["A","B"])}


COIN_TOSS_SECONDS = 3.6


def coin_toss_markup(winner, side_names):
    """Render a two-sided coin whose final face agrees with the stored result."""
    winning_face="Heads" if winner=="A" else "Tails"
    end_angle=1450 if winner=="A" else 1630
    rim="".join(f'<span class="inv-coin-edge" style="--facet-angle:{i*360/64:g}deg"></span>' for i in range(64))
    return (f'<div class="inv-coin-toss" style="--coin-stop:{end_angle}deg">'
            f'<div class="inv-coin-legend"><div><span class="inv-coin-dot"></span>Heads<strong>{escape(side_names["A"])}</strong></div>'
            f'<div><span class="inv-coin-dot gold"></span>Tails<strong>{escape(side_names["B"])}</strong></div></div>'
            '<div class="inv-coin-stage" aria-hidden="true"><span class="inv-coin-shadow"></span>'
            '<div class="inv-coin-lift"><div class="inv-coin-spin">'
            +rim+
            '<div class="inv-coin-face heads"><strong>II</strong><small>HEADS</small></div>'
            '<div class="inv-coin-face tails"><strong>2027</strong><small>TAILS</small></div>'
            '</div></div></div>'
            f'<div class="inv-coin-result" role="status"><small>{winning_face.upper()} · FIRST PICK</small>'
            f'<strong>{escape(side_names[winner])} wins the toss</strong></div></div>')


def draft_order_summary_markup(first, side_names, method):
    method_label="Coin toss" if method=="Coin flip" else "Manual selection"
    teams=[]
    for side,color in (("A","green"),("B","gold")):
        pick_label="PICKS FIRST" if side==first else "PICKS 2ND &amp; 3RD"
        teams.append(f'<div class="inv-draft-order-team {color}"><small>{pick_label}</small>'
                     f'<strong>{escape(side_names[side])}</strong><small>Captain + 5 spots to fill</small></div>')
    return (f'<div class="inv-draft-order-summary"><strong>✓ Draft order confirmed · {method_label}</strong>'
            f'<div class="inv-draft-order-teams">{"".join(teams)}</div>'
            '<small>Snake draft · One opening pick, alternating pairs, one final pick.</small></div>')


def start_coin_toss(flow):
    # Choose the outcome once; automatic refreshes cannot change it.
    if flow["first"] is None and not flow.get("coin_toss"):
        flow["coin_toss"]={"winner":random.choice(["A","B"]),"deadline":None}


def finish_coin_toss(flow, now):
    toss=flow.get("coin_toss")
    if not toss or toss["deadline"] is None or now<toss["deadline"]:
        return False
    flow.update({"first":toss["winner"],"order_method":"Coin flip"})
    flow.pop("coin_toss",None)
    return True


def render_captain_picker(setup, names, handicaps):
    """Edit either captain without rerunning the election or leaving the workspace."""
    captains=setup["captains"]
    votes=setup["votes"]
    if votes is not None:
        # Preserve the original election on subsequent edits and hot-reloaded sessions.
        elected=setup.setdefault("elected_captains",list(captains))
    else:
        elected=[]
    active=setup.get("edit_slot")
    left,right=st.columns(2,gap="small")
    for col,idx,color in ((left,0,"green"),(right,1,"gold")):
        name=captains[idx]
        detail=f"{handicaps[name]:g} HCP"
        if votes is not None:
            detail+=f" · {votes[name]} votes" if name in elected else " · Manual pick"
        safe_name="".join("\\"+ch if ch in "\\`*_{}[]()#+-.!|~" else ch for ch in name)
        label=f"CAPTAIN  \n**{safe_name}**  \n{detail}  \n"+("✓ SELECTED" if active==idx else "Change →")
        with col:
            with st.container(key=f"captain_edit_card_{idx}_{color}"+("_active" if active==idx else "")):
                if st.button(label,width="stretch",key=f"captain_edit_slot_{idx}"):
                    setup["edit_slot"]=None if active==idx else idx
                    st.rerun()
    if active is not None:
        st.html(f'<div class="inv-captain-replace-heading"><strong>Replace {escape(captains[active])}</strong> · Tap a golfer below.</div>')
        if setup.get("draft_flow",{}).get("first") is not None:
            st.caption("Changing a captain resets the current draft.")
        candidates=[p for p in names if p not in captains]
        for start in range(0,len(candidates),3):
            cols=st.columns(3,gap="small")
            for col,name in zip(cols,candidates[start:start+3]):
                idx=names.index(name)
                initials="".join(part[0].upper() for part in name.split()[:2])
                safe_name="".join("\\"+ch if ch in "\\`*_{}[]()#+-.!|~" else ch for ch in name)
                label=f"**{initials}**  \n{safe_name}  \n{handicaps[name]:g} HCP"
                if votes is not None:
                    label+=f" · {votes[name]} votes"
                with col:
                    with st.container(key=f"captain_tile_replace_{idx}"):
                        if st.button(label,width="stretch",key=f"captain_replace_{idx}"):
                            # Only a non-captain can replace the selected slot.
                            updated=list(captains)
                            updated[active]=name
                            setup["captains"]=updated
                            setup.pop("edit_slot",None)
                            # Draft picks and team work belong to the old captain pairing.
                            setup.pop("draft_flow",None)
                            st.session_state.pop("sim_draft_preview",None)
                            st.session_state.pop("sim_round_work",None)
                            st.rerun()
        if st.button("Cancel change",width="stretch",key="captain_cancel_edit"):
            setup.pop("edit_slot",None)
            st.rerun()
    elif votes is not None and captains!=elected:
        st.caption("Captain picks edited · Original election results preserved.")
        if st.button("Restore elected captains",width="stretch",key="captain_restore_elected"):
            setup["captains"]=list(elected)
            setup.pop("draft_flow",None)
            st.session_state.pop("sim_draft_preview",None)
            st.session_state.pop("sim_round_work",None)
            st.rerun()
    return active is not None


def select_draft_roster_slot(flow, order, slot, captains, names):
    """Swap only drafted golfers; preserve original picks, draft slots and team sizes."""
    roster=list(flow.get("roster_picks",flow["picks"]))
    if len(roster)!=10 or len(order)!=10 or not 0<=slot<10 or set(roster)!=set(names)-set(captains) or len(set(roster))!=10:
        raise ValueError("Invalid completed draft roster")
    previous=flow.get("roster_selected")
    if previous==slot:
        flow.pop("roster_selected",None)
        return False
    if previous is None or not 0<=previous<10 or order[previous]==order[slot]:
        flow["roster_selected"]=slot
        return False
    flow.setdefault("roster_history",[]).append(list(roster))
    roster[previous],roster[slot]=roster[slot],roster[previous]
    flow["roster_picks"]=roster
    flow.pop("roster_selected",None)
    return True


def undo_draft_roster_swap(flow):
    history=flow.get("roster_history",[])
    if not history:
        return False
    flow["roster_picks"]=history.pop()
    flow.pop("roster_selected",None)
    return True


def invalidate_pending_team_work():
    st.session_state.pop("sim_round_work",None)
    st.session_state.pop("sim_draft_preview",None)


def original_draft_commentary(flow, order, captains, handicaps, consistency, simulated):
    # Replaying or editing a completed roster should not re-run the scouting model.
    if "commentary_notes" not in flow:
        flow["commentary_notes"]=draft_pick_commentary(flow["picks"],order,captains,handicaps,consistency,
            flow["profiles"],simulated,seed=flow["commentary_seed"])
    return flow["commentary_notes"]


def reset_completed_draft(flow):
    flow["picks"].clear()
    flow["mode"]=None
    for key in ("roster_picks","roster_history","roster_selected","roster_replay","commentary_seed","commentary_notes","choice","reveal"):
        flow.pop(key,None)
    invalidate_pending_team_work()


def render_inline_draft_rosters(flow, order, captains, names, handicaps, side_names):
    roster=list(flow.get("roster_picks",flow["picks"]))
    selected=flow.get("roster_selected")
    if selected is not None and not 0<=selected<len(roster):
        flow.pop("roster_selected",None)
        selected=None
    if selected is not None:
        hint=f"Selected: {roster[selected]} · Tap a highlighted golfer to swap, or tap the selected golfer again to cancel."
        st.html(f'<div class="inv-draft-roster-status">{escape(hint)}</div>')
    with st.container(key="draft_roster_grid",gap="small"):
        left,right=st.columns(2,gap="small")
        for col,side,idx,color in ((left,"A",0,"green"),(right,"B",1,"gold")):
            with col:
                with st.container(key=f"draft_roster_card_{color}",border=True,gap="small"):
                    st.html(f'<div class="inv-draft-roster-title {color}">{escape(side_names[side])}</div>')
                    captain=captains[idx]
                    st.html(f'<div class="inv-draft-roster-captain"><small>CAPTAIN · LOCKED</small><strong>{escape(captain)}</strong> · {handicaps[captain]:g} HCP</div>')
                    for slot,team in enumerate(order):
                        if team!=side:
                            continue
                        name=roster[slot]
                        safe_name="".join("\\"+ch if ch in "\\`*_{}[]()#+-.!|~" else ch for ch in name)
                        style="selected" if selected==slot else "candidate" if selected is not None and order[selected]!=side else "normal"
                        with st.container(key=f"draft_roster_row_{slot}_{style}"):
                            if st.button(f"**{safe_name}** · {handicaps[name]:g} HCP"+(" ✓" if style=="selected" else ""),width="stretch",key=f"draft_roster_player_{slot}"):
                                if select_draft_roster_slot(flow,order,slot,captains,names):
                                    invalidate_pending_team_work()
                                st.rerun()
    if flow.get("roster_history"):
        if st.button("Undo last swap",width="stretch",key="draft_roster_undo"):
            if undo_draft_roster_swap(flow):
                invalidate_pending_team_work()
            st.rerun()
    return roster


DRAFT_REPLAY_SECONDS=7.0


def start_roster_replay(flow):
    """Callback: restart the original draft in place, without changing the rosters."""
    flow["roster_replay"]={"index":0,"playing":True,"deadline":time.monotonic()+DRAFT_REPLAY_SECONDS,"remaining":DRAFT_REPLAY_SECONDS}
    st.session_state["sim_entry"]="draft"
    st.session_state["sim_show_setup"]=True
    st.session_state["invitational_active_tab"]="Simulator"


def advance_roster_replay(replay, now, count):
    if replay["playing"]:
        remaining=max(0.0,replay["deadline"]-now)
        if remaining==0:
            if replay["index"]<count-1:
                replay["index"]+=1
                replay["deadline"]=now+DRAFT_REPLAY_SECONDS
                remaining=DRAFT_REPLAY_SECONDS
            else:
                replay["playing"]=False
        replay["remaining"]=remaining


def render_roster_replay(flow, order, handicaps, side_names, notes):
    """Native timed replay inside the draft history; no iframe or page navigation."""
    @st.fragment(run_every=.5)
    def replay_fragment():
        replay=flow["roster_replay"]
        sequence=flow["picks"]
        advance_roster_replay(replay,time.monotonic(),len(sequence))
        i=replay["index"]
        side=order[i]
        name=sequence[i]
        remaining=replay["remaining"]
        color="gold" if side=="B" else ""
        done=i==len(sequence)-1 and remaining==0
        status="DRAFT COMPLETE" if done else f'{"NEXT PICK" if replay["playing"] else "PAUSED"} · {int(remaining+.999)}s'
        st.html(f'<div class="inv-draft-reveal {color}"><small>ORIGINAL PICK {i+1} OF {len(sequence)} · {escape(side_names[side])}</small>'
                f'<strong>{escape(name)}</strong><span>{handicaps[name]:g} HCP</span><div class="inv-draft-clock">{status}</div></div>'
                f'<div class="inv-draft-commentary"><small>CLUBHOUSE COMMENTARY</small><p>{escape(notes[i])}</p></div>'
                f'<div class="inv-replay-meter"><span style="width:{100*remaining/DRAFT_REPLAY_SECONDS:.1f}%"></span></div>')
        st.progress((i+1)/len(sequence))

        def toggle():
            if replay["playing"]:
                replay["remaining"]=max(0.0,replay["deadline"]-time.monotonic())
                replay["playing"]=False
            else:
                replay["deadline"]=time.monotonic()+replay["remaining"]
                replay["playing"]=True

        def next_pick():
            replay["index"]=min(len(sequence)-1,replay["index"]+1)
            replay["remaining"]=DRAFT_REPLAY_SECONDS
            replay["deadline"]=time.monotonic()+DRAFT_REPLAY_SECONDS

        if not done:
            left,right=st.columns(2,gap="small")
            left.button("Pause" if replay["playing"] else "Resume",width="stretch",key="roster_replay_pause",on_click=toggle)
            right.button("Next pick →",width="stretch",key="roster_replay_next",disabled=i==len(sequence)-1,on_click=next_pick)
        if st.button("Close replay",width="stretch",key="roster_replay_close"):
            flow.pop("roster_replay",None)
            st.session_state["sim_entry"]="draft"
            st.rerun()
    replay_fragment()


def round3_score_grid(score_a, score_b, sides):
    cards=[]
    for side,score,color in (("A",score_a,"green"),("B",score_b,"gold")):
        need=54.5-score
        # A team down 54–0 can still force a tie, but cannot win outright.
        need_text=f"{need:g} pts to win" if need<=54 else "54 pts to tie · Win out of reach"
        cards.append(f'<div class="inv-round3-score {color}"><span>{escape(sides[side])}</span>'
                     f'<strong>{score:g}</strong><small>{need_text}</small></div>')
    return '<div class="inv-round3-scoregrid">'+"".join(cards)+'</div>'


def round3_stage_markup(r1, r2, sides):
    score_a,score_b=r1[1]+r2[1],r1[2]+r2[2]
    if score_a==score_b:
        headline="All square after 18 holes"
    else:
        leader="A" if score_a>score_b else "B"
        headline=f"{sides[leader]} leads by {abs(score_a-score_b):g} points"
    rows="".join(f'<div class="inv-round3-row"><strong>{pa:g}</strong><span>{label}</span><strong>{pb:g}</strong></div>'
                 for label,pa,pb in (("Scramble",r1[1],r1[2]),("Alternate shot",r2[1],r2[2])))
    return (f'<div class="inv-round3-hero"><small>ROUND 3 · SINGLES</small><h2>The final nine</h2>'
            f'<p>{escape(headline)}</p>{round3_score_grid(score_a,score_b,sides)}'
            '<div class="inv-round3-stakes"><strong>54</strong><div>points still in play<small>6 head-to-heads · 9 points each</small></div></div></div>'
            f'<div class="inv-round3-breakdown"><strong>How we got here</strong>{rows}'
            '<small>54.5 total points wins · A 54–54 finish is a tie.</small></div>')


def round3_projected_markup(odds,sides):
    return (f'<div class="inv-round3-odds"><strong>Projected tournament outcome</strong><div class="inv-round3-odds-grid">'
            f'<div><small>{escape(sides["A"])}</small><strong>{100*odds["a_win"]:.1f}%</strong></div>'
            f'<div><small>Tie</small><strong>{100*odds["tie"]:.1f}%</strong></div>'
            f'<div><small>{escape(sides["B"])}</small><strong>{100*odds["b_win"]:.1f}%</strong></div></div>'
            '<small>Model probabilities based on the current matchups and locked score.</small></div>')


def choose_singles_first(work,sides,wk,location):
    leader=work["leader"]
    if leader=="TIE":
        first=work["tie_first"]
        work["singles_first"]=first
        st.html(f'<div class="inv-round3-pick"><strong>{escape(sides[first])} picks first</strong>'
                '<span>The teams tied after 18 holes; a simulated coin flip settled the draft order.</span></div>')
        return first
    choices=[leader,"B" if leader=="A" else "A"]
    previous=work.get("singles_first",work.get("previous_first",leader))
    first=st.radio(f"{sides[leader]} leads and chooses who picks first:",choices,
                   index=choices.index(previous) if previous in choices else 0,
                   format_func=lambda side:sides[side],horizontal=True,key=f"sim_singles_first_{location}_{wk}")
    work["singles_first"]=first
    return first


def render_inline_matchups(editor, ta, tb, h, c, name_a, name_b, wk, players_per_side, labels, recommended_pairs):
    """Render editable fixtures in place. Swaps preserve both rosters and draft slots."""
    pairs=editor["pairs"]
    selected=editor.get("selected")
    if selected is not None:
        mi,si,pi=selected
        hint=f"Selected: {pairs[mi][si][pi]} · Tap a highlighted teammate"
    else:
        hint="Tap two teammates in different matchups to swap them."
    st.html(f'<div class="inv-swap-status">{escape(hint)}</div>')
    for i,(a,b) in enumerate(pairs,1):
        label=labels[i-1]
        if players_per_side==2:
            scr=matchup_statistics(a,b,h,"scramble",c)
            alt=matchup_statistics(a,b,h,"alt",c)
            exp_a=9+(scr["exp_margin"]+alt["exp_margin"])/2
            exp_b=18-exp_a
        else:
            stats=matchup_statistics(a,b,h,"singles",c)
            exp_a=(9+stats["exp_margin"])/2
            exp_b=9-exp_a
        with st.container(key=f"pair_swap_card_{wk}_{i}",border=True,gap="small"):
            st.html(f'<div class="inv-swap-match-label">{escape(label)}</div>')
            left,right=st.columns(2,gap="small")
            for col,si,team,pair,points,color in ((left,0,name_a,a,exp_a,"green"),(right,1,name_b,b,exp_b,"gold")):
                with col:
                    with st.container(key=f"pair_swap_panel_{wk}_{i}_{color}",gap="small"):
                        st.html(f'<div class="inv-swap-team">{escape(team)}</div>')
                        for pi,p in enumerate(pair):
                            target=(i-1,si,pi)
                            is_selected=editor["selected"]==target
                            is_candidate=editor["selected"] is not None and editor["selected"][1]==si and editor["selected"][0]!=i-1
                            style="selected" if is_selected else "candidate" if is_candidate else "normal"
                            safe_name="".join("\\"+ch if ch in "\\`*_{}[]()#+-.!|~" else ch for ch in p)
                            label=f"**{safe_name}** · {h[p]:g}"+(" ✓" if is_selected else "")
                            with st.container(key=f"pair_swap_player_{wk}_{i}_{si}_{pi}_{style}"):
                                if st.button(label,width="stretch",key=f"pair_swap_{wk}_{i}_{si}_{pi}"):
                                    previous=editor["selected"]
                                    if previous==target:
                                        editor["selected"]=None
                                    elif previous is None or previous[1]!=si or previous[0]==i-1:
                                        editor["selected"]=target
                                    else:
                                        x,y,z=previous
                                        updated=[[list(aa),list(bb)] for aa,bb in pairs]
                                        updated[x][y][z],updated[i-1][si][pi]=updated[i-1][si][pi],updated[x][y][z]
                                        new_pairs=[(tuple(aa),tuple(bb)) for aa,bb in updated]
                                        validate_team_matchups(ta,tb,new_pairs,players_per_side)
                                        editor["history"].append(list(pairs))
                                        editor["pairs"]=new_pairs
                                        editor["selected"]=None
                                    st.rerun()
            st.html(f'<div class="inv-swap-score-footer"><span>{exp_a:.1f} pts</span><small>PROJECTED</small><span>{exp_b:.1f} pts</span></div>')
    if editor["history"] or editor.get("selected") is not None or pairs!=recommended_pairs:
        with st.container(key="pair_inline_actions_"+wk):
            left,right=st.columns(2,gap="small")
            if left.button("Undo swap",width="stretch",disabled=not editor["history"],key="inline_undo_"+wk):
                editor["pairs"]=editor["history"].pop()
                editor["selected"]=None
                st.rerun()
            if right.button("Restore recommendations",width="stretch",disabled=pairs==recommended_pairs and editor.get("selected") is None,key="inline_restore_"+wk):
                editor.update({"pairs":list(recommended_pairs),"selected":None,"history":[]})
                st.rerun()


def show_team_cards(team_a, team_b, captains=None, handicaps=None):
    st.markdown(team_cards_html(team_a,team_b,captains,handicaps),unsafe_allow_html=True)

if not player_workspace and not st.session_state.get("baseline_scenario"):
    st.markdown("""
<div class="inv-summary" aria-label="Tournament scoring reference">
<div class="inv-rules-heading">TOURNAMENT FORMAT &amp; RULES</div>
<div class="inv-meta">12 golfers · 2 teams of 6 · 27 holes each</div>
<div class="inv-key">
<div><span>ROUND 1</span><strong>Scramble</strong><span class="inv-round-points">27 pts</span></div>
<div><span>ROUND 2</span><strong>Alt shot</strong><span class="inv-round-points">27 pts</span></div>
<div><span>ROUND 3</span><strong>Singles</strong><span class="inv-round-points">54 pts</span></div>
</div>
<div class="inv-hole inv-total"><strong>108 points total · 54.5 to win</strong></div>
<div class="inv-hole">Hole won = 1 pt · Hole tied = ½ pt each</div>
</div>
""", unsafe_allow_html=True)

    with st.expander("Read full tournament rules", expanded=False):
        st.markdown("""
<div class="inv-rules">
<table aria-label="Tournament rounds and available points">
<thead><tr><th style="width:12%">Rd</th><th style="width:36%">Format</th><th style="width:16%">Holes</th><th style="width:18%">Matches</th><th style="width:18%">Points</th></tr></thead>
<tbody>
<tr><td>1</td><td>Scramble</td><td>9</td><td>3 × 2v2</td><td><strong>27</strong></td></tr>
<tr><td>2</td><td>Alternate shot</td><td>9</td><td>3 × 2v2</td><td><strong>27</strong></td></tr>
<tr><td>3</td><td>Singles</td><td>9</td><td>6 × 1v1</td><td><strong>54</strong></td></tr>
<tr><td colspan="2"><strong>Total</strong></td><td><strong>27</strong></td><td>12</td><td><strong>108</strong></td></tr>
</tbody>
</table>
<p class="inv-draft"><strong>Rounds 1 &amp; 2:</strong> Same partners and opponents.</p>
<p class="inv-draft"><strong>Round 3:</strong> Leading captain chooses who picks first in the singles snake draft.</p>
</div>
""", unsafe_allow_html=True)
        st.markdown(
            "- Every match plays all nine holes; no bonus for winning an overall match.\n"
            "- Lower gross strokes win the hole. A 54–54 tournament finish is a tie.\n"
            "- The simulator assumes the leading captain chooses to pick first; "
            "a tied leaderboard after Round 2 uses a simulated coin flip.\n"
            "- Player performance estimates are provisional, not calibrated against actual scorecards.\n"
            "- Squabbit remains the official tournament scoring app."
        )

def go_to_tab(tab):
    st.session_state["invitational_active_tab"] = tab
    st.session_state["inv_scroll_top"]=True

# Streamlit can retain the old scroll position when replacing a long workspace.
# Reset the browser's scroll container only on an explicit page transition.
if st.session_state.pop("inv_scroll_top",False):
    draft_clock_component("""<script>
    try {
      const doc=window.parent.document;
      function resetScroll(){
        for(const selector of ['[data-testid="stMain"]','[data-testid="stAppViewContainer"]','[data-testid="stMainBlockContainer"]','section.main','[data-testid="stApp"]']){
          const el=doc.querySelector(selector);
          if(el)el.scrollTop=0;
        }
        if(doc.scrollingElement)doc.scrollingElement.scrollTop=0;
        window.parent.scrollTo(0,0);
      }
      let userTouched=false;
      doc.addEventListener('touchstart',()=>{userTouched=true;},{once:true,passive:true});
      doc.addEventListener('wheel',()=>{userTouched=true;},{once:true,passive:true});
      resetScroll();
      requestAnimationFrame(resetScroll);
      for(const delay of [100,250,500,850]){
        setTimeout(()=>{if(!userTouched)resetScroll();},delay);
      }
    } catch(e) {}
    </script>""",height=0,scrolling=False)

if player_workspace or (not st.session_state.get("baseline_scenario") and st.session_state.get("sim_entry") is None):
    st.markdown('<style>[data-testid="stTabs"] [role="tablist"], [data-testid="stTabs"] > [data-baseweb="tab-list"] {display:none!important;} [data-testid="stTabs"] [role="tabpanel"] {padding-top:0!important;} [data-testid="stTabs"] [data-baseweb="tab-panel"] {padding-top:0!important;} [data-testid="stTabs"] [role="tabpanel"] > div {padding-top:0!important;} [data-testid="stElementContainer"]:has(.inv-start-title) {margin-top:0!important;} [data-testid="stElementContainer"]:has(style):not(:has(.inv-header)) {display:none!important;}</style>',unsafe_allow_html=True)
    st.session_state["invitational_active_tab"]="Simulator"

simulator, analysis, war_room, balance = st.tabs([
    "Simulator", "Teams", "War Room", "Balance"],
    key="invitational_active_tab", on_change="rerun")

with simulator:
    existing = st.session_state.get("baseline_scenario")
    show_setup = not existing or st.session_state.get("sim_show_setup", False)
    entry = st.session_state.get("sim_entry")
    defaults = list(DEFAULT_PLAYERS.items())
    roster = st.session_state.setdefault("roster_confirmed_v3", {})
    for i,(name,hcp) in enumerate(defaults):
        roster.setdefault(i,(name,hcp,DEFAULT_SCORING_STYLES.get(name,"Balanced")))
    for i,(name,hcp,style) in list(roster.items()):
        roster[i]=(name,int(round(hcp)),LEGACY_SCORING_STYLES.get(style,style))
    if show_setup and existing:
        if st.button("Return to saved results", key="sim_close_setup"):
            st.session_state["sim_show_setup"] = False
            st.session_state["sim_entry"]="results"
            st.session_state["inv_scroll_top"]=True
            st.session_state.pop("roster_edit_v3",None)
            st.rerun()
    if show_setup and entry is None:
        st.markdown('<div class="inv-start-title"><strong>Let’s get started.</strong><span>Choose a tile, then tap again to enter.</span></div>',unsafe_allow_html=True)
        selected_path=st.session_state.get("sim_entry_highlight")
        left,right=st.columns(2,gap="small")
        for col,value,title,description in (
            (left,"captains","Start with captains","Choose captains or simulate an election."),
            (right,"players","Fine-tune players","Adjust handicaps and scoring styles.")
        ):
            selected=selected_path==value
            with col:
                with st.container(key="entry_tile_"+value+("_selected" if selected else "_neutral")):
                    label=f"**{title}**  \n{description}  \n**{'Tap again to enter →' if selected else 'Select →'}**"
                    if st.button(label,width="stretch",key="sim_entry_"+value):
                        if selected:
                            st.session_state["sim_entry"]=value
                            st.session_state["sim_captain_origin"]="home" if value=="captains" else "players"
                            st.session_state.pop("sim_captain_setup",None)
                            st.session_state.pop("sim_election_method",None)
                            st.session_state["sim_captain_manual"]=False
                            st.session_state.pop("sim_entry_highlight",None)
                        else:
                            st.session_state["sim_entry_highlight"]=value
                        st.rerun()
        st.caption("Explore possible outcomes. Actual captains are elected, teams are drafted, and the tournament is decided on the course.")
    if show_setup and entry == "players":
        edit_idx=st.session_state.get("roster_edit_v3")
        if edit_idx not in roster:
            with st.container(key="player_roster",gap="small"):
                st.markdown('<div class="inv-section inv-player-heading"><strong>The Invitational field</strong><span>12 golfers · Ranked by handicap · Tap to edit</span></div>',unsafe_allow_html=True)
                ordered=sorted(roster,key=lambda i:roster[i][1])
                for start in range(0,len(ordered),3):
                    cols=st.columns(3,gap="small")
                    for col,i in zip(cols,ordered[start:start+3]):
                        name,hcp,style=roster[i]
                        changed=roster[i]!=(defaults[i][0],defaults[i][1],DEFAULT_SCORING_STYLES.get(defaults[i][0],"Balanced"))
                        with col:
                            initials="".join(part[0].upper() for part in name.split()[:2])
                            # Escape Markdown punctuation in editable names.
                            safe_name="".join("\\"+ch if ch in "\\`*_{}[]()#+-.!|~" else ch for ch in name)
                            label=f"**{initials}**  \n{safe_name}  \n**{hcp}**  \nHCP  \n{style}"+(" ✓" if changed else "")
                            with st.container(key=f"player_tile_{i}"+("_edited" if changed else "")):
                                if st.button(label,width="stretch",key=f"player_open_{i}"):
                                    st.session_state["roster_edit_v3"]=i
                                    st.session_state["roster_revision_v3"]=st.session_state.get("roster_revision_v3",0)+1
                                    st.rerun()
                if st.button("Lock in players & choose captains →",type="primary",width="stretch",key="players_continue"):
                    st.session_state["sim_players_locked"]=True
                    st.session_state["sim_captain_origin"]="players"
                    st.session_state.pop("sim_captain_setup",None)
                    st.session_state.pop("sim_election_method",None)
                    st.session_state["sim_captain_manual"]=False
                    st.session_state["sim_entry"]="captains"
                    st.rerun()
                if st.button("← Back to simulator choices",key="players_back",width="stretch"):
                    st.session_state["sim_entry"]=None
                    st.rerun()
            with st.expander("Player field options"):
                if st.button("Reset all player ratings",key="players_reset"):
                    st.session_state["roster_confirmed_v3"]={}
                    st.session_state.pop("sim_players_locked",None)
                    st.rerun()
        else:
            active_idx=edit_idx
            saved=roster[active_idx]
            revision=st.session_state.get("roster_revision_v3",0)
            widget_key=f"roster_v4_{active_idx}_{revision}"
            if st.button("← All golfers",key="player_back",width="stretch"):
                st.session_state.pop("roster_edit_v3",None)
                st.rerun()
            with st.container(border=True,key="player_editor"):
                section_heading(saved[0],"Player profile")
                with st.expander("Edit player name"):
                    name=st.text_input("Player name",value=saved[0],key=widget_key+"_name")
                hkey=widget_key+"_hcp"
                st.session_state.setdefault(hkey,int(saved[1]))
                st.markdown("**What is their handicap?**")
                minus,display,plus=st.columns([1,2,1])
                minus.button("− 1",key=widget_key+"_minus",width="stretch",on_click=lambda:st.session_state.update({hkey:max(-10,st.session_state[hkey]-1)}))
                display.markdown(f"<div style='text-align:center;font-size:2rem;font-weight:600;color:#123C2C'>{st.session_state[hkey]}</div>",unsafe_allow_html=True)
                plus.button("+ 1",key=widget_key+"_plus",width="stretch",on_click=lambda:st.session_state.update({hkey:min(54,st.session_state[hkey]+1)}))
                handicap=st.slider("Handicap",min_value=-10,max_value=54,step=1,key=hkey,label_visibility="collapsed")
                st.markdown(f"**Think roughly {72+handicap:g} on a good round at a par-72 course.**")
                st.caption("Handicap reflects scoring potential, not average score. Use your best estimate if they don't have an official handicap.")
                level = st.selectbox("How do they score from hole to hole?", list(CONSISTENCY_LEVELS),
                    index=list(CONSISTENCY_LEVELS).index(saved[2]), key=widget_key+"_level")
                guidance = {
                    "Very steady": "Most holes look alike. Rarely has standout holes or major blow-ups.",
                    "Steady": "Usually scores predictably, with occasional good holes or mistakes.",
                    "Balanced": "A normal mix of good holes, average holes and mistakes.",
                    "Boom or bust": "Can make pars or better, but regularly gives strokes back on blow-up holes.",
                    "Highly unpredictable": "Frequently alternates between excellent holes and major mistakes."
                }
                st.markdown(f"**{guidance[level]}**")
                weights = hole_distribution(("preview",), {"preview": handicap}, "singles",
                                            {"preview": CONSISTENCY_LEVELS[level]})
                # Use the actual returned distribution length, including during cloud hot reloads.
                # Scores are ordered consecutively from the model's minimum relative score.
                score_names = {-2: "Eagle or better", -1: "Birdie", 0: "Par",
                               1: "Bogey", 2: "Double", 3: "Triple"}
                score_values = range(RELATIVE_SCORES[0], RELATIVE_SCORES[0]+len(weights))
                labels = [score_names.get(score, f"+{score}") for score in score_values]
                labels[-1] += " or worse"
                chart = pd.DataFrame([{"Hole score": label, "Chance": 100*prob}
                                      for label, prob in zip(labels, weights)])
                fig = px.bar(chart, x="Hole score", y="Chance", color_discrete_sequence=["#176345"],
                             labels={"Chance":"Chance (%)"})
                fig.update_layout(height=205, margin=dict(l=8,r=8,t=8,b=8), showlegend=False,
                                  paper_bgcolor="#F7F3E9", plot_bgcolor="#F7F3E9",
                                  xaxis=dict(title=None, tickangle=-35), yaxis=dict(title=None, ticksuffix="%"))
                st.plotly_chart(fig, width="stretch", config={"displayModeBar":False})
                st.caption("Modeled hole scoring tendencies, not actual scorecard statistics.")
                with st.expander("How to choose scoring style", expanded=False):
                    st.markdown("Think about individual holes, not your final round score. Two golfers can both shoot 102: one makes pars and blow-up holes, while the other makes mostly bogeys and doubles.")
                    for label, explanation in guidance.items():
                        st.markdown(f"**{label}:** {explanation}")
                    st.caption("Round-to-round consistency is separate and is not currently modeled independently.")
                if st.button("Save player",type="primary",width="stretch",key=widget_key+"_confirm"):
                    cleaned=name.strip()
                    reserved={row[0].casefold() for i,row in roster.items() if i!=active_idx}
                    if not cleaned or cleaned.casefold() in reserved:
                        st.error("Enter a unique, non-empty name.")
                    else:
                        roster[active_idx]=(cleaned,handicap,level)
                        st.session_state.pop("sim_players_locked",None)
                        st.session_state.pop("roster_edit_v3",None)
                        st.rerun()
                if st.button("Cancel edit",width="stretch",key=widget_key+"_cancel"):
                    st.session_state.pop("roster_edit_v3",None)
                    st.rerun()
    if show_setup and entry in ("captains","draft"):
        roster_rows=[roster[i] for i in sorted(roster,key=lambda i:roster[i][1])]
        names=[row[0] for row in roster_rows]
        valid=len(names)==12 and len(set(n.casefold() for n in names))==12 and all(names)
        custom_handicaps={name:h for name,h,_ in roster_rows}
        custom_consistency={name:CONSISTENCY_LEVELS[level] for name,_,level in roster_rows}
        field_signature=repr(roster_rows)
        captain_setup=st.session_state.get("sim_captain_setup")
        if not captain_setup or captain_setup["field"]!=field_signature:
            captain_setup=None
        if entry=="draft" and not captain_setup:
            st.session_state["sim_entry"]="captains"
            st.rerun()
        if entry=="captains":
            with st.container(key="captain_workspace",gap="small"):
                manual=st.session_state.get("sim_captain_manual",False)
                readiness="12 golfers ready · "+("Player ratings locked in" if st.session_state.get("sim_players_locked") else "Using current player ratings")
                if manual and not captain_setup:
                    section_heading("Choose captains","Elect two captains before drafting the teams.")
                    st.caption(readiness)
                if not manual and not captain_setup:
                    st.html('<div class="inv-election-entry"><h2>Who will lead the teams?</h2>'
                            '<p>Choose two captains, then draft the remaining ten golfers into two teams of six.</p>'
                            f'<small>{escape(readiness)}</small></div>')
                    with st.container(key="election_entry_options",gap="small"):
                        for value,title,description,action in (
                            ("simulate","Simulate the election","Simulate all 12 golfers casting two votes each. Review the winners and change either captain before the draft.","Run election →"),
                            ("manual","Pick captains yourself","Choose any two golfers to lead the teams, then lock in your picks.","Choose two golfers →")
                        ):
                            with st.container(key="election_method_"+value):
                                if st.button(f"**{title}**  \n{description}  \n**{action}**",width="stretch",key="election_choose_"+value):
                                    st.session_state["sim_election_method"]=value
                                    st.session_state.pop("sim_draft_preview",None)
                                    if value=="simulate":
                                        st.session_state["sim_captain_setup"]=simulate_captain_election(names,custom_handicaps,field_signature)
                                        st.session_state["sim_captain_manual"]=False
                                    else:
                                        st.session_state["sim_captain_manual"]=True
                                        st.session_state["sim_captain_choices"]={"field":field_signature,"names":[]}
                                    st.session_state["inv_scroll_top"]=True
                                    st.rerun()
                elif manual:
                    selection=st.session_state.get("sim_captain_choices")
                    if not selection or selection["field"]!=field_signature:
                        selection={"field":field_signature,"names":[]}
                        st.session_state["sim_captain_choices"]=selection
                    chosen=selection["names"]
                    st.markdown(f"**{len(chosen)} of 2 captains selected**")
                    st.caption("Tap to select or deselect a golfer."+(" Deselect one to change your choices." if len(chosen)==2 else ""))
                    for start in range(0,len(names),3):
                        cols=st.columns(3,gap="small")
                        for col,idx in zip(cols,range(start,min(start+3,len(names)))):
                            name=names[idx]
                            selected=name in chosen
                            status=("_green" if chosen.index(name)==0 else "_gold") if selected else "_neutral"
                            initials="".join(part[0].upper() for part in name.split()[:2])
                            safe_name="".join("\\"+ch if ch in "\\`*_{}[]()#+-.!|~" else ch for ch in name)
                            label=f"**{initials}**  \n{safe_name}  \n{custom_handicaps[name]:g} HCP"+(" · ✓" if selected else "")
                            with col:
                                with st.container(key=f"captain_tile_{idx}"+status):
                                    if st.button(label,width="stretch",key=f"captain_pick_{idx}"):
                                        if selected:
                                            chosen.remove(name)
                                            st.rerun()
                                        elif len(chosen)<2:
                                            chosen.append(name)
                                            st.rerun()
                                        else:
                                            st.toast("Deselect a captain before choosing another.")
                    if st.button("Lock in captains & draft teams →",type="primary",width="stretch",disabled=len(chosen)!=2,key="sim_confirm_captains"):
                        st.session_state["sim_captain_setup"]={"field":field_signature,"captains":list(chosen),"votes":None,"first":random.choice(["A","B"])}
                        st.session_state.pop("sim_draft_preview",None)
                        st.session_state["sim_captain_manual"]=False
                        st.session_state["sim_entry"]="draft"
                        st.rerun()
                    if st.button("← Back to election options",width="stretch",key="sim_cancel_manual_captains"):
                        st.session_state["sim_captain_manual"]=False
                        st.session_state.pop("sim_captain_choices",None)
                        st.session_state.pop("sim_election_method",None)
                        st.session_state["inv_scroll_top"]=True
                        st.rerun()
                if captain_setup:
                    next_step=("return to your draft" if captain_setup.get("draft_flow",{}).get("first") is not None else "decide who picks first")
                    st.html('<div class="inv-decision-heading"><h2>Are these your captains?</h2>'
                            f'<p>Tap either captain to change your pick, or lock them in to {next_step}.</p></div>')
                    editing_captain=render_captain_picker(captain_setup,names,custom_handicaps)
                    if captain_setup["votes"] is not None:
                        with st.expander("See election results"):
                            st.dataframe(pd.DataFrame([{"Golfer":p,"Votes":n} for p,n in sorted(captain_setup["votes"].items(),key=lambda item:-item[1])]),hide_index=True,width="stretch")
                            st.caption("Each of 12 simulated voters casts two votes using a randomly assigned voting approach. These are not actual ballots.")
                            st.caption("A new election replaces the current captain picks and resets any draft in progress.")
                            if st.button("Run a new election",width="stretch",disabled=editing_captain,key="sim_rerun_election"):
                                st.session_state["sim_captain_setup"]=simulate_captain_election(names,custom_handicaps,field_signature)
                                st.session_state.pop("sim_draft_preview",None)
                                st.session_state.pop("sim_round_work",None)
                                st.rerun()
                    if st.button("Lock in captains →",type="primary",width="stretch",disabled=editing_captain,key="sim_to_draft"):
                        st.session_state["sim_entry"]="draft"
                        st.session_state["inv_scroll_top"]=True
                        st.rerun()
                # The manual selection step has its own back action to the election options.
                # All other captain screens have a single back action to their entry point.
                if not manual or captain_setup:
                    from_players=st.session_state.get("sim_captain_origin")=="players"
                    if st.button("← Back to "+("player field" if from_players else "simulator choices"),key="captains_back",width="stretch"):
                        st.session_state["sim_entry"]="players" if from_players else None
                        st.session_state["inv_scroll_top"]=True
                        st.rerun()
        else:
            selected_captains=captain_setup["captains"]
            name_a,name_b=[f"Team {p}" for p in selected_captains]
            side_names={"A":name_a,"B":name_b}
            flow=captain_setup.setdefault("draft_flow",{"order_method":None,"first":None,"mode":None,"picks":[],"profiles":["Balanced","Balanced"]})
            with st.container(key="draft_workspace",gap="small"):
                def draft_tile(label,description,key,selected=False,disabled=False):
                    with st.container(key="draft_tile_"+key+("_selected" if selected else "_neutral")):
                        return st.button(f"**{label}**  \n{description}",width="stretch",key="draft_action_"+key,disabled=disabled)
                if flow["first"] is None:
                    coin_pending=bool(flow.get("coin_toss"))
                    section_heading("Set the draft order","Tap a team to give its captain the first pick, or flip a coin.")
                    st.caption("✓ Captains locked · 10 picks · Snake draft")
                    left,right=st.columns(2,gap="small")
                    for col,idx,side,color in ((left,0,"A","green"),(right,1,"B","gold")):
                        name=selected_captains[idx]
                        safe_team="".join("\\"+ch if ch in "\\`*_{}[]()#+-.!|~" else ch for ch in side_names[side])
                        with col:
                            if draft_tile(safe_team,f"Captain · {custom_handicaps[name]:g} HCP  \n**Pick first →**","first_"+side+"_"+color,disabled=coin_pending):
                                flow["order_method"]="Choose captain"
                                flow["first"]=side
                                st.session_state["inv_scroll_top"]=True
                                st.rerun()
                    with st.container(key="draft_coin_action"):
                        if st.button("Coin toss in progress…" if coin_pending else "Flip a coin →",width="stretch",key="draft_action_coin",disabled=coin_pending):
                            start_coin_toss(flow)
                            st.rerun()
                    if st.button("← Back to captain selection",width="stretch",key="sim_draft_back",disabled=coin_pending):
                        st.session_state["sim_entry"]="captains"
                        st.session_state["inv_scroll_top"]=True
                        st.rerun()
                    if coin_pending:
                        toss=flow["coin_toss"]
                        # Keep the animation outside the timer fragment so it is not restarted on each tick.
                        st.html(coin_toss_markup(toss["winner"],side_names))
                        if toss["deadline"] is None:
                            toss["deadline"]=time.monotonic()+COIN_TOSS_SECONDS

                        @st.fragment(run_every=.2)
                        def advance_coin_toss():
                            if finish_coin_toss(flow,time.monotonic()):
                                st.session_state["inv_scroll_top"]=True
                                st.rerun()
                        advance_coin_toss()
                elif flow["mode"] is None:
                    st.html('<div class="inv-decision-heading"><h2>Time to build the teams.</h2>'
                            '<p>Ten golfers remain. Choose whether to simulate the draft or make the picks yourself.</p></div>')
                    st.html(draft_order_summary_markup(flow["first"],side_names,flow["order_method"]))
                    st.markdown("#### Choose how to draft")
                    with st.container(key="draft_method_options",gap="small"):
                        if draft_tile("Simulate the draft","The model makes all ten picks for both teams.  \n**Set up simulation →**","auto"):
                            flow["mode"]="Simulate snake draft"
                            st.session_state["inv_scroll_top"]=True
                            st.rerun()
                        if draft_tile("Draft manually","You make all ten picks, taking turns for both captains.  \n**Start manual draft →**","manual"):
                            flow["mode"]="Make the picks yourself"
                            st.session_state["inv_scroll_top"]=True
                            st.rerun()
                    if st.button("← Back to draft order",width="stretch",key="draft_mode_back"):
                        flow.update({"first":None,"order_method":None,"picks":[]})
                        st.session_state["inv_scroll_top"]=True
                        st.rerun()
                else:
                    draft_first=flow["first"]
                    other="B" if draft_first=="A" else "A"
                    order=[(draft_first,other,other,draft_first)[i%4] for i in range(10)]
                    mode=flow["mode"]
                    picks=flow["picks"]
                    def current_teams(pick_list):
                        result={"A":[selected_captains[0]],"B":[selected_captains[1]]}
                        for side,pick in zip(order,pick_list):
                            result[side].append(pick)
                        return result
                    if len(picks)==10 and "commentary_seed" not in flow:
                        flow["commentary_seed"]=random.SystemRandom().randrange(2**32)
                    def start_draft_reveal():
                        flow["reveal"]={"index":0,"playing":True,"deadline":None,"remaining":7.0,"phase_remaining":7.0,"deadline_epoch_ms":0}
                    if flow.get("reveal") and len(picks)==10:
                        section_heading("The Invitational draft","Ten picks. Two captains. Plenty to argue about.")
                        commentary=original_draft_commentary(flow,order,selected_captains,custom_handicaps,custom_consistency,mode=="Simulate snake draft")
                        @st.fragment(run_every=0.5)
                        def draft_reveal():
                            reveal=flow["reveal"]
                            duration=7.0
                            i=reveal["index"]
                            now=time.monotonic()
                            reveal.setdefault("remaining",duration)
                            reveal.setdefault("phase_remaining",reveal["remaining"])
                            reveal.setdefault("deadline_epoch_ms",0)
                            def begin_phase(left,playing):
                                reveal["remaining"]=left
                                reveal["phase_remaining"]=left
                                reveal["playing"]=playing
                                reveal["deadline"]=time.monotonic()+left if playing else None
                                reveal["deadline_epoch_ms"]=int((time.time()+left)*1000) if playing else 0
                            if reveal["playing"]:
                                if reveal["deadline"] is None or not reveal["deadline_epoch_ms"]:
                                    begin_phase(reveal["remaining"],True)
                                if now>=reveal["deadline"]:
                                    if i<9:
                                        i+=1
                                        reveal["index"]=i
                                        begin_phase(duration,True)
                                    else:
                                        begin_phase(0.0,False)
                                if reveal["playing"]:
                                    reveal["remaining"]=max(0.0,min(duration,reveal["deadline"]-time.monotonic()))
                            remaining=reveal["remaining"]
                            pick=picks[i]
                            side=order[i]
                            roster_now=current_teams(picks[:i+1])
                            # Identical srcdoc on every ordinary tick: the iframe and
                            # its requestAnimationFrame timeline survive rerenders.
                            draft_clock_component(draft_clock_markup(pick,side_names[side],custom_handicaps[pick],i,side,
                                reveal["playing"],reveal["phase_remaining"],reveal["deadline_epoch_ms"]),height=155,scrolling=False)
                            st.markdown(f'<div class="inv-draft-commentary"><small>CLUBHOUSE COMMENTARY</small><p>{escape(commentary[i])}</p></div>',unsafe_allow_html=True)
                            st.progress((i+1)/10)
                            def toggle_draft_clock():
                                if reveal["playing"]:
                                    left=max(0.0,min(duration,(reveal["deadline"] or time.monotonic())-time.monotonic()))
                                    begin_phase(left,False)
                                else:
                                    begin_phase(reveal["remaining"],True)
                            def next_draft_pick():
                                reveal["index"]=min(9,reveal["index"]+1)
                                begin_phase(duration,reveal["playing"])
                            if i<9 or remaining>0:
                                left,right=st.columns(2,gap="small")
                                left.button("Pause" if reveal["playing"] else "Resume",width="stretch",key="draft_play_pause",on_click=toggle_draft_clock)
                                right.button("Next pick →",width="stretch",key="draft_next_pick",disabled=i==9,on_click=next_draft_pick)
                            if st.button("View final rosters →" if i==9 else "Skip to final rosters →",type="primary",width="stretch",key="draft_end_reveal"):
                                flow.pop("reveal",None)
                                st.rerun()
                            st.markdown(team_cards_html(roster_now["A"],roster_now["B"],selected_captains,custom_handicaps),unsafe_allow_html=True)
                        draft_reveal()

                    elif mode=="Simulate snake draft" and not picks:
                        st.html(f'<div class="inv-draft-setup-header"><h2>Simulated draft</h2><p>10 picks · Snake draft</p>'
                                f'<div class="inv-draft-setup-first"><span>✓ FIRST PICK</span>'
                                f'<strong>{escape(side_names[draft_first])}</strong></div></div>')
                        with st.expander("Captain strategies (optional)"):
                            left,right=st.columns(2,gap="small")
                            for col,idx in ((left,0),(right,1)):
                                profile=col.selectbox(side_names["AB"[idx]],PROFILE_NAMES,index=PROFILE_NAMES.index(flow["profiles"][idx]),key="draft_profile_"+repr(selected_captains)+str(idx))
                                flow["profiles"][idx]=profile
                            st.caption("Captains weigh expected points and scoring risk. These are model strategies, not personality predictions.")
                        st.html('<div class="inv-draft-view-head"><strong>Choose how to view the draft</strong>'
                                '<span>Both options use the same simulation model.</span></div>')
                        with st.container(key="draft_view_options",gap="small"):
                            watch=draft_tile("Watch the draft","See all ten picks in order with clubhouse commentary.  \n**Start draft →**","watch")
                            quick=draft_tile("Quick simulation","Skip the reveal and see the final rosters immediately.  \n**View final teams →**","quick")
                        if watch or quick:
                            with st.spinner("Captains are making their picks…"):
                                teams,_=snake_team_draft(selected_captains,custom_handicaps,first=draft_first,consistency=custom_consistency,strategy_a=DEFAULT_STRATEGY_PROFILES[flow["profiles"][0]],strategy_b=DEFAULT_STRATEGY_PROFILES[flow["profiles"][1]])
                                positions={"A":1,"B":1}
                                sequence=[]
                                for side in order:
                                    sequence.append(teams[0 if side=="A" else 1][positions[side]])
                                    positions[side]+=1
                            picks.extend(sequence)
                            if watch:
                                start_draft_reveal()
                            st.rerun()
                    elif mode=="Make the picks yourself" and len(picks)<10:
                        turn=order[len(picks)]
                        section_heading(f"Pick {len(picks)+1} of 10 · {side_names[turn]}","Tap a golfer, then confirm the pick.")
                        st.progress(len(picks)/10)
                        drafted=current_teams(picks)
                        show_team_cards(drafted["A"],drafted["B"],selected_captains,custom_handicaps)
                        remaining=[p for p in names if p not in selected_captains and p not in picks]
                        for start in range(0,len(remaining),3):
                            cols=st.columns(3,gap="small")
                            for col,p in zip(cols,remaining[start:start+3]):
                                with col:
                                    if draft_tile(p,f"{custom_handicaps[p]:g} HCP","player_"+str(names.index(p)),flow.get("choice")==p):
                                        flow["choice"]=p
                                        st.rerun()
                        choice=flow.get("choice")
                        if st.button(f"Draft {choice}" if choice in remaining else "Confirm pick",type="primary",width="stretch",disabled=choice not in remaining,key="sim_make_pick"):
                            picks.append(choice)
                            flow.pop("choice",None)
                            st.rerun()
                        if picks and st.button("Undo last pick",width="stretch",key="sim_undo_draft"):
                            flow["choice"]=picks.pop()
                            st.rerun()
                    if len(picks)==10 and not flow.get("reveal"):
                        st.html('<div class="inv-decision-heading"><h2>Lock in your teams</h2>'
                                '<p>Keep the teams as they are, or tap a golfer on each team to swap them. Captains stay locked. When you’re ready, lock in both teams to review the matchups.</p></div>')
                        roster_picks=render_inline_draft_rosters(flow,order,selected_captains,names,custom_handicaps,side_names)
                        drafted=current_teams(roster_picks)
                        if roster_picks!=picks:
                            st.caption("Custom rosters · Original draft history preserved.")
                        with st.expander("Draft history & replay",expanded=bool(flow.get("roster_replay"))):
                            notes=original_draft_commentary(flow,order,selected_captains,custom_handicaps,custom_consistency,mode=="Simulate snake draft")
                            if flow.get("roster_replay"):
                                render_roster_replay(flow,order,custom_handicaps,side_names,notes)
                            else:
                                st.button("Watch draft replay",width="stretch",key="draft_replay",on_click=start_roster_replay,args=(flow,))
                            if roster_picks!=picks:
                                st.caption("The replay shows the original ten picks, before your roster swaps.")
                            for i,(side,pick) in enumerate(zip(order,picks),1):
                                st.markdown(f"**{i}. {side_names[side]}** — {pick} · {custom_handicaps[pick]:g} HCP")
                                st.write(notes[i-1])
                            st.caption("Simulated captains rank the remaining field by scoring strength and risk. The commentary describes the sequence, not a full counter-draft strategy.")
                        if valid and st.button("Lock in teams & review matchups →",type="primary",width="stretch",disabled=flow.get("roster_selected") is not None,key="generate_tournament"):
                            profile_a,profile_b=flow["profiles"]
                            settings={"handicaps":custom_handicaps.copy(),"consistency":custom_consistency.copy(),
                                "captains":list(selected_captains),"draft_first":draft_first,"profile_a":profile_a,"profile_b":profile_b}
                            debug={}
                            with st.spinner("Selecting partnerships and opponents…"):
                                proposed,_,_,_=solve_round_pairings(drafted["A"],drafted["B"],custom_handicaps,
                                    consistency=custom_consistency,strategy=DEFAULT_STRATEGY_PROFILES[profile_a],
                                    strategy_b=DEFAULT_STRATEGY_PROFILES[profile_b],decision_debug=debug,select_only=True)
                            st.session_state["sim_round_work"]={"settings":settings,"teams":[list(drafted["A"]),list(drafted["B"])],"pairs":proposed,"debug":debug,"id":st.session_state.get("sim_work_id",0)+1}
                            st.session_state["sim_work_id"]=st.session_state["sim_round_work"]["id"]
                            flow.pop("roster_replay",None)
                            st.session_state["sim_entry"]="pairings"
                            st.session_state["inv_scroll_top"]=True
                            st.rerun()
                        if st.button("Reset draft",width="stretch",key="sim_reset_draft"):
                            reset_completed_draft(flow)
                            st.session_state["inv_scroll_top"]=True
                            st.rerun()
                    if len(picks)<10 and not flow.get("reveal") and st.button("← Change drafting method",width="stretch",key="draft_execution_back"):
                        reset_completed_draft(flow)
                        st.session_state["inv_scroll_top"]=True
                        st.rerun()

    if show_setup and entry in ("pairings","singles_intro","singles"):
        work=st.session_state.get("sim_round_work")
        if not work:
            st.session_state["sim_entry"]="draft"
            st.rerun()
        settings=work["settings"]
        h,c=settings["handicaps"],settings["consistency"]
        ta,tb=work["teams"]
        ca,cb=settings["captains"]
        name_a,name_b=f"Team {ca}",f"Team {cb}"
        sides={"A":name_a,"B":name_b}
        wk=str(work["id"])
        if entry=="pairings":
            recommended_pairs=[(tuple(a),tuple(b)) for a,b in work["pairs"]]
            editor=work.setdefault("team_pair_editor",{"pairs":list(recommended_pairs),"selected":None,"history":[]})
            pairs=editor["pairs"]
            mode="Captain recommendations" if pairs==recommended_pairs else "Edit matchups"
            st.html('<div class="inv-swap-heading"><small>ROUNDS 1 &amp; 2</small><h2>Team matchups</h2><p>Partners and opponents stay together for both rounds.</p></div>')
            st.caption("Captain-recommended lineup" if mode=="Captain recommendations" else "Custom lineup")
            render_inline_matchups(editor,ta,tb,h,c,name_a,name_b,wk+"_team",2,[f"MATCH {i}" for i in range(1,4)],recommended_pairs)
            with st.expander("Review drafted teams"):
                show_team_cards(ta,tb,settings["captains"],h)
            st.caption("Projected points are for both rounds combined (18 available per matchup).")
            if mode=="Captain recommendations":
                with st.expander("Why these matchups?"):
                    st.caption("A little clubhouse commentary on the simulated picks.")
                    remaining={"A":list(ta),"B":list(tb)}
                    captains_by_side={"A":ca,"B":cb}
                    initiative=work.get("debug",{}).get("initiative","A")
                    for i,(a,b) in enumerate(pairs):
                        first=initiative if i%2==0 else ("B" if initiative=="A" else "A")
                        second="B" if first=="A" else "A"
                        chosen={"A":a,"B":b}
                        p,q=chosen[first],chosen[second]
                        captain, rival=captains_by_side[first],captains_by_side[second]
                        def pair_words(pair, skipper):
                            if skipper in pair:
                                return "himself and "+next(x for x in pair if x!=skipper)
                            return " and ".join(pair)
                        p_name,q_name=pair_words(p,captain),pair_words(q,rival)
                        strongest=lambda side,pair: sum(h[x] for x in pair)==sum(sorted(h[x] for x in remaining[side])[:2])
                        st.markdown(f"**Match {i+1} · {captain} picks first**")
                        if len(remaining[first])==2:
                            st.write(f"Well, the luxury of choice is gone. {' and '.join(a)} get {' and '.join(b)} for both rounds. No more hiding anyone. Eighteen points are still on the table.")
                        else:
                            if strongest(first,p):
                                if i==0:
                                    lead=f"{captain} comes out swinging, putting {p_name} together for Rounds 1 and 2. That's his lowest-handicap pairing — meaning his two best golfers, for those of you who think a 30 handicap is a compliment. Now {rival} has a decision to make: burn his best remaining players here or send out a weaker pair and hope they don't get absolutely cooked."
                                else:
                                    lead=f"{captain} isn't getting cute here. He sends out {p_name}, his two best golfers still available. Yes, lower handicaps are better. Keep up. Let's see if {rival} has an answer."
                            else:
                                if i==0:
                                    lead=f"{captain} goes with {p_name} instead of just throwing his two best golfers (by handicap) together. A little faith in this partnership to survive whatever {rival} throws at it. Bold move — especially with two rounds on the line."
                                else:
                                    lead=f"{captain} goes with {p_name}. Not the obvious pairing of his two best remaining golfers, but the simulator likes their chances against a tough opponent. Time to see whether that's clever or just asking for trouble."
                            if strongest(second,q):
                                response=f"{rival} isn't taking the bait. He answers with {q_name}, his two best golfers still available. Apparently nobody is interested in giving away free points."
                            else:
                                response=f"{rival} answers with {q_name} instead of spending his two best remaining golfers here. The simulator likes this counter. If it works, great. If not, good luck explaining that one at lunch."
                            st.write(lead+" "+response)
                        scr=matchup_statistics(p,q,h,"scramble",c)
                        alt=matchup_statistics(p,q,h,"alt",c)
                        projected=9+(scr["exp_margin"]+alt["exp_margin"])/2
                        gap=abs(projected-9)
                        if gap<.75:
                            outlook="On paper, this one's a dogfight. Neither side should be counting its points yet."
                        else:
                            favorite=captain if projected>9 else rival
                            underdog=rival if projected>9 else captain
                            if gap>=3:
                                outlook=f"On paper, Team {favorite} has a serious edge here. Team {underdog} might want to bring its A-game. And a short memory."
                            elif gap>=1.5:
                                outlook=f"The numbers favor Team {favorite}, but Team {underdog} has two rounds to make that prediction look stupid."
                            else:
                                outlook=f"Team {favorite} has a slight edge on paper. Hardly enough to start talking trash. Not that it'll stop anyone."
                        st.caption(outlook)
                        for side in ("A","B"):
                            remaining[side]=[x for x in remaining[side] if x not in chosen[side]]
                    st.caption("Just simulated strategy and friendly trash talk — not actual captain intentions. The engine evaluates one matchup at a time.")
                    debug=work["debug"].get("first_match")
                    if debug and st.checkbox("Show underlying decision math",key="sim_pair_math_"+wk):
                        st.dataframe(format_debug_df(pd.DataFrame(debug["A_candidates_top3"])),hide_index=True,width="stretch")
                        st.dataframe(format_debug_df(pd.DataFrame(debug["B_best_response_top3"])),hide_index=True,width="stretch")
            if st.button("Play scramble & alternate shot →",type="primary",width="stretch",key="sim_play_team_rounds"):
                validate_team_matchups(ta,tb,pairs,2)
                with st.spinner("Playing the first 18 holes…"):
                    a,b,holes=play_locked_matchups(pairs,h,"scramble",c)
                    work["r1"]=(pairs,a,b,holes)
                    a,b,holes=play_locked_matchups(pairs,h,"alt",c)
                    work["r2"]=(pairs,a,b,holes)
                work["leader"]=result_for_scores(work["r1"][1]+work["r2"][1],work["r1"][2]+work["r2"][2])
                work["tie_first"]=random.choice(["A","B"])
                work["played_pairs"]=pairs
                for key in ("singles_modes","singles_editors","singles_inline_editors","comeback_analysis","singles_first"):
                    work.pop(key,None)
                for location in ("intro","editor"):
                    st.session_state.pop(f"sim_singles_first_{location}_{wk}",None)
                work["played_debug"]=work["debug"] if mode=="Captain recommendations" else {}
                st.session_state["sim_entry"]="singles_intro"
                st.session_state["inv_scroll_top"]=True
                st.rerun()
            if st.button("← Back to team draft",width="stretch",key="sim_pair_back"):
                st.session_state["sim_entry"]="draft"
                st.rerun()
        elif entry=="singles_intro":
            r1,r2=work["r1"],work["r2"]
            st.html(round3_stage_markup(r1,r2,sides))
            st.markdown("#### Singles draft order")
            choose_singles_first(work,sides,wk,"intro")
            if st.button("Set singles matchups →",type="primary",width="stretch",key="sim_to_singles_matchups"):
                st.session_state.pop(f"sim_singles_first_editor_{wk}",None)
                st.session_state["sim_entry"]="singles"
                st.session_state["inv_scroll_top"]=True
                st.rerun()
            with st.expander("Review the first two rounds"):
                for title,round_data in (("Scramble",r1),("Alternate shot",r2)):
                    st.markdown(f"**{title}**")
                    for match in round_data[3]:
                        pa,pb=tournament_points_from_hole_scorecard(match["hole_scorecard"])
                        st.write(f"{' & '.join(match['pair_a'])} vs {' & '.join(match['pair_b'])} · {pa:g}–{pb:g}")
                if not work.get("from_results") and st.button("Change team matchups (replays Rounds 1 & 2)",width="stretch",key="sim_intro_team_back"):
                    st.session_state["sim_entry"]="pairings"
                    st.session_state["inv_scroll_top"]=True
                    st.rerun()
        else:
            r1,r2=work["r1"],work["r2"]
            score_a,score_b=r1[1]+r2[1],r1[2]+r2[2]
            leader=work["leader"]
            st.html('<div class="inv-swap-heading"><small>ROUND 3 · 54 POINTS REMAIN</small><h2>Singles matchups</h2></div>')
            st.html('<div class="inv-round3-strip">'+round3_score_grid(score_a,score_b,sides)+'</div>')
            if st.button("← Round 3 overview",width="stretch",key="sim_singles_overview"):
                st.session_state.pop(f"sim_singles_first_intro_{wk}",None)
                st.session_state["sim_entry"]="singles_intro"
                st.session_state["inv_scroll_top"]=True
                st.rerun()
            if leader=="TIE":
                first=work["tie_first"]
                st.caption(f"First pick · {sides[first]} won the simulated coin flip")
            else:
                first=st.session_state.get(f"sim_singles_first_editor_{wk}",work.get("singles_first",work.get("previous_first",leader)))
                with st.expander(f"First pick · {sides[first]} (change)"):
                    first=choose_singles_first(work,sides,wk,"editor")
            other="B" if first=="A" else "A"
            order=[(first,other,other,first)[i%4] for i in range(6)]
            recommended=snake_draft_singles_matchups(ta,tb,h,first,c)
            recommended_pairs=[((a,),(b,)) for a,b in recommended]
            comeback=work.get("comeback_analysis")
            editors=work.setdefault("singles_inline_editors",{})
            initial_matches=work.get("previous_matches") if first==work.get("previous_first") else None
            initial_pairs=[((a,),(b,)) for a,b in initial_matches] if initial_matches else list(recommended_pairs)
            editor=editors.setdefault(first,{"pairs":initial_pairs,"selected":None,"history":[]})
            pairs=editor["pairs"]
            matches=[(a[0],b[0]) for a,b in pairs]
            mode="Captain recommendations" if pairs==recommended_pairs else "Custom lineup"
            if pairs==initial_pairs and initial_matches and pairs!=recommended_pairs:
                mode="Keep previous matchups"
            if comeback and comeback["first"]==first and matches==list(comeback["result"]["best"]["pairs"]) and mode!="Captain recommendations":
                mode="Optimized comeback lineup"
            complete=len(matches)==6
            if complete:
                odds=outcome_odds([((a,),(b,),"singles") for a,b in matches],h,c,score_a,score_b)
                st.html(round3_projected_markup(odds,sides))
            st.caption({"Captain recommendations":"Captain-recommended lineup","Keep previous matchups":"Previously saved lineup","Optimized comeback lineup":"Optimized comeback lineup"}.get(mode,"Custom lineup"))
            render_inline_matchups(editor,ta,tb,h,c,name_a,name_b,wk+"_singles_"+first,1,[f"PICK {i+1} · {sides[side]}" for i,side in enumerate(order)],recommended_pairs)
            if complete:
                rows=[]
                for i,((a,b),side) in enumerate(zip(matches,order),1):
                    stats=matchup_statistics((a,),(b,),h,"singles",c)
                    rows.append({"Pick":i,"Selecting captain":sides[side],name_a:a,name_b:b,"Expected "+name_a:(9+stats["exp_margin"])/2})
                with st.expander("Why these singles picks?"):
                    st.caption("Six head-to-heads, 54 points up for grabs. Here's the clubhouse version.")
                    captains_by_side={"A":ca,"B":cb}
                    remaining={"A":list(ta),"B":list(tb)}
                    if mode!="Captain recommendations":
                        st.caption("We're assessing this proposed or saved lineup, not claiming that the model drafted it pick by pick.")
                    for i,((a,b),side) in enumerate(zip(matches,order),1):
                        opponent_side="B" if side=="A" else "A"
                        captain,rival=captains_by_side[side],captains_by_side[opponent_side]
                        own,opp=(a,b) if side=="A" else (b,a)
                        own_word="himself" if own==captain else own
                        opp_word=rival+" himself" if opp==rival else opp
                        margin=matchup_statistics((own,),(opp,),h,"singles",c)["exp_margin"]
                        best_hcp=h[own]==min(h[p] for p in remaining[side])
                        worst_hcp=h[opp]==max(h[p] for p in remaining[opponent_side])
                        st.markdown(f"**Pick {i} · {captain} on the clock**")
                        if len(remaining[side])==1:
                            lead=f"That leaves {a} against {b}. The drafting is over, the excuses can begin. Nine points are still up for grabs."
                        elif mode!="Captain recommendations":
                            lead=f"This lineup puts {own} against {opp}. "
                            if best_hcp and worst_hcp:
                                lead+="That's the best available handicap on one side against the highest on the other. Subtle as a brick."
                            else:
                                lead+="Not necessarily the captain's first choice, but that's the point of experimenting."
                        elif best_hcp and worst_hcp:
                            lead=f"{captain} sends out {own_word}, his best remaining golfer by handicap, against {opp_word}, {rival}'s highest-handicap player still available. Yes, lower is better. Keep up. No prizes for being polite here."
                        elif best_hcp:
                            lead=f"{captain} puts {own_word} against {opp_word}. He's spending his best remaining golfer here — the simulator thinks this is where he can do the most damage right now."
                        elif worst_hcp:
                            lead=f"{captain} sends {own_word} after {opp_word}, the highest handicap {rival} has left. The model likes this chance to steal points without burning the lowest handicap on his own team."
                        else:
                            lead=f"{captain} puts {own_word} against {opp_word}. Not necessarily the obvious choice by handicap, but the simulator thinks this offers the biggest immediate points advantage. Let's see if it looks as clever after nine holes."
                        if abs(margin)<.75:
                            outlook="On paper this one's a dogfight. Anyone already counting nine points needs to put the drink down."
                        elif margin>=3:
                            outlook=f"Team {captain} is heavily favored here. Team {rival} might want to bring its A-game and a short memory."
                        elif margin>0:
                            outlook=f"Team {captain} has the edge, but {opp} has nine holes to make the computer look stupid."
                        elif margin<=-3:
                            outlook=f"Team {captain} is staring at a rough matchup on paper. Good luck explaining that one at the bar."
                        else:
                            outlook=f"The numbers favor Team {rival}. Still, nobody wins points on a spreadsheet."
                        st.write(lead+" "+outlook)
                        remaining["A"].remove(a)
                        remaining["B"].remove(b)
                    st.caption("The default captain picks the available head-to-head with the biggest immediate expected points advantage. It does not plan the entire draft. Commentary is friendly trash talk, not a claim about anyone's real intentions.")
                    if st.checkbox("Show underlying matchup numbers",key="singles_math_"+wk+first):
                        st.dataframe(pd.DataFrame(rows).round(2),hide_index=True,width="stretch")
                target="B" if score_a>score_b else "A" if score_b>score_a else st.radio("Which captain should we help?",["A","B"],format_func=lambda side:sides[side],horizontal=True,key="comeback_target_"+wk)
                target_name=sides[target]
                win_key=target.lower()+"_win"
                points_key=target.lower()+"_points"
                section_heading(f"Find a path to victory · {target_name}","Compare alternative head-to-head lineups without touching the first two rounds.")
                if st.button("Find best matchups & run 100 simulations",type="secondary",width="stretch",key="run_comeback_"+wk+first):
                    with st.spinner("Checking all 720 lineups and simulating singles…"):
                        result=singles_comeback_analysis(ta,tb,h,c,score_a,score_b,matches,target,trials=100,seed=random.randrange(2**32))
                    work["comeback_analysis"]={"first":first,"result":result}
                    st.rerun()
                if comeback and comeback["first"]==first and comeback["result"]["target"]==target:
                    result=comeback["result"]
                    current,best=result["current"],result["best"]
                    st.markdown(f"**Best theoretical lineup for {target_name}**")
                    left,right=st.columns(2)
                    left.metric("Starting lineup",f"{100*current['odds'][win_key]:.2f}%")
                    right.metric("Best lineup",f"{100*best['odds'][win_key]:.2f}%")
                    st.caption(f"Win probability ranked across all {result['count']} possible fixed lineups. Starting lineup is the one selected when you ran the analysis.")
                    if best["odds"][win_key] <= current["odds"][win_key]+1e-10:
                        st.write("The current pairings already give this team its best projected chance of winning. No miracle hiding in the draft order.")
                    else:
                        st.write(f"Switching the head-to-heads raises the projected win chance by {100*(best['odds'][win_key]-current['odds'][win_key]):.2f} percentage points.")
                    for a,b in best["pairs"]:
                        st.markdown(f'<div class="inv-matchup inv-team-matchup"><div><div class="inv-pair-side green"><small>{escape(name_a)}</small><strong>{escape(a)}</strong></div><span>VS</span><div class="inv-pair-side gold"><small>{escape(name_b)}</small><strong>{escape(b)}</strong></div></div></div>',unsafe_allow_html=True)
                    st.markdown("**100 simulated singles rounds per lineup**")
                    st.dataframe(pd.DataFrame([{"Lineup":"Starting","Wins":current["wins"],"Ties":current["ties"],"Losses":current["losses"]},
                        {"Lineup":"Best","Wins":best["wins"],"Ties":best["ties"],"Losses":best["losses"]}]),hide_index=True,width="stretch")
                    st.caption("With a rare comeback, zero wins in 100 trials is possible even with a nonzero win probability. The more precise model odds, not the noisy sample counts, determine the ranking.")
                    st.caption("This is a theoretical best fixed lineup. The other captain controls their snake-draft turns, so this lineup is not guaranteed to be achievable unilaterally.")
                    def apply_comeback():
                        new_pairs=[((a,),(b,)) for a,b in best["pairs"]]
                        validate_team_matchups(ta,tb,new_pairs,1)
                        if editor["pairs"]!=new_pairs:
                            editor["history"].append(list(editor["pairs"]))
                        editor.update({"pairs":new_pairs,"selected":None})
                    st.button("Use this lineup for singles →",type="primary",width="stretch",key="apply_comeback_"+wk+first,on_click=apply_comeback)
                if existing:
                    st.caption("Completing singles replaces the saved baseline and resets its saved comparison runs.")
                if st.button("Play singles & finish tournament →",type="primary",width="stretch",key="sim_finish_singles"):
                    with st.spinner("Playing the final nine holes…"):
                        data=finish_saved_singles(settings,(ta,tb),r1,r2,matches,first,work.get("played_debug",work.get("debug")))
                    st.session_state["scenario_version"]=st.session_state.get("scenario_version",0)+1
                    st.session_state["baseline_scenario"]={"settings":settings,"data":data}
                    st.session_state["analysis_runs"]=[]
                    st.session_state.pop("balance_result",None)
                    st.session_state["sim_show_setup"]=False
                    st.session_state["sim_entry"]="results"
                    st.session_state["inv_scroll_top"]=True
                    st.rerun()
    baseline = st.session_state.get("baseline_scenario")
    if baseline and not show_setup:
        data = baseline["data"]
        name_a, name_b = [f"Team {p}" for p in data["captains"]]
        final_a,final_b=data["final"]
        winner_name = {"Team A": name_a, "Team B": name_b}.get(data["winner"], data["winner"])
        result_text="All square · 54–54" if final_a==final_b else f"{winner_name} wins by {abs(final_a-final_b):g} points"
        st.html(f'<div class="inv-results-heading"><small>THE INVITATIONAL · 2027</small><h2>Tournament results</h2><p>27 holes complete · 108 points contested</p></div><div class="inv-results-winner">{escape(result_text)}</div><div class="inv-live-score inv-final-score"><div><small>{escape(name_a)}</small><strong>{final_a:g}</strong><small>{"WINNER" if final_a>final_b else "FINAL SCORE"}</small></div><div><small>{escape(name_b)}</small><strong>{final_b:g}</strong><small>{"WINNER" if final_b>final_a else "FINAL SCORE"}</small></div></div>')
        with st.container(key="result_round_table",border=True,gap="small"):
            st.html('<div class="inv-results-round-title"><strong>ROUND BY ROUND</strong><small>Tap a round to view its hole-by-hole scorecards.</small></div>')
            for key,label,card_idx in RESULT_ROUNDS:
                pa,pb=data[key][1:3]
                with st.container(key="result_round_row_"+key):
                    if st.button(f"**{pa:g}**  \n*{label}*  \n**{pb:g}**",width="stretch",key="result_scorecard_"+key):
                        version=st.session_state.get("scenario_version",0)
                        # Open on the scorecard itself, even after previously viewing captain reasoning.
                        st.session_state.pop(f"result_card_view_{version}_{key}",None)
                        st.session_state.pop(f"result_card_match_{version}_{key}",None)
                        open_result_round_scorecard(data,key,label,card_idx,name_a,name_b,version)
        st.html(result_leaderboard_markup(data,baseline["settings"]["handicaps"]))
        st.caption("Tournament saved · Explore a different strategy without changing the original scores.")
        st.markdown("#### What's next?")
        for tab,title,desc in (("Teams","Compare teams","Test different rosters and player assumptions."),("War Room","Captain’s War Room","Scout players, practice drafts and plan matchups."),("Balance","Tournament balance","Simulate many tournaments to explore competitiveness.")):
            with st.container(key="result_destination_"+tab.replace(" ","_")):
                st.button(f"**{title} →**  \n{desc}",key="result_go_"+tab,width="stretch",on_click=go_to_tab,args=(tab,))
        st.markdown("#### Review the tournament")
        if st.button("Revisit Round 3 · Change singles matchups →",type="primary",width="stretch",key="sim_revisit_singles"):
            next_id=st.session_state.get("sim_work_id",0)+1
            st.session_state["sim_work_id"]=next_id
            st.session_state["sim_round_work"]={"id":next_id,"settings":copy.deepcopy(baseline["settings"]),
                "teams":[list(data["team_a"]),list(data["team_b"])],"r1":copy.deepcopy(data["r1"]),"r2":copy.deepcopy(data["r2"]),
                "leader":data["round2_leader"],"tie_first":data["round3_first_picker"],
                "previous_matches":list(data["r3"][3]),"previous_first":data["round3_first_picker"],"debug":data.get("decision_debug",{}).get("r1",{}),"from_results":True}
            st.session_state["sim_round_work"]["settings"]["captains"]=list(data["captains"])
            st.session_state["sim_show_setup"]=True
            st.session_state["sim_entry"]="singles"
            st.session_state["inv_scroll_top"]=True
            st.rerun()
        if st.button("Start a new tournament",key="sim_edit_setup",width="stretch"):
            st.session_state["sim_show_setup"]=True
            st.session_state["sim_entry"]=None
            st.session_state["inv_scroll_top"]=True
            st.rerun()

baseline = st.session_state.get("baseline_scenario")
with analysis:
    st.subheader("Test your teams")
    st.write("Start with the saved tournament, then change one or more assumptions. Compare experiments without altering your original scenario.")
    if not baseline:
        st.info("Generate a tournament in the first tab to get started.")
    else:
        settings, data = baseline["settings"], baseline["data"]
        v = str(st.session_state.get("scenario_version", 0))
        h = settings["handicaps"].copy()
        c = settings["consistency"].copy()
        names = list(h)
        section_heading("1 · Choose your teams", "Start with the saved teams or construct different rosters.")
        with st.expander("Optional · Adjust player skill or scoring style"):
            reverse_levels = {value: label for label, value in CONSISTENCY_LEVELS.items()}
            edited = st.data_editor(pd.DataFrame([{"Player": p, "Handicap": float(h[p]),
                "Consistency": reverse_levels.get(c[p], "Balanced")} for p in names]),
                disabled=["Player"], hide_index=True, num_rows="fixed", width="stretch",
                key="analysis_players_" + v,
                column_config={"Handicap": st.column_config.NumberColumn("Handicap", min_value=-10.0, max_value=54.0, step=0.1, required=True),
                    "Consistency": st.column_config.SelectboxColumn("Scoring style", options=list(CONSISTENCY_LEVELS), required=True)})
            valid_players = edited["Handicap"].notna().all() and edited["Consistency"].isin(CONSISTENCY_LEVELS).all()
            if valid_players:
                h = dict(zip(names, edited["Handicap"]))
                c = {p: CONSISTENCY_LEVELS[level] for p, level in zip(names, edited["Consistency"])}
        mode = st.radio("Team construction", ["Keep baseline teams", "Redraft with selected captains", "Build teams manually"], key="analysis_mode_" + v)
        left, right = st.columns(2)
        if mode == "Keep baseline teams":
            captains = list(data["captains"])
            teams = (list(data["team_a"]), list(data["team_b"]))
        else:
            ca = left.selectbox("Captain A", names, index=names.index(data["captains"][0]), key="analysis_ca_"+v)
            other_names = [p for p in names if p != ca]
            cb = right.selectbox("Captain B", other_names, index=other_names.index(data["captains"][1]) if data["captains"][1] in other_names else 0, key="analysis_cb_"+v+ca)
            captains = [ca, cb]
            teams = None
        section_heading("2 · Captain approach", "Keep the defaults or change how each captain makes decisions.")
        left, right = st.columns(2)
        a_profile = left.selectbox(f"Team {captains[0]} strategy", PROFILE_NAMES, index=PROFILE_NAMES.index(settings["profile_a"]), key="analysis_a_"+v)
        b_profile = right.selectbox(f"Team {captains[1]} strategy", PROFILE_NAMES, index=PROFILE_NAMES.index(settings["profile_b"]), key="analysis_b_"+v)
        wa, wb = DEFAULT_STRATEGY_PROFILES[a_profile].copy(), DEFAULT_STRATEGY_PROFILES[b_profile].copy()
        st.caption("Conservative prioritizes lower scoring risk; aggressive tolerates more risk in pursuit of expected points. Both are rational heuristics, not predictions of personality.")
        with st.expander("Customize how each captain makes decisions"):
            st.caption("Start with the selected captain strategy, then customize what matters most. These choices affect drafting and team-round matchup selection, not how golfers actually score.")
            risk_choices = {
                "Use captain strategy": (None, "Keep the risk preference from the selected strategy."),
                "Embrace the gamble": (0.0, "Don't penalize unpredictable scoring when comparing options."),
                "Take some chances": (0.4, "Accept more scoring swings for opportunities to gain points."),
                "Balance risk and reward": (0.85, "Give scoring reliability and potential both a say."),
                "Prefer steady play": (1.25, "Favor more predictable scoring when comparing options."),
                "Minimize surprises": (3.0, "Put much greater emphasis on scoring reliability."),
            }
            point_choices = {
                "Use captain strategy": (None, "Keep the scoring priority from the selected strategy."),
                "Favor winning the matchup": (0.0, "Emphasize the chance of winning rather than the size of the expected point margin; the risk preference still applies."),
                "Favor narrow wins": (0.6, "Give expected point margins less influence in decisions."),
                "Balance wins and points": (0.85, "Consider both the chance of winning and the expected points."),
                "Build a bigger lead": (1.15, "Give more weight to earning extra hole points."),
                "Maximize point advantage": (2.0, "Put the strongest emphasis on expected point margins."),
            }
            left, right = st.columns(2)
            for side, col, w, profile in (("A", left, wa, a_profile), ("B", right, wb, b_profile)):
                with col:
                    st.markdown(f"**Team {captains[0 if side == 'A' else 1]}**")
                    customize = st.checkbox("Customize this captain", value=False,
                        key=f"custom_strategy_{side}_{v}_{profile}")
                    risk = st.select_slider("How much risk would you take?",
                        options=list(risk_choices)[1:], value=min(list(risk_choices)[1:],
                            key=lambda k: abs(risk_choices[k][0] - DEFAULT_STRATEGY_PROFILES[profile]["w_variance"])),
                        key=f"risk_choice_{side}_{v}_{profile}", disabled=not customize)
                    st.caption(risk_choices[risk][1])
                    points = st.select_slider("How important is winning by more points?",
                        options=list(point_choices)[1:], value=min(list(point_choices)[1:],
                            key=lambda k: abs(point_choices[k][0] - DEFAULT_STRATEGY_PROFILES[profile]["w_ev_margin"])),
                        key=f"point_choice_{side}_{v}_{profile}", disabled=not customize)
                    st.caption(point_choices[points][1])
                    if customize:
                        w["w_variance"] = risk_choices[risk][0]
                        w["w_ev_margin"] = point_choices[points][0]
                    else:
                        st.caption(f"Currently using the {profile.lower()} preset. Enable custom preferences to apply the choices above.")
        first = settings["draft_first"]
        if mode == "Redraft with selected captains":
            first = st.radio("First roster draft pick", ["A", "B"], index=0 if settings["draft_first"] == "A" else 1, horizontal=True, key="analysis_first_"+v)
        if mode == "Redraft with selected captains" and valid_players:
            teams, _ = snake_team_draft(captains, h, first=first, consistency=c, strategy_a=wa, strategy_b=wb)
        elif mode == "Build teams manually":
            pool = [p for p in names if p not in captains]
            defaults = [p for p in data["team_a"] if p in pool][:5]
            picks = st.multiselect(f"Select five teammates for {captains[0]}", pool, default=defaults,
                                   max_selections=5, key="manual_team_"+v+repr(captains))
            if len(picks) == 5:
                teams = ([captains[0]] + picks, [captains[1]] + [p for p in pool if p not in picks])
        if teams:
            show_team_cards(teams[0], teams[1], captains, h)
        same_rosters = bool(teams and set(teams[0]) == set(data["team_a"]) and set(teams[1]) == set(data["team_b"]))
        section_heading("3 · Run your experiment", "Default: 500 tournaments with these teams. Change advanced options only if needed.")
        with st.expander("Optional · Matchup locks, draft priority and simulation count"):
            lock_pairs = st.checkbox("Keep baseline scramble / alternate-shot matchups", disabled=not same_rosters, key="analysis_lock_pairs_"+v) and same_rosters
            lock_singles = st.checkbox("Keep baseline singles matchups", disabled=not same_rosters, key="analysis_lock_singles_"+v) and same_rosters
            pairing_first = st.radio("First team-round matchup pick", ["A", "B"], horizontal=True, disabled=lock_pairs, key="analysis_pair_first_"+v)
            count = st.number_input("Simulations", min_value=10, max_value=5000, value=500, step=100, key="analysis_count")
            label = st.text_input("Experiment name", value="", placeholder="e.g. Conservative A vs aggressive B", key="analysis_label_"+v)
        st.caption(f"{count} simulations · Team matchups: {'locked' if lock_pairs else 'selected by captains'} · Singles: {'locked' if lock_singles else 'redrafted'}")
        st.caption("Each experiment holds its chosen rosters fixed. Unlocked pairings use the selected strategy; unlocked singles are drafted from the simulated Round 2 leader using expected points. Player scores are resampled each time.")
        if not teams or not valid_players:
            st.warning("Complete the player settings and select six golfers per team.")
        if st.button("Run team analysis", type="primary", disabled=not teams or not valid_players):
            progress = st.progress(0)
            results = []
            for idx in range(int(count)):
                result = run_full_tournament(h, c, captains=captains, teams=teams,
                    draft_first=first, pairing_first=pairing_first, strategy_a=wa, strategy_b=wb,
                    locked_pairs=data["r1"][0] if lock_pairs else None,
                    locked_singles=data["r3"][3] if lock_singles else None)
                results.append({"Winner": result["winner"], "A": result["final"][0], "B": result["final"][1],
                    "Scramble A": result["r1"][1], "Alternate A": result["r2"][1], "Singles A": result["r3"][1],
                    "R2 margin": result["r1"][1]+result["r2"][1]-result["r1"][2]-result["r2"][2]})
                progress.progress((idx + 1) / int(count))
            frame = pd.DataFrame(results)
            runs = st.session_state.setdefault("analysis_runs", [])
            margins = frame["A"] - frame["B"]
            runs.append({"Experiment": label.strip() or f"Experiment {len(runs)+1}",
                "Construction": mode, "A strategy": a_profile, "B strategy": b_profile,
                "Runs": int(count), "A wins %": 100*(frame["Winner"] == "Team A").mean(),
                "B wins %": 100*(frame["Winner"] == "Team B").mean(),
                "Ties %": 100*(frame["Winner"] == "Tie").mean(),
                "Mean margin A": margins.mean(), "Within 5 pts %": 100*(margins.abs() <= 5).mean(),
                "details": {"Teams": [list(t) for t in teams], "Captains": captains,
                    "Handicaps": h, "Consistency multipliers": c, "A weights": wa, "B weights": wb,
                    "Roster priority": first if mode.startswith("Redraft") else "Not used",
                    "Pairing priority": pairing_first, "Locked team matches": lock_pairs, "Locked singles": lock_singles},
                "frame": frame})
        runs = st.session_state.get("analysis_runs", [])
        if runs:
            st.subheader("Compare experiments")
            st.dataframe(pd.DataFrame([{k:v for k,v in run.items() if k not in ("details","frame")} for run in runs]).round(1), hide_index=True, width="stretch")
            selected = st.selectbox("Inspect experiment", list(range(len(runs))), index=len(runs)-1,
                format_func=lambda idx: f"{idx+1}. {runs[idx]['Experiment']}", key="inspect_experiment_"+v+str(len(runs)))
            run = runs[selected]
            x, y, z = st.columns(3)
            result_a, result_b = [f"Team {p}" for p in run["details"]["Captains"]]
            x.metric(f"{result_a} wins", f"{run['A wins %']:.1f}%")
            y.metric(f"{result_b} wins", f"{run['B wins %']:.1f}%")
            z.metric("Ties", f"{run['Ties %']:.1f}%")
            frame = run["frame"]
            round_rows = [{"Round": title, result_a: frame[col].mean(), result_b: total-frame[col].mean()}
                for title,col,total in (("Scramble","Scramble A",27), ("Alternate shot","Alternate A",27), ("Singles","Singles A",54))]
            st.dataframe(pd.DataFrame(round_rows).round(2), hide_index=True, width="stretch")
            st.plotly_chart(px.histogram(frame.assign(Margin=frame["A"]-frame["B"]), x="Margin", color="Winner",
                title=f"Point margin distribution (positive = {result_a})"), width="stretch")
            with st.expander("Saved experiment settings"):
                st.json(run["details"])
            st.caption("Monte Carlo percentages are estimates. Small differences between runs may be sampling noise; at 500 runs a near-50% win rate has roughly ±4.4 percentage points of sampling uncertainty.")

with war_room:
    st.markdown('<div class="inv-header" style="padding:.8rem .5rem"><div class="inv-title" style="font-size:1.4rem">Captain’s War Room</div><div class="inv-wordmark" style="font-size:.78rem;letter-spacing:.06em">Prepare. Strategize. Compete.</div></div>',unsafe_allow_html=True)
    if not baseline:
        st.info("Generate a tournament to establish the player field.")
    else:
        settings, data = baseline["settings"], baseline["data"]
        v = str(st.session_state.get("scenario_version", 0))
        source_options = ["Original tournament"]
        experiments = st.session_state.get("analysis_runs", [])
        source_options += [f"Experiment {i+1}: {run['Experiment']}" for i,run in enumerate(experiments)]
        with st.expander("Change scenario", expanded=False):
            source = st.selectbox("Use a saved scenario", source_options, key="war_source_"+v)
        st.caption(f"Working with: {source}")
        if source == source_options[0]:
            h, c = settings["handicaps"], settings["consistency"]
            roster_a, roster_b = list(data["team_a"]), list(data["team_b"])
            initial_captains = list(data["captains"])
        else:
            detail = experiments[source_options.index(source)-1]["details"]
            h, c = detail["Handicaps"], detail["Consistency multipliers"]
            roster_a, roster_b = [list(t) for t in detail["Teams"]]
            initial_captains = detail["Captains"]
        wk = v+"_"+str(source_options.index(source))
        names = list(h)
        activity_key = "war_activity_"+wk
        section = st.session_state.get(activity_key)
        activities = [
            ("Player scouting", "Player scouting", "Know your competition."),
            ("Team draft", "Team draft", "Build your roster."),
            ("Team-round partnerships", "Partnership strategy", "Find your best pairings."),
            ("Singles strategy", "Singles strategy", "Make the final 54 points count.")
        ]
        if section is None:
            for start in (0,2):
                cols = st.columns(2, gap="small")
                for col,(value,title,desc) in zip(cols,activities[start:start+2]):
                    with col:
                        with st.container(border=True, key="war_tile_"+value.replace(" ","_")):
                            st.markdown(f"**{title}**")
                            st.caption(desc)
                            if st.button("Open →",key="war_open_"+wk+value,width="stretch"):
                                st.session_state[activity_key]=value
                                st.rerun()
            st.caption("Practice and explore without changing your saved tournament.")
        else:
            if st.button("← All War Room activities",key="war_back_"+wk,width="stretch"):
                st.session_state.pop(activity_key,None)
                st.rerun()
            section_heading(next(title for value,title,desc in activities if value==section))
        if section == "Player scouting":
            scout_key="war_scout_selected_"+wk
            player=st.session_state.get(scout_key)
            if player not in names:
                player=None
            if player is None:
                st.caption("Choose your golfer to see their scouting report.")
                with st.container(key="war_scout_grid",gap="small"):
                    for start in range(0,len(names),3):
                        cols=st.columns(3,gap="small")
                        for col,p in zip(cols,names[start:start+3]):
                            with col:
                                with st.container(key="war_scout_tile_"+str(names.index(p))):
                                    initials="".join(part[0].upper() for part in p.split()[:2])
                                    safe_name="".join("\\"+ch if ch in "\\`*_{}[]()#+-.!|~" else ch for ch in p)
                                    if st.button(f"**{initials}**  \n{safe_name}  \n{h[p]:g} HCP",width="stretch",key="war_scout_pick_"+wk+str(names.index(p))):
                                        st.session_state[scout_key]=p
                                        st.session_state["inv_scroll_top"]=True
                                        st.rerun()
            else:
                style=next((label for label,multiplier in CONSISTENCY_LEVELS.items() if multiplier==c.get(player,1.0)),"Custom")
                st.html(f'<div class="inv-scout-profile"><div><small>SCOUTING REPORT</small><strong>{escape(player)}</strong><span>{h[player]:g} HCP · {escape(style)}</span></div></div>')
                if st.button("Change golfer",width="stretch",key="war_scout_change_"+wk):
                    st.session_state.pop(scout_key,None)
                    st.rerun()
                rows = []
                for opponent in names:
                    if opponent == player:
                        continue
                    stats = matchup_statistics((player,), (opponent,), h, "singles", c)
                    rows.append({"Opponent": opponent, "Handicap": h[opponent],
                        "Win chance %": 100*stats["win_prob"], "Expected points / 9": (9+stats["exp_margin"])/2})
                opponents_table = pd.DataFrame(rows).sort_values("Expected points / 9",ascending=False)
                favorable, difficult = opponents_table.iloc[0], opponents_table.iloc[-1]
                st.markdown("#### Your singles outlook")
                st.markdown(f'<div class="inv-section"><span>MOST FAVORABLE OPPONENT</span><strong>{escape(str(favorable["Opponent"]))}</strong><span>{favorable["Expected points / 9"]:.1f} expected points out of 9</span></div>',unsafe_allow_html=True)
                st.markdown(f'<div class="inv-section"><span>TOUGHEST OPPONENT</span><strong>{escape(str(difficult["Opponent"]))}</strong><span>{difficult["Expected points / 9"]:.1f} expected points out of 9</span></div>',unsafe_allow_html=True)
                with st.expander("Compare all singles opponents"):
                    st.dataframe(opponents_table.round(2), hide_index=True, width="stretch")
                    st.caption("Ranked by expected hole points, not match wins. Match win chance excludes ties.")
                st.markdown("#### Compare potential partners")
                rows = []
                for partner in names:
                    if partner == player:
                        continue
                    opponents = [p for p in names if p not in (player,partner)]
                    averages = {}
                    for fmt in ("scramble","alt"):
                        margins = [matchup_statistics((player,partner), opp, h, fmt,c)["exp_margin"]
                            for opp in itertools.combinations(opponents,2)]
                        averages[fmt] = (9+sum(margins)/len(margins))/2
                    rows.append({"Partner":partner,"Scramble / 9":averages["scramble"],
                        "Alternate / 9":averages["alt"],"Combined / 18":sum(averages.values())})
                partners_table = pd.DataFrame(rows).sort_values("Combined / 18",ascending=False)
                best_partner = partners_table.iloc[0]
                st.markdown(f'<div class="inv-section"><span>HIGHEST PROJECTED COMBINED POINTS</span><strong>{escape(str(best_partner["Partner"]))}</strong><span>{best_partner["Combined / 18"]:.1f} / 18 · Scramble {best_partner["Scramble / 9"]:.1f} · Alt shot {best_partner["Alternate / 9"]:.1f}</span></div>',unsafe_allow_html=True)
                st.caption("Based on expected points across both locked team rounds, averaged over all possible opposing pairs in the remaining field.")
                with st.expander("Compare all potential partners"):
                    st.dataframe(partners_table.round(2),hide_index=True,width="stretch")
                    st.caption("This is a field-wide individual comparison, not a full team recommendation or a measure of personal chemistry.")
        elif section == "Team draft":
            st.markdown("#### Practice the snake draft")
            with st.expander("Draft setup · captains, approaches and first pick", expanded=False):
                ca=st.selectbox("Captain A",names,index=names.index(initial_captains[0]),key="war_ca_"+wk)
                other=[p for p in names if p!=ca]
                cb=st.selectbox("Captain B",other,index=other.index(initial_captains[1]) if initial_captains[1] in other else 0,key="war_cb_"+wk+ca)
                pa=st.selectbox(f"Team {ca} approach",PROFILE_NAMES,index=1,key="war_pa_"+wk)
                pb=st.selectbox(f"Team {cb} approach",PROFILE_NAMES,index=1,key="war_pb_"+wk)
                first=st.radio("Who drafts first?",["A","B"],format_func=lambda side: f"Team {ca if side=='A' else cb}",horizontal=True,key="war_first_"+wk)
            st.caption(f"{ca} vs {cb} · {pa} / {pb} · Team {ca if first == 'A' else cb} picks first")
            wa,wb=DEFAULT_STRATEGY_PROFILES[pa],DEFAULT_STRATEGY_PROFILES[pb]
            pk="war_picks_"+wk+repr((ca,cb,first))
            picks=st.session_state.setdefault(pk,[])
            teams,turn,options=draft_options([ca,cb],h,c,first,picks,wa,wb)
            show_team_cards(teams["A"],teams["B"],[ca,cb],h)
            if picks:
                with st.expander("Change previous picks"):
                    undo,reset=st.columns(2)
                    if undo.button("Undo last pick",key="war_undo_"+wk):
                        picks.pop()
                        st.rerun()
                    if reset.button("Reset draft",key="war_reset_"+wk):
                        picks.clear()
                        st.rerun()
            if turn:
                section_heading(f"Pick {len(picks)+1} of 10 · Team {ca if turn == 'A' else cb} is on the clock", "Choose a golfer. The recommendations update after each selection.")
                signature=repr((wk,ca,cb,first,picks,pa,pb,h,c))
                ranking=st.session_state.get("war_rankings")
                if not ranking or ranking["signature"]!=signature:
                    with st.spinner("Comparing the available picks..."):
                        rankings=[]
                        state=random.getstate()
                        try:
                            for option in options:
                                ta,tb=option["teams"]["A"],option["teams"]["B"]
                                pairs,_,_,_=solve_round_pairings(ta,tb,h,consistency=c,strategy=wa,strategy_b=wb)
                                fixtures=[(a,b,fmt) for a,b in pairs for fmt in ("scramble","alt")]
                                team_odds=outcome_odds(fixtures,h,c)
                                initiative="A" if team_odds["a_points"]>=team_odds["b_points"] else "B"
                                singles=snake_draft_singles_matchups(ta,tb,h,initiative,c)
                                odds=outcome_odds(fixtures+[((a,),(b,),"singles") for a,b in singles],h,c)
                                side=turn.lower()
                                rankings.append({"Pick":option["player"],"Projected tournament win %":100*odds[side+"_win"],
                                    "Expected team points":odds[side+"_points"],"Individual singles / 9":option["field_points"],
                                    "Projected A":", ".join(ta),"Projected B":", ".join(tb)})
                        finally:
                            random.setstate(state)
                        ranking={"signature":signature,"rows":rankings}
                        st.session_state["war_rankings"]=ranking
                table=pd.DataFrame(ranking["rows"]).sort_values("Projected tournament win %",ascending=False)
                best=table.iloc[0]
                st.success(f"Suggested pick: {best['Pick']} · {best['Projected tournament win %']:.1f}% projected team win chance")
                chosen=st.selectbox("Who are you drafting?",table["Pick"].tolist(),key=pk+repr(picks)+pa+pb)
                if st.button(f"Draft {chosen}",type="primary",key="war_pick_"+wk,width="stretch"):
                    picks.append(chosen)
                    st.rerun()
                st.dataframe(table[["Pick","Projected tournament win %","Expected team points"]].round(1),hide_index=True,width="stretch",
                    column_config={"Projected tournament win %":st.column_config.ProgressColumn("Team win chance",min_value=0,max_value=100,format="%.1f%%")})
                with st.expander("How these picks were evaluated"):
                    st.caption("Each estimate projects the remaining draft using both captains' selected approaches and fixed projected fixtures. The opposing captain can choose differently.")
                    st.dataframe(table[["Pick","Individual singles / 9","Projected A","Projected B"]].round(2),hide_index=True,width="stretch")
            else:
                st.session_state["war_drafted_"+wk]=[teams["A"],teams["B"]]
                st.success("Draft complete. These teams are now available in the partnership and singles tools.")
                if st.button("Plan partnerships →",key="war_use_"+wk,type="primary",width="stretch"):
                    st.session_state[activity_key]="Team-round partnerships"
                    st.rerun()
                if st.button("Plan singles →",key="war_use_singles_"+wk,width="stretch"):
                    st.session_state[activity_key]="Singles strategy"
                    st.rerun()
        elif section in ("Team-round partnerships","Singles strategy"):
            draft_teams=st.session_state.get("war_drafted_"+wk)
            if draft_teams and st.checkbox("Use completed practice draft",value=True,key="war_use_draft_"+wk+section):
                roster_a,roster_b=draft_teams
                initial_captains=[roster_a[0],roster_b[0]]
            team_names={"A":f"Team {initial_captains[0]}","B":f"Team {initial_captains[1]}"}
            with st.expander("View team rosters"):
                show_team_cards(roster_a,roster_b,initial_captains,h)
            if section=="Team-round partnerships":
                section_heading("Build your three partnerships", "Find a lineup that holds up across both team rounds, even against a difficult opposing lineup.")
                side=st.radio("Your team",["A","B"],format_func=lambda side:team_names[side],horizontal=True,key="war_pair_side_"+wk)
                own,opp=(roster_a,roster_b) if side=="A" else (roster_b,roster_a)
                signature=repr((own,opp,h,c))
                cached=st.session_state.get("war_partnership_plan")
                if not cached or cached["signature"]!=signature:
                    with st.spinner("Comparing all possible partnerships..."):
                        plans=partnership_plan(own,opp,h,c)
                    cached={"signature":signature,"plans":plans}
                    st.session_state["war_partnership_plan"]=cached
                plans=cached["plans"]
                def lineup_label(plan):
                    return " / ".join(" & ".join(pair) for pair in plan["pairs"])
                st.markdown("#### Recommended lineup")
                best=plans[0]
                st.success("Best protection against a difficult opposing lineup. All six golfers are used once; these partnerships stay together for both rounds.")
                alternatives=[lineup_label(plan) for plan in plans]
                with st.expander("Explore alternative lineups"):
                    st.dataframe(pd.DataFrame([{"Partnerships":lineup_label(p),
                        "Toughest / 54":p["worst"]["combined"],"Average / 54":p["average"],
                        "Best / 54":p["best"]["combined"]} for p in plans]).round(1),
                        hide_index=True,width="stretch")
                    selected=st.selectbox("Lineup to inspect",list(range(len(plans))),
                        format_func=lambda idx: ("Recommended · " if idx==0 else "")+alternatives[idx],
                        key="war_lineup_"+wk+signature)
                plan=plans[selected]
                if selected:
                    st.info("Viewing an alternative lineup.")
                for i,pair in enumerate(plan["pairs"],1):
                    st.markdown(f'<div class="inv-section"><span>PAIR {i}</span><strong>{escape(" & ".join(pair))}</strong><span>{escape(" · ".join(f"{p}: {h[p]:g} HCP" for p in pair))}</span></div>',unsafe_allow_html=True)
                left,right=st.columns(2)
                left.metric("Average points",f"{plan['average']:.1f} / 54")
                right.metric("Toughest matchup",f"{plan['worst']['combined']:.1f} / 54")
                st.caption(f"Most favorable opposing lineup: {plan['best']['combined']:.1f} / 54. These are expected points, not guaranteed scores.")
                st.markdown("#### How the two rounds compare")
                st.dataframe(pd.DataFrame([
                    {"Round":"Scramble","Expected points":plan["average_scramble"],"Available":27},
                    {"Round":"Alternate shot","Expected points":plan["average_alt"],"Available":27},
                    {"Round":"Combined","Expected points":plan["average"],"Available":54}
                ]).round(1),hide_index=True,width="stretch")
                highest_average=max(plans,key=lambda p:p["average"])
                st.markdown("#### Why this lineup?")
                st.write(f"The recommendation protects your team against the opposing configuration with the lowest expected combined score. It projects {best['worst']['combined']:.1f} points even in that configuration, compared with {min(p['worst']['combined'] for p in plans):.1f} for the least protected lineup.")
                if highest_average["pairs"]!=best["pairs"]:
                    st.caption(f"The highest-average lineup projects {highest_average['average']:.1f} points on average, but {highest_average['worst']['combined']:.1f} against its toughest configuration. Find it under alternatives.")
                with st.expander("See the toughest opposing lineup"):
                    st.dataframe(pd.DataFrame([{"Your pair":" & ".join(m["own"]),
                        "Opponents":" & ".join(m["opponent"]),"Scramble":m["scramble"],
                        "Alt shot":m["alt"],"Total / 18":m["combined"]}
                        for m in plan["worst"]["matches"]]).round(1),hide_index=True,width="stretch")
                with st.expander("Scout one opposing pair"):
                    rivals=st.multiselect("Opposing pair",opp,default=opp[:2],max_selections=2,
                        key="war_rivals_"+wk+side+repr(opp))
                    if len(rivals)==2:
                        rows=[]
                        for pair in itertools.combinations(own,2):
                            scr=matchup_statistics(pair,tuple(rivals),h,"scramble",c)
                            alt=matchup_statistics(pair,tuple(rivals),h,"alt",c)
                            rows.append({"Your pair":" & ".join(pair),"Scramble / 9":(9+scr["exp_margin"])/2,
                                "Alternate / 9":(9+alt["exp_margin"])/2,
                                "Combined / 18":9+(scr["exp_margin"]+alt["exp_margin"])/2})
                        st.dataframe(pd.DataFrame(rows).sort_values("Combined / 18",ascending=False).round(2),
                            hide_index=True,width="stretch")
                    else:
                        st.info("Select two opponents.")
                st.caption("Compares 15 own lineups against 90 opposing configurations each. All configurations are equally weighted for the average. This is a conservative partnership benchmark, not a simulation of the actual contested pairing draft.")
            else:
                section_heading("Enter the current score", "Use the score after scramble and alternate shot.")
                score_a=st.number_input(f"{team_names['A']} points after Round 2",min_value=0.0,max_value=54.0,value=float(data["r1"][1]+data["r2"][1]),step=.5,key="war_score_"+wk)
                score_b=54-score_a
                left,right=st.columns(2)
                left.metric(f"{team_names['A']} needs",f"{54.5-score_a:g} / 54")
                right.metric(f"{team_names['B']} needs",f"{54.5-score_b:g} / 54")
                st.caption(f"Current score: {score_a:g}–{score_b:g}. Enter the real score from Squabbit or experiment with hypothetical leads.")
                leader="A" if score_a>score_b else "B"
                initiative=st.radio("Who picks first in singles?",["A","B"],format_func=lambda side:team_names[side],index=0 if leader=="A" else 1,horizontal=True,key="war_singles_first_"+wk+repr((roster_a,roster_b,score_a)))
                standard=snake_draft_singles_matchups(roster_a,roster_b,h,initiative,c)
                section_heading("Choose singles matchups", "Start with the simulated draft or build your own lineup.")
                mode=st.radio("Singles lineups",["Simulated snake draft","Choose matchups manually"],key="war_singles_mode_"+wk)
                matches=standard
                if mode=="Choose matchups manually":
                    available=list(roster_b)
                    matches=[]
                    for idx,a in enumerate(roster_a):
                        rival=st.selectbox(f"{a} plays",available,key="war_singles_"+wk+repr(roster_a)+repr(roster_b)+str(idx)+repr(available))
                        matches.append((a,rival))
                        available.remove(rival)
                odds=outcome_odds([((a,),(b,),"singles") for a,b in matches],h,c,score_a,score_b)
                left,mid,right=st.columns(3)
                left.metric(f"{team_names['A']} wins",f"{100*odds['a_win']:.1f}%")
                mid.metric("Tie",f"{100*odds['tie']:.1f}%")
                right.metric(f"{team_names['B']} wins",f"{100*odds['b_win']:.1f}%")
                st.dataframe(pd.DataFrame([{team_names["A"]:a,team_names["B"]:b,f"{initial_captains[0]} team pts / 9":(9+matchup_statistics((a,),(b,),h,"singles",c)["exp_margin"])/2} for a,b in matches]).round(2),hide_index=True,width="stretch")
                if st.button("Compare all 720 possible singles lineups",key="war_compare_"+wk):
                    rows=best_singles_lineups(roster_a,roster_b,h,c,score_a,score_b)
                    st.session_state["war_lineups"]={"signature":repr((wk,roster_a,roster_b,score_a)),"rows":rows}
                lineups=st.session_state.get("war_lineups")
                if lineups and lineups["signature"]==repr((wk,roster_a,roster_b,score_a)):
                    rows=lineups["rows"]
                    for side in ("a","b"):
                        best=max(rows,key=lambda row:row[side+"_win"])
                        st.markdown(f"**Best theoretical lineup for {team_names[side.upper()]} · {100*best[side+'_win']:.1f}% tournament win chance**")
                        st.dataframe(pd.DataFrame(best["pairs"],columns=[team_names["A"],team_names["B"]]),hide_index=True,width="stretch")
                    st.caption("These are theoretical best-case fixed lineups, not guaranteed outcomes of a contested snake draft.")
        st.caption("All estimates assume the provisional independent-hole performance model. No live data or scorecard calibration is used.")

with balance:
    st.subheader("Does the format stay competitive?")
    st.write("Repeat full tournaments using the saved field. Captains and teams are regenerated; player identities stay fixed. This measures outcomes under the current drafting assumptions, not proof of fairness.")
    if not baseline:
        st.info("Generate a tournament to establish a field first.")
    else:
        settings = baseline["settings"]
        count = st.number_input("Full tournaments", min_value=10, max_value=2000, value=100, step=50, key="balance_count")
        if st.button("Run tournament balance", type="primary"):
            progress = st.progress(0)
            player_totals = {p: {"wins": 0, "ties": 0, "captain": 0, "margin": 0.0} for p in settings["handicaps"]}
            margins = []
            for idx in range(int(count)):
                res = run_full_tournament(settings["handicaps"], settings["consistency"],
                    draft_first=settings["draft_first"],
                    strategy_a=DEFAULT_STRATEGY_PROFILES[settings["profile_a"]],
                    strategy_b=DEFAULT_STRATEGY_PROFILES[settings["profile_b"]])
                margin = res["final"][0] - res["final"][1]
                margins.append(margin)
                for side in ("a", "b"):
                    for p in res["team_" + side]:
                        total = player_totals[p]
                        total["wins"] += res["winner"] == "Team " + side.upper()
                        total["ties"] += res["winner"] == "Tie"
                        total["captain"] += p in res["captains"]
                        total["margin"] += margin if side == "a" else -margin
                progress.progress((idx + 1)/int(count))
            st.session_state["balance_result"] = {
                "n": int(count), "margins": margins,
                "players": [{"Player": p, "Handicap": settings["handicaps"][p],
                             "Team win %": 100*t["wins"]/count, "Tie %": 100*t["ties"]/count,
                             "Captain %": 100*t["captain"]/count, "Mean team margin": t["margin"]/count}
                            for p,t in player_totals.items()]}
        result = st.session_state.get("balance_result")
        if result:
            st.caption(f"{result['n']} tournaments · randomized captain elections")
            st.dataframe(pd.DataFrame(result["players"]).sort_values("Team win %", ascending=False).round(1),
                         hide_index=True, width="stretch")
            st.plotly_chart(px.histogram(pd.DataFrame({"Absolute margin": [abs(m) for m in result["margins"]]}),
                                        x="Absolute margin", title="How close are the tournaments?"), width="stretch")
            st.caption("Player win rates are associations, not isolated causal effects. Draft position, teammates and captain selection all influence them.")

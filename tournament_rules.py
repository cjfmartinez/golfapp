"""Pure 2027 Insertion Invitational tournament rules (no Streamlit dependency)."""

from collections import Counter
from math import isfinite, floor

HOLES_PER_MATCH = 9
ROUND_MATCH_COUNTS = (3, 3, 6)
VALID_HOLE_WINNERS = frozenset(("A", "B", "TIE"))


def hole_winner_from_strokes(strokes_a, strokes_b):
    """Lowest stroke count wins; identical scores tie the hole."""
    for strokes in (strokes_a, strokes_b):
        if isinstance(strokes, bool) or not isinstance(strokes, int) or strokes < 1:
            raise ValueError("Strokes must be positive integers")
    if strokes_a < strokes_b:
        return "A"
    if strokes_b < strokes_a:
        return "B"
    return "TIE"


def score_round(matches):
    """Award one combined point per completed hole, halving tied holes."""
    if not isinstance(matches, (list, tuple)):
        raise ValueError("Matches must be a sequence")
    a = b = 0.0
    for match in matches:
        if not isinstance(match, dict):
            raise ValueError("Each match must be a dictionary")
        winners = match.get("hole_winners")
        if not isinstance(winners, (list, tuple)) or len(winners) != HOLES_PER_MATCH:
            raise ValueError("Each match must have exactly nine hole winners")
        for winner in winners:
            if winner not in VALID_HOLE_WINNERS:
                raise ValueError(f"Invalid hole winner: {winner!r}")
            if winner == "A":
                a += 1.0
            elif winner == "B":
                b += 1.0
            else:
                a += 0.5
                b += 0.5
    return a, b


def score_tournament(rounds):
    """Score exactly 3 scramble, 3 alternate-shot and 6 singles matches."""
    if not isinstance(rounds, (list, tuple)) or len(rounds) != 3:
        raise ValueError("Tournament requires exactly three rounds")
    a = b = 0.0
    for number, (matches, expected) in enumerate(zip(rounds, ROUND_MATCH_COUNTS), 1):
        if not isinstance(matches, (list, tuple)) or len(matches) != expected:
            raise ValueError(f"Round {number} requires {expected} matches")
        pa, pb = score_round(matches)
        a += pa
        b += pb
    if a + b != 108.0:
        raise ValueError("A complete tournament must distribute 108 points")
    return a, b


def winning_threshold(total_points):
    """Minimum achievable half-point total greater than half the points."""
    if isinstance(total_points, bool) or not isinstance(total_points, int) or total_points < 1:
        raise ValueError("Total points must be a positive integer")
    return floor(total_points / 2) + 0.5 if total_points % 2 == 0 else (total_points + 1) / 2


def result_for_scores(points_a, points_b):
    """Determine the result from actual hole points, not match victories."""
    for points in (points_a, points_b):
        if isinstance(points, bool) or not isinstance(points, (int, float)) or not isfinite(points) or points < 0:
            raise ValueError("Points must be finite and nonnegative")
        if points * 2 != int(points * 2):
            raise ValueError("Points must be multiples of half a point")
    return "A" if points_a > points_b else "B" if points_b > points_a else "TIE"


def validate_team_matchups(team_a, team_b, matchups, players_per_match):
    """Verify exactly three 2v2 or six singles fixtures cover each roster once."""
    if not isinstance(team_a, (list, tuple)) or not isinstance(team_b, (list, tuple)):
        raise ValueError("Teams must be sequences")
    if len(team_a) != 6 or len(team_b) != 6:
        raise ValueError("The 2027 tournament requires six players per team")
    roster = list(team_a) + list(team_b)
    if any(not isinstance(p, str) or not p.strip() for p in roster) or len(set(roster)) != 12:
        raise ValueError("Each participant must belong to exactly one team")
    if isinstance(players_per_match, bool) or players_per_match not in (1, 2):
        raise ValueError("Only singles and pairs are supported")
    if not isinstance(matchups, (list, tuple)) or len(matchups) != 6 // players_per_match:
        raise ValueError("Incorrect number of fixtures")
    used_a, used_b = [], []
    for matchup in matchups:
        if not isinstance(matchup, (tuple, list)) or len(matchup) != 2:
            raise ValueError("Each fixture must have two sides")
        side_a, side_b = matchup
        if not isinstance(side_a, (tuple, list)) or not isinstance(side_b, (tuple, list)):
            raise ValueError("Fixture sides must be sequences")
        if len(side_a) != players_per_match or len(side_b) != players_per_match:
            raise ValueError("Incorrect number of players in a fixture")
        used_a.extend(side_a)
        used_b.extend(side_b)
    if Counter(used_a) != Counter(team_a) or Counter(used_b) != Counter(team_b):
        raise ValueError("Each golfer must appear once on their own team")
    return True


def validate_locked_matchups(round1, round2):
    """The same partners must face the same opponents in both team rounds."""
    def canonical(matches):
        if not isinstance(matches, (list, tuple)) or len(matches) != 3:
            raise ValueError("Expected exactly three pair fixtures")
        result = []
        for matchup in matches:
            if not isinstance(matchup, (list, tuple)) or len(matchup) != 2:
                raise ValueError("Invalid fixture")
            side_a, side_b = matchup
            if not isinstance(side_a, (list, tuple)) or not isinstance(side_b, (list, tuple)):
                raise ValueError("Invalid fixture sides")
            if len(side_a) != 2 or len(side_b) != 2:
                raise ValueError("Expected two players per side")
            result.append((frozenset(side_a), frozenset(side_b)))
        if len(set(result)) != 3:
            raise ValueError("Duplicate fixtures")
        return set(result)

    if canonical(round1) != canonical(round2):
        raise ValueError("Alternate shot must preserve scramble partnerships and opponents")
    return True

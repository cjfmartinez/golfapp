"""Provisional gross-score model for the Invitational strategy simulator.

Handicap is a skill proxy, not a net stroke allowance or a calibrated scoring
average. Consistency is a per-player spread multiplier (1 = standard).
All distributions describe capped gross strokes relative to hole par.
"""
import math
import random
from functools import lru_cache
from statistics import NormalDist

MIN_RELATIVE = -2
MAX_RELATIVE = 3
RELATIVE_SCORES = tuple(range(MIN_RELATIVE, MAX_RELATIVE + 1))


def player_parameters(handicap, consistency=1.0):
    if not math.isfinite(handicap) or not math.isfinite(consistency) or consistency <= 0:
        raise ValueError("Handicap must be finite and consistency positive")
    # Handicap reflects potential, not average. The offset is an assumption.
    mean = handicap / 18.0 + 0.25
    sigma = max(0.65, 0.8 + 0.015 * max(0, handicap)) * consistency
    return mean, sigma


@lru_cache(maxsize=8192)
def _distribution(format_name, parameters):
    normals = [NormalDist(mu, sigma) for mu, sigma in parameters]
    if format_name == "singles" and len(normals) == 1:
        cdf = normals[0].cdf
    elif format_name == "scramble" and len(normals) == 2:
        # Proxy for choosing better shots: best of two latent hole outcomes.
        def cdf(x):
            return 1 - math.prod(1 - n.cdf(x) for n in normals)
    elif format_name == "alt" and len(normals) == 2:
        # Shared shot responsibility with a modest coordination penalty.
        mean = sum(n.mean for n in normals) / 2 + 0.25
        sigma = math.sqrt(sum(n.variance for n in normals) / 2)
        cdf = NormalDist(mean, sigma).cdf
    else:
        raise ValueError("Invalid format or player count")
    # Round to integer strokes and fold tails into eagle/triple-bogey caps.
    edges = [0.0] + [cdf(x + 0.5) for x in RELATIVE_SCORES[:-1]] + [1.0]
    return tuple(max(0.0, b - a) for a, b in zip(edges, edges[1:]))


def hole_distribution(players, handicaps, format_name, consistency=None):
    consistency = consistency or {}
    parameters = tuple(sorted(player_parameters(handicaps[p], consistency.get(p, 1.0)) for p in players))
    return _distribution(format_name, parameters)


def sample_strokes(players, handicaps, format_name, par, consistency=None, rng=None):
    """Sample gross strokes; a score cannot be below one."""
    rng = rng or random
    weights = hole_distribution(players, handicaps, format_name, consistency)
    return max(1, par + rng.choices(RELATIVE_SCORES, weights=weights, k=1)[0])


@lru_cache(maxsize=16384)
def _match_statistics(a, b, holes):
    win = sum(pa * pb for i, pa in enumerate(a) for j, pb in enumerate(b) if i < j)
    loss = sum(pa * pb for i, pa in enumerate(a) for j, pb in enumerate(b) if i > j)
    tie = sum(pa * pb for pa, pb in zip(a, b))
    # Each hole contributes -1, 0 or +1 to the point margin.
    margins = {0: 1.0}
    for _ in range(holes):
        next_margins = {}
        for m, p in margins.items():
            for delta, probability in ((1, win), (0, tie), (-1, loss)):
                next_margins[m + delta] = next_margins.get(m + delta, 0.0) + p * probability
        margins = next_margins
    mean = holes * (win - loss)
    return (sum(p for m, p in margins.items() if m > 0), mean,
            max(0.0, holes * (win + loss - (win - loss) ** 2)))


def matchup_statistics(own, opponent, handicaps, format_name, consistency=None, holes=9):
    """Exact distribution moments under independent, identical hole assumptions."""
    a = hole_distribution(own, handicaps, format_name, consistency)
    b = hole_distribution(opponent, handicaps, format_name, consistency)
    win, margin, variance = _match_statistics(a, b, holes)
    return {"win_prob": win, "exp_margin": margin, "variance": variance}

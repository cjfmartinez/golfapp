"""Deterministic strategy calculations for fixed Invitational fixtures."""
from itertools import permutations
from performance_model import hole_distribution, matchup_statistics


def points_distribution(fixtures, handicaps, consistency=None):
    """Distribution of Team A half-point units over fixed nine-hole fixtures.

    Each fixture is (A player tuple, B player tuple, format).
    Independence is the same provisional assumption as the performance model.
    """
    dist = [1.0]
    for a, b, fmt in fixtures:
        da = hole_distribution(a, handicaps, fmt, consistency)
        db = hole_distribution(b, handicaps, fmt, consistency)
        win = sum(x*y for i,x in enumerate(da) for j,y in enumerate(db) if i < j)
        tie = sum(x*y for x,y in zip(da, db))
        loss = sum(x*y for i,x in enumerate(da) for j,y in enumerate(db) if i > j)
        for _ in range(9):
            nxt = [0.0]*(len(dist)+2)
            for i,p in enumerate(dist):
                nxt[i] += p*loss
                nxt[i+1] += p*tie
                nxt[i+2] += p*win
            dist = nxt
    return dist


def outcome_odds(fixtures, handicaps, consistency=None, score_a=0, score_b=0):
    dist = points_distribution(fixtures, handicaps, consistency)
    remaining = 9*len(fixtures)
    total = score_a+score_b+remaining
    # All scores are multiples of half a point.
    wins = sum(p for i,p in enumerate(dist) if 2*score_a+i > total)
    ties = sum(p for i,p in enumerate(dist) if 2*score_a+i == total)
    mean = sum(i*p/2 for i,p in enumerate(dist))
    return {"a_win": wins, "tie": ties, "b_win": max(0.0, 1-wins-ties),
            "a_points": score_a+mean, "b_points": score_b+remaining-mean}


def best_singles_lineups(team_a, team_b, handicaps, consistency, score_a, score_b):
    """Compare all 720 fixed lineups; no assumption a captain can force one.

    Cache each nine-hole distribution, then convolve per lineup.
    """
    if len(team_a)!=6 or len(team_b)!=6 or len(set(team_a+team_b))!=12:
        raise ValueError("Expected two distinct teams of six")
    if score_a < 0 or score_b < 0 or score_a+score_b != 54 or 2*score_a != int(2*score_a):
        raise ValueError("Round 2 scores must total 54 in half-point increments")
    cache = {(a,b): points_distribution([((a,), (b,), "singles")], handicaps, consistency)
             for a in team_a for b in team_b}
    rows = []
    for order in permutations(team_b):
        pairs = list(zip(team_a, order))
        dist = [1.0]
        for pair in pairs:
            d = cache[pair]
            nxt = [0.0]*(len(dist)+len(d)-1)
            for i,p in enumerate(dist):
                for j,q in enumerate(d):
                    nxt[i+j] += p*q
            dist = nxt
        a_win = sum(p for i,p in enumerate(dist) if 2*score_a+i>108)
        tie = sum(p for i,p in enumerate(dist) if 2*score_a+i==108)
        mean = sum(i*p/2 for i,p in enumerate(dist))
        rows.append({"pairs": pairs, "a_win": a_win, "tie": tie,
                     "b_win": max(0.0, 1-a_win-tie), "a_points": score_a+mean,
                     "b_points": score_b+54-mean})
    return rows


def draft_options(captains, handicaps, consistency, first, picks, strategy_a, strategy_b):
    """Replay real picks and project each legal next pick via greedy completion."""
    if first not in ("A","B") or len(captains)!=2 or len(set(captains))!=2 or not set(captains)<=set(handicaps) or len(handicaps)!=12:
        raise ValueError("Invalid draft setup")
    pool = [p for p in handicaps if p not in captains]
    if len(picks)>10 or len(set(picks))!=len(picks) or not set(picks)<=set(pool):
        raise ValueError("Invalid draft picks")
    other = "B" if first=="A" else "A"
    order = [(first,other,other,first)[i%4] for i in range(10)]
    teams = {"A":[captains[0]],"B":[captains[1]]}
    for side,p in zip(order,picks):
        teams[side].append(p)
        pool.remove(p)
    if not pool:
        return teams, None, []
    ratings = {}
    for p in pool:
        stats = [matchup_statistics((p,), (q,), handicaps, "singles", consistency)
                 for q in handicaps if q!=p]
        ratings[p] = [sum(x[k] for x in stats)/len(stats) for k in ("win_prob","exp_margin","variance")]
    weights = {"A":strategy_a,"B":strategy_b}
    def value(p,side):
        win,margin,var = ratings[p]
        w=weights[side]
        return w["w_winprob"]*win+w["w_ev_margin"]*margin-w["w_variance"]*var**0.5
    turn=order[len(picks)]
    options=[]
    for candidate in pool:
        projected={s:list(t) for s,t in teams.items()}
        projected[turn].append(candidate)
        remaining=[p for p in pool if p!=candidate]
        for side in order[len(picks)+1:]:
            pick=max(remaining,key=lambda p:value(p,side))
            projected[side].append(pick)
            remaining.remove(pick)
        win,margin,var=ratings[candidate]
        options.append({"player":candidate,"teams":projected,"field_points":(9+margin)/2,
                        "field_win":win,"risk":var**0.5})
    return teams,turn,options


def partnership_partitions(players):
    """Each unordered partition into pairs appears exactly once."""
    players = tuple(players)
    if len(players) % 2 or len(set(players)) != len(players):
        raise ValueError("Expected an even number of distinct golfers")
    if not players:
        yield ()
        return
    for i in range(1, len(players)):
        pair = (players[0], players[i])
        rest = players[1:i] + players[i+1:]
        for tail in partnership_partitions(rest):
            yield (pair,) + tail


def partnership_plan(own, opponent, handicaps, consistency=None):
    """Rank own partnerships against every opposing partition and assignment.

    Primary objective: maximize the minimum expected combined hole points.
    Average across all possible opposing configurations is a secondary criterion,
    not a prediction of how often opponents choose each configuration.
    """
    from itertools import combinations
    own, opponent = tuple(own), tuple(opponent)
    if (len(own) != 6 or len(opponent) != 6 or len(set(own+opponent)) != 12
            or not set(own+opponent) <= set(handicaps)):
        raise ValueError("Expected two disjoint six-player teams")
    cache = {}
    for a in combinations(own, 2):
        for b in combinations(opponent, 2):
            cache[a,b] = tuple((9+matchup_statistics(a,b,handicaps,fmt,consistency)["exp_margin"])/2
                               for fmt in ("scramble","alt"))
    opp_orders = [order for partition in partnership_partitions(opponent)
                  for order in permutations(partition)]
    plans = []
    for partition in partnership_partitions(own):
        scenarios = []
        for order in opp_orders:
            matches = []
            for a,b in zip(partition,order):
                scr,alt = cache[a,b]
                matches.append({"own":a,"opponent":b,"scramble":scr,"alt":alt,
                                "combined":scr+alt})
            scr = sum(m["scramble"] for m in matches)
            alt = sum(m["alt"] for m in matches)
            scenarios.append({"matches":matches,"scramble":scr,"alt":alt,
                              "combined":scr+alt})
        worst = min(scenarios,key=lambda x:x["combined"])
        best = max(scenarios,key=lambda x:x["combined"])
        avg = sum(x["combined"] for x in scenarios)/len(scenarios)
        plans.append({"pairs":partition,"worst":worst,"best":best,"average":avg,
                      "average_scramble":sum(x["scramble"] for x in scenarios)/len(scenarios),
                      "average_alt":sum(x["alt"] for x in scenarios)/len(scenarios)})
    return sorted(plans,key=lambda p:(round(p["worst"]["combined"],10),
                                      round(p["average"],10)),reverse=True)

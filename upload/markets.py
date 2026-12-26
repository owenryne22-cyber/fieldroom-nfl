"""Market-free box summaries and post-simulation pricing."""

import numpy as np
import pandas as pd

from features import role_for
from feeds import PSTATS

LINES = {
    "passing_yards": list(range(150, 351, 25)),
    "rushing_yards": [10, 20, 25, 30, 40, 50, 60, 70, 80, 90, 100, 125],
    "receiving_yards": [10, 15, 20, 25, 30, 40, 50, 60, 70, 80, 90, 100, 125],
    "receptions": list(range(1, 11)),
    "touchdowns": [1, 2, 3],
    "passing_tds": [1, 2, 3, 4],
    "rushing_tds": [1, 2, 3],
    "receiving_tds": [1, 2, 3],
    "first_td": [1],
}
STATS = {
    "QB": PSTATS[:8] + ["touchdowns", "first_td"],
    "RB": ["rushing_yards", "carries", "receptions", "targets", "receiving_yards",
           "combined_yards", "longest_reception", "rushing_tds", "receiving_tds", "touchdowns", "first_td"],
    "WR": PSTATS[5:],
    "TE": PSTATS[5:],
}
DEFAULT_LINES = dict(
    zip(PSTATS, [224.5, 31.5, 19.5, 1.5, 0.5, 39.5, 9.5, 0.5, 39.5, 3.5, 5.5, 17.5, 0.5, 59.5, 0.5, 0.5])
)


# Reference thresholds, never fetched or presented as sportsbook prices.
Q1_DEFAULTS = dict(zip(PSTATS, [54.5, 7.5, 4.5, .5, .5, 9.5, 2.5, .5,
                              9.5, .5, 1.5, 7.5, .5, 14.5, .5, .5]))
Q1_LINES = {
    **LINES,
    "passing_yards": [10, 20, 25, 35, 40, 50, 60, 70, 75, 80, 90, 100, 125, 150],
    "rushing_yards": [1, 5, 10, 15, 20, 25, 30, 35, 40, 50, 60, 75],
    "receiving_yards": [1, 5, 10, 15, 20, 25, 30, 35, 40, 50, 60, 75],
    "receptions": list(range(1, 7)),
    "targets": list(range(1, 9)),
    "combined_yards": [5, 10, 15, 20, 25, 30, 40, 50, 60, 75],
}


def reference_lines(s):
    return Q1_DEFAULTS if s["meta"].get("period") == "1Q" else DEFAULT_LINES


def players(s):
    for i, a in enumerate(s["lineups"]):
        for j, p in enumerate(a.itertuples()):
            yield i, j, p


def values(s, i, j, c):
    return s["box"][:, i, j, PSTATS.index(c)]


def stats(x, line):
    q = np.percentile(x, [10, 25, 50, 75, 90])
    return dict(
        mean=x.mean(),
        median=q[2],
        p10=q[0],
        p25=q[1],
        p75=q[3],
        p90=q[4],
        sd=x.std(),
        line=line,
        over=(x > line).mean(),
        hits=int((x > line).sum()),
        pushes=int((x == line).sum()),
        n=len(x),
    )


def projections(s, lines=None):
    lines = {**reference_lines(s), **(lines or {})}
    return pd.DataFrame(
        [
            dict(
                team=p.team,
                player=p.name,
                player_id=p.player_id,
                role=p.role,
                stat=c,
                **stats(values(s, i, j, c), lines[c]),
            )
            for i, j, p in players(s)
            for c in STATS[p.pos]
        ]
    )


def american(p):
    if not 0 < p < 1:
        return np.nan
    return round(-100 * p / (1 - p) if p >= 0.5 else 100 * (1 - p) / p, 1)


def dec(odds):
    x = float(odds)
    if not np.isfinite(x) or abs(x) < 100:
        raise ValueError("Use American odds with magnitude at least 100.")
    return 1 + (100 / abs(x) if x < 0 else x / 100)


def masks(x, line, side):
    if side not in ["over", "under", "at_least"]:
        raise ValueError("Side must be over, under or at_least.")
    if not np.isfinite(line):
        raise ValueError("Missing line.")
    hit = (x > line) if side == "over" else ((x < line) if side == "under" else (x >= line))
    return hit, (x == line) & (side != "at_least")


def pricing(x, line, side, odds, opposite=None):
    h, push = masks(x, line, side)
    m = len(x) - push.sum()
    rate = h.sum() / m if m else np.nan
    price = dec(odds)
    imp = 1 / price
    nv = imp / (imp + 1 / dec(opposite)) if pd.notna(opposite) else np.nan
    ev = h.mean() * price + push.mean() - 1
    return dict(
        mean=x.mean(),
        sd=x.std(),
        p10=np.percentile(x, 10),
        p90=np.percentile(x, 90),
        hits=int(h.sum()),
        n=len(x),
        hit=h.mean(),
        push=push.mean(),
        conditional=rate,
        implied=imp,
        no_vig=nv,
        fair_american=american(rate),
        ev=ev,
        edge=rate - (nv if pd.notna(nv) else imp),
        mc_se=np.sqrt(rate * (1 - rate) / max(1, m)),
    )


def price_rows(s, v, offers, cal=None):
    idx = {(p.team, p.player_id): (i, j, p) for i, j, p in players(s)}
    out = []
    for r in offers.to_dict("records"):
        if not r.get("player_id"):
            continue
        try:
            i, j, p = idx[(r["team"], r["player_id"])]
            c = r["stat"]
            if c not in STATS[p.pos]:
                raise ValueError("Stat not supported for this position.")
            line = float(r["line"])
            side = r["side"]
            data = pricing(values(s, i, j, c), line, side, r["odds"], r.get("opposite"))
            hist = v.p[(v.p.player_id == p.player_id) & (v.p.team == p.team)]
            h, push = masks(hist[c].values, line, side)
            role = role_for(p.role, c)
            a = v.dv.get((role, s["meta"]["teams"][1 - i]))
            metric = {
                "carries": "carries",
                "targets": "targets",
                "receptions": "receptions",
                "attempts": "attempts",
                "passing_tds": "tds",
                "rushing_tds": "tds",
                "receiving_tds": "tds",
                "touchdowns": "tds",
                "first_td": "tds",
            }.get(c, "yards")
            rank = getattr(a, metric + "_rank", np.nan)
            # Empirical check uses just pre-cutoff games at this fixed line and position.
            count = 0
            conservative = np.nan
            status = "Unvalidated"
            if cal is not None and s["meta"].get("period") != "1Q" and line == DEFAULT_LINES[c] and side != "at_least":
                z = cal[(cal.pos == p.pos) & (cal.stat == c) & (cal.week < v.week)].copy()
                raw = data["conditional"]
                probs = z.prob if side == "over" else 1 - z.prob
                actual = z.event if side == "over" else 1 - z.event
                near = actual[(probs - raw).abs() <= 0.075]
                count = len(near)
                if count >= 80:
                    estimate = (near.sum() + 25 * raw) / (count + 25)
                    conservative = (
                        estimate
                        - 1.96 * np.sqrt(estimate * (1 - estimate) / count + data["mc_se"] ** 2)
                        - 0.025
                    )
                    status = (
                        "Review only"
                        if conservative > data["implied"] and data["ev"] > 0
                        else "No clear edge"
                    )
            out.append(
                {
                    **r,
                    "player": p.name,
                    **data,
                    "history": h.mean() if len(h) else np.nan,
                    "games": len(h),
                    "role_matchup": role,
                    "rank": rank,
                    "cal_n": count,
                    "lower_screen": conservative,
                    "screen": status,
                }
            )
        except (KeyError, ValueError, TypeError) as e:
            out.append({**r, "error": "Unknown player, game or input • " + str(e)})
    return pd.DataFrame(out)


def correlation(series):
    a = pd.DataFrame(series)
    events = a.astype(bool)
    return events.all(axis=1).mean(), events.mean().prod(), events.astype(float).corr()

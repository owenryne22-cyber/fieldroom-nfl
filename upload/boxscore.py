"""Box scores from existing joint trials. No resampling of individual stats."""
import numpy as np
import pandas as pd

from engine import TEAM_STATS
from feeds import PSTATS
from markets import players

VIEWS = ("Mean Game", "Median Game", "Representative Game", "Random Game")
COLS = {
    "Passing": {"completions": "Comp", "attempts": "Att", "passing_yards": "Yards",
                "passing_tds": "Pass TD", "passing_interceptions": "INT"},
    "Rushing": {"carries": "Carries", "rushing_yards": "Yards", "rushing_tds": "Rush TD"},
    "Receiving": {"targets": "Targets", "receptions": "Catches", "receiving_yards": "Yards",
                  "longest_reception": "Longest", "receiving_tds": "Catch TD"},
    "Scrimmage": {"rushing_yards": "Rush yds", "receiving_yards": "Rec yds",
                  "combined_yards": "Total yards", "touchdowns": "TDs"},
}


def team_stats(s):
    b = s["box"]
    def t(c):
        return s["teams"][:, :, TEAM_STATS.index(c)]
    def total(c):
        return b[..., PSTATS.index(c)].sum(axis=2, dtype=np.int32)
    passing, rushing = total("passing_yards"), total("rushing_yards")
    defence = t("defensive_tds")
    return {"Points": t("score"), "Plays": t("plays"), "Turnovers": t("turnovers"),
            "Pass yards": passing, "Rush yards": rushing,
            "Net yards": passing + rushing - t("sack_yards"),
            "Sacks taken": t("sacks_taken"), "Field goals": t("field_goals"),
            "Offensive TDs": total("touchdowns"), "Defensive TDs": defence}


def representative(data):
    # Equal weight for the five standardized statistics on both sides.
    loss = np.zeros(len(data["Points"]))
    for col in ("Points", "Plays", "Turnovers", "Pass yards", "Rush yards"):
        a = data[col]
        scale = a.std(axis=0)
        loss += (((a - a.mean(axis=0)) / np.where(scale > 0, scale, 1)) ** 2).sum(axis=1)
    return int(loss.argmin())


def summarize(s, view, draw=None):
    data = team_stats(s)
    trial = None
    if view == VIEWS[2]:
        trial = representative(data)
    elif view == VIEWS[3]:
        if draw is None or not 0 <= draw < len(s["teams"]):
            raise ValueError("Select a valid simulation.")
        trial = draw
    elif view not in VIEWS:
        raise ValueError("Unknown box score view.")
    single = trial is not None
    def reduce(x):
        if single:
            return x[trial]
        return np.mean(x, axis=0) if view == VIEWS[0] else np.median(x, axis=0)

    teams = list(s["meta"]["teams"])
    team = pd.DataFrame({"Team": teams, **{k: reduce(x) for k, x in data.items()}})
    total = reduce(data["Points"].sum(axis=1))
    tables = {k: [] for k in COLS}
    scorers = []
    first = None
    for i, j, p in players(s):
        b = s["box"][:, i, j]
        line = dict(zip(PSTATS, reduce(b)))
        who = {"Team": teams[i], "Player": p.name, "Role": p.role}
        for section, cols in COLS.items():
            if section == "Passing" and p.pos != "QB" and not line["attempts"]:
                continue
            if section == "Receiving" and p.pos == "QB" and not line["targets"]:
                continue
            if single and section != "Passing" and not any(line[c] for c in cols):
                continue
            if section == "Rushing" and p.pos not in ("QB","RB") and not b[:, PSTATS.index("carries")].any():
                continue
            tables[section].append({**who, **{label: line[c] for c, label in cols.items()}})
        if single:
            if line["touchdowns"]:
                if line["first_td"]:
                    first = f"{p.name} ({teams[i]})"
                scorers.append({**who, "TDs": line["touchdowns"], "Rush": line["rushing_tds"],
                                "Catch": line["receiving_tds"], "Defence": 0,
                                "First TD": "Yes" if line["first_td"] else ""})
        else:
            td = b[:, PSTATS.index("touchdowns")]
            scorers.append({**who, "Any TD %": 100*(td > 0).mean(),
                            "First TD %": 100*b[:, PSTATS.index("first_td")].mean(),
                            "2+ TD %": 100*(td >= 2).mean(),
                            "Rush TD %": 100*(b[:, PSTATS.index("rushing_tds")] > 0).mean(),
                            "Catch TD %": 100*(b[:, PSTATS.index("receiving_tds")] > 0).mean(),
                            "TDs": line["touchdowns"]})
    defence = data["Defensive TDs"]
    any_td = (defence + data["Offensive TDs"]).sum(axis=1) > 0
    if single:
        sides = np.flatnonzero(defence[trial])
        if first is None and len(sides):
            first = teams[sides[0]] + " defence" if len(sides) == 1 else "Defence · team unknown"
        for i in sides:
            count = defence[trial, i]
            scorers.append({"Team": teams[i], "Player": "Defence", "Role": "DEF", "TDs": count,
                            "Rush": 0, "Catch": 0, "Defence": count,
                            "First TD": "Yes" if first == teams[i] + " defence" else ""})
    result = {"Teams": team, "Touchdowns": pd.DataFrame(scorers)}
    if scorers:
        result["Touchdowns"] = result["Touchdowns"].sort_values(
            ["First TD", "TDs"] if single else ["Any TD %", "First TD %"],
            ascending=False, kind="stable", ignore_index=True)
    for section, rows in tables.items():
        if rows:
            result[section] = pd.DataFrame(rows).sort_values(
                "Total yards" if section == "Scrimmage" else "Yards",
                ascending=False, kind="stable", ignore_index=True)
    return result, total, trial, first, float((~any_td).mean())

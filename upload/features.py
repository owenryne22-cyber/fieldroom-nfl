"""Pregame roles, season-to-date summaries, ratings and opportunity priors."""

from types import SimpleNamespace

import numpy as np
import pandas as pd

from feeds import KEY, PK, TEAMS, utcnow

WEIGHTS = (45, 25, 20, 10)
COUNTS = [1000, 5000, 10000, 25000, 50000, 100000]
ROLES = [
    "QB passing",
    "QB rushing",
    "RB1 rushing",
    "RB2 rushing",
    "RB1 receiving",
    "RB2 receiving",
    "WR1",
    "WR2",
    "WR3",
    "Slot",
    "Outside",
    "TE1",
    "TE2",
]
METRICS = "yards receptions targets carries tds ypr ypc red_zone explosive attempts".split()
RATECOLS = "pass_rate neutral_pass comp_rate sack_rate int_rate ypc ypr fumble_rate pace epa red_zone points start_yards_to_goal pressure_rate".split()


def supplements(d, players=None, coverage=None):
    out = d.copy()
    for table, add, keys, cols in [
        ("players", players, PK, ["alignment", "routes"]),
        ("team", coverage, ["game_id", "opponent"], ["man_rate", "zone_rate"]),
    ]:
        if add is None:
            continue
        if not set(keys + cols) <= set(add.columns) or add.duplicated(keys).any():
            raise ValueError("Check supplemental template and duplicate keys.")
        add = add[keys + cols].copy()
        for c in cols:
            if c == "alignment":
                if not add[c].dropna().isin(["Slot", "Outside"]).all():
                    raise ValueError("Alignment must be Slot or Outside.")
            else:
                add[c] = pd.to_numeric(add[c], errors="raise")
                if not add[c].dropna().between(0, 120 if c == "routes" else 1).all():
                    raise ValueError("Out-of-range " + c)
        z = (
            d[table]
            .drop(columns=cols)
            .merge(add, how="left", on=keys, validate="one_to_one", indicator=True)
        )
        if z._merge.eq("both").sum() != len(add):
            raise ValueError("Unmatched game or player ID.")
        out[table] = z.drop(columns="_merge")
    return out


def prior_roles(d):
    """Order charted players at kickoff with a prior-only recent usage signal."""
    p = d["players"].copy()
    p["activity"] = np.select(
        [p.pos.eq("RB"), p.pos.eq("QB")],
        [p.carry_share + 0.35 * p.target_share, p.attempts / 35],
        default=p.target_share * 2.6,
    )
    p["activity"] += 0.16 * p.snap.fillna(0) + 0.06 * (p.routes / p.dropbacks.clip(lower=1)).fillna(0)
    dep = d["depth"].copy()
    dep["week"] = dep.game_id.map(d["schedule"].set_index("game_id").week)
    if dep.empty:
        games = d["team"][KEY + ["week"]]
        dep = p[["team", "name", "pos", "player_id", "week"]].merge(
            games, on="team", suffixes=("_prev", "")
        )
        dep = (
            dep[dep.week_prev < dep.week].drop_duplicates(PK, keep="last").assign(depth=9, stamp=pd.NaT)
        )
    z = (
        pd.concat([dep[["team", "player_id", "week"]], p[["team", "player_id", "week"]]])
        .drop_duplicates()
        .sort_values("week")
    )
    z = z.merge(
        p[["team", "player_id", "week", "activity"]], on=["team", "player_id", "week"], how="left"
    )
    z["prior"] = (
        z.groupby(["team", "player_id"])
        .activity.transform(lambda a: a.shift().rolling(5, min_periods=1).mean())
        .fillna(0)
    )
    a = dep.merge(
        z[["team", "player_id", "week", "prior"]], on=["team", "player_id", "week"], how="left"
    )
    a["priority"] = 1 / a.depth.clip(lower=1) + np.where(a.pos == "QB", 0.25, 1.3) * a.prior
    a = a.sort_values("priority", ascending=False)
    a["order"] = a.groupby(KEY + ["pos"]).cumcount() + 1
    a["role"] = a.pos + a.order.astype(str)
    return a


def role_for(role, stat):
    if role.startswith("QB"):
        return (
            "QB rushing"
            if stat in ("rushing_yards", "carries", "rushing_tds", "touchdowns", "first_td")
            else "QB passing"
        )
    if role.startswith("RB"):
        return role + (
            " receiving"
            if stat in ("targets", "receptions", "longest_reception", "receiving_yards", "receiving_tds")
            else " rushing"
        )
    return role


def role_logs(d, roles):
    p = d["players"].merge(roles[PK + ["role"]], on=PK, how="left")
    rows = []
    for role in ROLES:
        kind = (
            "passes" if role == "QB passing" else ("carries" if role.endswith("rushing") else "targets")
        )
        if role.startswith("QB"):
            a = p[p.pos == "QB"]
        elif role in ["Slot", "Outside"]:
            a = p[(p.pos == "WR") & (p.alignment == role)]
        else:
            a = p[p.role == role.split()[0]]
        if a.empty:
            continue
        prefix = dict(passes="passing", carries="rushing", targets="receiving")[kind]
        v = a[
            KEY
            + [
                "opponent",
                "week",
                prefix + "_yards",
                prefix + "_tds",
                "rz_" + kind,
                "explosive_" + kind,
                "receptions",
                "targets",
                "carries",
                "attempts",
            ]
        ].copy()
        v = v.rename(
            columns={
                prefix + "_yards": "yards",
                prefix + "_tds": "tds",
                "rz_" + kind: "red_zone",
                "explosive_" + kind: "explosive",
            }
        )
        for c in ["targets", "receptions", "carries", "attempts"]:
            if (
                c != kind
                and not (kind == "targets" and c == "receptions")
                and not (c == "attempts" and kind == "passes")
            ):
                v[c] = np.nan
        v = v.groupby(KEY + ["opponent", "week"]).sum(min_count=1).reset_index()
        v["role"] = role
        rows.append(v)
    return pd.concat(rows, ignore_index=True)


def dvp(logs, team, window=0):
    allowed = team.groupby("opponent").tail(window) if window else team
    base = logs.merge(allowed[KEY], on=KEY)
    rates = base.groupby(["role", "opponent"]).mean(numeric_only=True).drop(columns=["week"])
    rates["games"] = base.groupby(["role", "opponent"]).size()
    rates["ypr"] = rates.yards / rates.receptions.replace(0, np.nan)
    rates["ypc"] = rates.yards / rates.carries.replace(0, np.nan)
    idx = pd.MultiIndex.from_product([ROLES, TEAMS], names=["role", "opponent"])
    rates = rates.reindex(idx)
    for c in METRICS:
        g = rates.groupby(level=0)[c]
        rates[c + "_rank"] = g.rank(method="min")
        rates[c + "_vs_avg"] = 100 * (rates[c] / g.transform("mean").replace(0, np.nan) - 1)
    return rates.reset_index().rename(columns={"opponent": "defence"})


def ratings(t):
    """Leave the game itself out of the opponent-strength correction."""
    base = t[RATECOLS].mean().fillna(0)
    parts = []
    for key, other in [("team", "opponent"), ("opponent", "team")]:
        opp = t.groupby(other)[RATECOLS]
        adjustment = (opp.transform("sum") - t[RATECOLS] - base * (opp.transform("count") - 1)) / (
            opp.transform("count") + 4
        )
        adj = t[RATECOLS] - 0.65 * adjustment
        season = (adj.groupby(t[key]).sum() + 4 * base) / (adj.groupby(t[key]).count() + 4)
        recent = adj.loc[t.groupby(key).tail(5).index]
        trend = (recent.groupby(t[key]).mean() - adj.groupby(t[key]).mean()).fillna(0)
        parts.append(((season - base).fillna(0), trend * 0.75))
    return base, parts[0][0], parts[0][1], parts[1][0], parts[1][1]


def week_view(d, roles, logs, week):
    t = d["team"][d["team"].week < week]
    if t.empty:
        raise ValueError("At least one completed prior week of this season is required.")
    p = d["players"][d["players"].week < week]
    rank = dvp(logs, t)
    dv = {(r.role, r.defence): r for r in rank.itertuples()}
    pool = d["pool"][d["pool"].week < week]
    empirical = []
    for k in [0, 1]:
        a = pool[pool.complete_pass == k]
        for short in [False, True]:
            sub = a[(a.ydstogo <= 2) == short]
            if len(sub) < 40:
                sub = a
            empirical.append(
                np.quantile(sub.yards_gained, np.linspace(0.0005, 0.9995, 1000), method="nearest")
            )
    a = roles[roles.week == week].copy()
    group = ["team", "player_id"]
    metrics = [
        "targets",
        "carries",
        "attempts",
        "target_share",
        "carry_share",
        "snap",
        "rz_targets",
        "goal_carries",
        "rz_carries",
        "end_targets",
        "routes",
        "dropbacks",
        "receptions",
        "receiving_yards",
        "rushing_yards",
        "passing_yards",
        "completions",
        "receiving_air_yards",
        "receiving_yards_after_catch",
        "touchdowns",
        "td_game",
    ]
    u = p.groupby(group)
    means = u[metrics].mean()
    means["games"] = u.size()
    means["route_rate"] = means.routes / means.dropbacks.clip(lower=1)
    for n in [3, 5]:
        tmp = u.tail(n).groupby(group)[metrics].mean().add_suffix("_" + str(n))
        means = means.join(tmp)
    a = a.join(means, on=group)
    return SimpleNamespace(
        t=t,
        p=p,
        week=week,
        base=ratings(t),
        rank=rank,
        dv=dv,
        pool=np.array(empirical, dtype=np.float64),
        roster=a,
        status=d["roster"],
        inj=d["injuries"][d["injuries"].week == week],
        games=d["schedule"][d["schedule"].week == week],
    )


def candidates(v, team, use_injury=True):
    a = v.roster[v.roster.team == team].copy()
    if a.empty:
        p = v.p[v.p.team == team]
        if p.empty:
            raise ValueError("No historical usage or depth chart for " + team)
        last = p.week.max()
        u = (
            p[p.week >= last - 2]
            .groupby(["player_id", "pos", "name"], as_index=False)
            .mean(numeric_only=True)
        )
        u["team"] = team
        u["priority"] = u.carry_share + u.target_share + u.attempts / 35
        a = u.sort_values("priority", ascending=False)
        a["order"] = a.groupby("pos").cumcount() + 1
        a["depth"] = a.order
        a["role"] = a.pos + a.order.astype(str)
        a["games"] = 1
        a["stamp"] = pd.NaT
        for n in [3, 5]:
            for c in ["carry_share", "target_share"]:
                a[c + "_" + str(n)] = a[c]
        a["route_rate"] = np.nan
    status = v.inj[v.inj.team == team].drop_duplicates("gsis_id").set_index("gsis_id").report_status
    a["report"] = a.player_id.map(status) if use_injury else None
    live = (
        v.status[(v.status.team == team) & (v.status.week <= v.week)]
        .sort_values("week")
        .drop_duplicates("gsis_id", keep="last")
        .set_index("gsis_id")
        .status
    )
    a["roster_status"] = a.player_id.map(live) if use_injury else None
    a["out"] = a.report.isin(["Out", "IR", "Suspended"]) | a.roster_status.isin(
        ["RES", "INA", "DEV", "EXE", "CUT"]
    )
    a["starter"] = False
    a["target_x"] = 1.0
    a["carry_x"] = 1.0
    return a.sort_values(["pos", "order"]).reset_index(drop=True)


def make_options(v, game):
    ok = not game.final and pd.notna(game.kickoff) and game.kickoff > pd.Timestamp(utcnow())
    return pd.concat([candidates(v, t, ok) for t in (game.away_team, game.home_team)], ignore_index=True)


def adjust_options(options, edits):
    a = options.copy()
    for c in ["out", "starter", "target_x", "carry_x"]:
        if c in edits:
            update = edits.set_index(["team", "player_id"])[c]
            a[c] = (
                a.set_index(["team", "player_id"])
                .index.map(update)
                .to_series(index=a.index)
                .fillna(a[c])
            )
    return a


def positional(v, role, opp, field="yards"):
    row = v.dv.get((role, opp))
    if row is None or not np.isfinite(getattr(row, field + "_vs_avg")):
        return 0.0
    return np.clip(getattr(row, field + "_vs_avg") / 100, -0.7, 0.7) * row.games / (row.games + 7)


def lineup(v, options, team, opp, weights):
    a = options[(options.team == team) & ~options.out.astype(bool)].copy()
    a = a.sort_values(["starter", "priority"], ascending=False)
    a = a[(a.pos != "QB") | (a.pos.eq("QB").cumsum() == 1)].copy()
    if (a.pos == "QB").sum() != 1 or len(a) < 2:
        raise ValueError("Select an available quarterback and skill players for " + team)
    a["role"] = a.pos + (a.groupby("pos").cumcount() + 1).astype(str)
    a = a.sort_values("pos").reset_index(drop=True)
    f = a.fillna({k: 0 for k in a.select_dtypes(include="number").columns})
    ws, wr, wm, wi = weights
    # Season signal plus a centred recent change. The last three are for display.
    form = wr / max(0.01, ws + wr)
    quality = f.games / (f.games + 2)
    tg = (f.target_share + form * (f.target_share_5 - f.target_share)).clip(lower=0)
    cr = (f.carry_share + form * (f.carry_share_5 - f.carry_share)).clip(lower=0)
    tg_prior = a.role.map(
        {"WR1": 0.21, "WR2": 0.16, "WR3": 0.10, "TE1": 0.145, "TE2": 0.044, "RB1": 0.10, "RB2": 0.055}
    ).fillna(0.008)
    cr_prior = a.role.map(
        {"RB1": 0.585, "RB2": 0.225, "QB1": 0.135, "WR1": 0.012, "WR2": 0.009, "WR3": 0.007}
    ).fillna(0.002)
    tg = (quality * tg + (1 - quality) * tg_prior) * np.where(a.pos == "QB", 0, 1)
    cr = quality * cr + (1 - quality) * cr_prior
    snap_mod = np.where(a.snap.isna(), 1, np.clip(0.85 + 0.3 * f.snap, 0.85, 1.15))
    route_mod = np.where(a.route_rate.isna(), 1, np.clip(0.9 + 0.2 * f.route_rate, 0.9, 1.1))
    tdef = np.array([positional(v, role_for(r, "targets"), opp, "targets") for r in a.role])
    cdef = np.array([positional(v, role_for(r, "carries"), opp, "carries") for r in a.role])
    recdef = np.array([positional(v, role_for(r, "receiving_yards"), opp, "ypr") for r in a.role])
    rushdef = np.array([positional(v, role_for(r, "rushing_yards"), opp, "ypc") for r in a.role])
    tg = tg * snap_mod * route_mod * (1 + wm * tdef) * a.target_x.astype(float)
    cr = cr * (1 + wm * cdef) * a.carry_x.astype(float)
    rz_t = (f.rz_targets + 0.55 * f.end_targets) * a.target_x
    rz_c = (f.rz_carries + 0.9 * f.goal_carries) * a.carry_x

    def norm(x):
        if x.sum() <= 0:
            raise ValueError("At least one nonzero target and carry allocation required.")
        return np.asarray(x / x.sum(), float)

    tg, cr = norm(tg), norm(cr)
    rt = norm(2 * tg + rz_t.to_numpy())
    rc = norm(2 * cr + rz_c.to_numpy())
    prior_cp = a.pos.map({"RB": 0.77, "WR": 0.62, "TE": 0.70, "QB": 0.6})
    cp = (f.receptions * f.games + prior_cp * 35) / (f.targets * f.games + 35)
    typical = a.pos.map({"RB": 7.8, "WR": 12.5, "TE": 10.6, "QB": 9.0})
    ypr = (f.receiving_yards * f.games + typical * 25) / (f.receptions * f.games + 25)
    ypc = (f.rushing_yards * f.games + 4.25 * 55) / (f.carries * f.games + 55)
    a["target_mix"] = tg
    a["carry_mix"] = cr
    a["rz_target_mix"] = rt
    a["rz_carry_mix"] = rc
    sk = np.array(
        [
            cp - np.dot(cp, tg),
            ypr / np.dot(ypr, tg) * (1 + wm * recdef),
            ypc / np.dot(ypc, cr) * (1 + wm * rushdef),
        ]
    ).T
    return a, sk


def parameters(v, team, opp, home, rest, qb, weights, wind, rain, pass_shift):
    base, off, recent, de, _ = v.base
    ws, wr, wm, wi = weights
    if team not in off.index or opp not in de.index:
        raise ValueError("Missing prior team games.")
    # Residual strength of schedule is already applied to the three deviations.
    a = base + ws * off.loc[team] + wr * recent.loc[team] + wm * de.loc[opp]
    sit = wi / 0.1
    field = sit * (home * 0.5 + np.clip(rest, -5, 5) * 0.045)
    weather = sit * (max(0, wind - 10) * 0.0025 + rain * 0.018)
    baseline = base.comp_rate
    qn = 0 if pd.isna(qb.games) else qb.games * qb.attempts
    qdelta = (qb.completions / max(1, qb.attempts) - baseline) * qn / (qn + 120) if qn > 0 else -0.023
    backup = -0.019 if qb.depth > 1 else 0.0
    strength = ws * off.loc[team, "epa"] + wr * recent.loc[team, "epa"] + wm * de.loc[opp, "epa"]
    return np.array(
        [
            0.6 * a.neutral_pass + 0.4 * a.pass_rate + pass_shift - 0.45 * weather,
            a.sack_rate,
            a.int_rate,
            a.comp_rate + 0.2 * qdelta + 0.6 * backup + field * 0.008 - weather,
            a.ypr / base.ypr + field * 0.012 - 0.42 * weather + 0.6 * backup,
            a.ypc / base.ypc + field * 0.01,
            a.fumble_rate + rain * 0.001,
            a.pace - base.pace,
            a.red_zone - base.red_zone,
            strength,
            a.start_yards_to_goal - base.start_yards_to_goal,
            max(0, wind - 10) * 0.006 + rain * 0.025,
        ],
        float,
    )

"""Walk forward within a single season. Market data are joined only for scoring."""

import json
import time

import numpy as np
import pandas as pd

from engine import prepare, simulate, first_quarter
from features import WEIGHTS, prior_roles, role_logs, week_view
from feeds import ROOT, folder_for, load
from markets import DEFAULT_LINES, STATS, reference_lines, dec, masks, players, values

GRID = [WEIGHTS, (55, 15, 20, 10), (35, 20, 35, 10), (40, 35, 15, 10)]


def game_row(g, s, v):
    score = s["teams"][:, :, 0].astype(float)
    m = score[:, 1] - score[:, 0]
    avg = v.t.groupby("team").points.mean()
    base = avg[g.home_team] - avg[g.away_team]
    return dict(
        game_id=g.game_id,
        week=g.week,
        n=len(m),
        p_home=(m > 0).mean() + 0.5 * (m == 0).mean(),
        y_home=0.5 if g.result == 0 else float(g.result > 0),
        margin=m.mean(),
        actual_margin=g.result,
        base_margin=base,
        market_margin=g.spread_line,
        total=score.sum(1).mean(),
        actual_total=g.total,
        base_total=avg[g.home_team] + avg[g.away_team],
        market_total=g.total_line,
        away=score[:, 0].mean(),
        home=score[:, 1].mean(),
        actual_home=g.home_score,
        actual_away=g.away_score,
        home_base=avg[g.home_team],
        away_base=avg[g.away_team],
    )


def player_rows(g, s, v, truth, hist, offers=None):
    logs = []
    roi = []
    unmatched = 0
    for i, j, p in players(s):
        key = (g.game_id, p.team, p.player_id)
        if key not in truth:
            unmatched += 1
            continue
        actual = truth[key]
        prior = hist.get((p.team, p.player_id))
        for c in STATS[p.pos]:
            x = values(s, i, j, c)
            line = reference_lines(s)[c]
            y = getattr(actual, c)
            logs.append(
                (
                    g.game_id,
                    g.week,
                    p.team,
                    p.player_id,
                    p.name,
                    p.pos,
                    p.role,
                    c,
                    x.mean(),
                    y,
                    getattr(prior, c, np.nan),
                    line,
                    (x > line).mean(),
                    float(y > line),
                )
            )
            if offers is not None and (*key, c) in offers:
                for r in offers[(*key, c)]:
                    h, u = masks(x, r.line, r.side)
                    expectation = h.mean() * dec(r.odds) + u.mean() - 1
                    hit, push = masks(np.array([y]), r.line, r.side)
                    roi.append(
                        dict(
                            game_id=g.game_id,
                            player=p.name,
                            stat=c,
                            line=r.line,
                            side=r.side,
                            odds=r.odds,
                            source=r.source,
                            ev=expectation,
                            profit=dec(r.odds) * int(hit[0]) + int(push[0]) - 1,
                        )
                    )
    return logs, roi, unmatched


def historical_odds(rows, schedule):
    if rows is None:
        return None
    lookup = schedule.set_index("game_id").kickoff
    d = {}
    for r in rows.itertuples():
        ts = pd.Timestamp(r.captured_utc)
        if (
            ts.tzinfo is None
            or pd.isna(ts)
            or r.game_id not in lookup
            or not ts < lookup[r.game_id]
            or str(r.verified).lower() != "true"
            or pd.isna(r.source)
            or not str(r.source).strip()
        ):
            raise ValueError("Verified odds need a source and a timestamp before kickoff.")
        dec(r.odds)
        masks(np.array([0]), float(r.line), r.side)
        d.setdefault((r.game_id, r.team, r.player_id, r.stat), []).append(r)
    return d


def game_metrics(a):
    if a.empty:
        return {}
    ok = a.actual_margin != 0
    r = dict(
        games=len(a),
        wins_accuracy=((a.margin[ok] > 0) == (a.actual_margin[ok] > 0)).mean(),
        brier=((a.p_home - a.y_home) ** 2).mean(),
        baseline_accuracy=((a.base_margin[ok] > 0) == (a.actual_margin[ok] > 0)).mean(),
        market_accuracy=(
            (a.market_margin[ok & a.market_margin.notna()] > 0)
            == (a.actual_margin[ok & a.market_margin.notna()] > 0)
        ).mean(),
    )
    for c in ["margin", "total", "score"]:
        for src in ["", "base_", "market_"]:
            if c == "score":
                if src == "market_":
                    continue
                diff = pd.concat(
                    [
                        a[side + ("_base" if src else "")] - a["actual_" + side]
                        for side in ["home", "away"]
                    ]
                )
            else:
                diff = a[src + c] - a["actual_" + c]
            r[src + c + "_mae"] = diff.abs().mean()
            r[src + c + "_rmse"] = np.sqrt((diff**2).mean())
            r[src + c + "_bias"] = diff.mean()
    return r


def errors(p, cols=("pos", "stat")):
    x = p.assign(
        error=p.pred - p.actual,
        ae=(p.pred - p.actual).abs(),
        sq=(p.pred - p.actual) ** 2,
        base_ae=(p.baseline - p.actual).abs(),
        same_ae=(p.pred - p.actual).abs().where(p.baseline.notna()),
        correct=((p.prob > 0.5) == p.event).astype(float),
        bs=(p.prob - p.event) ** 2,
    )
    e = (
        x.groupby(list(cols), observed=True)
        .agg(
            n=("ae", "size"),
            mae=("ae", "mean"),
            rmse=("sq", "mean"),
            bias=("error", "mean"),
            brier=("bs", "mean"),
            accuracy=("correct", "mean"),
            baseline_n=("base_ae", "count"),
            baseline_mae=("base_ae", "mean"),
            matched_mae=("same_ae", "mean"),
        )
        .reset_index()
    )
    e.rmse = np.sqrt(e.rmse)
    return e


def bins(prob, y):
    z = pd.DataFrame(dict(p=prob, actual=y))
    z["range"] = pd.cut(z.p, bins=np.linspace(0, 1, 11), include_lowest=True).astype(str)
    z["correct"] = ((z.p > 0.5) == (z.actual > 0.5)).astype(float)
    z["bs"] = (z.p - z.actual) ** 2
    return (
        z.groupby("range")
        .agg(
            n=("p", "size"),
            forecast=("p", "mean"),
            observed=("actual", "mean"),
            accuracy=("correct", "mean"),
            brier=("bs", "mean"),
        )
        .reset_index()
        .sort_values("forecast")
    )


def run(d, first=2, last=22, n=5000, weights=WEIGHTS, tune=False, split=9, progress=None, odds=None):
    s = d["schedule"]
    selected = s[s.final & s.week.between(max(2, first), last)]
    if selected.empty:
        raise ValueError("No eligible completed games.")
    verified = historical_odds(odds, s)
    roles = prior_roles(d)
    logs = role_logs(d, roles)
    truth = {(r.game_id, r.team, r.player_id): r for r in d["players"].itertuples()}
    grid = [tuple(weights)] + [x for x in GRID if x != tuple(weights)] if tune else [tuple(weights)]
    matches = [[] for _ in grid]
    forecasts = []
    q1_forecasts = []
    q1 = d.get("q1_players")
    q1_truth = ({(r.game_id, r.team, r.player_id): r for r in q1.itertuples()}
                if q1 is not None and not q1.empty else {})
    roi = []
    unmatched = 0
    skips = []
    started = time.perf_counter()
    i = 0
    for week, games in selected.groupby("week"):
        view = week_view(d, roles, logs, week)
        hist = view.p.groupby(["team", "player_id"])[list(DEFAULT_LINES)].mean().to_dict("index")
        from types import SimpleNamespace

        hist = {k: SimpleNamespace(**a) for k, a in hist.items()}
        if q1_truth:
            earlier = q1[q1.week < week]
            history = earlier.groupby(["team", "player_id"])[list(DEFAULT_LINES)].mean().to_dict("index")
            q1_history = {k: SimpleNamespace(**a) for k, a in history.items()}
        for g in games.itertuples():
            for j, w in enumerate(grid):
                try:
                    plan = prepare(view, g, weights=w)
                except ValueError as e:
                    skips.append([g.game_id, str(e)])
                    break
                s1 = simulate(plan, n, 2026 + int(g.Index) * 101)
                matches[j].append(game_row(g, s1, view))
                if j == 0:
                    a, b, c = player_rows(g, s1, view, truth, hist, verified)
                    forecasts += a
                    if q1_truth:
                        q1_rows, _, _ = player_rows(g, first_quarter(s1), view, q1_truth, q1_history)
                        q1_forecasts.extend(q1_rows)
                    roi += b
                    unmatched += c
            i += 1
            if progress:
                progress(i, len(selected), time.perf_counter() - started)
    if not matches[0]:
        raise ValueError("No supported games • check depth and usage coverage.")
    trials = []
    for j, w in enumerate(grid):
        a = pd.DataFrame(matches[j])
        train = a[a.week <= split]
        test = a[a.week > split]
        m = game_metrics(train)
        val = game_metrics(test)
        trials.append(
            dict(
                weights="/".join(map(str, w)),
                train_n=len(train),
                train_brier=m.get("brier"),
                holdout_n=len(test),
                holdout_brier=val.get("brier"),
                holdout_margin_mae=val.get("margin_mae"),
            )
        )
    trials = pd.DataFrame(trials)
    trials["selected"] = False
    if tune and trials.train_n.min() > 0:
        trials.loc[trials.train_brier.idxmin(), "selected"] = True
    p = pd.DataFrame(
        forecasts,
        columns="game_id week team player_id name pos role stat pred actual baseline line prob event".split(),
    )
    return dict(
        games=pd.DataFrame(matches[0]),
        players=p,
        q1_players=pd.DataFrame(q1_forecasts, columns=p.columns),
        roi=pd.DataFrame(roi),
        tuning=trials,
        meta=dict(
            season=d["meta"]["season"],
            updated=d["meta"]["updated"],
            sample=n,
            split=split,
            weights=list(weights),
            skipped=skips,
            unmatched_players=unmatched,
            elapsed=time.perf_counter() - started,
        ),
    )


def stability(d, game_ids, reps=4, weights=WEIGHTS, progress=None):
    r = prior_roles(d)
    l = role_logs(d, r)
    rows = []
    started = time.perf_counter()
    for gi, game_id in enumerate(game_ids):
        g = d["schedule"].set_index("game_id", drop=False).loc[game_id]
        v = week_view(d, r, l, g.week)
        plan = prepare(v, g, weights=weights)
        for rep in range(reps):
            s = simulate(plan, 50000, 10241 + rep * 7919 + gi * 121)
            for k in [5000, 10000, 25000, 50000]:
                a = s["teams"][:k, :, 0]
                qb = values(s, 0, 0, "passing_yards")[:k]
                rows.append(
                    dict(
                        game_id=game_id,
                        rep=rep,
                        n=k,
                        home_win=(a[:, 1] > a[:, 0]).mean(),
                        total=a.sum(1).mean(),
                        away_qb_yards=qb.mean(),
                        away_qb_225=(qb >= 225).mean(),
                    )
                )
            if progress:
                progress(gi * reps + rep + 1, len(game_ids) * reps, time.perf_counter() - started)
    return pd.DataFrame(rows)


def save_report(result, path):
    path.mkdir(exist_ok=True, parents=True)
    for k in ["games", "players", "q1_players", "tuning", "roi"]:
        result[k].to_parquet(path / (k + ".parquet"), index=False, compression="zstd")
    (path / "meta.json").write_text(json.dumps(result["meta"], indent=2))
    a = result["games"]
    pd.Series(game_metrics(a)).to_csv(path / "game_metrics.csv")
    errors(result["players"]).to_csv(path / "player_metrics.csv", index=False)
    if not result["q1_players"].empty:
        errors(result["q1_players"]).to_csv(path/"q1_player_metrics.csv", index=False)
    result["tuning"].to_csv(path / "weight_trials.csv", index=False)
    bins(a.p_home, a.y_home).to_csv(path / "calibration.csv", index=False)


def read_report(path):
    if not (path / "meta.json").exists():
        return None
    return dict(
        meta=json.loads((path / "meta.json").read_text()),
        q1_players=pd.read_parquet(path/"q1_players.parquet") if (path/"q1_players.parquet").exists() else pd.DataFrame(),
        **{k: pd.read_parquet(path / (k + ".parquet")) for k in ["games", "players", "tuning", "roi"]},
    )


if __name__ == "__main__":
    import sys

    y = int(sys.argv[1]) if len(sys.argv) > 1 else 2026
    d = load(folder_for(y))

    def progress(i, n, sec):
        if i % 10 == 0 or i == n:
            print(i, n, round(sec, 1), flush=True)

    report = run(d, tune=True, progress=progress)
    save_report(report, ROOT / "reports" / str(y))
    print(report["meta"], game_metrics(report["games"]), report["tuning"].to_string())

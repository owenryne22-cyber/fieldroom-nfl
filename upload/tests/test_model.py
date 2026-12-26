import numpy as np
import pandas as pd
import pytest

import feeds
import review
from engine import prepare, simulate
from evaluate import game_metrics, historical_odds, read_report, run
from features import (
    COUNTS,
    ROLES,
    adjust_options,
    dvp,
    make_options,
    prior_roles,
    role_logs,
    supplements,
    week_view,
)
from feeds import PSTATS, TEAMS, folder_for, load
from markets import (
    american,
    correlation,
    players,
    price_rows,
    pricing,
    projections,
    values,
)


@pytest.fixture(scope="module")
def data():
    d = load(folder_for(2026))
    r = prior_roles(d)
    l = role_logs(d, r)
    v = week_view(d, r, l, 16)
    g = v.games[v.games.game_id == "2026_16_BUF_DEN"].iloc[0]
    return d, r, l, v, g


@pytest.fixture(scope="module")
def base(data):
    *_, v, g = data
    return simulate(prepare(v, g))


def test_snapshot(data):
    d, r, l, v, g = data
    assert len(d["schedule"]) >= 272 and d["meta"]["completed"] >= 225
    assert set(v.t.team) == set(TEAMS) and v.t.week.max() == 15
    assert (r.stamp < r.game_id.map(d["schedule"].set_index("game_id").kickoff)).all()
    # Cross-check against NFL Football Communications, 2026 Week 16 capsules.
    buf = v.t[v.t.team == "BUF"]
    assert round(buf.rush_yards.mean(), 1) == 148.5
    assert round(buf.net_pass.mean(), 1) == 230.6
    assert round(buf.points.mean(), 1) == 30.3
    assert v.rank.shape[0] == 32 * len(ROLES)
    for window in [0, 3, 5]:
        rank = dvp(l, v.t, window)
        a = rank[rank.role == "QB passing"]
        assert a.loc[a.yards.idxmin(), "yards_rank"] == 1
        assert a.games.max() <= (window or 15)
        assert rank.loc[rank.role == "Slot", "yards"].isna().all()


def test_no_future_results(data):
    d, r, l, v, g = data
    b = d.copy()
    for name in ["players", "team", "pool", "schedule"]:
        b[name] = d[name].copy()
    b["players"].loc[
        b["players"].week >= 9, ["attempts", "carries", "targets", "target_share", "passing_yards"]
    ] = 999
    b["team"].loc[b["team"].week >= 9, ["points", "comp_rate", "ypc", "epa"]] = 999
    b["pool"].loc[b["pool"].week >= 9, "yards_gained"] = 999
    b["schedule"].loc[:, ["total_line", "spread_line", "home_score", "away_score", "wind"]] = 999
    rb = prior_roles(b)
    vb = week_view(b, rb, role_logs(b, rb), 9)
    va = week_view(d, r, l, 9)
    u = simulate(prepare(va, va.games.iloc[0]), 1000)
    z = simulate(prepare(vb, vb.games.iloc[0]), 1000)
    assert np.array_equal(u["teams"], z["teams"])
    assert np.array_equal(u["box"], z["box"])


def test_all_teams(data):
    d, r, l, v, g = data
    teams = set()
    for a in v.games.itertuples():
        plan = prepare(v, a)
        teams.update(plan["meta"]["teams"])
        x = simulate(plan, 1000)
        assert x["teams"].shape == (1000, 2, 12)
        assert (x["teams"][:, :, 0] >= 0).all()
    assert teams == set(TEAMS)


def test_conservation(base):
    b = base["box"]
    t = base["teams"]
    assert len(t) == 5000
    assert (b[:, :, :, 0].sum(2) == b[:, :, :, 8].sum(2)).all()
    assert (b[:, :, :, 2].sum(2) == b[:, :, :, 9].sum(2)).all()
    assert (b[:, :, :, 3].sum(2) == b[:, :, :, 12].sum(2)).all()
    assert (b[:, :, :, 9] <= b[:, :, :, 10]).all()
    assert (b[:, :, :, 10].sum(2) <= b[:, :, :, 1].sum(2)).all()
    assert (b[:, :, :, 1].sum(2) + b[:, :, :, 6].sum(2) + t[:, :, 3] == t[:, :, 1]).all()
    assert (b[:, :, :, 15].sum((1, 2)) <= 1).all()
    assert (b[:, :, :, 14] == b[:, :, :, 12] + b[:, :, :, 7]).all()
    assert (b[:, :, :, 13] == b[:, :, :, 8] + b[:, :, :, 5]).all()
    assert (t[:, :, 0] >= 6 * (b[:, :, :, 14].sum(2) + t[:, :, 6]) + 3 * t[:, :, 5]).all()
    assert (t[:, :, 0] >= t[:, :, 7]).all()
    assert np.mean(t[:, :, 11]) > 0
    assert 53 < t[:, :, 1].mean() < 75


def test_postseason(data):
    *_, v, g = data
    g = g.copy()
    g.game_type = "DIV"
    t = simulate(prepare(v, g), 1000)["teams"]
    assert (t[:, 0, 0] != t[:, 1, 0]).all()


@pytest.mark.parametrize("n", COUNTS)
def test_count_and_seed(data, base, n):
    *_, v, g = data
    z = simulate(prepare(v, g), n)
    assert z["box"].shape[0] == n
    assert np.array_equal(z["teams"][: min(n, 5000)], base["teams"][: min(n, 5000)])


def test_injury_and_usage(data):
    *_, v, g = data
    a = make_options(v, g)
    idx = (a.team == "BUF") & (a.role == "WR1")
    assert idx.sum() == 1
    a.loc[idx, "out"] = False
    before = prepare(v, g, a)["lineups"][0]
    edits = a[["team", "player_id", "out", "target_x", "carry_x", "starter"]].copy()
    edits.loc[idx, "out"] = True
    changed = adjust_options(a, edits)
    after = prepare(v, g, changed)["lineups"][0]
    assert a.loc[idx, "player_id"].iloc[0] not in set(after.player_id)
    assert after.target_mix.sum() == pytest.approx(1.0)
    edits.loc[idx, "out"] = False
    edits.loc[idx, "target_x"] = 0.0
    z = prepare(v, g, adjust_options(a, edits))["lineups"][0]
    assert z.loc[z.role == "WR1", "target_mix"].iloc[0] == 0
    assert before.loc[before.role == "WR1", "target_mix"].iloc[0] > 0
    qb = a[(a.team == "DEN") & (a.role == "QB2")].iloc[0]
    a.loc[a.player_id == qb.player_id, ["starter", "out"]] = [True, False]
    new = prepare(v, g, a)
    assert new["lineups"][1].iloc[0].player_id == qb.player_id


def test_math(data, base):
    *_, v, g = data
    x = np.array([1, 2, 3, 4, 5])
    z = pricing(x, 3, "over", 100, -100)
    assert z["conditional"] == 0.5 and z["ev"] == pytest.approx(0)
    assert z["no_vig"] == 0.5 and z["push"] == 0.2
    assert pricing(x, 3, "at_least", 100)["hit"] == 0.6
    assert pricing(x, 3, "under", 100)["hit"] == 0.4
    assert american(0.8) == -400 and american(0.25) == 300
    with pytest.raises(ValueError):
        pricing(x, 3, "over", 45)
    a = values(base, 0, 0, "passing_yards") >= 225
    joint, ind, _ = correlation({"a": a, "b": a})
    assert joint == a.mean() and ind == pytest.approx(joint**2)
    i, j, p = next(players(base))
    offers = pd.DataFrame(
        [
            dict(
                team=p.team,
                player_id=p.player_id,
                stat="passing_yards",
                side="over",
                line=224.5,
                odds=-110,
                opposite=-110,
            )
        ]
    )
    out = price_rows(base, v, offers)
    assert out.iloc[0].screen == "Unvalidated" and out.iloc[0].hits == a.sum()
    assert np.isclose(out.iloc[0].no_vig, 0.5)
    assert set(projections(base).stat) == set(PSTATS)


def test_restore(base, tmp_path, monkeypatch):
    monkeypatch.setattr(review, "SAVE_DIR", tmp_path)
    new = review.restore(review.store_run(base))
    assert np.array_equal(base["box"], new["box"])
    assert np.array_equal(base["teams"], new["teams"])
    assert new["lineups"][0].player_id.tolist() == base["lineups"][0].player_id.tolist()
    assert review.workbook(new["lineups"][0])[:2] == b"PK"


def test_charting(data):
    d, *_ = data
    a = d["players"].query("pos=='WR'").iloc[:5][feeds.PK].assign(routes=10, alignment="Slot")
    b = d["team"].iloc[:2][["game_id", "opponent"]].assign(man_rate=0.4, zone_rate=0.6)
    s = supplements(d, a, b)
    assert s["players"].routes.sum() == 50 and s["team"].man_rate.sum() == 0.8
    with pytest.raises(ValueError):
        supplements(d, a.assign(routes=-1))


def test_historical_odds_and_calculation(data):
    d, r, l, v, g = data
    a = d["schedule"].query("week==15").iloc[0]
    who = r[(r.game_id == a.game_id) & (r.role == "QB1")].iloc[0]
    offer = pd.DataFrame(
        [
            dict(
                game_id=a.game_id,
                team=who.team,
                player_id=who.player_id,
                stat="passing_yards",
                side="over",
                line=224.5,
                odds=-110,
                captured_utc=a.kickoff - pd.Timedelta(hours=1),
                source="unit-test-only",
                verified=True,
            )
        ]
    )
    with pytest.raises(ValueError):
        historical_odds(offer.assign(captured_utc=a.kickoff), d["schedule"])
    small = d.copy()
    # Keep the entire depth lookup and truncate evaluation with the final flag.
    small["schedule"] = d["schedule"].assign(final=d["schedule"].game_id == a.game_id)
    report = run(small, 15, 15, 1000, odds=offer)
    assert len(report["games"]) == 1 and len(report["roi"]) == 1
    assert report["roi"].profit.iloc[0] == pytest.approx(100 / 110) or report["roi"].profit.iloc[0] == -1


def test_packaged_backtest():
    report = read_report(feeds.ROOT / "reports" / "2026")
    assert len(report["games"]) == 209 and report["meta"]["sample"] == 5000
    assert report["tuning"].selected.sum() == 1
    # Bundled replay with two-way player offensive stats included.
    games = report["games"]
    assert game_metrics(games)["brier"] == pytest.approx(0.2249039181)
    assert np.isclose(np.square(games.p_home - games.y_home).mean(), 0.2249039181)

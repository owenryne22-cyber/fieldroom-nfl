"""Quarter boundaries, real historical rows, saved games and RB receiving."""
import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import feeds
import review
from engine import prepare, simulate, first_quarter
from features import prior_roles, role_logs, week_view
from markets import players, projections, values
from evaluate import read_report


@pytest.fixture(scope="module")
def sim():
    data = feeds.load(feeds.folder_for(2026))
    roles = prior_roles(data)
    v = week_view(data, roles, role_logs(data, roles), 16)
    game = v.games[v.games.game_id.eq("2026_16_BUF_DEN")].iloc[0]
    return simulate(prepare(v, game))


def test_first_quarter_is_from_same_trials(sim):
    q = first_quarter(sim)
    b, t = q["box"], q["teams"]
    assert b.shape == sim["box"].shape and len(b) == 5000
    assert np.shares_memory(b, sim["q1_box"])
    for c in [1, 2, 3, 4, 6, 7, 9, 10, 12, 14, 15]:
        assert (b[..., c] <= sim["box"][..., c]).all()
    for a, c in [(0, 8), (2, 9), (3, 12)]:
        assert np.array_equal(b[..., a].sum(2), b[..., c].sum(2))
    assert (b[..., 9] <= b[..., 10]).all()
    assert (b[..., 13] == b[..., 5] + b[..., 8]).all()
    assert (b[..., 14] == b[..., 7] + b[..., 12]).all()
    assert (b[..., 15].sum((1, 2)) <= 1).all()
    assert (b[..., 1].sum(2) + b[..., 6].sum(2) + t[..., 3] == t[..., 1]).all()
    assert (t[..., 0] <= sim["teams"][..., 7]).all()
    assert 10 < t[..., 1].mean() < 21
    assert np.any(b[..., 9] > 0) and not np.array_equal(b[..., 9], sim["box"][..., 9] // 4)


def test_running_backs_in_both_periods(sim):
    for s in [sim, first_quarter(sim)]:
        out = projections(s)
        for i, j, p in players(s):
            if p.pos != "RB":
                continue
            row = out[(out.player_id == p.player_id) & (out.stat == "receptions")].iloc[0]
            a = values(s, i, j, "receptions")
            assert row.hits == (a > row.line).sum()
            assert np.isclose(row["mean"], a.mean())
            assert (a <= values(s, i, j, "targets")).all()
            assert row.line == (0.5 if "period" in s["meta"] else 3.5)


def test_quarter_history_and_replay():
    d = feeds.load(feeds.folder_for(2026))
    q = d["q1_players"]
    assert q.game_id.nunique() >= 225 and not q.duplicated(feeds.PK).any()
    full = d["players"].set_index(feeds.PK)
    counts = q.set_index(feeds.PK)
    assert (counts.receptions <= full.reindex(counts.index).receptions).all()
    assert (q.receptions <= q.targets).all()
    assert (q[q.pos == "RB"].receptions.sum() >= 442)
    assert (q.groupby("game_id").first_td.sum() <= 1).all()
    hist = q[q.game_id.eq("2026_01_BUF_HOU") & q.team.eq("BUF")]
    assert hist.receptions.sum() == hist.completions.sum() and hist.receptions.sum() > 0
    evaluation = read_report(feeds.ROOT / "reports" / "2026")["q1_players"]
    assert evaluation.game_id.nunique() == 209
    for r in evaluation.query("pos=='RB' and stat=='receptions'").iloc[::100].itertuples():
        assert r.actual == counts.loc[(r.game_id, r.team, r.player_id), "receptions"]
        earlier = q[(q.week < r.week) & (q.team == r.team) & (q.player_id == r.player_id)]
        assert np.isclose(r.baseline, earlier.receptions.mean(), equal_nan=True)


def test_legacy_and_new_saves(sim, monkeypatch, tmp_path):
    monkeypatch.setattr(review, "SAVE_DIR", tmp_path)
    exact = review.restore(review.store_run(sim))
    for key in ["box", "teams", "q1_box", "q1_teams"]:
        assert np.array_equal(sim[key], exact[key])
    before = {k: v for k, v in sim.items() if not k.startswith("q1_")}
    legacy = review.restore(review.store_run(before))
    assert np.array_equal(legacy["box"], sim["box"])
    with pytest.raises(ValueError, match="predates"):
        first_quarter(legacy)


def test_dashboard_rb_and_period(monkeypatch):
    monkeypatch.setattr(feeds, "refresh", lambda y: None)
    ui = AppTest.from_file(str(feeds.ROOT / "app.py"), default_timeout=80).run()
    ui.sidebar.radio[0].set_value("Player Projections").run()
    ui.radio(key="player_period").set_value("1Q").run()
    ui.radio(key="projection_view").set_value("RB receiving").run()
    for period in ["1Q", "Full game"]:
        ui.radio(key="player_period").set_value(period).run()
        assert not ui.error and not ui.exception
        board = ui.dataframe[0].value
        result = ui.session_state["result"]
        s = first_quarter(result) if period == "1Q" else result
        for i, j, p in players(s):
            if p.pos == "RB":
                row = board[(board.Team == p.team) & (board.Role == p.role)].iloc[0]
                rec = values(s, i, j, "receptions")
                assert np.isclose(row.Receptions, rec.mean())
                for k in [1, 2, 3]:
                    assert np.isclose(row[f"{k}+"], 100 * (rec >= k).mean())
    ui.radio(key="player_period").set_value("1Q").run()
    ui.radio(key="projection_view").set_value("All players").run()
    ui.selectbox(key="all_event").set_value("Receptions").run()
    assert ui.dataframe[0].value.Role.str.startswith("RB").any()
    for name in ["Defence vs. Position", "Player Prop Analysis", "Alternate Lines",
                 "Touchdown Probabilities", "Correlation Simulator"]:
        ui.sidebar.radio[0].set_value(name).run()
        assert ui.radio(key="player_period").value == "1Q"
        assert not ui.error and not ui.exception


def test_quarter_first_touchdown_ranking_and_older_runs(monkeypatch):
    monkeypatch.setattr(feeds, "refresh", lambda y: None)
    ui = AppTest.from_file(str(feeds.ROOT / "app.py"), default_timeout=80).run()
    ui.sidebar.radio[0].set_value("Touchdown Probabilities").run()
    ui.radio(key="player_period").set_value("1Q").run()
    full = ui.session_state["result"]
    q = first_quarter(full)
    board = ui.dataframe[0].value
    assert board.Hits.is_monotonic_decreasing
    assert board.Hits.sum() == q["box"][..., 15].sum()
    assert 0 < board.Hits.sum() < full["box"][..., 15].sum()
    for i, j, p in players(q):
        row = board[(board.Team == p.team) & (board.Role == p.role)].iloc[0]
        assert row.Hits == values(q, i, j, "first_td").sum()
    ui.session_state["result"] = {k:v for k,v in full.items() if not k.startswith("q1_")}
    ui.session_state["lastkey"] = "saved"
    ui.run()
    assert any("older saved game" in e.value for e in ui.info)
    assert not ui.exception and not ui.error
    ui.radio(key="player_period").set_value("Full game").run()
    assert ui.dataframe[0].value.Hits.sum() == full["box"][..., 15].sum()
    assert not ui.exception and not ui.error

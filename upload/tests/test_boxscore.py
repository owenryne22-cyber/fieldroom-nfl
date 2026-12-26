import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import feeds
from review import SAVE_DIR, restore
from engine import first_quarter
from boxscore import VIEWS, summarize, team_stats, representative


@pytest.fixture(scope="module")
def run():
    return restore(next(SAVE_DIR.glob("*BUF_DEN*.npz")))


@pytest.mark.parametrize("quarter", [True, False])
def test_aggregate_and_examples(run, quarter):
    s = first_quarter(run) if quarter else run
    b, a = s["box"], s["teams"]
    for mode, reduce in zip(VIEWS, (np.mean, np.median)):
        frames, total, idx, _, blank = summarize(s, mode)
        assert idx is None and total == reduce(a[:, :, 0].sum(1))
        assert blank == ((b[..., 14].sum((1,2)) + a[..., 6].sum(1)) == 0).mean()
        assert np.allclose(frames["Teams"]["Points"], reduce(a[:, :, 0], axis=0))
        for i, lineup in enumerate(s["lineups"]):
            for j, p in enumerate(lineup.itertuples()):
                board = frames["Touchdowns"]
                row = board[(board.Team == p.team) & (board.Player == p.name)].iloc[0]
                assert row["Any TD %"] == 100*(b[:, i, j, 14]>0).mean()
                assert row["First TD %"] == 100*b[:, i, j, 15].mean()
                assert row["TDs"] == reduce(b[:, i, j, 14])
    data = team_stats(s)
    idx = representative(data)
    features = np.column_stack([data[c] for c in ("Points","Plays","Turnovers","Pass yards","Rush yards")])
    assert idx == (((features - features.mean(0))/features.std(0))**2).sum(1).argmin()
    first_def = (a[..., 6].sum(1)>0) & (b[..., 15].sum((1,2))==0)
    scoreless = (a[..., 6].sum(1)+b[..., 14].sum((1,2))==0)
    for k in [idx, *np.flatnonzero(first_def)[:2], *np.flatnonzero(scoreless)[:1], *range(5)]:
        frames,total,trial,first,_ = summarize(s, VIEWS[2] if k==idx else VIEWS[3], k)
        assert k == trial and total == a[k,:,0].sum()
        assert bool(first) == (not scoreless[k])
        td = frames["Touchdowns"]
        for i, team in enumerate(s["meta"]["teams"]):
            scorers = td[td.Team == team] if len(td) else pd.DataFrame(columns=["TDs","Catch","Rush"])
            assert scorers.TDs.sum() == b[k,i,:,14].sum() + a[k,i,6]
            assert scorers.Catch.sum() == b[k,i,:,3].sum()
            assert scorers.Rush.sum() == b[k,i,:,7].sum()
            assert frames["Teams"].iloc[i]["Pass yards"] == b[k,i,:,8].sum()


def test_box_dashboard(monkeypatch):
    monkeypatch.setattr(feeds, "refresh", lambda y: None)
    ui = AppTest.from_file(str(feeds.ROOT / "app.py"), default_timeout=120).run()
    ui.sidebar.radio[0].set_value("Projected Box Score").run()
    assert ui.selectbox(key="box_mode").value == VIEWS[0]
    for mode in VIEWS:
        ui.selectbox(key="box_mode").set_value(mode).run()
        for period in ["1Q", "Full game"]:
            ui.radio(key="player_period").set_value(period).run()
            assert not ui.error and not ui.exception
            assert len(ui.metric)==4
            if mode in VIEWS[:2]:
                assert ui.dataframe[0].value["Any TD %"].is_monotonic_decreasing
            if mode == VIEWS[3]:
                if period == "1Q":
                    k = ui.session_state["box_trial"]
                assert ui.session_state["box_trial"] == k
    ui.button(key="box_draw").click().run()
    assert ui.session_state["box_trial"] != k
    assert not ui.error and not ui.exception

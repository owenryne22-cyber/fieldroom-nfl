from streamlit.testing.v1 import AppTest

import feeds


def test_pages(monkeypatch):
    # Keep automated UI checks offline even if the local snapshot has aged.
    monkeypatch.setattr(feeds, "refresh", lambda y: None)
    t = AppTest.from_file(str(feeds.ROOT / "app.py"), default_timeout=70).run()
    assert not t.exception and not t.error
    assert len(t.sidebar.radio[0].options) == 15
    for name in t.sidebar.radio[0].options:
        t.sidebar.radio[0].set_value(name).run()
        assert not t.exception and not t.error, name


def test_simple_probabilities(monkeypatch):
    import numpy as np
    from markets import values

    monkeypatch.setattr(feeds, "refresh", lambda y: None)
    ui = AppTest.from_file(str(feeds.ROOT / "app.py"), default_timeout=70).run()
    ui.sidebar.radio[0].set_value("Player Projections").run()
    assert not ui.exception and not ui.error
    summary = ui.dataframe[0].value
    assert summary.columns.tolist() == ["Stat", "Average", "Line", "Over %", "Under %"]
    assert summary.iloc[0]["Stat"] == "Passing yards"
    assert np.allclose(summary["Over %"] + summary["Under %"], 100)
    x = values(ui.session_state["result"], 0, 0, "passing_yards")
    assert np.isclose(summary.iloc[0]["Over %"], (x > 224.5).mean() * 100)
    ui.number_input(key="proj_passing_yards").set_value(224.0).run()
    whole = ui.dataframe[0].value
    assert np.allclose(whole[["Over %", "Under %", "Push %"]].sum(axis=1), 100)
    assert np.isclose(whole.iloc[0]["Push %"], (x == 224).mean() * 100)
    assert np.isclose(whole.iloc[0]["Under %"], (x < 224).mean() * 100)
    ui.toggle(key="detail_on").set_value(True).run()
    assert not ui.exception and not ui.error
    detail = ui.dataframe[0].value
    assert {"Median", "10th percentile", "90th percentile", "Std. deviation", "Times over"} <= set(detail.columns)
    assert (detail["Over %"] == whole["Over %"]).all()
    ui.toggle(key="detail_on").set_value(False).run()
    assert "Median" not in ui.dataframe[0].value


def test_leaderboard_filters_and_shared_lines(monkeypatch):
    import numpy as np
    import pandas as pd
    from markets import players, values, american

    monkeypatch.setattr(feeds, "refresh", lambda y: None)
    t = AppTest.from_file(str(feeds.ROOT / "app.py"), default_timeout=70).run()
    t.sidebar.radio[0].set_value("Touchdown Probabilities").run()
    assert not t.exception and not t.error
    result = t.session_state["result"]
    game = result["meta"]["game"]
    n = len(result["box"])
    board = t.dataframe[0].value
    assert board.Hits.is_monotonic_decreasing
    assert board["Game rank"].equals(board.Hits.rank(method="min", ascending=False).astype(int))
    assert set(board.Team) == set(result["meta"]["teams"])
    assert len(board) == len(list(players(result)))
    assert board.Hits.sum() <= n
    for i, j, player in players(result):
        r = board[(board.Team == player.team) & (board.Role == player.role)].iloc[0]
        hits = int(values(result, i, j, "first_td").sum())
        assert r.Hits == hits and np.isclose(r["Chance %"], 100 * hits / n)
    t.toggle(key="td_odds").set_value(True).run()
    top = t.dataframe[0].value.iloc[0]
    assert top["Fair odds"] == american(top.Hits / n)
    team = result["meta"]["teams"][1]
    t.selectbox(key=f"td_{game}_team").set_value(team).run()
    t.multiselect(key=f"td_{game}_positions").set_value(["WR", "TE"]).run()
    z = t.dataframe[0].value
    expected = board[(board.Team == team) & board.Role.str.startswith(("WR","TE"))]
    pd.testing.assert_frame_equal(z[board.columns],expected.reset_index(drop=True))
    t.text_input(key=f"td_{game}_name").set_value("___no matching player___").run()
    assert len(t.dataframe)==0 and not t.exception and not t.error
    t.text_input(key=f"td_{game}_name").set_value("").run()
    t.selectbox(key="td_event").set_value("Anytime TD").run()
    assert t.dataframe[0].value.Hits.is_monotonic_decreasing
    assert not t.exception and not t.error
    t.sidebar.radio[0].set_value("Player Projections").run()
    t.radio(key="projection_view").set_value("All players").run()
    assert not t.exception and not t.error
    pd.testing.assert_frame_equal(t.dataframe[0].value, board)
    t.selectbox(key="all_event").set_value("Receiving yards").run()
    t.selectbox(key="all_rule").set_value("at_least").run()
    t.number_input(key=f"all_{game}_receiving_yards_at_least_line").set_value(25.0).run()
    assert not t.exception and not t.error
    all_players = t.dataframe[0].value
    assert all_players.Hits.is_monotonic_decreasing
    for i,j,player in players(result):
        if player.pos=="QB":
            continue
        row = all_players[(all_players.Team == player.team) & (all_players.Role == player.role)].iloc[0]
        assert row.Hits == (values(result,i,j,"receiving_yards")>=25).sum()


def test_bundled_first_scorer_rankings(monkeypatch):
    from review import SAVE_DIR,restore
    monkeypatch.setattr(feeds, "refresh", lambda y: None)
    ui=AppTest.from_file(str(feeds.ROOT / "app.py"), default_timeout=70).run()
    ui.sidebar.radio[0].set_value("Touchdown Probabilities").run()
    for name,expected,hits in [("BUF_DEN","James Cook III",700),("LA_SEA","Jaxon Smith-Njigba",848)]:
        stored=restore(sorted(SAVE_DIR.glob(f"2026_16_{name}_*.npz"))[0])
        ui.selectbox(key="week2026").set_value(16).run()
        ui.selectbox(key="game202616").set_value(stored["meta"]["game"]).run()
        ui.session_state["result"]=stored
        ui.session_state["lastkey"]="saved"
        ui.run()
        assert not ui.exception and not ui.error
        row=ui.dataframe[0].value.iloc[0]
        assert row.Player==expected and row.Hits==hits
        assert row["Chance %"]==hits/50

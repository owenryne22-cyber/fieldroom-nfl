"""Custom selections never silently become someone else's line or price."""
import pytest
from streamlit.testing.v1 import AppTest
import feeds
from markets import DEFAULT_LINES, Q1_DEFAULTS


@pytest.fixture
def ui(monkeypatch):
    monkeypatch.setattr(feeds, "refresh", lambda y: None)
    t = AppTest.from_file(str(feeds.ROOT / "app.py"), default_timeout=80).run()
    t.sidebar.radio[0].set_value("Player Projections").run()
    assert not t.exception and not t.error
    return t


def test_projection_default_and_player_switch(ui):
    key = "proj_passing_yards"
    assert ui.number_input(key=key).value is None
    ui.number_input(key=key).set_value(199.5).run()
    assert ui.dataframe[0].value.iloc[0].Line == 199.5
    ui.button(key="default_player").click().run()
    assert ui.number_input(key=key).value is None
    assert ui.dataframe[0].value.iloc[0].Line == DEFAULT_LINES["passing_yards"]
    ui.number_input(key=key).set_value(0.0).run()
    assert ui.dataframe[0].value.iloc[0].Line == 0
    ui.number_input(key=key).set_value(None).run()
    assert ui.dataframe[0].value.iloc[0].Line == DEFAULT_LINES["passing_yards"]
    pick = ui.selectbox(key="project_player")
    backs = [p for p in pick.options if "/  RB" in p]
    pick.set_value(backs[0]).run()
    ui.selectbox(key="projection_stat").set_value("receptions").run()
    ui.number_input(key="proj_receptions").set_value(8.5).run()
    ui.selectbox(key="project_player").set_value(backs[1]).run()
    assert ui.selectbox(key="projection_stat").value == "receptions"
    assert ui.number_input(key="proj_receptions").value is None
    ui.number_input(key="proj_receptions").set_value(2.5).run()
    ui.radio(key="player_period").set_value("1Q").run()
    assert ui.number_input(key="q1_proj_receptions").value is None
    row = ui.dataframe[0].value.query("Stat=='Receptions'").iloc[0]
    assert row.Line == Q1_DEFAULTS["receptions"]
    ui.radio(key="player_period").set_value("Full game").run()
    assert ui.number_input(key="proj_receptions").value is None
    ui.number_input(key="proj_receptions").set_value(2.5).run()
    ui.selectbox(key="projection_stat").set_value("rushing_yards").run()
    assert ui.number_input(key="proj_rushing_yards").value is None
    assert not ui.exception and not ui.error


def test_book_form_and_saved_offers(ui):
    ui.sidebar.radio[0].set_value("Player Prop Analysis").run()
    game = ui.session_state["result"]["meta"]["game"]
    ui.number_input(key="book_line").set_value(221.5)
    ui.number_input(key="book_price").set_value(-110)
    ui.number_input(key="opposite_price").set_value(-105).run()
    ui.button(key="add_offer").click().run()
    assert not ui.error and not ui.exception
    assert ui.session_state["offers" + game][0]["line"] == 221.5
    for k in ["book_line", "book_price", "opposite_price"]:
        assert ui.number_input(key=k).value is None
    ui.number_input(key="book_line").set_value(190.5).run()
    ui.button(key="clear_book").click().run()
    assert ui.number_input(key="book_line").value is None
    ui.number_input(key="book_line").set_value(200.5).run()
    ui.selectbox(key="prop_market").set_value("completions").run()
    assert ui.number_input(key="book_line").value is None
    assert len(ui.session_state["offers" + game]) == 1
    ui.radio(key="player_period").set_value("1Q").run()
    assert ui.number_input(key="q1_book_line").value is None
    assert not ui.session_state.filtered_state.get("offersq1_" + game)
    assert not ui.exception and not ui.error


def test_shared_lines_and_legs(ui):
    game = ui.session_state["result"]["meta"]["game"]
    ui.radio(key="projection_view").set_value("All players").run()
    ui.selectbox(key="all_event").set_value("Receptions").run()
    field = f"all_{game}_receptions_over_line"
    baseline = ui.dataframe[0].value.Hits.sum()
    ui.number_input(key=field).set_value(.5).run()
    assert ui.dataframe[0].value.Hits.sum() > baseline
    ui.button(key="default_leaders").click().run()
    assert ui.dataframe[0].value.Hits.sum() == baseline
    ui.sidebar.radio[0].set_value("Correlation Simulator").run()
    keys = [e.key for e in ui.number_input if e.label == "Line"]
    assert len(keys) == 2
    ui.number_input(key=keys[0]).set_value(101.0)
    ui.number_input(key=keys[1]).set_value(12.0).run()
    ui.button(key="default_leg_0").click().run()
    assert ui.number_input(key=keys[0]).value is None
    assert ui.number_input(key=keys[1]).value == 12.0
    ui.sidebar.radio[0].set_value("Game Simulator").run()
    ui.number_input(key="game_total").set_value(40.5)
    ui.number_input(key="game_spread").set_value(-2.5).run()
    ui.button(key="clear_game_lines").click().run()
    assert ui.number_input(key="game_total").value is None
    assert ui.number_input(key="game_spread").value is None
    assert not ui.error and not ui.exception

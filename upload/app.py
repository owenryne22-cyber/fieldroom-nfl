"""Fieldroom | local NFL simulation lab."""

import hashlib
import json
import time
from datetime import datetime
from io import BytesIO

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from engine import prepare, simulate, first_quarter
from evaluate import (
    bins,
    errors,
    game_metrics,
    read_report,
    run,
    save_report,
    stability,
)
from features import (
    COUNTS,
    METRICS,
    ROLES,
    WEIGHTS,
    adjust_options,
    dvp,
    make_options,
    prior_roles,
    role_logs,
    supplements,
    week_view,
)
from feeds import PSTATS, ROOT, TEAMS, folder_for, load, refresh, utcnow
from markets import (
    reference_lines,
    Q1_LINES,
    LINES,
    STATS,
    american,
    correlation,
    masks,
    players,
    price_rows,
    projections,
    stats,
    values,
)
from review import (
    SAVE_DIR,
    common_pairs,
    player_detail,
    ranking,
    restore,
    results_table,
    scripts,
    series_bank,
    store_run,
    workbook,
)

st.set_page_config(page_title="Fieldroom • NFL", page_icon="🏈", layout="wide")
S = st.session_state
MINT = "#48DCB4"
BLUE = "#7EA9FF"
GOLD = "#F1C873"
BOX_PAGE = "Projected Box Score"
PAGES = [
    "Weekly NFL Schedule",
    "Game Simulator",
    "Player Projections",
    "Defence vs. Position",
    "Offensive Rankings",
    "Defensive Rankings",
    "Player Prop Analysis",
    "Alternate Lines",
    "Touchdown Probabilities",
    "Correlation Simulator",
    "Injury Report",
    "Backtesting",
    "Raw Data",
    "Model Settings",
]
st.markdown(
    """<style>
.block-container{padding-top:4.35rem;padding-bottom:4rem;max-width:1660px}
[data-testid="stSidebar"]{border-right:1px solid #233346}
[data-testid="stMetric"]{background:linear-gradient(120deg,#142237,#101b2b);border-radius:12px;padding:12px 16px;border:1px solid #26374c}
[data-testid="stMetricValue"]{font-size:1.65rem;font-weight:650;letter-spacing:-.03em}
[data-testid="stMetricLabel"] p{font-size:.78rem;color:#a8bcd1}
h1,h2,h3{letter-spacing:-.032em}
h1{font-size:2.06rem!important}
[data-testid="stSidebar"] [data-testid="stSidebarUserContent"]{padding-top:0.15rem}
[data-testid="stSidebar"] div[role="radiogroup"]{gap:.15rem}
[data-testid="stSidebar"] div[role="radiogroup"] label{padding:.08rem .18rem}
.label{color:#68e1c1;font-size:.74rem;font-weight:700;letter-spacing:.15em;text-transform:uppercase}
.brand{font-size:1.42rem;letter-spacing:.055em;font-weight:850;color:#f3f6fe;margin-bottom:.4rem}
.brand span{color:#48dcb4}
[data-testid="stBaseButton-primary"] p {color:#071b21!important;font-weight:700}
[data-testid="stSidebar"] [data-testid="stVerticalBlock"]{gap:.8rem}
[data-testid="stSidebar"] [data-testid="stSidebarContent"]{padding-top:0}
@media (max-width: 670px){
.block-container{padding:3.9rem .84rem 3rem}
h1{font-size:1.6rem!important}
h2{font-size:1.32rem!important}
h3{font-size:1.14rem!important}
[data-testid="stMetric"]{padding:8px 10px}
[data-testid="stMetricValue"]{font-size:1.29rem}
[data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]){gap:.55rem;flex-wrap:wrap}
[data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) > [data-testid="stColumn"]{
  flex:1 1 calc(50% - .55rem)!important;min-width:0!important;width:auto!important}
[data-testid="stSidebar"] div[role="radiogroup"] label{padding:.36rem .18rem}
[data-testid="stSidebar"] div[role="radiogroup"]{gap:.32rem}
.phone-tip{display:block!important;font-size:.79rem;color:#9CACBE}
}
</style>""",
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False, max_entries=2)
def source(path, player_bytes, coverage_bytes):
    data = load(path)

    def parse(b):
        return pd.read_csv(BytesIO(b)) if b else None

    data = supplements(data, parse(player_bytes), parse(coverage_bytes))
    roles = prior_roles(data)
    return data, roles, role_logs(data, roles)


@st.cache_resource(show_spinner=False, max_entries=3)
def context(path, pb, cb, w):
    return week_view(*source(path, pb, cb), w)


def pct(x):
    return "—" if pd.isna(x) else f"{x:.1%}"


def bars(items):
    for col, (k, v) in zip(st.columns(len(items)), items):
        col.metric(k, v)


# Display labels stay separate from the keys used by the simulator and CSV imports.
LABELS = {
    "passing_yards": "Passing yards", "attempts": "Pass attempts",
    "completions": "Completions", "passing_tds": "Passing TDs",
    "passing_interceptions": "Interceptions", "rushing_yards": "Rushing yards",
    "carries": "Carries", "rushing_tds": "Rushing TDs",
    "receiving_yards": "Receiving yards", "receptions": "Receptions",
    "targets": "Targets", "longest_reception": "Longest catch",
    "receiving_tds": "Receiving TDs", "combined_yards": "Rush + receiving yards",
    "touchdowns": "TDs scored", "first_td": "Scores first TD",
    "stat": "Stat", "mean": "Average", "median": "Median", "sd": "Std. deviation",
    "p10": "10th percentile", "p25": "25th percentile", "p75": "75th percentile",
    "p90": "90th percentile", "hits": "Times over", "pushes": "Times tied",
    "n": "Simulations", "at_least": "At least", "hit": "Hit chance",
    "anytime": "Any TD", "first": "First TD", "two_plus": "2+ TDs", "three_plus": "3+ TDs",
    "passing_td": "Pass TD", "receiving_td": "Catch TD", "rushing_td": "Rush TD",
    "team": "Team", "player": "Player", "role": "Role", "player_id": "Player ID",
    "ypr": "Yards per catch", "ypc": "Yards per carry", "ypa": "Yards per attempt",
    "tds": "TDs", "vs_average_pct": "vs. league average", "red_zone": "Red zone",
    "pass_yards": "Passing yards", "rush_yards": "Rushing yards", "net_pass": "Net passing yards",
    "pass_rate": "Pass %", "run_rate": "Run %", "sack_rate": "Sack %", "comp_rate": "Completion %",
    "neutral_pass": "Pass % in close games", "top_min": "Possession (min)", "epa": "EPA per play",
    "snap": "Snap %", "target_share": "Share of targets", "carry_share": "Share of carries",
    "target_mix": "Target share", "carry_mix": "Carry share",
    "rz_target_mix": "Red zone target share", "rz_carry_mix": "Red zone carry share",
    "adot": "Average target depth", "yprr": "Yards per route", "td_game": "Games with a TD",
    "implied": "Book chance", "no_vig": "Book chance without margin",
    "ev": "Expected return", "history": "Past hit rate", "edge": "Difference",
    "conditional": "Hit chance excluding ties", "fair_american": "Fair odds",
    "modal_band": "Most common score range", "mc_se": "Simulation error",
    "cal_n": "Past comparisons", "lower_screen": "Conservative estimate",
}


def label_for(key):
    if key in LABELS:
        return LABELS[key]
    return str(key).replace("_", " ").capitalize()


def leg_label(name):
    prefix, sep, key = name.rpartition(" · ")
    return prefix + sep + label_for(key)


def projection_table(rows, advanced=False):
    """Count the outcomes directly so exact-line results do not inflate Under."""
    z = rows.copy()
    z["stat"] = z["stat"].map(label_for)
    z["Over %"] = 100 * z.hits / z.n
    z["Under %"] = 100 * (z.n - z.hits - z.pushes) / z.n
    z["Push %"] = 100 * z.pushes / z.n
    names = [c for c in ["team", "player", "role"] if c in z]
    columns = names + ["stat", "mean", "line", "Over %", "Under %"]
    if advanced or ((z.line % 1) == 0).any():
        columns += ["Push %"]
    if advanced:
        columns += ["median", "p10", "p25", "p75", "p90", "sd", "hits", "pushes", "n"]
        if "player_id" in z:
            columns.append("player_id")
    out = z[columns].copy()
    if not advanced:
        out["mean"] = out["mean"].round(1)
    return out.rename(columns={k: label_for(k) for k in columns if not k.endswith(" %")})


def projection_style(df):
    # Give each side its own colour, independent of the estimate or book price.
    return (df.style
        .set_properties(subset=["Over %"], **{"color":"#77eccb", "background-color":"#10332f"})
        .set_properties(subset=["Under %"], **{"color":"#a9c7ff", "background-color":"#162a45"}))


def grid(df, key, export=True, height=None, style=None, search=False, config=None, download=None):
    if df is None or len(df) == 0:
        st.caption("No matching records.")
        return
    if search:
        text = st.text_input("Search table", key="query" + key, placeholder="Team, player, stat or ID")
        if text:
            mask = (
                df.astype(str).apply(lambda x: x.str.contains(text, case=False, regex=False)).any(axis=1)
            )
            df = df[mask]
            style = None
    view = df.round(4)
    if key == "teams":
        for col in set(view.select_dtypes(include="number")) - {"win", "tie"}:
            view[col] = view[col].round(1)
    conf = {
        c: st.column_config.NumberColumn(c, format="percent")
        for c in view.columns
        if c
        in [
            "win",
            "tie",
            "probability",
            "hit",
            "conditional",
            "push",
            "ev",
            "over",
            "implied",
            "no_vig",
            "edge",
            "mc_se",
            "history",
            "anytime",
            "first",
            "two_plus",
            "three_plus",
            "passing_td",
            "rushing_td",
            "receiving_td",
            "target_mix",
            "carry_mix",
            "rz_target_mix",
            "rz_carry_mix",
            "target_share",
            "carry_share",
            "snap",
            "route_participation",
            "catch_rate",
            "td_game",
            "pass_rate",
            "run_rate",
            "neutral_pass",
            "success",
            "pressure_rate",
            "third_down",
            "red_zone",
            "sack_rate",
            "missed_tackle_rate",
            "explosive",
            "turnover_rate",
            "home_win",
            "away_win",
            "forecast",
            "observed",
            "accuracy",
            "lower_screen",
            "p_home",
            "stops",
            "rz_stops",
            "third_down_stops",
            "hit_rate",
            "clean_pocket_proxy",
        ]
    }
    if key in {"stat_detail", "all_projections"}:
        for col in ["Over %", "Under %", "Push %"]:
            if col in view:
                conf[col] = st.column_config.NumberColumn(col[:-2], format="%.1f%%")
        conf["Stat"] = st.column_config.TextColumn("Stat", width=184)
        conf["Average"] = st.column_config.NumberColumn(
            "Average", format="%.2f" if "Median" in view else "%.1f",
            help="The average result across all simulated games.",
        )
        line_format = "%.1f" if view["Line"].round(1).equals(view["Line"]) else "%.2f"
        conf["Line"] = st.column_config.NumberColumn("Line", format=line_format, help="The number used for the over and under comparison.")
        for col in ["Median", "10th percentile", "25th percentile", "75th percentile", "90th percentile"]:
            if col in view:
                fmt = "%.0f" if (view[col] % 1 == 0).all() else "%.1f"
                conf[col] = st.column_config.NumberColumn(col, format=fmt)
        if "Std. deviation" in view:
            conf["Std. deviation"] = st.column_config.NumberColumn("Std. deviation", format="%.2f")
        for col in ["Times over", "Times tied", "Simulations"]:
            if col in view:
                conf[col] = st.column_config.NumberColumn(col, format="%d")
    elif not key.startswith("raw_"):
        for col in view.columns:
            if col in conf:
                conf[col] = st.column_config.NumberColumn(label_for(col), format="percent")
            elif col == "vs_average_pct":
                conf[col] = st.column_config.NumberColumn(label_for(col), format="%.1f%%")
            elif col == "n" and key not in {"alternate_lines","touchdowns","offers_priced","weekly_simulations","stability"}:
                conf[col] = st.column_config.Column("Sample size")
            elif col == "hits" and key != "stat_detail":
                conf[col] = st.column_config.Column("Hits")
            elif col in ["mean", "sd", "median", "p10", "p90", "p25", "p75"]:
                conf[col] = st.column_config.NumberColumn(label_for(col), format="%.2f")
            else:
                conf[col] = st.column_config.Column(label_for(col))
        if "stat" in view:
            view["stat"] = view["stat"].map(lambda c: label_for(c) if c in PSTATS else c)
    if config is not None:
        conf = {k: v for k, v in config.items() if k in view.columns}
    st.dataframe(
        style(view) if style else view,
        width="stretch",
        hide_index=True,
        height=height or min(530, 38 + len(df) * 35 + 12),
        column_config=conf,
        key="grid" + key,
    )
    if export:
        if download is not None:
            df = download
        if globals().get("is_q1", False):
            key = "1Q_" + key
        with st.expander("Export table  ·  CSV / Excel"):
            c1, c2 = st.columns(2)
            c1.download_button(
                "Download CSV",
                df.to_csv(index=False).encode("utf-8-sig"),
                key + ".csv",
                "text/csv",
                key="csv" + key,
            )
            if len(df) * len(df.columns) < 60000 or c2.checkbox(
                "Prepare large workbook", key="prep" + key
            ):
                c2.download_button("Download Excel", workbook(df), key + ".xlsx", key="xls" + key)


def progress(label):
    holder = st.progress(0, text=label + " · Preparing model")

    def show(i, n, sec):
        eta = (
            f"{sec * (n - i) / i:.0f}s remaining"
            if i
            else (
                f"About {max(1, round(n * S.get('rate', 0.000045)))}s after warm-up"
                if label == "Simulating plays"
                else "Estimating time"
            )
        )
        if i == n and label == "Simulating plays" and sec < 10:
            S["rate"] = sec / n
        holder.progress(
            min(1.0, i / n),
            text=f"{label}  ·  {i:,} / {n:,}  ·  {eta}"
            if i < n
            else f"{label}  ·  Complete in {sec:.1f}s",
        )

    return show


def chart(fig, height=285):
    fig.update_layout(
        height=height,
        margin=dict(l=5, r=10, t=15, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#b2c3d9", size=12),
        bargap=0.1,
        legend=dict(orientation="h", y=1.18, x=0),
    )
    fig.update_yaxes(gridcolor="#213247", zerolinecolor="#304864")
    fig.update_xaxes(showgrid=False, zerolinecolor="#304864")
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def histogram(x, label, line=None, step=2):
    st.markdown("#### " + label)
    fig = go.Figure(
        go.Histogram(
            x=x,
            histnorm="probability",
            marker_color=MINT,
            xbins=dict(size=step),
            hovertemplate="%{x} · %{y:.1%}<extra></extra>",
        )
    )
    if line is not None:
        fig.add_vline(x=line, line_color=GOLD, line_dash="dash")
    fig.update_yaxes(tickformat=".0%")
    chart(fig)


def rank_style(df):
    def bg(x):
        if pd.isna(x):
            return ""
        c = (
            "#125847"
            if x >= 27
            else "#244c3d"
            if x >= 21
            else "#4e4526"
            if x >= 13
            else "#713d20"
            if x >= 7
            else "#712c3b"
        )
        return "background-color:" + c + ";color:#FFFFFF;font-weight:bold"

    return df.style.map(bg, subset=["rank"])


def legend():
    st.caption(
        "🟢 27–32  Highly favourable   ·   🟩 21–26  Favourable   ·   🟡 13–20  Neutral   ·   🟠 7–12  Difficult   ·   🔴 1–6  Very difficult"
    )


def choose_player(s, key):
    idx = {f"{p.team}  ·  {p.name}  /  {p.role}": (i, j, p) for i, j, p in players(s)}
    if S.get(key) not in idx:
        S.pop(key, None)
    return idx[st.selectbox("Player", list(idx), key=key)]


def clear_fields(*keys):
    for key in keys:
        S[key] = None


def reset_on_change(slot, selection, *fields):
    """An override belongs to one selection, even if two players share a market."""
    marker = "_selection_" + slot
    context_id = (g.game_id, period, selection)
    if S.get(marker) != context_id:
        clear_fields(*fields)
        S[marker] = context_id


def custom_line(area, reset_area, label, key, default, slot, selection):
    reset_on_change(slot, selection, key)
    entered = area.number_input(
        label, value=None, step=0.5, key=key, placeholder=f"Default {default:g}",
        help="Enter a custom line or leave it blank to use the displayed default.",
    )
    reset_area.button(
        "Default", key="default_" + slot, width="stretch",
        on_click=clear_fields, args=(key,), help=f"Clear the custom line and use {default:g}.",
    )
    return float(default) if entered is None else entered


def stat_choice(area, label, pos, key):
    if S.get(key) not in STATS[pos]:
        S.pop(key, None)
    return area.selectbox(label, STATS[pos], format_func=label_for, key=key)


def add_offer(ref, team, player_id, stat, side, fields):
    line, odds, opposite = (S.get(k) for k in fields)
    if line is None or odds is None:
        return
    S.setdefault(ref, []).append(dict(team=team, player_id=player_id, stat=stat,
                                     side=side, line=line, odds=odds, opposite=opposite))
    clear_fields(*fields)


def upload(name, key, template):
    st.download_button(
        "CSV template", (ROOT / "templates" / template).read_bytes(), template, key="temp" + key
    )
    f = st.file_uploader(name, type="csv", key=key)
    if f:
        return pd.read_csv(f)


def current_options(game):
    a = make_options(v, game)
    edits = S.get("overrides", {}).get((token, game.game_id))
    return adjust_options(a, edits) if edits is not None else a


def setting(game):
    return S.get("weather", {}).get((token, game.game_id), (0, 0, 0, 0))


def plan_for(game):
    wind, rain, left, right = setting(game)
    plan = prepare(v, game, current_options(game), weights, wind, rain, (left / 100, right / 100))
    plan["meta"].update(updated=d["meta"]["updated"], season=year, source_id=token)
    return plan


def run_match(game, manual=False):
    plan = plan_for(game)
    result = simulate(plan, n, seed, progress("Simulating plays") if manual else None)
    S["result"] = result
    S["lastkey"] = signature
    return result


def report_path():
    return ROOT / "reports" / str(year)


def calibration_report():
    report = read_report(report_path())
    if report and np.allclose(
        np.array(report["meta"]["weights"]) / sum(report["meta"]["weights"]),
        np.array(weights) / sum(weights),
    ):
        return report["players"]
    return None


def weekly():
    st.markdown("### Week " + str(week) + "  ·  Eastern time")
    display = slate[
        [
            "gameday",
            "gametime",
            "away_team",
            "home_team",
            "away_score",
            "home_score",
            "stadium",
            "game_id",
        ]
    ].copy()
    display.insert(
        2,
        "state",
        np.where(
            slate.final,
            "Final",
            np.where(slate.kickoff < utcnow(), "Started / pending feed", "Upcoming"),
        ),
    )
    grid(display, "schedule")
    st.markdown("### Run the slate")
    c1, c2 = st.columns(2)
    include = c1.checkbox("Include completed games as pregame replays", True)
    saveall = c2.checkbox("Save every game to disk", False)
    if st.button("Simulate weekly slate", type="primary", disabled=v is None):
        todo = slate[slate.kickoff.notna() & (slate.final.eq(False) | include)]
        rows = []
        update = progress("Weekly slate")
        start = time.perf_counter()
        for i, a in enumerate(todo.itertuples()):
            try:
                sim = simulate(plan_for(a), n, seed + i * 1009)
                t = results_table(sim)
                rows.append(
                    dict(
                        game=a.game_id,
                        away=a.away_team,
                        home=a.home_team,
                        away_win=t.win[0],
                        home_win=t.win[1],
                        tie=t.tie[0],
                        away_score=t.average[0],
                        home_score=t.average[1],
                        home_spread=t.average[0] - t.average[1],
                        total=t.average.sum(),
                        n=n,
                    )
                )
                if saveall:
                    store_run(sim)
            except ValueError as e:
                rows.append(dict(game=a.game_id, error=str(e)))
            update(i + 1, len(todo), time.perf_counter() - start)
        S["slate_" + token + str(week)] = pd.DataFrame(rows)
    if "slate_" + token + str(week) in S:
        grid(S["slate_" + token + str(week)], "weekly_simulations")
    st.caption(
        "Roster and injury settings apply per game. Completed games use earlier weeks only. TBA kickoffs are skipped."
    )


def projected_box(s):
    from boxscore import VIEWS, summarize
    left, right = st.columns([2, 1])
    mode = left.selectbox("View", VIEWS, key="box_mode")
    count = len(s["teams"])
    if mode == "Random Game":
        # Keep this trial on filter changes and when switching to its first quarter.
        identity = (s["meta"]["game"], count, s["meta"].get("seed"))
        new = right.button("Draw another game", key="box_draw", width="stretch")
        if identity != S.get("box_run") or new:
            rng = np.random.default_rng()
            if new and S.get("box_run") == identity:
                S.box_trial = int((S.box_trial + rng.integers(1, count)) % count)
            else:
                S.box_trial = int(rng.integers(count))
            S.box_run = identity
    frames, total, trial, first, blank = summarize(s, mode, S.get("box_trial"))
    single = trial is not None
    teams = frames["Teams"]
    scorers = frames["Touchdowns"]
    fmt = (lambda x: f"{x:,}") if single else (lambda x: f"{x:,.1f}")
    if single:
        note = ("Closest to both teams’ average points, plays, turnovers, passing and rushing yards, "
                "scaled by their variability. Selected separately for each period."
                if mode == "Representative Game" else
                "One randomly selected game. Switch periods to see this same game’s first quarter or final result.")
        st.caption(f"{period}  ·  Simulation #{trial + 1:,} of {count:,}  ·  {note}")
    else:
        note = ("Average of each stat, including zeroes." if mode == "Mean Game" else
                "Middle value of each stat. The median total can differ from the sum of the two medians.")
        st.caption(f"{period}  ·  {count:,} simulations  ·  {note}")
    scores = [(row.Team + "  ·  points", fmt(row.Points)) for row in teams.itertuples()]
    scores.append(("Total points", fmt(total)))
    if single:
        scores.append(("Total TDs", fmt(teams["Offensive TDs"].sum() + teams["Defensive TDs"].sum())))
    else:
        scores.append(("No TD chance", pct(blank)))
    bars(scores)

    def show(title, df, height=None):
        cfg = {}
        for c in df.select_dtypes(include="number"):
            pattern = "%.2f%%" if c.endswith("%") else ("%d" if single else "%.1f")
            cfg[c] = st.column_config.NumberColumn(c, format=pattern)
        key = "box_" + mode.split()[0] + "_" + title + (f"_{trial+1}" if single else "")
        grid(df, key, height=height, config=cfg)

    st.subheader("Touchdown scorers")
    if single:
        if first:
            st.markdown(f"**First touchdown**  ·  {first}")
            show("Touchdowns", scorers)
        else:
            st.info("No touchdowns in this period.")
    else:
        desc = ("Median TD counts can be zero even for frequent scorers." if mode == "Median Game"
                else "TDs shows the average count per simulation.")
        st.caption(f"Chances use all {count:,} simulations in this period. {desc}")
        show("Touchdowns", scorers, height=300)
    st.caption("Scorers get credit for runs and catches. Passing TDs appear under Passing. Defensive TDs count for the team.")
    st.subheader("Team stats")
    show("Teams", teams)
    st.caption("Passing yards are gross. Net yards subtract sack losses from passing plus rushing yards.")
    for title in ["Passing", "Rushing", "Receiving", "Scrimmage"]:
        st.subheader("Rushing + receiving" if title == "Scrimmage" else title)
        if title in frames:
            show(title, frames[title])
        else:
            st.caption("No recorded activity.")
    summary = pd.DataFrame([{"Matchup": s["meta"]["game"], "Period": period, "View": mode,
                             "Simulations": count, "Trial": trial+1 if single else None,
                             "Total points": total, "First TD": first if single else None,
                             "No TD %": None if single else 100*blank}])
    buf = BytesIO()
    with pd.ExcelWriter(buf, engine="xlsxwriter", engine_kwargs={"options": {
            "strings_to_formulas": False, "strings_to_urls": False}}) as writer:
        for name, df in {"Overview": summary, **frames}.items():
            df.to_excel(writer, sheet_name=name, index=False)
            sheet = writer.sheets[name]
            sheet.freeze_panes(1, 0)
            sheet.autofit()
    filename = f"{s['meta']['game']}_{period}_{mode}" + (f"_{trial+1}" if single else "")
    st.download_button("Download full box score · Excel", buf.getvalue(),
                       filename.replace(" ", "_") + ".xlsx", key="box_export")


def simulator(s):
    a = s["teams"]
    score = a[:, :, 0]
    m = score[:, 1] - score[:, 0]
    total = score.sum(1)
    away, home = s["meta"]["teams"]
    avg = score.mean(0)
    projected = np.rint(avg).astype(int)
    bars(
        [
            (away + "  ·  projected", str(projected[0])),
            (home + "  ·  projected", str(projected[1])),
            (home + "  ·  fair spread", f"{-m.mean():+.1f}"),
            ("Total", f"{total.mean():.1f}"),
            ("Overtime", pct(a[:, 0, 11].mean())),
        ]
    )
    st.write("")
    a1, a2 = st.columns([1.65, 1])
    with a1:
        st.markdown("#### Win probability")
        fig = go.Figure()
        for label, val, color in [
            (away, (m < 0).mean(), MINT),
            ("Tie", (m == 0).mean(), "#627488"),
            (home, (m > 0).mean(), BLUE),
        ]:
            fig.add_bar(
                x=[val],
                y=[""],
                orientation="h",
                name=label,
                marker_color=color,
                text=[f"{label}  {val:.1%}" if val > 0.07 else ""],
                textposition="inside",
                insidetextanchor="middle",
                textfont=dict(color="#08101D", size=15),
                hovertemplate=label + " %{x:.2%}<extra></extra>",
            )
        fig.update_layout(barmode="stack", showlegend=False)
        fig.update_xaxes(visible=False, range=[0, 1])
        fig.update_yaxes(visible=False)
        chart(fig, 75)
        st.caption(
            f"{away} {pct((m < 0).mean())}   ·   Tie {pct((m == 0).mean())}   ·   {home} {pct((m > 0).mean())}"
        )
    with a2:
        st.markdown("#### Expected script")
        fav = home if m.mean() > 0 else away
        script = "Competitive" if abs(m.mean()) < 4 else fav + " favoured"
        st.write(f"**{script}**  ·  {pct((np.abs(m) <= 8).mean())} finish within one score.")
        st.caption(
            f"Central 80% of totals  ·  {np.percentile(total, 10):.0f} to {np.percentile(total, 90):.0f} points"
        )
    table = results_table(s)

    def band(scores):
        idx = np.argmax(np.bincount(scores // 7))
        return f"{7 * idx}–{7 * idx + 6} ({pct((scores // 7 == idx).mean())})"

    table.insert(5, "modal_band", [band(score[:, idx]) for idx in range(2)])
    grid(table, "teams")
    st.caption(
        "Projected scores round the means. Modal band is the most frequent seven-point interval. P10 to P90 shows the central 80% of team outcomes. Passing yards are gross unless labelled net."
    )
    heading, clear = st.columns([4, 1], vertical_alignment="center")
    heading.markdown("### Compare game lines")
    reset_on_change("game_lines", g.game_id, "game_spread", "game_total")
    clear.button("Clear lines", on_click=clear_fields, args=("game_spread", "game_total"),
                 key="clear_game_lines", width="stretch")
    left, right = st.columns(2)
    with left:
        spread = st.number_input(
            home + " handicap  ·  negative for a favourite",
            value=None,
            step=0.5,
            placeholder="Enter home spread",
            key="game_spread",
        )
        if spread is not None:
            st.write(
                f"{home} cover **{pct((m + spread > 0).mean())}**  ·  {away} **{pct((m + spread < 0).mean())}**  ·  Push {pct((m + spread == 0).mean())}"
            )
        histogram(m, "Home winning margin", -spread if spread is not None else None)
    with right:
        line = st.number_input("Total points line", value=None, step=0.5, placeholder="Enter points", key="game_total")
        if line is not None:
            st.write(
                f"Over **{pct((total > line).mean())}**  ·  Under **{pct((total < line).mean())}**  ·  Push {pct((total == line).mean())}"
            )
        histogram(total, "Combined points", line)
    grid(scripts(s), "game_scripts")
    st.caption(
        "Script categories overlap. The clock, score and field position drive decisions on every play."
    )
    with st.expander("Save or restore a run"):
        st.caption("Cloud saves can disappear when the server restarts. Download important results to your device.")
        if st.button("Save simulation on this server"):
            p = store_run(s)
            st.success("Saved " + p.name)
        paths = sorted(SAVE_DIR.glob(g.game_id + "_*.npz"), reverse=True)
        if paths:
            sel = st.selectbox("Saved runs for this game", paths, format_func=lambda f: f.stem)
            if st.checkbox("Prepare this run for download", key="download_saved_" + sel.stem):
                st.download_button("Download saved run", sel.read_bytes(), sel.name, "application/octet-stream")
                st.caption("To reopen on Windows, copy the downloaded .npz file into Fieldroom’s runs folder and select the matching game.")
            if st.button("Load exact saved outcomes"):
                S["result"] = restore(sel)
                S["lastkey"] = "saved"
                st.rerun()
        else:
            st.caption("No saved runs yet.")


def running_back_receiving(s):
    """Compare every available back, including ones with no catches."""
    team = st.selectbox("Team", ["Both teams", *s["meta"]["teams"]], key="rb_team_" + g.game_id)
    rows = []
    for side, j, player in players(s):
        if player.pos != "RB" or team not in ("Both teams", player.team):
            continue
        catches = values(s, side, j, "receptions")
        rows.append({
            "Player": player.name, "Team": player.team, "Role": player.role,
            "Receptions": catches.mean(), "Targets": values(s, side, j, "targets").mean(),
            "Rec. yards": values(s, side, j, "receiving_yards").mean(),
            **{f"{k}+": 100 * (catches >= k).mean() for k in (1, 2, 3, 4, 5)},
            "Rec. TD": 100 * (values(s, side, j, "receiving_tds") > 0).mean(),
        })
    if not rows:
        st.info("There are no active backs in this selection. Review the Injury Report.")
        return
    z = pd.DataFrame(rows).sort_values(["Receptions", "Targets"], ascending=False)
    st.markdown(f"### {period} · RB receiving")
    st.caption("Averages across all simulations, including games with no catches. The 1+, 2+ and 3+ columns show the chance of at least that many receptions.")
    config = {c: st.column_config.NumberColumn(c, format="%.1f%%")
              for c in ["1+", "2+", "3+", "4+", "5+", "Rec. TD"]}
    for col in ["Receptions", "Targets", "Rec. yards"]:
        config[col] = st.column_config.NumberColumn(col, format="%.2f")
    config["Player"] = st.column_config.TextColumn("Player", width=165)
    simple = ["Player", "Team", "Role", "Receptions", "Targets", "Rec. yards", "1+", "2+", "3+"]
    more = st.toggle("Show 4+, 5+ and receiving TD", key="rb_more")
    grid(z if more else z[simple], "rb_receiving", config=config,
         download=z.assign(Period=period, Simulations=len(s["box"])))
    recent = []
    for side, j, player in players(s):
        if player.pos != "RB" or team not in ("Both teams", player.team):
            continue
        past = v.p[(v.p.player_id == player.player_id) & (v.p.team == player.team)].sort_values("kickoff")
        recent.append({"Player": player.name, "Team": player.team, "Games": len(past),
                       "Season": past.receptions.mean(), "Last 5": past.tail(5).receptions.mean(),
                       "Last 3": past.tail(3).receptions.mean(), "Targets": past.targets.mean(),
                       "Rec. yards": past.receiving_yards.mean()})
    st.markdown(f"#### {period} · Past receptions per game")
    st.caption("Season, Last 5 and Last 3 use earlier appearances for this team. Targets and receiving yards are season averages. A blank means no history.")
    grid(pd.DataFrame(recent).sort_values("Season", ascending=False), "rb_history",
         config={c: st.column_config.NumberColumn(c, format="%.2f")
                 for c in ["Season", "Last 5", "Last 3", "Targets", "Rec. yards"]})


def quarter_history(player):
    past = v.p[(v.p.player_id == player.player_id) & (v.p.team == player.team)].sort_values("kickoff")
    if past.empty:
        st.caption("No earlier 1Q appearances available for this player and team.")
        return
    columns = STATS[player.pos]
    rows = []
    for name, z in [("Season",past), ("Last 5",past.tail(5)), ("Last 3",past.tail(3)),
                    ("Home",past[past.home]), ("Away",past[~past.home])]:
        rows.append({"window": name, "games":len(z), **z[columns].mean().round(2).to_dict()})
    st.markdown("#### 1Q averages")
    grid(pd.DataFrame(rows), "quarter_windows")
    st.markdown("#### 1Q game log")
    grid(past[["week","opponent","home",*columns]].iloc[::-1], "quarter_games")


@st.cache_resource(show_spinner=False, max_entries=2)
def first_quarter_logs(path, pb, cb):
    data, chart, _ = source(path, pb, cb)
    q = data.get("q1_players")
    if q is None or q.empty:
        return None, None
    if pb:
        # A supplied alignment is the player's predominant game alignment.
        keys = ["game_id", "team", "player_id"]
        q = q.drop(columns="alignment").merge(data["players"][keys + ["alignment"]], on=keys, how="left")
    return q, role_logs({"players": q}, chart)


def period_context(view):
    from copy import copy
    z = copy(view)
    q, role_data = first_quarter_logs(path, pb, cb)
    z.p = q[q.week < week] if q is not None else view.p.iloc[0:0]
    if z.p.empty or role_data is None:
        z.dv = {}
        st.warning("No earlier 1Q history in this snapshot. Refresh statistics to load available play-by-play. Full-game averages are excluded.")
        return z, None
    z.rank = dvp(role_data, z.t)
    z.dv = {(r.role, r.defence): r for r in z.rank.itertuples()}
    return z, role_data


def projections_page(s):
    view = st.radio("View", ["One player", "All players", "RB receiving"], horizontal=True,
                    key="projection_view", label_visibility="collapsed")
    if view == "RB receiving":
        running_back_receiving(s)
        return
    if view == "All players":
        leaderboard(s)
        return
    i, j, p = choose_player(s, "project_player")
    c1, c2, reset = st.columns([2, 1.25, .7], vertical_alignment="bottom")
    c = stat_choice(c1, "Stat", p.pos, "projection_stat")
    line = custom_line(c2, reset, "Custom line", period_key + "proj_" + c,
                       reference_lines(s)[c], "player", (p.team, p.player_id, c))
    x = values(s, i, j, c)
    q = stats(x, line)
    summary = [
        ("Average", f"{q['mean']:.1f}"),
        (f"Over {line:g}", pct(q["over"])),
        (f"Under {line:g}", pct((x < line).mean())),
    ]
    if float(line).is_integer():
        summary.append(("Push", pct(q["pushes"] / len(x))))
    bars(summary)
    st.caption(f"{p.name} exceeded the line in {q['hits']:,} of {len(x):,} simulations. "
               + ("A push means the result landed exactly on the line." if float(line).is_integer()
                  else "Change the line above to update the percentages."))
    allp = projections(s, {c: line})
    selected = allp[(allp.player_id == p.player_id) & (allp.team == p.team)]
    left, right = st.columns([2, 1])
    left.markdown("### " + ("1Q player stats" if is_q1 else "Player stats"))
    advanced = right.toggle("Show advanced stats", key="detail_on",
                            help="Adds the median, percentiles, standard deviation and counts to both tables.")
    if p.pos == "RB":
        rec = values(s, i, j, "receptions")
        st.caption(f"{period} receptions · {rec.mean():.2f} average · "
                   + "  ·  ".join(f"{k}+  {pct((rec >= k).mean())}" for k in (1, 2, 3)))
    grid(projection_table(selected.drop(columns=["player_id", "team", "role", "player"]), advanced),
         "stat_detail", style=projection_style)
    st.caption("Lines are editable comparisons. Over and Under show the share of simulations above and below each line. "
               "For Scores first TD, over 0.5 means the player scored the game’s first touchdown.")
    if advanced:
        st.caption("The median is the middle result. Half of outcomes fall between the 25th and 75th percentiles. "
                   "Standard deviation measures how much results vary.")
    with st.expander("See the distribution for " + label_for(c).lower()):
        histogram(x, p.name + "  ·  " + label_for(c), line, 5 if "yards" in c else 1)
    st.markdown("### Compare players")
    scope = st.multiselect(
        "Choose stats", PSTATS, default=["passing_yards", "rushing_yards", "receptions", "receiving_yards"],
        format_func=label_for,
    )
    grid(projection_table(allp[allp.stat.isin(scope)] if scope else allp, advanced),
         "all_projections", style=projection_style, search=True)
    with st.expander("Past games and usage"):
        if is_q1:
            quarter_history(p)
            return
        hist, script, logs, similar = player_detail(v, p, s["meta"]["teams"][1 - i])
        grid(hist, "player_splits")
        st.caption("Averages per game played with this team. Similar defences include " + ", ".join(similar) + ".")
        grid(script, "player_scripts")
        st.caption("Totals by game situation before the snap. Close means within seven points.")
        grid(logs, "appearance_log")


def defence_position():
    one, two, three = st.columns(3)
    role = one.selectbox("Offensive role", ROLES, index=6)
    window = two.selectbox(
        "Games", [0, 5, 3], format_func=lambda x: "Full season" if not x else f"Last {x}"
    )
    metric = three.selectbox("Rank by", METRICS, format_func=label_for)
    if role.startswith("RB") and role.endswith("rushing") and metric in ("receptions", "targets", "ypr"):
        role = role.split()[0] + " receiving"
        st.caption(f"Showing {role} for this receiving stat.")
    t = dvp(logs, v.t, window)
    z = t[t.role == role].copy()
    z = (
        z[["defence", "games", metric + "_rank", metric + "_vs_avg"] + METRICS]
        .rename(columns={metric + "_rank": "rank", metric + "_vs_avg": "vs_average_pct"})
        .sort_values("rank", ascending=False)
    )
    legend()
    if z["rank"].isna().all():
        st.warning(
            "Unavailable for this role and metric. Slot and outside require an alignment file under Model Settings."
        )
    elif z["rank"].count() < 32:
        st.caption("Partial coverage • ranking includes only defences with observed rates.")
    st.caption(
        "Yards, catches, targets, carries, TDs, red-zone opportunities and explosives are per matched game. The percentage compares the selected stat with the league average."
    )
    grid(z, "dvp", style=rank_style)
    st.caption(
        "Rank 1 allows the least. Equal values share a rank. Games count matched appearances inside the selected team window. Missing appearances are excluded. YPR and YPC are volume-weighted."
    )
    st.markdown("### Matchup by role")
    tm = st.selectbox("Defence", TEAMS, index=TEAMS.index(g.home_team))
    z = t[t.defence == tm][["role", "games", "yards_rank", "yards_vs_avg"] + METRICS].rename(
        columns={"yards_rank": "rank", "yards_vs_avg": "vs_average_pct"}
    )
    grid(z, "role_breakdown", style=rank_style)
    with st.expander("All roles and league comparisons"):
        grid(t, "dvp_full", search=True)


def rankings(is_def):
    window = st.selectbox(
        "Time window", [0, 5, 3], format_func=lambda x: "Full season" if not x else f"Last {x}"
    )
    t = v.t if not window else v.t.groupby("opponent" if is_def else "team").tail(window)
    data = ranking(t, is_def)
    sort = st.selectbox("Rank by", [c for c in data if c not in ["team", "games", "pressure_games"]], format_func=label_for)
    lower_value = is_def
    if sort in [
        "sack_rate",
        "pressure_rate",
        "turnovers",
        "turnover_rate",
        "hit_rate",
        "stops",
        "rz_stops",
        "third_down_stops",
    ]:
        lower_value = not lower_value
    if sort == "missed_tackle_rate":
        lower_value = is_def
    order = st.checkbox("Rank lower values first", lower_value, key="low" + sort + str(is_def))
    data.insert(1, "rank", data[sort].rank(ascending=order, method="min"))
    data = data.sort_values("rank")
    if data[sort].isna().all():
        st.warning("No coverage for this metric.")
    grid(
        data,
        "team_rank",
        style=rank_style
        if is_def and sort in ["points", "pass_yards", "net_pass", "rush_yards", "ypa", "ypc"] and order
        else None,
    )
    st.caption(
        "Raw per-game averages of team logs. Rates average across reported games. Pace is seconds between same-drive plays. TOP is in minutes. Pressure and sack rates use dropbacks. Missing tackles and coverage are never filled with zero."
    )
    if is_def:
        st.caption(
            "Passing, rushing, efficiency, possession and scoring are opponent output. Stops are one minus opponent success. Turnovers are takeaways."
        )
    else:
        st.caption(
            "Sack, hit and pressure rates are line-performance proxies. Missed tackles refer to the opposing defence."
        )
    st.markdown("### Opponent-adjusted ratings")
    base, o, tr, df, _ = v.base
    grid((base + (df if is_def else o)).rename_axis("team").reset_index(), "adjusted")
    st.caption(
        "The comparison above shrinks each rate and discounts the strength of opponents already faced."
    )


def props(s):
    st.caption(
        "Projections are frozen before any line is entered. Use American prices. Opposite odds are optional and must cover the complementary side."
    )
    i, j, p = choose_player(s, "price_player")
    c1, c2, c3 = st.columns(3)
    stat = stat_choice(c1, "Market", p.pos, "prop_market")
    side = c2.selectbox("Side", ["over", "under", "at_least"], format_func=label_for)
    fields = tuple(period_key + k for k in ("book_line", "book_price", "opposite_price"))
    reset_on_change("book", (p.team, p.player_id, stat, side), *fields)
    line = c3.number_input("Book line", value=None, step=0.5, key=fields[0])
    c1, c2 = st.columns(2)
    odds = c1.number_input("American odds", value=None, step=1, key=fields[1])
    c2.number_input("Opposite price", value=None, step=1, key=fields[2])
    ref = "offers" + period_key + g.game_id
    add, clear = st.columns([2, 1])
    add.button("Add to comparison", type="primary", disabled=odds is None or line is None,
               on_click=add_offer, args=(ref, p.team, p.player_id, stat, side, fields), key="add_offer")
    clear.button("Clear inputs", on_click=clear_fields, args=fields, key="clear_book",
                 help="Clear the line and prices. Keep offers already added to the comparison.")
    with st.expander("Import offers or find a player ID"):
        file = upload(period + " sportsbook CSV", period_key + "offers_file", "offers.csv")
        grid(pd.concat(s["lineups"])[["team", "player_id", "name", "role"]], "offered_players")
    if st.button("Clear manual entries"):
        S[ref] = []
    raw = pd.concat([pd.DataFrame(S.get(ref, [])), file], ignore_index=True)
    if not raw.empty:
        if not set(["team", "player_id", "stat", "side", "line", "odds"]) <= set(raw):
            st.error("Use the offers template.")
        else:
            cal = None if is_q1 else calibration_report()
            if (
                custom
                or s["meta"]["source_id"] != token
                or any(setting(g))
                or (token, g.game_id) in S.get("overrides", {})
                or S.get("pb")
                or S.get("cb")
                or S.get("lastkey") == "saved"
            ):
                cal = None
            out = price_rows(s, v, raw, cal)
            grid(out, "offers_priced")
    else:
        st.info(
            "Enter a line and price above or import an offers file. No sportsbook prices are prefilled."
        )
    st.caption(
        "Hit includes all games in its denominator. Fair odds and edge exclude pushes. EV is expected return per unit staked. History is the raw hit rate for appearances with this team. The rank uses the closest supported role and stat, with a TD proxy for first TD."
    )
    if is_q1:
        st.caption("1Q prices use first-quarter outcomes and history. The full-game calibration screen is disabled for 1Q.")
        return
    st.markdown("#### How the uncertainty screen works")
    st.write(
        "Unvalidated means no comparable test sample. A review flag needs 80 earlier forecasts at the same position, stat and evaluation line, a similar probability, positive EV and a conservative estimate above the price. It is a screening heuristic. Outcomes within games are dependent."
    )
    with st.expander("Calibration reference lines"):
        st.json({label_for(c): x for c,x in reference_lines(s).items()})


def alternates(s):
    ladders = Q1_LINES if is_q1 else LINES
    mode = st.radio("View", ["One market", "One player"], horizontal=True)
    if mode == "One player":
        person = choose_player(s, "alt_player")[2]
    else:
        market = st.selectbox("Stat", list(ladders), format_func=label_for)
    rows = []
    for i, j, p in players(s):
        if mode == "One player" and p.player_id != person.player_id:
            continue
        for c, lines in ladders.items():
            if c not in STATS[p.pos] or (mode == "One market" and c != market):
                continue
            x = values(s, i, j, c)
            for line in lines:
                hits = int((x >= line).sum())
                rows.append(
                    dict(
                        team=p.team,
                        player=p.name,
                        role=p.role,
                        stat=c,
                        at_least=line,
                        hit=hits / len(x),
                        hits=hits,
                        n=len(x),
                        fair_american=american(hits / len(x)),
                    )
                )
    z = pd.DataFrame(rows)
    if mode == "One market":
        line = st.selectbox("Show threshold", ["All"] + ladders[market])
        if line != "All":
            z = z[z.at_least == line].sort_values("hit", ascending=False)
    grid(z, "alternate_lines", search=True)
    st.caption("All ladders are inclusive. A blank fair price indicates zero or all simulated hits.")


# Each event is evaluated on the existing, unfiltered games. A player filter
# only changes which rows are displayed, never the denominator or the ranking.
TD_EVENTS = {
    "First TD": ("first_td", 1),
    "Anytime TD": ("touchdowns", 1),
    "2+ TDs": ("touchdowns", 2),
    "3+ TDs": ("touchdowns", 3),
    "Rushing TD": ("rushing_tds", 1),
    "Receiving TD": ("receiving_tds", 1),
    "Passing TD": ("passing_tds", 1),
}
OTHER_EVENTS = {label_for(c): c for c in PSTATS if c not in {"first_td", "touchdowns"}}


def game_ranks(s, stat, line, side):
    """Rank by exact event counts, with equal outcomes sharing a game rank."""
    rows = []
    for i, j, p in players(s):
        if stat not in STATS[p.pos]:
            continue
        samples = values(s, i, j, stat)
        hit, push = masks(samples, line, side)
        count = int(hit.sum())
        ties = int(push.sum())
        settled = len(samples) - ties
        price = american(count / settled) if settled else np.nan
        rows.append({
            "Player": p.name, "Team": p.team, "Role": p.role, "Position": p.pos,
            "Chance %": 100 * count / len(samples), "Hits": count,
            "Pushes": ties, "Simulations": len(samples), "Fair odds": price,
            "Average": float(samples.mean()),
        })
    z = pd.DataFrame(rows)
    if z.empty:
        return z
    z.insert(0, "Game rank", z.Hits.rank(method="min", ascending=False).astype(int))
    return z.sort_values(["Game rank", "Player", "Team"], kind="stable").reset_index(drop=True)


def leaderboard(s, td_only=False):
    scope = "td" if td_only else "all"
    uid = f"{scope}_{s['meta']['game']}"
    options = list(TD_EVENTS) if td_only else [*TD_EVENTS, *OTHER_EVENTS]
    left, mid, right = st.columns([1.25, 1, 1.35])
    event = left.selectbox("Rank by", options, key=scope + "_event")
    team = mid.selectbox("Team", ["Both teams", *s["meta"]["teams"]], key=uid + "_team")
    positions = right.multiselect("Position", ["QB", "RB", "WR", "TE"], placeholder="All positions",
                                  key=uid + "_positions")
    if event in TD_EVENTS:
        stat, line = TD_EVENTS[event]
        side = "at_least"
        title = event
    else:
        stat = OTHER_EVENTS[event]
        rule, amount, reset = st.columns([1.5, 1.25, .7], vertical_alignment="bottom")
        side = rule.selectbox("Compare", ["over", "under", "at_least"], format_func=label_for,
                              key=scope + "_rule")
        start = float(np.ceil(reference_lines(s)[stat])) if side == "at_least" else reference_lines(s)[stat]
        line = custom_line(amount, reset, "Line for everyone", f"{period_key}{uid}_{stat}_{side}_line",
                           start, "leaders", (stat, side))
        title = f"{event} · {label_for(side)} {line:g}"
    search, odds = st.columns([2.6, 1], vertical_alignment="bottom")
    name = search.text_input("Search players", placeholder="Search by name", key=uid + "_name").strip()
    show_price = odds.toggle("Show fair odds", key=scope + "_odds",
                             help="American odds calculated from the simulation. These are not live sportsbook prices.")
    full = game_ranks(s, stat, line, side)
    if full.empty:
        st.info("No active players cover this stat.")
        return
    z = full
    if team != "Both teams":
        z = z[z.Team == team]
    if positions:
        z = z[z.Position.isin(positions)]
    if name:
        z = z[z.Player.str.contains(name, case=False, regex=False, na=False)]
    if z.empty:
        st.info("No players match these filters. Clear the name, choose Both teams or remove a position.")
        return
    trials = int(full.Simulations.iloc[0])
    title = ("1Q · " if is_q1 else "") + title
    st.markdown("### " + title)
    st.caption(f"{len(z)} of {len(full)} eligible players · {trials:,} simulations · "
               "Rank and chance stay the same when you filter.")
    columns = ["Game rank", "Player", "Team", "Role", "Chance %", "Hits"]
    if event not in TD_EVENTS:
        columns.append("Average")
        if side != "at_least" and float(line).is_integer():
            columns.append("Pushes")
    if show_price:
        columns.append("Fair odds")
    config = {
        "Game rank": st.column_config.NumberColumn("Game rank", width=94, format="%d"),
        "Player": st.column_config.TextColumn("Player", width=185),
        "Team": st.column_config.TextColumn("Team", width=68),
        "Role": st.column_config.TextColumn("Role", width=66),
        "Chance %": st.column_config.ProgressColumn("Chance", min_value=0, max_value=100,
                                                     format="%.2f%%", width=195),
        "Hits": st.column_config.NumberColumn(f"Hits / {trials:,}", format="%d", width=115),
        "Fair odds": st.column_config.NumberColumn("Fair odds", format="%+.0f", width=100),
        "Average": st.column_config.NumberColumn("Average", format="%.1f"),
    }
    table = z[columns].reset_index(drop=True)
    export = table.assign(Game=s["meta"]["game"], Event=title, Simulations=trials)
    grid(table, f"leaders_{period_key}{uid}_{stat}_{side}_{line}", config=config, download=export)
    if event == "First TD":
        unassigned = trials - int(full.Hits.sum())
        st.caption(f"First TD goes to the scorer, not the passer. In {unassigned:,} of {trials:,} games "
                   f"({unassigned / trials:.2%}), a defence scored first or nobody scored a TD"
                   + (" in the first quarter." if is_q1 else "."))
    elif event in TD_EVENTS:
        st.caption("Scoring a TD means rushing or receiving. Passing TDs are listed separately.")
    else:
        st.caption("The same line applies to all eligible players. Over and Under exclude ties. At least includes equality.")
    if show_price:
        st.caption("Fair American odds use the model’s chance excluding pushes. They are not sportsbook quotes. "
                   "A blank means there were no wins or no losses.")
    if len(z) > 1:
        with st.expander("Compare the top 10" if len(z) >= 10 else "Compare chances"):
            top = z.head(10).iloc[::-1]
            fig = go.Figure(go.Bar(
                x=top["Chance %"] / 100, y=top.Player + "  ·  " + top.Team, orientation="h",
                marker_color=[MINT if t == s["meta"]["teams"][0] else BLUE for t in top.Team],
                text=[f"{chance:.2f}%" for chance in top["Chance %"]], textposition="auto",
                hovertemplate="%{y} · %{x:.2%}<extra></extra>",
            ))
            fig.update_xaxes(tickformat=".0%", rangemode="tozero")
            chart(fig, max(155, len(top) * 35))
    return z


def touchdowns(s):
    shown = leaderboard(s, td_only=True)
    if shown is None:
        return
    with st.expander("All touchdown chances side by side"):
        data = shown[["Game rank", "Player", "Team", "Role"]].copy()
        for label, (stat, threshold) in TD_EVENTS.items():
            chances = {(p.team, p.role): (values(s, i, j, stat) >= threshold).mean()
                       for i, j, p in players(s) if stat in STATS[p.pos]}
            data[label] = [chances.get((team, role), np.nan) for team, role in zip(data.Team, data.Role)]
        grid(data, "touchdowns", config={
            k: st.column_config.NumberColumn(k, format="percent") for k in TD_EVENTS
        })


def correlations(s):
    data = series_bank(s)
    labels = list(data)
    st.caption(
        "All events use the same simulation rows. Each threshold is inclusive only for At least. Pushes count as misses here."
    )
    count = st.slider("Number of legs", 2, 8, 2)
    events = {}
    raw = {}
    for k in range(count):
        a, b, c, reset = st.columns([2.7, 1.05, 1.35, .72], vertical_alignment="bottom")
        qb_name = s["lineups"][0].iloc[0]["name"]
        rec = s["lineups"][0].query("pos=='WR'").nlargest(1, "target_mix")
        wr = rec.iloc[0]["name"] if len(rec) else ""
        default = (
            next(
                (
                    ix
                    for ix, label in enumerate(labels)
                    if label.endswith(
                        (qb_name + " · passing_yards") if k == 0 else (wr + " · receiving_yards")
                    )
                ),
                0,
            )
            if k < 2
            else k - 2
        )
        name = a.selectbox(f"Leg {k + 1}", labels, index=default, key=f"leg{k}_{g.game_id}", format_func=leg_label)
        mode = b.selectbox("Rule", ["at_least", "over", "under"], key="test" + str(k), format_func=label_for)
        stat = name.split(" · ")[-1]
        start = reference_lines(s).get(stat, (10.5 if is_q1 else 44.5) if stat == "total" else 0.5)
        threshold = custom_line(c, reset, "Line", f"{period_key}level{k}_{stat}_{mode}",
                                float(np.ceil(start) if mode == "at_least" else start),
                                f"leg_{k}", (name, mode))
        events[f"Leg {k + 1}"] = masks(data[name], threshold, mode)[0]
        raw[f"Leg {k + 1}"] = data[name]
    joint, ind, mat = correlation(events)
    bars(
        [
            ("Joint hit rate", pct(joint)),
            ("If independent", pct(ind)),
            ("Difference", f"{100 * (joint - ind):+.2f} pp"),
            ("Joint hits", f"{int(round(joint * len(next(iter(events.values()))))):,}"),
        ]
    )
    st.caption("  ·  ".join(k + "   " + pct(mask.mean()) for k, mask in events.items()))
    st.markdown("#### Correlation across the same games")
    c1, c2 = st.columns(2)
    for area, arr, title in [(c1, mat, "Hit / miss"), (c2, pd.DataFrame(raw).corr(), "Raw statistics")]:
        with area:
            st.write(title)
            q = go.Figure(
                go.Heatmap(
                    x=arr.columns,
                    y=arr.index,
                    z=arr.values,
                    zmin=-1,
                    zmax=1,
                    colorscale=[[0, "#DA657C"], [0.5, "#1C2C44"], [1, MINT]],
                    texttemplate="%{z:.2f}",
                    showscale=False,
                )
            )
            chart(q, 260)
    st.caption(
        "Green means positive correlation and pink means negative. A constant series has no defined correlation."
    )
    st.markdown("#### Common relationships")
    grid(common_pairs(s), "common_pairs")
    with st.expander("Inspect each trial"):
        grid(
            pd.concat([pd.DataFrame(raw), pd.DataFrame(events).add_suffix("_hit")], axis=1)
            .rename_axis("trial")
            .reset_index(),
            "joint_trials",
            height=310,
        )


def injuries():
    st.caption(
        "The latest future-game report excludes explicit Out designations and inactive, reserve or development roster codes. A missing status does not confirm availability. Historical replays ignore untimestamped reports."
    )
    c1, c2 = st.columns(2)
    allteams = c1.checkbox("Show all teams")
    z = v.inj if allteams else v.inj[v.inj.team.isin([g.away_team, g.home_team])]
    if z.empty:
        st.warning("No report for this selection. Check official inactive lists.")
    else:
        grid(z, "injuries", search=True)
    st.markdown("### Availability and opportunity shares")
    st.caption(
        "RES, INA, EXE, DEV and CUT are excluded by default for future matchups. Codes reflect the latest team roster at refresh. Clear Out to model a return. Only a checked QB can override the default starter."
    )
    st.caption(
        "Check Out to remove a player. Check Starter on one QB per team to override the chart. A multiplier of 1 keeps expected usage. Remaining shares renormalize. Defensive and line injuries require a manual scenario adjustment."
    )
    a = current_options(g)
    fields = [
        "team",
        "name",
        "role",
        "out",
        "starter",
        "target_x",
        "carry_x",
        "report",
        "roster_status",
        "games",
        "snap",
        "target_share",
        "target_share_5",
        "carry_share",
        "carry_share_5",
        "player_id",
    ]
    with st.form("availability" + g.game_id + str(S.get("editrev", 0))):
        edited = st.data_editor(
            a[fields],
            hide_index=True,
            width="stretch",
            disabled=[c for c in fields if c not in ["out", "starter", "target_x", "carry_x"]],
            column_config={
                c: st.column_config.NumberColumn(
                    c, min_value=0.0, max_value=5.0, step=0.05, required=True
                )
                for c in ["target_x", "carry_x"]
            },
            height=535,
        )
        apply = st.form_submit_button("Apply and resimulate", type="primary")
    if apply:
        starter = edited[edited.starter]
        if (
            starter.team.duplicated().any()
            or not starter.role.str.startswith("QB").all()
            or starter.out.any()
        ):
            st.error("Choose at most one available starting QB per team.")
        else:
            S.setdefault("overrides", {})[(token, g.game_id)] = edited
            S["editrev"] = S.get("editrev", 0) + 1
            try:
                run_match(g, True)
                S["lastkey"] = (*signature[:-1], S["editrev"])
            except ValueError as exc:
                st.error(str(exc))
                return
            st.rerun()
    if st.button("Reset roster changes for this game"):
        S.setdefault("overrides", {}).pop((token, g.game_id), None)
        S["editrev"] = S.get("editrev", 0) + 1
        S["lastkey"] = None
        st.rerun()
    try:
        plan = plan_for(g)
        grid(
            pd.concat(plan["lineups"])[
                [
                    "team",
                    "name",
                    "role",
                    "target_mix",
                    "carry_mix",
                    "rz_target_mix",
                    "rz_carry_mix",
                    "stamp",
                ]
            ],
            "opportunity_shares",
        )
    except ValueError as e:
        st.error(str(e))


def backtesting():
    st.caption(
        "Every forecast uses earlier weeks and chart timestamps before kickoff. Week 1 has no same-season history. Injury reports without archive timestamps and observed game weather stay out of replays."
    )
    with st.expander("Run a new walk-forward test"):
        upper = int(d["schedule"].week.max())
        first, last = st.slider("Weeks", 2, upper, (2, upper))
        split = st.number_input("Last training week", 2, upper, min(9, upper))
        tune = st.checkbox("Test four weight sets on identical games and seeds")
        st.caption(
            "Simulation count follows the sidebar. Results are stored separately from the packaged evaluation."
        )
        odds = upload("Optional verified historical player odds", "verified_prices", "history.csv")
        if st.button("Run backtest", type="primary"):
            result = run(d, first, last, n, weights, tune, split, progress("Walk-forward test"), odds)
            save_report(result, ROOT / "evaluations" / str(year))
            S["fresh_report"] = year
    custom = ROOT / "evaluations" / str(year)
    local = (custom / "meta.json").exists()
    report = read_report(custom if local and st.checkbox("Use my latest test", True) else report_path())
    if report:
        meta = report["meta"]
        st.caption(
            f"Data snapshot {meta['updated']}  ·  {meta['sample']:,} simulations / game  ·  Weights {meta['weights']}  ·  {len(meta['skipped'])} skipped games  ·  {meta['unmatched_players']} unmatched player appearances"
        )
        if meta["skipped"]:
            st.write(meta["skipped"])
        sample = st.radio(
            "Evaluation period", ["All eligible weeks", "Holdout only", "Training only"], horizontal=True
        )
        a = report["games"]
        p = report["players"]
        if sample != "All eligible weeks":
            mask = a.week > meta["split"] if sample == "Holdout only" else a.week <= meta["split"]
            a = a[mask]
            p = p[p.game_id.isin(a.game_id)]
        if len(a):
            m = game_metrics(a)
            bars(
                [
                    ("Games", len(a)),
                    ("Winner accuracy", pct(m["wins_accuracy"])),
                    ("Home Brier", f"{m['brier']:.3f}"),
                    ("Score MAE", f"{m['score_mae']:.2f}"),
                    ("Margin RMSE", f"{m['margin_rmse']:.2f}"),
                ]
            )
            st.caption(
                "Winner accuracy omits ties. Brier uses half credit for ties. The simple baseline uses each team’s scoring average. Market columns are schedule benchmarks with no certified capture time."
            )
            grid(
                pd.DataFrame(
                    [
                        dict(
                            measure=k,
                            model=m[k],
                            season=m.get(
                                "base_" + k, m.get("baseline_accuracy") if k == "wins_accuracy" else None
                            ),
                            schedule_market=m.get(
                                "market_" + k, m.get("market_accuracy") if k == "wins_accuracy" else None
                            ),
                        )
                        for k in [
                            "wins_accuracy",
                            "score_mae",
                            "score_rmse",
                            "margin_mae",
                            "margin_rmse",
                            "margin_bias",
                            "total_mae",
                            "total_rmse",
                            "total_bias",
                        ]
                    ]
                ),
                "benchmarks",
            )
            if not report["q1_players"].empty:
                tests = st.radio("Player backtest", ["Full game", "1Q"], horizontal=True, key="player_test_period")
                if tests == "1Q":
                    p = report["q1_players"]
                    p = p[p.game_id.isin(a.game_id)]
                    st.caption("Player errors and player calibration use 1Q only. Winner, margin, total and historical ROI remain full-game measures.")
            st.markdown("### Probability calibration")
            use = st.selectbox("Outcome", ["Home result"] + PSTATS, format_func=label_for)
            b = (
                bins(a.p_home, a.y_home)
                if use == "Home result"
                else bins(p.loc[p.stat == use, "prob"], p.loc[p.stat == use, "event"])
            )
            fig = go.Figure(
                go.Scatter(
                    x=[0, 1],
                    y=[0, 1],
                    line=dict(color="#68809b", dash="dot"),
                    name="Perfect calibration",
                )
            )
            fig.add_scatter(
                x=b.forecast, y=b.observed, mode="lines+markers", line=dict(color=MINT), name="Observed"
            )
            fig.update_xaxes(tickformat=".0%", title="Forecast", range=[0, 1])
            fig.update_yaxes(tickformat=".0%", title="Observed", range=[0, 1])
            chart(fig, 320)
            grid(b, "calibration")
            st.markdown("### Player errors")
            st.caption(
                "Positive bias means overestimation. Matched MAE and baseline MAE use the same rows with prior appearances. The test omits unobserved player-games. Accuracy uses fixed reference lines."
            )
            grid(errors(p), "player_errors", search=True)
            with st.expander("Review individual forecasts"):
                grid(a, "game_tests", search=True)
                grid(p, "player_tests", search=True)
        else:
            st.info("No games in this period.")
        st.markdown("### Weight trials")
        grid(report["tuning"], "trials")
        st.caption(
            "Selection minimizes training Brier only. Holdout results are shown separately. Game and player tables use the first row. Apply a different mix in Model Settings."
        )
        if len(report["roi"]):
            z = report["roi"]
            z = z[z.game_id.isin(a.game_id)]
            st.metric("Historical ROI · one unit per matched imported line", pct(z.profit.mean()))
            grid(z, "verified_history")
        else:
            st.info("No matched, timestamped and user-verified odds. Historical ROI is unavailable.")
    else:
        st.info("No saved evaluation for this season.")
    st.markdown("### Simulation stability")
    path = report_path() / "stability.csv"
    if st.button("Test selected matchup · six seeds", disabled=v is None):
        S["stab" + token] = stability(d, [g.game_id], 6, weights, progress("Comparing counts"))
    z = S.get("stab" + token, pd.read_csv(path) if path.exists() else None)
    if z is not None:
        st.caption(
            "Average within-matchup standard deviation across seeds. Probability columns are fractions. Games include "
            + ", ".join(z.game_id.unique())
        )
        grid(
            z.drop(columns="rep")
            .groupby(["game_id", "n"])
            .std()
            .groupby("n")
            .mean()
            .reset_index()
            .rename(columns={"home_win": "home_win_sd"}),
            "stability",
        )


def raw_data():
    st.caption(
        "Data from nflverse and nflfastR, with PFR snap and advanced data distributed by nflverse. See README for attribution."
    )
    st.caption(
        "Derived tables retain source identifiers. Schedules also contain market and postgame fields. Only explicit pregame inputs enter the simulation."
    )
    src = pd.DataFrame(d["meta"]["feeds"]).T.rename_axis("source").reset_index()
    grid(src, "feed_status")
    choices = {
        **{k: z for k, z in d.items() if k != "meta"},
        "pregame roles": roles,
        "defence matchups": logs,
    }
    if (
        S.get("result")
        and S["result"]["meta"]["game"] == g.game_id
        and (S.get("lastkey") == signature or S.get("lastkey") == "saved")
    ):
        choices["current simulation"] = None
        if "q1_box" in S["result"]:
            choices["1Q simulation"] = None
    kind = st.selectbox("Table", list(choices))
    raw = choices[kind]
    if raw is None:
        chosen = first_quarter(S["result"]) if kind == "1Q simulation" else S["result"]
        raw = pd.DataFrame(series_bank(chosen)).rename_axis("trial").reset_index()
    if "week" in raw and st.checkbox("Only selected week"):
        raw = raw[raw.week == week]
    st.caption(f"{len(raw):,} rows  ·  {len(raw.columns)} columns")
    grid(raw, "raw_" + kind, search=True)


def settings():
    st.markdown("### Model weights and game assumptions")
    st.caption(
        "The recent signal uses the change from the season average, with no extra weight for the overlapping last three. Weights normalize to 100%."
    )
    wind, rain, left, right = setting(g)
    with st.form("weights" + g.game_id):
        cols = st.columns(4)
        w = tuple(
            c.number_input(label, 0, 100, int(x))
            for c, label, x in zip(cols, ["Season", "Recent form", "Opponent", "Situation"], weights)
        )
        c1, c2 = st.columns(2)
        mph = c1.number_input("Wind speed · mph", 0, 80, int(wind))
        wet = c2.selectbox(
            "Precipitation scenario",
            [0, 1, 2],
            index=int(rain),
            format_func=lambda x: ["No adjustment", "Moderate", "Heavy"][x],
        )
        ashift = c1.slider(g.away_team + " pass tendency change · pp", -20, 20, int(left))
        hshift = c2.slider(g.home_team + " pass tendency change · pp", -20, 20, int(right))
        new_seed = st.number_input("Random seed", 0, 2147483646, int(seed))
        if st.form_submit_button("Apply settings", type="primary"):
            if not sum(w):
                st.error("At least one weight must be positive.")
            else:
                S["weights"] = w
                S["seed"] = new_seed
                S.setdefault("weather", {})[(token, g.game_id)] = (mph, wet, ashift, hshift)
                S["lastkey"] = None
                st.rerun()
    st.caption(
        "Weather is a manual scenario. Zero means no adjustment. The app never reads final game weather into predictions. Use a pass shift to model a coaching or personnel change."
    )
    if st.button("Reset weights, seed and this game’s weather"):
        S["weights"] = WEIGHTS
        S["seed"] = 26
        S.setdefault("weather", {}).pop((token, g.game_id), None)
        S["lastkey"] = None
        st.rerun()
    st.markdown("### Optional charting")
    st.caption(
        "Missing routes, receiver alignment and man/zone coverage remain blank. Use the templates with observed games only. Alignment is a predominant player-game designation. Coverage is descriptive."
    )
    c1, c2 = st.columns(2)
    with c1:
        st.download_button(
            "Player charting template", (ROOT / "templates/alignment.csv").read_bytes(), "alignment.csv"
        )
        pf = st.file_uploader("Routes and alignment", type="csv")
    with c2:
        st.download_button(
            "Coverage template", (ROOT / "templates/coverage.csv").read_bytes(), "coverage.csv"
        )
        cf = st.file_uploader("Coverage by defence", type="csv")
    if st.button("Apply uploads to session"):
        x = pf.getvalue() if pf else None
        y = cf.getvalue() if cf else None
        source(path, x, y)
        S["pb"] = x
        S["cb"] = y
        S["lastkey"] = None
        st.rerun()
    st.markdown("### Data and method")
    st.write(
        "Each possession runs against the clock. Field position, down, distance, opponent-adjusted rates, score state and available players affect the next snap. Gains are sampled from earlier plays. First launch compiles a local CPU kernel."
    )
    st.caption(
        "The model is an approximation. The included README documents assumptions, missing features, known bias and how to switch seasons."
    )


with st.sidebar:
    st.markdown(
        '<div class="brand"><span>◩</span> FIELDROOM</div><div class="label">NFL  /  simulation lab</div>',
        unsafe_allow_html=True,
    )
    c1, c2 = st.columns(2)
    year = int(c1.number_input("Season", min_value=2025, max_value=2040, value=2026, step=1))
    if S.get("dataset") != year:
        S.pop("sync_error", None)
        S["dataset"] = year
        for k in ["pb", "cb", "result", "lastkey"]:
            S.pop(k, None)
    folder = folder_for(year)
    automatic = S.get("auto", True)
    update = st.button("↻  Refresh statistics", width="stretch")
    stale = (
        folder is None
        or (
            utcnow() - datetime.fromisoformat(json.loads((folder / "meta.json").read_text())["updated"])
        ).total_seconds()
        > 21600
    )
    if update or (stale and automatic and time.time() - S.get(f"try{year}", 0) > 1800):
        S[f"try{year}"] = time.time()
        try:
            with st.spinner("Fetching and validating season feeds…"):
                info = refresh(year)
                folder = folder_for(year)
                S.pop("sync_error", None)
                S.pop("pb", None)
                S.pop("cb", None)
        except Exception as e:
            S["sync_error"] = str(e)
    if S.get("sync_error"):
        st.warning("Refresh failed. " + S["sync_error"])
    if folder is None:
        st.error(
            "No snapshot for this season yet. Select a season with a completed week or refresh when feeds are available."
        )
        st.stop()
    path = str(folder)
    pb = S.get("pb")
    cb = S.get("cb")
    token = folder.name + hashlib.sha256((pb or b"") + (cb or b"")).hexdigest()[:9]
    d, roles, logs = source(path, pb, cb)
    schedule = d["schedule"]
    upcoming = schedule[(schedule.kickoff > utcnow()) & ~schedule.final]
    weeks = sorted(schedule.week.unique().tolist())
    current = int(upcoming.week.min()) if len(upcoming) else int(schedule[schedule.final].week.max())
    week = c2.selectbox("Week", weeks, index=weeks.index(current), key="week" + str(year))
    slate = schedule[schedule.week == week].copy()
    custom = st.checkbox("Custom matchup")
    if custom:
        away = st.selectbox("Away", TEAMS, index=TEAMS.index("BUF"))
        home = st.selectbox("Home", [t for t in TEAMS if t != away], index=0)
        g = slate.iloc[0].copy()
        g["away_team"] = away
        g["home_team"] = home
        g["game_id"] = f"{year}_{week:02d}_{away}_{home}_custom"
        g["location"] = "Home"
        g["home_rest"] = 7
        g["away_rest"] = 7
        g["final"] = False
        g["kickoff"] = slate.kickoff.max()
    else:
        games = slate.game_id.tolist()
        nextg = slate[(slate.kickoff > utcnow()) & ~slate.final]
        default_game = nextg.iloc[0].game_id if len(nextg) else games[0]
        selected = st.selectbox(
            "Matchup",
            games,
            index=games.index(default_game),
            format_func=lambda x: x[8:].replace("_", "  @  "),
            key="game" + str(year) + str(week),
        )
        g = slate[slate.game_id == selected].iloc[0]
    n = st.selectbox("Simulations per game", COUNTS, index=1, format_func=lambda x: f"{x:,}")
    if n >= 25000:
        st.caption("Large runs may exceed cloud memory. If the server restarts, try 5,000 simulations.")
    manual = st.button("Run game", type="primary", width="stretch")
    page = st.radio("Workspace", [*PAGES[:2], BOX_PAGE, *PAGES[2:]], index=1, label_visibility="collapsed")
    st.divider()
    auto = st.toggle("Auto-refresh after 6 hours", value=automatic, key="auto_toggle")
    S["auto"] = auto
    st.caption("Checks on launch and interaction. Download times are shown in Eastern time.")
    st.caption("LA = Los Angeles Rams  ·  LAC = Chargers")
weights = S.get("weights", WEIGHTS)
seed = S.get("seed", 26)
signature = (token, g.game_id, n, tuple(weights), seed, setting(g), S.get("editrev", 0))
updated = pd.Timestamp(d["meta"]["updated"]).tz_convert("America/New_York")
st.markdown(
    f'<div class="label">{year} &nbsp; / &nbsp; WEEK {week:02d} &nbsp; / &nbsp; {g.away_team} &nbsp; AT &nbsp; {g.home_team}</div>',
    unsafe_allow_html=True,
)
st.title(page)
st.markdown('<span class="phone-tip" style="display:none">Open the top-left menu for games and views. Swipe tables sideways for more columns.</span>', unsafe_allow_html=True)
st.caption(
    f"Updated {updated:%b %d, %Y · %I:%M %p %Z}   /   {d['meta']['completed']} completed games   /   Statistics through week {min(week - 1, int(d['team'].week.max()))}   /   {n:,} trials"
)
if (utcnow() - updated.to_pydatetime()).total_seconds() > 86400:
    st.warning("Cached snapshot is over 24 hours old. Refresh for new games and availability.")
missing = [k for k, a in d["meta"]["feeds"].items() if not a["rows"]]
if missing:
    st.warning("Feeds unavailable • " + ", ".join(missing))
if g.final or (not custom and pd.notna(g.kickoff) and g.kickoff <= utcnow()):
    st.caption(
        "Pregame replay • game has started. Untimestamped injury and reserve information is excluded."
    )
if custom:
    st.caption(
        "Hypothetical pairing • equal rest. Bye teams use recent personnel if the weekly chart is unavailable."
    )
v = context(path, pb, cb, week) if len(d["team"][d["team"].week < week]) else None
if v is None:
    st.info(
        "Week 1 has no earlier games in this season. Select Week 2 or later to project from real data."
    )
    if page not in [PAGES[0], PAGES[11], PAGES[12], PAGES[13]]:
        st.stop()
try:
    needs_sim = page == BOX_PAGE or page in [PAGES[i] for i in [1, 2, 6, 7, 8, 9]]
    saved = S.get("lastkey") == "saved" and S.get("result", {}).get("meta", {}).get("game") == g.game_id
    if v and (
        manual or (needs_sim and not saved and (S.get("lastkey") != signature or "result" not in S))
    ):
        with st.spinner("Preparing pregame inputs and simulating…"):
            run_match(g, True)
        if not needs_sim:
            st.success("Game simulated. Open Game Simulator to review.")
    result = S.get("result")
    if needs_sim:
        if ((token, g.game_id) in S.get("overrides", {})) or any(setting(g)):
            st.caption("Manual scenario active • see Injury Report and Model Settings for changes.")
        if saved and not manual:
            st.warning(
                f"Saved run • {result['meta']['n']:,} trials from {result['meta']['updated']}. Select Run game to return to current inputs. Historical panels use the current snapshot."
            )
        if (
            not custom
            and not g.final
            and v.inj[v.inj.team.isin([g.away_team, g.home_team])].team.nunique() < 2
        ):
            st.caption(
                "Availability warning • selected-week injury coverage is incomplete. Check Injury Report."
            )
        if any(a.stamp.isna().any() for a in result["lineups"]):
            st.warning(
                "Depth chart missing for at least one side. Recent usage supplies a provisional lineup."
            )
    period = "Full game"
    if page == BOX_PAGE or page in [PAGES[i] for i in (2, 3, 6, 7, 8, 9)]:
        period = st.radio("Period", ["Full game", "1Q"], horizontal=True,
                          index=1 if S.get("period_choice")=="1Q" else 0, key="player_period")
        S["period_choice"] = period
    is_q1 = period == "1Q"
    period_key = "q1_" if is_q1 else ""
    if is_q1:
        if needs_sim:
            if "q1_box" not in result:
                st.info("This older saved game has full-game stats only. Click Run game to create a new simulation with 1Q results.")
                st.stop()
            result = first_quarter(result)
        if page in [PAGES[2], PAGES[3], PAGES[6]]:
            v, logs = period_context(v)
            if page == PAGES[3] and logs is None:
                st.stop()
        st.caption("1Q only · Plays starting in the first 15 minutes. Historical averages count game appearances, including zero first-quarter touches.")
    if page == PAGES[0]:
        weekly()
    elif page == PAGES[1]:
        simulator(result)
    elif page == BOX_PAGE:
        projected_box(result)
    elif page == PAGES[2]:
        projections_page(result)
    elif page == PAGES[3]:
        defence_position()
    elif page in PAGES[4:6]:
        rankings(page == PAGES[5])
    elif page == PAGES[6]:
        props(result)
    elif page == PAGES[7]:
        alternates(result)
    elif page == PAGES[8]:
        touchdowns(result)
    elif page == PAGES[9]:
        correlations(result)
    elif page == PAGES[10]:
        injuries()
    elif page == PAGES[11]:
        backtesting()
    elif page == PAGES[12]:
        raw_data()
    else:
        settings()
except (ValueError, KeyError, TypeError, IndexError, AttributeError, PermissionError) as e:
    st.error(f"Cannot complete this view • {e}. Check inputs, availability and source coverage.")

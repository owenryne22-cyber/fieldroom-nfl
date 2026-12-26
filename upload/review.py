"""Result persistence, common tables, filters and summaries."""

import json
from io import BytesIO, StringIO

import numpy as np
import pandas as pd

from feeds import ROOT, utcnow
from markets import PSTATS, players, values

SAVE_DIR = ROOT / "runs"


def store_run(s):
    SAVE_DIR.mkdir(exist_ok=True)
    path = SAVE_DIR / (s["meta"]["game"] + "_" + utcnow().strftime("%Y%m%dT%H%M%S%fZ") + ".npz")
    np.savez_compressed(
        path,
        meta=json.dumps(s["meta"]),
        teams=s["teams"],
        box=s["box"],
        **{k: s[k] for k in ("q1_box", "q1_teams") if k in s},
        **{
            "lineup" + str(j): a.to_json(orient="records", date_format="iso", double_precision=14)
            for j, a in enumerate(s["lineups"])
        },
    )
    return path


def restore(path):
    with np.load(path, allow_pickle=False) as z:
        return dict(
            meta=json.loads(str(z["meta"])),
            teams=z["teams"],
            box=z["box"],
            **{k: z[k] for k in ("q1_box", "q1_teams") if k in z.files},
            lineups=[
                pd.read_json(
                    StringIO(str(z["lineup" + str(i)])),
                    orient="records",
                    convert_dates=False,
                    convert_axes=False,
                )
                for i in range(2)
            ],
        )


def workbook(df):
    b = BytesIO()
    with pd.ExcelWriter(
        b,
        engine="xlsxwriter",
        engine_kwargs={"options": {"strings_to_formulas": False, "strings_to_urls": False}},
    ) as w:
        x = df.copy()
        for col in x.select_dtypes(include=["datetimetz"]):
            x[col] = x[col].astype(str)
        x.to_excel(w, sheet_name="Fieldroom", index=False)
        sheet = w.sheets["Fieldroom"]
        sheet.freeze_panes(1, 0)
        if len(x):
            sheet.autofilter(0, 0, len(x), len(x.columns) - 1)
        sheet.set_column(0, len(x.columns) - 1, 17)
        sheet.set_row(
            0, 24, w.book.add_format({"bg_color": "#153744", "font_color": "#65EDC3", "bold": True})
        )
    return b.getvalue()


def results_table(s):
    a = s["teams"]
    score = a[:, :, 0]
    b = s["box"]
    rows = []
    for i, name in enumerate(s["meta"]["teams"]):
        x = score[:, i]
        y = score[:, 1 - i]
        rows.append(
            dict(
                team=name,
                win=(x > y).mean(),
                tie=(x == y).mean(),
                average=x.mean(),
                median=np.median(x),
                p10=np.percentile(x, 10),
                p90=np.percentile(x, 90),
                pass_yards=b[:, i, 0, 0].mean(),
                net_pass=(b[:, i, 0, 0] - a[:, i, 10]).mean(),
                rush_yards=b[:, i, :, 5].sum(1).mean(),
                plays=a[:, i, 1].mean(),
                drives=a[:, i, 2].mean(),
                giveaways=a[:, i, 4].mean(),
            )
        )
    return pd.DataFrame(rows)


def scripts(s):
    a = s["teams"]
    x = a[:, :, 0]
    total = x.sum(1)
    delta = x[:, 1] - x[:, 0]
    half = a[:, :, 7]
    results = {
        "One score • margin ≤ 8": np.abs(delta) <= 8,
        "Shootout • 56+ points": total >= 56,
        "Low scoring • ≤ 34 points": total <= 34,
        "Early lead • 10+ at half": np.abs(half[:, 0] - half[:, 1]) >= 10,
        "Comeback • won after trailing by 10+": ((delta > 0) & (a[:, 0, 8] >= 10))
        | ((delta < 0) & (a[:, 1, 8] >= 10)),
        "Blowout • margin ≥ 17": np.abs(delta) >= 17,
        "Overtime": a[:, 0, 11] == 1,
    }
    return pd.DataFrame(
        [dict(scenario=k, probability=v.mean(), hits=int(v.sum())) for k, v in results.items()]
    )


def series_bank(s):
    x = s["teams"][:, :, 0]
    data = {"Game · total": x.sum(1), "Home · margin": x[:, 1] - x[:, 0]}
    for i, t in enumerate(s["meta"]["teams"]):
        data[t + " · win"] = (x[:, i] > x[:, 1 - i]).astype(int)
        data[t + " · score"] = x[:, i]
    from markets import STATS

    for i, j, p in players(s):
        for stat in STATS[p.pos]:
            data[f"{p.team} · {p.name} · {stat}"] = values(s, i, j, stat)
    if s["meta"].get("period") == "1Q":
        data = {k.replace(" · win", " · ahead").replace("Game · total", "1Q · total"): val
                for k, val in data.items()}
    return data


def player_detail(v, player, opp):
    p = v.p[(v.p.player_id == player.player_id) & (v.p.team == player.team)]
    style = v.t.groupby("opponent")[["epa", "neutral_pass", "explosive", "sack_rate", "success"]].mean()
    scaled = (style - style.mean()) / style.std().replace(0, 1)
    similar = scaled.sub(scaled.loc[opp]).pow(2).sum(1).drop(opp).nsmallest(8).index
    groups = {
        "Season": p,
        "Last 5": p.tail(5),
        "Last 3": p.tail(3),
        "Home": p[p.home],
        "Away": p[~p.home],
        "Similar defences": p[p.opponent.isin(similar)],
    }
    out = []
    for label, z in groups.items():
        a = (
            z[
                PSTATS
                + [
                    "snap",
                    "target_share",
                    "carry_share",
                    "receiving_air_yards",
                    "receiving_yards_after_catch",
                    "rz_targets",
                    "rz_carries",
                    "end_targets",
                    "goal_carries",
                    "goal_targets",
                    "td_game",
                    "routes",
                ]
            ]
            .mean()
            .to_dict()
        )

        def ratio(c, k):
            ok = z[z[k].notna()]
            if ok[k].sum() > 0:
                return ok[c].sum() / ok[k].sum()
            return np.nan

        a.update(
            catch_rate=ratio("receptions", "targets"),
            adot=ratio("receiving_air_yards", "targets"),
            yprr=ratio("receiving_yards", "routes"),
            route_participation=z.routes.sum() / z.loc[z.routes.notna(), "dropbacks"].sum()
            if z.loc[z.routes.notna(), "dropbacks"].sum() > 0
            else np.nan,
        )
        out.append(dict(window=label, games=len(z), **a))
    game_scripts = []
    for label in ["trailing", "close", "leading"]:
        game_scripts.append(
            dict(
                state=label,
                **{
                    c: p[label + "_" + c].sum()
                    for c in [
                        "targets",
                        "receiving_yards",
                        "passes",
                        "passing_yards",
                        "carries",
                        "rushing_yards",
                    ]
                },
            )
        )
    return pd.DataFrame(out), pd.DataFrame(game_scripts), p, list(similar)


def ranking(t, defence=False):
    cols = "points pass_yards net_pass rush_yards plays pass_rate run_rate neutral_pass epa success ypa ypc red_zone third_down explosive top_min pressure_rate sack_rate hit_rate turnover_rate turnovers pace missed_tackle_rate man_rate zone_rate".split()
    key = "opponent" if defence else "team"
    a = t.groupby(key)[cols].mean()
    a["games"] = t.groupby(key).size()
    a["pressure_games"] = t.groupby(key).pressure_rate.count()
    if defence:
        a["stops"] = 1 - a.success
        a["rz_stops"] = 1 - a.red_zone
        a["third_down_stops"] = 1 - a.third_down
    else:
        a["clean_pocket_proxy"] = 1 - a.pressure_rate
    return a.rename_axis("team").reset_index()


def common_pairs(s):
    """Explain relationships using continuous totals without applying a prop line."""
    rows = []

    def add(first, a, second, b):
        rho = np.corrcoef(a, b)[0, 1] if np.std(a) > 0 and np.std(b) > 0 else np.nan
        rows.append(
            dict(
                first=first,
                second=second,
                correlation=rho,
                direction="Positive"
                if rho > 0.01
                else "Negative"
                if rho < -0.01
                else "Near zero"
                if np.isfinite(rho)
                else "Unavailable",
            )
        )

    names = s["meta"]["teams"]
    t = s["teams"][:, :, 0]
    add(names[0] + " QB yards", s["box"][:, 0, 0, 0], names[1] + " QB yards", s["box"][:, 1, 0, 0])
    for i, a in enumerate(s["lineups"]):
        q = a.iloc[0]["name"]
        w = a[a.pos.isin(["WR", "TE"])].nlargest(2, "target_mix")
        if len(w):
            j = w.index[0]
            rec = a.loc[j, "name"]
            add(
                q + " passing yards",
                values(s, i, 0, "passing_yards"),
                rec + " receiving yards",
                values(s, i, j, "receiving_yards"),
            )
            add(
                q + " passing TDs",
                values(s, i, 0, "passing_tds"),
                rec + " receiving TDs",
                values(s, i, j, "receiving_tds"),
            )
            add("Game total", t.sum(1), rec + " receiving yards", values(s, i, j, "receiving_yards"))
            if len(w) > 1:
                k = w.index[1]
                add(
                    rec + " targets",
                    values(s, i, j, "targets"),
                    a.loc[k, "name"] + " targets",
                    values(s, i, k, "targets"),
                )
        rb = a[a.pos == "RB"].nlargest(1, "carry_mix")
        if len(rb):
            j = rb.index[0]
            add(
                a.loc[j, "name"] + " rushing yards",
                values(s, i, j, "rushing_yards"),
                names[i] + (" ahead after 1Q" if s["meta"].get("period") == "1Q" else " win"),
                t[:, i] > t[:, 1 - i],
            )
    return pd.DataFrame(rows)

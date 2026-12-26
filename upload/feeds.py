"""nflverse -> atomic, portable season snapshots. No sportsbook inputs in features."""

import json
import os
import shutil
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent
TEAMS = "ARI ATL BAL BUF CAR CHI CIN CLE DAL DEN DET GB HOU IND JAX KC LA LAC LV MIA MIN NE NO NYG NYJ PHI PIT SEA SF TB TEN WAS".split()
POS = ["QB", "RB", "TE", "WR"]
BASE = "https://github.com/nflverse/nflverse-data/releases/download/"
FILES = dict(
    schedule="https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv",
    pbp="pbp/play_by_play_{y}",
    weekly="stats_player/stats_player_week_{y}",
    depth="depth_charts/depth_charts_{y}",
    roster="rosters/roster_{y}",
    snaps="snap_counts/snap_counts_{y}",
    ids="players/players",
    injuries="injuries/injuries_{y}",
    passing="pfr_advstats/advstats_week_pass_{y}",
    tackling="pfr_advstats/advstats_week_def_{y}",
)
PSTATS = "passing_yards attempts completions passing_tds passing_interceptions rushing_yards carries rushing_tds receiving_yards receptions targets longest_reception receiving_tds combined_yards touchdowns first_td".split()
EXTRA = "receiving_air_yards receiving_yards_after_catch".split()
KEY = ["game_id", "team"]
PK = KEY + ["player_id"]


def utcnow():
    return datetime.now(timezone.utc)


def fetch(year, local=None):
    status = {}

    def one(k):
        url = FILES[k].format(y=year)
        if not url.startswith("https"):
            url = BASE + url + ".parquet"
        try:
            if local:
                f = Path(local) / url.split("/")[-1]
                raw = f.read_bytes()
                modified = datetime.fromtimestamp(f.stat().st_mtime, timezone.utc).isoformat()
            else:
                r = requests.get(url, timeout=(10, 65))
                r.raise_for_status()
                modified = r.headers.get("Last-Modified", "")
                raw = r.content
            df = (
                pd.read_csv(BytesIO(raw), low_memory=False)
                if k == "schedule"
                else pd.read_parquet(BytesIO(raw), columns=(
                    ["dt","pos_abb","gsis_id","team","pos_rank","player_name"]
                    if k == "depth" else None), use_threads=False)
            )
            if "season" in df:
                df = df[df.season == year].copy()
            if df.empty:
                raise ValueError("No season records")
            status[k] = dict(
                rows=len(df),
                url=url,
                source_time=modified,
                latest_week=int(df.week.max()) if "week" in df else None,
            )
            return df
        except Exception as e:
            status[k] = dict(rows=0, url=url, error=f"{type(e).__name__} • source unavailable")
            return pd.DataFrame()

    with ThreadPoolExecutor(max_workers=2) as pool:
        src = dict(zip(FILES, pool.map(one, FILES)))
    missing = [k for k in ["schedule", "weekly", "pbp"] if src[k].empty]
    if missing:
        raise ValueError(
            "No usable data for "
            + str(year)
            + " • "
            + ", ".join(missing)
            + ". Check connection or season availability."
        )
    return src, status


def prep_depth(d, s):
    rows = []
    if not d.empty and "dt" in d:
        d = d[d.pos_abb.isin(POS + ["FB"]) & d.gsis_id.notna()].copy()
        d["stamp"] = pd.to_datetime(d.dt, utc=True, format="mixed")
        for team, x in d.groupby("team"):
            stamps = sorted(x.stamp.unique())
            groups = x.groupby("stamp")
            for g in s[(s.home_team == team) | (s.away_team == team)].itertuples():
                ok = [v for v in stamps if v < g.kickoff]
                if not ok:
                    continue
                a = groups.get_group(ok[-1]).sort_values("pos_rank").drop_duplicates("gsis_id").copy()
                a["game_id"] = g.game_id
                rows.append(a)
    cols = PK + ["name", "pos", "depth", "stamp"]
    if not rows:
        return pd.DataFrame(columns=cols)
    z = pd.concat(rows).rename(
        columns={"gsis_id": "player_id", "player_name": "name", "pos_abb": "pos", "pos_rank": "depth"}
    )
    z.loc[z.pos == "FB", "depth"] += 3
    z["pos"] = z.pos.replace({"FB": "RB"})
    return z[cols].reset_index(drop=True)


def make_team(p, s, x):
    a = p.copy()
    a["att"] = a.pass_attempt - a.sack
    a["drop"] = a.pass_attempt
    a["neu"] = a["drop"].where(
        (a.score_differential.abs() <= 7) & (a.qtr <= 3) & (a.half_seconds_remaining > 120)
    )
    a["third"] = a.third_down_converted.where(a.down == 3)
    a["boom"] = ((a.yards_gained >= 20) | ((a.rush_attempt == 1) & (a.yards_gained >= 10))).astype(float)
    a["to"] = a.interception + a.fumble_lost
    a["td"] = a.pass_touchdown + a.rush_touchdown
    a["fumb"] = a.fumble_lost
    a["success"] = a.epa.gt(0).astype(float)
    a["pace"] = (-a.groupby(["game_id", "fixed_drive"]).half_seconds_remaining.diff()).where(
        lambda t: t.between(1, 46)
    )
    b = (
        a.groupby(KEY)
        .agg(
            opponent=("defteam", "first"),
            week=("week", "first"),
            plays=("down", "size"),
            dropbacks=("drop", "sum"),
            pass_rate=("drop", "mean"),
            neutral_pass=("neu", "mean"),
            epa=("epa", "mean"),
            success=("success", "mean"),
            third_down=("third", "mean"),
            explosive=("boom", "mean"),
            turnovers=("to", "sum"),
            sacks=("sack", "sum"),
            rush_yards=("rushing_yards", "sum"),
            pass_yards=("passing_yards", "sum"),
            net_pass=("yards_gained", "sum"),
            att=("att", "sum"),
            runs=("rush_attempt", "sum"),
            completions=("complete_pass", "sum"),
            ints=("interception", "sum"),
            fumble_rate=("fumb", "mean"),
            pace=("pace", "mean"),
            hits=("qb_hit", "sum"),
            off_tds=("td", "sum"),
        )
        .reset_index()
    )
    b["run_rate"] = 1 - b.pass_rate
    b["net_pass"] -= b.rush_yards
    b["ypa"] = b.pass_yards / b.att
    b["ypc"] = b.rush_yards / b.runs
    b["ypr"] = b.pass_yards / b.completions
    b["sack_rate"] = b.sacks / b.dropbacks
    b["hit_rate"] = b.hits / b.dropbacks
    b["turnover_rate"] = b.turnovers / b.plays
    b["int_rate"] = b.ints / b.att
    b["comp_rate"] = b.completions / b.att
    drives = (
        a.groupby(KEY + ["fixed_drive"])
        .agg(
            closest=("yardline_100", "min"),
            td=("td", "max"),
            top=("drive_time_of_possession", "first"),
            start=("yardline_100", "first"),
        )
        .reset_index()
    )
    drives["rz"] = drives.td.where(drives.closest <= 20)
    times = drives.top.str.extract(r"^(\d+):(\d+)").astype(float)
    drives["minutes"] = times[0] + times[1] / 60
    b = b.merge(
        drives.groupby(KEY)
        .agg(
            red_zone=("rz", "mean"),
            possessions=("td", "size"),
            start_yards_to_goal=("start", "mean"),
            top_min=("minutes", "sum"),
        )
        .reset_index()
    )
    for k, c in [
        ("passing", ["times_pressured"]),
        ("tackling", ["def_missed_tackles", "def_tackles_combined"]),
    ]:
        u = x[k]
        if k == "tackling" and not u.empty:
            u = u.assign(team=u.opponent)
        if not u.empty:
            b = b.merge(u.groupby(KEY)[c].sum(min_count=1).reset_index(), on=KEY, how="left")
        else:
            for col in c:
                b[col] = np.nan
    b["pressure_rate"] = b.times_pressured / b.dropbacks
    b["missed_tackle_rate"] = b.def_missed_tackles / (b.def_tackles_combined + b.def_missed_tackles)
    b = b.merge(
        s[["game_id", "home_team", "home_score", "away_score", "kickoff", "home_coach", "away_coach"]]
    )
    b["home"] = b.team == b.home_team
    b["points"] = np.where(b.home, b.home_score, b.away_score)
    b["coach"] = np.where(b.home, b.home_coach, b.away_coach)
    b["man_rate"] = np.nan
    b["zone_rate"] = np.nan
    return (
        b.drop(columns=["home_score", "away_score", "home_team", "away_coach", "home_coach"])
        .replace([np.inf, -np.inf], np.nan)
        .sort_values("kickoff")
    )


def make_players(p, allplays, x, team):
    w = x["weekly"].copy()
    w = w[w.game_id.isin(p.game_id.unique())].copy()
    w = w.rename(columns={"player_display_name": "name", "position": "pos"})
    w = w[PK + ["name", "pos"] + [c for c in PSTATS + EXTRA if c in w]].drop_duplicates(PK)
    snap = x["snaps"]
    if not snap.empty and not x["ids"].empty:
        ids = x["ids"].dropna(subset=["pfr_id", "gsis_id"]).set_index("pfr_id").gsis_id
        ss = snap[
            snap.game_id.isin(p.game_id.unique())
            & (snap.offense_snaps > 0)
            & snap.position.isin(POS + ["FB", "HB"])
        ].copy()
        ss["player_id"] = ss.pfr_player_id.map(ids[~ids.index.duplicated()])
        ss = ss.rename(columns={"offense_pct": "snap"}).dropna(subset=["player_id"])
        w = w.merge(ss[PK + ["player", "position", "snap"]].drop_duplicates(PK), how="outer", on=PK)
        w["name"] = w.name.fillna(w.player)
        # Some two-way players have defensive weekly position codes even on
        # days with offensive production. Retain the totals when offensive
        # snap data confirms a skill position for the same team and game.
        w["pos"] = w.pos.where(w.pos.isin(POS + ["FB", "HB"]), w.position)
        w = w.drop(columns=["position", "player"])
    else:
        w["snap"] = np.nan
    w = w[w.pos.isin(POS + ["FB", "HB"])].copy()
    w["pos"] = w.pos.replace({"FB": "RB", "HB": "RB"})
    for c in list(w.columns):
        if c in PSTATS + EXTRA:
            w[c] = w[c].fillna(0)
    w = w.merge(team[KEY + ["home", "opponent", "week", "kickoff", "runs", "dropbacks"]])
    w["target_share"] = w.targets / w.groupby(KEY).targets.transform("sum").clip(lower=1)
    w["carry_share"] = w.carries / w.runs.clip(lower=1)
    w["combined_yards"] = w.rushing_yards + w.receiving_yards
    w["touchdowns"] = w.rushing_tds + w.receiving_tds
    w["td_game"] = (w.touchdowns > 0).astype(float)
    td = (
        allplays[(allplays.touchdown == 1) & (allplays.two_point_attempt != 1)]
        .sort_values(["game_id", "play_id"])
        .drop_duplicates("game_id")
    )
    w["first_td"] = w.player_id.eq(w.game_id.map(td.set_index("game_id").td_player_id)).astype(int)
    for field, suffix, yard in [
        ("receiver", "targets", "receiving_yards"),
        ("rusher", "carries", "rushing_yards"),
        ("passer", "passes", "passing_yards"),
    ]:
        v = p[p[field + "_player_id"].notna() & ((p.sack != 1) if field == "passer" else True)].copy()
        v["player_id"] = v[field + "_player_id"]
        cols = ["rz_" + suffix, "goal_" + suffix, "explosive_" + suffix]
        v[cols[0]] = v.yardline_100 <= 20
        v[cols[1]] = v.yardline_100 <= 5
        v[cols[2]] = v[yard] >= (10 if field == "rusher" else 20)
        if field == "receiver":
            v["end_targets"] = v.air_yards >= v.yardline_100
            cols += ["end_targets"]
            w = w.merge(
                v.groupby(PK).receiving_yards.max().rename("longest_reception"), on=PK, how="left"
            )
            w["longest_reception"] = w.longest_reception.fillna(0)
        for script, mask in [
            ("trailing", v.score_differential < -7),
            ("close", v.score_differential.abs() <= 7),
            ("leading", v.score_differential > 7),
        ]:
            c = script + "_" + suffix
            v[c] = mask
            v[script + "_" + yard] = v[yard].where(mask, 0)
            cols += [c, script + "_" + yard]
        w = w.merge(v.groupby(PK)[cols].sum(), how="left", on=PK)
        w[cols] = w[cols].fillna(0)
    w["routes"] = np.nan
    w["alignment"] = None
    return w.sort_values("kickoff").reset_index(drop=True)


def quarter_players(p, allplays, appearances):
    """Observed 1Q stats for known game appearances. Do not assume Q1 snaps."""
    cols = PK + ["name", "pos", "opponent", "home", "week", "kickoff"]
    keep = PSTATS + [
        f"{metric}_{kind}" for kind in ("targets", "carries", "passes")
        for metric in ("rz", "explosive")
    ]
    if "qtr" not in p or "qtr" not in allplays:
        return pd.DataFrame(columns=cols + keep + ["alignment"])
    q = p[p.qtr == 1].copy()
    # Require Q1 activity and a recorded transition to the second quarter.
    ids = set(q.game_id) & set(allplays.loc[allplays.qtr == 2, "game_id"])
    result = appearances[appearances.game_id.isin(ids)][cols].copy()
    result = result.set_index(PK)
    for key in keep:
        result[key] = 0.0

    def add(src, id_col, metrics, maximum=False):
        valid = src[id_col].notna()
        if not valid.any():
            return
        z = src.loc[valid, KEY + [id_col]].rename(columns={id_col: "player_id"}).copy()
        for col, val in metrics.items():
            z[col] = val
        grouped = z.groupby(PK)[list(metrics)]
        agg = grouped.max() if maximum else grouped.sum()
        matched = agg.index.intersection(result.index)
        if len(matched):
            if maximum:
                result.loc[matched, list(metrics)] = agg.loc[matched].fillna(0).to_numpy()
            else:
                result.loc[matched, list(metrics)] += agg.loc[matched].fillna(0).to_numpy()

    throws = q[(q.pass_attempt == 1) & (q.sack != 1)]
    rushes = q[q.rush_attempt == 1]
    add(throws, "passer_player_id", {
        "attempts": 1, "passing_yards": throws.passing_yards,
        "completions": throws.complete_pass, "passing_tds": throws.pass_touchdown,
        "passing_interceptions": throws.interception,
        "rz_passes": throws.yardline_100 <= 20, "explosive_passes": throws.passing_yards >= 20,
    })
    add(throws, "receiver_player_id", {
        "targets": 1, "receptions": throws.complete_pass, "receiving_yards": throws.receiving_yards,
        "rz_targets": throws.yardline_100 <= 20, "explosive_targets": throws.receiving_yards >= 20,
    })
    complete = throws[throws.complete_pass == 1]
    add(complete, "receiver_player_id", {"longest_reception": complete.receiving_yards}, maximum=True)
    add(rushes, "rusher_player_id", {
        "carries": 1, "rushing_yards": rushes.rushing_yards,
        "rz_carries": rushes.yardline_100 <= 20, "explosive_carries": rushes.rushing_yards >= 10,
    })
    # Laterals can transfer yards and scoring credit, never a second catch.
    for who, field in [("receiver", "receiving_yards"), ("rusher", "rushing_yards")]:
        player, yards = "lateral_" + who + "_player_id", "lateral_" + field
        if player in q and yards in q:
            add(q, player, {field: q[yards]})
    add(q, "td_player_id", {"rushing_tds": q.rush_touchdown, "receiving_tds": q.pass_touchdown})
    first = (allplays[(allplays.qtr == 1) & (allplays.touchdown == 1) &
                      (allplays.two_point_attempt != 1)]
             .sort_values(["game_id", "play_id"]).drop_duplicates("game_id"))
    result = result.reset_index()
    result["combined_yards"] = result.rushing_yards + result.receiving_yards
    result["touchdowns"] = result.rushing_tds + result.receiving_tds
    result["first_td"] = (result.player_id.eq(result.game_id.map(first.set_index("game_id").td_player_id))
                          & result.touchdowns.gt(0)).astype(int)
    result["alignment"] = None
    return result.sort_values("kickoff").reset_index(drop=True)


def process(x):
    s = x["schedule"]
    s = s[
        s.game_type.isin(["REG", "WC", "DIV", "CON", "SB"])
        & s.home_team.isin(TEAMS)
        & s.away_team.isin(TEAMS)
    ].copy()
    s["kickoff"] = (
        pd.to_datetime(s.gameday + " " + s.gametime, errors="coerce")
        .dt.tz_localize("America/New_York")
        .dt.tz_convert("UTC")
    )
    s = s.sort_values("kickoff").reset_index(drop=True)
    raw = x["pbp"]
    ids = set(s[s.home_score.notna() & s.away_score.notna() & (s.kickoff < utcnow())].game_id) & set(
        x["weekly"].game_id
    )
    ids &= set(raw[raw.desc.fillna("").str.contains("END GAME", case=False)].game_id)
    s["final"] = s.game_id.isin(ids)
    a = raw[raw.game_id.isin(ids) & raw.play_deleted.ne(1)].copy()
    p = (
        a[
            a.play_type.isin(["run", "pass", "qb_kneel", "qb_spike"])
            & (a.two_point_attempt != 1)
            & a.posteam.notna()
        ]
        .rename(columns={"posteam": "team"})
        .copy()
    )
    if p.empty:
        raise ValueError("No complete games with play and player data yet.")
    tm = make_team(p, s, x)
    pl = make_players(p, a, x, tm)
    dep = prep_depth(x["depth"], s)
    inj = x["injuries"]
    if inj.empty:
        inj = pd.DataFrame(columns=["team", "week", "gsis_id", "report_status", "full_name"])
    dist = p[p.play_type.isin(["run", "pass"]) & ((p.complete_pass == 1) | (p.rush_attempt == 1))][
        ["game_id", "week", "yardline_100", "ydstogo", "complete_pass", "yards_gained"]
    ].dropna()
    if len(tm) != 2 * len(ids) or len(pl) < len(ids) * 10:
        raise ValueError("Incomplete games in feed. Keeping previous snapshot.")
    roster = x["roster"]
    roster = (
        roster[["gsis_id", "team", "week", "status", "full_name", "position"]].dropna(subset=["gsis_id"])
        if not roster.empty
        else pd.DataFrame(columns=["gsis_id", "team", "week", "status", "full_name", "position"])
    )
    return dict(
        schedule=s,
        roster=roster,
        team=tm.reset_index(drop=True),
        players=pl,
        q1_players=quarter_players(p, a, pl),
        depth=dep,
        injuries=inj,
        pool=dist,
    )


def refresh(y, local=None):
    x, status = fetch(y, local)
    tables = process(x)
    root = ROOT / "data" / str(y)
    root.mkdir(exist_ok=True, parents=True)
    name = "snapshot_" + uuid.uuid4().hex[:10]
    folder = root / name
    folder.mkdir()
    for k, d in tables.items():
        d.to_parquet(folder / (k + ".parquet"), index=False, compression="zstd")
    info = dict(
        season=y,
        updated=utcnow().isoformat(timespec="seconds"),
        feeds=status,
        completed=int(tables["schedule"].final.sum()),
    )
    (folder / "meta.json").write_text(json.dumps(info, indent=2))
    tmp = root / (name + ".tmp")
    tmp.write_text(name)
    os.replace(tmp, root / "current")
    for old in sorted(root.glob("snapshot_*"), key=lambda f: f.stat().st_mtime, reverse=True)[3:]:
        if old.is_dir() and old.name != (root / "current").read_text():
            shutil.rmtree(old, ignore_errors=True)
    return info


def folder_for(y):
    base = ROOT / "data" / str(y)
    if (base / "current").exists():
        return base / (base / "current").read_text().strip()


def load(folder):
    folder = Path(folder)
    d = {f.stem: pd.read_parquet(f) for f in folder.glob("*.parquet")}
    d["meta"] = json.loads((folder / "meta.json").read_text())
    return d


if __name__ == "__main__":
    import sys

    print(
        refresh(
            int(sys.argv[1]) if len(sys.argv) > 1 else 2026, sys.argv[2] if len(sys.argv) > 2 else None
        )
    )

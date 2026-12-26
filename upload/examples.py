"""Rebuild two example runs using the local current snapshot and its availability rules."""

import hashlib

from engine import prepare, simulate, first_quarter
from features import prior_roles, role_logs, week_view
from feeds import ROOT, folder_for, load
from markets import projections
from review import results_table, store_run


def save_examples(year=2026, week=16, teams=("BUF", "LA")):
    folder = folder_for(year)
    d = load(folder)
    roles = prior_roles(d)
    logs = role_logs(d, roles)
    v = week_view(d, roles, logs, week)
    out = ROOT / "reports" / str(year) / "examples"
    out.mkdir(parents=True, exist_ok=True)
    for g in v.games[v.games.away_team.isin(teams)].itertuples():
        plan = prepare(v, g)
        plan["meta"].update(
            updated=d["meta"]["updated"],
            season=year,
            source_id=folder.name + hashlib.sha256(b"").hexdigest()[:9],
        )
        s = simulate(plan)
        store_run(s)
        results_table(s).to_csv(out / (g.game_id + "_teams.csv"), index=False)
        projections(s).round(5).to_csv(out / (g.game_id + "_players.csv"), index=False)
        projections(first_quarter(s)).round(5).to_csv(out/(g.game_id+"_1Q_players.csv"), index=False)
        print(g.game_id, s["meta"]["teams"], s["meta"]["n"])


if __name__ == "__main__":
    save_examples()

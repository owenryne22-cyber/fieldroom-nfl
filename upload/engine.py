"""A clocked play simulator. Order is away, home. Each row is one shared world."""

import time

import numpy as np
from numba import njit

from features import COUNTS, WEIGHTS, lineup, make_options, parameters

TEAM_STATS = [
    "score",
    "plays",
    "drives",
    "sacks_taken",
    "turnovers",
    "field_goals",
    "defensive_tds",
    "halftime",
    "max_lead",
    "punts",
    "sack_yards",
    "overtime",
]


@njit(cache=True)
def pick(mix, n):
    r = np.random.random()
    for j in range(n):
        r -= mix[j]
        if r <= 0:
            return j
    return n - 1


@njit(cache=True)
def kickpos(offset):
    return max(40, min(96, int(round(69 + offset + np.random.normal() * 5.7))))


@njit(cache=True)
def kernel(n, seed, pr, shares, skill, length, pool, post):
    np.random.seed(seed)
    width = shares.shape[2]
    box = np.zeros((n, 2, width, 16), np.int16)
    teams = np.zeros((n, 2, 12), np.int16)
    q1_box = np.zeros_like(box)
    q1_teams = np.zeros_like(teams)
    for i in range(n):
        t = teams[i]
        b = box[i]
        start = np.random.randint(2)
        first = True
        sampled = False
        tempo = np.random.normal() * 1.25
        mood = np.random.normal() * 0.022
        form = np.random.normal(0.0, 0.032, 2) + mood
        throws = np.random.normal(0.0, 0.044, 2)
        # Persistent opportunity shocks link all touches by a player in one game.
        mix = shares.copy()
        for j in range(2):
            for k in range(length[j]):
                factor = np.exp(0.24 * np.random.normal())
                for h in range(4):
                    mix[j, h, k] *= factor * np.exp(0.10 * np.random.normal())
            for h in range(4):
                mix[j, h] /= mix[j, h].sum()
        for half in range(3):
            ot = half == 2
            if ot:
                if t[0, 0] != t[1, 0]:
                    break
                t[:, 11] = 1
            a = np.random.randint(2) if ot else (start if half == 0 else 1 - start)
            clock = (900 if post else 600) if ot else 1800
            y = kickpos(pr[a, 10])
            poss = 0
            finish = False
            while clock > 0 and not finish:
                d = 1 - a
                poss += 1
                t[a, 2] += 1
                new_possession = True
                down = 1
                need = min(y, 10)
                par = pr[a]
                next_y = 70
                end = False
                while clock > 0 and not end:
                    # Clock is seconds left in the half. A snap starting above 900
                    # belongs to Q1, even if the ensuing runoff crosses the break.
                    # Snapshot once before the next snap, including after punts
                    # and penalties. Keep possession, downs and RNG unchanged.
                    if not sampled and half == 0 and clock <= 900:
                        q1_box[i] = b
                        q1_teams[i] = t
                        if down == 1 and new_possession:
                            q1_teams[i, a, 2] -= 1
                        sampled = True
                    new_possession = False
                    lead = t[a, 0] - t[d, 0]
                    late = half == 1 and clock < 360
                    hurry = clock < 125 and (half == 0 or lead <= 0)
                    must = (late and lead < 0 and (clock < 100 or (lead <= -9 and clock < 220))) or (
                        ot and poss == 2 and lead < 0
                    )
                    fgok = y <= 42 and (not must or lead >= -3)
                    fg = (clock <= 13 and fgok and (half == 0 or lead <= 0)) or (
                        ot and poss >= 2 and lead == 0 and y < 16
                    )
                    go = (
                        must
                        or (need <= 3 and y < 61 and np.random.random() < 0.69)
                        or (y <= 5 and np.random.random() < 0.48)
                    )
                    if fg or (down == 4 and not go):
                        if fgok:
                            prob = (
                                0.994 - 0.002 * max(0, y - 8) - 0.00051 * max(y - 16, 0) ** 2 - par[11]
                            )
                            if np.random.random() < prob:
                                t[a, 0] += 3
                                t[a, 5] += 1
                                next_y = kickpos(pr[d, 10])
                            else:
                                next_y = min(80, 100 - y - 8)
                        else:
                            t[a, 9] += 1
                            net = int(42 + np.random.normal() * 8)
                            next_y = 100 - y + net
                            if next_y >= 100:
                                next_y = 80
                            next_y = max(10, next_y)
                        clock -= 7
                        end = True
                        break
                    # Simplified defensive penalty. No offensive box credit on a no-play.
                    if np.random.random() < 0.025 and y > 1:
                        y -= min(y - 1, 5 if np.random.random() < 0.75 else 13)
                        down = 1
                        need = min(10, y)
                        clock -= 5
                        continue
                    if np.random.random() < 0.035 and y < 96:
                        pen = min(100 - y - 1, 5 if np.random.random() < 0.65 else 10)
                        y += pen
                        need += pen
                        clock -= 4
                        continue
                    kneel = (
                        half == 1
                        and lead > 0
                        and clock < 74
                        and down < 4
                        and not (lead <= 8 and clock > 38)
                    )
                    call = par[0] + throws[a] - 0.021
                    call += (
                        0.17 if down >= 3 and need >= 4 else (0.075 if down == 2 and need >= 8 else 0.0)
                    )
                    if need <= 2:
                        call -= 0.21
                    if y <= 10:
                        call -= 0.055
                    call += max(-0.19, min(0.19, -lead * (0.013 if late else 0.0045)))
                    if hurry:
                        call += 0.19
                    if late and lead > 0:
                        call -= 0.16
                    if must and need > 2:
                        call += 0.18
                    drop = (np.random.random() < max(0.08, min(0.94, call))) and not kneel
                    t[a, 1] += 1
                    rz = y <= 20
                    short = int(need <= 2)
                    caught = False
                    turnover = False
                    incom = False
                    sack = False
                    yards = 0
                    who = 0
                    efficiency = form[a] + 0.23 * par[9] + (0.20 * par[8] if rz else 0.0)
                    if drop:
                        if np.random.random() < min(
                            0.19, max(0.015, par[1] + (0.013 if need >= 9 and down >= 3 else -0.002))
                        ):
                            sack = True
                            yards = -min(100 - y, np.random.randint(2, 12))
                            t[a, 3] += 1
                            t[a, 10] -= yards
                        else:
                            b[a, 0, 1] += 1
                            turnover = np.random.random() < max(
                                0.005, min(0.06, par[2] + (0.007 if must else 0.0))
                            )
                            if turnover:
                                b[a, 0, 4] += 1
                            if np.random.random() < 0.954:
                                who = pick(mix[a, 2 if rz else 0], length[a])
                                b[a, who, 10] += 1
                                p = par[3] / 0.917 + skill[a, who, 0] + efficiency
                                if rz:
                                    p -= 0.062
                                if need > 12:
                                    p -= 0.055
                                if short == 1:
                                    p += 0.024
                                if not turnover and np.random.random() < max(0.25, min(0.93, p)):
                                    caught = True
                                    yards = int(
                                        round(
                                            pool[2 + short, np.random.randint(1000)]
                                            * 1.048
                                            * par[4]
                                            * skill[a, who, 1]
                                            * (1 + efficiency)
                                        )
                                    )
                                    if (
                                        rz
                                        and yards > 0
                                        and np.random.random() < (0.46 if y <= 5 else 0.06)
                                    ):
                                        yards = y
                                    yards = min(y, max(y - 100, yards))
                                    b[a, 0, 0] += yards
                                    b[a, 0, 2] += 1
                                    b[a, who, 8] += yards
                                    b[a, who, 9] += 1
                                    if b[a, who, 9] == 1 or b[a, who, 11] < yards:
                                        b[a, who, 11] = yards
                            incom = not caught
                    else:
                        who = 0 if kneel else pick(mix[a, 3 if rz else 1], length[a])
                        yards = (
                            -1
                            if kneel
                            else int(
                                round(
                                    pool[short, np.random.randint(1000)]
                                    * 1.035
                                    * par[5]
                                    * skill[a, who, 2]
                                    * (1 + efficiency)
                                )
                            )
                        )
                        yards = min(y, max(y - 100, yards))
                        b[a, who, 5] += yards
                        b[a, who, 6] += 1
                    if (
                        not incom
                        and not kneel
                        and yards < y
                        and np.random.random() < par[6] * (3.3 if sack else 1.08)
                    ):
                        turnover = True
                    # Time off the clock includes the snap, dead-ball time and huddle.
                    burn = 37.3 + par[7] + tempo + np.random.normal() * 4
                    if incom or (caught and np.random.random() < 0.14):
                        burn = 10 + np.random.random() * 4
                    if hurry or must:
                        burn = min(burn, 14 + np.random.normal() * 3)
                    if late and lead > 0 and not incom:
                        burn = 40 if clock > 95 or kneel else 18
                    y -= yards
                    if turnover:
                        t[a, 4] += 1
                        next_y = max(8, min(95, 100 - y + int(np.random.normal(0, 9))))
                        if y >= 100:
                            next_y = 10
                        if np.random.random() < 0.082:
                            t[d, 0] += 6
                            if not ot or (poss == 1 and t[d, 0] == t[a, 0]):
                                t[d, 0] += int(np.random.random() < 0.95)
                            t[d, 6] += 1
                            first = False
                            # The team that threw the pick receives the ensuing kickoff.
                            next_y = kickpos(pr[a, 10])
                            if ot:
                                finish = True
                            d = a
                        end = True
                    elif y <= 0:
                        if caught:
                            b[a, 0, 3] += 1
                            b[a, who, 12] += 1
                        else:
                            b[a, who, 7] += 1
                        b[a, who, 14] += 1
                        if first:
                            b[a, who, 15] = 1
                        first = False
                        t[a, 0] += 6
                        if not ot or poss == 1 or t[a, 0] <= t[d, 0]:
                            two = (late and t[a, 0] - t[d, 0] in (-8, -5, -2, 1, 5)) or (
                                ot and poss == 2 and t[a, 0] - t[d, 0] == -2
                            )
                            t[a, 0] += (
                                2 * int(np.random.random() < 0.49)
                                if two
                                else int(np.random.random() < 0.956)
                            )
                        next_y = kickpos(pr[d, 10])
                        end = True
                    elif y >= 100:
                        t[d, 0] += 2
                        next_y = 65
                        end = True
                        if ot:
                            finish = True
                    elif yards >= need:
                        down = 1
                        need = min(10, y)
                    elif down == 4:
                        end = True
                        next_y = 100 - y
                    else:
                        down += 1
                        need -= yards
                    clock -= int(9 if end else max(4, burn))
                    if ot and post and clock <= 0 and not end:
                        clock += 900
                for side in range(2):
                    t[side, 8] = max(t[side, 8], t[side, 0] - t[1 - side, 0])
                if ot and poss >= 2 and t[0, 0] != t[1, 0]:
                    finish = True
                if ot and post and not finish and clock <= 0:
                    clock += 900
                a = d
                y = next_y
            if half == 0:
                t[:, 7] = t[:, 0]
        for side in range(2):
            for j in range(length[side]):
                b[side, j, 13] = b[side, j, 5] + b[side, j, 8]
                q1_box[i, side, j, 13] = q1_box[i, side, j, 5] + q1_box[i, side, j, 8]
    return teams, box, q1_teams, q1_box


def prepare(v, game, options=None, weights=WEIGHTS, wind=0, rain=0, shifts=(0, 0)):
    if options is None:
        options = make_options(v, game)
    names = [game.away_team, game.home_team]
    if len(set(names)) != 2:
        raise ValueError("Select two different teams.")
    w = np.asarray(weights, dtype=float)
    if w.min() < 0 or w.sum() <= 0:
        raise ValueError("Weights must have a positive sum.")
    w = w / w.sum()
    lineups = []
    skills = []
    pr = []
    for side, team in enumerate(names):
        opp = names[1 - side]
        a, skill = lineup(v, options, team, opp, w)
        if a.pos.iloc[0] != "QB":
            raise ValueError("Missing QB.")
        rest = game.home_rest - game.away_rest
        if not np.isfinite(rest):
            rest = 0
        sign = 1 if side else -1
        pr.append(
            parameters(
                v,
                team,
                opp,
                0 if game.location == "Neutral" else sign,
                rest * sign,
                a.iloc[0],
                w,
                wind,
                rain,
                shifts[side],
            )
        )
        lineups.append(a)
        skills.append(skill)
    counts = np.array(list(map(len, lineups)))
    mix = np.zeros((2, 4, max(counts)))
    sk = np.zeros((2, max(counts), 3))
    for i, a in enumerate(lineups):
        mix[i, :, : len(a)] = a[["target_mix", "carry_mix", "rz_target_mix", "rz_carry_mix"]].values.T
        sk[i, : len(a)] = skills[i]
    params = np.array(pr)
    if not np.isfinite(params).all() or not np.isfinite(sk).all() or not np.isfinite(mix).all():
        raise ValueError("Incomplete team or player inputs.")
    meta = dict(
        game=game.game_id,
        week=int(game.week),
        teams=names,
        weights=w.tolist(),
        wind=wind,
        rain=rain,
        shifts=list(shifts),
    )
    return dict(
        meta=meta, lineups=lineups, args=(params, mix, sk, counts, v.pool, game.game_type != "REG")
    )


def simulate(plan, n=5000, seed=26, progress=None):
    if n not in COUNTS:
        raise ValueError("Unsupported simulation count")
    started = time.perf_counter()
    # Allocate once to avoid a second copy of all trials at 100,000 games.
    width = plan["args"][1].shape[2]
    records = {k: np.empty((n, 2, width, 16), dtype=np.int16) for k in ("box", "q1_box")}
    records.update({k: np.empty((n, 2, 12), dtype=np.int16) for k in ("teams", "q1_teams")})
    # Use the same block boundaries in the stability study and normal runs.
    for offset in range(0, n, 5000):
        if progress:
            progress(offset, n, time.perf_counter() - started)
        block = kernel(min(5000, n - offset), (int(seed) + offset) % 2147483647, *plan["args"])
        for key, array in zip(("teams", "box", "q1_teams", "q1_box"), block):
            records[key][offset:offset + len(array)] = array
    elapsed = time.perf_counter() - started
    if progress:
        progress(n, n, elapsed)
    return dict(
        meta=dict(**plan["meta"], n=n, seed=int(seed), elapsed=elapsed),
        lineups=plan["lineups"],
        **records,
    )


def first_quarter(s):
    """A zero-copy read view with the same roster, seeds and sample order."""
    if "q1_box" not in s or "q1_teams" not in s:
        raise ValueError("This saved run predates 1Q tracking. Select Run game for a new simulation.")
    return dict(meta={**s["meta"], "period": "1Q"}, lineups=s["lineups"],
                box=s["q1_box"], teams=s["q1_teams"])

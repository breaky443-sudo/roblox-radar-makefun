"""Undervisited Radar: rank Roblox games most likely to pass 100,000 visits.

Reads one JSON snapshot per case from the input directory (each file
``<id>.in`` holds ``{"games": [...]}``) and writes ``{"ranked": [...]}``
to ``<id>.out`` in the output directory. Only games under 25,000 total
visits are eligible. Python 3.13 standard library only, offline,
deterministic: the same input always produces the same bytes.

How it picks
-----------
1. Hard filters first. Games 90+ days old and games whose biggest day is
   more than 8x their median day never broke out in the practice data, so
   they are dropped outright, as are games with no recent daily traffic.
2. A two-stage forecaster scores every survivor. Stage one is an OLS
   regression that predicts log(R), where R is a game's 30-day visit gain
   as a multiple of its current daily rate (mean of the last 3 days x 30).
   Combined with the visits still needed to reach 100,000, that gives a
   gain z-score. Stage two is a logistic regression that turns the z-score
   plus quality signals (favorites rate, session length, age, spike shape,
   history-shrunk trend, recent-vs-earlier momentum, coverage of the
   remaining gap, absolute daily rate) into a breakout probability. Both
   stages were fitted on the kit's 12 public practice snapshots
   (2,325 eligible games, 68 true breakouts); the constants below are
   that fit.
3. The week itself is classified from the platform: the log-slope of
   total daily visits plus the share of eligible games with a rising
   trend separates quiet weeks (2-4 breakouts), normal weeks (4-8) and
   viral weeks (11-18) from weeks where nothing breaks out. On a
   no-breakout-looking week the answer is the empty list: any pick there
   scores 0.
4. List length is chosen, not guessed. For the week's conservative
   breakout-count distribution (quiet {2,3}, normal {4,5}, viral
   {11..14}) the program takes the length n (0-10) that maximizes the
   expected DCG score E_B[N(n)/D(n,B)], where N(n) is the weight x
   probability sum of the first n picks and D(n,B) is the DCG weight sum
   over max(n, B). Extra picks are only free while the list is shorter
   than the actual breakout count, so this stops the list before
   low-probability picks dilute the score.
"""

import json
import math
import os
import statistics

# --------------------------------------------------------------------------
# Fitted constants (from the practice snapshots; see work/refit_v8.py).
# Stage 1: OLS on log(R), features
#   slope, slope7, fav, sess, age_l, spike, m7r, lastmed, zeros,
#   ndays, accel, upfrac, slope_s  (+ intercept as the last coefficient)
# --------------------------------------------------------------------------
STAGE1_COEF = [
    -0.6322260612901641, 0.344278987416506, 0.05854092891742678,
    0.06670588986560194, -0.1094825993116303, -0.553404012888272,
    -0.28058373398637254, 0.5660745207077846, -0.28031492182746265,
    -0.5543438874344739, -0.5941850634953172, 0.17597122944312235,
    0.9360696675288296, -0.07476593976058148,
]
STAGE1_MEAN = [
    0.016052304678323172, 0.016495152993651698, 0.05176413682371905,
    2.4545761342752845, 3.5727746340272803, 2.1124473476797365,
    0.254975936157368, -0.5496323220260667, 0.1477419354838709,
    2.353294406023037, 0.0031086601060207933, 0.5051266200943644,
    0.01324433470659099,
]
STAGE1_SD = [
    0.08459519671490424, 0.13173875870525767, 0.02773835027770787,
    0.61091618366218, 1.5817431155028097, 2.1500708751947784,
    0.6874921592021491, 1.8635294496474877, 0.28769713814976694,
    0.6219803434936496, 0.08411383179737271, 0.18174758557063742,
    0.06467090798541485,
]

# Stage 2: logistic regression, features
#   z, fav, sess, age_l, spike, slope_s, ndays, accel, m3r, cover, last3_l
STAGE2_W = [
    0.7985138484221994, 0.3473596933843461, 0.32374494822312333,
    -0.11002949148153207, -0.5335817876730291, 0.86494844676539,
    0.06995614062061851, -0.26538185321966334, 0.05754743315156385,
    0.327391980492792, 0.35378966699115266,
]
STAGE2_B = -4.882679464415158
STAGE2_MEAN = [
    -5.785590903483146, 0.05176413682371905, 2.4545761342752845,
    3.5727746340272803, 2.1124473476797365, 0.01324433470659099,
    2.353294406023037, 0.0031086601060207933, 0.5342768963130979,
    -3.3640129388109345, 4.68177183660289,
]
STAGE2_SD = [
    3.3662139870585337, 0.02773835027770787, 0.61091618366218,
    1.5817431155028097, 2.1500708751947784, 0.06467090798541485,
    0.6219803434936496, 0.08411383179737271, 1.1284741614517093,
    1.6219018898674153, 1.58916289108206,
]

# DCG weights: a pick at rank i (0-based) earns 1/log2(i+2) if it breaks out.
DCG = [1.0 / math.log2(i + 2) for i in range(10)]


def clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def trend(series):
    """OLS slope of log(count) against day index, over positive days only.

    Fewer than three positive days carry no usable trend, so they score 0.
    """
    pts = [(i, math.log(v)) for i, v in enumerate(series) if v > 0]
    if len(pts) < 3:
        return 0.0
    mx = sum(p[0] for p in pts) / len(pts)
    my = sum(p[1] for p in pts) / len(pts)
    den = sum((p[0] - mx) ** 2 for p in pts)
    if den == 0:
        return 0.0
    return sum((p[0] - mx) * (p[1] - my) for p in pts) / den


def sigma(slope):
    """Residual spread of the stage-1 fit, by slope band."""
    if slope < 0:
        return 0.50
    if slope < 0.1:
        return 0.73
    if slope < 0.2:
        return 0.79
    return 1.39


def describe(game):
    """Per-game features. Returns None for a game with no daily history."""
    daily = game.get("daily_visits") or []
    if not daily:
        return None
    visits = game.get("visits", 0)
    age = game.get("days_since_release", 1)
    favs = game.get("favorites", 0)
    session = game.get("avg_session_min", 0.1)

    last3 = sum(daily[-3:]) / 3.0
    recent = daily[-7:]
    earlier = daily[-14:-7] if len(daily) >= 14 else daily[:-7]
    mean_recent = sum(recent) / len(recent)
    mean_earlier = sum(earlier) / len(earlier) if earlier else 0.0
    med = statistics.median(daily)
    nz = sum(1 for v in daily if v > 0)

    slope = clamp(trend(daily), -0.15, 0.35)
    slope7 = trend(daily[-7:])
    fav_rate = min(favs / visits if visits else 0.0, 0.12)
    spike_raw = (max(daily) / med) if med else 0.0

    if mean_earlier > 0:
        momentum = math.log(clamp(last3 / mean_earlier, 0.05, 20.0))
    elif last3 > 0:
        momentum = math.log(20.0)
    else:
        momentum = 0.0

    return {
        "id": game.get("id"),
        "visits": visits,
        "age": age,
        "slope": slope,
        "slope7": clamp(slope7, -0.3, 0.5),
        "fav": fav_rate,
        "sess": math.log(min(max(session, 0.1), 30.0)),
        "age_l": math.log(max(age, 1)),
        "spike": min(spike_raw, 8.0),
        "spike_raw": spike_raw,
        "m7r": math.log(clamp(mean_recent / mean_earlier if mean_earlier else 1.0,
                               0.05, 10.0)),
        "lastmed": math.log(clamp(daily[-1] / med if med else 0.0, 0.01, 20.0)),
        "zeros": sum(1 for v in daily if v == 0) / len(daily),
        "last3": last3,
        "ndays": math.log(max(nz, 1)),
        "accel": clamp(slope7 - trend(daily), -0.3, 0.3),
        "upfrac": (sum(1 for a, b in zip(daily, daily[1:]) if b > a and b > 0)
                   / max(sum(1 for a, b in zip(daily, daily[1:])
                             if b > 0), 1)),
        "slope_s": slope * (nz / (nz + 3.0)),
        "m3r": momentum,
        "cover": math.log(max(last3 * 30.0, 1e-9) / max(100000 - visits, 1)),
        "last3_l": math.log(max(last3, 1e-9)),
    }


def gain_z(feat):
    """How many sigma the game's projected 30-day gain clears the 100k bar."""
    x = [feat["slope"], feat["slope7"], feat["fav"], feat["sess"],
         feat["age_l"], feat["spike"], feat["m7r"], feat["lastmed"],
         feat["zeros"], feat["ndays"], feat["accel"], feat["upfrac"],
         feat["slope_s"]]
    pred = STAGE1_COEF[-1]
    for c, v, m, s in zip(STAGE1_COEF[:13], x, STAGE1_MEAN, STAGE1_SD):
        pred += c * (v - m) / s
    need = 100000 - feat["visits"]
    return (pred + math.log(max(feat["last3"] * 30.0, 1e-9))
            - math.log(need)) / sigma(feat["slope"])


def breakout_prob(feat):
    """Stage-2 logistic probability that this game breaks out."""
    x = [gain_z(feat), feat["fav"], feat["sess"], feat["age_l"],
         feat["spike"], feat["slope_s"], feat["ndays"], feat["accel"],
         feat["m3r"], feat["cover"], feat["last3_l"]]
    total = STAGE2_B
    for w, v, m, s in zip(STAGE2_W, x, STAGE2_MEAN, STAGE2_SD):
        total += w * (v - m) / s
    total = max(-30.0, min(30.0, total))
    return 1.0 / (1.0 + math.exp(-total))


def week_reading(games):
    """Platform trend slope and share of eligible games trending up."""
    width = 0
    for g in games:
        width = max(width, len(g.get("daily_visits") or []))
    totals = [0] * width
    for g in games:
        for j, v in enumerate(g.get("daily_visits") or []):
            totals[j] += v
    plat = trend(totals)
    elig = [g for g in games if g.get("visits", 0) < 25000]
    if elig:
        rising = sum(1 for g in elig
                     if trend(g.get("daily_visits") or []) > 0.1)
        frac = rising / len(elig)
    else:
        frac = 0.0
    return plat, frac


def expected_breakouts(plat, frac):
    if plat < 0.010 and frac < 0.14:
        return 0.0
    if plat < 0.030 and frac < 0.16:
        return 2.5
    if frac < 0.25:
        return 5.5
    return 14.0


def count_spread(plat, frac):
    """Conservative breakout-count distribution for the week type."""
    if plat < 0.030 and frac < 0.16:
        return (2, 3)
    if frac < 0.25:
        return (4, 5)
    return (11, 12, 13, 14)


def best_length(scored, spread):
    """List length n (0-10) maximizing the expected DCG score."""
    best_n, best_e, running = 0, 0.0, 0.0
    for n in range(0, 11):
        if n > 0 and n - 1 < len(scored):
            running += DCG[n - 1] * scored[n - 1][0]
        if n > len(scored):
            break
        total = 0.0
        for b in spread:
            denom = sum(DCG[:max(n, min(b, 10))])
            if denom:
                total += running / denom
        expected = total / len(spread)
        if expected > best_e + 1e-12:
            best_e, best_n = expected, n
    return best_n


def rank_snapshot(snap):
    """Ranked game ids for one snapshot (empty list on a no-breakout week)."""
    games = snap.get("games") or []
    plat, frac = week_reading(games)
    if expected_breakouts(plat, frac) == 0.0:
        return []
    scored = []
    for g in games:
        if g.get("visits", 0) >= 25000:
            continue
        feat = describe(g)
        if feat is None or feat["id"] is None:
            continue
        if feat["age"] >= 90 or feat["last3"] <= 0:
            continue
        if feat["spike_raw"] > 8.0:
            continue
        scored.append((breakout_prob(feat), feat["id"]))
    scored.sort(key=lambda item: (-item[0], item[1]))
    n = best_length(scored, count_spread(plat, frac))
    return [gid for _, gid in scored[:n]]


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        return
    for name in names:
        if not name.endswith(".in"):
            continue
        case_id = name[:-3]
        try:
            with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
                snap = json.load(fh)
        except Exception:
            snap = None
        picks = rank_snapshot(snap) if isinstance(snap, dict) else []
        with open(os.path.join(out_dir, case_id + ".out"), "w",
                  encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": picks}))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout game.

Reads every snapshot in MAKEFUN_INPUT_DIR (default /input) -- one JSON object
{"snapshot_date": ..., "games": [...]} per <id>.in -- and writes a ranked
shortlist {"ranked": [...]} to MAKEFUN_OUTPUT_DIR/<id>.out.

Only games under 25,000 total visits are eligible. The model is a two-stage
forecaster fitted on the kit's 12 public practice snapshots:

  stage 1: an OLS regression predicts log(R), where R is the game's 30-day
    visit gain as a multiple of its current daily rate (last3 * 30). From the
    predicted gain and the visits still needed to reach 100,000, a gain
    z-score measures how comfortably the game could break out.
  stage 2: a logistic regression turns that z-score plus quality signals
    (favorites rate, session length, age, spike shape, history-shrunk trend,
    recent-3-day momentum vs the earlier days, rate-vs-need cover, and the
    absolute daily rate) into a breakout probability.

  Week type is read off the platform itself: the log-slope of total daily
  visits across all games plus the share of eligible games with a rising
  trend separates quiet / normal / viral weeks from weeks where nothing
  breaks out. On a no-breakout-looking week the answer is the empty list
  (any pick scores 0 there). Otherwise the pick count is chosen to maximize
  the expected DCG score under the week's breakout-count distribution
  (weighted toward its low end, since extra picks are free only while the
  list is shorter than the actual breakout count): a pick is worth adding
  only while it raises E_B[N(n)/D(n,B)].

Hard filters, each with 0 breakouts behind it in all 12 practice snapshots:
  age >= 90 days (749 eligible games, 0 breakouts) and a one-day spike more
  than 8x the game's median daily visits (219 games, 0 breakouts).

Deterministic, offline, Python 3.13 standard library only.
"""

import json
import math
import os
import statistics

# --------------------------------------------------------------------------
# Fitted weights (OLS + logistic, fitted on the 12 public practice snapshots)
# --------------------------------------------------------------------------

# Stage 1 features, in order.
FE1 = ["slope", "slope7", "fav", "sess", "age_l", "spike", "m7r",
       "lastmed", "zeros", "ndays", "accel", "upfrac", "slope_s"]
C1 = [-0.6322, 0.3443, 0.0585, 0.0667, -0.1095, -0.5534, -0.2806,
      0.5661, -0.2803, -0.5543, -0.5942, 0.1760, 0.9361]
B1 = -0.0748
MU1 = [0.0161, 0.0165, 0.0518, 2.4546, 3.5728, 2.1124, 0.2550,
       -0.5496, 0.1477, 2.3533, 0.0031, 0.5051, 0.0132]
SD1 = [0.0846, 0.1317, 0.0277, 0.6109, 1.5817, 2.1501, 0.6875,
       1.8635, 0.2877, 0.6220, 0.0841, 0.1817, 0.0647]

# Stage 2 features: [gain z-score, fav, sess, age_l, spike, slope_s, ndays,
# accel, m3r, cover, last3_l]
W2 = [0.798514, 0.347360, 0.323745, -0.110029, -0.533582, 0.864948,
      0.069956, -0.265382, 0.057547, 0.327392, 0.353790]
B2 = -4.882679
MU2 = [-5.785591, 0.051764, 2.454576, 3.572775, 2.112447, 0.013244,
       2.353294, 0.003109, 0.534277, -3.364013, 4.681772]
SD2 = [3.366214, 0.027738, 0.610916, 1.581743, 2.150071, 0.064671,
       0.621980, 0.084114, 1.128474, 1.621902, 1.589163]


def logslope(days):
    """Slope of log(daily visits) against day index (zero days skipped)."""
    xs, ys = [], []
    for i, v in enumerate(days):
        if v > 0:
            xs.append(i)
            ys.append(math.log(v))
    if len(xs) < 3:
        return 0.0
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    den = sum((x - mx) ** 2 for x in xs)
    if not den:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def game_features(g):
    """Feature dict for one game, or None when it has no daily history."""
    d = g.get("daily_visits") or []
    if not d:
        return None
    visits = g.get("visits", 0)
    last3 = sum(d[-3:]) / 3.0
    last7 = d[-7:]
    prior7 = d[-14:-7] if len(d) >= 14 else d[:-7]
    m7 = sum(last7) / len(last7)
    m7p = sum(prior7) / len(prior7) if prior7 else 0.0
    med = statistics.median(d)
    nz = sum(1 for v in d if v > 0)
    slope = clamp(logslope(d), -0.15, 0.35)
    up_pairs = sum(1 for a, b in zip(d, d[1:]) if b > a and b > 0)
    up_denom = sum(1 for a, b in zip(d, d[1:]) if b > 0)
    early = d[:-3]
    m_early = sum(early) / len(early) if early else 0.0
    if m_early > 0:
        m3r = math.log(clamp(last3 / m_early, 0.05, 20.0))
    elif last3 > 0:
        m3r = math.log(20.0)  # no earlier history at all: all signal is recent
    else:
        m3r = 0.0
    return {
        "id": g.get("id"),
        "visits": visits,
        "age": g.get("days_since_release", 1),
        "slope": slope,
        "slope7": clamp(logslope(d[-7:]), -0.3, 0.5),
        "fav": min((g.get("favorites", 0) / visits) if visits else 0.0, 0.12),
        "sess": math.log(min(max(g.get("avg_session_min", 0.1), 0.1), 30.0)),
        "age_l": math.log(max(g.get("days_since_release", 1), 1)),
        "spike": min((max(d) / med) if med else 0.0, 8.0),
        "spike_raw": (max(d) / med) if med else 0.0,
        "m7r": math.log(clamp((m7 / m7p) if m7p else 1.0, 0.05, 10.0)),
        "lastmed": math.log(clamp((d[-1] / med) if med else 0.0, 0.01, 20.0)),
        "zeros": sum(1 for v in d if v == 0) / len(d),
        "ndays": math.log(max(nz, 1)),
        "accel": clamp(logslope(d[-7:]) - logslope(d), -0.3, 0.3),
        "upfrac": up_pairs / up_denom if up_denom else 0.0,
        "slope_s": slope * (nz / (nz + 3.0)),
        "last3": last3,
        "m3r": m3r,
        "cover": math.log(max(last3 * 30.0, 1e-9)
                         / max(100000 - visits, 1)),
        "last3_l": math.log(max(last3, 1e-9)),
    }


def gain_zscore(f):
    """How many residual sigmas the predicted 30-day gain clears the need by."""
    x = [f[k] for k in FE1]
    pred_log_r = sum(c * (v - m) / s
                     for c, v, m, s in zip(C1, x, MU1, SD1)) + B1
    # Residual spread grows for very steep trends: use the fitted band.
    if f["slope"] < 0:
        sig = 0.50
    elif f["slope"] < 0.1:
        sig = 0.73
    elif f["slope"] < 0.2:
        sig = 0.79
    else:
        sig = 1.39
    need = 100000 - f["visits"]
    return (pred_log_r + math.log(max(f["last3"] * 30.0, 1e-9))
            - math.log(need)) / sig


def breakout_prob(f):
    """Stage-2 logistic probability that this game breaks out."""
    x = [gain_zscore(f), f["fav"], f["sess"], f["age_l"],
         f["spike"], f["slope_s"], f["ndays"], f["accel"],
         f["m3r"], f["cover"], f["last3_l"]]
    z = sum(w * (v - m) / s for w, v, m, s in zip(W2, x, MU2, SD2)) + B2
    z = clamp(z, -30.0, 30.0)
    return 1.0 / (1.0 + math.exp(-z))


def week_stats(games):
    """Platform log-slope and share of eligible games with a rising trend."""
    n = max(len(g.get("daily_visits") or []) for g in games) if games else 0
    tot = [0] * n
    for g in games:
        for j, v in enumerate(g.get("daily_visits") or []):
            tot[j] += v
    plat = logslope(tot)
    elig = [g for g in games if g.get("visits", 0) < 25000]
    frac = (sum(1 for g in elig if logslope(g.get("daily_visits") or []) > 0.1)
            / len(elig)) if elig else 0.0
    return plat, frac


def expected_breakouts(plat, frac):
    """Rough expected breakout count for this week's strength."""
    if plat < 0.010 and frac < 0.14:
        return 0.0          # looks like a week where nothing breaks out
    if plat < 0.030 and frac < 0.16:
        return 2.5          # quiet week: 2-4 breakouts
    if frac < 0.25:
        return 5.5          # normal week: 4-8 breakouts
    return 14.0             # viral week: 11-18 breakouts


def b_dist(plat, frac):
    """Conservative breakout-count distribution for this week's strength.

    Practice weeks sit at the low end of each range (quiet 2-3, normal 4-7,
    viral 14-16), and extra picks are free only while the list is shorter
    than the actual breakout count, so the expectation weights B toward its
    low end. For viral weeks every value is >= 10, so all 10 picks are free
    and the exact range does not matter.
    """
    if plat < 0.030 and frac < 0.16:
        return (2, 3)           # quiet week: 2-4 breakouts
    if frac < 0.25:
        return (4, 5)           # normal week: 4-8 breakouts
    return tuple(range(11, 15))  # viral week: 11-18 breakouts


def rank_snapshot(snap):
    """Return the ranked shortlist (at most 10 ids) for one snapshot."""
    games = snap.get("games") or []
    plat, frac = week_stats(games)
    exp_b = expected_breakouts(plat, frac)
    if exp_b == 0.0:
        return []
    cands = []
    for g in games:
        if g.get("visits", 0) >= 25000:
            continue
        f = game_features(g)
        if f is None:
            continue
        if f["age"] >= 90:
            continue
        if f["spike_raw"] > 8.0:
            continue
        if f["last3"] <= 0:
            continue
        cands.append((breakout_prob(f), f["id"]))
    cands.sort(key=lambda t: (-t[0], t[1]))
    # DCG weights 1/log2(i+1), i = 1..10.
    w = [1.0 / math.log2(i + 2) for i in range(10)]
    # Choose the pick count n that maximizes the expected score
    # E_B[N(n)/D(n,B)] over the week's breakout-count distribution, where
    # N(n) is the expected DCG numerator (weights x probabilities) and
    # D(n,B) the denominator for that B. Adding a low-probability pick past
    # the likely breakout count only dilutes the score.
    bd = b_dist(plat, frac)
    best_n, best_e, num = 0, 0.0, 0.0
    for n in range(0, 11):
        if n > 0:
            num += w[n - 1] * cands[n - 1][0] if n - 1 < len(cands) else 0.0
        if n > len(cands):
            break
        e = 0.0
        for b in bd:
            den = sum(w[:max(n, min(b, 10))])
            e += num / den if den else 0.0
        e /= len(bd)
        if e > best_e + 1e-12:
            best_e, best_n = e, n
    return [gid for _, gid in cands[:best_n]]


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
        case = name[:-3]
        try:
            with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
                snap = json.load(fh)
            picks = rank_snapshot(snap)
        except Exception:
            picks = []
        with open(os.path.join(out_dir, case + ".out"), "w",
                  encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": picks}) + "\n")


if __name__ == "__main__":
    main()

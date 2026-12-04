[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/breaky443-sudo/roblox-radar-makefun/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/breaky443-sudo/roblox-radar-makefun/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

# Undervisited Radar

A program that reads a snapshot of Roblox game records and ranks the games
under 25,000 total visits most likely to pass 100,000 visits within the next
30 days — the sustained growers, not the one-day spikes.

Entry for make.fun competition `u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4`:
https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4

## How it works

`main.py` (Python 3.13 standard library only, offline, deterministic) reads
every `<id>.in` snapshot from `/input` (or `$MAKEFUN_INPUT_DIR`) and writes
`{"ranked": [...]}` to `/output/<id>.out` (or `$MAKEFUN_OUTPUT_DIR`).

Two-stage forecaster, fitted on the kit's 12 public practice snapshots:

1. **Growth projection.** An OLS regression predicts log(R), where R is a
   game's 30-day visit gain as a multiple of its current daily rate
   (mean of the last 3 days × 30). Combined with the visits still needed to
   reach 100,000, this gives a gain z-score. Features: log-linear trend
   slope over 14 days and over the last 7, favorites rate, session length,
   age, spike shape, week-over-week ratio, recent level vs median, zero-day
   share, history length, acceleration, day-over-day consistency, and a
   history-length-shrunk slope.
2. **Breakout probability.** A logistic regression turns the z-score plus
   quality signals (favorites rate, session length, age, spike,
   history-shrunk trend, recent-vs-earlier momentum, coverage of the
   remaining gap to 100,000, absolute daily rate) into a probability.

**Week type** is read off the platform itself: the log-slope of total daily
visits plus the share of eligible games with a rising trend separates quiet
(2–4 breakouts), normal (4–8) and viral (11–18) weeks from weeks where
nothing breaks out. On a no-breakout-looking week the answer is the empty
list — any pick there scores 0. Otherwise the list length is chosen to
maximize the expected score over a conservative distribution of the week's
breakout count (quiet {2,3}, normal {4,5}, viral {11–14}): extra picks are
free only while the list is shorter than the actual breakout count, so
weighting the count toward its low end stops the list before
low-probability picks dilute the score.

**Hard filters** (0 breakouts behind each in all 12 practice snapshots):
games 90+ days old (749 eligible games, 0 breakouts) and games whose biggest
day is more than 8× their median daily visits (219 games, 0 breakouts).

## Local results (kit checker, bar 0.4)

Dev total **92/100**: the brief example scores 1.0, 11 of 12 practice
snapshots pass (p02 0.704, p03 0.765, p04 0.509, p05 0.442, p06 0.567,
p07 0.592, p08 0.936, p09 0.581). The one miss is a quiet week whose one
predictable breakout sat at rank 5 and whose other breakout was flat in
the snapshot and only rose afterwards. All three no-breakout practice
weeks are answered with the empty list (score 1.0 each).
Leave-one-case-out validation of the same model: mean score 0.681,
11/12 passed. Two runs over the whole set are byte-identical; the full
13-case run takes ~0.16 s.

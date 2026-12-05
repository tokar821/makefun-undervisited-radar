# makefun-undervisited-radar

[![make.fun bounty](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/tokar821/makefun-undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/tokar821/makefun-undervisited-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Entry for the [make.fun](https://make.fun) bounty [Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4).

`main.py` (Python 3.13, standard library only) reads each snapshot `/input/<id>.in` (or `input/`)
and writes `/output/<id>.out` as `{"ranked": [...]}`: up to 10 eligible games (under 25,000 visits)
most likely to pass 100,000 visits in the next 30 days.

How it works:

1. **Week type** - the median log-change (last 7 days vs. first 7) of established games tells whether the
   platform is shrinking, flat or surging. A clearly shrinking platform -> empty list.
2. **Per-game probability** - a logistic model (weights fitted offline on the 12 practice weeks) over robust
   growth features: Theil-Sen and least-squares log slopes, the same slopes on a spike-cleaned series (one-day
   spikes replaced by their neighbours' median), recent level vs. the daily rate needed to reach 100k,
   spike/peak decay, launch age, favorites ratio and session length, and their interaction with the week drift.
   The feature set and the L2 strength were chosen by leave-one-week-out cross-validation on the 12 practice weeks:
   lambda 1 on the raw features gives a held-out mean NDCG of 0.714 (11 of 12 weeks over the 0.4 bar), against
   0.586 (10 of 12) for the earlier lambda 20. One malformed game is skipped on its own rather than emptying a week.
3. **List length** - picks the k that maximises the expected normalised DCG under those probabilities.

License: MIT.

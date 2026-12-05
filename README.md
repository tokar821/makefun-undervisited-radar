# Undervisited Radar bot

Entry for the make.fun bounty *Undervisited Radar: Rank the Next Roblox Breakout*.
`main.py` (Python 3.13, standard library only) reads each `/input/<id>.in` snapshot and writes
`/output/<id>.out` as `{"ranked": [...]}`: up to 10 games under 25,000 visits, likeliest first,
to pass 100,000 visits within 30 days.

How it works:

- **Week gate.** The platform drift is the median spike-robust (Theil-Sen) log slope of the established
  games (25,000+ visits) over the 14 days. Weeks where nothing breaks out drift down hardest
  (about -0.31 on the practice weeks, against -0.15 or above for quiet weeks), so a drift below -0.22 gives an empty list.
- **Per-game score.** Logistic regression over 11 features: a 30-day projection of the current run rate
  (median of the last 3 days) grown at the game's Theil-Sen slope, against the visits it still needs;
  the slope; the run rate; favorites ratio; session length; a one-day-spike measure; a just-launched flag;
  a released-before-the-window flag (steady growers with a history break out far more often than fresh launches);
  and the week drift, alone and times the slope.
- **List length.** The expected number of breakouts, `round(sum p)`, clamped to 1..10.

The weights were fitted on the kit's 9 practice weeks with breakouts at L2 strength 1, chosen by
leave-one-week-out cross-validation: held-out mean score 0.61 on those weeks, and 0.82 of the 0.2/0.4/0.6 bars
passed (the previous model without the released-before-the-window flag: 0.51 and 0.70).

Run locally: `python main.py <input_dir> <output_dir>` (defaults `/input`, `/output`).

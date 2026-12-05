"""Undervisited Radar: rank the eligible games likeliest to pass 100,000 visits within 30 days.

Reads every /input/<id>.in snapshot and writes /output/<id>.out as {"ranked": [...]}.
Pure standard library; weights are fitted offline on the practice weeks and kept inline.
"""
import json
import math
import os
import sys

ELIGIBLE_MAX = 25000
TARGET = 100000
HORIZON = 30

# Logistic weights over FEATURES, fitted on the 9 practice weeks with breakouts at L2 strength 1
# (leave-one-week-out CV: held-out mean score 0.61 on those weeks, 0.82 of the 0.2/0.4/0.6 bars passed).
FEATURES = ["bias", "proj", "slope", "level", "fav", "sess", "spike", "young", "drift", "drift_slope", "old"]
WEIGHTS = [-8.2839, 0.9717, -0.2980, 0.4518, 1.0001, 1.0474, -1.1156, 0.4341, 1.5544, 0.6764, 0.9803]

# Week-drift gates: below NOTHING_DRIFT nothing is expected to break out.
NOTHING_DRIFT = -0.22


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def active_days(d):
    """Daily counts from the first non-zero day on (the game's own history inside the window)."""
    for i, v in enumerate(d):
        if v > 0:
            return d[i:]
    return []


def robust_slope(d):
    """Theil-Sen slope of log daily visits: the median of all pairwise slopes, so a single spike barely moves it."""
    y = [math.log(v + 1.0) for v in d]
    n = len(y)
    if n < 2:
        return 0.0
    return median([(y[j] - y[i]) / (j - i) for i in range(n) for j in range(i + 1, n)])


def week_drift(games):
    """Median 14-day log growth of established games: the platform-wide drift that marks the kind of week."""
    slopes = []
    for g in games:
        try:
            if g["visits"] >= ELIGIBLE_MAX and g["days_since_release"] >= 14:
                slopes.append(robust_slope(g["daily_visits"]))
        except (KeyError, TypeError, ValueError):
            continue
    return 13.0 * median(slopes) if slopes else 0.0


def features(g, drift):
    d = [max(0, int(v)) for v in g["daily_visits"]]
    a = active_days(d)
    visits = int(g["visits"])
    need = max(1.0, TARGET - visits)
    slope = robust_slope(a) if len(a) >= 3 else 0.0
    # level: median of the last three days, so a spike on the last day does not count as the run rate
    tail = a[-3:] if a else [0]
    level = median(tail)
    s = max(-0.1, min(0.2, slope))
    if abs(s) < 1e-9:
        proj = level * HORIZON
    else:
        proj = level * math.exp(s) * (math.exp(s * HORIZON) - 1.0) / (math.exp(s) - 1.0)
    base = median(a) if a else 0.0
    spike = math.log((max(a) + 1.0) / (base + 1.0)) if a else 0.0
    fav = g["favorites"] / max(1.0, visits)
    return [
        1.0,
        math.log((proj + 1.0) / need),
        slope * 10.0,
        math.log(level + 1.0),
        min(fav, 0.3) * 10.0,
        math.log(float(g["avg_session_min"]) + 1.0),
        spike,
        1.0 if len(a) <= 5 else 0.0,
        drift,
        drift * slope * 10.0,
        # released before the 14-day window: steady growers with a history break out far more often than fresh launches
        1.0 if int(g["days_since_release"]) > 14 else 0.0,
    ]


def score(x, w=None):
    w = WEIGHTS if w is None else w
    z = sum(a * b for a, b in zip(x, w))
    z = max(-30.0, min(30.0, z))
    return 1.0 / (1.0 + math.exp(-z))


def rank(snapshot):
    games = snapshot.get("games", [])
    drift = week_drift(games)
    if drift < NOTHING_DRIFT:
        return []
    scored = []
    for g in games:
        try:
            if not isinstance(g["id"], str) or int(g["visits"]) >= ELIGIBLE_MAX:
                continue
            scored.append((score(features(g, drift)), g["id"]))
        except (KeyError, TypeError, ValueError, ZeroDivisionError):
            continue
    scored.sort(key=lambda t: (-t[0], t[1]))
    k = pick_count([p for p, _ in scored], drift)
    return [gid for _, gid in scored[:k]]


def pick_count(probs, drift):
    """List length: the expected number of breakouts, rounded, kept within 1..10."""
    if not probs:
        return 0
    return max(1, min(10, int(round(sum(probs)))))


def main():
    in_dir = sys.argv[1] if len(sys.argv) > 1 else "/input"
    out_dir = sys.argv[2] if len(sys.argv) > 2 else "/output"
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        try:
            with open(os.path.join(in_dir, name), encoding="utf-8-sig") as f:
                ranked = rank(json.load(f))
        except Exception:
            ranked = []
        with open(os.path.join(out_dir, name[:-3] + ".out"), "w", encoding="utf-8") as f:
            json.dump({"ranked": ranked}, f)
            f.write("\n")


if __name__ == "__main__":
    main()

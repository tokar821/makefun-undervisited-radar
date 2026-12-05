import json, math, os, statistics as st

# Logistic weights over feats() (raw, unscaled), fitted offline on the 12 practice weeks with an L2 penalty of 1 on all
# but the intercept: leave-one-week-out CV put lambda 1 at mean NDCG 0.714 (11/12 weeks over the 0.4 bar) vs 0.586 at 20.
W = [-13, -0.097738, 0.011781, 0.98065, 0.49833, -0.47926, 0.35818, 0.9538, -0.11144, 0.13268, 0.67716, -0.42392,
     2.7524, 0.23195, 0.89593, 0.36104, 0.31813, -0.85117, -0.89111, 0.251, 1.7106, 0.65873, 0.74863, 0.19728, -1.0429,
     -0.27897, 0.96388, 0.43171, 1.7324, -1.4647, 0.22902]
EMPTY_DRIFT = -0.115


def tsl(y):  # Theil-Sen slope
    m = len(y)
    if m < 3:
        return 0.0
    return st.median([(y[j] - y[i]) / (j - i) for i in range(m) for j in range(i + 1, m)])


def ols(y):
    m = len(y)
    if m < 2:
        return 0.0
    mx, my = (m - 1) / 2, sum(y) / m
    return sum((i - mx) * (v - my) for i, v in enumerate(y)) / sum((i - mx) ** 2 for i in range(m))


def clean(d):  # replace one-day spikes by the median of their neighbours
    n, out = len(d), list(d)
    for i in range(n):
        nb = [d[j] for j in range(max(0, i - 3), min(n, i + 4)) if j != i]
        m = st.median(nb)
        if d[i] > 2.2 * m + 20:
            out[i] = m
    return out


def drift(games):  # median 7-day log change of established games: the week's platform drift
    r = []
    for g in games:
        try:  # a malformed game is skipped, not allowed to sink the whole week
            if g["visits"] >= 25000 and g["days_since_release"] >= 60:
                a, b = sum(g["daily_visits"][:7]), sum(g["daily_visits"][7:])
                if a > 0 and b > 0:
                    r.append(math.log(b / a))
        except (KeyError, TypeError, ValueError):
            continue
    return st.median(r) if r else 0.0


def feats(x, w):
    d = x["daily_visits"]
    n = max(1, min(len(d), x["days_since_release"]))
    dd = d[len(d) - n:]
    ys = [math.log(v + 10) for v in dd]
    cs = [math.log(v + 10) for v in clean(dd)] if n >= 5 else ys
    lev = st.median(ys[-3:])
    r14, c14 = tsl(ys), tsl(cs)
    L = 1.0 if n <= 3 else 0.0
    Y = 1.0 if 3 < n < 14 else 0.0
    M = 1 - L
    fr = x["favorites"] / max(1, x["visits"])
    ses = math.log(x["avg_session_min"] + 1)
    spike = max(ys) - lev
    since = (n - 1 - max(range(n), key=lambda i: ys[i])) / max(1, n - 1)
    resid = st.pstdev([ys[i] - ys[i - 1] for i in range(1, n)]) if n >= 3 else 0.0
    return [1, lev, math.log((100000 - x["visits"]) / 30), r14 * M, tsl(ys[-7:]) * M, spike, fr, ses, L, L * fr,
            L * ses, L * lev, w, w * r14 * M, w * L,
            lev - st.median(ys), (tsl(ys[-4:]) if n >= 4 else 0.0) * M, since * M, Y, Y * r14,
            max(0, r14) * ses, max(0, r14) * fr * 10,
            ols(ys) * M, ols(ys[-7:]) * M, resid, math.log(x["visits"] + 10),
            c14 * M, tsl(cs[-7:]) * M, sum(cs[-3:]) / len(cs[-3:]), max(ys) - max(cs), w * c14 * M]


def solve(snap):
    games = snap["games"]
    w = drift(games)
    if w < EMPTY_DRIFT:  # platform clearly shrinking: a week where nothing breaks out
        return []
    sc = []
    for x in games:
        try:  # one malformed game drops out alone instead of emptying the whole week's answer
            if not x["visits"] < 25000:
                continue
            s = sum(a * b for a, b in zip(W, feats(x, w)))
            sc.append((1 / (1 + math.exp(-max(-30.0, min(30.0, s)))), str(x["id"])))
        except (KeyError, TypeError, ValueError, ZeroDivisionError):
            continue
    if not sc:
        return []
    sc.sort(key=lambda t: (-t[0], t[1]))
    p = [a for a, _ in sc]
    if len(games) < 20:  # tiny brief-style example: plain probability cut
        return [i for a, i in sc if a >= 0.5][:10] or [i for _, i in sc[:1]]
    # list length maximising expected normalised DCG, the breakout count taken as the summed probability
    nb = round(sum(p))
    best, bk = -1.0, 1
    for k in range(1, min(10, len(p)) + 1):
        m = max(k, min(10, nb))
        e = sum(p[i] / math.log2(i + 2) for i in range(k)) / sum(1 / math.log2(i + 2) for i in range(m))
        if e > best:
            best, bk = e, k
    return [i for _, i in sc[:bk]]


def main():
    src = "/input" if os.path.isdir("/input") else "input"
    dst = "/output" if os.path.isdir("/output") or src == "/input" else "output"
    os.makedirs(dst, exist_ok=True)
    for f in sorted(os.listdir(src)):
        if not f.endswith(".in"):
            continue
        with open(os.path.join(src, f), encoding="utf-8-sig") as fh:
            snap = json.loads(fh.read())
        try:
            ranked = solve(snap)
        except Exception:
            ranked = []
        with open(os.path.join(dst, f[:-3] + ".out"), "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": ranked}) + "\n")


if __name__ == "__main__":
    main()

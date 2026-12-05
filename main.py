import json, math, os, statistics as st

# Logistic weights over feats(), fitted offline (L2, lambda 20) on the 12 practice weeks.
W = [-1.2299, 0.33591, -1.2945, 4.959, 0.88961, -0.27276, 7.6955, 0.55814, -0.12799, 7.9212, 0.13509, -0.013019,
     2.3956, 9.3275, 6.4522, -0.16583, 0.31613, -0.35528, -0.19656, -3.6845, 1.1765, 3.168, 1.4999, -0.40779,
     -1.3499, 0.16347, 4.6984, 0.26612, 0.42286, -0.42638, 6.9816]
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
    r = [math.log(sum(g["daily_visits"][7:]) / sum(g["daily_visits"][:7]))
         for g in games if g["visits"] >= 25000 and g["days_since_release"] >= 60 and sum(g["daily_visits"][:7]) > 0
         and sum(g["daily_visits"][7:]) > 0]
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
        if x["visits"] < 25000:
            s = sum(a * b for a, b in zip(W, feats(x, w)))
            sc.append((1 / (1 + math.exp(-max(-30.0, min(30.0, s)))), x["id"]))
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

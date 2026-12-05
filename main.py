import json, math, os, statistics as st

W = [-7.5024, 0.39815, -0.38831, 6.7669, 0.27788, -0.39397, 6.8191, 0.50456, -0.2018, 8.3236, 0.13725, 0.0058291, 2.0925, 19.448, 6.8647, 0.1628, 1.4816, 3.7224, -0.5795, 0.17581, -0.076167, 1.1199, -0.14815, -3.0781, -2.7452, -0.046496, -0.40502]
EMPTY_DRIFT = -0.115
EXTRA = 0


def tsl(y):
    m = len(y)
    if m < 3:
        return 0.0
    return st.median([(y[j] - y[i]) / (j - i) for i in range(m) for j in range(i + 1, m)])


def drift(games):
    r = [math.log(sum(g["daily_visits"][7:]) / sum(g["daily_visits"][:7]))
         for g in games if g["visits"] >= 25000 and g["days_since_release"] >= 60 and sum(g["daily_visits"][:7]) > 0
         and sum(g["daily_visits"][7:]) > 0]
    return st.median(r) if r else 0.0


def feats(x, w):
    d = x["daily_visits"]
    n = max(1, min(len(d), x["days_since_release"]))
    dd = d[len(d) - n:]
    ys = [math.log(v + 10) for v in dd]
    lev = st.median(ys[-3:])
    r14 = tsl(ys)
    r7 = tsl(ys[-7:])
    need = math.log((100000 - x["visits"]) / 30) - lev
    fr = x["favorites"] / max(1, x["visits"])
    ses = math.log(x["avg_session_min"] + 1)
    spike = max(ys) - lev
    lau = 1.0 if n <= 3 else 0.0
    med = st.median(ys)
    r4 = tsl(ys[-4:]) if n >= 4 else 0.0
    pk = max(range(n), key=lambda i: ys[i])
    since = (n - 1 - pk) / max(1, n - 1)
    up = sum(1 for i in range(1, n) if dd[i] >= dd[i - 1]) / max(1, n - 1)
    young = 1.0 if 3 < n < 14 else 0.0
    return [1, lev, need, r14 * (1 - lau), r7 * (1 - lau), spike, fr, ses, lau, lau * fr, lau * ses, lau * lev, w,
            w * r14, w * lau, min(n, 14) / 14, max(0, r14) * ses, max(0, r14) * fr * 10,
            lev - med, r4 * (1 - lau), since * (1 - lau), up * (1 - lau), young, young * r14, young * fr,
            young * ses, spike * since]


def solve(snap):
    games = snap["games"]
    w = drift(games)
    if w < EMPTY_DRIFT:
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
    nb = round(sum(p))
    best, bk = -1.0, 1
    for k in range(1, min(10, len(p)) + 1):
        m = max(k, min(10, nb))
        e = sum(p[i] / math.log2(i + 2) for i in range(k)) / sum(1 / math.log2(i + 2) for i in range(m))
        if e > best:
            best, bk = e, k
    bk = min(10, bk + EXTRA)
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

import math
import re
from collections import Counter

data = [
    ("win money now", "spam"),
    ("claim your free prize", "spam"),
    ("free offer limited time", "spam"),
    ("win a free gift", "spam"),
    ("meeting scheduled today", "ham"),
    ("lets discuss the project", "ham"),
    ("are you coming today", "ham"),
    ("project meeting tomorrow", "ham"),
]


def tok(s):
    return re.findall(r"\w+", s.lower())


def fit(data):
    if not data:
        raise ValueError("need training data")
    n = Counter()
    w = {}
    v = set()
    for s, c in data:
        t = tok(s)
        n[c] += 1
        w.setdefault(c, Counter()).update(t)
        v.update(t)
    return {"n": n, "w": w, "v": v, "t": {c: sum(k.values()) for c, k in w.items()}}


def predict(m, s):
    if not isinstance(s, str):
        raise ValueError("text must be a string")
    t = [a for a in tok(s) if a in m["v"]]
    total = sum(m["n"].values())
    sc = {}
    for c in m["n"]:
        sc[c] = math.log(m["n"][c] / total)
        for a in t:
            sc[c] += math.log((m["w"][c][a] + 1) / (m["t"][c] + len(m["v"])))
    top = max(sc.values())
    e = {c: math.exp(v - top) for c, v in sc.items()}
    z = sum(e.values())
    p = {c: v / z for c, v in e.items()}
    return max(p, key=p.get), p


def main():
    m = fit(data)
    for s in ["free money", "project meeting", "zzzz qqqq", ""]:
        c, p = predict(m, s)
        print(f"{s!r:18} -> {c} {({k: round(v, 4) for k, v in p.items()})}")


if __name__ == "__main__":
    main()

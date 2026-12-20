import numpy as np


def gini(y):
    if len(y) == 0:
        return 0.0
    p = np.bincount(y) / len(y)
    return 1 - np.sum(p * p)


def split(x, y):
    best = (None, None, -1.0)
    g0 = gini(y)
    for f in range(x.shape[1]):
        v = np.unique(x[:, f])
        for t in (v[:-1] + v[1:]) / 2:
            lm = x[:, f] <= t
            g = g0 - (lm.sum() * gini(y[lm]) + (~lm).sum() * gini(y[~lm])) / len(y)
            if g > best[2]:
                best = (f, t, g)
    return best


def build(x, y, d, md, ms):
    if d >= md or len(y) < ms or len(np.unique(y)) == 1:
        return {"v": int(np.bincount(y).argmax())}
    f, t, g = split(x, y)
    if f is None:
        return {"v": int(np.bincount(y).argmax())}
    lm = x[:, f] <= t
    return {
        "f": f,
        "t": float(t),
        "l": build(x[lm], y[lm], d + 1, md, ms),
        "r": build(x[~lm], y[~lm], d + 1, md, ms),
    }


def fit(x, y, md=5, ms=2):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=int)
    if x.ndim != 2 or len(x) != len(y) or len(x) == 0:
        raise ValueError("x must be 2d and match y")
    if y.min() < 0:
        raise ValueError("labels must be non-negative integers")
    if md < 1 or ms < 2:
        raise ValueError("md must be at least 1 and ms at least 2")
    return build(x, y, 0, md, ms)


def predict_one(n, p):
    while "v" not in n:
        n = n["l"] if p[n["f"]] <= n["t"] else n["r"]
    return n["v"]


def predict(n, x):
    return np.array([predict_one(n, p) for p in np.asarray(x, dtype=float)])


def count(n):
    if "v" in n:
        return 1, 1
    a, b = count(n["l"])
    c, d = count(n["r"])
    return 1 + a + c, b + d


def blobs(seed=42):
    r = np.random.default_rng(seed)
    c = [[-2, -2], [2, 2], [-2, 2]]
    x = np.vstack([r.normal(m, 0.8, (60, 2)) for m in c])
    return x, np.repeat([0, 1, 2], 60)


def main():
    x, y = blobs()
    t = fit(x, y)
    nodes, leaves = count(t)
    print("nodes =", nodes, "leaves =", leaves)
    print("accuracy =", np.mean(predict(t, x) == y))
    print("class at [2, 2] =", predict_one(t, [2, 2]))


if __name__ == "__main__":
    main()

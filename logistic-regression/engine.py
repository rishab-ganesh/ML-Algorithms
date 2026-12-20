import numpy as np


def sig(z):
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))


def check(x, y):
    if x.ndim != 2 or y.ndim != 1 or len(x) != len(y) or len(x) == 0:
        raise ValueError("x must be 2d and y 1d with equal length")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("values must be finite")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("labels must be 0 or 1")
    if len(np.unique(y)) < 2:
        raise ValueError("both classes are required")


def loss(y, p):
    p = np.clip(p, 1e-15, 1 - 1e-15)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))


def fit(x, y, lr=0.1, ep=1000):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    check(x, y)
    if lr <= 0 or ep < 1:
        raise ValueError("lr must be positive and ep at least 1")
    mu = x.mean(axis=0)
    sd = x.std(axis=0)
    sd[sd == 0] = 1
    z = (x - mu) / sd
    n, d = z.shape
    w = np.zeros(d)
    b = 0.0
    hist = []
    for _ in range(int(ep)):
        p = sig(z @ w + b)
        hist.append(float(loss(y, p)))
        w -= lr * z.T @ (p - y) / n
        b -= lr * np.mean(p - y)
    w = w / sd
    b = b - np.sum(w * mu)
    return w, float(b), hist


def proba(w, b, x):
    return sig(np.asarray(x, dtype=float) @ w + b)


def predict(w, b, x):
    return (proba(w, b, x) >= 0.5).astype(int)


def main():
    x = [[1, 1], [2, 1], [2, 2], [3, 2], [6, 5], [7, 5], [7, 7], [8, 6]]
    y = [0, 0, 0, 0, 1, 1, 1, 1]
    w, b, hist = fit(x, y)
    print("w =", np.round(w, 4), "b =", round(b, 4))
    print(f"loss {hist[0]:.4f} -> {hist[-1]:.4f}")
    print("accuracy =", np.mean(predict(w, b, x) == y))
    print("p([5, 4]) =", round(float(proba(w, b, [5, 4])), 4))


if __name__ == "__main__":
    main()

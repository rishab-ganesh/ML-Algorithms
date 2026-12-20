import numpy as np


def fit(x, y, lr=0.001, c=1.0, ep=1000):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y)
    if x.ndim != 2 or len(x) != len(y) or len(x) == 0:
        raise ValueError("x must be 2d and match y")
    if not np.isfinite(x).all():
        raise ValueError("values must be finite")
    if not np.isin(y, [0, 1]).all() or len(np.unique(y)) < 2:
        raise ValueError("labels must be 0 or 1 with both classes present")
    if lr <= 0 or c <= 0 or ep < 1:
        raise ValueError("lr and c must be positive and ep at least 1")
    t = np.where(y == 0, -1.0, 1.0)
    w = np.zeros(x.shape[1])
    b = 0.0
    for _ in range(int(ep)):
        v = t * (x @ w + b) < 1
        w -= lr * (w - c * (t[v] @ x[v]))
        b -= lr * (-c * t[v].sum())
    return w, float(b)


def predict(w, b, x):
    return (np.asarray(x, dtype=float) @ w + b >= 0).astype(int)


def main():
    r = np.random.default_rng(0)
    x = np.vstack([r.normal([-1, 0.5], 0.3, (15, 2)), r.normal([1, -0.5], 0.3, (15, 2))])
    y = np.repeat([0, 1], 15)
    w, b = fit(x, y)
    m = np.where(y == 0, -1, 1) * (x @ w + b)
    print("w =", np.round(w, 4), "b =", round(b, 4))
    print("accuracy =", np.mean(predict(w, b, x) == y))
    print("smallest margin =", round(float(m.min()), 4))


if __name__ == "__main__":
    main()

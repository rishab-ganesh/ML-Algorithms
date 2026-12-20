from collections import Counter

data = [
    (1.2, 1.5, "a"),
    (2.0, 2.4, "a"),
    (3.0, 1.2, "a"),
    (2.5, 3.2, "a"),
    (7.0, 7.5, "b"),
    (8.2, 6.8, "b"),
    (6.5, 8.5, "b"),
    (8.5, 8.4, "b"),
    (5.5, 3.0, "b"),
    (6.2, 2.0, "b"),
]


def dist(p, q, m):
    dx = abs(p[0] - q[0])
    dy = abs(p[1] - q[1])
    if m == "manhattan":
        return dx + dy
    return (dx * dx + dy * dy) ** 0.5


def predict(data, q, k, m="euclidean"):
    if m not in ("euclidean", "manhattan"):
        raise ValueError("metric must be euclidean or manhattan")
    if not 1 <= k <= len(data):
        raise ValueError("k must be between 1 and the number of points")
    nb = sorted(((dist(p, q, m), p[2], p) for p in data), key=lambda r: r[0])[:k]
    v = Counter(r[1] for r in nb)
    top = max(v.values())
    for d, c, p in nb:
        if v[c] == top:
            return c, dict(v), [r[2] for r in nb]


def main():
    q = (5.0, 5.0)
    for m in ("euclidean", "manhattan"):
        for k in (1, 3, 5):
            c, v, nb = predict(data, q, k, m)
            print(f"{m:9} k={k} -> {c} {v}")


if __name__ == "__main__":
    main()

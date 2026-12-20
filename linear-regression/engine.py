def check(x, y):
    if len(x) != len(y) or len(x) < 2:
        raise ValueError("need at least two matching points")
    if any(v != v or abs(v) == float("inf") for v in list(x) + list(y)):
        raise ValueError("values must be finite")


def fit(x, y):
    check(x, y)
    n = len(x)
    mx = sum(x) / n
    my = sum(y) / n
    sxx = sum((a - mx) ** 2 for a in x)
    if sxx == 0:
        raise ValueError("x values must not all be equal")
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    m = sxy / sxx
    return m, my - m * mx


def predict(m, c, x):
    return [c + m * a for a in x]


def r2(y, p):
    my = sum(y) / len(y)
    sst = sum((a - my) ** 2 for a in y)
    sse = sum((a - b) ** 2 for a, b in zip(y, p))
    return 1.0 if sst == 0 else 1 - sse / sst


def main():
    x = [1, 2, 3, 4, 5]
    y = [2, 4, 5, 4, 6]
    m, c = fit(x, y)
    print(f"y = {c:.4f} + {m:.4f}x")
    print(f"r2 = {r2(y, predict(m, c, x)):.4f}")
    print(f"x = 6 -> {predict(m, c, [6])[0]:.4f}")


if __name__ == "__main__":
    main()

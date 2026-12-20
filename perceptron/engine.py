gates = {
    "or": [([0, 0], 0), ([0, 1], 1), ([1, 0], 1), ([1, 1], 1)],
    "and": [([0, 0], 0), ([0, 1], 0), ([1, 0], 0), ([1, 1], 1)],
    "xor": [([0, 0], 0), ([0, 1], 1), ([1, 0], 1), ([1, 1], 0)],
}


def step(z):
    return 1 if z >= 0 else 0


def out(w, b, x):
    return step(sum(a * c for a, c in zip(w, x)) + b)


def fit(data, lr=0.1, ep=100):
    if not data or ep < 1 or lr <= 0:
        raise ValueError("need data, a positive lr and ep at least 1")
    w = [0.0] * len(data[0][0])
    b = 0.0
    for e in range(1, ep + 1):
        bad = 0
        for x, t in data:
            d = t - out(w, b, x)
            if d:
                w = [a + lr * d * c for a, c in zip(w, x)]
                b += lr * d
                bad += 1
        if bad == 0:
            return w, b, e
    return w, b, ep


def main():
    for name, data in gates.items():
        w, b, e = fit(data)
        ok = all(out(w, b, x) == t for x, t in data)
        print(f"{name}: w = {w}, b = {b:.2f}, epochs = {e}, solved = {ok}")


if __name__ == "__main__":
    main()

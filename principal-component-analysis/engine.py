import numpy as np


def pca(x, n):
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or len(x) < 2:
        raise ValueError("x must be 2d with at least two rows")
    if not np.isfinite(x).all():
        raise ValueError("values must be finite")
    if not 1 <= n <= x.shape[1]:
        raise ValueError("n must be between 1 and the number of features")
    mu = x.mean(axis=0)
    z = x - mu
    cov = z.T @ z / (len(x) - 1)
    val, vec = np.linalg.eigh(cov)
    i = np.argsort(val)[::-1]
    val = val[i]
    comp = vec[:, i[:n]].T
    comp = comp * np.sign(comp[np.arange(n), np.abs(comp).argmax(axis=1)])[:, None]
    return z @ comp.T, comp, val[:n] / val.sum(), mu


def sample(seed=42):
    r = np.random.default_rng(seed)
    x = r.standard_normal((100, 2))
    x[:, 1] = 0.8 * x[:, 0] + 0.3 * x[:, 1]
    return x


def main():
    x = sample()
    z, comp, ratio, mu = pca(x, 2)
    print("mean =", np.round(mu, 4))
    print("components (rows) =")
    print(np.round(comp, 4))
    print("variance ratio =", np.round(ratio, 4))
    print("first projection =", np.round(z[0], 4))


if __name__ == "__main__":
    main()

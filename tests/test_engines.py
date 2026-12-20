import importlib.util
import pathlib

import numpy as np
import pytest

root = pathlib.Path(__file__).resolve().parent.parent


def load(d):
    s = importlib.util.spec_from_file_location(d.replace("-", "_"), root / d / "engine.py")
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


lin = load("linear-regression")
log = load("logistic-regression")
per = load("perceptron")
nb = load("naive-bayes")
knn = load("k-nearest-neighbours")
dt = load("decision-tree")
svm = load("support-vector-machine")
pc = load("principal-component-analysis")


def test_linear_matches_polyfit():
    r = np.random.default_rng(1)
    x = r.normal(size=30)
    y = 3 * x + 2 + r.normal(scale=0.5, size=30)
    m, c = lin.fit(list(x), list(y))
    a, b = np.polyfit(x, y, 1)
    assert m == pytest.approx(a) and c == pytest.approx(b)
    assert 0 < lin.r2(list(y), lin.predict(m, c, list(x))) <= 1


def test_linear_rejects_bad_input():
    for x, y in [([1], [1]), ([1, 1], [1, 2]), ([1, 2], [1]), ([1, float("nan")], [1, 2])]:
        with pytest.raises(ValueError):
            lin.fit(x, y)


def test_logistic_learns_and_validates():
    x = [[1, 1], [2, 1], [2, 2], [3, 2], [6, 5], [7, 5], [7, 7], [8, 6]]
    y = [0, 0, 0, 0, 1, 1, 1, 1]
    w, b, h = log.fit(x, y)
    assert h[-1] < h[0]
    assert (log.predict(w, b, x) == np.array(y)).all()
    w2, b2, _ = log.fit(np.array(x) * 1000, y)
    assert (log.predict(w2, b2, np.array(x) * 1000) == np.array(y)).all()
    for bad in [[0, 0, 0, 0, 0, 0, 0, 0], [0, 1, 2, 0, 1, 0, 1, 0]]:
        with pytest.raises(ValueError):
            log.fit(x, bad)


def test_perceptron_gates():
    for g in ("or", "and"):
        w, b, e = per.fit(per.gates[g])
        assert all(per.out(w, b, x) == t for x, t in per.gates[g])
    w, b, e = per.fit(per.gates["xor"])
    assert e == 100 and not all(per.out(w, b, x) == t for x, t in per.gates["xor"])


def test_naive_bayes():
    m = nb.fit(nb.data)
    assert nb.predict(m, "free money")[0] == "spam"
    assert nb.predict(m, "project meeting")[0] == "ham"
    p = nb.predict(m, "zzzz qqqq")[1]
    assert p["spam"] == pytest.approx(0.5) and p["ham"] == pytest.approx(0.5)
    assert sum(nb.predict(m, "win free project")[1].values()) == pytest.approx(1)


def test_knn():
    assert knn.predict(knn.data, (1, 1), 3)[0] == "a"
    assert knn.predict(knn.data, (8, 8), 3)[0] == "b"
    assert knn.predict(knn.data, (5.0, 5.0), 2)[0] == knn.predict(knn.data, (5.0, 5.0), 1)[0]
    for k, m in [(0, "euclidean"), (11, "euclidean"), (3, "cosine")]:
        with pytest.raises(ValueError):
            knn.predict(knn.data, (1, 1), k, m)


def test_decision_tree():
    x, y = dt.blobs()
    t = dt.fit(x, y)
    assert (dt.predict(t, x) == y).mean() == 1.0
    assert dt.count(dt.fit(x, y, md=1))[1] == 2
    assert dt.count(dt.fit(x, y, md=1))[0] == 3
    with pytest.raises(ValueError):
        dt.fit(x, y, md=0)


def test_svm():
    r = np.random.default_rng(0)
    x = np.vstack([r.normal([-1, 0.5], 0.3, (15, 2)), r.normal([1, -0.5], 0.3, (15, 2))])
    y = np.repeat([0, 1], 15)
    w, b = svm.fit(x, y)
    assert (svm.predict(w, b, x) == y).all()
    assert (np.where(y == 0, -1, 1) * (x @ w + b)).min() > 0.5
    for bad in [np.zeros(30), np.ones(30)]:
        with pytest.raises(ValueError):
            svm.fit(x, bad)


def test_pca_matches_numpy():
    x = pc.sample()
    z, comp, ratio, mu = pc.pca(x, 2)
    val, vec = np.linalg.eigh(np.cov(x, rowvar=False))
    assert ratio == pytest.approx(val[::-1] / val.sum())
    assert np.abs(comp[0] @ vec[:, -1]) == pytest.approx(1)
    assert comp @ comp.T == pytest.approx(np.eye(2))
    assert ratio.sum() == pytest.approx(1)
    assert z.var(axis=0, ddof=1) == pytest.approx(val[::-1])


def test_pca_validates_n():
    for n in (0, 3, -1):
        with pytest.raises(ValueError):
            pc.pca(pc.sample(), n)

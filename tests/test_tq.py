"""The triangle-quadrangle bound (orcut.tq_bound), screen-then-solve (orcut.screen) and Balanced Forman curvature
(orcut.balanced_forman) of the native backend: the bound contains the exact lazy curvature on every edge, both ends
equal it on complete graphs and hypercubes, screen gives the answer and the exact W1 of full evaluation at several
thresholds, and BF equals its definition."""
from fractions import Fraction

import networkx as nx
import numpy as np
import pytest

import orcut

pytestmark = pytest.mark.skipif(not orcut.native_available(), reason="native backend not built")
GRAPHS = [nx.gnp_random_graph(60, 0.1, seed=s) for s in range(3)] + [
    nx.barabasi_albert_graph(80, 3, seed=1), nx.watts_strogatz_graph(80, 6, 0.2, seed=2),
    nx.random_geometric_graph(80, 0.2, seed=3), nx.karate_club_graph()]


def _exact(g):
    r = orcut.curvature(g, exact_fraction=True)
    return r["w1_num"].astype(object), r["w1_den"].astype(object)


@pytest.mark.parametrize("G", GRAPHS)
def test_bound_contains_curvature(G):
    g = orcut.as_graph(G)
    b = orcut.tq_bound(g)
    num, den = _exact(g)
    L, wu, wl = (b[k].astype(object) for k in ("L", "W_up", "W_lo"))
    assert np.all(wl * den <= num * L) and np.all(num * L <= wu * den)      # 1 - W_up/L <= kappa <= 1 - W_lo/L


@pytest.mark.parametrize("G", [nx.complete_graph(7), nx.convert_node_labels_to_integers(nx.hypercube_graph(4))])
def test_both_ends_exact_on_canonical_graphs(G):
    b = orcut.tq_bound(G)
    num, den = _exact(G)
    L, wu, wl = (b[k].astype(object) for k in ("L", "W_up", "W_lo"))
    assert np.all(wu * den == num * L) and np.all(wl * den == num * L)


@pytest.mark.parametrize("theta", [0, Fraction(1, 3), Fraction(-1, 2), 0.25])
@pytest.mark.parametrize("G", GRAPHS[:4])
def test_screen_matches_full_evaluation(G, theta):
    g = orcut.as_graph(G)
    r = orcut.screen(g, theta)
    num, den = _exact(g)
    t = Fraction(theta)
    assert np.array_equal(r["below"], np.asarray(t.denominator * (den - num) < t.numerator * den, bool))
    und = ~r["decided"]
    assert np.array_equal(r["w1_num"][und].astype(object), num[und]) and np.array_equal(r["w1_den"][und].astype(object), den[und])


@pytest.mark.parametrize("G", GRAPHS)
def test_balanced_forman_definition(G):
    g = orcut.as_graph(G)
    nb = [set(g.indices[g.indptr[v]:g.indptr[v + 1]].tolist()) for v in range(len(g.indptr) - 1)]
    want = []
    for u, v in g.edges.tolist():
        i, j = (u, v) if len(nb[u]) <= len(nb[v]) else (v, u)
        a, b = len(nb[i]), len(nb[j])
        if a <= 1:
            want.append(0.0)
            continue
        t = len(nb[i] & nb[j])
        ui, uj = nb[i] - nb[j] - {j}, nb[j] - nb[i] - {i}
        h = {x: len(nb[x] & uj) for x in ui} | {y: len(nb[y] & ui) for y in uj}        # degrees in the cross-edge graph
        gm, sq = max(h.values(), default=0), sum(1 for c in h.values() if c > 0)
        want.append(2 / a + 2 / b - 2 + (1 / a + 2 / b) * t + (sq / (gm * b) if gm else 0.0))
    assert np.allclose(orcut.balanced_forman(g), want, rtol=0, atol=1e-12)

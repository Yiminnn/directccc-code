import numpy as np, pandas as pd, pytest, scipy.sparse as sp
from sklearn.neighbors import NearestNeighbors
from directccc.spatial import directed_scores

KEY = ['ligand', 'receptor', 'source', 'target']


def toy(seed=0, n=600):
    r = np.random.default_rng(seed); xy = r.uniform(0, 300, (n, 2)); ct = r.choice(['A', 'B'], n)
    C = r.poisson(1.0, (n, 4)).astype(float); C[:, 3] = 0; C[0, 3] = 1.0  # g3 is absent from almost every cell
    return sp.csr_matrix(C), ['g0', 'g1', 'g2', 'g3'], ct, xy, pd.DataFrame(dict(ligand=['g0', 'g0'], receptor=['g1', 'g3']))


def run(d, **kw):
    return directed_scores(*d, min_contact=5, expr_min=0.0, **kw).set_index(KEY)


def test_large_cap_changes_nothing():
    d = toy(); pd.testing.assert_frame_equal(run(d), run(d, max_distance=1e9))


def test_cap_matches_direct_computation():
    C, g, ct, xy, kb = d = toy(); cap = 12.0; o = run(d, max_distance=cap, form='offset').loc[('g0', 'g1', 'A', 'B')]
    X = C.toarray(); lib = X.sum(1); L = np.log1p(X[:, 0] / np.maximum(lib, 1) * 1e4); dist, j = NearestNeighbors(n_neighbors=7).fit(xy).kneighbors(xy)
    ok = (ct[j[:, 1:]] == 'A') & (dist[:, 1:] <= cap); i = np.where((ct == 'B') & ok.any(1))[0]
    x = np.array([L[j[c, 1:][ok[c]]].mean() for c in i]); y = X[i, 1]; mu = lib[i] * y.sum() / lib[i].sum(); xc = x - (mu * x).sum() / mu.sum()
    assert o.n_contact == len(i) < ((ct == 'B') & (ct[j[:, 1:]] == 'A').any(1)).sum()
    assert o.score == pytest.approx((xc * (y - mu)).sum() / np.sqrt((mu * xc ** 2).sum())) and o.score == pytest.approx(o.score_z)


def test_zero_variance_is_not_scored():
    C, g, ct, xy, kb = toy(); C = C.tolil(); C[:, 3] = 0; o = run((C.tocsr(), g, ct, xy, kb)).xs('g3', level='receptor')
    assert len(o) == 2 and o.score.isna().all() and (o.score_z == 0).all()


def test_invalid_cap():
    for bad in (0, -1.0, float('nan')):
        with pytest.raises(ValueError): run(toy(), max_distance=bad)

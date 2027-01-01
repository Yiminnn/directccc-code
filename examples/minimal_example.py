"""Minimal DirectCCC example on synthetic data (runs in seconds, no downloads).

600 cells of three types are scattered at random on a 2-D section. Receptor CXCR4 counts in macrophages are made to rise with the
CXCL12 expression of neighbouring fibroblasts (an injected Fibroblast -> Macrophage CXCL12 -> CXCR4 coupling); every other gene is
independent noise. DirectCCC should rank the injected directed triple first and score the reverse direction lower.

usage: python examples/minimal_example.py
"""
import numpy as np
import pandas as pd
import anndata as ad
from sklearn.neighbors import NearestNeighbors

from directccc.spatial import directed_scores


def make_data(n=600, seed=0, beta=1.5):
    rng = np.random.default_rng(seed)
    types = rng.choice(['Fibroblast', 'Macrophage', 'Tumour'], size=n)
    xy = rng.uniform(0, 300, size=(n, 2))  # µm
    genes = [f'BG{i}' for i in range(30)] + ['CXCL12', 'CXCR4', 'SPP1', 'CD44', 'TGFB1', 'TGFBR1', 'TGFBR2']
    g = {s: i for i, s in enumerate(genes)}
    X = rng.poisson(2.0, size=(n, len(genes))).astype(float)  # background counts
    fib = types == 'Fibroblast'
    X[:, g['CXCL12']] = rng.poisson(np.where(fib, rng.gamma(2.0, 4.0, n), 0.5))  # variable ligand level in fibroblasts
    # injected coupling: receptor rate in macrophages grows with the mean CXCL12 of fibroblast neighbours (k = 6)
    _, idx = NearestNeighbors(n_neighbors=7).fit(xy).kneighbors(xy)
    nb = idx[:, 1:]
    lig = np.log1p(X[:, g['CXCL12']])
    w = fib[nb]
    expo = np.where(w.any(1), (lig[nb] * w).sum(1) / np.maximum(w.sum(1), 1), 0.0)
    rate = 1.0 * np.exp(beta * (expo - expo[w.any(1)].mean()) * (types == 'Macrophage'))
    X[:, g['CXCR4']] = rng.poisson(np.clip(rate, 0, 50))
    a = ad.AnnData(X=X, obs=pd.DataFrame({'cell_type': types}, index=[f'c{i}' for i in range(n)]),
                   var=pd.DataFrame(index=genes))
    a.layers['counts'] = X.copy()
    a.obsm['spatial'] = xy
    return a


# Self-contained example knowledgebase.
KB = pd.DataFrame({'ligand': ['CXCL12', 'SPP1', 'TGFB1'], 'receptor': ['CXCR4', 'CD44', 'TGFBR1_TGFBR2']})


def run(seed=0):
    a = make_data(seed=seed)
    res = directed_scores(a.layers['counts'], list(a.var_names), a.obs['cell_type'].values, a.obsm['spatial'], KB,
                          k=6, min_contact=10, stat='score')
    return res.sort_values('score', ascending=False, ignore_index=True)


if __name__ == '__main__':
    res = run()
    pd.set_option('display.width', 120)
    print(res.head(8).to_string(index=False, float_format=lambda v: f'{v:.3f}'))
    top = res.iloc[0]
    rev = res[(res.ligand == 'CXCL12') & (res.source == 'Macrophage') & (res.target == 'Fibroblast')]
    assert (top.ligand, top.receptor, top.source, top.target) == ('CXCL12', 'CXCR4', 'Fibroblast', 'Macrophage'), top
    assert rev.empty or rev.score.iloc[0] < top.score
    print(f'OK: injected Fibroblast -> Macrophage CXCL12 -> CXCR4 ranked 1/{len(res)} (score = {top.score:.2f}); '
          f'reverse direction score = {rev.score.iloc[0] if len(rev) else float("nan"):.2f}')

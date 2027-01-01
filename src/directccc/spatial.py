"""DirectCCC direction-aware spatial module (training-free).

Output columns: `score` is the default ranking score since v1.2.0 (exposure projected on log library size, model variance; options
`form`, `variance`, `strata`); `score_z` is the v1.0/v1.1 statistic used in the article, unchanged.

For every knowledgebase LR pair (ligand -> receptor, complexes = min over subunits) and every ordered cell-type pair (A -> B), the
contact statistic is the Spearman correlation, over receiver cells of type B with >= 1 type-A cell among their k nearest neighbours,
between receptor expression and the mean ligand expression of those type-A neighbours. Direction comes from the knowledgebase
orientation and the asymmetric sender/receiver roles: (L, R, A, B) and (L, R, B, A) are different statistics.
Optional evidence:
  * downstream: correlation between a receiver target-program score (genes propagated from the receptor on a prior network) and the
    same neighbour-ligand exposure;
  * calibration: empirical one-sided p-values from permuting ligand values among sender-type cells (geometry and receiver data fixed).
All computations are vectorised per ordered cell-type pair (sparse neighbour weights x dense ligand matrix, column ranks)."""
from __future__ import annotations
import numpy as np, pandas as pd, scipy.sparse as sp
from scipy.stats import rankdata
from sklearn.neighbors import NearestNeighbors


def load_kb(path: str, tier: str = 'curated') -> pd.DataFrame:
    kb = pd.read_csv(path)
    return kb[kb.tier == tier] if tier else kb


def _lognorm(X):
    X = X.toarray() if sp.issparse(X) else np.asarray(X, dtype=float)
    return np.log1p(X / np.maximum(X.sum(1, keepdims=True), 1) * 1e4)


def _complex_expr(L, gi, names):
    out, keep = [], []
    for c in names:
        sub = c.split('_')
        if all(s in gi for s in sub):
            out.append(L[:, [gi[s] for s in sub]].min(1)); keep.append(c)
    return (np.column_stack(out) if out else np.zeros((L.shape[0], 0))), keep


def _rank_z(M):
    R = np.apply_along_axis(rankdata, 0, M) if M.shape[0] else M
    R = R - R.mean(0); s = np.sqrt((R ** 2).sum(0)); return R / np.where(s > 0, s, np.inf)


def _score(X, Y, s, h, a_i, b_i, form, variance, chunk):
    """Closed-form score of exposure X[:, a_i] on counts Y[:, b_i]. Null mean mu = s * (counts / library size of the stratum h); the exposure is
    centred within strata and, for 'projected', residualised on log s (weights mu). Equals forms.py in the reference tests (OM, OR, PM, PR)."""
    hc = pd.factorize(h)[0]; H = sp.csr_matrix((np.ones(len(hc)), (np.arange(len(hc)), hc))); ls = np.log(np.maximum(s, 1.0))[:, None]
    M = s[:, None] * ((H.T @ Y) / np.maximum(H.T @ s, 1.0)[:, None])[hc]; out = np.empty(len(a_i))
    for c0 in range(0, len(a_i), chunk):
        q = slice(c0, c0 + chunk); mu = M[:, b_i[q]]; r = Y[:, b_i[q]] - mu; w = np.maximum(H.T @ mu, 1e-300)
        def centre(v): return v - ((H.T @ (mu * v)) / w)[hc]
        x = centre(X[:, a_i[q]])
        if form == 'projected':
            l = centre(np.broadcast_to(ls, x.shape)); Q = (mu * l ** 2).sum(0); x = x - l * np.where(Q > 1e-12, (mu * l * x).sum(0) / np.maximum(Q, 1e-12), 0.0)
        x = np.where(np.abs(x) < 1e-12, 0.0, x); V = ((mu if variance == 'model' else r ** 2) * x ** 2).sum(0)
        out[q] = np.where(V > 1e-12, (x * r).sum(0) / np.sqrt(np.maximum(V, 1e-300)), np.nan)
    return out


def directed_scores(counts, genes, cell_type, xy, kb: pd.DataFrame, k: int = 6, min_contact: int = 20, expr_min: float = 0.1,
                    n_perm: int = 0, programs: dict | None = None, seed: int = 0, stat: str = 'score', chunk: int = 512,
                    form: str = 'projected', variance: str = 'model', strata=None,
                    max_distance: float | None = None) -> pd.DataFrame:
    """counts: cells x genes (raw counts); kb: columns ligand, receptor (complex strings). Returns one row per eligible directed triple.
    form: 'projected' (default; exposure projected on log library size) or 'offset' (as in score_z); variance: 'model' or 'robust';
    strata: optional label per cell (for example a cortical layer); every stratum gets its own intercept, so `score` compares receivers
    only within strata. These three options act on `score`; `score_z` is always the unstratified offset score with model variance.
    max_distance: optional upper limit, in the units of xy, on the distance of a neighbour; farther cells among the k nearest are ignored
    (default None: no limit, as in the article). `score` is NaN when its null variance is zero (no receptor count, or constant exposure,
    among the contact receivers); `score_z` keeps the value 0 of earlier releases in that case."""
    if max_distance is not None and not max_distance > 0: raise ValueError('max_distance must be positive')
    if form not in ('projected', 'offset') or variance not in ('model', 'robust'): raise ValueError(f'unknown form/variance: {form}/{variance}')
    rng = np.random.default_rng(seed); ct = np.asarray(cell_type).astype(str)
    # only densify genes that appear in the KB (or programs): library size from the full (sparse) matrix
    need = sorted({g for c in list(kb.ligand) + list(kb.receptor) for g in c.split('_')} | {g for v in (programs or {}).values() for g in v})
    gpos = {g: i for i, g in enumerate(genes)}; cols = [gpos[g] for g in need if g in gpos]
    lib = np.asarray(counts.sum(1)).ravel(); sub = counts[:, cols]; sub = sub.toarray() if sp.issparse(sub) else np.asarray(sub, dtype=float)
    L = np.log1p(sub / np.maximum(lib[:, None], 1) * 1e4); gi = {genes[c]: j for j, c in enumerate(cols)}
    Craw = sub  # raw counts of the needed genes (receptor counts for the Poisson score statistic)
    types = sorted(set(ct)); n = len(ct)
    if strata is not None and (len(strata) != n or pd.isna(np.asarray(strata, dtype=object)).any()): raise ValueError('strata needs one non-missing label per cell')
    st = np.zeros(n, int) if strata is None else pd.factorize(np.asarray(strata))[0]
    Lm, lig = _complex_expr(L, gi, sorted(set(kb.ligand))); Rm, rec = _complex_expr(L, gi, sorted(set(kb.receptor))); Rc, _ = _complex_expr(Craw, gi, rec)
    li, ri = {c: j for j, c in enumerate(lig)}, {c: j for j, c in enumerate(rec)}
    pairs = [(l, r) for l, r in zip(kb.ligand, kb.receptor) if l in li and r in ri]
    pl = np.array([li[l] for l, _ in pairs]); pr = np.array([ri[r] for _, r in pairs])
    dist, idx = NearestNeighbors(n_neighbors=k + 1).fit(xy).kneighbors(xy); nbr = idx[:, 1:]
    near = np.ones(nbr.shape, bool) if max_distance is None else dist[:, 1:] <= max_distance
    detL = {t: (Lm[ct == t] > 0).mean(0) for t in types}; detR = {t: (Rm[ct == t] > 0).mean(0) for t in types}
    P = None
    if programs:  # receptor -> list of target genes; receiver program score = mean z(lognorm) of available targets
        Z = (L - L.mean(0)) / (L.std(0) + 1e-12)
        P = np.column_stack([Z[:, [gi[g] for g in programs.get(r, []) if g in gi]].mean(1) if any(g in gi for g in programs.get(r, [])) else np.zeros(n) for r in rec])
    out = []
    for a in types:
        Aflag = ct == a; nbA = Aflag[nbr] & near
        for b in types:
            if a == b: continue
            cb = np.where((ct == b) & (nbA.sum(1) > 0))[0]
            if len(cb) < min_contact: continue
            ok = (detL[a][pl] >= expr_min) & (detR[b][pr] >= expr_min)
            if not ok.any(): continue
            w = nbA[cb].astype(float); w /= w.sum(1, keepdims=True)
            Wab = sp.csr_matrix((w[w > 0], (np.repeat(np.arange(len(cb)), (w > 0).sum(1)), nbr[cb][w > 0])), shape=(len(cb), n))
            ul = np.unique(pl[ok]); ur = np.unique(pr[ok])
            Ez = _rank_z(np.asarray(Wab @ Lm[:, ul])); Rz = _rank_z(Rm[np.ix_(cb, ur)])
            lpos = {j: t for t, j in enumerate(ul)}; rpos = {j: t for t, j in enumerate(ur)}
            sel = np.where(ok)[0]; a_i = np.array([lpos[pl[s]] for s in sel]); b_i = np.array([rpos[pr[s]] for s in sel])
            rho = (Ez[:, a_i] * Rz[:, b_i]).sum(0)
            rec_ = dict(rho=rho)
            if stat == 'score':  # Poisson score test of exposure on receptor counts, offset = log library size (intercept-only null)
                Ex = np.asarray(Wab @ Lm[:, ul]); Y = Rc[np.ix_(cb, ur)]; lb = lib[cb].astype(float)
                rate = Y.sum(0) / max(lb.sum(), 1.0); z_ = np.empty(len(sel))
                for c0 in range(0, len(sel), chunk):
                    ai, bi = a_i[c0:c0 + chunk], b_i[c0:c0 + chunk]; X_ = Ex[:, ai]; mu = lb[:, None] * rate[bi][None, :]
                    xb = (mu * X_).sum(0) / np.maximum(mu.sum(0), 1e-12); U = (X_ * (Y[:, bi] - mu)).sum(0); V = (mu * (X_ - xb) ** 2).sum(0)
                    z_[c0:c0 + chunk] = np.where(V > 0, U / np.sqrt(np.maximum(V, 1e-300)), 0.0)
                rec_['score'] = _score(Ex, Y, lb, st[cb], a_i, b_i, form, variance, chunk); rec_['score_z'] = z_
            if P is not None:
                Pz = _rank_z(P[np.ix_(cb, ur)]); rec_['rho_ds'] = (Ez[:, a_i] * Pz[:, b_i]).sum(0)
            if n_perm:
                Aidx = np.where(Aflag)[0]; ge = np.zeros(len(sel))
                for _ in range(n_perm):
                    perm = Lm.copy(); perm[Aidx] = Lm[rng.permutation(Aidx)]
                    Ep = _rank_z(np.asarray(Wab @ perm[:, ul])); ge += (Ep[:, a_i] * Rz[:, b_i]).sum(0) >= rho
                rec_['p_perm'] = (ge + 1) / (n_perm + 1)
            df = pd.DataFrame({'ligand': [pairs[s][0] for s in sel], 'receptor': [pairs[s][1] for s in sel], 'source': a, 'target': b,
                               'n_contact': len(cb), **rec_})
            out.append(df)
    res = pd.concat(out, ignore_index=True) if out else pd.DataFrame()
    if 'rho_ds' in res: res['score_combined'] = (res.rho + res.rho_ds) / np.sqrt(2)
    return res


def receptor_programs(receptors, ppr_matrix, genes, top: int = 50, exclude: set | None = None) -> dict:
    """Target programs from a propagation prior: ppr_matrix[gene, receptor] (columns aligned with `receptors`)."""
    ex = exclude or set(); out = {}
    for j, r in enumerate(receptors):
        order = np.argsort(-ppr_matrix[:, j]); sub = set(r.split('_'))
        out[r] = [genes[i] for i in order if genes[i] not in sub and genes[i] not in ex][:top]
    return out

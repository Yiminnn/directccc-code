"""Closed-form directed scores of the reference implementation. Same contact receivers, exposure, receptor counts and minimum contacts as the frozen directed_scores.
For receiver i in stratum h (one stratum unless given), s_i = library size, null mean mu_i:
  offset null   mu_i = s_i * Y_h / S_h                              (delta fixed at 1; closed form)
  free null     mu_i = s_i^delta * Y_h / sum_h s^delta, delta by ML (one-dimensional Newton; used in part A only)
x~ = mu-weighted residual of the exposure on the stratum intercepts (O) or on stratum intercepts + log s (P, F); U = sum x~ (y - mu)
  model variance  V = sum mu x~^2 ;  robust variance V = sum (y - mu)^2 x~^2 ;  score = U / sqrt(V)
Forms: OM (= frozen z), OR, PM, PR (offset null, exposure projected on log s), FM, FR (free null)."""
import numpy as np, pandas as pd, scipy.sparse as sp
from sklearn.neighbors import NearestNeighbors
FORMS = ['OM', 'OR', 'PM', 'PR']

def _min(M, gi, names): return np.column_stack([M[:, [gi[g] for g in c.split('_')]].min(1) for c in names]) if len(names) else np.zeros((M.shape[0], 0))

def _hsum(H, M): return H.T @ M  # strata x columns

def _free(Y, s, H, hc):  # ML of (alpha_h, delta) per receptor column under y ~ Poisson(exp(alpha_h) s^delta)
    ls = np.log(s); ls = ls - ls.mean(); d = np.ones(Y.shape[1]); Yh = _hsum(H, Y); sy = ls @ Y
    for _ in range(60):
        e = np.exp(ls[:, None] * d); E = _hsum(H, e); mu = e * (Yh / E)[hc]; m1 = _hsum(H, mu * ls[:, None]); g = sy - m1.sum(0)
        Mh = _hsum(H, mu); I = ((mu * ls[:, None] ** 2).sum(0) - (m1 ** 2 / np.maximum(Mh, 1e-300)).sum(0)); st = np.where(I > 1e-12, g / np.maximum(I, 1e-12), 0.0)
        st = np.clip(st, -1, 1); d = np.clip(d + st, -20, 20)
        if np.abs(st).max(initial=0) < 1e-10: break
    e = np.exp(ls[:, None] * d); return e * (Yh / _hsum(H, e))[hc], d

def score_forms(counts, genes, ct, xy, kb, strata=None, k=6, min_contact=10, free=False, chunk=256, by_stratum_for=None):
    """kb: ligand, receptor (complexes 'A_B'). Returns one row per record and ordered heterotypic pair with >= min_contact contact receivers."""
    ct = np.asarray(ct).astype(str); counts = sp.csr_matrix(counts); gp = {g: i for i, g in enumerate(genes)}; kb = kb[['ligand', 'receptor']].drop_duplicates()
    kb = kb[[all(g in gp for g in l.split('_') + r.split('_')) for l, r in zip(kb.ligand, kb.receptor)]]
    need = sorted({g for c in list(kb.ligand) + list(kb.receptor) for g in c.split('_')}); gi = {g: j for j, g in enumerate(need)}
    lib = np.asarray(counts.sum(1)).ravel().astype(float); C = counts[:, [gp[g] for g in need]].toarray().astype(float); Lg = np.log1p(C / np.maximum(lib[:, None], 1) * 1e4)
    lig, rec = sorted(set(kb.ligand)), sorted(set(kb.receptor)); Lm, Rc = _min(Lg, gi, lig), _min(C, gi, rec); li = {c: j for j, c in enumerate(lig)}; ri = {c: j for j, c in enumerate(rec)}
    a_i = np.array([li[c] for c in kb.ligand]); b_i = np.array([ri[c] for c in kb.receptor]); n = len(ct); types = sorted(set(ct))
    strata = np.zeros(n, int) if strata is None else pd.factorize(np.asarray(strata))[0]
    _, idx = NearestNeighbors(n_neighbors=k + 1).fit(xy).kneighbors(xy); nbr = idx[:, 1:]; out, det = [], []
    for a in types:
        nbA = (ct == a)[nbr]
        for b in types:
            if a == b: continue
            cb = np.where((ct == b) & (nbA.sum(1) > 0))[0]
            if len(cb) < min_contact: continue
            w = nbA[cb].astype(float); w /= w.sum(1, keepdims=True)
            Wab = sp.csr_matrix((w[w > 0], (np.repeat(np.arange(len(cb)), (w > 0).sum(1)), nbr[cb][w > 0])), shape=(len(cb), n)); X = np.asarray(Wab @ Lm); Y = Rc[cb]; so = lib[cb]; s = np.maximum(so, 1.0)  # offset as in the frozen code; log s needs s >= 1
            hc = pd.factorize(strata[cb])[0]; H = sp.csr_matrix((np.ones(len(cb)), (np.arange(len(cb)), hc))); S_h = np.maximum(np.asarray(H.T @ so), 1.0)[:, None]; l0 = np.log(s)
            nulls = {'O': so[:, None] * (_hsum(H, Y) / S_h)[hc]}; delta = None
            if free: nulls['F'], delta = _free(Y, s, H, hc)
            D = pd.DataFrame(dict(ligand=kb.ligand.values, receptor=kb.receptor.values, source=a, target=b, n_contact=len(cb), n_strata=H.shape[1]))
            if free: D['delta'] = delta[b_i]
            res = {f + v: np.empty(len(kb)) for f in (('O', 'P', 'F') if free else ('O', 'P')) for v in ('M', 'R')}; res['coef_O'] = np.empty(len(kb))
            if free: res['coef_F'] = np.empty(len(kb))
            for c0 in range(0, len(kb), chunk):
                q = slice(c0, c0 + chunk); x = X[:, a_i[q]]
                for f in (('O', 'P', 'F') if free else ('O', 'P')):
                    mu = nulls['F' if f == 'F' else 'O'][:, b_i[q]]; r = Y[:, b_i[q]] - mu; Mh = np.maximum(_hsum(H, mu), 1e-300); ctr = lambda v: v - (_hsum(H, mu * v) / Mh)[hc]
                    xt = ctr(x)
                    if f != 'O': lt = ctr(np.broadcast_to(l0[:, None], x.shape)); Q = (mu * lt ** 2).sum(0); xt = xt - lt * np.where(Q > 1e-12, (mu * lt * xt).sum(0) / np.maximum(Q, 1e-12), 0.0)
                    xt = np.where(np.abs(xt) < 1e-12, 0.0, xt); U = (xt * r).sum(0); V = (mu * xt ** 2).sum(0); R = (r ** 2 * xt ** 2).sum(0)
                    res[f + 'M'][q] = np.where(V > 1e-12, U / np.sqrt(np.maximum(V, 1e-300)), 0.0); res[f + 'R'][q] = np.where(R > 1e-12, U / np.sqrt(np.maximum(R, 1e-300)), 0.0)
                    if f in 'OF': res['coef_' + f][q] = np.where(V > 1e-12, U / np.maximum(V, 1e-300), 0.0)
            out.append(D.assign(**res))
            if by_stratum_for is not None and (a, b) == tuple(by_stratum_for[2:]):  # axis only: contribution of every stratum
                lab = pd.Series(strata[cb]).groupby(hc).first().values; x = X[:, li[by_stratum_for[0]]]; y = Y[:, ri[by_stratum_for[1]]]
                for h in range(H.shape[1]):
                    m = hc == h; mu = so[m] * y[m].sum() / max(so[m].sum(), 1.0); xt = x[m] - (mu * x[m]).sum() / max(mu.sum(), 1e-300); U = (xt * (y[m] - mu)).sum(); V = (mu * xt ** 2).sum(); R = ((y[m] - mu) ** 2 * xt ** 2).sum()
                    det.append(dict(stratum=int(lab[h]), n=int(m.sum()), receptor_counts=float(y[m].sum()), z_model=U / np.sqrt(V) if V > 1e-12 else 0.0, z_robust=U / np.sqrt(R) if R > 1e-12 else 0.0))
    o = pd.concat(out, ignore_index=True) if out else pd.DataFrame()
    return (o, pd.DataFrame(det)) if by_stratum_for is not None else o

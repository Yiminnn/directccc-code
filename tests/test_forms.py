"""Score options of v1.2.0: score_z is unchanged, every form equals the reference implementation, strata remove a between-stratum association."""
import importlib.util
import pathlib

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from directccc.spatial import directed_scores

ROOT = pathlib.Path(__file__).resolve().parents[1]
KEY = ['ligand', 'receptor', 'source', 'target']


def data(seed=0, n=1500):
    r = np.random.default_rng(seed)
    C = r.poisson(np.exp(r.normal(0, .6, n))[:, None] * r.uniform(.2, 2, 8))
    xy = r.uniform(0, 400, (n, 2))
    return sp.csr_matrix(C.astype(float)), [f'g{i}' for i in range(8)], r.choice(list('ABC'), n), xy


KB = pd.DataFrame(dict(ligand=['g0', 'g1', 'g0_g2'], receptor=['g3', 'g4_g5', 'g6']))


@pytest.mark.parametrize('code,form,variance', [('OM', 'offset', 'model'), ('OR', 'offset', 'robust'), ('PM', 'projected', 'model'), ('PR', 'projected', 'robust')])
@pytest.mark.parametrize('stratified', [False, True])
def test_forms_equal_frozen_implementation(code, form, variance, stratified):
    spec = importlib.util.spec_from_file_location('forms', ROOT / "tests" / "reference_forms.py")
    F = importlib.util.module_from_spec(spec); spec.loader.exec_module(F)
    C, g, ct, xy = data(); h = (xy[:, 0] // 100).astype(int) if stratified else None
    a = directed_scores(C, g, ct, xy, KB, min_contact=10, expr_min=0.0, form=form, variance=variance, strata=h)
    m = a.merge(F.score_forms(C, g, ct, xy, KB, strata=h), on=KEY)
    assert len(m) == len(a) == 18 and np.abs(m.score - m[code]).max() < 1e-8
    if code == 'OM' and not stratified:
        assert np.abs(m.score - m.score_z).max() < 1e-8


def test_default_is_projected_model_and_options_are_checked():
    C, g, ct, xy = data(1); k = dict(min_contact=10, expr_min=0.0)
    d = directed_scores(C, g, ct, xy, KB, **k)
    assert d.score.equals(directed_scores(C, g, ct, xy, KB, form='projected', variance='model', **k).score)
    with pytest.raises(ValueError):
        directed_scores(C, g, ct, xy, KB, form='x', **k)
    with pytest.raises(ValueError):
        directed_scores(C, g, ct, xy, KB, strata=[1, 2], **k)


def test_strata_remove_between_layer_association():
    r = np.random.default_rng(2); n = 4000; xy = r.uniform(0, 800, (n, 2)); h = (xy[:, 0] // 200).astype(int); ct = r.choice(list('AB'), n)
    C = r.poisson(5, (n, 22)).astype(float)
    C[:, 0] = r.poisson(np.array([1, 3, 6, 12])[h]); C[:, 1] = r.poisson(np.array([12, 6, 3, 1])[h])  # opposite gradients, no coupling
    kb = pd.DataFrame(dict(ligand=['g0'], receptor=['g1'])); g = [f'g{i}' for i in range(22)]
    q = dict(min_contact=10, expr_min=0.0)
    s0 = directed_scores(sp.csr_matrix(C), g, ct, xy, kb, **q).score; s1 = directed_scores(sp.csr_matrix(C), g, ct, xy, kb, strata=h, **q).score
    assert (s0 < -20).all() and (s1.abs() < 6).all() and (s1.abs() < s0.abs() / 5).all()

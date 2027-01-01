"""Smoke checks: imports, knowledgebase filtering and the minimal example. Run: pytest -q"""
import importlib.util
import pathlib

import directccc
from directccc.spatial import directed_scores, load_kb

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_import_and_version():
    assert directccc.__version__
    assert callable(directed_scores)


def test_load_kb(tmp_path):
    path = tmp_path / 'pairs.csv'
    path.write_text('ligand,receptor,tier\nL1,R1,curated\nL2,R2,predicted_only\n')
    assert load_kb(path).ligand.tolist() == ['L1']
    assert load_kb(path, tier=None).ligand.tolist() == ['L1', 'L2']


def test_minimal_example_recovers_injected_triple():
    spec = importlib.util.spec_from_file_location('minimal_example', ROOT / 'examples' / 'minimal_example.py')
    ex = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ex)
    res = ex.run()
    top = res.iloc[0]
    assert (top.ligand, top.receptor, top.source, top.target) == ('CXCL12', 'CXCR4', 'Fibroblast', 'Macrophage')
    assert {'ligand', 'receptor', 'source', 'target', 'n_contact', 'rho', 'score_z'} <= set(res.columns)

# Building the ligand–receptor knowledgebase

The analysis used version 1.0.0 with 9,456 curated pairs. Version 1.0.1 also recognizes an ampersand as a complex separator and contains 9,506 curated pairs. Both versions report 9,450 additional predicted-only pairs. The [analysis report](kb_report_v1.0.0.json), [updated report](kb_report.json) and [source counts](source_coverage.csv) describe the archived builds.

## Inputs

Run the commands from the repository root. The example in the main README works independently of these resources.

1. Save the HGNC complete set as `inputs/hgnc_complete_set.txt` with columns `symbol`, `status`, `alias_symbol` and `prev_symbol`.
2. In a separate environment with LIANA installed, run `python knowledgebase/kb_export_liana.py` to export ligand and receptor columns into `inputs/raw/`.
3. Run `Rscript knowledgebase/kb_export_cccbank.R path/to/CCCbank/inst/extdata/LRPriorDatabases` with the CCCbank resource directory.
4. Add the NicheNet human networks as `inputs/raw/nichenet_v1_lr_network.csv` and `inputs/raw/nichenet_v2_lr_network_human_21122021.csv` with columns `from`, `to` and `source`. Keep unrelated CSV files outside this directory.

## Build and load

```bash
python knowledgebase/kb_build.py --version 1.0.0
python knowledgebase/kb_build.py --version 1.0.1
```

```python
from directccc.spatial import load_kb
pairs = load_kb("build/1.0.0/mugcn_ccc_kb_complex.csv", tier="curated")
```

The complex table retains source names and separates curated interactions from predictions. The gene-level table expands complexes into individual subunit pairs. The builder uses approved HGNC symbols, unique previous symbols and unique aliases in that order. The LIANA consensus set serves as a comparator.

Input releases can change. Compare your output with the archived reports before interpreting differences. Obtain the input files from their respective providers and observe the original licenses and citation requirements for HGNC, LIANA/OmniPath, the individual CCCbank resources and NicheNet. These third-party resources are distributed separately from the software.

### Archived complex table checksums

To check a build using the same source snapshots and serialization, compare the SHA-256 digest of each `mugcn_ccc_kb_complex.csv` with the corresponding value below.

| Version | SHA-256 |
|---|---|
| 1.0.0 | `e60fed8209abe87971858a06f054174f90488156b0b4c0dfafeb0789bfc65da8` |
| 1.0.1 | `3628384273fc69fda1430032f6e57d49dde94311007099dc49b9bcf5c812ca60` |

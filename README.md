# DirectCCC

DirectCCC ranks directed ligand–receptor associations in spatial transcriptomics. For each sender and receiver cell type, it tests whether receptor counts in receiver cells vary with the mean ligand expression of nearby senders. The score accounts for library size and can condition on tissue strata. Direction comes from the ligand–receptor annotation and the sender and receiver roles. An association alone does not establish causality.

## Run the example

Use Python 3.10 or later in a fresh environment.

```bash
git clone https://github.com/Yiminnn/directccc-code.git
cd directccc-code
python -m pip install -e '.[test]'
python examples/minimal_example.py
python -m pytest -q
```

The example generates 600 synthetic cells and uses three ligand–receptor pairs. The injected fibroblast-to-macrophage CXCL12–CXCR4 association should rank first. No external dataset or trained model is required.

## Score a tissue section

Supply a cells-by-genes raw count matrix, matching gene symbols, one cell type per cell and spatial coordinates in the same cell order. This example takes an AnnData object and a two-column interaction table. Separate subunits of a complex with underscores.

```python
import anndata as ad
import pandas as pd
from directccc.spatial import directed_scores

a = ad.read_h5ad("section.h5ad")
pairs = pd.DataFrame({"ligand": ["CXCL12", "TGFB1"],
                      "receptor": ["CXCR4", "TGFBR1_TGFBR2"]})
hits = directed_scores(a.layers["counts"], list(a.var_names),
                       a.obs["cell_type"].to_numpy(), a.obsm["spatial"],
                       pairs, k=6, min_contact=20)
if not hits.empty:
    print(hits.nlargest(10, "score"))
```

Each row represents a ligand–receptor pair and an ordered sender–receiver cell-type pair. The default `score` projects ligand exposure on log library size with model-based variance. The original unstratified offset score is `score_z`. The column `rho` reports Spearman correlation. A missing projected score indicates zero effective variance. The optional `max_distance` uses the units of the supplied coordinates.

## Check the simulation results

```bash
python benchmark/summarize.py > summary.csv
```

[Replicate-level metrics](benchmark/replicates.csv) and the [analysis notes](benchmark/README.md) support checks of average precision, direction accuracy and paired comparisons. The [knowledgebase guide](knowledgebase/README.md) describes the two interaction sets and how to build them from source resources.

This release contains the spatial scorer, a synthetic example, tests, knowledgebase construction scripts and simulation metrics. Raw tissue data, third-party interaction databases and the full tissue analysis workflow are outside this release.

## Citation and license

See [CITATION.cff](CITATION.cff) for authorship and [LICENSE](LICENSE) for the MIT software license. Each external resource retains its own terms.

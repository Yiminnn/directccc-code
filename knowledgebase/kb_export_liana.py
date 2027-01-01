import liana as li, pandas as pd
from pathlib import Path
O = Path("inputs/raw")
O.mkdir(parents=True, exist_ok=True)
for r in li.rs.show_resources():
    if r == 'mouseconsensus': continue
    x = li.rs.select_resource(r)[['ligand', 'receptor']]; x.to_csv(f'{O}/liana_{r}.csv', index=False); print(r, len(x))

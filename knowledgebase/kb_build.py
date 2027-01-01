"""DirectCCC knowledgebase: unify LR resources into one directed (ligand -> receptor) table.
Sources: LIANA/OmniPath resources (15, consensus kept only as comparator), CCCbank LR prior databases (13; versions of the same resource are
merged under one source name), NicheNet v1 lr_network (split by its 'source' column: KEGG, Ramilowski, Guide2Pharma/pharmacology,
PPI-predicted), NicheNet v2 lr_network (omnipath, Verschueren).
Harmonisation: every subunit symbol -> HGNC approved symbol (approved > unique previous symbol > unique alias; unmapped dropped and counted).
Complexes: subunits joined by '_' in sorted order (input separators _ + : &; v1.0.1 adds &, which v1.0.0 left unparsed). Records: complex level (ligand, receptor) + gene-level flattened pairs.
Tiers: curated = from >= 1 curated source; predicted_only = only NicheNet PPI-predicted. Direction flag: pair also present as R->L elsewhere."""
import glob, os, re, json, numpy as np, pandas as pd
from pathlib import Path
import argparse

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--version", choices=["1.0.0", "1.0.1"], default="1.0.1")
parser.add_argument("--inputs", type=Path, default=Path("inputs"))
parser.add_argument("--out", type=Path, default=Path("build"))
args = parser.parse_args()
R = args.inputs / "raw"
O = args.out / args.version
O.mkdir(parents=True, exist_ok=True)
separator = r"[_+:&]" if args.version == "1.0.1" else r"[_+:]"
h = pd.read_csv(args.inputs / "hgnc_complete_set.txt", sep='\t', low_memory=False, usecols=['symbol', 'status', 'alias_symbol', 'prev_symbol'])
h = h[h.status == 'Approved']; appr = set(h.symbol)
def multimap(col):
    m = {}
    for s, v in zip(h.symbol, h[col].fillna('')):
        for a in v.split('|'):
            if a: m.setdefault(a, set()).add(s)
    return {k: next(iter(v)) for k, v in m.items() if len(v) == 1}
prev, alias = multimap('prev_symbol'), multimap('alias_symbol'); unmapped = {}
def norm(tok):
    t = tok.strip()
    if t in appr: return t
    if t in prev: return prev[t]
    if t in alias: return alias[t]
    unmapped[t] = unmapped.get(t, 0) + 1; return None
def norm_complex(s):
    parts = [norm(p) for p in re.split(separator, str(s)) if p.strip()]
    return None if not parts or any(p is None for p in parts) else '_'.join(sorted(set(parts)))
SRC_ALIAS = {'cccbank_CellCallDB': 'cellcall', 'cccbank_CellChatDB': 'cellchatdb', 'cccbank_CellPhoneDBLR': 'cellphonedb', 'cccbank_FANTOM5': 'ramilowski2015',
             'cccbank_ICELLNETDB': 'icellnet', 'cccbank_iTALKDB': 'italk', 'cccbank_CytoTalkDB': 'cytotalk', 'cccbank_DominoDB': 'domino', 'cccbank_NATMIDB': 'natmi',
             'cccbank_NicheNetDB': 'nichenet_cccbank', 'cccbank_RNAMagnetDB': 'rnamagnet', 'cccbank_scConnectDB': 'scconnect', 'cccbank_SingleCellSignalRDB': 'singlecellsignalr'}
rows = []
for f in sorted(glob.glob(f'{R}/*.csv')):
    b = os.path.basename(f)[:-4]; x = pd.read_csv(f)
    if b == 'cccbank_NicheNetDB': continue  # = NicheNet v1 lr_network incl. PPI-predicted pairs; v1 is ingested below split by its source column
    if b.startswith('liana_'):
        src = b[6:]; x = x.assign(source=src)
    elif b.startswith('cccbank_'):
        x = x.assign(source=SRC_ALIAS[b])
    elif b == 'nichenet_v1_lr_network':
        x = x.rename(columns={'from': 'ligand', 'to': 'receptor'})
        x['source'] = x.source.map(lambda s: 'kegg' if s.startswith('kegg') else 'ramilowski2015' if s.startswith('ramilowski') else 'guide2pharma' if s == 'pharmacology'
                                   else 'nichenet_ppi_predicted' if s.startswith('ppi') else 'nichenet_v1_' + s)
    elif b.startswith('nichenet_v2'):
        x = x.rename(columns={'from': 'ligand', 'to': 'receptor'}); x['source'] = 'nichenet_v2_' + x.source
    rows.append(x[['ligand', 'receptor', 'source']])
raw = pd.concat(rows, ignore_index=True); n_raw = len(raw)
raw['L'] = raw.ligand.map(norm_complex); raw['Rc'] = raw.receptor.map(norm_complex)
raw = raw.dropna(subset=['L', 'Rc']); raw = raw[raw.L != raw.Rc]
is_cons = raw.source == 'consensus'; cons = raw[is_cons].drop_duplicates(['L', 'Rc']); raw = raw[~is_cons]
PRED = {'nichenet_ppi_predicted'}
kb = raw.groupby(['L', 'Rc']).source.apply(lambda s: ';'.join(sorted(set(s)))).reset_index().rename(columns={'L': 'ligand', 'Rc': 'receptor', 'source': 'sources'})
kb['n_sources'] = kb.sources.str.split(';').map(len)
kb['n_curated_sources'] = kb.sources.str.split(';').map(lambda s: len([x for x in s if x not in PRED]))
kb['tier'] = np.where(kb.n_curated_sources > 0, 'curated', 'predicted_only')
pairs = set(zip(kb.ligand, kb.receptor)); kb['reverse_also_listed'] = [(r, l) in pairs for l, r in zip(kb.ligand, kb.receptor)]
kb['is_complex'] = kb.ligand.str.contains('_') | kb.receptor.str.contains('_'); kb['in_liana_consensus'] = [p in set(zip(cons.L, cons.Rc)) for p in zip(kb.ligand, kb.receptor)]
kb = kb.sort_values(['n_curated_sources', 'ligand', 'receptor'], ascending=[False, True, True]); kb.to_csv(f'{O}/mugcn_ccc_kb_complex.csv', index=False)
flat = kb.assign(lg=kb.ligand.str.split('_'), rg=kb.receptor.str.split('_')).explode('lg').explode('rg')
flat = flat[flat.lg != flat.rg].groupby(['lg', 'rg']).agg(n_curated_sources=('n_curated_sources', 'max'), tier=('tier', 'min'),
                                                         from_complex=('is_complex', 'max')).reset_index().rename(columns={'lg': 'ligand', 'rg': 'receptor'})
flat.to_csv(f'{O}/mugcn_ccc_kb_genelevel.csv', index=False)
srcs = sorted(set(';'.join(kb.sources).split(';'))); cur = kb[kb.tier == 'curated']
rep = dict(raw_records=n_raw, sources=srcs, n_sources=len(srcs), n_curated_source_names=len([s for s in srcs if s not in PRED]),
           complex_level_pairs=len(kb), curated_pairs=len(cur), predicted_only_pairs=int((kb.tier == 'predicted_only').sum()),
           curated_ge2_sources=int((cur.n_curated_sources >= 2).sum()), complexes=int(kb.is_complex.sum()), reverse_also_listed=int(kb.reverse_also_listed.sum()),
           liana_consensus_pairs=len(cons), consensus_in_kb=int(sum(p in pairs for p in zip(cons.L, cons.Rc))),
           curated_not_in_consensus=int((~cur.in_liana_consensus).sum()), genelevel_pairs=len(flat),
           ligand_genes=int(flat.ligand.nunique()), receptor_genes=int(flat.receptor.nunique()), unmapped_symbols=len(unmapped),
           unmapped_top=sorted(unmapped.items(), key=lambda kv: -kv[1])[:25])
per = pd.DataFrame([dict(source=s, pairs=int(kb.sources.str.split(';').map(lambda x: s in x).sum()),
                         unique_to_source=int(kb.sources.eq(s).sum())) for s in srcs]).sort_values('pairs', ascending=False)
per.to_csv(f'{O}/source_coverage.csv', index=False); json.dump(rep, open(f'{O}/kb_report.json', 'w'), indent=1)
print(json.dumps({k: v for k, v in rep.items() if k != 'unmapped_top'}, indent=1)); print(per.to_string(index=False))

#!/usr/bin/env python3
"""
Case-A route-stratified bee-safe cohort builder (blueprint §8.2/§8.4-2, wispa-Pi P2).

Builds RAG reference cohorts from data/RAG/apistox/apistox.csv with the split rules FROZEN
here BEFORE mining (this file IS the recorded provenance), so selection cannot be tuned to
an outcome. It corrects the two §8.2 weaknesses of the raw ApisTox "safe" set: it drops
inorganics/salts/short molecules, and it exposes the EU ternary band (the ApisTox "safe"
label binarises at the weak US-EPA 11 µg/bee cut; 76% of "safe" is only moderately toxic).

Emits, per route (Contact / Oral):
  <route>_safe.smi        SMILES<TAB>InChIKey  — the full safe cohort (RAG-loadable)
  <route>_safe_strict.smi SMILES<TAB>InChIKey  — band-1 only (genuinely >100 µg/bee)
  <route>_safe.meta.tsv   SMILES band insecticide_class ppdb_level  — per-molecule annotation
plus contact_oral_split_provenance.json (frozen params + counts + drop rules + sha256 + Murcko).

NAMING: strictly route-STRATIFIED and SAFETY only. The `insecticide` column is carried as a
CHEMICAL-SPACE class flag (`insecticide_class`) — NEVER as efficacy/activity/potency (Pi ruling 4:
no efficacy claim; that head is design-held Phase-1c).
"""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

# ------------------------------------------------------------------ FROZEN SPLIT (pre-mining)
FROZEN_SEED = 20260905               # deterministic ordering / tie-breaks (no random subsampling)
SAFE_LABEL = '0'                     # ApisTox "safe" (US-EPA 11 µg/bee binary)
ROUTES = ('Contact', 'Oral')        # 'Other' route excluded from the stratified cohorts
# EU ternary band from ppdb_level (among SAFE rows only 0/1 occur):
#   ppdb_level 0 -> band 1  (genuinely non-toxic, >100 µg/bee — the strict EU-safe target)
#   ppdb_level 1 -> band 0  (moderately toxic, 1-100 µg/bee — ApisTox still labels it "safe")
BAND_FROM_PPDB = {'0': 1, '1': 0}
# Organic-only elemental filter (drops metals/metalloids incl. B, Si and all metals).
ORGANIC_ELEMENTS = {'H', 'C', 'N', 'O', 'S', 'P', 'F', 'Cl', 'Br', 'I'}
MIN_CARBONS = 3                      # drop < 3 carbons (legacy inert small molecules)
# DROP RULES (disclosed): (a) multi-component/salt = SMILES contains '.'; (b) inorganic/metal =
# any atom outside ORGANIC_ELEMENTS; (c) short = fewer than MIN_CARBONS carbon atoms.


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for c in iter(lambda: fh.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def _drop_reason(smiles: str):
    """None if the molecule is kept, else the drop-rule label."""
    if '.' in smiles:
        return 'salt_or_mixture'
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return 'parse_failure'
    for atom in mol.GetAtoms():
        if atom.GetSymbol() not in ORGANIC_ELEMENTS:
            return 'inorganic_or_metal'
    if sum(1 for a in mol.GetAtoms() if a.GetSymbol() == 'C') < MIN_CARBONS:
        return 'short_lt_3_carbon'
    return None


def build(csv_path: Path, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(csv_path)))

    kept = defaultdict(list)             # route -> list of (canon_smiles, inchikey, band, insect, ppdb)
    drop_counts = Counter()
    considered = Counter()               # route -> safe rows considered (pre-drop)

    for r in rows:
        if r['label'] != SAFE_LABEL:
            continue
        route = r['toxicity_type']
        if route not in ROUTES:
            drop_counts['route_not_contact_oral'] += 1
            continue
        considered[route] += 1
        reason = _drop_reason(r['SMILES'])
        if reason:
            drop_counts[reason] += 1
            continue
        mol = Chem.MolFromSmiles(r['SMILES'])
        canon = Chem.MolToSmiles(mol)
        try:
            ik = Chem.MolToInchiKey(mol) or ''
        except Exception:
            ik = ''
        band = BAND_FROM_PPDB.get(r['ppdb_level'])
        if band is None:                 # a safe row outside ppdb 0/1 (should not occur)
            drop_counts['unexpected_ppdb_for_safe'] += 1
            continue
        kept[route].append((canon, ik, band, r['insecticide'] == '1', r['ppdb_level']))

    # deterministic order (canonical SMILES sort — reproducible regardless of input order)
    provenance = {
        'frozen': {
            'seed': FROZEN_SEED, 'safe_label': SAFE_LABEL, 'routes': list(ROUTES),
            'band_from_ppdb': BAND_FROM_PPDB, 'organic_elements': sorted(ORGANIC_ELEMENTS),
            'min_carbons': MIN_CARBONS,
            'drop_rules': ['salt_or_mixture(.)', 'inorganic_or_metal(non-organic element)',
                           f'short(<{MIN_CARBONS} C)'],
            'band_semantics': {'1': 'genuinely non-toxic >100 ug/bee (strict EU-safe)',
                               '0': 'moderately toxic 1-100 ug/bee (ApisTox-safe, weak)'},
            'insecticide_flag': 'CHEMICAL-SPACE class flag only — NOT efficacy/activity/potency',
        },
        'source_csv': str(csv_path), 'source_csv_sha256': _sha256(csv_path),
        'total_rows': len(rows), 'drop_counts': dict(drop_counts),
        'routes': {},
    }

    for route in ROUTES:
        recs = sorted(kept[route])       # sort by canonical SMILES (deterministic)
        tag = route.lower()
        smi = out_dir / f'{tag}_safe.smi'
        strict = out_dir / f'{tag}_safe_strict.smi'
        meta = out_dir / f'{tag}_safe.meta.tsv'
        with open(smi, 'w') as fsmi, open(strict, 'w') as fstr, open(meta, 'w') as fmeta:
            fmeta.write('smiles\tinchikey\tband\tinsecticide_class\tppdb_level\n')
            for canon, ik, band, insect, ppdb in recs:
                fsmi.write(f'{canon}\t{ik}\n')
                if band == 1:
                    fstr.write(f'{canon}\t{ik}\n')
                fmeta.write(f'{canon}\t{ik}\t{band}\t{int(insect)}\t{ppdb}\n')
        murcko = set()
        for canon, *_ in recs:
            m = Chem.MolFromSmiles(canon)
            if m is not None:
                s = MurckoScaffold.MurckoScaffoldSmiles(mol=m)
                if s:
                    murcko.add(s)
        bc = Counter(band for _, _, band, _, _ in recs)
        ic = sum(1 for _, _, _, insect, _ in recs if insect)
        provenance['routes'][route] = {
            'n_safe_considered': considered[route], 'n_kept': len(recs),
            'band_1_strict_nontoxic': bc.get(1, 0), 'band_0_moderately_toxic': bc.get(0, 0),
            'insecticide_class_count': ic, 'distinct_murcko': len(murcko),
            'files': {
                'safe_smi': {'path': str(smi), 'sha256': _sha256(smi), 'n': len(recs)},
                'safe_strict_smi': {'path': str(strict), 'sha256': _sha256(strict),
                                    'n': bc.get(1, 0)},
                'meta_tsv': {'path': str(meta), 'sha256': _sha256(meta)},
            },
        }

    prov_path = out_dir / 'contact_oral_split_provenance.json'
    prov_path.write_text(json.dumps(provenance, indent=2))
    provenance['provenance_path'] = str(prov_path)
    return provenance


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--csv', default='data/RAG/apistox/apistox.csv')
    p.add_argument('--out-dir', default='data/RAG/apistox')
    args = p.parse_args()
    prov = build(Path(args.csv), Path(args.out_dir))
    print(json.dumps(prov, indent=2))


if __name__ == '__main__':
    main()

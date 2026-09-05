#!/usr/bin/env python3
"""
Case-A cohort builder — CONTACT-ROUTE / ApisTox-band strict bee-safe DEMONSTRATION set.

Builds the Stage-3 RAG reference for the Case-A safety-homing DEMONSTRATION (no bee-safety /
efficacy claim — Phase-1c held). Split rules are FROZEN here BEFORE mining (this file is the
recorded provenance) so selection cannot be tuned to an outcome.

Per wispa-Pi 2026-09-05 blocker 1:
  * Use the STRICT low-toxicity cohort: CONTACT route, ApisTox "safe", ppdb_level == 0 (the 88)
    — NOT the 365-row mixed contact_safe or a remapped "band 0/1".
  * Split by MURCKO SCAFFOLD GROUP (whole groups, no scaffold leakage) BEFORE use, seeded by
    FROZEN_SEED; persist train + held-out IDs / hashes / counts.
  * The RAG reference = the strict-contact TRAIN split; the held-out split, the oral route and the
    moderate/high ApisTox bands are SEPARATE held-out / contrast diagnostics, not training.
  * Do NOT assert ">100 ug/bee" without the source-mapping citation — embedded in provenance below.

Emits under data/RAG/apistox/ (gitignored data; this SCRIPT is the committed provenance):
  contact_strict_train.smi      SMILES<TAB>InChIKey  — the Case-A RAG reference (strict contact, band0, TRAIN)
  contact_strict_heldout.smi    SMILES<TAB>InChIKey  — held-out scaffold split (contrast/eval)
  contact_strict.meta.tsv       per-molecule: split, scaffold, insecticide_class
  contact_contrast_bands.smi    the moderate/high contact bands (contrast diagnostic, NOT training)
  oral_strict.smi               oral-route strict cohort (separate route, contrast)
  case_a_split_provenance.json  frozen params + citation + train/held-out IDs+hashes+counts + SHAs
"""

import argparse
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

# ------------------------------------------------------------------ FROZEN SPLIT (pre-mining)
FROZEN_SEED = 20260905               # seeds the scaffold-GROUP shuffle for the train/held-out split
HELDOUT_FRACTION = 0.20              # target held-out fraction OF MOLECULES (whole scaffold groups)
SAFE_LABEL = '0'                     # ApisTox "safe" (US-EPA 11 ug/bee binary)
STRICT_PPDB = '0'                    # strict low-toxicity ApisTox band (see citation below)
TRAIN_ROUTE = 'Contact'             # the demonstration trains on the CONTACT route only
ORGANIC_ELEMENTS = {'H', 'C', 'N', 'O', 'S', 'P', 'F', 'Cl', 'Br', 'I'}
MIN_CARBONS = 3
# DROP RULES (disclosed): salt/mixture (SMILES '.'), inorganic/metal (any non-organic element),
# short (< MIN_CARBONS carbons).

# Source-mapping CITATION for the ppdb_level -> bee acute-toxicity band (Pi blocker 1: required
# before any ">100 ug/bee" claim).
BAND_CITATION = {
    'ppdb_level_source': "ApisTox dataset, data/RAG/apistox/apistox.csv, column `ppdb_level`",
    'category_provenance': ("ppdb_level is the honeybee acute-toxicity category compiled by ApisTox "
                            "from PPDB/BPDB (Pesticide / Bio-Pesticide Properties DataBase, "
                            "University of Hertfordshire)."),
    'band_to_ug_bee': {'0': '>100 ug/bee (practically non-toxic)',
                       '1': '1-100 ug/bee (moderately toxic)',
                       '2': '<1 ug/bee (highly toxic)'},
    'caveat': ("The ug/bee thresholds are the PPDB/EU acute-contact classification as documented for "
               "ApisTox; verify the exact ApisTox/PPDB citation (DOI) before any external claim."),
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for c in iter(lambda: fh.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def _drop_reason(smiles: str):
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


def _clean_rows(rows, route, ppdb):
    """Canonicalised, drop-filtered safe rows for (route, ppdb_level). Deterministic order."""
    kept, drops = [], Counter()
    for r in rows:
        if r['label'] != SAFE_LABEL or r['toxicity_type'] != route or r['ppdb_level'] != ppdb:
            continue
        reason = _drop_reason(r['SMILES'])
        if reason:
            drops[reason] += 1
            continue
        mol = Chem.MolFromSmiles(r['SMILES'])
        canon = Chem.MolToSmiles(mol)
        try:
            ik = Chem.MolToInchiKey(mol) or ''
        except Exception:
            ik = ''
        scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol) or ''    # '' => its own group
        kept.append({'smiles': canon, 'inchikey': ik, 'scaffold': scaf,
                     'insecticide_class': r['insecticide'] == '1'})
    kept.sort(key=lambda d: d['smiles'])
    return kept, drops


def _scaffold_split(recs):
    """Assign whole Murcko-scaffold groups to train/held-out, seeded by FROZEN_SEED, targeting
    HELDOUT_FRACTION of MOLECULES. Scaffold-less molecules ('') are each their own group, so they
    never leak across the split."""
    keyed = [(rec['scaffold'] if rec['scaffold'] else f'__none_{i}', rec)
             for i, rec in enumerate(recs)]
    groups = defaultdict(list)
    for key, rec in keyed:
        groups[key].append(rec)
    order = sorted(groups)                                # deterministic base order
    random.Random(FROZEN_SEED).shuffle(order)            # seeded group shuffle
    target_heldout = round(HELDOUT_FRACTION * len(recs))
    heldout_keys, h = set(), 0
    for key in order:
        if h < target_heldout:
            heldout_keys.add(key)
            h += len(groups[key])
    train = sorted((rec for key, rec in keyed if key not in heldout_keys),
                   key=lambda d: d['smiles'])
    heldout = sorted((rec for key, rec in keyed if key in heldout_keys),
                     key=lambda d: d['smiles'])
    return train, heldout


def _write_smi(path: Path, recs):
    with open(path, 'w') as f:
        for r in recs:
            f.write(f"{r['smiles']}\t{r['inchikey']}\n")
    return _sha256(path)


def build(csv_path: Path, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(csv_path)))

    strict_contact, drops = _clean_rows(rows, TRAIN_ROUTE, STRICT_PPDB)
    train, heldout = _scaffold_split(strict_contact)

    # contrast/held-out diagnostics (NOT training): contact moderate/high bands + oral strict
    contact_moderate, _ = _clean_rows(rows, TRAIN_ROUTE, '1')
    oral_strict, _ = _clean_rows(rows, 'Oral', STRICT_PPDB)

    train_smi = out_dir / 'contact_strict_train.smi'
    heldout_smi = out_dir / 'contact_strict_heldout.smi'
    contrast_smi = out_dir / 'contact_contrast_bands.smi'
    oral_smi = out_dir / 'oral_strict.smi'
    meta = out_dir / 'contact_strict.meta.tsv'

    train_sha = _write_smi(train_smi, train)
    heldout_sha = _write_smi(heldout_smi, heldout)
    contrast_sha = _write_smi(contrast_smi, contact_moderate)
    oral_sha = _write_smi(oral_smi, oral_strict)
    with open(meta, 'w') as fm:
        fm.write('smiles\tinchikey\tsplit\tscaffold\tinsecticide_class\n')
        for split, recs in (('train', train), ('heldout', heldout)):
            for r in recs:
                fm.write(f"{r['smiles']}\t{r['inchikey']}\t{split}\t{r['scaffold']}\t"
                         f"{int(r['insecticide_class'])}\n")

    def _ids(recs):
        return [{'smiles': r['smiles'], 'inchikey': r['inchikey']} for r in recs]

    def _n_scaf(recs):
        return len({r['scaffold'] for r in recs if r['scaffold']})

    provenance = {
        'run_label': 'Case-A contact-route / ApisTox-band-0 strict bee-safe DEMONSTRATION '
                     '(no bee-safety/efficacy claim; Phase-1c held)',
        'frozen': {'seed': FROZEN_SEED, 'heldout_fraction': HELDOUT_FRACTION,
                   'safe_label': SAFE_LABEL, 'strict_ppdb_level': STRICT_PPDB,
                   'train_route': TRAIN_ROUTE, 'organic_elements': sorted(ORGANIC_ELEMENTS),
                   'min_carbons': MIN_CARBONS,
                   'drop_rules': ['salt_or_mixture(.)', 'inorganic_or_metal', f'short(<{MIN_CARBONS} C)'],
                   'split': 'whole Murcko-scaffold groups, seeded shuffle (no scaffold leakage)',
                   'insecticide_flag': 'CHEMICAL-SPACE class flag only — NOT efficacy/activity/potency'},
        'band_citation': BAND_CITATION,
        'source_csv': str(csv_path), 'source_csv_sha256': _sha256(csv_path),
        'strict_contact': {
            'n_total': len(strict_contact), 'n_train': len(train), 'n_heldout': len(heldout),
            'distinct_murcko_train': _n_scaf(train), 'distinct_murcko_heldout': _n_scaf(heldout),
            'insecticide_class_train': sum(r['insecticide_class'] for r in train),
            'drop_counts': dict(drops),
            'train_ids': _ids(train), 'heldout_ids': _ids(heldout),
        },
        'contrast_only': {
            'contact_moderate_band1': {'n': len(contact_moderate), 'sha256': contrast_sha},
            'oral_strict_band0': {'n': len(oral_strict), 'sha256': oral_sha},
        },
        'files': {
            'rag_reference_train': {'path': str(train_smi), 'sha256': train_sha, 'n': len(train)},
            'heldout': {'path': str(heldout_smi), 'sha256': heldout_sha, 'n': len(heldout)},
            'meta': {'path': str(meta), 'sha256': _sha256(meta)},
        },
    }
    prov_path = out_dir / 'case_a_split_provenance.json'
    prov_path.write_text(json.dumps(provenance, indent=2))
    provenance['provenance_path'] = str(prov_path)
    provenance['provenance_sha256'] = _sha256(prov_path)
    return provenance


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--csv', default='data/RAG/apistox/apistox.csv')
    p.add_argument('--out-dir', default='data/RAG/apistox')
    args = p.parse_args()
    print(json.dumps(build(Path(args.csv), Path(args.out_dir)), indent=2))


if __name__ == '__main__':
    main()

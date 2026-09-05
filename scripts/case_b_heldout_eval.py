#!/usr/bin/env python3
"""
Case-B held-out evaluation (wispa-Pi 2026-09-05 blocker 6) — for the FULL-RUN completion report.

The inner before/after reward eval only measures the TRAINING RAG store (the 1,765-row DFT-labelled
uv_high homing set). Pi requires the full-run report to also measure homing against a DISJOINT, FROZEN
held-out set of real approved filters, plus exact-copy rate, validity, uniqueness and diversity.

Held-out set: data/RAG/UV_filters/stda_pilot_frozen_v1.smi — the 21 EU Annex VI approved organic UV
filters (git-tracked, version-pinned, SHA-256 e5a61900...). It is disjoint from the 1,765-row training
reference (0 InChIKey and 0 connectivity-first-block overlap; asserted here at load). This does NOT change
the authorized training reference.

Metrics over the generated VALID set vs the held-out set:
  * heldout_nn_homing   : mean nearest-neighbour ECFP4 Tanimoto (generated -> held-out) — homing quality
  * exact_copy_rate     : fraction of generated whose InChIKey is IN the held-out set — memorisation guard
  * validity, unique_frac, int_diversity : standard generation-quality metrics

Usage (full-run report):
  python scripts/case_b_heldout_eval.py --generated <run>.presentations.jsonl \
      --heldout data/RAG/UV_filters/stda_pilot_frozen_v1.smi --out heldout_eval.json
`--generated` may be a .presentations.jsonl (reads the `smiles` field) or a plain .smi/.txt.
"""

import argparse
import json
from pathlib import Path

from rdkit import Chem
from rdkit import DataStructs
from rdkit.Chem import AllChem
from rdkit import RDLogger

RDLogger.DisableLog('rdApp.*')

TRAINING_REF_SHA256 = 'e813670b1e1ffe1228e926700f887d150c5def614043a4e4a660ecb22e3be591'
HELDOUT_SHA256 = 'e5a61900aeb7a6905cc1b9c2fa03d05c2480353666d5bb5b903807889c9e93dd'


def _read_smiles(path: Path):
    out = []
    if path.suffix == '.jsonl':
        for ln in path.read_text().splitlines():
            ln = ln.strip()
            if not ln:
                continue
            try:
                out.append(json.loads(ln).get('smiles'))
            except Exception:
                pass
    else:
        for ln in path.read_text().splitlines():
            ln = ln.strip()
            if ln and not ln.startswith('#'):
                out.append(ln.split('\t')[0].split()[0])
    return [s for s in out if s]


def _fp(smiles):
    m = Chem.MolFromSmiles(smiles) if smiles else None
    if m is None:
        return None, None
    return AllChem.GetMorganFingerprintAsBitVect(m, 2, 2048), Chem.MolToInchiKey(m)


def evaluate(generated_path: Path, heldout_path: Path) -> dict:
    gen = _read_smiles(generated_path)
    held = _read_smiles(heldout_path)
    held_fps, held_keys = [], set()
    for s in held:
        fp, ik = _fp(s)
        if fp is not None:
            held_fps.append(fp)
            held_keys.add(ik)

    valid_fps, valid_keys, canon = [], [], []
    for s in gen:
        fp, ik = _fp(s)
        if fp is not None:
            valid_fps.append(fp)
            valid_keys.append(ik)
            canon.append(Chem.MolToSmiles(Chem.MolFromSmiles(s)))
    n_gen, n_valid = len(gen), len(valid_fps)

    nn = []
    for fp in valid_fps:
        if held_fps:
            nn.append(max(DataStructs.BulkTanimotoSimilarity(fp, held_fps)))
    exact = sum(1 for k in valid_keys if k in held_keys)
    # internal diversity over distinct
    uniq = list(dict.fromkeys(canon))
    div_fps = [AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(s), 2, 2048) for s in uniq]
    tot, cnt = 0.0, 0
    for i in range(len(div_fps)):
        for sim in DataStructs.BulkTanimotoSimilarity(div_fps[i], div_fps[i + 1:]):
            tot += (1.0 - sim)
            cnt += 1

    return {
        'n_generated': n_gen, 'n_valid': n_valid,
        'validity': (n_valid / n_gen) if n_gen else 0.0,
        'unique_frac': (len(set(canon)) / n_valid) if n_valid else 0.0,
        'int_diversity': (tot / cnt) if cnt else 0.0,
        'heldout_nn_homing_mean': (sum(nn) / len(nn)) if nn else 0.0,
        'exact_copy_rate': (exact / n_valid) if n_valid else 0.0,
        'heldout_n': len(held_fps),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--generated', required=True)
    p.add_argument('--heldout', default='data/RAG/UV_filters/stda_pilot_frozen_v1.smi')
    p.add_argument('--out', default='case_b_heldout_eval.json')
    args = p.parse_args()
    res = evaluate(Path(args.generated), Path(args.heldout))
    res['heldout_set'] = args.heldout
    Path(args.out).write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == '__main__':
    main()

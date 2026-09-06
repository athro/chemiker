#!/usr/bin/env python3
"""
Mine a FROZEN BRICS target-fragment set T from a molecule set (Stage-3 scaffold steering) + a
bootstrap INCLUSION-STABILITY report (Pi Gate-1 REVISE item 2).

Reuses the anti-gaming BRICS engine (chemiker.rag.scaffolds.BricsScaffoldSet, validated
2026-06-29): fragments keep their numbered BRICS dummy labels, so a fragment only scores when it
appears with its BRICS bond context INSIDE a larger molecule, never as a standalone capped
molecule (single-fragment gaming = 0). This is a BRICS FRAGMENT-OVERLAP objective, NOT
whole-scaffold preservation. Deterministic ranking (descending count then SMILES) + top-k, so the
output is reproducible and SHA-pinnable. Mine ONLY from the TRAINING reference (never the held-out
eval set) to keep the held-out disjoint.

Also writes a committed/pinnable mining manifest (config/brics_scaffold_mining_manifest.json) with
source path + SHA, per-fragment counts, mining params, and a seeded-bootstrap inclusion-stability
summary so a fragile arm (e.g. Case A) can be labelled exploratory rather than silently remined.
"""

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from rdkit import Chem
from rdkit import RDLogger

from chemiker.rag.scaffolds import BricsScaffoldSet, _brics_decompose_cached, _frag_heavy_atoms
from chemiker.rag.scaffolds import DEFAULT_BRICS_STOPLIST

RDLogger.DisableLog('rdApp.*')

# ---- FROZEN mining parameters (reproducible; recorded in the header + manifest) ----
TOP_K = 50
MIN_COUNT = 2
MIN_FRAG_ATOMS = 4
BOOTSTRAP_B = 100          # seeded bootstrap resamples for inclusion stability
BOOTSTRAP_SEED = 20260906
STABLE_INCLUSION = 0.5     # a fragment is "stable" if it recurs in >= this bootstrap fraction
EXPLORATORY_UNSTABLE_FRAC = 0.5   # if > this fraction of T is unstable -> label the arm exploratory


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for c in iter(lambda: fh.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def _read_smiles(path: Path):
    out = []
    for ln in Path(path).read_text().splitlines():
        ln = ln.strip()
        if ln and not ln.startswith('#'):
            out.append(ln.split('\t')[0].split()[0])
    return out


def _all_accepted_frags(mols):
    """(counter of accepted BRICS fragments over `mols`) reusing the engine's accept filter."""
    stop = frozenset(DEFAULT_BRICS_STOPLIST)
    counts = Counter()
    for m in mols:
        if m is None:
            continue
        for frag in _brics_decompose_cached(Chem.MolToSmiles(m)):
            if frag not in stop and _frag_heavy_atoms(frag) >= MIN_FRAG_ATOMS:
                counts[frag] += 1
    return counts


def _rank_top_k(counts: Counter):
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    common = [f for f, c in ranked if c >= MIN_COUNT] or [f for f, _ in ranked]
    return common[:TOP_K]


def _bootstrap_stability(mols, target):
    """Seeded-bootstrap inclusion rate per target fragment: fraction of resamples whose top-k
    contains it (O(B) recounts; BRICS decomposition is memoised)."""
    rng = random.Random(BOOTSTRAP_SEED)
    n = len(mols)
    # precompute per-molecule accepted fragment lists once (memoised decompose)
    stop = frozenset(DEFAULT_BRICS_STOPLIST)
    per_mol = []
    for m in mols:
        frs = [f for f in _brics_decompose_cached(Chem.MolToSmiles(m))
               if f not in stop and _frag_heavy_atoms(f) >= MIN_FRAG_ATOMS] if m is not None else []
        per_mol.append(frs)
    incl = Counter()
    for _ in range(BOOTSTRAP_B):
        idx = [rng.randrange(n) for _ in range(n)]
        counts = Counter()
        for i in idx:
            counts.update(per_mol[i])
        top = set(_rank_top_k(counts))
        for f in target:
            if f in top:
                incl[f] += 1
    return {f: incl[f] / BOOTSTRAP_B for f in target}


def mine(ref: Path, out: Path, canonical_ref: str, ref_sha: str) -> dict:
    smiles = _read_smiles(ref)
    mols = [m for m in (Chem.MolFromSmiles(s) for s in smiles) if m is not None]
    counts = _all_accepted_frags(mols)
    target = _rank_top_k(counts)

    header = (f'# FROZEN BRICS target fragments T (BRICS fragment-overlap objective)\n'
              f'# training reference (canonical launch path): {canonical_ref}\n'
              f'# reference sha256: {ref_sha}  (mined locally from {ref}, byte-identical)\n'
              f'# params: top_k={TOP_K} min_count={MIN_COUNT} min_frag_atoms={MIN_FRAG_ATOMS} '
              f'mode=overlap (anti-gaming: numbered BRICS dummy labels kept, phenyl stop-list)\n')
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(header + '\n'.join(target) + '\n')

    stability = _bootstrap_stability(mols, target)
    n_unstable = sum(1 for f in target if stability[f] < STABLE_INCLUSION)
    incl_vals = sorted(stability.values())
    frag_counts = {f: counts[f] for f in target}
    cvals = sorted(frag_counts.values())
    count_median = cvals[len(cvals) // 2] if cvals else 0
    unstable_frac = (n_unstable / len(target)) if target else 1.0
    # exploratory (Pi Gate-1): bootstrap-unstable OR a LOW-COUNT set (median support < 3) — the
    # latter is the Case-A fragility Pi cited (median count 2, only 9/23 occur >=3 times).
    exploratory = unstable_frac > EXPLORATORY_UNSTABLE_FRAC or count_median < 3
    reasons = []
    if unstable_frac > EXPLORATORY_UNSTABLE_FRAC:
        reasons.append(f'bootstrap-unstable ({n_unstable}/{len(target)} frags < {STABLE_INCLUSION})')
    if count_median < 3:
        reasons.append(f'low support (median fragment count {count_median} < 3)')
    return {
        'reference': {'canonical_path': canonical_ref, 'mined_from': str(ref), 'sha256': ref_sha,
                      'n_molecules': len(mols)},
        'params': {'top_k': TOP_K, 'min_count': MIN_COUNT, 'min_frag_atoms': MIN_FRAG_ATOMS,
                   'mode': 'overlap', 'bootstrap_B': BOOTSTRAP_B, 'bootstrap_seed': BOOTSTRAP_SEED,
                   'stable_inclusion': STABLE_INCLUSION},
        'n_fragments': len(target),
        'fragment_counts': frag_counts,
        'count_min': cvals[0] if cvals else 0,
        'count_median': cvals[len(cvals) // 2] if cvals else 0,
        'count_max': cvals[-1] if cvals else 0,
        'n_count_ge_3': sum(1 for c in cvals if c >= 3),
        'bootstrap_inclusion': stability,
        'mean_inclusion': (sum(incl_vals) / len(incl_vals)) if incl_vals else 0.0,
        'n_unstable': n_unstable,
        'unstable_frac': unstable_frac,
        'exploratory': exploratory,
        'exploratory_reasons': reasons,
        'output': {'path': str(out), 'sha256': _sha256(out), 'n': len(target)},
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ref', required=True, help='TRAINING reference .smi to mine from (local copy)')
    p.add_argument('--canonical-ref', required=True, help='canonical launch path recorded in provenance')
    p.add_argument('--ref-sha', required=True, help='sha256 of the reference (byte-identical local/canonical)')
    p.add_argument('--out', required=True)
    p.add_argument('--case', required=True)
    p.add_argument('--manifest', default='config/brics_scaffold_mining_manifest.json')
    args = p.parse_args()
    prov = mine(Path(args.ref), Path(args.out), args.canonical_ref, args.ref_sha)
    prov['case'] = args.case

    mp = Path(args.manifest)
    manifest = json.loads(mp.read_text()) if mp.exists() else {'manifest': 'brics_scaffold_mining'}
    manifest[args.case] = prov
    mp.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    print(f'{args.case}: {prov["n_fragments"]} frags, mean_inclusion={prov["mean_inclusion"]:.3f}, '
          f'unstable={prov["n_unstable"]}/{prov["n_fragments"]} exploratory={prov["exploratory"]} '
          f'-> {args.out}; manifest {mp}')


if __name__ == '__main__':
    main()

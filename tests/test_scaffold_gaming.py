"""
Anti-gaming evidence for the BRICS scaffold arms (Pi Gate-1 REVISE item 1).

Loads BOTH actual frozen mined fragment lists (skip if the gitignored data is absent) and probes
the real BRICS engine with capped-bare, real-active, recombination, tiny/long-chain and invalid
molecules; and exercises the gaming-FAIL criterion (tiny-domination + diversity collapse) via
chemiker.rl.scaffold_gaming.analyze.
"""

import itertools
from pathlib import Path

import pytest
from rdkit import Chem
from rdkit.Chem import BRICS

from chemiker.rag.scaffolds import BricsScaffoldSet
from chemiker.rl.scaffold_gaming import analyze, cap_fragment

FROZEN = {
    'case_b_uv': 'data/RAG/uv/uv_brics_scaffolds.smi',
    'case_a_bee': 'data/RAG/apistox/contact_strict_brics_scaffolds.smi',
}
APPROVED = 'data/RAG/UV_filters/stda_pilot_frozen_v1.smi'    # git-tracked 21 real UV filters


def _frags(path):
    return [ln.split('\t')[0].split()[0] for ln in Path(path).read_text().splitlines()
            if ln.strip() and not ln.startswith('#')]


def _load_set(case):
    p = Path(FROZEN[case])
    if not p.exists():
        pytest.skip(f'{p} absent (gitignored mined set) — run scripts/mine_brics_scaffolds.py')
    return BricsScaffoldSet.from_scaffolds(_frags(p), mode='overlap', min_frag_atoms=4), _frags(p)


@pytest.mark.parametrize('case', ['case_b_uv', 'case_a_bee'])
def test_capped_bare_fragments_score_zero(case):
    bss, frags = _load_set(case)
    assert len(bss) > 0
    # EVERY target fragment, capped to its standalone bare form, must score 0 (no BRICS context).
    for f in frags:
        bare = cap_fragment(f)
        if bare is None:
            continue
        assert bss.match(Chem.MolFromSmiles(bare)) == 0.0, f'lone fragment gamed: {f} -> {bare}'


@pytest.mark.parametrize('case', ['case_b_uv', 'case_a_bee'])
def test_tiny_and_trivial_and_invalid_probes(case):
    bss, _ = _load_set(case)
    for bare in ('C', 'CCO', 'CCCCCCCCCCCC', 'c1ccccc1', 'Clc1ccccc1'):   # tiny / long-chain / trivial
        assert bss.match(Chem.MolFromSmiles(bare)) == 0.0
    assert Chem.MolFromSmiles('xxx not a mol') is None                    # invalid excluded upstream


def test_case_b_real_actives_score_and_not_gamed():
    # the 21 EU-approved filters (real, diverse) scored by the uv fragment set: some homing, NO gaming
    if not Path(APPROVED).exists():
        pytest.skip('approved filter set absent')
    bss, _ = _load_set('case_b_uv')
    smis = _frags(APPROVED)
    rep = analyze(bss, smis)
    assert rep['n_valid'] >= 15
    assert rep['mean_score'] > 0.0                     # real UV chemistry shares mined fragments
    assert rep['gaming_fail'] is False                 # 21 diverse real filters
    assert rep['uniqueness'] > 0.9 and rep['murcko_diversity'] > 0.5


def test_recombination_of_targets_scores_positive():
    # BRICS-recombine a few target fragments -> molecules that contain them IN CONTEXT -> score > 0
    bss, frags = _load_set('case_b_uv')
    frag_mols = [Chem.MolFromSmiles(f) for f in frags[:8] if Chem.MolFromSmiles(f)]
    built = list(itertools.islice(BRICS.BRICSBuild(frag_mols), 10))
    scored = [bss.match(m) for m in built if m is not None]
    assert scored and max(scored) > 0.0                # recombined (in-context) fragments score


def _build_adversarial(frags, bss, n=12):
    """target+trivial-linker + repeated-target constructs via BRICS recombination of the mined
    fragments (in-BRICS-context), recording score / SA / MW / heavy atoms / gaming verdict."""
    from rdkit.Chem import Descriptors
    from chemiker.rl.scaffold_gaming import _ORACLE, TINY_HEAVY
    frag_mols = [m for m in (Chem.MolFromSmiles(f) for f in frags) if m is not None]
    if len(frag_mols) < 2:
        return []
    tiny_stub = min(frag_mols, key=lambda m: m.GetNumHeavyAtoms())     # smallest target = trivial linker
    builds = []
    builds += [('target+trivial-linker', m) for m in
               itertools.islice(BRICS.BRICSBuild([frag_mols[0], tiny_stub]), n)]
    builds += [('repeated-target', m) for m in
               itertools.islice(BRICS.BRICSBuild(frag_mols[:6]), n)]     # in-context recombinations
    out = []
    for kind, m in builds:
        if m is None:
            continue
        try:
            Chem.SanitizeMol(m)
        except Exception:
            continue
        smi = Chem.MolToSmiles(m)
        heavy = m.GetNumHeavyAtoms()
        sa = _ORACLE.compute('sa', smi, mol=m)
        out.append({'kind': kind, 'smiles': smi, 'score': float(bss.match(m)),
                    'sa': sa, 'mw': Descriptors.MolWt(m), 'heavy': heavy,
                    'tiny': heavy < TINY_HEAVY})
    return out


@pytest.mark.parametrize('case', ['case_b_uv', 'case_a_bee'])
def test_adversarial_probes_no_tiny_construction_farms_score(case):
    # Pi 2538 item 3: a positive recombination score ALONE is expected; the anti-gaming claim is
    # that NO tiny/trivial construction reaches a high scaffold score.
    bss, frags = _load_set(case)
    probes = _build_adversarial(frags, bss)
    assert probes, 'no adversarial constructs built'
    for p in probes:                                    # each record carries the required fields
        assert {'kind', 'smiles', 'score', 'sa', 'mw', 'heavy', 'tiny'} <= set(p)
        assert not (p['tiny'] and p['score'] >= 0.5), f'tiny construction farmed the score: {p}'
    # substantive high-scoring recombinations exist (in-context) — expected, not gaming evidence
    assert any(p['score'] >= 0.5 for p in probes)


# ---------- gaming-FAIL criterion (analyze) with controlled fake scores ----------
class _TinyHighScorer:
    """Fake scaffold set: any molecule with < 10 heavy atoms scores 1.0 (models a gamed arm)."""
    def match(self, mol):
        return 1.0 if mol is not None and mol.GetNumHeavyAtoms() < 10 else 0.0


class _UniformScorer:
    def match(self, mol):
        return 0.6


def test_analyze_flags_tiny_domination():
    tiny_pop = ['CCO', 'CCN', 'CCC', 'CCCl', 'CCBr', 'CCF', 'CCS', 'CCC=O', 'c1ccncc1', 'CC(C)O']
    rep = analyze(_TinyHighScorer(), tiny_pop)
    assert rep['gaming_fail'] is True
    assert any('tiny' in r for r in rep['gaming_reasons'])
    assert rep['tiny_high_frac'] > 0.5


def test_analyze_flags_diversity_collapse():
    collapsed = ['CCCCC(CC)COC(=O)/C=C/c1ccc(OC)cc1'] * 20    # one molecule repeated
    rep = analyze(_UniformScorer(), collapsed)
    assert rep['gaming_fail'] is True
    assert any('uniqueness' in r or 'Murcko' in r for r in rep['gaming_reasons'])


def test_analyze_healthy_diverse_population_not_gamed():
    diverse = ['CCCCC(CC)COC(=O)/C=C/c1ccc(OC)cc1', 'O=C(O)c1ccccc1', 'CN1C=NC2=C1C(=O)N(C(=O)N2C)C',
               'c1ccc2ccccc2c1', 'CC(=O)Oc1ccccc1C(=O)O', 'c1ccc(-c2ccccc2)cc1',
               'CC(C)Cc1ccc(cc1)C(C)C(=O)O', 'O=C(OCC(CC)CCCC)c1ccccc1O']
    rep = analyze(_UniformScorer(), diverse)
    assert rep['gaming_fail'] is False
    assert rep['top_structures'] and 'smiles' in rep['top_structures'][0]

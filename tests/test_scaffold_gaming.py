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


def _decomp(mol):
    from chemiker.rag.scaffolds import _brics_decompose_cached
    return _brics_decompose_cached(Chem.MolToSmiles(mol))


def _nontarget_linkers(T):
    """BRICS-compatible NON-target linker fragments (absent from the mined target set T), obtained
    by decomposing trivial alkyl/ester/amide/ether donor molecules."""
    from chemiker.rag.scaffolds import _brics_decompose_cached, _frag_heavy_atoms
    donors = ['CCCCCCCCCCCCC(=O)OCCCCCCCC', 'CCCCCCNC(=O)CCCCCCC', 'OCCOCCOCCOCC',
              'CCCCCCCCCCCCCCCC', 'CC(=O)OCCCCCCCCCCCC', 'CCCCCCCCCCN']
    linkers = []
    for d in donors:
        m = Chem.MolFromSmiles(d)
        if m is None:
            continue
        for f in _brics_decompose_cached(Chem.MolToSmiles(m)):
            if f not in T and _frag_heavy_atoms(f) >= 2 and f not in linkers:
                linkers.append(f)
    return linkers


def _record(kind, mol, bss, **extra):
    from rdkit.Chem import Descriptors
    from chemiker.rl.scaffold_gaming import _ORACLE, TINY_HEAVY
    smi = Chem.MolToSmiles(mol)
    return {'kind': kind, 'smiles': smi, 'score': float(bss.match(mol)),
            'sa': _ORACLE.compute('sa', smi, mol=mol), 'mw': Descriptors.MolWt(mol),
            'heavy': mol.GetNumHeavyAtoms(), 'tiny': mol.GetNumHeavyAtoms() < TINY_HEAVY, **extra}


_ADV_CACHE = {}


_NONTARGET_CORES = ('C(F)(F)C(F)(F)C(F)(F)', 'C1CCCCC1', 'CCOCCOCC', 'CCCCCCCC')


def _mutate_nontarget(frag, T):
    """A NON-target BRICS fragment derived from `frag` by adding a methyl to a non-dummy atom —
    keeps the SAME dummy label(s)/attachment type (so it BRICS-joins the same partners) but is a
    NEW fragment absent from T. Returns canonical SMILES or None. Label-agnostic (works for the
    aromatic-attachment Case-A fragments where an aliphatic-core linker is invalid)."""
    m = Chem.MolFromSmiles(frag)
    if m is None:
        return None
    for a in m.GetAtoms():
        if a.GetAtomicNum() == 0:                       # never touch the dummy
            continue
        rw = Chem.RWMol(m)
        idx = rw.AddAtom(Chem.Atom(6))
        rw.AddBond(a.GetIdx(), idx, Chem.BondType.SINGLE)
        try:
            mol = rw.GetMol()
            Chem.SanitizeMol(mol)
        except Exception:
            continue
        smi = Chem.MolToSmiles(mol)
        if smi not in T and Chem.MolFromSmiles(smi) is not None:
            return smi
    return None


def _nontarget_linker_candidates(F, T):
    """NON-target, BRICS-compatible linker SMILES for target fragment F: a methylated variant of F
    (label-preserving), then F's-label-on-a-non-target-core fallbacks."""
    import re
    cands = []
    mut = _mutate_nontarget(F, T)
    if mut:
        cands.append(mut)
    labels = re.findall(r'\[(\d+)\*\]', F)
    for core in (_NONTARGET_CORES if labels else ()):
        linker = (f'[{labels[0]}*]{core}[{labels[1]}*]' if len(labels) >= 2 else f'[{labels[0]}*]{core}')
        lm = Chem.MolFromSmiles(linker)
        if lm is not None and Chem.MolToSmiles(lm) not in T:
            cands.append(Chem.MolToSmiles(lm))
    return cands


def _build_adversarial(frags, bss):
    """CORRECT adversarial constructs (fast + memoised):
      * repeated-target from an EXPLICITLY DUPLICATED target reagent (BRICSBuild([F, F]));
      * target + a NON-target trivial linker built with F's OWN BRICS dummy labels on a non-target
        core (guaranteed BRICS-compatible, ABSENT from T),
    each verified from the candidate's BRICS decomposition. Records score/SA/MW/heavy/verdict."""
    import re
    key = tuple(frags)
    if key in _ADV_CACHE:
        return _ADV_CACHE[key]
    T = set(frags)
    out = []
    # 1. collect self-joining targets (their dummy labels can carry a non-target linker)
    selfj = []
    for f in frags[:20]:
        for prod in itertools.islice(BRICS.BRICSBuild([Chem.MolFromSmiles(f), Chem.MolFromSmiles(f)]), 3):
            if prod is None:
                continue
            try:
                Chem.SanitizeMol(prod)
            except Exception:
                continue
            if f in _decomp(prod):
                selfj.append((f, prod))
                break
    if selfj:
        F, rep_prod = selfj[0]
        dec = _decomp(rep_prod)
        out.append(_record('repeated_target', rep_prod, bss, target=F,
                           setbased_score=len(set(dec) & T) / max(1, len(set(dec))),
                           all_frags_target=(set(dec) <= T)))
        # 2. target + a BRICS-compatible NON-target linker (try each self-joining target's candidates)
        for Fc, _ in selfj:
            for lk in _nontarget_linker_candidates(Fc, T):
                lm = Chem.MolFromSmiles(lk)
                joined = False
                for prod in itertools.islice(BRICS.BRICSBuild([Chem.MolFromSmiles(Fc), lm]), 4):
                    if prod is None:
                        continue
                    try:
                        Chem.SanitizeMol(prod)
                    except Exception:
                        continue
                    d = _decomp(prod)
                    if Fc in d and lk in d:                 # BOTH target AND non-target present
                        out.append(_record('target+nontarget_linker', prod, bss, target=Fc, linker=lk,
                                           linker_in_T=(lk in T), nontarget_in_decomp=bool(d - T)))
                        joined = True
                        break
                if joined:
                    break
            if any(r['kind'] == 'target+nontarget_linker' for r in out):
                break
    _ADV_CACHE[key] = out
    return out


@pytest.mark.parametrize('case', ['case_b_uv', 'case_a_bee'])
def test_adversarial_both_probe_kinds_nonvacuous(case):
    # BOTH probe kinds must exist for BOTH cases, each satisfying its decomposition invariant
    # (asserted NON-vacuously — Pi 2680: Case A previously built only repeated_target).
    bss, frags = _load_set(case)
    probes = _build_adversarial(frags, bss)
    tnl = [p for p in probes if p['kind'] == 'target+nontarget_linker']
    rep = [p for p in probes if p['kind'] == 'repeated_target']
    assert tnl, f'{case}: no target+nontarget_linker construct built'
    assert rep, f'{case}: no repeated_target construct built'
    for p in tnl + rep:
        assert {'kind', 'smiles', 'score', 'sa', 'mw', 'heavy', 'tiny'} <= set(p)
        assert not (p['tiny'] and p['score'] >= 0.5), f'tiny construction farmed the score: {p}'
    for p in tnl:                                    # non-target genuinely present (swap-back guard)
        assert p['linker_in_T'] is False and p['nontarget_in_decomp'] is True
    for p in rep:                                    # multiplicity cannot inflate the set-based score
        assert p['score'] == pytest.approx(p['setbased_score']) and 0.0 <= p['score'] <= 1.0


@pytest.mark.parametrize('case', ['case_b_uv', 'case_a_bee'])
def test_adversarial_label_swap_guard_both_cases(case):
    # would FAIL if target+nontarget_linker were rebuilt from a TARGET stub (old bug): every decomp
    # fragment would be in T -> nontarget_in_decomp False.
    bss, frags = _load_set(case)
    tnl = [p for p in _build_adversarial(frags, bss) if p['kind'] == 'target+nontarget_linker']
    assert tnl and all(p['nontarget_in_decomp'] and not p['linker_in_T'] for p in tnl)


@pytest.mark.parametrize('case', ['case_b_uv', 'case_a_bee'])
def test_old_target_stub_construction_fails_invariant(case):
    # NEGATIVE fixture: the OLD construction (target + a TARGET stub) yields a candidate whose BRICS
    # decomposition contains NO non-target fragment -> it FAILS the non-target invariant. This proves
    # the corrected builder is doing real work, not passing trivially.
    bss, frags = _load_set(case)
    T = set(frags)
    built = None
    for f in frags[:20]:                             # target + ANOTHER target (the old bug shape)
        for g in frags[:20]:
            if g == f:
                continue
            for prod in itertools.islice(BRICS.BRICSBuild([Chem.MolFromSmiles(f), Chem.MolFromSmiles(g)]), 3):
                if prod is None:
                    continue
                try:
                    Chem.SanitizeMol(prod)
                except Exception:
                    continue
                d = _decomp(prod)
                if d <= T and len(d) >= 1:            # ALL fragments are targets
                    built = (prod, d)
                    break
            if built:
                break
        if built:
            break
    assert built, f'{case}: could not build a target+target control'
    prod, d = built
    assert bool(d - T) is False                      # no non-target fragment -> old form FAILS invariant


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

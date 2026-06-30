"""
Shared construction of a RewardFunction from an RLConfig — used by both the RL
fine-tuner and the generate-and-rank tool, so they score molecules identically.

Assembles: RDKit oracle (always), an optional Jaqpot oracle (if any objective has
source='jaqpot'), and an optional reference MoleculeStore (if any has source='rag').
"""

from typing import Optional

from loguru import logger

from chemiker.config import RLConfig, JaqpotConfig
from chemiker.oracles.base import RDKitOracle
from chemiker.oracles import jaqpot as jaqpot_creds
from chemiker.rl.reward import RewardFunction


def build_reward_function(
    rl_cfg: RLConfig,
    jaqpot_cfg: Optional[JaqpotConfig] = None,
    reference_path: Optional[str] = None,
    reference_limit: int = 20000,
    jaqpot_mode: str = 'offline',
    scaffolds_path: Optional[str] = None,
) -> RewardFunction:
    oracles = {'rdkit': RDKitOracle()}
    sources = {o.source for o in rl_cfg.objectives}

    # Jaqpot (optional)
    jaqpot = None
    extra = sources - {'rdkit', 'rag', 'scaffold'}
    if extra:
        if extra - {'jaqpot'}:
            raise NotImplementedError(f'Unsupported objective source(s): {extra - {"jaqpot"}}')
        from chemiker.oracles.jaqpot_oracle import JaqpotOracle
        cfg = (jaqpot_cfg or JaqpotConfig()).model_copy(update={'enabled': True})
        if not jaqpot_creds.jaqpotpy_installed():
            raise RuntimeError('jaqpot objectives need jaqpotpy: pip install chemiker[jaqpot]')
        jaqpot_creds.require_credentials(cfg)
        jaqpot = JaqpotOracle(cfg, mode=jaqpot_mode)
        models = sorted({o.model_id for o in rl_cfg.objectives if o.source == 'jaqpot'})
        logger.info(f'Jaqpot oracle enabled (mode={jaqpot_mode}, models={models})')

    # Reference-set objectives (Stage-3): RAG similarity and/or scaffold matching.
    rag_store = None
    scaffold_set = None

    # A scaffold objective can take scaffolds DIRECTLY (inline `scaffold_smiles` or a
    # --scaffolds FILE), in which case no reference dataset is needed for it.
    scaffold_spec = next((o for o in rl_cfg.objectives if o.source == 'scaffold'), None)
    scaffold_direct = None
    if scaffold_spec is not None:
        if scaffold_spec.scaffold_smiles:
            scaffold_direct = list(scaffold_spec.scaffold_smiles)
        elif scaffolds_path:
            scaffold_direct = _read_smiles_lines(scaffolds_path)

    need_rag = 'rag' in sources
    need_scaffold_from_ref = ('scaffold' in sources) and not scaffold_direct

    if need_rag or need_scaffold_from_ref:
        if not reference_path:
            missing = (['rag'] if need_rag else []) + (['scaffold'] if need_scaffold_from_ref else [])
            raise ValueError(f'{"/".join(missing)} objective present but no reference set '
                             f'provided (supply --reference, or scaffolds via '
                             f'scaffold_smiles / --scaffolds)')
        from chemiker.data.loaders import get_loader_for_file
        loader = get_loader_for_file(reference_path, limit=reference_limit, sample='head',
                                     standardize=False, validate=False, calculate_properties=False)
        ref_mols = list(loader.load())

        if need_rag:
            from chemiker.embeddings import get_embedder
            from chemiker.rag import MoleculeStore
            fp = rl_cfg.rag_fingerprint
            embedder = get_embedder(
                'fingerprint', fingerprint_type=fp.method, n_bits=fp.n_bits,
                radius=fp.radius, use_features=fp.use_features, use_chirality=fp.use_chirality)
            rag_store = MoleculeStore(embedder, metric=fp.metric)
            rag_store.add_molecules(ref_mols)
            logger.info(f'RAG reference store: {len(rag_store)} molecules from {reference_path} '
                        f'[{describe_fingerprint(fp)}, metric={fp.metric}]')

        if need_scaffold_from_ref:
            from rdkit import Chem
            mols = [Chem.MolFromSmiles(getattr(m, 'smiles', '') or '') for m in ref_mols]
            ref_scaffold_mols = [m for m in mols if m is not None]
            scaffold_set = _build_scaffold_set(scaffold_spec, ref_mols=ref_scaffold_mols)
            logger.info(f'Scaffold set: {len(scaffold_set)} scaffolds from {reference_path} '
                        f'(type={scaffold_spec.scaffold_type}, mode={scaffold_spec.scaffold_mode})')

    if scaffold_direct:
        scaffold_set = _build_scaffold_set(scaffold_spec, supplied=scaffold_direct)
        logger.info(f'Scaffold set: {len(scaffold_set)} supplied scaffolds, no reference '
                    f'dataset (type={scaffold_spec.scaffold_type}, mode={scaffold_spec.scaffold_mode})')

    return RewardFunction(rl_cfg, oracles=oracles, jaqpot=jaqpot,
                          rag_store=rag_store, scaffold_set=scaffold_set)


def _build_one_scaffold_set(scaffold_type: str, spec, supplied=None, ref_mols=None):
    """Build a single murcko or brics scaffold set from supplied SMILES or ref mols.

    `supplied` (a list of SMILES) takes precedence over `ref_mols` (RDKit mols),
    mirroring the existing supplied-vs-data logic.
    """
    if scaffold_type == 'murcko':
        from chemiker.rag import ScaffoldSet
        if supplied is not None:
            return ScaffoldSet.from_scaffolds(supplied, mode=spec.scaffold_mode)
        return ScaffoldSet(ref_mols or [], mode=spec.scaffold_mode,
                           top_k=spec.scaffold_top_k, min_count=spec.scaffold_min_count)
    if scaffold_type == 'brics':
        from chemiker.rag import BricsScaffoldSet
        if supplied is not None:
            return BricsScaffoldSet.from_scaffolds(
                supplied, mode=spec.scaffold_mode, min_frag_atoms=spec.min_frag_atoms)
        return BricsScaffoldSet(ref_mols or [], mode=spec.scaffold_mode,
                                top_k=spec.scaffold_top_k, min_count=spec.scaffold_min_count,
                                min_frag_atoms=spec.min_frag_atoms)
    raise ValueError(f"unknown scaffold member type '{scaffold_type}' "
                     f"(expected 'murcko' or 'brics')")


def _build_scaffold_set(spec, supplied=None, ref_mols=None):
    """Dispatch on `spec.scaffold_type` -> a scaffold set (possibly combined)."""
    if spec.scaffold_type == 'combined':
        from chemiker.rag import CombinedScaffoldSet
        types = spec.scaffold_types or []
        if not types:
            raise ValueError("scaffold_type='combined' requires a non-empty "
                             "'scaffold_types' list (e.g. [murcko, brics])")
        members = [_build_one_scaffold_set(t, spec, supplied=supplied, ref_mols=ref_mols)
                   for t in types]
        return CombinedScaffoldSet(members)
    return _build_one_scaffold_set(spec.scaffold_type, spec, supplied=supplied, ref_mols=ref_mols)


def _read_smiles_lines(path: str) -> list:
    """Read SMILES (first whitespace/tab field per line) from a file; skip blanks/comments."""
    out = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            out.append(line.split()[0].split('\t')[0])
    return out


# --------------------------------------------------------------------------- CLI
def describe_fingerprint(fp) -> str:
    """Human-readable fingerprint label, e.g. 'ECFP4 (2048 bits)'."""
    if fp.method in ('morgan', 'fingerprint'):
        name = ('FCFP' if fp.use_features else 'ECFP') + f'{fp.radius * 2}'
        chi = ', chiral' if fp.use_chirality else ''
        return f'{name} ({fp.n_bits} bits{chi})'
    if fp.method == 'maccs':
        return 'MACCS (167-bit)'
    return f'{fp.method} ({fp.n_bits} bits)'


def add_fingerprint_args(parser) -> None:
    """Add RAG-fingerprint override flags to an argparse parser (shared by scripts)."""
    g = parser.add_argument_group('RAG fingerprint (source=rag similarity)')
    g.add_argument('--fp-type', default=None,
                   choices=['morgan', 'maccs', 'rdkit', 'atom_pair', 'topological_torsion'],
                   help='Fingerprint family for RAG similarity (default: YAML / ECFP4)')
    g.add_argument('--fp-radius', type=int, default=None, help='Morgan radius (ECFP4=2, ECFP6=3)')
    g.add_argument('--fp-bits', type=int, default=None, help='Fingerprint length in bits')
    g.add_argument('--fp-features', action='store_true', help='Morgan: use features -> FCFP')
    g.add_argument('--fp-chirality', action='store_true', help='Include chirality')
    g.add_argument('--fp-metric', default=None, choices=['tanimoto', 'cosine', 'euclidean'],
                   help='Similarity metric for the reference store')


def apply_fingerprint_overrides(rl_cfg: RLConfig, args) -> None:
    """Apply CLI --fp-* overrides onto rl_cfg.rag_fingerprint (in place)."""
    fp = rl_cfg.rag_fingerprint
    if getattr(args, 'fp_type', None):                fp.method = args.fp_type
    if getattr(args, 'fp_radius', None) is not None:  fp.radius = args.fp_radius
    if getattr(args, 'fp_bits', None) is not None:    fp.n_bits = args.fp_bits
    if getattr(args, 'fp_features', False):           fp.use_features = True
    if getattr(args, 'fp_chirality', False):          fp.use_chirality = True
    if getattr(args, 'fp_metric', None):              fp.metric = args.fp_metric

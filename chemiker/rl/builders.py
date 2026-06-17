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
    # The reference (HIGH set, LOW set, or both pooled into one file) is loaded once
    # and shared by both. Fingerprint/metric for RAG are user-definable; scaffold
    # params come from the objective spec.
    rag_store = None
    scaffold_set = None
    needs_ref = {'rag', 'scaffold'} & sources
    if needs_ref:
        if not reference_path:
            raise ValueError(f'{"/".join(sorted(needs_ref))} objective present but no '
                             f'reference set provided')
        from chemiker.data.loaders import get_loader_for_file
        loader = get_loader_for_file(reference_path, limit=reference_limit, sample='head',
                                     standardize=False, validate=False, calculate_properties=False)
        ref_mols = list(loader.load())

        if 'rag' in sources:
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

        if 'scaffold' in sources:
            from rdkit import Chem
            from chemiker.rag import ScaffoldSet
            spec = next(o for o in rl_cfg.objectives if o.source == 'scaffold')
            mols = [Chem.MolFromSmiles(getattr(m, 'smiles', '') or '') for m in ref_mols]
            scaffold_set = ScaffoldSet(
                [m for m in mols if m is not None],
                mode=spec.scaffold_mode, top_k=spec.scaffold_top_k,
                min_count=spec.scaffold_min_count)
            logger.info(f'Scaffold set: {len(scaffold_set)} common scaffolds from '
                        f'{reference_path} (mode={spec.scaffold_mode})')

    return RewardFunction(rl_cfg, oracles=oracles, jaqpot=jaqpot,
                          rag_store=rag_store, scaffold_set=scaffold_set)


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

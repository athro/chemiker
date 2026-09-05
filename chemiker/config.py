"""
Configuration management system.
Pydantic-based, YAML-driven configuration for all chemiker components.
"""

from pathlib import Path
from typing import Dict, List, Optional, Any
import yaml
import math

from pydantic import BaseModel, Field, field_validator, model_validator
from loguru import logger
import sys


# ============================================================================
# Data & Processing Configs
# ============================================================================

class DataConfig(BaseModel):
    """Data storage and processing configuration."""
    cache_dir: str = './data/cache'
    processed_dir: str = './data/processed'
    raw_dir: str = './data/raw'
    batch_size: int = 1000
    num_workers: int = 4
    prefetch_factor: int = 2
    max_molecules_in_memory: int = 100000
    chunk_size: int = 10000


class StandardizationConfig(BaseModel):
    """Molecular standardization settings."""
    remove_salts: bool = True
    neutralize_charges: bool = True
    canonicalize_tautomer: bool = True
    remove_stereochemistry: bool = False
    keep_largest_fragment: bool = True
    min_fragment_size: int = 5
    sanitize: bool = True
    kekulize: bool = False


class FilterRange(BaseModel):
    """Min/max range for property filters."""
    min: Optional[float] = None
    max: Optional[float] = None


class FilterConfig(BaseModel):
    """Molecular property filters."""
    molecular_weight: FilterRange = FilterRange(min=100, max=900)
    logp: FilterRange = FilterRange(min=-3, max=7)
    hbd: FilterRange = FilterRange(max=5)
    hba: FilterRange = FilterRange(max=10)
    tpsa: FilterRange = FilterRange(max=140)
    rotatable_bonds: FilterRange = FilterRange(max=10)
    num_rings: FilterRange = FilterRange(min=0, max=6)
    check_valence: bool = True
    check_aromaticity: bool = True
    allow_radical: bool = False


# ============================================================================
# Representation Configs
# ============================================================================

class SMILESConfig(BaseModel):
    """SMILES representation settings."""
    canonical: bool = True
    isomeric: bool = True
    kekulize: bool = False


class SELFIESConfig(BaseModel):
    """SELFIES representation settings."""
    encoding_type: str = 'standard'


class FingerprintConfig(BaseModel):
    """Configuration for a specific fingerprint type."""
    radius: Optional[int] = None
    n_bits: int = 2048
    use_features: Optional[bool] = None
    use_chirality: Optional[bool] = None
    max_path: Optional[int] = None


class FingerprintsConfig(BaseModel):
    """All fingerprint configurations."""
    morgan: FingerprintConfig = FingerprintConfig(radius=2, n_bits=2048, use_features=False, use_chirality=False)
    maccs: FingerprintConfig = FingerprintConfig(n_bits=167)
    rdkit: FingerprintConfig = FingerprintConfig(max_path=7, n_bits=2048)
    topological_torsion: FingerprintConfig = FingerprintConfig(n_bits=2048)
    atom_pair: FingerprintConfig = FingerprintConfig(n_bits=2048)


class MordredConfig(BaseModel):
    """Mordred descriptor configuration."""
    enabled: bool = True
    ignore_3d: bool = True


class RDKitDescriptorsConfig(BaseModel):
    """RDKit descriptor configuration."""
    enabled: bool = True


class DescriptorsConfig(BaseModel):
    """Molecular descriptor configurations."""
    mordred: MordredConfig = MordredConfig()
    rdkit_descriptors: RDKitDescriptorsConfig = RDKitDescriptorsConfig()
    physicochemical: bool = True
    topological: bool = True
    electronic: bool = True


class RepresentationConfig(BaseModel):
    """Molecular representation settings."""
    smiles: SMILESConfig = SMILESConfig()
    selfies: SELFIESConfig = SELFIESConfig()
    fingerprints: FingerprintsConfig = FingerprintsConfig()
    descriptors: DescriptorsConfig = DescriptorsConfig()


# ============================================================================
# Augmentation Configs
# ============================================================================

class SMILESAugmentationConfig(BaseModel):
    """SMILES augmentation settings."""
    enabled: bool = True
    num_variants: int = 5
    restricted: bool = False


class ScaffoldAugmentationConfig(BaseModel):
    """Scaffold-based augmentation settings."""
    enabled: bool = False
    max_modifications: int = 3


class AugmentationConfig(BaseModel):
    """Data augmentation configuration."""
    enabled: bool = True
    smiles_augmentation: SMILESAugmentationConfig = SMILESAugmentationConfig()
    scaffold_augmentation: ScaffoldAugmentationConfig = ScaffoldAugmentationConfig()


# ============================================================================
# Logging Config
# ============================================================================

class LoggingConfig(BaseModel):
    """Logging configuration."""
    level: str = 'INFO'
    format: str = '<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan> - <level>{message}</level>'
    log_file: str = './logs/chemiker.log'
    rotation: str = '100 MB'
    retention: str = '30 days'
    colorize: bool = True


# ============================================================================
# Database Configs
# ============================================================================

class DatabaseEndpointConfig(BaseModel):
    """Configuration for a database endpoint."""
    api_url: Optional[str] = None
    base_url: Optional[str] = None
    download_url: Optional[str] = None
    max_retries: int = 3
    timeout: int = 30
    rate_limit: Optional[int] = None
    subset: Optional[str] = None


class CustomDatabaseConfig(BaseModel):
    """Custom database configuration."""
    enabled: bool = False
    paths: List[str] = Field(default_factory=list)


class DatabaseConfig(BaseModel):
    """Database connection configurations."""
    pubchem: DatabaseEndpointConfig = DatabaseEndpointConfig(
        api_url='https://pubchem.ncbi.nlm.nih.gov/rest/pug',
        max_retries=3, timeout=30, rate_limit=5
    )
    chembl: DatabaseEndpointConfig = DatabaseEndpointConfig(
        base_url='https://www.ebi.ac.uk/chembl/api/data',
        max_retries=3, timeout=30
    )
    zinc: DatabaseEndpointConfig = DatabaseEndpointConfig(
        download_url='https://zinc.docking.org',
        subset='in-trials'
    )
    custom: CustomDatabaseConfig = CustomDatabaseConfig()


# ============================================================================
# Model & Training Configs
# ============================================================================

class ModelConfig(BaseModel):
    """Generative model configuration."""
    model_type: str = 'transformer'
    hidden_dim: int = 256
    num_layers: int = 4
    num_heads: int = 8
    dropout: float = 0.1
    max_seq_length: int = 128
    feedforward_dim: Optional[int] = None  # defaults to 4 * hidden_dim

    # VAE-specific
    latent_dim: int = 128

    # Diffusion-specific
    num_diffusion_steps: int = 1000


class GenerationConfig(BaseModel):
    """Generation / sampling configuration."""
    temperature: float = 1.0
    top_k: int = 0
    top_p: float = 0.9
    max_length: int = 128
    num_samples: int = 100


# ============================================================================
# Embedding & RAG Configs
# ============================================================================

class EmbeddingConfig(BaseModel):
    """
    Molecule embedding / fingerprint configuration (used for retrieval & RAG similarity).

    `method` selects the fingerprint family; defaults reproduce what we've used so far
    (ECFP4 = Morgan radius 2, 2048 bits, Tanimoto).
    """
    method: str = 'morgan'          # morgan (ECFP/FCFP) | maccs | rdkit | atom_pair | topological_torsion
    n_bits: int = 2048              # vector length (ignored by maccs, fixed at 167 by RDKit)
    radius: int = 2                 # Morgan radius (ECFP4=2, ECFP6=3); ignored by non-Morgan
    use_features: bool = False      # Morgan: True -> FCFP (feature/pharmacophore-based)
    use_chirality: bool = False     # Morgan: include chirality
    metric: str = 'tanimoto'        # tanimoto | cosine | euclidean

    @field_validator('method')
    @classmethod
    def _check_method(cls, v):
        allowed = {'morgan', 'fingerprint', 'maccs', 'rdkit', 'atom_pair', 'topological_torsion'}
        if v not in allowed:
            raise ValueError(f'embedding method must be one of {sorted(allowed)}')
        return v

    @field_validator('metric')
    @classmethod
    def _check_metric(cls, v):
        if v not in ('tanimoto', 'cosine', 'euclidean'):
            raise ValueError("metric must be 'tanimoto', 'cosine', or 'euclidean'")
        return v


class RAGConfig(BaseModel):
    """Retrieval-Augmented Generation configuration."""
    enabled: bool = False
    top_k: int = 5
    metric: str = 'tanimoto'        # 'tanimoto' | 'cosine' | 'euclidean'
    backend: str = 'numpy'          # 'numpy' | 'faiss'
    # Tunable retrieval influence on generation (Task 3): 0 = ignore retrieval,
    # 1 = fully steer toward retrieved context.
    alpha: float = 0.5
    index_path: Optional[str] = None

    @field_validator('alpha')
    @classmethod
    def validate_alpha(cls, v):
        if not 0 <= v <= 1:
            raise ValueError('alpha must be between 0 and 1')
        return v


class JaqpotConfig(BaseModel):
    """
    Jaqpot QSAR oracle credentials (OPTIONAL; used for Stage-2 RL reward objectives).

    Credentials live OUTSIDE the repo at `credentials_dir`, which holds the client
    key and secret files. Jaqpot is only used when `enabled` is true AND the
    credentials exist AND jaqpotpy is installed — otherwise it is silently skipped.
    """
    enabled: bool = False
    credentials_dir: str = '~/.jaqpot.org'
    client_key_file: str = 'client_key.txt'      # relative to credentials_dir, or absolute
    client_secret_file: str = 'client_secret.txt'
    base_url: Optional[str] = None               # optional API base-url override


# ============================================================================
# Stage-2 RL (constraints + multi-objective) Config
# ============================================================================

class ConstraintSpec(BaseModel):
    """A hard constraint: a property kept within [min, max]."""
    property: str
    min: Optional[float] = None
    max: Optional[float] = None


class ObjectiveSpec(BaseModel):
    """A soft objective optimized by the RL reward (mapped to a [0,1] desirability)."""
    name: str
    source: str = 'rdkit'            # rdkit | jaqpot | qsartoolbox
    goal: str = 'maximize'           # maximize | minimize | target | sigmoid | band
    target: Optional[float] = None   # for goal=target
    low: Optional[float] = None      # maximize/minimize ramp bound; band lower edge (goal=band)
    high: Optional[float] = None     # maximize/minimize ramp bound; band upper edge (goal=band)
    tol: float = 1.0                 # Gaussian width for goal=target
    # goal=sigmoid (one-sided soft threshold, §5.1c): logistic(±(x-midpoint)/width)
    direction: Optional[str] = None  # 'increasing' | 'decreasing' (REQUIRED for sigmoid)
    midpoint: Optional[float] = None # x at which desirability = 0.5 (REQUIRED for sigmoid)
    width: Optional[float] = None    # transition width > 0 (REQUIRED for sigmoid)
    # goal=band (two-sided band DESIRABILITY, not a probability, §5.1c):
    #   logistic((x-low)/edge_width) * logistic((high-x)/edge_width)
    edge_width: Optional[float] = None  # transition width > 0 at BOTH edges (REQUIRED for band)
    weight: float = 1.0
    # report_only (§5.1d): computed + emitted by evaluate() as des_/raw_, but EXCLUDED from the
    # reward numerator AND from the active-weight denominator in score_one/score_batch.
    report_only: bool = False
    # abstain_on_fail: when the oracle cannot produce a value (None), drop this term
    # from BOTH numerator and denominator FOR THAT MOLECULE instead of scoring it 0,
    # so one failing oracle does not collapse the whole reward. Default off preserves
    # the historical (None -> desirability 0, still counted) behaviour.
    abstain_on_fail: bool = False
    model_id: Optional[str] = None   # for source=jaqpot
    input_key: Optional[str] = None  # jaqpot input feature name (default 'SMILES')
    output_key: Optional[str] = None # jaqpot prediction field to read (default: first numeric)
    # source='rag': similarity to a reference set (Stage-3 homing). Value is the
    # top-k aggregated Tanimoto to the reference MoleculeStore.
    rag_k: int = 10
    rag_agg: str = 'mean'            # 'mean' or 'max' over the top-k neighbours
    # source='scaffold': match the auto-extracted common Bemis-Murcko scaffolds of the
    # reference set. Value in [0,1] (binary for exact/generic, soft for similarity).
    # scaffold_mode meaning depends on scaffold_type:
    #   murcko -> 'exact' | 'generic' | 'similarity'
    #   brics  -> 'overlap' (default) | 'binary'
    scaffold_mode: str = 'exact'
    scaffold_top_k: int = 20         # keep the N most common reference scaffolds/fragments
    scaffold_min_count: int = 2      # a scaffold/fragment must appear >= this many times
    # Which scaffold engine to use: Bemis-Murcko (default), BRICS fragments, or a
    # union (combined) of several (named in `scaffold_types`).
    scaffold_type: str = 'murcko'    # 'murcko' | 'brics' | 'combined'
    scaffold_types: Optional[List[str]] = None  # members when scaffold_type='combined'
    min_frag_atoms: int = 4          # BRICS: drop target fragments below this heavy-atom count
    # Supply scaffolds DIRECTLY (SMILES) instead of extracting them from a reference set;
    # when set (here or via --scaffolds FILE), Stage 3 needs no reference dataset at all.
    scaffold_smiles: Optional[List[str]] = None
    require_in_domain: bool = False  # jaqpot: hard-gate this objective when out of domain (legacy)
    # Applicability-domain handling for jaqpot objectives:
    #   'off'  — ignore AD
    #   'hard' — zero this objective's desirability when out of domain
    #   'soft' — scale desirability by an AD confidence in [0,1], floored at ad_floor
    ad: str = 'off'
    ad_floor: float = 0.0            # min AD weight when fully out of domain (soft mode)

    @field_validator('goal')
    @classmethod
    def _check_goal(cls, v):
        if v not in ('maximize', 'minimize', 'target', 'sigmoid', 'band'):
            raise ValueError("goal must be 'maximize', 'minimize', 'target', "
                             "'sigmoid', or 'band'")
        return v

    @field_validator('weight')
    @classmethod
    def _check_weight(cls, v):
        # §5.1d: reject negative and non-finite weights at load.
        if not math.isfinite(v):
            raise ValueError(f'objective weight must be finite, got {v}')
        if v < 0:
            raise ValueError(f'objective weight must be >= 0, got {v}')
        return v

    @model_validator(mode='after')
    def _check_desirability_shape(self):
        """Enforce the BINDING §5.1c schema for the sigmoid/band shapes — no implicit
        defaults; invalid config fails fast at load."""
        if self.goal == 'sigmoid':
            if self.direction not in ('increasing', 'decreasing'):
                raise ValueError(f"objective '{self.name}': goal=sigmoid needs "
                                 f"direction 'increasing' or 'decreasing'")
            if self.midpoint is None or not math.isfinite(self.midpoint):
                raise ValueError(f"objective '{self.name}': goal=sigmoid needs a finite midpoint")
            if self.width is None or not math.isfinite(self.width) or self.width <= 0:
                raise ValueError(f"objective '{self.name}': goal=sigmoid needs width > 0")
        elif self.goal == 'band':
            if self.low is None or not math.isfinite(self.low):
                raise ValueError(f"objective '{self.name}': goal=band needs a finite low")
            if self.high is None or not math.isfinite(self.high):
                raise ValueError(f"objective '{self.name}': goal=band needs a finite high")
            if self.high <= self.low:
                raise ValueError(f"objective '{self.name}': goal=band needs high > low "
                                 f"(got low={self.low}, high={self.high})")
            if self.edge_width is None or not math.isfinite(self.edge_width) \
                    or self.edge_width <= 0:
                raise ValueError(f"objective '{self.name}': goal=band needs edge_width > 0")
        return self

    @field_validator('ad')
    @classmethod
    def _check_ad(cls, v):
        if v not in ('off', 'hard', 'soft'):
            raise ValueError("ad must be 'off', 'hard', or 'soft'")
        return v

    @field_validator('scaffold_mode')
    @classmethod
    def _check_scaffold_mode(cls, v):
        allowed = ('exact', 'generic', 'similarity', 'overlap', 'binary')
        if v not in allowed:
            raise ValueError(f"scaffold_mode must be one of {allowed}")
        return v

    @field_validator('scaffold_type')
    @classmethod
    def _check_scaffold_type(cls, v):
        if v not in ('murcko', 'brics', 'combined'):
            raise ValueError("scaffold_type must be 'murcko', 'brics', or 'combined'")
        return v

    def ad_mode(self) -> str:
        """Effective AD mode (back-compat: require_in_domain implies 'hard')."""
        if self.ad != 'off':
            return self.ad
        return 'hard' if self.require_in_domain else 'off'


class RLOptimizationConfig(BaseModel):
    """RL hyperparameters (REINVENT-style policy gradient by default)."""
    algorithm: str = 'reinvent'      # reinvent | reinforce
    sigma: float = 60.0              # reward scaling in the REINVENT augmented likelihood
    steps: int = 300
    batch_size: int = 64
    learning_rate: float = 1e-4
    temperature: float = 1.0
    top_k: int = 0
    top_p: float = 1.0
    max_length: Optional[int] = None  # defaults to model.max_seq_length
    log_every: int = 10
    save_every: int = 50


class RLConfig(BaseModel):
    """Complete Stage-2 RL specification (loaded from an objectives YAML)."""
    constraints: List[ConstraintSpec] = Field(default_factory=list)
    elements_allowed: Optional[List[str]] = None
    no_radicals: bool = True
    invalid_reward: float = 0.0       # reward for invalid / constraint-violating molecules
    objectives: List[ObjectiveSpec] = Field(default_factory=list)
    optimization: RLOptimizationConfig = RLOptimizationConfig()
    # Fingerprint/metric for source='rag' similarity (Stage-3 homing). YAML-editable;
    # defaults to ECFP4 + Tanimoto (what we've used so far). CLI flags can override.
    rag_fingerprint: EmbeddingConfig = Field(default_factory=EmbeddingConfig)


class SplitRatios(BaseModel):
    """Train/val/test split ratios."""
    train: float = 0.8
    val: float = 0.1
    test: float = 0.1

    @field_validator('train', 'val', 'test')
    @classmethod
    def validate_ratio(cls, v):
        if not 0 <= v <= 1:
            raise ValueError('Split ratios must be between 0 and 1')
        return v


class TrainingConfig(BaseModel):
    """Training configuration."""
    seed: int = 42
    split_ratios: SplitRatios = SplitRatios()
    stratify_by: str = 'scaffold'
    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    epochs: int = 50
    batch_size: int = 64
    gradient_clip: float = 1.0
    use_amp: bool = True
    gradient_accumulation_steps: int = 1
    warmup_steps: int = 1000
    checkpoint_dir: str = './checkpoints'
    log_every_n_steps: int = 100
    eval_every_n_steps: int = 500
    # LR schedule after warmup (B1). 'flat' = today's behaviour (constant after
    # warmup, no regression). 'cosine'/'linear' decay from 1.0 toward lr_min_ratio
    # over lr_decay_steps optimizer steps AFTER warmup, then hold the floor.
    lr_schedule: str = 'flat'            # 'flat' | 'cosine' | 'linear'
    lr_decay_steps: int = 0              # horizon (optimizer steps) after warmup; 0 = no decay
    lr_min_ratio: float = 0.0           # LR floor as a fraction of the base LR
    max_updates: int = 0                 # HARD optimizer-step cap (0 = off); stops mid-epoch


# ============================================================================
# Root Config
# ============================================================================

class ChemikerConfig(BaseModel):
    """Complete configuration for the Chemiker system."""
    data: DataConfig = DataConfig()
    standardization: StandardizationConfig = StandardizationConfig()
    filters: FilterConfig = FilterConfig()
    representations: RepresentationConfig = RepresentationConfig()
    augmentation: AugmentationConfig = AugmentationConfig()
    logging: LoggingConfig = LoggingConfig()
    databases: DatabaseConfig = DatabaseConfig()
    model: ModelConfig = ModelConfig()
    generation: GenerationConfig = GenerationConfig()
    training: TrainingConfig = TrainingConfig()
    embedding: EmbeddingConfig = EmbeddingConfig()
    rag: RAGConfig = RAGConfig()
    jaqpot: JaqpotConfig = JaqpotConfig()


# ============================================================================
# Configuration Loading and Management
# ============================================================================

def load_config(config_path: str | Path) -> ChemikerConfig:
    """
    Load configuration from YAML file and validate.

    Args:
        config_path: Path to configuration YAML file

    Returns:
        Validated ChemikerConfig object
    """
    config_path = Path(config_path)

    if not config_path.exists():
        raise FileNotFoundError(f'Configuration file not found: {config_path}')

    try:
        with open(config_path, 'r') as f:
            config_dict = yaml.safe_load(f)

        config = ChemikerConfig(**config_dict)
        logger.info(f'Loaded configuration from {config_path}')
        return config

    except Exception as e:
        logger.error(f'Failed to load configuration: {e}')
        raise ValueError(f'Invalid configuration file: {e}')


def load_rl_config(config_path: str | Path) -> RLConfig:
    """Load a Stage-2 RL objectives/constraints YAML into an RLConfig."""
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f'RL config not found: {config_path}')
    with open(config_path, 'r') as f:
        d = yaml.safe_load(f) or {}
    cfg = RLConfig(**d)
    logger.info(f'Loaded RL config from {config_path}: '
                f'{len(cfg.objectives)} objectives, {len(cfg.constraints)} constraints')
    return cfg


def save_config(config: ChemikerConfig, output_path: str | Path) -> None:
    """Save configuration to YAML file."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    config_dict = config.model_dump()

    with open(output_path, 'w') as f:
        yaml.dump(config_dict, f, default_flow_style=False, sort_keys=False)

    logger.info(f'Configuration saved to {output_path}')


def setup_logging(config: LoggingConfig) -> None:
    """Setup logging with loguru based on configuration."""
    logger.remove()

    logger.add(
        sys.stderr,
        format=config.format,
        level=config.level,
        colorize=config.colorize
    )

    log_file = Path(config.log_file)
    log_file.parent.mkdir(parents=True, exist_ok=True)

    logger.add(
        log_file,
        format=config.format,
        level=config.level,
        rotation=config.rotation,
        retention=config.retention,
        compression='zip'
    )

    logger.info('Logging configured successfully')


def create_directories(config: ChemikerConfig) -> None:
    """Create necessary directories from configuration."""
    directories = [
        config.data.cache_dir,
        config.data.processed_dir,
        config.data.raw_dir,
        config.training.checkpoint_dir,
        Path(config.logging.log_file).parent,
    ]

    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        logger.debug(f'Created directory: {directory}')


def initialize(config_path: str | Path = 'config/default_config.yaml') -> ChemikerConfig:
    """
    Initialize the system: load config, setup logging, create directories.

    Args:
        config_path: Path to configuration file

    Returns:
        Loaded and validated configuration
    """
    config = load_config(config_path)
    setup_logging(config.logging)
    create_directories(config)
    logger.info('Chemiker system initialized successfully')
    return config

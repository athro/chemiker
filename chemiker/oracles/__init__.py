"""
Property / QSAR oracles for scoring molecules (Stage-2 RL reward objectives).

Currently provides Jaqpot credential resolution + availability checks. RDKit and
remote QSAR oracle implementations are added in the RL stage.
"""

from chemiker.oracles.base import BaseOracle, RDKitOracle
from chemiker.oracles.jaqpot_oracle import JaqpotOracle
from chemiker.oracles.jaqpot import (
    JaqpotCredentials,
    resolve_credentials,
    credentials_present,
    jaqpotpy_installed,
    jaqpot_available,
    require_credentials,
    status,
)

__all__ = [
    'BaseOracle',
    'RDKitOracle',
    'JaqpotOracle',
    'JaqpotCredentials',
    'resolve_credentials',
    'credentials_present',
    'jaqpotpy_installed',
    'jaqpot_available',
    'require_credentials',
    'status',
]

"""
Optional Jaqpot QSAR oracle support.

Jaqpot (NTUA, Sarimveis group) serves QSAR models that can act as reward
objectives in the Stage-2 RL fine-tuning. This module:

  * resolves credentials from a location configured in YAML (JaqpotConfig),
  * reports availability (config enabled + credentials present + jaqpotpy installed),

without ever logging secret values. jaqpotpy is an OPTIONAL dependency
(`pip install chemiker[jaqpot]`); nothing here imports it at module load.
"""

import importlib.util
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from loguru import logger

from chemiker.config import JaqpotConfig


@dataclass
class JaqpotCredentials:
    """Resolved Jaqpot client credentials. `repr` hides secret values."""
    client_key: str = field(repr=False)
    client_secret: str = field(repr=False)
    base_url: Optional[str] = None


def _resolve_path(credentials_dir: str, name: str) -> Path:
    """A filename is taken relative to credentials_dir unless it is absolute."""
    p = Path(name).expanduser()
    if p.is_absolute():
        return p
    return Path(credentials_dir).expanduser() / name


def _read_secret(path: Path) -> Optional[str]:
    try:
        s = path.read_text().strip()
        return s or None
    except OSError:
        return None


def resolve_credentials(cfg: JaqpotConfig) -> Optional[JaqpotCredentials]:
    """
    Load Jaqpot credentials from the YAML-configured location.

    Returns None (does not raise) if either file is missing/empty, so callers can
    treat Jaqpot as optional.
    """
    key_path = _resolve_path(cfg.credentials_dir, cfg.client_key_file)
    sec_path = _resolve_path(cfg.credentials_dir, cfg.client_secret_file)
    key = _read_secret(key_path)
    sec = _read_secret(sec_path)
    if not key or not sec:
        logger.debug(
            f'Jaqpot credentials incomplete: '
            f'{key_path} present={key is not None}, '
            f'{sec_path} present={sec is not None}'
        )
        return None
    return JaqpotCredentials(client_key=key, client_secret=sec, base_url=cfg.base_url)


def credentials_present(cfg: JaqpotConfig) -> bool:
    """True if both credential files exist and are non-empty."""
    return resolve_credentials(cfg) is not None


def jaqpotpy_installed() -> bool:
    """True if the optional `jaqpotpy` client library is importable."""
    return importlib.util.find_spec('jaqpotpy') is not None


def jaqpot_available(cfg: JaqpotConfig) -> bool:
    """Usable only if enabled in config AND credentials exist AND jaqpotpy installed."""
    return bool(cfg.enabled) and credentials_present(cfg) and jaqpotpy_installed()


def require_credentials(cfg: JaqpotConfig) -> JaqpotCredentials:
    """
    Resolve credentials or raise a clear, actionable error. Use this from code
    paths that genuinely need Jaqpot (e.g. a JaqpotOracle).
    """
    if not jaqpotpy_installed():
        raise RuntimeError(
            'jaqpotpy is not installed. Install with: pip install chemiker[jaqpot]'
        )
    creds = resolve_credentials(cfg)
    if creds is None:
        key_path = _resolve_path(cfg.credentials_dir, cfg.client_key_file)
        sec_path = _resolve_path(cfg.credentials_dir, cfg.client_secret_file)
        raise FileNotFoundError(
            f'Jaqpot credentials not found. Expected:\n  {key_path}\n  {sec_path}\n'
            f'Set jaqpot.credentials_dir / client_key_file / client_secret_file in the config.'
        )
    return creds


def status(cfg: JaqpotConfig) -> dict:
    """Human-readable availability report (NO secret values)."""
    creds = resolve_credentials(cfg)
    return {
        'enabled': bool(cfg.enabled),
        'credentials_dir': str(Path(cfg.credentials_dir).expanduser()),
        'client_key_file': str(_resolve_path(cfg.credentials_dir, cfg.client_key_file)),
        'client_secret_file': str(_resolve_path(cfg.credentials_dir, cfg.client_secret_file)),
        'credentials_found': creds is not None,
        'jaqpotpy_installed': jaqpotpy_installed(),
        'available': jaqpot_available(cfg),
    }

"""
JaqpotOracle — Jaqpot QSAR predictions as RL objectives.

Two modes:
  * 'offline' (DEFAULT): download the model once via jaqpotpy and run it locally
    as ONNX (jaqpot.predict_offline). Fast, no per-call network — best for RL.
  * 'online': call the hosted model via JaqpotApiClient.predict_sync.

Model metadata (the SMILES input-feature key, default output feature) is read once
from JaqpotApiClient.get_model_summary. A value is extracted from each response row
via a configurable output_key (dotted paths into jaqpotMetadata supported, e.g.
'jaqpotMetadata.probabilities.1'), else the model's first dependent feature.

Jaqpot is OPTIONAL: SDK imports are lazy; a client can be injected for testing.

NOTE: QSAR-Toolbox GUID models (VEGA etc.) are server-side integrations — they are
neither downloadable nor (currently) predictable: the qsartoolbox_*_predict_sync
endpoints fail server-side for all models/molecules. Only regular (ONNX/torch)
model IDs work here.
"""

import logging
from typing import Any, Dict, List, Optional

from loguru import logger

from chemiker.config import JaqpotConfig
from chemiker.oracles.jaqpot import require_credentials


def _ensure_py314_logging_compat() -> None:
    """jaqpotpy's vendored colorlog calls logging._acquireLock, removed in 3.14."""
    if not hasattr(logging, '_acquireLock') and hasattr(logging, '_lock'):
        logging._acquireLock = logging._lock.acquire      # type: ignore[attr-defined]
        logging._releaseLock = logging._lock.release      # type: ignore[attr-defined]


_ensure_py314_logging_compat()

_META_KEYS = {'jaqpotmetadata', 'jaqpotrowid', 'metadata', 'adresults', 'doa', 'ad'}


def _to_float(v: Any) -> Optional[float]:
    if isinstance(v, bool):
        return float(v)
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, (list, tuple)) and v:
        return _to_float(v[0])
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _dig(d: Any, dotted: str) -> Any:
    """Resolve a dotted path; tolerant of int vs str dict keys (offline vs online)."""
    cur = d
    for part in dotted.split('.'):
        if not isinstance(cur, dict):
            return None
        if part in cur:
            cur = cur[part]
        else:
            try:
                cur = cur[int(part)]
            except (KeyError, ValueError):
                return None
        if cur is None:
            return None
    return cur


def _extract(row: Any, output_key: Optional[str], default_key: Optional[str]) -> Optional[float]:
    if hasattr(row, 'model_dump'):
        row = row.model_dump()
    if not isinstance(row, dict):
        return _to_float(row)
    if output_key:
        if '.' in output_key:
            return _to_float(_dig(row, output_key))
        if output_key in row:
            return _to_float(row[output_key])
        return _to_float((row.get('jaqpotMetadata') or {}).get(output_key))
    if default_key and default_key in row:
        return _to_float(row[default_key])
    for k, v in row.items():                       # fallback: first numeric, non-metadata
        if str(k).lower() in _META_KEYS:
            continue
        f = _to_float(v)
        if f is not None:
            return f
    return None


def _method_confidence(method: dict) -> Optional[float]:
    """Continuous in-domain confidence in [0,1] for one DoA method, if derivable."""
    if not isinstance(method, dict):
        return None
    # Bounding-box style: a fraction/percentage of features out of range.
    if 'outOfDoaPercentage' in method:
        p = _to_float(method['outOfDoaPercentage'])
        if p is not None:
            frac = p / 100.0 if p > 1.0 else p      # tolerate percent (0-100) or fraction (0-1)
            return max(0.0, min(1.0, 1.0 - frac))
    # Leverage / distance style: in-domain if value <= threshold, else decays.
    val = method.get('leverage', method.get('value', method.get('distance')))
    thr = method.get('hStar', method.get('h_star', method.get('threshold')))
    val, thr = _to_float(val), _to_float(thr)
    if val is not None and thr is not None and thr > 0:
        return 1.0 if val <= thr else max(0.0, min(1.0, thr / val))
    # Only a boolean available.
    if 'inDoa' in method:
        return 1.0 if method['inDoa'] else 0.0
    return None


def _extract_ad(row: Any) -> Dict[str, Optional[float]]:
    """Return {'in_domain': bool|None, 'confidence': float|None} from a response row."""
    if hasattr(row, 'model_dump'):
        row = row.model_dump()
    out: Dict[str, Optional[float]] = {'in_domain': None, 'confidence': None}
    if not isinstance(row, dict):
        return out
    doa = (row.get('jaqpotMetadata') or {}).get('doa') or {}
    if not isinstance(doa, dict):
        return out
    if 'majorityVoting' in doa:
        out['in_domain'] = bool(doa['majorityVoting'])
    confs = []
    for k, v in doa.items():
        if k == 'majorityVoting':
            continue
        c = _method_confidence(v)
        if c is not None:
            confs.append(c)
        if out['in_domain'] is None and isinstance(v, dict) and 'inDoa' in v:
            out['in_domain'] = bool(v['inDoa'])
    if confs:
        out['confidence'] = min(confs)              # most conservative across methods
    if out['in_domain'] is None and out['confidence'] is not None:
        out['in_domain'] = out['confidence'] >= 0.5
    return out


def _feat_attr(f, name):
    return f.get(name) if isinstance(f, dict) else getattr(f, name, None)


class JaqpotOracle:
    """Scores molecules with Jaqpot models (offline ONNX by default)."""

    def __init__(self, cfg: JaqpotConfig, mode: str = 'offline', client: Optional[Any] = None):
        if mode not in ('offline', 'online'):
            raise ValueError("mode must be 'offline' or 'online'")
        self.cfg = cfg
        self.mode = mode
        self._summaries: Dict[int, Any] = {}
        self._models: Dict[int, Any] = {}          # offline OfflineModelData cache
        self._cache: Dict[tuple, Optional[float]] = {}

        if client is not None:
            self._meta = client                    # injected (tests): one object for all calls
            self._pred = client
        else:
            creds = require_credentials(cfg)
            from jaqpot_python_sdk import JaqpotApiClient
            kw = dict(api_key=creds.client_key, api_secret=creds.client_secret)
            if cfg.base_url:
                kw['base_url'] = cfg.base_url
            self._meta = JaqpotApiClient(**kw)      # metadata + online predict
            if mode == 'offline':
                import jaqpotpy
                jkw = dict(api_key=creds.client_key, api_secret=creds.client_secret)
                if cfg.base_url:
                    jkw['base_url'] = cfg.base_url
                self._pred = jaqpotpy.Jaqpot(**jkw)  # download + predict_offline
            else:
                self._pred = self._meta
            logger.info(f'JaqpotOracle: authenticated (mode={mode})')

    # ---- model metadata ----
    def _summary(self, model_id) -> Any:
        mid = int(model_id)
        if mid not in self._summaries:
            self._summaries[mid] = self._meta.get_model_summary(mid)
        return self._summaries[mid]

    def _features(self, summary, kind):
        return summary.get(kind) if isinstance(summary, dict) else getattr(summary, kind, None)

    def input_key(self, model_id, override: Optional[str] = None) -> str:
        if override:
            return override
        feats = self._features(self._summary(model_id), 'independentFeatures') or []
        for f in feats:                            # prefer the SMILES-typed feature
            if str(_feat_attr(f, 'feature_type')).upper().endswith('SMILES'):
                return _feat_attr(f, 'key')
        return _feat_attr(feats[0], 'key')

    def default_output_key(self, model_id) -> Optional[str]:
        dep = self._features(self._summary(model_id), 'dependentFeatures') or []
        return _feat_attr(dep[0], 'key') if dep else None

    def _offline_model(self, model_id):
        mid = int(model_id)
        if mid not in self._models:
            logger.info(f'Downloading Jaqpot model {mid} for offline use (cached) ...')
            self._models[mid] = self._pred.download_model(mid)
        return self._models[mid]

    # ---- prediction ----
    def _raw_predict(self, model_id, rows: List[dict]):
        if self.mode == 'offline':
            resp = self._pred.predict_offline(self._offline_model(model_id), rows)
            preds = getattr(resp, 'predictions', resp)
        else:
            preds = self._pred.predict_sync(int(model_id), rows)
        return preds if isinstance(preds, (list, tuple)) else [preds]

    def predict_batch_doa(self, model_id, smiles_list: List[str],
                          output_key: Optional[str] = None,
                          input_key: Optional[str] = None):
        """
        Like predict_batch but returns (value, ad) tuples, where ad is
        {'in_domain': bool|None, 'confidence': float|None} for the molecule.
        """
        empty = {'in_domain': None, 'confidence': None}
        if not smiles_list:
            return []
        ikey = self.input_key(model_id, input_key)
        rows = [{ikey: s} for s in smiles_list]
        try:
            preds = self._raw_predict(model_id, rows)
        except Exception as e:
            logger.debug(f'Jaqpot predict failed (model {model_id}, mode={self.mode}): {e}')
            return [(None, dict(empty))] * len(smiles_list)
        dkey = None if output_key else self.default_output_key(model_id)
        out = [(_extract(row, output_key, dkey), _extract_ad(row)) for row in preds]
        if len(out) != len(smiles_list):           # defensive about row alignment
            out = (out + [(None, dict(empty))] * len(smiles_list))[:len(smiles_list)]
        return out

    def predict_batch(self, model_id, smiles_list: List[str],
                      output_key: Optional[str] = None,
                      input_key: Optional[str] = None) -> List[Optional[float]]:
        return [v for v, _ in self.predict_batch_doa(model_id, smiles_list, output_key, input_key)]

    def predict(self, model_id, smiles: str,
                output_key: Optional[str] = None,
                input_key: Optional[str] = None) -> Optional[float]:
        if model_id is None:
            raise ValueError('Jaqpot objective requires a model_id')
        ck = (str(model_id), smiles, output_key)
        if ck in self._cache:
            return self._cache[ck]
        val = self.predict_batch(model_id, [smiles], output_key, input_key)[0]
        self._cache[ck] = val
        return val

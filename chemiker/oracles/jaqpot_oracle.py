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

NOTE: QSAR-Toolbox GUID models (VEGA etc.) are NOT supported by THIS oracle in
either mode, and that is a property of this code, not of the service. They are
server-side integrations reached through dedicated SDK endpoints
(JaqpotApiClient.qsartoolbox_*_predict_sync) which take a QSAR-Toolbox GUID
alongside the SMILES. This oracle has no offline path for them (they are not
downloadable as ONNX/torch), and its online path calls the generic predict_sync
with a plain {input_key: smiles} row rather than the GUID-based request those
integrations require. Use regular (ONNX/torch) model IDs here.

Separately, on the SERVICE side: the qsartoolbox_*_predict_sync endpoints were
reported working on 2026-09-03 (e.g. the VEGA Bee acute-toxicity KNN-IRFMN model
returning a prediction with a domain flag and reliability class), superseding an
older note here that called them broken for all models. They are slow and hard
rate-limited (tens of seconds per molecule, one molecule per call, HTTP 429), so
even once wired up they suit a final-gate or distillation-target role, never the
inline RL loop. Wiring them up is unimplemented work, not a config switch.
"""

import logging
import pickle
import time
from pathlib import Path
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

    def __init__(self, cfg: JaqpotConfig, mode: str = 'offline', client: Optional[Any] = None,
                 cache_dir: Optional[str] = 'data/cache/jaqpot'):
        if mode not in ('offline', 'online'):
            raise ValueError("mode must be 'offline' or 'online'")
        self.cfg = cfg
        self.mode = mode
        self.max_request = 100                      # Jaqpot caps inputs at 100 rows/call
        # Persistent on-disk cache of downloaded models -> after the first download a
        # model is reused forever with NO API calls (no more rate limits).
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self._summaries: Dict[int, Any] = {}
        self._models: Dict[int, Any] = {}          # in-memory OfflineModelData cache
        self._cache: Dict[tuple, Optional[float]] = {}

        if client is not None:
            self._meta = client                    # injected (tests): one object for all calls
            self._pred = client
            self.cache_dir = None                  # no disk cache with an injected client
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

        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    # ---- model metadata ----
    def _summary(self, model_id) -> Any:
        mid = int(model_id)
        if mid not in self._summaries:
            try:
                self._summaries[mid] = self._meta.get_model_summary(mid)
            except Exception as e:
                logger.warning(f'Jaqpot model {mid} summary failed: {e}')
                self._summaries[mid] = None       # negative-cache; don't re-hit API
        return self._summaries[mid]

    def _features(self, summary, kind):
        return summary.get(kind) if isinstance(summary, dict) else getattr(summary, kind, None)

    def _md_features(self, md, kind):
        """Features from a cached OfflineModelData's metadata (offline mode)."""
        mm = getattr(md, 'model_metadata', None)
        d = mm if isinstance(mm, dict) else (mm.to_dict() if hasattr(mm, 'to_dict') else None)
        if isinstance(d, dict):
            return d.get(kind) or []
        return getattr(mm, kind, None) or []

    def _model_features(self, model_id, kind):
        """Feature list for a model, derived offline (no API) with summary fallback."""
        if self.mode == 'offline':
            feats = self._md_features(self._offline_model(model_id), kind)
            if feats:
                return feats
        return self._features(self._summary(model_id), kind) or []

    def input_key(self, model_id, override: Optional[str] = None) -> str:
        if override:
            return override
        feats = self._model_features(model_id, 'independentFeatures')
        for f in feats:                            # prefer the SMILES-typed feature
            ftype = _feat_attr(f, 'feature_type') or _feat_attr(f, 'featureType')
            if str(ftype).upper().endswith('SMILES'):
                return _feat_attr(f, 'key')
        return _feat_attr(feats[0], 'key') if feats else 'SMILES'

    def default_output_key(self, model_id) -> Optional[str]:
        dep = self._model_features(model_id, 'dependentFeatures')
        return _feat_attr(dep[0], 'key') if dep else None

    def _download_with_backoff(self, mid, retries=4, delay=5):
        """Download a model, backing off on HTTP 429 (rate limit)."""
        for attempt in range(retries):
            try:
                logger.info(f'Downloading Jaqpot model {mid} (one-time) ...')
                return self._pred.download_model(mid)
            except Exception as e:
                if '429' in str(e) and attempt < retries - 1:
                    logger.warning(f'Jaqpot 429 on model {mid}; backing off {delay}s')
                    time.sleep(delay)
                    delay *= 2
                    continue
                logger.warning(f'Jaqpot model {mid} download failed: {e}')
                return None
        return None

    def _offline_model(self, model_id):
        mid = int(model_id)
        if mid in self._models:
            if self._models[mid] is None:
                raise RuntimeError(f'Jaqpot model {mid} unavailable')
            return self._models[mid]

        # 1) persistent disk cache -> no API call at all
        pkl = (self.cache_dir / f'{mid}.pkl') if self.cache_dir else None
        if pkl and pkl.exists():
            try:
                with open(pkl, 'rb') as f:
                    self._models[mid] = pickle.load(f)
                logger.info(f'Loaded Jaqpot model {mid} from disk cache ({pkl})')
                return self._models[mid]
            except Exception as e:
                logger.warning(f'Jaqpot disk cache load failed for {mid}: {e}')

        # 2) download once (with backoff), then persist
        md = self._download_with_backoff(mid)
        self._models[mid] = md                     # caches None on failure (no cascade)
        if md is None:
            raise RuntimeError(f'Jaqpot model {mid} unavailable')
        if pkl:
            try:
                with open(pkl, 'wb') as f:
                    pickle.dump(md, f)
                logger.info(f'Cached Jaqpot model {mid} to disk ({pkl})')
            except Exception as e:
                logger.warning(f'Jaqpot disk cache write failed for {mid}: {e}')
        return md

    def ensure_cached(self, model_id) -> bool:
        """Download+cache a model to disk if not already present. Returns success."""
        try:
            self._offline_model(model_id)
            return True
        except Exception:
            return False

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

        Requests are chunked to self.max_request (Jaqpot rejects >100 rows/call),
        so any caller batch size works.
        """
        if not smiles_list:
            return []
        out = []
        for i in range(0, len(smiles_list), self.max_request):
            out.extend(self._predict_chunk_doa(
                model_id, smiles_list[i:i + self.max_request], output_key, input_key))
        return out

    def _predict_chunk_doa(self, model_id, smiles_list, output_key, input_key):
        empty = {'in_domain': None, 'confidence': None}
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

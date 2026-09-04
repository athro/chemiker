#!/usr/bin/env python3
"""
List / search Jaqpot models available to your account via the API (instead of word files).

Three things it can do:
  * list shared models (id, name, type)                        [default]
  * sweep the whole catalog with a keyword search (--search)   robust, paginated
  * print a detailed summary for given model IDs               (--summary)

Optionally writes the resulting model list to CSV (--out).

Examples:
    python scripts/list_jaqpot_models.py
    python scripts/list_jaqpot_models.py --search toxicity
    python scripts/list_jaqpot_models.py --search "" --out data/background/jaqpot/catalog.csv
    python scripts/list_jaqpot_models.py --summary 6 2082 --out data/background/jaqpot/models.csv
"""

import argparse
import csv
import json
from pathlib import Path

# Import applies the Python-3.14 logging shim before jaqpot_python_sdk is imported.
import chemiker.oracles.jaqpot_oracle  # noqa: F401
from chemiker.config import JaqpotConfig
from chemiker.oracles.jaqpot import require_credentials


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--search', default=None, metavar='QUERY',
                   help='Sweep the catalog with a keyword query (use "" for everything) '
                        'instead of listing only shared models')
    p.add_argument('--size', type=int, default=200,
                   help='Page size (shared-model list, and per-page for --search)')
    p.add_argument('--max-pages', type=int, default=None,
                   help='Cap the number of pages fetched during a --search sweep')
    p.add_argument('--summary', type=int, nargs='*', default=[],
                   help='Model IDs to print a detailed summary for')
    p.add_argument('--out', default=None, help='Optional CSV path for the model list')
    return p.parse_args()


def _attr(o, name, default=None):
    if isinstance(o, dict):
        return o.get(name, default)
    return getattr(o, name, default)


def _row_from_item(m):
    """id/name/type from a raw JSON dict or an SDK model object; None on any failure."""
    try:
        mid = _attr(m, 'id')
        name = _attr(m, 'name')
        mtype = _attr(m, 'type')
        # `type` may be a ModelType enum-like object; str() gives a stable label.
        return {'id': mid, 'type': str(mtype), 'name': name}
    except Exception:
        return None


def search_models(cli, query, size=200, max_pages=None):
    """
    Paginated, per-item-robust sweep of the Jaqpot model catalog.

    Uses the SDK's raw (``*_without_preload_content``) response and parses the
    JSON ourselves, so a single record that would fail the SDK's pydantic
    validation -- e.g. QSAR-Toolbox catalog models whose descriptions exceed the
    schema's length limit -- is skipped instead of aborting the entire sweep.

    Falls back to the high-level ``cli.search_models`` (which validates every
    record and may therefore raise on a bad one) only if the raw path is
    unavailable on this SDK version.

    Returns (rows, skipped) where rows is a list of {'id','type','name'} dicts.
    """
    rows, skipped = [], 0

    # --- preferred: raw response, parsed per item so one bad record can't abort us ---
    model_api = None
    try:
        from jaqpot_api_client import ModelApi  # lazy: keep --help import-free
        model_api = ModelApi(cli.http_client)
    except Exception:
        model_api = None

    if model_api is not None and hasattr(model_api, 'search_models_without_preload_content'):
        page = 0
        while True:
            resp = model_api.search_models_without_preload_content(
                query=query, page=page, size=size)
            status = getattr(resp, 'status', 200)
            if status is not None and status >= 300:
                raise RuntimeError(f'search_models HTTP {status}')
            raw = resp.read() if hasattr(resp, 'read') else getattr(resp, 'data', b'')
            if isinstance(raw, (bytes, bytearray)):
                raw = raw.decode('utf-8')
            data = json.loads(raw) if raw else {}
            content = data.get('content') or []
            for m in content:
                row = _row_from_item(m)
                if row is None:
                    skipped += 1
                    continue
                rows.append(row)
            total_pages = data.get('totalPages')
            page += 1
            if not content:
                break
            if total_pages is not None and page >= total_pages:
                break
            if max_pages is not None and page >= max_pages:
                break
        return rows, skipped

    # --- fallback: high-level API (validates every record; may raise on a bad one) ---
    page = 0
    while True:
        res = cli.search_models(query=query, page=page, size=size)
        content = _attr(res, 'content', res) or []
        for m in content:
            row = _row_from_item(m)
            if row is None:
                skipped += 1
                continue
            rows.append(row)
        total_pages = _attr(res, 'totalPages')
        page += 1
        if not content:
            break
        if total_pages is not None and page >= total_pages:
            break
        if max_pages is not None and page >= max_pages:
            break
    return rows, skipped


def list_shared_models(cli, size):
    """Legacy path: list shared models. Returns rows (may be empty on SDK errors)."""
    rows = []
    try:
        res = cli.get_shared_models(size=size)
        items = _attr(res, 'content', res) or []
        for m in items:
            row = _row_from_item(m)
            if row is not None:
                rows.append(row)
        print(f'  ({len(items)} models)')
    except Exception as e:
        # SDK pydantic validation can choke on very long descriptions (QSAR-Toolbox models).
        print(f'  ERROR listing shared models: {type(e).__name__}: {str(e)[:200]}')
        print('  (tip: some QSAR-Toolbox catalog models exceed the SDK description limit;'
              ' try --search which parses records individually)')
    return rows


def main():
    args = parse_args()
    from jaqpot_python_sdk import JaqpotApiClient

    creds = require_credentials(JaqpotConfig(enabled=True))
    cli = JaqpotApiClient(api_key=creds.client_key, api_secret=creds.client_secret)

    rows = []
    if args.search is not None:
        print(f'=== Search sweep (query={args.search!r}) ===')
        rows, skipped = search_models(
            cli, args.search, size=args.size, max_pages=args.max_pages)
        for r in rows:
            print(f'  {str(r["id"]):>6}  {r["type"]:<16}  {r["name"]}')
        print(f'  ({len(rows)} models'
              + (f', {skipped} skipped (unparseable records)' if skipped else '') + ')')
    else:
        print('=== Shared models ===')
        rows = list_shared_models(cli, args.size)
        for r in rows:
            print(f'  {str(r["id"]):>6}  {r["type"]:<16}  {r["name"]}')

    for mid in args.summary:
        print(f'\n=== Model {mid} ===')
        try:
            s = cli.get_model_summary(mid)
            print('  name:', _attr(s, 'name'))
            inp = _attr(s, 'independentFeatures') or []
            dep = _attr(s, 'dependentFeatures') or []
            print('  input features :', [(_attr(f, 'key'), str(_attr(f, 'feature_type'))) for f in inp])
            print('  output features:', [(_attr(f, 'key'), str(_attr(f, 'feature_type'))) for f in dep])
        except Exception as e:
            print(f'  ERROR: {type(e).__name__}: {str(e)[:200]}')

    if args.out and rows:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=['id', 'type', 'name'])
            w.writeheader()
            w.writerows(rows)
        print(f'\nWrote {len(rows)} models -> {out}')


if __name__ == '__main__':
    main()

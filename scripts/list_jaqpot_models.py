#!/usr/bin/env python3
"""
List Jaqpot models available to your account via the API (instead of word files).

Lists shared models (id, name, type) and, for given model IDs, prints a summary.
Optionally writes the catalog to CSV.

Examples:
    python scripts/list_jaqpot_models.py
    python scripts/list_jaqpot_models.py --summary 6 2082 --out data/background/jaqpot/models.csv
"""

import argparse
import csv
from pathlib import Path

# Import applies the Python-3.14 logging shim before jaqpot_python_sdk is imported.
import chemiker.oracles.jaqpot_oracle  # noqa: F401
from chemiker.config import JaqpotConfig
from chemiker.oracles.jaqpot import require_credentials


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--size', type=int, default=200, help='Max shared models to fetch')
    p.add_argument('--summary', type=int, nargs='*', default=[],
                   help='Model IDs to print a detailed summary for')
    p.add_argument('--out', default=None, help='Optional CSV path for the shared-model list')
    p.add_argument('--search-query', default='',
                   help="Keyword(s) for the public search_models() sweep (blank = all public models)")
    p.add_argument('--search-size', type=int, default=100,
                   help='Public-search page size')
    p.add_argument('--no-search', action='store_true',
                   help='Skip the public search_models() sweep (only list org-shared models)')
    return p.parse_args()


def _attr(o, name, default=None):
    if isinstance(o, dict):
        return o.get(name, default)
    return getattr(o, name, default)


def _search_public_models(cli, query, page_size):
    """
    Sweep public models via search_models(), bypassing the SDK's pydantic layer.

    JaqpotApiClient.search_models() calls response.data.to_dict(), which builds
    ModelSummary objects; ModelSummary caps `description` at 50k chars and raises
    ValidationError on QSAR-Toolbox catalogue entries -> ~130 public models are
    hidden. We call ModelApi.search_models_without_preload_content() and parse the
    RAW JSON instead, so long descriptions never trip validation.

    Returns (rows, warnings). Each row: {id, type, name}.
    """
    import json
    from jaqpot_api_client.api.model_api import ModelApi

    model_api = ModelApi(cli.http_client)
    rows, warnings, seen = [], [], set()
    page = 0
    while True:
        try:
            resp = model_api.search_models_without_preload_content(
                query=query, page=page, size=page_size)
        except Exception as e:
            warnings.append(f'search page {page} failed: {type(e).__name__}: {str(e)[:150]}')
            break
        try:
            data = json.loads(resp.data)
        except Exception as e:
            warnings.append(f'search page {page} JSON parse failed: {type(e).__name__}')
            break
        content = data.get('content') or []
        for m in content:
            mid = m.get('id')
            if mid in seen:
                continue
            seen.add(mid)
            rows.append({'id': mid, 'type': str(m.get('type')), 'name': m.get('name')})
        total_pages = data.get('totalPages')
        page += 1
        if not content or total_pages is None or page >= total_pages:
            break
    return rows, warnings


def main():
    args = parse_args()
    from jaqpot_python_sdk import JaqpotApiClient

    creds = require_credentials(JaqpotConfig(enabled=True))
    cli = JaqpotApiClient(api_key=creds.client_key, api_secret=creds.client_secret)

    print('=== Shared models ===')
    rows = []
    try:
        res = cli.get_shared_models(size=args.size)
        items = _attr(res, 'content', res) or []
        for m in items:
            mid, name, mtype = _attr(m, 'id'), _attr(m, 'name'), _attr(m, 'type')
            print(f'  {str(mid):>6}  {str(mtype):<16}  {name}')
            rows.append({'id': mid, 'type': str(mtype), 'name': name})
        print(f'  ({len(items)} models)')
    except Exception as e:
        # SDK pydantic validation can choke on very long descriptions (QSAR-Toolbox models).
        print(f'  ERROR listing shared models: {type(e).__name__}: {str(e)[:200]}')
        print('  (tip: some QSAR-Toolbox catalog models exceed the SDK description limit)')

    # Public models via search_models() — the ~130 models get_shared_models() misses.
    if not args.no_search:
        print('\n=== Public (search) models ===')
        try:
            pub_rows, warnings = _search_public_models(cli, args.search_query, args.search_size)
            shared_ids = {r['id'] for r in rows}
            new_rows = [r for r in pub_rows if r['id'] not in shared_ids]
            for r in pub_rows:
                print(f"  {str(r['id']):>6}  {r['type']:<16}  {r['name']}")
            for w in warnings:
                print(f'  WARN: {w}')
            print(f'  ({len(pub_rows)} public models; {len(new_rows)} not already in shared)')
            rows.extend(new_rows)   # merge into the CSV output, de-duplicated by id
        except Exception as e:
            print(f'  ERROR in public search: {type(e).__name__}: {str(e)[:200]}')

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

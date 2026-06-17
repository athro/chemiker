#!/usr/bin/env python3
"""
Warm the persistent Jaqpot model cache: download each model ONCE to disk so all
future runs are fully offline (no API, no rate limits).

Idempotent — already-cached models are skipped, so if Jaqpot rate-limits you, just
re-run a few minutes later to fetch the rest. Cache lives in data/cache/jaqpot/.

Example (a small safety/eco panel):
    python scripts/cache_jaqpot_models.py 2082 2081 2045 2042 1928 --wait 30
        # 2082 skin reaction, 2081 carcinogenicity, 2045 algae pEC50,
        # 2042 fish pEC50, 1928 ready-biodegradability
"""

import argparse
import time
from pathlib import Path

from chemiker.config import JaqpotConfig
from chemiker.oracles.jaqpot_oracle import JaqpotOracle


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('model_ids', nargs='+', type=int, help='Jaqpot model IDs to cache')
    p.add_argument('--cache-dir', default='data/cache/jaqpot')
    p.add_argument('--wait', type=float, default=0.0,
                   help='Seconds to wait between downloads (avoid rate limit)')
    return p.parse_args()


def main():
    args = parse_args()
    oracle = JaqpotOracle(JaqpotConfig(enabled=True), cache_dir=args.cache_dir)
    cache = Path(args.cache_dir)
    cached, fetched, failed = [], [], []
    for mid in args.model_ids:
        if (cache / f'{mid}.pkl').exists():
            cached.append(mid); print(f'  {mid}: already cached'); continue
        ok = oracle.ensure_cached(mid)
        (fetched if ok else failed).append(mid)
        print(f'  {mid}: {"cached ✓" if ok else "FAILED (rate-limited? re-run later)"}')
        if ok and args.wait:
            time.sleep(args.wait)

    print(f'\nAlready cached: {cached}\nNewly fetched: {fetched}\nFailed: {failed}')
    if failed:
        print('Re-run the same command in a few minutes to fetch the failed ones.')


if __name__ == '__main__':
    main()

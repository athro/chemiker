#!/usr/bin/env python3
"""
Check whether the optional Jaqpot QSAR oracle is configured and usable.

Reads the jaqpot config (from --config or defaults), verifies the credential
files exist, and reports availability. Never prints secret values.

Example:
    python scripts/check_jaqpot.py --config config/default_config.yaml
"""

import argparse

from chemiker.config import load_config, JaqpotConfig
from chemiker import oracles


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', default=None,
                   help='YAML config path (defaults to built-in JaqpotConfig defaults)')
    p.add_argument('--enabled', action='store_true',
                   help='Force enabled=true for the check (ignore config value)')
    return p.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config).jaqpot if args.config else JaqpotConfig()
    if args.enabled:
        cfg = cfg.model_copy(update={'enabled': True})

    st = oracles.status(cfg)
    print('Jaqpot status')
    print('-' * 40)
    for k, v in st.items():
        print(f'  {k:22s}: {v}')

    if st['available']:
        print('\n=> Jaqpot is AVAILABLE.')
    elif not st['enabled']:
        print('\n=> Jaqpot is DISABLED in config (enabled: false). '
              'Credentials check still shown above.')
    elif not st['credentials_found']:
        print('\n=> Credentials NOT found at the configured location.')
    elif not st['jaqpotpy_installed']:
        print('\n=> jaqpotpy not installed. Install with: pip install chemiker[jaqpot]')


if __name__ == '__main__':
    main()

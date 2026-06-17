#!/usr/bin/env python3
"""
Download ZINC20 / ZINC22 2D SMILES tranches and build a clean, RDKit-canonical
SMILES corpus (`SMILES<TAB>ZINC_ID`) — directly usable by chemiker's
SmilesFileLoader / training scripts.

Two ways to choose what to download:
  1. --crawl       : walk an Apache directory index and discover tranche files.
                     Works great for ZINC20 (https://files.docking.org/2D/, predictable
                     2-letter dirs with 4-char tranche codes: MW, LogP, reactivity,
                     purchasability).
  2. --manifest F  : a text file of tranche URLs, one per line. This is the right path
                     for ZINC22 (huge): pick tranches in the CartBlanche22 tranche
                     browser (cartblanche22.docking.org), export the URL list, pass it here.

Each tranche file (.smi / .txt / optionally .gz) is downloaded, parsed (header
auto-detected), every SMILES is validated + canonicalized with RDKit (invalid dropped),
optionally de-duplicated, and appended to --out. Resumable via a sidecar .done file.

Examples
--------
# ZINC20: a small, in-stock, low-reactivity subset for this machine (sample 20 files, cap 200k mols)
python scripts/download_zinc.py --source zinc20 --crawl \
    --reactivity A --purchasability AB --sample-files 20 --limit 200000 \
    --out data/downloads/zinc20/zinc20_subset.smi

# ZINC22: from a tranche-browser manifest (handles .smi.gz + basic auth)
python scripts/download_zinc.py --source zinc22 --manifest zinc22_urls.txt \
    --user gpcr --password xtal --out data/downloads/zinc22/zinc22.smi
"""

import argparse
import base64
import gzip
import random
import re
import ssl
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Iterable, Iterator, List, Optional, Tuple

from rdkit import Chem
from rdkit import RDLogger

RDLogger.DisableLog('rdApp.*')  # silence RDKit parse warnings (we expect some)

ZINC20_2D_BASE = 'https://files.docking.org/2D/'
ZINC22_2D_BASE = 'https://files.docking.org/zinc22/2d/'


# --------------------------------------------------------------------------- HTTP
def _auth_header(user: Optional[str], password: Optional[str]) -> Optional[str]:
    if not user:
        return None
    tok = base64.b64encode(f'{user}:{password or ""}'.encode()).decode()
    return f'Basic {tok}'


def http_get(url: str, auth: Optional[str], insecure: bool,
             retries: int = 3, timeout: int = 120) -> bytes:
    ctx = None
    if insecure:
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
    last = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'chemiker-zinc/1.0'})
            if auth:
                req.add_header('Authorization', auth)
            with urllib.request.urlopen(req, timeout=timeout, context=ctx) as r:
                return r.read()
        except Exception as e:           # noqa: BLE001 - retry any transient error
            last = e
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f'GET failed after {retries} tries: {url} ({last})')


def list_links(url: str, auth, insecure) -> List[str]:
    html = http_get(url, auth, insecure).decode('utf-8', 'ignore')
    return re.findall(r'href="([^"?]+)"', html)


# ----------------------------------------------------------------- discovery
def crawl_zinc20(base: str, ext: str, dirs: Optional[List[str]],
                 code_re: Optional[re.Pattern], auth, insecure) -> List[str]:
    """Discover tranche file URLs under an Apache index (ZINC20-style)."""
    # Relative subdirectory links (e.g. 'AA/' for ZINC20, 'H04/' for ZINC22).
    # Parent links are absolute ('/2D/', '/zinc22/2d/') and are excluded.
    top = dirs or [l for l in list_links(base, auth, insecure)
                   if l.endswith('/') and not l.startswith('/')]
    top = [d if d.endswith('/') else d + '/' for d in top]
    urls: List[str] = []
    for d in top:
        try:
            files = [l for l in list_links(base + d, auth, insecure) if l.endswith(ext)]
        except Exception:
            continue
        for f in files:
            code = f.split('/')[-1][:4]
            if code_re and not code_re.fullmatch(code):
                continue
            urls.append(base + d + f)
    return urls


def read_manifest(path: str) -> List[str]:
    out = []
    for ln in Path(path).read_text().splitlines():
        ln = ln.strip()
        if ln and not ln.startswith('#'):
            out.append(ln)
    return out


# ------------------------------------------------------------------ parsing
def parse_smiles_id(text: str) -> Iterator[Tuple[str, Optional[str]]]:
    """Yield (smiles, zinc_id). Auto-detects header and column order."""
    lines = text.splitlines()
    if not lines:
        return
    smi_col, id_col, start = 0, 1, 0
    first = lines[0].lower()
    if 'smiles' in first:                       # header row
        cols = re.split(r'[\t ,]+', lines[0].strip())
        low = [c.lower() for c in cols]
        smi_col = low.index('smiles') if 'smiles' in low else 0
        id_col = next((low.index(c) for c in ('zinc_id', 'zincid', 'id') if c in low), 1)
        start = 1
    for ln in lines[start:]:
        ln = ln.strip()
        if not ln:
            continue
        parts = re.split(r'[\t ,]+', ln)
        if len(parts) <= smi_col:
            continue
        smi = parts[smi_col]
        zid = parts[id_col] if len(parts) > id_col else None
        yield smi, zid


def download_and_clean(url: str, auth, insecure) -> List[Tuple[str, str]]:
    """Download one tranche file -> list of (canonical_smiles, zinc_id)."""
    raw = http_get(url, auth, insecure)
    if url.endswith('.gz'):
        raw = gzip.decompress(raw)
    text = raw.decode('utf-8', 'ignore')
    out = []
    for smi, zid in parse_smiles_id(text):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        out.append((Chem.MolToSmiles(mol), zid or ''))
    return out


# --------------------------------------------------------------------- main
def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--source', choices=['zinc20', 'zinc22'], default='zinc20')
    p.add_argument('--base', default=None, help='Override the 2D base URL')
    p.add_argument('--ext', default=None, help="File extension (default: zinc20=.smi, zinc22=.smi.gz)")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument('--crawl', action='store_true', help='Discover files by walking the index')
    src.add_argument('--manifest', help='Text file of tranche URLs (one per line)')
    p.add_argument('--crawl-dirs', nargs='*', help='Restrict crawl to these top dirs (e.g. AA AB)')
    # ZINC20 tranche-code filters (4-char code: MW, LogP, reactivity, purchasability)
    p.add_argument('--reactivity', default=None, help='Allowed reactivity letters, e.g. A or AB')
    p.add_argument('--purchasability', default=None, help='Allowed purchasability letters, e.g. AB')
    p.add_argument('--mw', default=None, help='Allowed MW letters (1st char)')
    p.add_argument('--logp', default=None, help='Allowed LogP letters (2nd char)')
    # sampling / limits
    p.add_argument('--sample-files', type=int, default=None, help='Randomly use N discovered files')
    p.add_argument('--max-files', type=int, default=None, help='Cap number of files processed')
    p.add_argument('--limit', type=int, default=None, help='Stop after N clean molecules')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--workers', type=int, default=6, help='Parallel downloads')
    p.add_argument('--no-dedup', action='store_true', help='Keep duplicate canonical SMILES')
    # transport
    p.add_argument('--user', default=None)
    p.add_argument('--password', default=None)
    p.add_argument('--insecure', action='store_true', help='Skip TLS cert verification')
    p.add_argument('--out', required=True)
    return p.parse_args()


def _code_regex(args) -> Optional[re.Pattern]:
    if not any([args.mw, args.logp, args.reactivity, args.purchasability]):
        return None
    def cc(s):  # char class for a position
        return f'[{s}]' if s else '.'
    pat = cc(args.mw) + cc(args.logp) + cc(args.reactivity) + cc(args.purchasability)
    return re.compile(pat, re.IGNORECASE)


def main():
    args = parse_args()
    base = args.base or (ZINC20_2D_BASE if args.source == 'zinc20' else ZINC22_2D_BASE)
    ext = args.ext or ('.smi' if args.source == 'zinc20' else '.smi.gz')
    auth = _auth_header(args.user, args.password)

    print(f'Source={args.source} base={base} ext={ext}')

    # 1) gather tranche URLs
    if args.manifest:
        urls = read_manifest(args.manifest)
        print(f'Manifest: {len(urls)} URLs')
    else:
        print('Crawling index ...')
        urls = crawl_zinc20(base, ext, args.crawl_dirs, _code_regex(args), auth, args.insecure)
        print(f'Discovered {len(urls)} tranche files')

    if args.sample_files and len(urls) > args.sample_files:
        random.Random(args.seed).shuffle(urls)
        urls = urls[:args.sample_files]
        print(f'Sampled {len(urls)} files')
    if args.max_files:
        urls = urls[:args.max_files]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done_path = out.with_suffix(out.suffix + '.done')
    done = set(done_path.read_text().splitlines()) if done_path.exists() else set()
    urls = [u for u in urls if u not in done]
    print(f'{len(urls)} files to download ({len(done)} already done)')

    seen = set()
    n_written = 0
    n_files = 0
    mode = 'a' if out.exists() else 'w'
    url_iter = iter(urls)
    ex = ThreadPoolExecutor(max_workers=args.workers)
    inflight = {}
    # Sliding window: only ~workers downloads in flight; stop submitting once the
    # --limit is hit (so we never over-download a huge tail of files).
    for _ in range(args.workers):
        try:
            u = next(url_iter)
        except StopIteration:
            break
        inflight[ex.submit(download_and_clean, u, auth, args.insecure)] = u

    stop = False
    with open(out, mode) as fout, open(done_path, 'a') as fdone:
        while inflight and not stop:
            for fut in as_completed(list(inflight)):
                u = inflight.pop(fut)
                try:
                    pairs = fut.result()
                except Exception as e:           # noqa: BLE001
                    print(f'  skip {u}: {e}')
                    pairs = []
                kept = 0
                for smi, zid in pairs:
                    if not args.no_dedup:
                        if smi in seen:
                            continue
                        seen.add(smi)
                    fout.write(f'{smi}\t{zid}\n')
                    n_written += 1
                    kept += 1
                    if args.limit and n_written >= args.limit:
                        break
                fout.flush()
                fdone.write(u + '\n'); fdone.flush()
                n_files += 1
                print(f'  [{n_files}] {u.split("/")[-1]}: +{kept} (total {n_written:,})')
                if args.limit and n_written >= args.limit:
                    print('Reached --limit; stopping.')
                    stop = True
                    break
                try:                              # keep the window full
                    nu = next(url_iter)
                    inflight[ex.submit(download_and_clean, nu, auth, args.insecure)] = nu
                except StopIteration:
                    pass
                break                             # re-evaluate as_completed over updated set
    ex.shutdown(wait=False, cancel_futures=True)

    print(f'\nDone. {n_written} clean molecules -> {out}')
    print(f'Use with: SmilesFileLoader("{out}", smiles_col=0, id_col=1, sample="random")')


if __name__ == '__main__':
    main()

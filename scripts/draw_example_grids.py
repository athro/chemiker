#!/usr/bin/env python3
"""
Render the bee-safe (ApisTox) real-world-example molecule grids for the slide deck:
  - presentations/figures/ref_beesafe.png  : reference bee-safe agrochemicals
  - presentations/figures/gen_beesafe.png  : generated bee-safe candidates

Pure RDKit drawing of SMILES we already have (no model inference / training).
"""
from pathlib import Path

from rdkit import Chem
from rdkit.Chem.Draw import rdMolDraw2D
from rdkit import RDLogger
from PIL import Image
import io

RDLogger.DisableLog('rdApp.*')

FIG = Path('presentations/figures')
FIG.mkdir(parents=True, exist_ok=True)

# Generated bee-safe candidates (from the Stage-3 run sample output, logs/stage3_apistox.log)
GEN = [
    'CCCC(C#N)C(=O)Nc1ccc(C)c(C)c1',
    'Cc1ccc(O)c(NC(=O)Cc2cc(Cl)ccc2Cl)c1',
    'CCCNC(=O)CNC(=O)c1ccccc1F',
    'O=C(O)c1cccc(OCc2c(Cl)cccc2Cl)c1',
    'CC(C)(C)c1cc(N)ccc1O',
    'CC(N)C(=O)NCc1ccc(Cl)cc1Cl',
    'CCNC(=O)CNC(=O)c1ccc(Br)cc1F',
    'Cc1cc(O)c(Cl)cc1NC(=O)NC(C)C',
    'Cc1cccc(C(=O)NC(C)(C)C)c1CN',
]


def _draw_one(mol, w, h):
    """Single-molecule PNG via Cairo (MolsToGridImage is broken in this RDKit build)."""
    d = rdMolDraw2D.MolDraw2DCairo(w, h)
    rdMolDraw2D.PrepareAndDrawMolecule(d, mol)
    d.FinishDrawing()
    return Image.open(io.BytesIO(d.GetDrawingText())).convert('RGB')


def grid(smis, out, n=9, per_row=3, cell=(330, 230)):
    mols = [m for m in (Chem.MolFromSmiles(s) for s in smis[:n]) if m is not None]
    w, h = cell
    rows = (len(mols) + per_row - 1) // per_row
    canvas = Image.new('RGB', (per_row * w, rows * h), 'white')
    for i, m in enumerate(mols):
        tile = _draw_one(m, w, h)
        canvas.paste(tile, ((i % per_row) * w, (i // per_row) * h))
    canvas.save(str(out))
    print('wrote', out, f'({len(mols)} mols)')


def read_smi(path, n):
    out = []
    with open(path) as f:
        for line in f:
            s = line.split('\t')[0].split()[0].strip()
            if s:
                out.append(s)
            if len(out) >= n:
                break
    return out


if __name__ == '__main__':
    ref = read_smi('data/RAG/apistox/bee_safe.smi', 30)
    # pick a varied, ring-containing subset for a nicer reference grid
    ring = [s for s in ref if Chem.MolFromSmiles(s) and
            Chem.MolFromSmiles(s).GetRingInfo().NumRings() > 0]
    grid(ring or ref, FIG / 'ref_beesafe.png', n=9)
    grid(GEN, FIG / 'gen_beesafe.png', n=9)

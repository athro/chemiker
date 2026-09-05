"""sTDA-xTB physics-tier subprocess wrapper (Case B UV ranker).

Pure subprocess plumbing + ``tda.dat`` parser + Boltzmann-aware aggregation,
built to the §E INTERFACE CONTRACT (bus post 2026-09-05 00:50) and the §D
methodology (lead with band metrics, treat lambda_c as a secondary diagnostic).

Pipeline per species (tautomer x conformer):
    RDKit ETKDG+MMFF conformer -> xyz
    -> ``xtb <xyz> --gfn 2 --opt``     (GFN2 geometry opt; dominates cost)
    -> ``xtb4stda <xtbopt.xyz>``       (writes wfn.xtb; HARD dep)
    -> ``stda -xtb -e 10``             (writes tda.dat)
    -> parse tda.dat -> (energy_eV, f) pairs
Species are Boltzmann-weighted by their GFN2 opt energy, then metrics are
aggregated with a ``partial_failure`` flag when some species fail to converge.

NO f2py/ctypes bindings. The ``molden.input`` route is a DIFFERENT Hamiltonian
(needs hand-set -al/-be/-ax, misses the kshift correction) and is NEVER used.
"""
from __future__ import annotations

import math
import os
import shutil
import signal
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

# --- physical constants -----------------------------------------------------
EV_TO_NM = 1239.841984                 # nm = EV_TO_NM / eV
KB_HARTREE_PER_K = 3.166811563e-6      # Boltzmann constant in hartree/K
UVB_BAND = (290.0, 320.0)
UVA_BAND = (320.0, 400.0)
F_ABOVE_NM = 340.0
# Band-ratio denominator guard (Pi): a vanishing UVB integral turns uva/uvb into a spurious huge
# ratio for a weak/dark absorber. The ratio is reported ONLY when there is real in-window
# absorbance AND the denominator is a non-negligible share of it; otherwise it is None (undefined).
MIN_WINDOW_INTEGRAL = 1e-3     # 290-400 nm total below this = "dark" in the UV -> ratio undefined
MIN_DENOM_FRACTION = 0.05      # UVB must be >= this share of the window, else denominator vanishing
                               # (below this the "ratio" is a 1/fraction artifact, not chemistry —
                               # one-sided absorbers report ratio=None + rely on absolute integrals)

# --- toolchain configuration (staged binaries on titan) ---------------------
TOOLS_ROOT = Path(os.environ.get("CHEMIKER_TOOLS", "/data/chemiker/tools"))


@dataclass(frozen=True)
class ToolConfig:
    xtb: Path = TOOLS_ROOT / "xtb" / "bin" / "xtb"
    xtb4stda: Path = TOOLS_ROOT / "stda" / "xtb4stda"
    stda: Path = TOOLS_ROOT / "stda" / "stda"
    xtbpath: Path = TOOLS_ROOT / "xtb" / "share" / "xtb"
    xtb4stdahome: Path = TOOLS_ROOT / "stda"


class StdaError(RuntimeError):
    """A stage of the sTDA chain failed (non-zero exit or missing output)."""


class StdaTimeout(StdaError):
    """A subprocess exceeded its wall-clock budget."""


# --- environment / argv construction (pure, unit-testable) ------------------
def build_env(tools: ToolConfig = ToolConfig(), *, omp_threads: int = 1) -> dict:
    """Return the environment for the chain. One OMP thread + N processes is the
    documented scaling; XTB4STDAHOME/XTBPATH point the binaries at their params."""
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = str(omp_threads)
    env["MKL_NUM_THREADS"] = str(omp_threads)
    env["OMP_STACKSIZE"] = "1000m"
    env["XTBHOME"] = str(tools.xtbpath.parent.parent)
    env["XTBPATH"] = str(tools.xtbpath)
    env["XTB4STDAHOME"] = str(tools.xtb4stdahome)
    return env


def xtb_opt_argv(tools: ToolConfig, xyz_name: str) -> list[str]:
    return [str(tools.xtb), xyz_name, "--gfn", "2", "--opt"]


def xtb4stda_argv(tools: ToolConfig, opt_xyz_name: str, *, charge: int = 0) -> list[str]:
    return [str(tools.xtb4stda), opt_xyz_name, "-chrg", str(charge)]


def stda_argv(tools: ToolConfig, *, e_window_ev: float = 10.0) -> list[str]:
    return [str(tools.stda), "-xtb", "-e", str(e_window_ev)]


def run_subprocess(argv, cwd, env, timeout: float) -> subprocess.CompletedProcess:
    """Run one stage. Raises StdaTimeout on timeout, StdaError on non-zero exit.
    ``ulimit -s unlimited`` (via preexec) keeps stda from stack-overflowing."""
    def _unlimit_stack():  # pragma: no cover - POSIX only, exercised live
        try:
            import resource
            resource.setrlimit(resource.RLIMIT_STACK,
                               (resource.RLIM_INFINITY, resource.RLIM_INFINITY))
        except (ValueError, OSError):
            pass
    def _pre():  # pragma: no cover - POSIX only, exercised live
        os.setsid()          # own process group so we can kill the WHOLE tree on timeout
        _unlimit_stack()
    proc = subprocess.Popen(argv, cwd=str(cwd), env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, preexec_fn=_pre)
    try:
        out, _ = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        # kill the ENTIRE process group -> no orphaned xtb/stda/OMP children (Pi item 2).
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            proc.kill()
        try:
            proc.communicate(timeout=10)
        except Exception:
            pass
        raise StdaTimeout(f"{Path(argv[0]).name} exceeded {timeout}s on {cwd}") from exc
    if proc.returncode != 0:
        tail = "\n".join((out or "").splitlines()[-8:])
        raise StdaError(f"{Path(argv[0]).name} exit {proc.returncode}: {tail}")
    return subprocess.CompletedProcess(argv, proc.returncode, stdout=out, stderr=None)


# --- tda.dat parsing (pure, offline-testable) -------------------------------
def parse_tda_dat(text: str) -> list[tuple[float, float]]:
    """Parse a stda ``tda.dat`` into ``[(energy_eV, osc_strength_f), ...]``.

    Format: keyword header then a ``DATXY`` section of rows
    ``index  energy_eV  fL  ...``. Column 3 (fL) is the length-gauge oscillator
    strength (verified against stda.log's labelled table)."""
    out: list[tuple[float, float]] = []
    in_data = False
    for raw in text.splitlines():
        tok = raw.split()
        if not tok:
            continue
        if tok[0] == "DATXY":
            in_data = True
            continue
        if not in_data:
            continue
        try:
            idx, energy_ev, f = int(tok[0]), float(tok[1]), float(tok[2])
        except (ValueError, IndexError):
            continue
        out.append((energy_ev, f))
    if not out:
        raise StdaError("tda.dat had no parseable DATXY rows")
    return out


def parse_xtb_energy(xtbopt_xyz_text: str) -> float:
    """GFN2 total energy (hartree) from the comment line of xtbopt.xyz
    (``energy: <E> gnorm: ...``)."""
    lines = xtbopt_xyz_text.splitlines()
    if len(lines) >= 2:
        for i, t in enumerate(lines[1].split()):
            if t.lower().startswith("energy"):
                try:
                    return float(lines[1].split()[i + 1])
                except (ValueError, IndexError):
                    break
    raise StdaError("could not parse GFN2 energy from xtbopt.xyz")


def ev_to_nm(ev: float) -> float:
    return EV_TO_NM / ev


# --- spectral metrics (pure, offline-testable) ------------------------------
def _gaussian_spectrum(exc, sigma_ev, nm_grid):
    """Broadened absorbance A(lambda) = sum_i f_i * Gaussian(E-E_i; sigma) on nm_grid."""
    inv = 1.0 / (2.0 * sigma_ev * sigma_ev)
    a = []
    for nm in nm_grid:
        e = EV_TO_NM / nm
        s = 0.0
        for e_i, f_i in exc:
            if f_i <= 0.0:
                continue
            s += f_i * math.exp(-((e - e_i) ** 2) * inv)
        a.append(s)
    return a


def _band_integral(nm_grid, a, lo, hi):
    tot = 0.0
    for k in range(1, len(nm_grid)):
        x0, x1 = nm_grid[k - 1], nm_grid[k]
        if x1 <= lo or x0 >= hi:
            continue
        tot += 0.5 * (a[k - 1] + a[k]) * (x1 - x0)
    return tot


def compute_metrics(exc: list[tuple[float, float]], sigma_ev: float) -> dict:
    """Per-species spectral metrics. Lead metrics (band ratio, f-weighted mean,
    sum f>340) plus secondary lambda_c and diagnostic lambda_max / leading_f."""
    bright = [(e, f) for e, f in exc if f > 0.0]
    if not bright:
        return {k: None for k in ("uva_uvb_ratio", "uva_integral", "uvb_integral",
                                   "f_weighted_mean_nm", "absorbance_weighted_mean_nm",
                                   "sum_f_above_340", "lambda_c_nm",
                                   "lambda_max_nm", "leading_f")}
    grid = [280.0 + 0.5 * i for i in range(int((500.0 - 280.0) / 0.5) + 1)]
    a = _gaussian_spectrum(bright, sigma_ev, grid)
    uvb = _band_integral(grid, a, *UVB_BAND)
    uva = _band_integral(grid, a, *UVA_BAND)
    # TWO SEPARATELY-NAMED wavelength means over the 290-400 window (Pi 2026-09-05 blocker 7 — a
    # single field must NOT have two molecule-dependent definitions):
    #   f_weighted_mean_nm         = oscillator-strength-weighted mean of the DISCRETE bright lines
    #                                inside [290,400]; NULL when no line lies in-window (undefined).
    #   absorbance_weighted_mean_nm = absorbance-weighted centroid of the BROADENED 290-400 spectrum;
    #                                defined whenever the window absorbs (same condition as lambda_c),
    #                                so it is finite for e.g. octinoxate's 4.30 eV (288 nm) line whose
    #                                broadened shape enters the band. These are NOT interchangeable.
    win = [(EV_TO_NM / e, f) for e, f in bright if 290.0 <= EV_TO_NM / e <= 400.0]
    fw = (sum(nm * f for nm, f in win) / sum(f for _, f in win)) if win else None
    _num = _den = 0.0
    for k in range(1, len(grid)):
        x0, x1 = grid[k - 1], grid[k]
        if x1 <= 290.0 or x0 >= 400.0:
            continue
        seg = 0.5 * (a[k - 1] + a[k]) * (x1 - x0)
        _num += 0.5 * (x0 + x1) * seg
        _den += seg
    awm = (_num / _den) if _den > 0.0 else None
    sum_f_340 = sum(f for e, f in bright if EV_TO_NM / e > F_ABOVE_NM)
    # lambda_c: wavelength where cumulative 290->lc reaches 90% of the 290-400 area
    total_290_400 = uvb + uva
    lambda_c = None
    if total_290_400 > 0.0:
        target, cum = 0.9 * total_290_400, 0.0
        for k in range(1, len(grid)):
            x0, x1 = grid[k - 1], grid[k]
            if x1 <= 290.0 or x0 >= 400.0:
                continue
            seg = 0.5 * (a[k - 1] + a[k]) * (x1 - x0)
            if cum + seg >= target:
                lambda_c = x0 + (x1 - x0) * ((target - cum) / seg if seg else 0.0)
                break
            cum += seg
    lead = max(bright, key=lambda p: p[1])
    # DENOMINATOR GUARD (Pi): only form the ratio when the window has real absorbance AND UVB is a
    # non-negligible share of it — else a vanishing denominator fakes a huge ratio for a dark
    # absorber. The absolute integrals are always emitted so the (guarded-None) case is auditable.
    window = uva + uvb
    if window < MIN_WINDOW_INTEGRAL or uvb < MIN_DENOM_FRACTION * window or uvb <= 0.0:
        ratio = None
    else:
        ratio = uva / uvb
    return {
        # ABSOLUTE band integrals exposed alongside the ratio (Pi item 1): a ratio built on a
        # near-zero UVB denominator is meaningless -> the denominator is emitted so it is auditable.
        "uva_integral": uva,
        "uvb_integral": uvb,                        # the ratio DENOMINATOR
        "uva_uvb_ratio": ratio,
        "f_weighted_mean_nm": fw,
        "absorbance_weighted_mean_nm": awm,
        "sum_f_above_340": sum_f_340,
        "lambda_c_nm": lambda_c,
        "lambda_max_nm": EV_TO_NM / lead[0],
        "leading_f": lead[1],
    }


# --- Boltzmann weighting + aggregation (pure, offline-testable) --------------
def boltzmann_weights(energies_hartree, temperature_k: float) -> list[float]:
    """Normalised Boltzmann weights over the given (converged) species energies."""
    if not energies_hartree:
        return []
    e_min = min(energies_hartree)
    kt = KB_HARTREE_PER_K * temperature_k
    raw = [math.exp(-(e - e_min) / kt) for e in energies_hartree]
    z = sum(raw)
    return [r / z for r in raw]


_LEAD_METRICS = ("uva_integral", "uvb_integral", "uva_uvb_ratio", "f_weighted_mean_nm",
                 "absorbance_weighted_mean_nm", "sum_f_above_340", "lambda_c_nm",
                 "lambda_max_nm", "leading_f")


def aggregate_species(species: list[dict], sigma_ev: float,
                      temperature_k: float = 298.15) -> dict:
    """Boltzmann-aggregate per-§E. ``species`` are dicts with keys
    energy_hartree/excitations/converged/failure_reason. Sets partial_failure
    when some (but not all) species converge; aggregate_failure_reason is set
    when nothing converges."""
    n_attempt = len(species)
    live = [s for s in species if s.get("converged")]
    n_conv = len(live)
    for s in species:
        if s.get("converged") and "excitations" in s:
            s.setdefault("metrics", compute_metrics(s["excitations"], sigma_ev))
    weights = boltzmann_weights([s["energy_hartree"] for s in live], temperature_k)
    for s, w in zip(live, weights):
        s["boltzmann_weight"] = w

    result = {
        "species": species,
        "n_species_attempted": n_attempt,
        "n_species_converged": n_conv,
        "partial_failure": 0 < n_conv < n_attempt,
        "aggregate_failure_reason": None,
        "spread": {},
    }
    for m in _LEAD_METRICS:
        result[m] = None
    if n_conv == 0:
        reasons = sorted({s.get("failure_reason") or "unknown" for s in species})
        result["aggregate_failure_reason"] = "all species failed: " + "; ".join(reasons)
        return result

    # Aggregate metrics from the Boltzmann-MIXTURE SPECTRUM (Pi correction, v0.3 §D):
    # mix the per-species broadened spectra by weight FIRST, then compute the metrics ONCE.
    # Because A(lambda) is linear in oscillator strength, the weighted-sum spectrum equals the
    # spectrum of the pooled lines with each f scaled by its species' Boltzmann weight — so we
    # pool (E_i, w_s * f_i) and call compute_metrics once. Averaging per-species metrics is
    # WRONG for the nonlinear leads (band ratio, f-weighted mean, lambda_c): metric-of-mixture
    # != mean-of-metrics.
    mixture_exc = [(e_i, w * f_i)
                   for s, w in zip(live, weights)
                   for (e_i, f_i) in s["excitations"] if f_i > 0.0]
    mix = compute_metrics(mixture_exc, sigma_ev)
    for m in _LEAD_METRICS:
        result[m] = mix[m]
    # `spread` is a per-species DISPERSION diagnostic (min/max/weighted_std of the per-species
    # metric), reported alongside the mixture value — never used as the aggregate itself.
    for m in _LEAD_METRICS:
        pairs = [(s["metrics"][m], w) for s, w in zip(live, weights)
                 if s["metrics"].get(m) is not None]
        if not pairs:
            continue
        wsum = sum(w for _, w in pairs)
        vals = [v for v, _ in pairs]
        wmean = sum(v * w for v, w in pairs) / wsum
        var = sum(w * (v - wmean) ** 2 for v, w in pairs) / wsum
        result["spread"][m] = {"min": min(vals), "max": max(vals),
                               "weighted_std": math.sqrt(max(var, 0.0))}
    return result


# --- live pipeline (subprocess; not exercised by offline tests) -------------
def _mol_to_xyz(mol, conf_id: int) -> str:
    conf = mol.GetConformer(conf_id)
    lines = [str(mol.GetNumAtoms()), ""]
    for atom in mol.GetAtoms():
        p = conf.GetAtomPosition(atom.GetIdx())
        lines.append(f"{atom.GetSymbol()} {p.x:.6f} {p.y:.6f} {p.z:.6f}")
    return "\n".join(lines) + "\n"


def enumerate_species(smiles: str, n_conformers: int, tautomers: bool,
                      max_tautomers: Optional[int] = None):
    """Yield ``(tautomer_smiles, conformer_id, xyz_block)`` via RDKit
    ETKDGv3 + MMFF. RDKit is imported lazily so offline tests need not have it.
    ``max_tautomers`` (pilot cap, ≤4 in the design) keeps at most that many tautomers in a
    STABLE order (RDKit's canonical enumeration order), always including the input tautomer."""
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from rdkit.Chem.MolStandardize import rdMolStandardize

    base = Chem.MolFromSmiles(smiles)
    if base is None:
        raise StdaError(f"RDKit could not parse SMILES: {smiles}")
    taut_smis = [smiles]
    if tautomers:
        enum = rdMolStandardize.TautomerEnumerator()
        taut_smis = [Chem.MolToSmiles(t) for t in enum.Enumerate(base)] or [smiles]
    if max_tautomers is not None and max_tautomers > 0 and len(taut_smis) > max_tautomers:
        canon_in = Chem.MolToSmiles(base)
        head = [canon_in] if canon_in in taut_smis else []
        rest = [t for t in taut_smis if t != canon_in]
        taut_smis = (head + rest)[:max_tautomers]        # deterministic: input first, then order
    for tsmi in taut_smis:
        mol = Chem.AddHs(Chem.MolFromSmiles(tsmi))
        params = AllChem.ETKDGv3()
        params.randomSeed = 0xC0FFEE
        cids = AllChem.EmbedMultipleConfs(mol, numConfs=n_conformers, params=params)
        for cid in cids:
            try:
                AllChem.MMFFOptimizeMolecule(mol, confId=cid)
            except Exception:
                pass
            yield tsmi, int(cid), _mol_to_xyz(mol, cid)


def run_species(tautomer_smiles: str, conformer_id: int, xyz_block: str, *,
                tools: ToolConfig = ToolConfig(), timeouts=(120.0, 60.0, 60.0),
                charge: int = 0) -> dict:
    """Run the 3-stage chain for one species in a scratch dir. Returns a §E
    species dict (converged flag + failure_reason instead of raising)."""
    env = build_env(tools)
    rec = {"tautomer_smiles": tautomer_smiles, "conformer_id": conformer_id,
           "energy_hartree": None, "boltzmann_weight": None, "excitations": [],
           "converged": False, "failure_reason": None, "timings": {}}
    work = Path(tempfile.mkdtemp(prefix="stda_"))
    try:
        import time
        (work / "mol.xyz").write_text(xyz_block)
        t = time.perf_counter()
        run_subprocess(xtb_opt_argv(tools, "mol.xyz"), work, env, timeouts[0])
        rec["timings"]["xtb_opt"] = time.perf_counter() - t
        opt = work / "xtbopt.xyz"
        if not opt.exists():
            raise StdaError("xtb --opt produced no xtbopt.xyz")
        rec["energy_hartree"] = parse_xtb_energy(opt.read_text())
        t = time.perf_counter()
        run_subprocess(xtb4stda_argv(tools, "xtbopt.xyz", charge=charge), work, env, timeouts[1])
        rec["timings"]["xtb4stda"] = time.perf_counter() - t
        if not (work / "wfn.xtb").exists():
            raise StdaError("xtb4stda produced no wfn.xtb")
        t = time.perf_counter()
        run_subprocess(stda_argv(tools), work, env, timeouts[2])
        rec["timings"]["stda"] = time.perf_counter() - t
        rec["excitations"] = parse_tda_dat((work / "tda.dat").read_text())
        rec["converged"] = True
    except StdaError as exc:
        rec["failure_reason"] = f"{type(exc).__name__}: {exc}"
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return rec


def stda_spectrum(smiles: str, *, n_conformers: int, tautomers: bool = True,
                  sigma_ev: float = 0.30, boltzmann_level: str,
                  temperature_k: float = 298.15, max_tautomers: Optional[int] = None,
                  timeouts=(120.0, 60.0, 60.0),
                  tools: ToolConfig = ToolConfig()) -> dict:
    """Top-level §E entry point: enumerate species (≤``max_tautomers`` tautomers × ``n_conformers``
    conformers), run the chain on each (per-stage ``timeouts``), Boltzmann-MIXTURE aggregate.
    ``n_conformers`` and ``boltzmann_level`` are required (no default) per the contract."""
    if boltzmann_level != "gfn2_opt":
        # only the GFN2 opt energy is produced by this pipeline
        raise StdaError(f"unsupported boltzmann_level={boltzmann_level!r}; expected 'gfn2_opt'")
    species = [run_species(tsmi, cid, xyz, tools=tools, timeouts=timeouts)
               for tsmi, cid, xyz in enumerate_species(smiles, n_conformers, tautomers,
                                                        max_tautomers=max_tautomers)]
    result = aggregate_species(species, sigma_ev, temperature_k)
    result["input_smiles"] = smiles
    result["sigma_ev"] = sigma_ev
    result["boltzmann_level"] = boltzmann_level
    # Explicit CONVENTION block (Pi item 1): the metrics are meaningless without their units +
    # band edges + broadening basis. sigma_ev is a Gaussian broadening WIDTH in eV (NOT predictive
    # uncertainty); the score is a DESIRABILITY, never a probability.
    result["convention"] = {
        "sigma_ev": sigma_ev,
        "sigma_meaning": "Gaussian broadening width in eV (not predictive uncertainty)",
        "uvb_band_nm": list(UVB_BAND),
        "uva_band_nm": list(UVA_BAND),
        "f_above_nm": F_ABOVE_NM,
        "grid_nm": [280.0, 500.0, 0.5],
        "units": {"wavelength": "nm", "band_integral": "sum_f * nm (trapezoid)",
                  "oscillator_strength": "dimensionless"},
        "lead_metrics": ["uva_uvb_ratio", "f_weighted_mean_nm", "sum_f_above_340"],
        "secondary_diagnostics": ["lambda_c_nm", "lambda_max_nm", "leading_f"],
    }
    return result

"""Offline unit tests for the sTDA-xTB subprocess wrapper.

These run WITHOUT the live xtb/xtb4stda/stda binaries: parsing, argv/env
construction, timeout handling, metrics and Boltzmann aggregation are all tested
against the committed golden fixtures under tests/fixtures/stda/.
"""
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

from chemiker.physics import stda_wrapper as W

FIX = Path(__file__).parent / "fixtures" / "stda"


# --------------------------------------------------------------------------- #
# tda.dat parsing
# --------------------------------------------------------------------------- #
def test_parse_tda_dat_octinoxate_first_row():
    exc = W.parse_tda_dat((FIX / "octinoxate_tda.dat").read_text())
    assert len(exc) == 80
    e0, f0 = exc[0]
    assert e0 == pytest.approx(4.2977, abs=1e-4)
    assert f0 == pytest.approx(1.003645, abs=1e-6)
    # every entry is an (energy_eV, f) pair with non-negative f
    assert all(len(t) == 2 and t[1] >= 0.0 for t in exc)


def test_parse_tda_dat_all_fixtures_nonempty():
    for name in ("oxybenzone", "avobenzone_enol", "avobenzone_keto"):
        exc = W.parse_tda_dat((FIX / f"{name}_tda.dat").read_text())
        assert exc, name
        assert all(e > 0 for e, _ in exc)


def test_parse_tda_dat_ignores_header_and_requires_datxy():
    header_only = " NM\n VELO\n WIDTH\n  0.20\n"
    with pytest.raises(W.StdaError):
        W.parse_tda_dat(header_only)


def test_parse_tda_dat_empty_datxy_raises():
    with pytest.raises(W.StdaError):
        W.parse_tda_dat(" DATXY\n")


def test_parse_xtb_energy():
    txt = "12\n energy: -15.879640656509 gnorm: 0.00004 xtb: 6.7.1\nC 0 0 0\n"
    assert W.parse_xtb_energy(txt) == pytest.approx(-15.879640656509)
    with pytest.raises(W.StdaError):
        W.parse_xtb_energy("12\n no energy here\n")


def test_ev_to_nm():
    assert W.ev_to_nm(4.2977) == pytest.approx(288.49, abs=0.05)


# --------------------------------------------------------------------------- #
# argv / env construction
# --------------------------------------------------------------------------- #
def test_argv_builders():
    t = W.ToolConfig()
    assert W.xtb_opt_argv(t, "mol.xyz")[-4:] == ["mol.xyz", "--gfn", "2", "--opt"]
    assert W.xtb4stda_argv(t, "xtbopt.xyz", charge=-1)[1:] == ["xtbopt.xyz", "-chrg", "-1"]
    assert W.stda_argv(t) == [str(t.stda), "-xtb", "-e", "10.0"]


def test_build_env_sets_toolchain_vars():
    env = W.build_env()
    assert env["OMP_NUM_THREADS"] == "1"
    assert env["MKL_NUM_THREADS"] == "1"
    assert "XTB4STDAHOME" in env and "XTBPATH" in env and "XTBHOME" in env
    # NEVER the molden.input scheme: no -al/-be/-ax knobs appear anywhere in argv
    argv = W.xtb4stda_argv(W.ToolConfig(), "xtbopt.xyz")
    assert not any(flag in argv for flag in ("-al", "-be", "-ax", "-molden"))


# --------------------------------------------------------------------------- #
# subprocess timeout / non-zero exit handling
# --------------------------------------------------------------------------- #
def test_run_subprocess_timeout(tmp_path):
    argv = [sys.executable, "-c", "import time; time.sleep(5)"]
    with pytest.raises(W.StdaTimeout):
        W.run_subprocess(argv, tmp_path, dict(), timeout=0.3)


def test_run_subprocess_nonzero_exit(tmp_path):
    argv = [sys.executable, "-c", "import sys; sys.exit(3)"]
    with pytest.raises(W.StdaError) as ei:
        W.run_subprocess(argv, tmp_path, dict(), timeout=10)
    assert "exit 3" in str(ei.value)


def test_run_subprocess_success(tmp_path):
    argv = [sys.executable, "-c", "print('ok')"]
    proc = W.run_subprocess(argv, tmp_path, dict(), timeout=10)
    assert proc.returncode == 0 and "ok" in proc.stdout


# --------------------------------------------------------------------------- #
# metrics
# --------------------------------------------------------------------------- #
def test_compute_metrics_synthetic():
    # one strong UVA line (360 nm) + one deep-UV line
    e_uva = W.EV_TO_NM / 360.0
    e_deep = W.EV_TO_NM / 200.0
    m = W.compute_metrics([(e_uva, 1.0), (e_deep, 0.5)], sigma_ev=0.30)
    assert m["lambda_max_nm"] == pytest.approx(360.0, abs=0.5)
    assert m["leading_f"] == pytest.approx(1.0)
    # sum of f above 340 nm should count only the 360 nm line
    assert m["sum_f_above_340"] == pytest.approx(1.0)
    # f-weighted mean over 290-400 window = 360 (only that line is in window)
    assert m["f_weighted_mean_nm"] == pytest.approx(360.0, abs=1e-6)


def test_compute_metrics_no_bright_lines():
    m = W.compute_metrics([(5.0, 0.0), (6.0, 0.0)], sigma_ev=0.30)
    assert all(v is None for v in m.values())


def test_edge_line_two_wavelength_means():
    # octinoxate's single bright transition is at 4.30 eV = 288.3 nm, just BELOW the 290 nm discrete
    # window, yet its broadened absorbance enters the band so lambda_c/UVA/UVB are finite. Blocker 7:
    # f_weighted_mean_nm (DISCRETE) is NULL (undefined — no line in-window), while the SEPARATELY
    # named absorbance_weighted_mean_nm (BROADENED centroid) is finite.
    m = W.compute_metrics([(4.30, 1.0)], sigma_ev=0.40)
    assert m["lambda_c_nm"] is not None                          # window absorbs
    assert m["uva_integral"] + m["uvb_integral"] > 0
    assert m["f_weighted_mean_nm"] is None                       # discrete: undefined -> null
    assert m["absorbance_weighted_mean_nm"] is not None          # broadened: finite
    assert 290.0 <= m["absorbance_weighted_mean_nm"] <= 400.0


def test_f_weighted_mean_single_definition_discrete():
    # f_weighted_mean_nm is ALWAYS the discrete oscillator-weighted line mean (one definition):
    # finite iff a bright line lies inside [290,400], else null — never the broadened fallback.
    m_in = W.compute_metrics([(W.EV_TO_NM / 360.0, 1.0)], sigma_ev=0.30)    # line in-window
    assert m_in["f_weighted_mean_nm"] == pytest.approx(360.0, abs=1e-6)
    m_out = W.compute_metrics([(4.30, 1.0)], sigma_ev=0.30)                 # line at 288, out
    assert m_out["f_weighted_mean_nm"] is None


def test_absorbance_weighted_mean_consistency_invariant():
    # invariant: whenever the 290-400 window absorbs (lambda_c defined), absorbance_weighted_mean is
    # defined (the metric that must never be spuriously null on a real absorber).
    for e in (4.10, 4.30, 3.50, 3.10):                   # 302, 288, 354, 400 nm
        m = W.compute_metrics([(e, 0.8)], sigma_ev=0.35)
        if m["lambda_c_nm"] is not None:
            assert m["absorbance_weighted_mean_nm"] is not None, f"null awm at {W.EV_TO_NM / e:.0f} nm"


def test_aggregate_species_absorbance_weighted_mean_not_none():
    species = [{"energy_hartree": -100.0, "converged": True,
                "excitations": [(4.30, 1.0)], "failure_reason": None}]
    res = W.aggregate_species(species, sigma_ev=0.40)
    assert res["absorbance_weighted_mean_nm"] is not None
    assert 290.0 <= res["absorbance_weighted_mean_nm"] <= 400.0
    assert res["f_weighted_mean_nm"] is None             # discrete undefined for the 288 nm line


# --------------------------------------------------------------------------- #
# Boltzmann weights
# --------------------------------------------------------------------------- #
def test_boltzmann_weights_equal_energies():
    w = W.boltzmann_weights([-10.0, -10.0, -10.0], 298.15)
    assert w == pytest.approx([1 / 3, 1 / 3, 1 / 3])


def test_boltzmann_weights_large_gap():
    # 1 hartree gap >> kT -> essentially all weight on the lower state
    w = W.boltzmann_weights([-10.0, -9.0], 298.15)
    assert w[0] == pytest.approx(1.0, abs=1e-9)
    assert w[1] < 1e-100
    assert sum(w) == pytest.approx(1.0)


def test_boltzmann_weights_empty():
    assert W.boltzmann_weights([], 298.15) == []


# --------------------------------------------------------------------------- #
# aggregation + partial failure (the key contract behaviour)
# --------------------------------------------------------------------------- #
def test_aggregate_partial_failure_from_fixture():
    species = json.loads((FIX / "partial_failure_species.json").read_text())
    expected = json.loads((FIX / "partial_failure_expected.json").read_text())
    # excitations round-trip through JSON as lists; tuple-ise like the live path
    for s in species:
        s["excitations"] = [tuple(x) for x in s["excitations"]]
    res = W.aggregate_species(species, sigma_ev=0.30)

    assert res["partial_failure"] is True
    assert res["n_species_attempted"] == 2
    assert res["n_species_converged"] == 1
    assert res["aggregate_failure_reason"] is None
    # the one converged species carries the full Boltzmann weight
    live = [s for s in res["species"] if s["converged"]][0]
    assert live["boltzmann_weight"] == pytest.approx(1.0)
    # aggregate equals the single converged species' metrics
    assert res["lambda_max_nm"] == pytest.approx(expected["lambda_max_nm"])
    assert res["uva_uvb_ratio"] == pytest.approx(expected["uva_uvb_ratio"])
    # spread collapses (single contributing species -> zero std)
    assert res["spread"]["lambda_max_nm"]["weighted_std"] == pytest.approx(0.0, abs=1e-9)


def test_aggregate_all_failed():
    species = [
        {"tautomer_smiles": "X", "conformer_id": 0, "energy_hartree": None,
         "excitations": [], "converged": False, "failure_reason": "boom"},
        {"tautomer_smiles": "Y", "conformer_id": 0, "energy_hartree": None,
         "excitations": [], "converged": False, "failure_reason": "xtb timeout"},
    ]
    res = W.aggregate_species(species, sigma_ev=0.30)
    assert res["partial_failure"] is False           # nothing converged, not "partial"
    assert res["n_species_converged"] == 0
    assert res["aggregate_failure_reason"] is not None
    assert "boom" in res["aggregate_failure_reason"]
    assert res["uva_uvb_ratio"] is None and res["lambda_max_nm"] is None


def test_aggregate_two_converged_spread_nonzero():
    species = [
        {"tautomer_smiles": "enol", "conformer_id": 0, "energy_hartree": -100.0,
         "excitations": [(W.EV_TO_NM / 360.0, 1.0)], "converged": True,
         "failure_reason": None},
        {"tautomer_smiles": "keto", "conformer_id": 0, "energy_hartree": -100.0,
         "excitations": [(W.EV_TO_NM / 300.0, 1.0)], "converged": True,
         "failure_reason": None},
    ]
    res = W.aggregate_species(species, sigma_ev=0.30)
    assert res["partial_failure"] is False
    assert res["n_species_converged"] == 2
    # MIXTURE semantics (Pi fix): lambda_max is an ACTUAL transition of the pooled Boltzmann-
    # mixture spectrum (300 or 360 nm), NOT the meaningless per-species average (330) the old
    # metric-averaging produced.
    assert res["lambda_max_nm"] == pytest.approx(360.0, abs=0.5)   # brightest mixture line
    assert res["lambda_max_nm"] != pytest.approx(330.0, abs=1.0)   # not the mean-of-metrics
    # `spread` still reports the per-species dispersion (min/max/weighted_std).
    assert res["spread"]["lambda_max_nm"]["weighted_std"] > 0.0
    assert res["spread"]["lambda_max_nm"]["min"] == pytest.approx(300.0, abs=0.5)
    assert res["spread"]["lambda_max_nm"]["max"] == pytest.approx(360.0, abs=0.5)


def test_mixture_metric_is_not_mean_of_per_species_metrics():
    """The Pi correction, made concrete on a NONLINEAR metric (band ratio): one species absorbs
    purely in UVB (305 nm), the other purely in UVA (385 nm), equal Boltzmann weight. The
    per-species uva/uvb ratios are ~0 and ~inf; their 'average' is meaningless. The correct
    value is the ratio of the MIXTURE band integrals (~1, both bands equally populated)."""
    uvb_only = {"tautomer_smiles": "b", "conformer_id": 0, "energy_hartree": -100.0,
                "excitations": [(W.EV_TO_NM / 305.0, 1.0)], "converged": True,
                "failure_reason": None}
    uva_only = {"tautomer_smiles": "a", "conformer_id": 0, "energy_hartree": -100.0,
                "excitations": [(W.EV_TO_NM / 385.0, 1.0)], "converged": True,
                "failure_reason": None}
    res = W.aggregate_species([uvb_only, uva_only], sigma_ev=0.30)
    # the CORRECT (mixture) ratio: ratio of the summed band integrals, of order 1.
    assert 0.3 < res["uva_uvb_ratio"] < 3.0
    # each single-line species is one-sided, so its per-species ratio is guard-None (vanishing
    # denominator) — you literally cannot average per-species ratios; mixture-first is REQUIRED.
    r1 = W.compute_metrics(uvb_only["excitations"], 0.30)["uva_uvb_ratio"]
    r2 = W.compute_metrics(uva_only["excitations"], 0.30)["uva_uvb_ratio"]
    assert (r1 is None) or (r2 is None) or \
        res["uva_uvb_ratio"] != pytest.approx(0.5 * (r1 + r2), rel=0.05)


def test_band_ratio_denominator_guard():
    # DARK absorber: a single deep-UV line -> negligible 290-400 absorbance -> ratio undefined
    # (None), NOT a spurious huge number, though the absolute integrals are still emitted.
    dark = W.compute_metrics([(W.EV_TO_NM / 190.0, 1.0)], sigma_ev=0.30)
    assert dark["uva_uvb_ratio"] is None
    assert dark["uva_integral"] is not None and dark["uvb_integral"] is not None
    # VANISHING denominator: a strong pure-UVA line -> UVB share below the guard -> ratio None.
    uva_only = W.compute_metrics([(W.EV_TO_NM / 380.0, 1.0)], sigma_ev=0.30)
    assert uva_only["uva_uvb_ratio"] is None
    assert uva_only["uva_integral"] > uva_only["uvb_integral"]      # absolute info preserved
    # BALANCED: real absorbance in both bands -> ratio defined + finite.
    bal = W.compute_metrics([(W.EV_TO_NM / 305.0, 1.0), (W.EV_TO_NM / 360.0, 1.0)], sigma_ev=0.30)
    assert bal["uva_uvb_ratio"] is not None and bal["uva_uvb_ratio"] > 0.0


def test_avobenzone_aggregate_fixture_regression():
    """The committed avobenzone enol+keto aggregate: enol dominates (lower E)."""
    agg = json.loads((FIX / "avobenzone_aggregate.json").read_text())
    weights = [s["boltzmann_weight"] for s in agg["species"]]
    assert agg["partial_failure"] is False
    assert max(weights) == pytest.approx(1.0, abs=1e-3)   # enol wins the Boltzmann race
    assert agg["lambda_max_nm"] > 300.0                   # UVA-region enol peak


def test_enumerate_species_respects_max_tautomers():
    """The pilot's <=N tautomer cap: at most max_tautomers distinct tautomers, input included."""
    import chemiker.physics.stda_wrapper as W
    # acetylacetone: RDKit enumerates several keto/enol tautomers.
    species = list(W.enumerate_species('CC(=O)CC(=O)C', n_conformers=1, tautomers=True,
                                       max_tautomers=2))
    tauts = {tsmi for tsmi, _cid, _xyz in species}
    assert 1 <= len(tauts) <= 2


# --- item 1: spectral safeguards (absolute bands / denominator / adversarial) --------
def test_absolute_bands_and_denominator_emitted():
    # a UVA line (370 nm) + a UVB line (305 nm): both band integrals present, ratio = uva/uvb.
    exc = [(W.EV_TO_NM / 370.0, 1.0), (W.EV_TO_NM / 305.0, 1.0)]
    m = W.compute_metrics(exc, sigma_ev=0.30)
    assert m["uva_integral"] is not None and m["uvb_integral"] is not None
    assert m["uva_integral"] >= 0.0 and m["uvb_integral"] >= 0.0
    assert m["uva_uvb_ratio"] == pytest.approx(m["uva_integral"] / m["uvb_integral"], rel=1e-6)


def test_uva_and_uvb_dominant_cases():
    # For one-sided (single-line) spectra the stable signal is the ABSOLUTE integrals; the ratio
    # may be guard-None (vanishing denominator) — that is the intended behaviour.
    uva = W.compute_metrics([(W.EV_TO_NM / 375.0, 1.0)], sigma_ev=0.30)
    assert uva["uva_integral"] > uva["uvb_integral"]
    assert uva["uva_uvb_ratio"] is None or uva["uva_uvb_ratio"] > 1.0
    uvb = W.compute_metrics([(W.EV_TO_NM / 300.0, 1.0)], sigma_ev=0.30)
    assert uvb["uvb_integral"] > uvb["uva_integral"]
    assert uvb["uva_uvb_ratio"] is None or uvb["uva_uvb_ratio"] < 1.0


def test_deep_uv_only_ratio_safeguard():
    # a deep-UV line (180 nm): almost no absorbance in 290-400 -> the ABSOLUTE bands are still
    # emitted (auditable), and a zero UVB denominator yields ratio None, never a divide blow-up.
    m = W.compute_metrics([(W.EV_TO_NM / 180.0, 1.0)], sigma_ev=0.30)
    assert m["uva_integral"] is not None and m["uvb_integral"] is not None
    assert m["uva_uvb_ratio"] is None or m["uva_uvb_ratio"] >= 0.0


def test_aggregate_emits_absolute_bands():
    species = [{"tautomer_smiles": "a", "conformer_id": 0, "energy_hartree": -100.0,
                "excitations": [(W.EV_TO_NM / 360.0, 1.0)], "converged": True,
                "failure_reason": None}]
    res = W.aggregate_species(species, sigma_ev=0.30)
    assert res["uva_integral"] is not None and res["uvb_integral"] is not None

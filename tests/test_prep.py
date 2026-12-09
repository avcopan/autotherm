"""Tests of `autotherm.prep`, on stationary points stored in AutoStorage.

The data (``data/*.json``) are RGD1's B3LYP-D3/TZVP points from
``rgd1-subset-2026-11-25.db``: the stored geometry, float32 Hessian (hartree/bohr²)
and energy, with the Gaussian log's frequencies and zero-point energy from the
calculation's output provenance.
"""

import json
from pathlib import Path

import numpy as np
import pytest
from autogeom import Geometry

from autotherm.prep import conformer

DATA = Path(__file__).parent / "data"

#: 1 cm⁻¹ in hartree (CODATA 2018: h c · 1 cm⁻¹ / E_h).
WAVENUMBER = 4.556335252767e-6

#: AutoStorage stores Hessians as float32. Measured: within 1e-4 cm⁻¹ of the log,
#: so 0.01 still catches a wrong mass table.
FREQ_TOL = 0.01


def stored(name: str) -> dict:
    """Return a stored point: geometry, Hessian, energy and the Gaussian values."""
    record = json.loads((DATA / f"{name}.json").read_text())
    record["geometry"] = Geometry(**record["geometry"])
    return record


@pytest.mark.parametrize(("name", "sigma"), [("ch4", 12.0), ("co2", 2.0)])
def test_conformer_frequencies_match_the_gaussian_log(name: str, sigma: float) -> None:
    """CH4 (3N - 6 = 9) and linear CO2 (3N - 5 = 4) match the log's frequencies."""
    point = stored(name)
    conf = conformer(
        point["geometry"], point["hessian"], point["energy"], symmetry_factor=sigma
    )
    expected = point["gaussian"]["frequencies"]
    assert conf.frequencies == pytest.approx(expected, abs=FREQ_TOL)


def test_conformer_zero_energy_adds_the_scaled_unscaled_zpve() -> None:
    """E₀ = E_elec + λ₀ Σ ½ hc nu from the unscaled nu; only the kept nu are scaled.

    With λ = 1, Σ ½ hc nu matches Gaussian's zero-point energy (0.0446127 Eh for
    CH4; measured within 2e-8 Eh, the log's seven printed digits).
    """
    point = stored("ch4")
    args = (point["geometry"], point["hessian"], point["energy"])
    plain = conformer(*args, symmetry_factor=12.0)
    scaled = conformer(
        *args, symmetry_factor=12.0, zpve_scale=0.9, frequency_scale=0.95
    )

    zpve = plain.zero_energy - point["energy"]
    assert zpve == pytest.approx(point["gaussian"]["zero_point_energy"], abs=1e-7)
    by_hand = 0.5 * sum(plain.frequencies) * WAVENUMBER
    assert zpve == pytest.approx(by_hand, rel=1e-9)
    scaled_zpve = scaled.zero_energy - point["energy"]
    assert scaled_zpve == pytest.approx(0.9 * by_hand, rel=1e-9)
    assert scaled.frequencies == pytest.approx(0.95 * np.array(plain.frequencies))


def test_conformer_of_a_transition_state_names_its_imaginary_mode() -> None:
    """A stored TS raises one ValueError listing its imaginary mode (-1916.9)."""
    point = stored("ts")
    assert point["gaussian"]["frequencies"][0] == pytest.approx(-1916.8841)
    with pytest.raises(ValueError, match=r"-191[67]\.\d"):
        conformer(
            point["geometry"], point["hessian"], point["energy"], symmetry_factor=1.0
        )

"""Tests of C_P, H - E₀ and S from a partition function."""

from collections.abc import Callable

import numpy as np
import pint
import pytest
from ktdata.species import Conformer, ElectronicLevel, Species

from autotherm.pf import partition_function
from autotherm.thermo import R, from_partition_function

#: 1 kcal/mol, in hartree per molecule.
KCAL_PER_MOL = pint.Quantity("kcal / mol").m_as("hartree / particle")
#: 1 cal/(mol K), in J/(mol K): messpf prints S and C_P in cal/(mol K).
CAL = pint.Quantity("1 cal / mol / K").m_as("J / mol / K")


def test_ch3_matches_messpfs_printed_entropy_and_heat_capacity(
    ch3: Callable[..., Conformer],
) -> None:
    """At 1 atm, CH3's S and C_P match messpf's printed columns."""
    pf = partition_function(Species(name="CH3", conformers=[ch3()]), [300.0, 1000.0])
    # messpf's S is at 1 atm
    thermo = from_partition_function(pf, pressure=pint.Quantity(1, "atm"))
    # Six printed digits; measured agreement 4.5e-6
    assert thermo.entropy / CAL == pytest.approx([46.3994, 60.1893], rel=1e-5)
    assert thermo.heat_capacity / CAL == pytest.approx([9.29285, 14.0939], rel=1e-5)


def test_an_atom_has_the_ideal_gas_values_at_one_bar() -> None:
    """H: C_P = 5/2 R, H - E₀ = 5/2 RT, and CODATA's S°(298.15 K) at 1 bar."""
    h = Conformer(
        symbols=["H"],
        coordinates=[[0.0, 0.0, 0.0]],
        electronic_levels=[ElectronicLevel(energy=0.0, degeneracy=2)],
        zero_energy=-0.5,
    )
    pf = partition_function(Species(name="H", conformers=[h]), [298.15])
    thermo = from_partition_function(pf)
    assert thermo.heat_capacity[0] == pytest.approx(2.5 * R, rel=1e-12)
    assert thermo.thermal_enthalpy[0] == pytest.approx(2.5 * R * 298.15, rel=1e-12)
    # CODATA Key Values: S°(H, g, 298.15 K) = 114.717 ± 0.002 J/(mol K), at 1 bar
    assert thermo.entropy[0] == pytest.approx(114.717, abs=0.002)


def test_heat_capacity_is_the_slope_of_enthalpy_and_of_entropy(
    ch3: Callable[..., Conformer],
) -> None:
    """dH/dT = C_P and dS/dT = C_P/T, by central differences (two conformers)."""
    levels = [
        ElectronicLevel(energy=0.0, degeneracy=2),
        ElectronicLevel(energy=150.0, degeneracy=4),
    ]
    species = Species(
        name="CH3", conformers=[ch3(), ch3(-39.8 + 0.5 * KCAL_PER_MOL, levels)]
    )
    t, h = 500.0, 1e-2
    thermo = from_partition_function(partition_function(species, [t - h, t, t + h]))
    dh, ds = (
        np.diff(x[::2])[0] / (2 * h) for x in (thermo.thermal_enthalpy, thermo.entropy)
    )
    cp = thermo.heat_capacity[1]
    assert dh == pytest.approx(cp, rel=1e-7)
    assert ds == pytest.approx(cp / t, rel=1e-7)

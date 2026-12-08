"""Tests of the RRHO partition functions, against a saved messpf run."""

import numpy as np
import pint
import pytest
from ktdata.species import Conformer, ElectronicLevel, Species

import autotherm
from autotherm.pf import partition_function

#: 1 kcal/mol, in hartree per molecule.
KCAL_PER_MOL = pint.UnitRegistry()("1 kcal / mol").m_as("hartree / particle")


def ch3(
    zero_energy: float = -39.8, levels: list[ElectronicLevel] | None = None
) -> Conformer:
    """Return CH3 as in the MESS prior art (the input of the saved messpf run)."""
    return Conformer(
        symbols=["C", "H", "H", "H"],
        coordinates=[
            [0.0, 0.0, 0.0],
            [1.08, 0.0, 0.0],
            [-0.54, 0.935, 0.0],
            [-0.54, -0.935, 0.0],
        ],
        frequencies=[619.0, 1262.0, 1262.0, 3186.0, 3275.0, 3275.0],
        symmetry_factor=6.0,
        electronic_levels=levels or [ElectronicLevel(energy=0.0, degeneracy=2)],
        zero_energy=zero_energy,
    )


def test_partition_function_records_autotherm_and_its_version() -> None:
    """The output names autotherm and the version that computed it."""
    out = partition_function(Species(name="CH3", conformers=[ch3()]), [300.0])
    assert out.program == "autotherm"
    assert out.program_version == autotherm.__version__


def test_partition_function_of_ch3_match_messpf() -> None:
    """CH3 matches messpf's pf.dat to its six printed digits."""
    out = partition_function(Species(name="CH3", conformers=[ch3()]), [300.0, 1000.0])
    assert out.z0 == pytest.approx([63.8035, 68.2698], rel=1e-6)
    assert out.z1 == pytest.approx([0.010631, 0.00445846], rel=1e-5)
    assert out.z2 == pytest.approx([-3.00251e-05, -2.82455e-06], rel=1e-4)


def test_partition_function_of_an_atom_have_exact_derivatives() -> None:
    """An atom's derivatives are translation's alone: 3/(2T) and -3/(2T²)."""
    h = Conformer(
        symbols=["H"],
        coordinates=[[0.0, 0.0, 0.0]],
        electronic_levels=[ElectronicLevel(energy=0.0, degeneracy=2)],
        zero_energy=-0.5,
    )
    t = np.array([300.0, 1000.0])
    out = partition_function(Species(name="H", conformers=[h]), t)
    assert out.z1 == pytest.approx(1.5 / t, rel=1e-12)
    assert out.z2 == pytest.approx(-1.5 / t**2, rel=1e-12)


def test_partition_function_of_one_scalar_temperature_give_one_value() -> None:
    """A scalar T gives arrays of one value, not a broadcast error."""
    out = partition_function(Species(name="CH3", conformers=[ch3()]), 300.0)
    assert out.z0.shape == (1,)


def test_partition_function_derivatives_match_finite_differences() -> None:
    """Z_1 and Z_2 match central differences of Z_0 (two conformers, two levels)."""
    levels = [
        ElectronicLevel(energy=0.0, degeneracy=2),
        ElectronicLevel(energy=150.0, degeneracy=4),
    ]
    species = Species(
        name="CH3", conformers=[ch3(), ch3(-39.8 + 0.5 * KCAL_PER_MOL, levels)]
    )
    t, h = 500.0, 1e-2
    z0 = partition_function(species, [t - h, t, t + h]).z0
    out = partition_function(species, [t])
    assert out.z1[0] == pytest.approx((z0[2] - z0[0]) / (2 * h), rel=1e-7)
    # A second difference in float64 is good to about 1e-5
    assert out.z2[0] == pytest.approx((z0[2] - 2 * z0[1] + z0[0]) / h**2, rel=1e-5)


def test_partition_function_of_two_conformers_add_a_boltzmann_term() -> None:
    """Two identical CH3 1 kcal/mol apart raise Z_0 by ln(1 + e^(-ΔE/RT))."""
    one = partition_function(Species(name="CH3", conformers=[ch3()]), [300.0])
    two = partition_function(
        Species(name="CH3", conformers=[ch3(), ch3(-39.8 + KCAL_PER_MOL)]), [300.0]
    )
    # ln(1 + e^(-1 / (0.0019872 * 300))) = 0.17131
    assert two.z0[0] - one.z0[0] == pytest.approx(0.17131, abs=1e-5)


def test_partition_function_of_a_linear_molecule_use_one_moment() -> None:
    """CO2's Z_1 at 10 K is translation's 3/(2T) plus the linear rotor's 1/T."""
    co2 = Conformer(
        symbols=["O", "C", "O"],
        coordinates=[[-1.16, 0.0, 0.0], [0.0, 0.0, 0.0], [1.16, 0.0, 0.0]],
        frequencies=[667.0, 667.0, 1333.0, 2349.0],
        symmetry_factor=2.0,
        electronic_levels=[ElectronicLevel(energy=0.0, degeneracy=1)],
        zero_energy=-188.0,
    )
    out = partition_function(Species(name="CO2", conformers=[co2]), [10.0])
    # The vibrations are frozen out at 10 K
    assert out.z1[0] == pytest.approx(2.5 / 10.0, rel=1e-6)

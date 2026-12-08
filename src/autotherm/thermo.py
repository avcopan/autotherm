"""Calculate thermochemical functions from partition function data."""

from dataclasses import dataclass

import numpy as np
import pint
from ktdata.partition import PartitionFunctionOutput
from numpy.typing import ArrayLike

#: The standard-state pressure, 1 bar.
STANDARD_PRESSURE = pint.Quantity(1, "bar")

#: The gas constant, in J/(mol K).
R = pint.Quantity("molar_gas_constant").m_as("J / mol / K")


def heat_capacity(t: ArrayLike, z1: ArrayLike, z2: ArrayLike) -> np.ndarray:
    """Return the constant-pressure heat capacity, C_P = R (1 + 2T Z_1 + T² Z_2).

    Args:
        t: Temperatures, in K.
        z1: d ln Q/dT at each temperature, in K⁻¹.
        z2: d² ln Q/dT² at each temperature, in K⁻².

    Returns:
        C_P at each temperature, in J/(mol K).
    """
    t, z1, z2 = (np.asarray(a, dtype=float) for a in (t, z1, z2))
    return R * (1 + 2 * t * z1 + t**2 * z2)


def thermal_enthalpy(t: ArrayLike, z1: ArrayLike) -> np.ndarray:
    """Return the enthalpy above the ground state, H - E₀ = R (T + T² Z_1).

    Args:
        t: Temperatures, in K.
        z1: d ln Q/dT at each temperature, in K⁻¹.

    Returns:
        H - E₀ at each temperature, in J/mol.
    """
    t, z1 = (np.asarray(a, dtype=float) for a in (t, z1))
    return R * (t + t**2 * z1)


def entropy(
    t: ArrayLike,
    z0: ArrayLike,
    z1: ArrayLike,
    *,
    pressure: pint.Quantity = STANDARD_PRESSURE,
) -> np.ndarray:
    """Return the entropy, S = R (1 + ln v + Z_0 + T Z_1), with v = k_B T/P.

    v is the volume per molecule, in cm³, because Z_0 is ln Q with Q per cm³.

    Args:
        t: Temperatures, in K.
        z0: ln Q at each temperature, with Q per cm³.
        z1: d ln Q/dT at each temperature, in K⁻¹.
        pressure: The pressure, in any pressure unit; the standard state, 1 bar, by
            default.

    Returns:
        S at each temperature, in J/(mol K).
    """
    t, z0, z1 = (np.asarray(a, dtype=float) for a in (t, z0, z1))
    kt = pint.Quantity(t, "K") * pint.Quantity("boltzmann_constant")
    v = kt / pressure  # per molecule
    return R * (1 + np.log(v.m_as("cm**3")) + z0 + t * z1)


@dataclass(frozen=True)
class Thermo:
    """Thermochemistry on a grid of temperatures: a snapshot, not a function of T.

    Made from a partition function (`from_partition_function`) or, later, by
    evaluating a fit on any grid, so the two compare point by point.

    Attributes:
        temperatures: Temperatures, in K.
        heat_capacity: C_P at each temperature, in J/(mol K).
        thermal_enthalpy: H - E₀ at each temperature, in J/mol.
        entropy: S at each temperature and `pressure`, in J/(mol K).
        pressure: The pressure S refers to, as given.
    """

    temperatures: np.ndarray
    heat_capacity: np.ndarray
    thermal_enthalpy: np.ndarray
    entropy: np.ndarray
    pressure: pint.Quantity = STANDARD_PRESSURE


def from_partition_function(
    pf: PartitionFunctionOutput, *, pressure: pint.Quantity = STANDARD_PRESSURE
) -> Thermo:
    """Return C_P, H - E₀ and S at the partition function's temperatures.

    Args:
        pf: Z_0, Z_1 and Z_2 at each temperature, from any back-end.
        pressure: The pressure for S, in any pressure unit; the standard state,
            1 bar, by default.

    Returns:
        The table at ``pf.temperatures``, in their order.
    """
    t = pf.temperatures
    return Thermo(
        temperatures=t,
        heat_capacity=heat_capacity(t, pf.z1, pf.z2),
        thermal_enthalpy=thermal_enthalpy(t, pf.z1),
        entropy=entropy(t, pf.z0, pf.z1, pressure=pressure),
        pressure=pressure,
    )

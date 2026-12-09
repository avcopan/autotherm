"""Preparation: stored data and treatment options to a final `ktdata.Conformer`.

The top layer of autotherm (`fit` ← `thermo` ← `pf` ← `prep`): it calls
autogeom's vibrational analysis, applies the treatment choices (the near-zero
cutoff, E₀, the scale factors), and assembles the model. It contains no
projection code.
"""

from collections.abc import Sequence

import numpy as np
import pint
from autogeom import Geometry
from autogeom.vib import PESPoint, vibrational_analysis
from ktdata.species import Conformer, ElectronicLevel
from numpy.typing import ArrayLike

#: Default near-zero cutoff, in cm⁻¹: a mode below it is an error.
MIN_FREQUENCY = 10.0


def conformer(  # noqa: PLR0913
    geometry: Geometry,
    hessian: ArrayLike,
    electronic_energy: float,
    *,
    symmetry_factor: float,
    excited_levels: Sequence[ElectronicLevel] = (),
    ground_degeneracy: int | None = None,
    zpve_scale: float = 1.0,
    frequency_scale: float = 1.0,
    min_frequency: float = MIN_FREQUENCY,
) -> Conformer:
    """Build a final conformer model from a stored geometry, Hessian, and energy.

    `autogeom.vib.vibrational_analysis` projects the Hessian (3N - 6 modes, or
    3N - 5 for a linear geometry by `autogeom.rotor_kind`). Every mode below
    `min_frequency` is an error. E₀ = E_elec + zpve_scale · Σ ½ h c nu, from the
    unscaled frequencies, and the model keeps frequency_scale · nu.

    Args:
        geometry: The stationary point's geometry, in Å, with its charge and spin.
        hessian: Cartesian Hessian, ``(3N, 3N)``, in hartree/bohr² (AutoStorage's
            units).
        electronic_energy: Electronic energy, in hartree.
        symmetry_factor: Rotational symmetry number, from the caller.
        excited_levels: Electronic levels above the ground level, in cm⁻¹.
        ground_degeneracy: Ground-level degeneracy, if not 2S + 1 (O(³P₂): 5).
        zpve_scale: Scale factor for the zero-point energy, λ₀.
        frequency_scale: Scale factor for the frequencies the model keeps.
        min_frequency: Smallest allowed frequency, in cm⁻¹.

    Returns:
        The conformer, with scaled frequencies and E₀ as its zero energy.

    Raises:
        ValueError: Some modes are below `min_frequency`; the message lists them
            all, imaginary ones as negative numbers.
    """
    point = PESPoint(geometry=geometry, hessian=np.asarray(hessian, dtype=float))
    frequencies = vibrational_analysis(point).frequencies

    low = frequencies[frequencies < min_frequency]
    if low.size:
        listed = ", ".join(f"{f:.1f}" for f in low)
        msg = f"Modes below {min_frequency} cm⁻¹ (imaginary as negative): {listed}"
        raise ValueError(msg)

    zero_energy = electronic_energy + zpve_scale * zero_point_energy(frequencies)
    return Conformer(
        geometry=geometry,
        frequencies=(frequency_scale * frequencies).tolist(),
        symmetry_factor=symmetry_factor,
        zero_energy=zero_energy,
        excited_levels=list(excited_levels),
        ground_degeneracy=ground_degeneracy,
    )


def zero_point_energy(frequencies: ArrayLike) -> float:
    """Return the harmonic zero-point energy, Σ ½ h c nu, in hartree.

    Args:
        frequencies: Real frequencies, in cm⁻¹.

    Returns:
        The zero-point energy per molecule, in hartree.
    """
    nu = pint.Quantity(np.sum(np.asarray(frequencies, dtype=float)), "1/cm")
    hc = pint.Quantity("planck_constant * speed_of_light")
    return float((0.5 * hc * nu).m_as("hartree"))

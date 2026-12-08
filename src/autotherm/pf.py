"""RRHO partition functions: ln Q per cm³ and its first two T-derivatives.

Each term of ln q returns a ``(3, n)`` array, its rows ln q, d ln q/dT and
d² ln q/dT² at the ``n`` temperatures, so a conformer's terms add with ``+``.
"""

from collections.abc import Sequence

import numpy as np
import pint
from ktdata.partition import PartitionFunctionOutput
from ktdata.species import Conformer, ElectronicLevel, Species
from numpy.typing import ArrayLike
from scipy.special import logsumexp, softmax

from ._version import __version__

#: Most abundant isotope masses, in amu, as in MESS's ``atom.cc``.
MASSES = {
    "H": 1.007825,
    "He": 4.00260325,
    "C": 12.0,
    "N": 14.00307,
    "O": 15.99491,
    "F": 18.9984,
    "Si": 27.97693,
    "P": 30.97376,
    "S": 31.9720,
    "Cl": 34.96885271,
    "Ar": 39.962383124,
}

#: A conformer is linear when its smallest moment of inertia over the next is
#: below this (MESS's rule, ``model.cc``).
LINEAR_RATIO = 1e-5


def masses(symbols: Sequence[str]) -> np.ndarray:
    """Return the mass of each atom, in amu.

    Args:
        symbols: Atomic symbols, e.g. ``["C", "H", "H", "H"]``.

    Returns:
        The most abundant isotope's mass for each symbol, in order.

    Raises:
        KeyError: A symbol is not in `MASSES`.
    """
    return np.array([MASSES[symbol] for symbol in symbols])


def inertia_moments(symbols: Sequence[str], coordinates: ArrayLike) -> np.ndarray:
    """Return the principal moments of inertia, in amu Å², ascending.

    Args:
        symbols: Atomic symbols, giving the masses.
        coordinates: Cartesian coordinates, in Å, shape ``(N, 3)``.

    Returns:
        The three eigenvalues of the inertia tensor about the center of mass.
    """
    m = masses(symbols)
    r = np.asarray(coordinates, dtype=float)

    # 1. Shift to center of mass
    r = r - m @ r / m.sum()

    # 2. I = sum_i m_i (r_i * r_i 1 - r_i r_i^T)
    inertia = np.sum(m * np.sum(r * r, axis=1)) * np.eye(3) - (m[:, None] * r).T @ r
    return np.linalg.eigvalsh(inertia)


def translation(mass: float, t: np.ndarray, *, volume: pint.Quantity) -> np.ndarray:
    """Return the translational log partition function and its T-derivatives.

    q̄_trans = (√(2π k_B T)/h)³ √(m³), per unit volume. q ∝ T^(3/2); the volume
    only shifts ln q.

    Args:
        mass: The molecule's mass, in amu.
        t: Temperatures, in K.
        volume: The volume q is per, e.g. ``pint.Quantity(1, "cm**3")``.

    Returns:
        ``(3, n)``: log(q), d log(q) / dT, d^2 log(q) / dT^2, with q per ``volume``.

    Raises:
        pint.DimensionalityError: ``volume`` is not a volume.
    """
    kt = pint.Quantity(t, "K") * pint.Quantity("boltzmann_constant")
    m = pint.Quantity(mass, "amu")
    q = (np.sqrt(2 * np.pi * kt) / pint.Quantity("planck_constant")) ** 3 * np.sqrt(
        m**3
    )
    log_q = np.log((q * volume).m_as(""))
    return np.stack([log_q, 3 / (2 * t), -3 / (2 * t**2)])


def rotation(moments: np.ndarray, symmetry_factor: float, t: np.ndarray) -> np.ndarray:
    """Return the rigid-rotor ln q and its T-derivatives.

    Nonlinear: q_rot = (8π²/sigma) (√(2π k_B T)/h)³ √(I₁ I₂ I₃), so q ∝ T^(3/2).
    Linear (`LINEAR_RATIO`): q_rot = 8π² I k_B T / (sigma h²), so q ∝ T.

    Args:
        moments: Principal moments of inertia, in amu Å², ascending.
        symmetry_factor: sigma, the rotational symmetry number.
        t: Temperatures, in K.

    Returns:
        ``(3, n)``: ln q, d ln q/dT, d² ln q/dT².
    """
    h, sigma = pint.Quantity("planck_constant"), symmetry_factor
    kt = pint.Quantity(t, "K") * pint.Quantity("boltzmann_constant")
    i1, i2, i3 = pint.Quantity(np.asarray(moments), "amu * angstrom**2")
    if i1 / i2 < LINEAR_RATIO:
        q = 8 * np.pi**2 * i2 * kt / (sigma * h**2)
        return np.stack([np.log(q.m_as("")), 1 / t, -1 / t**2])
    thermal = np.sqrt(2 * np.pi * kt) / h  # √(2π k_B T)/h
    q = 8 * np.pi**2 / sigma * thermal**3 * np.sqrt(i1 * i2 * i3)
    return np.stack([np.log(q.m_as("")), 3 / (2 * t), -3 / (2 * t**2)])


def vibration(frequencies: Sequence[float], t: np.ndarray) -> np.ndarray:
    """Return the harmonic ln q, from the ground state, and its T-derivatives.

    q_vib = Π_k 1/(1 - e^(-ħω_k/k_B T)), with ħω_k = h c nu_k: no zero-point term,
    since E₀ already holds the ZPVE. With xₖ = ħωₖ/(k_B T) and the mean
    occupation nₖ = 1/(e^(xₖ) - 1)::

        ∂ ln q/∂T   = Σₖ nₖ xₖ/T
        ∂² ln q/∂T² = Σₖ nₖ xₖ/T² [xₖ (1 + nₖ) - 2]

    Args:
        frequencies: Real frequencies, in cm⁻¹; empty for an atom.
        t: Temperatures, in K.

    Returns:
        ``(3, n)``: ln q, d ln q/dT, d² ln q/dT², each summed over the modes.
    """
    hc = pint.Quantity("planck_constant * speed_of_light")
    kt = pint.Quantity(t, "K") * pint.Quantity("boltzmann_constant")  # (n,)
    nu = pint.Quantity(
        np.asarray(frequencies, dtype=float)[:, None], "1/cm"
    )  # (modes, 1)
    x = (hc * nu / kt).m_as("")  # ħω/(k_B T), (modes, n)
    q = np.prod(1 / (1 - np.exp(-x)), axis=0)
    n = 1 / (np.exp(x) - 1)  # mean occupation of each mode
    d1 = np.sum(n * x / t, axis=0)
    d2 = np.sum(n * x / t**2 * (x * (1 + n) - 2), axis=0)
    return np.stack([np.log(q), d1, d2])


def boltzmann_sum(log_q: np.ndarray, energies: ArrayLike, t: np.ndarray) -> np.ndarray:
    """Return ln Q and its T-derivatives, for Q = Σᵢ qᵢ e^(-Eᵢ/k_B T).

    With aᵢ = ln qᵢ - Eᵢ/(k_B T) and pᵢ = e^(aᵢ)/Q, the population of term i::

        ∂ ln Q/∂T   = Σᵢ pᵢ ∂aᵢ/∂T
        ∂² ln Q/∂T² = Σᵢ pᵢ [(∂aᵢ/∂T)² + ∂²aᵢ/∂T²] - (∂ ln Q/∂T)²

    where ∂aᵢ/∂T = ∂ ln qᵢ/∂T + Eᵢ/(k_B T²) and
    ∂²aᵢ/∂T² = ∂² ln qᵢ/∂T² - 2Eᵢ/(k_B T³).

    Numerically, ln Q = logsumexp(a) and pᵢ = softmax(a)ᵢ, which stay finite
    when the qᵢ are large.

    Args:
        log_q: ``(m, 3, n)``: each state's ln q_i and its T-derivatives.
        energies: ``(m,)``: each state's energy over k_B, in K.
        t: Temperatures, in K.

    Returns:
        ``(3, n)``: ln Q, d ln Q/dT, d² ln Q/dT².
    """
    e = np.asarray(energies, dtype=float)[:, None]
    a = log_q[:, 0] - e / t
    a1 = log_q[:, 1] + e / t**2  # ∂aᵢ/∂T
    a2 = log_q[:, 2] - 2 * e / t**3  # ∂²aᵢ/∂T²
    p = softmax(a, axis=0)
    z1 = np.sum(p * a1, axis=0)
    z2 = np.sum(p * (a1**2 + a2), axis=0) - z1**2
    return np.stack([logsumexp(a, axis=0), z1, z2])


def electronic(levels: Sequence[ElectronicLevel], t: np.ndarray) -> np.ndarray:
    """Return the electronic ln q and its T-derivatives.

    q_elec = Σ_n g_n e^(-(E_n - E_0)/k_B T), a Boltzmann sum with ln q_n = ln g_n.

    Args:
        levels: Electronic levels, energies in cm⁻¹ above the lowest.
        t: Temperatures, in K.

    Returns:
        ``(3, n)``: ln q, d ln q/dT, d² ln q/dT².
    """
    log_g = np.zeros((len(levels), 3, t.size))
    log_g[:, 0] = np.log([level.degeneracy for level in levels])[:, None]
    hc = pint.Quantity("planck_constant * speed_of_light")
    nu = pint.Quantity(np.array([level.energy for level in levels]), "1/cm")
    energies = (hc * nu / pint.Quantity("boltzmann_constant")).m_as("K")
    return boltzmann_sum(log_g, energies, t)


def conformer_log_q(conformer: Conformer, t: np.ndarray) -> np.ndarray:
    """Return one conformer's ln q, relative to its own E₀, and its T-derivatives.

    Args:
        conformer: The final model (frequencies projected and scaled).
        t: Temperatures, in K.

    Returns:
        ``(3, n)``: ln q, d ln q/dT, d² ln q/dT².
    """
    m = masses(conformer.symbols)
    # Per cm³, as ktdata's PartitionFunctionOutput (z0) and MESS have it
    log_q = translation(m.sum(), t, volume=pint.Quantity(1, "cm**3"))
    log_q += electronic(conformer.electronic_levels, t)
    if conformer.is_atom:
        return log_q
    moments = inertia_moments(conformer.symbols, conformer.coordinates)
    log_q += rotation(moments, conformer.symmetry_factor, t)
    log_q += vibration(conformer.frequencies, t)
    return log_q


def partition_function(
    species: Species, temperatures: ArrayLike
) -> PartitionFunctionOutput:
    """Return ln Q per cm³ and its first two T-derivatives (RRHO, analytic).

    The conformers combine as MESS's ``Union``: a Boltzmann sum over their E₀,
    relative to the lowest.

    Args:
        species: The species, a list of final conformer models.
        temperatures: Temperatures, in K.

    Returns:
        T, Z_0, Z_1, Z_2, with ``program="autotherm"`` and ``program_version`` set
        to the installed autotherm's ``__version__``.
    """
    t = np.atleast_1d(np.asarray(temperatures, dtype=float))
    log_q = np.stack([conformer_log_q(c, t) for c in species.conformers])
    e0 = np.array([c.zero_energy for c in species.conformers])
    de = pint.Quantity(e0 - species.ground_energy, "hartree")  # per molecule
    energies = (de / pint.Quantity("boltzmann_constant")).m_as("K")
    z0, z1, z2 = boltzmann_sum(log_q, energies, t)
    return PartitionFunctionOutput(
        temperatures=t,
        z0=z0,
        z1=z1,
        z2=z2,
        program="autotherm",
        program_version=__version__,
    )

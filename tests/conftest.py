"""Fixtures shared across test files."""

from collections.abc import Callable

import pytest
from ktdata.species import Conformer, ElectronicLevel


def _ch3(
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


@pytest.fixture
def ch3() -> Callable[..., Conformer]:
    """Build CH3, optionally with another zero energy or electronic levels."""
    return _ch3

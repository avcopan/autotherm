"""Fixtures shared across test files."""

from collections.abc import Callable

import pytest
from autogeom import Geometry
from ktdata.species import Conformer, ElectronicLevel


def _ch3(
    zero_energy: float = -39.8, excited_levels: list[ElectronicLevel] | None = None
) -> Conformer:
    """Return CH3 as in the MESS prior art (the input of the saved messpf run)."""
    return Conformer(
        geometry=Geometry(
            symbols=["C", "H", "H", "H"],
            coordinates=[
                [0.0, 0.0, 0.0],
                [1.08, 0.0, 0.0],
                [-0.54, 0.935, 0.0],
                [-0.54, -0.935, 0.0],
            ],
            charge=0,
            spin=1,
        ),
        frequencies=[619.0, 1262.0, 1262.0, 3186.0, 3275.0, 3275.0],
        symmetry_factor=6.0,
        excited_levels=excited_levels or [],
        zero_energy=zero_energy,
    )


@pytest.fixture
def ch3() -> Callable[..., Conformer]:
    """Build CH3, optionally with another zero energy or excited levels."""
    return _ch3

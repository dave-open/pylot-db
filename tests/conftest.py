"""Fixtures for the pylot-db tests.

The geometry and factories live in ``boxboat.py`` next door: pytest runs with
``--import-mode=importlib``, which does not put the tests directory on
sys.path, so the shared module is made importable by the ``pythonpath``
setting in the root pyproject. It is uniquely named on purpose -- two
packages both exposing a module called ``conftest`` would collide.
"""

import numpy as np
import pytest

from boxboat import BOX_FACES, BOX_VERTICES, make_dataset, make_library


@pytest.fixture
def library(tmp_path):
    """An open, empty boxboat library."""
    with make_library(tmp_path / "boxboat.pylot") as lib:
        yield lib


@pytest.fixture
def populated(library):
    """A library with one condition, one mesh and one result."""
    condition = library.add_condition(
        trim=0.0, heel=0.0, z_origin=-4.0, application_point=[30.0, 0.0, -2.0], label="design"
    )
    mesh = library.add_mesh(
        condition_id=condition.id,
        vertices=BOX_VERTICES,
        faces=BOX_FACES,
        pct=2.0,
        iterations=20,
    )
    result = library.add_result(
        mesh_id=mesh.id,
        data=make_dataset(),
        water_depth=np.inf,
        solver_name="Capytaine",
        solver_version="2.3.1",
    )
    return library, condition, mesh, result

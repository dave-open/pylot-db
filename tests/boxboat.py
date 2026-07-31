"""The boxboat fixture geometry and dataset factory.

A boxboat-shaped fixture: 60 x 20 x 10, symmetric about y, origin at stern /
centerline / keel. Small enough to write out by hand, which matters -- a
fixture nobody can check is a fixture nobody trusts.
"""

import numpy as np
import xarray as xr

from pylot_db.storage import Library

BOX_VERTICES = np.array(
    [
        [0.0, -10.0, 0.0],
        [60.0, -10.0, 0.0],
        [60.0, 10.0, 0.0],
        [0.0, 10.0, 0.0],
        [0.0, -10.0, 10.0],
        [60.0, -10.0, 10.0],
        [60.0, 10.0, 10.0],
        [0.0, 10.0, 10.0],
    ]
)

# Outward-facing triangles, matching pylot-bem's hull.py exactly.
#
# These used to be wound the other way, which is invisible in this package --
# nothing here solves, so a normal is just a number. It is not invisible next
# door: three pylot-bem test modules imported this box and put it through
# Capytaine, and an inside-out hull gives a heave added mass of about
# -47,000,000 where the same box wound correctly gives +13,500,000. Negative
# added mass in heave is not a thing. The waterline cut even lands on a
# different face count.
#
# Nothing caught it because every one of those tests asserts on structure --
# ids, grids, counts -- and none on the sign of the physics.
BOX_FACES = np.array(
    [
        [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
        [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7],
    ]
)  # fmt: skip

DOFS = ["Surge", "Sway", "Heave", "Roll", "Pitch", "Yaw"]


def make_library(path, **overrides):
    """Create a boxboat library, with any field overridden."""
    kwargs = {
        "vessel_name": "Boxboat",
        "origin_description": "stern, centerline, keel",
        "vertices": BOX_VERTICES,
        "faces": BOX_FACES,
        "is_xz_symmetric": True,
        "description": "a box that floats",
    }
    kwargs.update(overrides)
    return Library.create(path, **kwargs)


def make_dataset(omegas=(0.2, 0.5, 0.9), directions=(0.0, 90.0, 180.0), seed=7):
    """A dataset shaped like Capytaine's output, including a complex variable.

    Deliberately uses an unequal number of frequencies and directions where the
    caller allows it: a square grid can hide a transposition.

    ``directions`` is given in **degrees**, for readability, and stored in
    **radians** -- because that is what Capytaine emits and therefore what
    every reader of a real dataset has to cope with. This fixture used to store
    degrees, which made storage look like it round-tripped the field when in
    fact it was recording radians against a docstring that said degrees. A
    fixture that is easier than the real thing tests the fixture.
    """
    n_omega, n_dir = len(omegas), len(directions)
    rng = np.random.default_rng(seed)
    return xr.Dataset(
        {
            "added_mass": (
                ("omega", "radiating_dof", "influenced_dof"),
                rng.random((n_omega, 6, 6)),
            ),
            "radiation_damping": (
                ("omega", "radiating_dof", "influenced_dof"),
                rng.random((n_omega, 6, 6)),
            ),
            "excitation_force": (
                ("omega", "wave_direction", "influenced_dof"),
                rng.random((n_omega, n_dir, 6)) + 1j * rng.random((n_omega, n_dir, 6)),
            ),
        },
        coords={
            "omega": list(omegas),
            "wave_direction": np.radians(directions),
            "radiating_dof": DOFS,
            "influenced_dof": DOFS,
        },
        attrs={"capytaine_version": "2.3.1"},
    )

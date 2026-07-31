"""Solver output to ``mafredo.Hyddb1``, via ``create_from_data``.

Lives on the **read** side: building a runtime database from a stored one is
what an end user does, and it needs nothing from the calculation stack -- only
numpy, xarray and mafredo. Assembly (:mod:`pylot_db.assembly`) calls it too.

Not via ``create_from_capytaine_dataset``, for a structural reason: a
hydrodynamic database is assembled from **several** results (spec 02 section 3)
-- radiation from one, diffraction from another, frequency bands from different
meshes -- so there is often no single dataset to hand over. ``create_from_data``
takes the arrays that assembly already produces.

The cost is that every conversion the other route applied silently now happens
here, explicitly, with a test each. ``set_data`` stores what it is given: no
units, no conventions, no checks beyond shape.

See the pylot specification, ``04_solver_and_results.md`` section 7.
"""

import numpy as np
import xarray as xr
from mafredo.helpers import Symmetry
from mafredo.hyddb1 import Hyddb1

from pylot_db.entities import FloatArray

__all__ = ["DOF_ORDER", "HALF_CIRCLE_TOLERANCE", "STORED_RHO", "BridgeError", "to_hyddb1"]

# Surge, sway, heave, roll, pitch, yaw -- the order mafredo indexes 0..5 by.
DOF_ORDER = ("Surge", "Sway", "Heave", "Roll", "Pitch", "Yaw")

# How far past 180 degrees a direction grid may stray and still count as a
# half circle. A user entering 0:180:45 gets exact values; this only absorbs
# the float noise of a grid built by repeated addition.
HALF_CIRCLE_TOLERANCE = 1e-6

# Capytaine is run in SI (see pylot_bem.solver.KG_PER_TONNE), so its output is
# newtons and kilograms. mafredo stores kN and mt.
N_TO_KN = 1e-3
KG_TO_MT = 1e-3

# The density every stored result is normalised to, in t/m3.  Solves run at
# this and nothing else (``pylot_bem.solver.SOLVE_RHO``), so a stored dataset
# is per unit density and the delivery factor is simply the density wanted.
#
# It lives here as well as in the solver because this module is where it is
# *applied*, and ``pylot_db`` may not import the solver.  The two are checked
# against each other by ``pylot_bem`` at solve time.
STORED_RHO = 1.0


class BridgeError(Exception):
    """The dataset cannot be converted into a Hyddb1."""


def _in_mafredo_dof_order(dataset: xr.Dataset) -> xr.Dataset:
    """Reindex both dof dimensions into mafredo's 0..5 order.

    Capytaine labels degrees of freedom by name and promises no particular
    order. Taking them as they arrive would silently permute a 6x6 matrix --
    roll and pitch exchanged is plausible-looking output that nothing
    downstream could detect.

    Done on the **dataset**, in one selection. Reordering a single DataArray
    and assigning it back does nothing: xarray realigns the assignment against
    the dataset's existing index and puts it straight back the way it was.

    Raises:
        BridgeError: If any of the six is absent.
    """
    for dim in ("radiating_dof", "influenced_dof"):
        if dim not in dataset.dims:
            continue
        available = list(dataset[dim].values)
        missing = [name for name in DOF_ORDER if name not in available]
        if missing:
            raise BridgeError(
                f"dataset is missing degrees of freedom {missing} on {dim!r}; "
                f"found {available}. mafredo indexes 0..5 as {list(DOF_ORDER)}"
            )

    selection = {dim: list(DOF_ORDER) for dim in ("radiating_dof", "influenced_dof") if dim in dataset.dims}
    return dataset.sel(selection)


def to_hyddb1(
    dataset: xr.Dataset,
    *,
    rho: float,
    application_point: FloatArray | None = None,
    is_xz_symmetric: bool = False,
) -> Hyddb1:
    """Build a runtime database from an assembled result dataset.

    Args:
        dataset: Carrying ``added_mass``, ``radiation_damping`` and
            ``excitation_force``, on an ``omega`` grid, with a
            ``wave_direction`` coordinate in **radians** as Capytaine emits it.
            Stored **per unit density** -- see :data:`STORED_RHO`.
        rho: Water density to deliver at [t/m3], e.g. 1.025. **Required, with
            no default.** Every quantity here is linear in density and the
            stored dataset carries none of it, so a forgotten argument would
            hand back a database that is wrong by a factor of about 1.025 and
            looks entirely plausible. Making it explicit is the only thing
            standing between a caller and that.
        application_point: ``(3,)`` in **diffraction space**, or ``None`` when
            it coincides with the phase origin. The phase origin is diffraction
            ``(0, 0)`` by construction (spec 01 section 5.1), so the offset
            mafredo carries is simply its negation.
        is_xz_symmetric: Whether the **floating body** is symmetric about its
            XZ plane -- the hull declared symmetric *and* the condition
            unheeled. When it is, and the dataset covers only 0..180
            degrees, the other half of the circle is the mirror image and is
            filled in here. See :func:`_expand_half_circle`.

            Defaults to ``False``, which leaves the data exactly as given.
            A wrong ``True`` would invent the entire port half of a database,
            so it is never guessed from the geometry: the caller knows the
            condition's heel and this function does not.

    Returns:
        A ``Hyddb1`` in mafredo's units: mt, kN, degrees, radians of phase, at
        the density asked for, covering the **full circle**.

    Raises:
        BridgeError: If required variables or degrees of freedom are missing,
            an array does not have the layout mafredo requires, or ``rho`` is
            not positive.
    """
    if not rho > 0.0:
        raise BridgeError(f"rho must be positive, got {rho!r} t/m3")
    for required in ("added_mass", "radiation_damping", "excitation_force"):
        if required not in dataset.data_vars:
            raise BridgeError(f"dataset has no {required!r}; it carries {sorted(dataset.data_vars)}")

    dataset = _in_mafredo_dof_order(dataset)
    omega = np.asarray(dataset["omega"].values, dtype=float)

    # rad -> deg. No offset: wave_direction is the direction of *travel* in
    # both conventions (spec 04 section 7.4). mafredo's own docstring says
    # "coming from" and is wrong; do not take it as the reference.
    directions = np.degrees(np.asarray(dataset["wave_direction"].values, dtype=float))

    # kg -> mt, N -> kN, and per-unit-density -> the density asked for. All
    # three are the same kind of operation -- a constant factor applied once,
    # at the boundary -- so they are applied together.
    #
    # Density scales the amplitude and never the phase: that is what makes the
    # normalisation valid, and it is measured rather than assumed
    # (pylot_bem tests/test_rho_scaling.py).
    density = rho / STORED_RHO
    axes = ("omega", "radiating_dof", "influenced_dof")
    added_mass = dataset["added_mass"].transpose(*axes).values * KG_TO_MT * density
    damping = dataset["radiation_damping"].transpose(*axes).values * N_TO_KN * density

    force = dataset["excitation_force"].transpose("influenced_dof", "omega", "wave_direction")
    amplitudes = np.abs(force.values) * N_TO_KN * density
    phases = np.angle(force.values)

    _check_layout(added_mass, damping, amplitudes, phases, omega, directions)

    phase_origin = (0.0, 0.0)
    if application_point is not None:
        point = np.asarray(application_point, dtype=float)
        # Phase origin relative to the application point. The phase origin is
        # diffraction (0, 0); only x and y mean anything (spec 01 section 5.1).
        phase_origin = (-float(point[0]), -float(point[1]))

    database = Hyddb1.create_from_data(
        omega, added_mass, damping, directions, amplitudes, phases, phase_origin=phase_origin
    )
    if is_xz_symmetric:
        _expand_half_circle(database, directions)
    return database


def _expand_half_circle(database: Hyddb1, directions: FloatArray) -> None:
    """Mirror 0..180 onto 180..360 for a symmetric body, in place.

    Solving the port half of a symmetric hull computes numbers that are
    already known, so a caller may reasonably solve only 0..180 -- and doing
    that is only safe because of this function.
    Without it a delivered database simply has no data past 180, and mafredo
    interpolates *through the gap*: measured on a tanker, beam seas from port
    came back at 431 kN of sway where starboard gave 64 000, with nothing to
    indicate anything was wrong.

    Done **eagerly**, not by setting ``Hyddb1.symmetry`` and letting mafredo
    expand on demand. Its lazy path is order-sensitive: asking for a
    direction past 180 first grows the direction grid with interpolated
    values, and the expansion afterwards mirrors that corrupted grid.
    Expanding once, here, means every database handed out covers the whole
    circle and carries ``Symmetry.No``, whatever is done to it next.

    Silently does nothing when the data already reaches past 180 -- a caller
    that solved the full circle on a symmetric hull is not wrong, just
    thorough, and mirroring that would duplicate what is already there.
    """
    if directions.size < 2 or float(np.max(directions)) > 180.0 + HALF_CIRCLE_TOLERANCE:
        return
    if float(np.min(directions)) < -HALF_CIRCLE_TOLERANCE:
        return
    database.symmetry = Symmetry.XZ
    database.expand360_using_symmetry()


def _check_layout(added_mass, damping, amplitudes, phases, omega, directions) -> None:
    """Assert the shapes before handing them over.

    mafredo checks *lengths*, so a grid with as many frequencies as directions
    passes silently with the force axes swapped -- twelve frequencies and
    twelve directions at 30 degrees is an ordinary case, and the resulting
    database is wrong by whatever the transpose does. Naming the layout here
    means the error blames our variable rather than mafredo's.
    """
    n_omega, n_dir = len(omega), len(directions)

    for name, array, expected in (
        ("added_mass", added_mass, (n_omega, 6, 6)),
        ("damping", damping, (n_omega, 6, 6)),
        ("force_amps", amplitudes, (6, n_omega, n_dir)),
        ("force_phase_rad", phases, (6, n_omega, n_dir)),
    ):
        if array.shape != expected:
            layout = (
                "iOmega, iRadiating, iInfluenced" if name in ("added_mass", "damping") else "iMode, iOmega, iDirection"
            )
            raise BridgeError(f"{name} has shape {array.shape}, expected {expected} [{layout}]")

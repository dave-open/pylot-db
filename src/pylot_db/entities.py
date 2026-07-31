"""The entities of a hydrodynamic library.

Plain data. Every parameter lives in a **typed field**; nothing is ever
recovered by parsing a name (ADR-4). Labels are for humans and no behaviour
may depend on them.

Fields documented as *derived* are a pure function of something else and must
never be user-set -- storing a second, independently-editable copy of a derived
value is how two things that cannot disagree start disagreeing.

See the pylot specification, ``02_domain_model_and_storage.md`` section 1.
"""

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import numpy.typing as npt

type FloatArray = npt.NDArray[np.float64]
type IntArray = npt.NDArray[np.int64]
type LidMode = Literal["free_surface", "below_free_surface", "auto"]

__all__ = [
    "BaseShape",
    "CalculationMesh",
    "FloatArray",
    "FloatingCondition",
    "IntArray",
    "LibraryInfo",
    "LidMode",
    "Result",
]


@dataclass(frozen=True, eq=False, slots=True)
class LibraryInfo:
    """The library's own descriptive fields.

    Attributes:
        vessel_name: Name of the vessel.
        description: Free text.
        origin_description: Where ``(0, 0, 0)`` sits on the vessel, e.g.
            *"stern, centerline, keel"*. **Required** -- spec 01 section 2 is
            meaningless without it, and getting it wrong invalidates every
            condition in the library.
    """

    vessel_name: str
    description: str
    origin_description: str


@dataclass(frozen=True, eq=False, slots=True)
class BaseShape:
    """The vessel geometry, in vessel-local coordinates. Exactly one per library.

    Immutable once any mesh or result exists: replacing it is refused rather
    than detected afterwards, because a detected mismatch has no good remedy --
    every stored mesh would already be invalid.

    Attributes:
        vertices: ``(N, 3)`` vessel-local coordinates [m].
        faces: ``(M, 3)`` triangle vertex indices.
        is_xz_symmetric: Whether the geometry is symmetric about its own XZ
            plane. A property of the geometry alone -- unlike a *mesh*'s
            symmetry, which also depends on the condition's heel.
        probe_xy: ``(P, 2)`` surface probe positions, vessel-local. Defaults to
            the bounding-box corners; the user may edit them at any time, which
            recomputes every condition's probes.
    """

    vertices: FloatArray
    faces: IntArray
    is_xz_symmetric: bool
    probe_xy: FloatArray

    @property
    def bounds(self) -> tuple[FloatArray, FloatArray]:
        """Axis-aligned bounds as ``(lo, hi)``, each ``(3,)``."""
        return self.vertices.min(axis=0), self.vertices.max(axis=0)


@dataclass(frozen=True, eq=False, slots=True)
class FloatingCondition:
    """How the vessel floats: the transform of vessel-local into diffraction space.

    Attributes:
        id: Stable, opaque identifier.
        transform: ``(4, 4)``. **The** definition (spec 01 section 3); the
            scalars below are a view of it.
        trim: *Derived.* Trim slope, from ``transform``.
        heel: *Derived.* Heel slope, from ``transform``.
        z_origin: *Derived.* z of the vessel origin in diffraction space [m].
        application_point: *Derived.* ``(3,)`` **vessel-local**. The centre of
            the submerged bounds (spec 01 section 5.4.2). Lives here rather
            than on the Result so that every result assembled into one database
            necessarily shares it.
        probes: *Derived.* ``(P, 3)`` **vessel-local**. The library's
            ``probe_xy`` with z solved so each probe lies on the waterplane in
            this condition.
        label: Human display only. **No behaviour may parse it.**
    """

    id: str
    transform: FloatArray
    trim: float
    heel: float
    z_origin: float
    application_point: FloatArray
    probes: FloatArray
    label: str = ""


@dataclass(frozen=True, eq=False, slots=True)
class CalculationMesh:
    """A solver-ready mesh, produced from the base shape at one condition.

    Attributes:
        id: Stable, opaque identifier.
        condition_id: The condition it was built at.
        vertices: ``(N, 3)`` **diffraction-space** coordinates [m].
        faces: ``(M, 3)`` triangle vertex indices.
        is_xz_symmetric: *Derived.* ``base.is_xz_symmetric and heel == 0``.
            **When true the stored mesh is a half vessel** -- any quantity
            computed from it must be doubled. That trap belongs in one
            function, not at each call site.
        pct: Regrid target, as a percentage. Lower is finer.
        iterations: Isotropic remeshing iterations.

    No cached geometric properties. Volume, wetted area and waterline length
    are computed on demand; matching uses surface probes and needs none of
    them. A cached derived value is a value that can go stale.
    """

    id: str
    condition_id: str
    vertices: FloatArray
    faces: IntArray
    is_xz_symmetric: bool
    pct: float
    iterations: int


@dataclass(frozen=True, eq=False, slots=True)
class Result:
    """The metadata of one solver run.

    **There is no density.** Every result is solved and stored **per unit
    density** and scaled when a database is delivered
    (:data:`~pylot_db.hyddb.STORED_RHO`), because every quantity here is
    exactly linear in it. So there is nothing to record, and no way for a
    stored result to be wrong about the density it was computed at.

    The dataset itself is **not** a field: it is a blob fetched on demand via
    :meth:`pylot_db.storage.Library.result_dataset`. A results table shows
    every row and needs none of them, so loading them eagerly would make
    browsing a library cost the size of its whole result set.

    Attributes:
        id: Stable, opaque identifier.
        condition_id: The condition solved.
        mesh_id: The mesh solved.
        water_depth: [m]. ``inf`` for infinite depth.
        g: Gravitational acceleration [m/s2].
        forward_speed: [m/s].
        lid_mode: Lid setting used, or ``None`` for no lid. A **solver**
            setting, not geometry -- the lid mesh is regenerated, never stored.
        lid_z: Lid position [m], when ``lid_mode`` uses one.
        lid_radius: Lid ``faces_max_radius`` [m], when set.
        solver_name: e.g. ``"Capytaine"``. Taken from what actually ran.
        solver_version: e.g. ``"2.3.1"``.
        created_at: When it was stored, ISO-8601 UTC. Not decoration: when two
            results contest the same frequency, "which did I run last" is one
            of the three things that tells them apart -- with the mesh it was
            solved on and the settings it used -- and resolving that conflict
            is the main loop of building a library.
        omegas: The frequency grid actually solved [rad/s].
        wave_directions: The wave directions actually solved [deg], direction
            of travel. Empty when the result carries radiation only.
        has_radiation: Whether the dataset carries added mass and damping.
        has_diffraction: Whether it carries excitation forces.
        truncated: Whether the run was cut short and fewer frequencies came
            back than were asked for.

            A field rather than a sentence in ``label``, because the label
            is the human name and cannot be both. Nothing downstream is
            misled without it -- ``omegas`` *is* the grid solved, so a
            truncated result is simply a complete result over a shorter
            grid -- but a user comparing two results wants to know which one
            stopped early, and nothing can derive that: what was *asked for*
            is not otherwise recorded.

    ``has_radiation`` and ``has_diffraction`` are what let assembly tell
    **complementary** coverage from a **conflict**: radiation from one result
    and diffraction from another at the same frequency is legitimate and
    expected, while two results both supplying added mass at one frequency is
    unresolved work (spec 02 section 3.1).
    """

    id: str
    condition_id: str
    mesh_id: str
    water_depth: float
    g: float
    forward_speed: float
    omegas: FloatArray
    wave_directions: FloatArray
    has_radiation: bool = True
    has_diffraction: bool = True
    truncated: bool = False
    solver_name: str = ""
    solver_version: str = ""
    lid_mode: LidMode | None = None
    lid_z: float | None = None
    lid_radius: float | None = None
    label: str = field(default="")
    created_at: str = field(default="")

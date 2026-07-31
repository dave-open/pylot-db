"""Read side of the hydrodynamic database.

Open a library, retrieve its contents, rank stored floating conditions against
a vessel's pose, and deliver a :class:`mafredo.Hyddb1`.

This package must remain importable **without** the calculation stack
(capytaine, pymeshup, cadquery) and **without** DAVE.  See ADR-7 and ADR-8;
the rule is enforced by ``tests/test_import_guard.py``, not by convention.

The whole read side hangs off one object::

    from pylot_db import Library

    with Library.open("tanker.pylot") as library:
        ranking = library.select(z_origin=-4.0, heel=0.0, trim=0.0,
                                 water_depth=inf, forward_speed=0.0, rho=1.025)
        selection = library.deliver(ranking.best)
        selection.hyddb          # a mafredo.Hyddb1
        selection.application_point

``heel`` and ``trim`` are **slopes**, not degrees. Holding a vessel-to-world
transform instead? ``decompose(condition_from_global(g))._asdict()`` gives
exactly those three keyword arguments.

Writing a library needs :mod:`pylot_bem`, which adds meshing and solving to
this same object.  See the pylot specification, ``11_api.md``.
"""

from pylot_db.assembly import AssemblyError, AssemblyKey, Coverage, DatabaseView
from pylot_db.entities import (
    BaseShape,
    CalculationMesh,
    FloatArray,
    FloatingCondition,
    IntArray,
    LibraryInfo,
    LidMode,
    Result,
)
from pylot_db.frames import (
    FloatingConditionScalars,
    condition_from_global,
    decompose,
    is_xz_symmetric,
    phase_origin_local,
    transform,
    transform_points,
)
from pylot_db.matching import Candidate, Ranking, Selection
from pylot_db.storage import SCHEMA_VERSION, DeletionPlan, Library, LibraryError
from pylot_db.validation import Finding, Severity

__all__ = [
    "SCHEMA_VERSION",
    "AssemblyError",
    "AssemblyKey",
    "BaseShape",
    "CalculationMesh",
    "Candidate",
    "Coverage",
    "DatabaseView",
    "DeletionPlan",
    "Finding",
    "FloatArray",
    "FloatingCondition",
    "FloatingConditionScalars",
    "IntArray",
    "Library",
    "LibraryError",
    "LibraryInfo",
    "LidMode",
    "Ranking",
    "Result",
    "Selection",
    "Severity",
    "condition_from_global",
    "decompose",
    "is_xz_symmetric",
    "phase_origin_local",
    "transform",
    "transform_points",
]

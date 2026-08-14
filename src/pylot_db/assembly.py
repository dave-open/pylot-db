"""Assembling hydrodynamic databases out of stored results.

A database is a **derived view over a query**, never a stored object: results
sharing a condition, forward speed and water depth make one, and that may draw
on several meshes.

Density is **not** part of that query. Results are stored per unit density and
scaled on delivery, so one database serves every density (spec 04 section 4).

The rule that shapes this module is ADR-9. Where two results make competing
claims about the same physical situation, that is **unresolved work**, not a
merge to arbitrate. Building a database is iterative -- solve, look, solve
again with a lid or a finer mesh -- and which run is right can only be decided
afterwards, by the user, looking at the output. So overlap is reported, per
frequency, with both contributors named, and nothing is produced until it is
resolved.

See the pylot specification, ``02_domain_model_and_storage.md`` section 3.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import xarray as xr
from mafredo.hyddb1 import Hyddb1

from pylot_db.entities import Result
from pylot_db.frames import is_xz_symmetric
from pylot_db.hyddb import to_hyddb1

if TYPE_CHECKING:
    # Annotation only -- nothing here constructs or inspects a Library.
    #
    # The runtime import goes the *other* way: storage imports this module so
    # that Library.databases() and Library.assemble() have signatures a tool
    # can read. Something has to give in a two-way dependency, and an
    # unresolvable annotation on a parameter already named `library` costs less
    # than one on the return type of the object everyone introspects.
    from pylot_db.storage import Library

__all__ = [
    "AssemblyError",
    "AssemblyKey",
    "Coverage",
    "DatabaseView",
    "assemble",
    "coverage_of",
    "databases",
]

# Frequencies closer than this are the same frequency. Solver grids are
# entered by a human and round-tripped through storage, so they match to the
# bit in practice; this only guards against a value that made a detour through
# a float32 or a text field.
OMEGA_TOLERANCE = 1e-9


@dataclass(frozen=True, slots=True)
class AssemblyKey:
    """What makes results belong to one database.

    Grouping is on **exact** stored values. These come from user entry and
    round-trip through SQLite unchanged, so two runs a user set up as "the
    same" are the same; a near-miss forms its own key and shows up as an extra
    database rather than being silently folded in.

    **Density is not one of them.** Results are stored per unit density and
    scaled when they are delivered (:data:`~pylot_db.hyddb.STORED_RHO`), so
    every database serves every density and there is nothing to group by. It
    used to be here, which meant a library solved for salt water had nothing
    to offer a fresh-water simulation.
    """

    condition_id: str
    forward_speed: float
    water_depth: float


@dataclass(frozen=True, slots=True)
class Coverage:
    """Which results supply which quantity at one frequency.

    Attributes:
        omega: The frequency [rad/s].
        radiation: Result ids supplying added mass and damping.
        diffraction: Result ids supplying excitation forces.
    """

    omega: float
    radiation: tuple[str, ...]
    diffraction: tuple[str, ...]

    @property
    def conflicted(self) -> bool:
        """Two results claiming the same quantity at this frequency."""
        return len(self.radiation) > 1 or len(self.diffraction) > 1

    @property
    def complete(self) -> bool:
        return len(self.radiation) == 1 and len(self.diffraction) == 1

    def describe(self) -> str:
        parts = []
        if len(self.radiation) > 1:
            parts.append(f"radiation from {sorted(self.radiation)}")
        if len(self.diffraction) > 1:
            parts.append(f"diffraction from {sorted(self.diffraction)}")
        if not self.radiation:
            parts.append("no radiation")
        if not self.diffraction:
            parts.append("no diffraction")
        return f"omega {self.omega:g}: " + ", ".join(parts)


@dataclass(frozen=True, slots=True)
class DatabaseView:
    """One assembly key and everything known about it.

    Attributes:
        key: The three values that define it.
        result_ids: Every result contributing, sorted.
        coverage: Per frequency, who supplies what.
    """

    key: AssemblyKey
    result_ids: tuple[str, ...]
    coverage: tuple[Coverage, ...] = field(default_factory=tuple)

    @property
    def conflicts(self) -> tuple[Coverage, ...]:
        """Frequencies where two results claim the same quantity.

        A decision to make, not more work to do.
        """
        return tuple(c for c in self.coverage if c.conflicted)

    @property
    def incomplete(self) -> tuple[Coverage, ...]:
        """Frequencies missing radiation or diffraction.

        More work to do, not a decision. Reported separately from conflicts
        because the remedy is entirely different.
        """
        return tuple(c for c in self.coverage if not c.conflicted and not c.complete)

    @property
    def usable(self) -> bool:
        return not self.conflicts and not self.incomplete

    @property
    def omegas(self) -> np.ndarray:
        return np.array([c.omega for c in self.coverage])


class AssemblyError(Exception):
    """The key cannot produce a database."""


def _key_of(result: Result) -> AssemblyKey:
    return AssemblyKey(
        condition_id=result.condition_id,
        forward_speed=result.forward_speed,
        water_depth=result.water_depth,
    )


def coverage_of(results: list[Result]) -> tuple[Coverage, ...]:
    """Work out who supplies what, frequency by frequency.

    Public because it is the only way to answer *what would happen if* without
    writing anything. The application's merge previews the outcome of trimming
    frequencies from a result before it touches the library, and re-deriving
    the same grouping there would be a second implementation of the one rule
    that decides whether a key is usable.

    Takes plain :class:`~pylot_db.entities.Result` objects rather than reading
    a library, so a caller can hand it *hypothetical* ones -- results with the
    grids they would have after a deletion -- and get the coverage that would
    result.
    """
    radiation: dict[float, list[str]] = defaultdict(list)
    diffraction: dict[float, list[str]] = defaultdict(list)

    for result in results:
        for omega in np.asarray(result.omegas, dtype=float):
            key = _rounded(omega)
            if result.has_radiation:
                radiation[key].append(result.id)
            if result.has_diffraction:
                diffraction[key].append(result.id)

    return tuple(
        Coverage(
            omega=omega,
            radiation=tuple(sorted(radiation.get(omega, ()))),
            diffraction=tuple(sorted(diffraction.get(omega, ()))),
        )
        for omega in sorted(set(radiation) | set(diffraction))
    )


def _rounded(omega: float) -> float:
    """Collapse frequencies that differ only by floating-point noise."""
    return float(np.round(float(omega) / OMEGA_TOLERANCE) * OMEGA_TOLERANCE)


def databases(library: Library) -> list[DatabaseView]:
    """Every assembly key in the library, with its coverage worked out.

    Reports rather than judges: a conflicted key appears here, fully described,
    so the application can show it and help resolve it.

    Args:
        library: An open library.

    Returns:
        One view per key, ordered by condition then by the physical settings.
    """
    grouped: dict[AssemblyKey, list[Result]] = defaultdict(list)
    for result in library.results():
        grouped[_key_of(result)].append(result)

    views = [
        DatabaseView(
            key=key,
            result_ids=tuple(sorted(r.id for r in results)),
            coverage=coverage_of(results),
        )
        for key, results in grouped.items()
    ]
    views.sort(key=lambda v: (v.key.condition_id, v.key.forward_speed, v.key.water_depth))
    return views


def assemble(library: Library, key: AssemblyKey, *, rho: float) -> Hyddb1:
    """Build the runtime database for one key, at a density.

    Args:
        library: An open library.
        key: Which database to assemble.
        rho: Water density [t/m3], e.g. 1.025. Required: the stored results
            are per unit density and carry none of their own.

    Returns:
        A ``mafredo.Hyddb1``, with the phase origin set from the condition's
        application point.

    Raises:
        AssemblyError: If the key is unknown, in conflict, or incomplete. A
            conflicted key produces **nothing** -- silently picking a winner is
            the failure this design exists to remove, and "log the override"
            is a log nobody reads.
    """
    view = next((v for v in databases(library) if v.key == key), None)
    if view is None:
        raise AssemblyError(f"no results for {key}")

    if view.conflicts:
        detail = "; ".join(c.describe() for c in view.conflicts)
        raise AssemblyError(
            f"{key.condition_id} is in conflict and produces no database until it is "
            f"resolved: {detail}. Two results cannot both be right about one "
            "frequency -- compare them and delete the loser, whole or by frequency"
        )

    if view.incomplete:
        detail = "; ".join(c.describe() for c in view.incomplete)
        raise AssemblyError(
            f"{key.condition_id} is incomplete: {detail}. This is work still to do, not a decision to make"
        )

    dataset = _merge(library, view)
    condition = library.condition(key.condition_id)
    point_local = np.append(condition.application_point, 1.0)
    point_diffraction = (condition.transform @ point_local)[:3]

    # Whether the *floating body* is symmetric, which is the hull's own
    # symmetry and the condition's heel together -- the same derivation the
    # mesh half-cut uses, so a database is mirrored exactly when the mesh it
    # came from was halved. Computed here because this is the layer that has
    # the condition; to_hyddb1 sees only a dataset and could not know.
    symmetric = is_xz_symmetric(library.base_shape.is_xz_symmetric, condition.heel)

    return to_hyddb1(
        dataset,
        rho=rho,
        application_point=point_diffraction,
        is_xz_symmetric=symmetric,
    )


def _merge(library: Library, view: DatabaseView) -> xr.Dataset:
    """Combine the contributing datasets into one.

    Spanning meshes is legitimate and expected -- radiation solved on one and
    diffraction on another, or a coarse low band and a fine high band. Since
    the key is free of conflicts, no frequency is claimed twice and the merge
    cannot silently prefer anything.
    """
    datasets = [library.result_dataset(result_id) for result_id in view.result_ids]

    radiation = [d[["added_mass", "radiation_damping"]] for d in datasets if "added_mass" in d]
    diffraction = [d[["excitation_force"]] for d in datasets if "excitation_force" in d]

    merged = xr.merge(
        [xr.concat(radiation, dim="omega"), xr.concat(diffraction, dim="omega")],
        # Stated rather than inherited: the key is free of conflicts, so no
        # variable is supplied twice and there is nothing to override. Saying
        # so means a future xarray default cannot quietly change the answer.
        compat="no_conflicts",
        combine_attrs="drop_conflicts",
    )
    return merged.sortby("omega")

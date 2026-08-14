"""Ranking stored conditions against how a vessel is floating.

Scoring is by **surface probes**: points in vessel coordinates that lie on the
waterplane in a given condition. Place a candidate's probes at the vessel's
floating condition and read their z -- a perfect match reads zero everywhere.

:func:`select` takes ``z_origin``, ``heel`` and ``trim``, not a transform.
Those three are the whole of what a match depends on; see the invariance point
below, and :func:`probe_errors` for why it is exact.

Why that metric and not a weighted blend of geometric properties:

- **One physical unit.** Every term is a vertical distance in metres, so there
  is nothing to weight and no coefficients to justify.
- **It weights itself.** A given heel error shows up large on a wide beam and
  small on a narrow one, which is the scale that actually matters.
- **Yaw and horizontal invariance is free.** Only the *z* of a global position
  is read, and neither yaw nor horizontal translation affects it.
- **It needs no geometry at runtime** -- no base shape, no waterline cut, no
  mesh. That is what lets this package stay independent of the meshing stack
  (ADR-7), so the two decisions hold each other up.
- **Interpretable.** "8 cm out at the bow" is a sentence a user can act on.

There is **no acceptance threshold**. Every survivor of the hard filters is
returned, sorted; choosing among them is the caller's business (ADR-9).

See the pylot specification, ``05_matching_and_runtime.md``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from mafredo.hyddb1 import Hyddb1

from pylot_db import frames
from pylot_db.assembly import AssemblyKey, DatabaseView, assemble, databases
from pylot_db.entities import FloatArray, FloatingCondition

if TYPE_CHECKING:
    # Annotation only. See the note in pylot_db.assembly -- storage imports
    # this module at runtime, not the reverse.
    from pylot_db.storage import Library

__all__ = ["Candidate", "Ranking", "Selection", "deliver", "select"]

# Water depth and forward speed are physical boundary conditions, not
# preferences: a result computed at a different forward speed is not a worse
# match, it is an invalid one. Compared with a tolerance because they are
# floats; excluded, never penalised.
#
# Density used to be a third. It is not a filter any more -- results are stored
# per unit density and scaled on delivery, so every database serves every
# density (spec 04 section 4). It moved to `deliver`, where it belongs.
FILTER_RTOL = 1e-9
FILTER_ATOL = 1e-12


@dataclass(frozen=True, slots=True)
class Candidate:
    """One stored condition, scored against the vessel's pose.

    Attributes:
        key: The assembly key this candidate would deliver.
        condition: The stored floating condition.
        probe_errors: Signed distance of each probe from the water surface
            [m]. The sign says which way the mismatch runs.
        rms_error: Root-mean-square probe error [m]. What the ranking sorts on.
        max_error: Largest absolute probe error [m]. What a user diagnoses with.
        worst_probe: Index of the probe with the largest absolute error.
        usable: Whether this candidate can actually produce a database.
        reason: Why not, when ``usable`` is false.
    """

    key: AssemblyKey
    condition: FloatingCondition
    probe_errors: FloatArray
    rms_error: float
    max_error: float
    worst_probe: int
    usable: bool = True
    reason: str = ""


@dataclass(frozen=True, slots=True)
class Ranking:
    """Every candidate that survived the hard filters, best first.

    Attributes:
        candidates: Sorted ascending by ``rms_error``. Nothing is dropped for
            scoring badly -- there is no threshold, and hiding a poor match
            would only make it harder to understand why nothing was chosen.
        reason: Why the list is empty, when it is. Data, not an exception:
            selection failing is an outcome the caller handles, not an error
            in the middle of a simulation setup.
    """

    candidates: tuple[Candidate, ...] = ()
    reason: str = ""

    def __bool__(self) -> bool:
        return bool(self.candidates)

    @property
    def best(self) -> Candidate | None:
        """The lowest probe error, usable or not. The caller decides."""
        return self.candidates[0] if self.candidates else None


@dataclass(frozen=True, slots=True)
class Selection:
    """A materialised database and where its forces apply.

    Attributes:
        hyddb: The runtime database.
        application_point: ``(3,)`` **vessel-local**, with the user's alignment
            offset applied.
        candidate: What it was built from.
    """

    hyddb: Hyddb1
    application_point: FloatArray
    candidate: Candidate


def probe_errors(condition: FloatingCondition, g: FloatArray) -> FloatArray:
    """Signed distance of each probe from the water surface, in metres.

    The primitive :func:`select` is built on, and the reason ``select`` can
    take three scalars: ``g`` may be **any** vessel-local to world transform,
    and only the z of each transformed probe is read. Row 2 of a yaw matrix is
    ``[0, 0, 1]`` and a horizontal translation touches rows 0 and 1, so neither
    can reach the answer. That is exact algebra, not a modelling assumption,
    and it is what makes heading and position irrelevant to a match.

    Args:
        condition: The stored condition, carrying its probes.
        g: ``(4, 4)`` vessel-local to world transform. ``select`` passes the
            bare floating-condition transform, which gives the same answer.

    Returns:
        ``(P,)`` signed errors [m]. All zero for a perfect match.
    """
    g = np.asarray(g, dtype=float)
    probes = np.asarray(condition.probes, dtype=float)
    homogeneous = np.column_stack([probes, np.ones(len(probes))])
    return (homogeneous @ g.T)[:, 2]


def _matches(stored: float, wanted: float) -> bool:
    return bool(np.isclose(stored, wanted, rtol=FILTER_RTOL, atol=FILTER_ATOL, equal_nan=False))


def _usability(view: DatabaseView) -> tuple[bool, str]:
    if view.conflicts:
        detail = "; ".join(c.describe() for c in view.conflicts)
        return False, f"in conflict, so it produces no database until resolved: {detail}"
    if view.incomplete:
        detail = "; ".join(c.describe() for c in view.incomplete)
        return False, f"incomplete: {detail}"
    return True, ""


def select(
    library: Library,
    *,
    z_origin: float,
    heel: float = 0.0,
    trim: float = 0.0,
    water_depth: float,
    forward_speed: float,
) -> Ranking:
    """Rank the stored conditions against how the vessel is floating.

    **Three numbers, not a transform.** Matching reads only the z of each
    transformed probe, so yaw and horizontal position cannot affect the result
    -- an exact algebraic property, not an approximation. A signature taking a
    ``(4, 4)`` would accept sixteen numbers and ignore thirteen of them, which
    invites the question of whether heading matters. It does not, and now the
    signature says so.

    If you are holding a vessel-to-world transform, project it first::

        from pylot_db import condition_from_global, decompose

        ranking = library.select(**decompose(condition_from_global(g))._asdict(),
                                 water_depth=..., forward_speed=...)

    Args:
        library: An open library.
        z_origin: Height of the vessel origin above the waterplane [m],
            negative when floating. **Not the naval draft.**
        heel: Heel **slope**, not degrees.
        trim: Trim **slope**, not degrees.
        water_depth: [m]. Hard filter.
        forward_speed: [m/s]. Hard filter.

    Returns:
        A :class:`Ranking`. Empty rankings carry a reason rather than raising.
        Density is **not** a filter -- pass it to :func:`deliver` instead.

    Raises:
        ValueError: If the slopes are outside the valid domain. The old
            signature could not check this -- an arbitrary transform has no
            wrong value.
    """
    pose = frames.transform(trim=trim, heel=heel, z_origin=z_origin)

    views = databases(library)
    if not views:
        return Ranking(reason="the library contains no results")

    survivors = [
        view
        for view in views
        if _matches(view.key.water_depth, water_depth)
        and _matches(view.key.forward_speed, forward_speed)
    ]
    if not survivors:
        return Ranking(
            reason=(
                f"no results at water_depth={water_depth}, forward_speed={forward_speed}. "
                f"These are physical boundary conditions, so a result computed at "
                f"different ones is not a worse match but an invalid one. The library "
                f"has {len(views)} database(s) at other settings"
            )
        )

    candidates = []
    for view in survivors:
        condition = library.condition(view.key.condition_id)
        errors = probe_errors(condition, pose)
        magnitude = np.abs(errors)
        usable, reason = _usability(view)

        candidates.append(
            Candidate(
                key=view.key,
                condition=condition,
                probe_errors=errors,
                rms_error=float(np.sqrt(np.mean(errors**2))),
                max_error=float(magnitude.max()) if len(magnitude) else 0.0,
                worst_probe=int(np.argmax(magnitude)) if len(magnitude) else -1,
                usable=usable,
                reason=reason,
            )
        )

    candidates.sort(key=lambda c: c.rms_error)
    return Ranking(candidates=tuple(candidates))


def deliver(
    library: Library,
    candidate: Candidate,
    *,
    rho: float,
    offset: FloatArray = (0.0, 0.0, 0.0),
) -> Selection:
    """Materialise a candidate's database, at a density.

    Built **on demand**, not during ranking: a match view lists every candidate
    and the user opens one, so assembling a database per row would make
    browsing cost the size of the whole library.

    Args:
        library: An open library.
        candidate: Which candidate to build.
        rho: Water density [t/m3], e.g. 1.025. Required, because the stored
            results carry none of their own -- see
            :data:`~pylot_db.hyddb.STORED_RHO`.
        offset: The user's alignment correction [m], vessel-local, for when the
            vessel model and the library were built about different origins.
            It is **not** the application point: the effective point is the
            stored one *corrected by* this. The previous implementation wrote
            the selected point into the offset, destroying whatever correction
            the user had entered and making the two indistinguishable
            afterwards.

    Returns:
        The database and the effective application point.
    """
    hyddb = assemble(library, candidate.key, rho=rho)
    point = np.asarray(candidate.condition.application_point, dtype=float) + np.asarray(offset, dtype=float)
    return Selection(hyddb=hyddb, application_point=point, candidate=candidate)

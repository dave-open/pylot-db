"""Checking a library's contents, not its file paths.

Storage is a single SQLite file, so **this is the only diagnostic there is**: a
broken library cannot be opened in a text editor. That raises the bar -- the
previous implementation's ``validate_library`` checked that paths existed and
called it done.

Returns a **structured list of findings**, never a boolean and never log text.
The UI renders them, the tests assert on them, and both need the same detail:
which entity, what is wrong, and what was expected.

See the pylot specification, ``02_domain_model_and_storage.md`` section 6.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING

import numpy as np

from pylot_db import frames
from pylot_db.probes import probes_for_condition

if TYPE_CHECKING:
    # Annotation only. See the note in pylot_db.assembly -- storage imports
    # this module at runtime, not the reverse.
    from pylot_db.storage import Library

__all__ = ["Finding", "Severity", "validate"]

# The condition dedup tolerance of spec 02 section 4. Fixed, not configurable,
# so the same two conditions are the same two conditions in every library and
# every test.
CONDITION_TOLERANCE = 1e-3

# Numerical noise, for checks that should hold exactly.
_ATOL = 1e-9


class Severity(StrEnum):
    """How bad a finding is.

    ERROR means the library is wrong and something built from it will be wrong
    too. WARNING means it is suspicious but usable.
    """

    ERROR = "error"
    WARNING = "warning"


@dataclass(frozen=True, slots=True)
class Finding:
    """One thing wrong with a library.

    Attributes:
        severity: See :class:`Severity`.
        entity: Which table, e.g. ``"condition"``.
        entity_id: Which row, where applicable.
        message: What is wrong, in terms a user can act on.
    """

    severity: Severity
    entity: str
    entity_id: str
    message: str

    def __str__(self) -> str:
        where = f"{self.entity} {self.entity_id}" if self.entity_id else self.entity
        return f"[{self.severity}] {where}: {self.message}"


def validate(library: Library) -> list[Finding]:
    """Check a library's contents and report every problem found.

    Does not stop at the first failure: a user fixing a library wants the whole
    list, and a test asserting on one finding should not be blind to the rest.

    **Not covered here, and deliberately declared rather than silently absent:**
    the stored ``application_point`` re-derived from the base shape and
    transform (spec 02 section 6, spec 01 section 5.4.2) needs a waterline cut,
    which needs the meshing stack -- and this package must import none of it
    (ADR-7). It belongs to whatever holds a base shape *and* pymeshup, so the
    BEM package carries that check.

    Args:
        library: An open library.

    Returns:
        Findings, worst first. Empty means nothing was found wrong.
    """
    findings: list[Finding] = []
    findings += _check_library_fields(library)
    findings += _check_conditions(library)
    findings += _check_meshes(library)
    findings += _check_results(library)
    findings += _check_assembly(library)

    findings.sort(key=lambda f: (f.severity != Severity.ERROR, f.entity, f.entity_id))
    return findings


def _check_library_fields(library: Library) -> list[Finding]:
    findings = []
    info = library.info
    if not info.origin_description.strip():
        findings.append(
            Finding(
                Severity.ERROR,
                "library",
                "",
                "origin_description is empty: nothing records where the vessel "
                "reference origin sits, which makes every condition uninterpretable",
            )
        )

    probe_xy = library.probe_xy
    if probe_xy.ndim != 2 or probe_xy.shape[1] != 2:
        findings.append(
            Finding(
                Severity.ERROR,
                "library",
                "",
                f"probe_xy must have shape (P, 2), found {probe_xy.shape}",
            )
        )
    elif len(probe_xy) < 3:
        findings.append(
            Finding(
                Severity.WARNING,
                "library",
                "",
                f"only {len(probe_xy)} surface probes: fewer than three cannot "
                "resolve draft, heel and trim independently",
            )
        )

    base = library.base_shape
    if len(base.vertices) == 0:
        findings.append(Finding(Severity.ERROR, "base_shape", "", "no vertices"))
    elif base.vertices.ndim != 2 or base.vertices.shape[1] != 3:
        findings.append(
            Finding(
                Severity.ERROR,
                "base_shape",
                "",
                f"vertices must have shape (N, 3), found {base.vertices.shape}",
            )
        )
    else:
        y = base.vertices[:, 1]
        if y.min() >= -_ATOL or y.max() <= _ATOL:
            findings.append(
                Finding(
                    Severity.WARNING,
                    "base_shape",
                    "",
                    "every vertex lies on one side of y = 0, which usually means a "
                    "half mesh was supplied. A full mesh is required: the pipeline "
                    "derives symmetry from the condition and cuts the half itself",
                )
            )
    return findings


def _check_conditions(library: Library) -> list[Finding]:
    findings = []
    probe_xy = library.probe_xy
    conditions = library.conditions()

    for condition in conditions:
        transform = condition.transform

        try:
            scalars = frames.decompose(transform)
        except ValueError as exc:
            findings.append(Finding(Severity.ERROR, "condition", condition.id, f"invalid transform: {exc}"))
            continue

        for name, stored, derived in (
            ("trim", condition.trim, scalars.trim),
            ("heel", condition.heel, scalars.heel),
            ("z_origin", condition.z_origin, scalars.z_origin),
        ):
            if abs(stored - derived) > _ATOL:
                findings.append(
                    Finding(
                        Severity.ERROR,
                        "condition",
                        condition.id,
                        f"stored {name} is {stored!r} but the transform says {derived!r}",
                    )
                )

        rotation = transform[:3, :3]
        if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-8):
            findings.append(
                Finding(
                    Severity.ERROR,
                    "condition",
                    condition.id,
                    "transform rotation is not orthonormal",
                )
            )

        findings += _check_probes(condition, probe_xy)

    findings += _check_condition_duplicates(conditions)
    return findings


def _check_probes(condition, probe_xy) -> list[Finding]:
    findings = []
    probes = condition.probes

    if probes.shape != (len(probe_xy), 3):
        findings.append(
            Finding(
                Severity.ERROR,
                "condition",
                condition.id,
                f"probes have shape {probes.shape}, expected {(len(probe_xy), 3)} to "
                "match the library's probe_xy. Editing probe_xy must recompute every "
                "condition's probes",
            )
        )
        return findings

    if not np.allclose(probes[:, :2], probe_xy, atol=_ATOL):
        findings.append(
            Finding(
                Severity.ERROR,
                "condition",
                condition.id,
                "probe (x, y) do not match the library's probe_xy: this condition was "
                "derived from a different probe set, so it ranks against a different "
                "reference than its siblings",
            )
        )

    expected = probes_for_condition(condition.transform, probe_xy)
    if probes.shape == expected.shape and not np.allclose(probes[:, 2], expected[:, 2], atol=1e-8):
        findings.append(
            Finding(
                Severity.ERROR,
                "condition",
                condition.id,
                "probe z values do not put the probes on the waterplane for this condition",
            )
        )
    return findings


def _check_condition_duplicates(conditions) -> list[Finding]:
    findings = []
    for i, first in enumerate(conditions):
        for second in conditions[i + 1 :]:
            if all(
                abs(getattr(first, name) - getattr(second, name)) < CONDITION_TOLERANCE
                for name in ("trim", "heel", "z_origin")
            ):
                findings.append(
                    Finding(
                        Severity.ERROR,
                        "condition",
                        first.id,
                        f"duplicate of condition {second.id}: trim, heel and z_origin all "
                        f"agree within {CONDITION_TOLERANCE}",
                    )
                )
    return findings


def _check_meshes(library: Library) -> list[Finding]:
    findings = []
    base_symmetric = library.base_shape.is_xz_symmetric
    conditions = {c.id: c for c in library.conditions()}

    for mesh in library.meshes():
        condition = conditions.get(mesh.condition_id)
        if condition is None:
            findings.append(
                Finding(
                    Severity.ERROR,
                    "mesh",
                    mesh.id,
                    f"references condition {mesh.condition_id!r}, which does not exist",
                )
            )
            continue

        # Judge against the heel implied by the *transform*, not the stored
        # heel column. The transform is the definition and the column is a view
        # of it (spec 01 section 3); if they disagree that is already reported
        # against the condition, and using the corrupt value here would let two
        # faults cancel out and hide each other.
        try:
            heel = frames.decompose(condition.transform).heel
        except ValueError:
            heel = condition.heel  # transform unusable; already reported above

        expected = frames.is_xz_symmetric(base_symmetric, heel)
        if mesh.is_xz_symmetric != expected:
            findings.append(
                Finding(
                    Severity.ERROR,
                    "mesh",
                    mesh.id,
                    f"is_xz_symmetric is {mesh.is_xz_symmetric} but the base shape "
                    f"({base_symmetric}) and this condition's heel ({condition.heel}) "
                    f"give {expected}. A half-vessel solve at a heeled condition is "
                    "silently wrong",
                )
            )

        if len(mesh.faces) and mesh.faces.max() >= len(mesh.vertices):
            findings.append(
                Finding(
                    Severity.ERROR,
                    "mesh",
                    mesh.id,
                    f"face index {mesh.faces.max()} is out of range for {len(mesh.vertices)} vertices",
                )
            )
    return findings


def _check_assembly(library: Library) -> list[Finding]:
    """Conflicts and incompleteness, reported distinctly.

    They mean different things and have different remedies: a conflict is a
    **decision to make** -- two runs disagree and only one can be right -- while
    incompleteness is **work still to do**. Collapsing them into one "not
    usable" state would hide which.
    """
    from pylot_db.assembly import databases

    findings = []
    for view in databases(library):
        for coverage in view.conflicts:
            findings.append(
                Finding(
                    Severity.ERROR,
                    "database",
                    view.key.condition_id,
                    f"conflict at {coverage.describe()}. Two results cannot both be right "
                    "about one frequency; compare them and remove the loser, whole or by "
                    "frequency. No database is produced until this is resolved",
                )
            )
        for coverage in view.incomplete:
            findings.append(
                Finding(
                    Severity.WARNING,
                    "database",
                    view.key.condition_id,
                    f"incomplete at {coverage.describe()}. This is work still to do, not a decision to make",
                )
            )
    return findings


def _check_results(library: Library) -> list[Finding]:
    findings = []
    meshes = {m.id: m for m in library.meshes()}
    expected_vars = {"added_mass", "radiation_damping", "excitation_force"}

    for result in library.results():
        mesh = meshes.get(result.mesh_id)
        if mesh is None:
            findings.append(
                Finding(
                    Severity.ERROR,
                    "result",
                    result.id,
                    f"references mesh {result.mesh_id!r}, which does not exist",
                )
            )
        elif mesh.condition_id != result.condition_id:
            findings.append(
                Finding(
                    Severity.ERROR,
                    "result",
                    result.id,
                    f"claims condition {result.condition_id!r} but its mesh was built at {mesh.condition_id!r}",
                )
            )

        try:
            dataset = library.result_dataset(result.id)
        except Exception as exc:
            findings.append(Finding(Severity.ERROR, "result", result.id, f"dataset cannot be read: {exc}"))
            continue

        present = expected_vars & set(dataset.data_vars)
        if not present:
            findings.append(
                Finding(
                    Severity.ERROR,
                    "result",
                    result.id,
                    f"dataset carries none of {sorted(expected_vars)}; it has {sorted(dataset.data_vars)}",
                )
            )
        if "omega" not in dataset.coords:
            findings.append(Finding(Severity.ERROR, "result", result.id, "dataset has no omega coordinate"))
        if "excitation_force" in present and "wave_direction" not in dataset.coords:
            findings.append(
                Finding(
                    Severity.ERROR,
                    "result",
                    result.id,
                    "dataset has excitation_force but no wave_direction coordinate",
                )
            )
    return findings

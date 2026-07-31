"""validate() is the only diagnostic a SQLite library has.

Every corruption here is written **behind the API**, straight into the tables.
That is the point: the write path already refuses these, so a library can only
reach these states through a bug, a crash, or a future schema change -- exactly
when someone needs to be told precisely what is wrong rather than handed a
traceback.
"""

import numpy as np
import pytest

from pylot_db.blobs import array_to_bytes, dataset_to_bytes
from pylot_db.frames import transform
from pylot_db.storage import Library
from pylot_db.validation import Finding, Severity, validate
from boxboat import BOX_FACES, BOX_VERTICES, make_dataset, make_library


@pytest.fixture
def populated(library):
    """A condition, a mesh and a result -- without the label the storage tests use."""
    condition = library.add_condition(trim=0.0, heel=0.0, z_origin=-4.0, application_point=[30.0, 0.0, -2.0])
    mesh = library.add_mesh(condition_id=condition.id, vertices=BOX_VERTICES, faces=BOX_FACES, pct=2.0, iterations=20)
    library.add_result(mesh_id=mesh.id, data=make_dataset(), water_depth=np.inf)
    return library, condition, mesh


def messages(findings):
    return " | ".join(f.message for f in findings)


def raw(library):
    """The connection, for writing corruption the API would refuse."""
    return library._connection


# --------------------------------------------------------------------------
# The happy path must be silent, or nothing below means anything
# --------------------------------------------------------------------------


def test_a_freshly_built_library_has_no_findings(populated):
    library, _, _ = populated
    assert validate(library) == []


def test_an_empty_library_has_no_findings(library):
    assert validate(library) == []


# --------------------------------------------------------------------------
# Library-level
# --------------------------------------------------------------------------


def test_blank_origin_description_is_an_error(library):
    with raw(library):
        raw(library).execute("UPDATE library SET origin_description = '' WHERE id = 1")

    findings = validate(library)
    assert any(f.entity == "library" and f.severity is Severity.ERROR for f in findings)
    assert "origin_description" in messages(findings)


def test_too_few_probes_is_a_warning_not_an_error(library):
    with raw(library):
        raw(library).execute(
            "UPDATE library SET probe_xy = ? WHERE id = 1",
            (array_to_bytes(np.array([[0.0, 0.0], [1.0, 1.0]])),),
        )

    findings = validate(library)
    probe_findings = [f for f in findings if "probes" in f.message and f.entity == "library"]
    assert probe_findings
    assert probe_findings[0].severity is Severity.WARNING


def test_a_half_mesh_base_shape_is_flagged(tmp_path):
    """Every vertex on one side of y = 0 almost always means a half mesh.

    The pipeline cuts the half itself, so a pre-halved input would be cut twice.
    """
    half = BOX_VERTICES[BOX_VERTICES[:, 1] >= 0]
    with make_library(tmp_path / "half.pylot", vertices=half, faces=np.zeros((0, 3))) as lib:
        findings = validate(lib)

    assert any("half mesh" in f.message for f in findings)
    assert all(f.severity is Severity.WARNING for f in findings if "half mesh" in f.message)


# --------------------------------------------------------------------------
# Conditions
# --------------------------------------------------------------------------


def test_stored_scalars_that_disagree_with_the_transform_are_reported(populated):
    library, condition, _ = populated
    with raw(library):
        raw(library).execute("UPDATE condition SET heel = 0.25 WHERE id = ?", (condition.id,))

    findings = validate(library)
    assert any("stored heel" in f.message for f in findings)
    assert all(f.severity is Severity.ERROR for f in findings)


def test_a_non_orthonormal_transform_is_reported(populated):
    library, condition, _ = populated
    broken = transform(0.0, 0.0, -4.0)
    broken[:3, :3] *= 2.0  # still yaw-free, no longer a rotation
    with raw(library):
        raw(library).execute(
            "UPDATE condition SET transform = ? WHERE id = ?",
            (array_to_bytes(broken), condition.id),
        )

    assert any("orthonormal" in f.message for f in validate(library))


def test_a_yawed_transform_is_reported_rather_than_raising(populated):
    """decompose() refuses a yawed matrix; validate must turn that into a finding."""
    library, condition, _ = populated
    yawed = transform(0.0, 0.0, -4.0)
    yawed[1, 0] = 0.5
    with raw(library):
        raw(library).execute(
            "UPDATE condition SET transform = ? WHERE id = ?",
            (array_to_bytes(yawed), condition.id),
        )

    findings = validate(library)
    assert any("invalid transform" in f.message for f in findings)
    assert any("yawed" in f.message for f in findings)


def test_probes_from_a_different_probe_set_are_reported(populated):
    """The failure that cannot be repaired afterwards: two probe sets in one library."""
    library, condition, _ = populated
    stale = np.array([[1.0, 1.0, 0.0], [2.0, 2.0, 0.0], [3.0, 3.0, 0.0], [4.0, 4.0, 0.0]])
    with raw(library):
        raw(library).execute(
            "UPDATE condition SET probes = ? WHERE id = ?",
            (array_to_bytes(stale), condition.id),
        )

    assert any("probe (x, y) do not match" in f.message for f in validate(library))


def test_probes_of_the_wrong_length_are_reported(populated):
    library, condition, _ = populated
    with raw(library):
        raw(library).execute(
            "UPDATE condition SET probes = ? WHERE id = ?",
            (array_to_bytes(np.zeros((2, 3))), condition.id),
        )

    findings = validate(library)
    assert any("probes have shape" in f.message for f in findings)


def test_probe_z_off_the_waterplane_is_reported(populated):
    library, condition, _ = populated
    probes = library.condition(condition.id).probes.copy()
    probes[:, 2] += 1.0
    with raw(library):
        raw(library).execute(
            "UPDATE condition SET probes = ? WHERE id = ?",
            (array_to_bytes(probes), condition.id),
        )

    assert any("waterplane" in f.message for f in validate(library))


def test_conditions_within_the_dedup_tolerance_are_reported(library):
    library.add_condition(trim=0.0, heel=0.0, z_origin=-4.0, application_point=[30.0, 0.0, -2.0], condition_id="a")
    library.add_condition(
        trim=0.0,
        heel=0.0,
        z_origin=-4.0 + 5e-4,  # inside 1e-3
        application_point=[30.0, 0.0, -2.0],
        condition_id="b",
    )

    assert any("duplicate of condition" in f.message for f in validate(library))


def test_conditions_just_outside_the_tolerance_are_not_reported(library):
    library.add_condition(trim=0.0, heel=0.0, z_origin=-4.0, application_point=[30.0, 0.0, -2.0], condition_id="a")
    library.add_condition(
        trim=0.0,
        heel=0.0,
        z_origin=-4.0 + 2e-3,  # outside 1e-3
        application_point=[30.0, 0.0, -2.0],
        condition_id="b",
    )

    assert validate(library) == []


# --------------------------------------------------------------------------
# Meshes
# --------------------------------------------------------------------------


def test_a_mesh_whose_symmetry_disagrees_with_its_condition_is_reported(populated):
    """A half-vessel solve at a heeled condition is silently wrong."""
    library, _, mesh = populated
    with raw(library):
        raw(library).execute("UPDATE mesh SET is_xz_symmetric = 0 WHERE id = ?", (mesh.id,))

    findings = validate(library)
    assert any("is_xz_symmetric" in f.message for f in findings)
    assert any("silently wrong" in f.message for f in findings)


def test_out_of_range_face_indices_are_reported(populated):
    library, _, mesh = populated
    with raw(library):
        raw(library).execute(
            "UPDATE mesh SET faces = ? WHERE id = ?",
            (array_to_bytes(np.array([[0, 1, 999]])), mesh.id),
        )

    assert any("out of range" in f.message for f in validate(library))


# --------------------------------------------------------------------------
# Results
# --------------------------------------------------------------------------


def test_a_result_dataset_missing_every_expected_variable_is_reported(populated):
    library, _, _ = populated
    (result,) = library.results()
    import xarray as xr

    junk = xr.Dataset({"nonsense": (("omega",), [1.0, 2.0])}, coords={"omega": [0.1, 0.2]})
    with raw(library):
        raw(library).execute("UPDATE result SET data = ? WHERE id = ?", (dataset_to_bytes(junk), result.id))

    assert any("carries none of" in f.message for f in validate(library))


def test_an_unreadable_result_dataset_is_reported_not_raised(populated):
    library, _, _ = populated
    (result,) = library.results()
    with raw(library):
        raw(library).execute("UPDATE result SET data = ? WHERE id = ?", (b"garbage", result.id))

    findings = validate(library)
    assert any("cannot be read" in f.message for f in findings)


def test_a_result_claiming_the_wrong_condition_is_reported(populated):
    library, _, _ = populated
    other = library.add_condition(trim=0.2, heel=0.0, z_origin=-5.0, application_point=[30.0, 0.0, -2.0])
    (result,) = library.results()
    with raw(library):
        raw(library).execute("UPDATE result SET condition_id = ? WHERE id = ?", (other.id, result.id))

    assert any("but its mesh was built at" in f.message for f in validate(library))


# --------------------------------------------------------------------------
# The shape of the report
# --------------------------------------------------------------------------


def test_every_problem_is_reported_not_just_the_first(populated):
    """A user fixing a library wants the whole list."""
    library, condition, mesh = populated
    with raw(library):
        raw(library).execute("UPDATE condition SET heel = 0.25 WHERE id = ?", (condition.id,))
        raw(library).execute("UPDATE mesh SET is_xz_symmetric = 0 WHERE id = ?", (mesh.id,))
        raw(library).execute("UPDATE library SET origin_description = '' WHERE id = 1")

    findings = validate(library)
    assert {f.entity for f in findings} >= {"library", "condition", "mesh"}, (
        "two faults must not cancel each other out: the mesh is judged against the "
        "heel implied by the transform, not the corrupted heel column"
    )


def test_errors_are_reported_before_warnings(tmp_path):
    half = BOX_VERTICES[BOX_VERTICES[:, 1] >= 0]
    with make_library(tmp_path / "x.pylot", vertices=half, faces=np.zeros((0, 3))) as lib:
        with raw(lib):
            raw(lib).execute("UPDATE library SET origin_description = '' WHERE id = 1")
        findings = validate(lib)

    severities = [f.severity for f in findings]
    assert Severity.ERROR in severities and Severity.WARNING in severities
    assert severities == sorted(severities, key=lambda s: s is not Severity.ERROR)


def test_findings_are_structured_not_text(populated):
    library, condition, _ = populated
    with raw(library):
        raw(library).execute("UPDATE condition SET heel = 0.25 WHERE id = ?", (condition.id,))

    (finding,) = [f for f in validate(library) if "stored heel" in f.message]
    assert isinstance(finding, Finding)
    assert finding.entity == "condition"
    assert finding.entity_id == condition.id
    assert finding.severity is Severity.ERROR
    assert condition.id in str(finding)

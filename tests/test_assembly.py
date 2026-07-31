"""Assembly, conflicts and maintenance -- spec 02 sections 3 and 5.5.

The distinction this file exists to pin down: **complementary** coverage is
legitimate and expected, **overlapping** coverage is unresolved work. Radiation
from one result and diffraction from another at the same frequency is the first;
two results both supplying added mass at one frequency is the second.

Nothing here resolves a conflict automatically. That is ADR-9, and it is the
failure shape the whole restart exists to remove.
"""

import numpy as np
import pytest
from boxboat import BOX_FACES, BOX_VERTICES, make_dataset

from pylot_db.assembly import AssemblyError, AssemblyKey, assemble, databases
from pylot_db.storage import LibraryError
from pylot_db.validation import Severity, validate


@pytest.fixture
def library_with_mesh(library):
    condition = library.add_condition(
        trim=0.0, heel=0.0, z_origin=-4.0, application_point=[30.0, 0.0, 2.0], condition_id="cond"
    )
    mesh = library.add_mesh(
        condition_id=condition.id,
        vertices=BOX_VERTICES,
        faces=BOX_FACES,
        pct=2.0,
        iterations=20,
        mesh_id="mesh-a",
    )
    return library, condition, mesh


def radiation_only(omegas):
    """A dataset with added mass and damping but no forces."""
    return make_dataset(omegas=omegas).drop_vars("excitation_force").drop_vars("wave_direction")


def diffraction_only(omegas, directions=(0.0, 90.0, 180.0)):
    return make_dataset(omegas=omegas, directions=directions).drop_vars(["added_mass", "radiation_damping"])


def key_of(library):
    (view,) = databases(library)
    return view.key


# --------------------------------------------------------------------------
# What a result provides is recorded, not guessed
# --------------------------------------------------------------------------


def test_a_full_result_reports_both_quantities(library_with_mesh):
    library, _, mesh = library_with_mesh
    library.add_result(mesh_id=mesh.id, data=make_dataset(), water_depth=np.inf)

    (result,) = library.results()
    assert result.has_radiation is True
    assert result.has_diffraction is True


def test_a_radiation_only_result_says_so(library_with_mesh):
    library, _, mesh = library_with_mesh
    library.add_result(mesh_id=mesh.id, data=radiation_only((0.2, 0.5)), water_depth=np.inf)

    (result,) = library.results()
    assert result.has_radiation is True
    assert result.has_diffraction is False
    assert len(result.wave_directions) == 0


# --------------------------------------------------------------------------
# Complementary coverage assembles
# --------------------------------------------------------------------------


def test_radiation_and_diffraction_from_different_meshes_assemble(library_with_mesh):
    """Explicitly legitimate: the same frequencies, different quantities.

    A rule that keyed conflicts on frequency alone would reject this, which is
    why coverage is tracked per quantity.
    """
    library, condition, mesh_a = library_with_mesh
    mesh_b = library.add_mesh(
        condition_id=condition.id,
        vertices=BOX_VERTICES,
        faces=BOX_FACES,
        pct=1.0,
        iterations=20,
        mesh_id="mesh-b",
    )
    omegas = (0.2, 0.5, 0.9)
    library.add_result(mesh_id=mesh_a.id, data=radiation_only(omegas), water_depth=np.inf)
    library.add_result(mesh_id=mesh_b.id, data=diffraction_only(omegas), water_depth=np.inf)

    (view,) = databases(library)
    assert view.usable, [c.describe() for c in view.conflicts + view.incomplete]
    assert len(view.result_ids) == 2
    assert np.allclose(view.omegas, omegas)

    hyddb = assemble(library, view.key, rho=1.025)
    assert np.allclose(hyddb.frequencies, omegas)


def test_complementary_frequency_bands_assemble(library_with_mesh):
    """A coarse low band and a fine high band, on different meshes."""
    library, condition, mesh_a = library_with_mesh
    mesh_b = library.add_mesh(
        condition_id=condition.id,
        vertices=BOX_VERTICES,
        faces=BOX_FACES,
        pct=1.0,
        iterations=20,
        mesh_id="mesh-b",
    )
    library.add_result(mesh_id=mesh_a.id, data=make_dataset(omegas=(0.2, 0.4)), water_depth=np.inf)
    library.add_result(mesh_id=mesh_b.id, data=make_dataset(omegas=(0.8, 1.2)), water_depth=np.inf)

    (view,) = databases(library)
    assert view.usable
    assert np.allclose(view.omegas, (0.2, 0.4, 0.8, 1.2))
    assert np.allclose(assemble(library, view.key, rho=1.025).frequencies, (0.2, 0.4, 0.8, 1.2))


def test_different_physical_settings_are_different_databases(library_with_mesh):
    library, _, mesh = library_with_mesh
    library.add_result(mesh_id=mesh.id, data=make_dataset(), water_depth=np.inf)
    library.add_result(mesh_id=mesh.id, data=make_dataset(), water_depth=50.0)
    library.add_result(mesh_id=mesh.id, data=make_dataset(), water_depth=50.0, forward_speed=3.0)

    views = databases(library)
    assert len(views) == 3, "depth and speed are part of the key, not preferences"
    assert all(view.usable for view in views)


def test_density_is_not_part_of_the_key(library_with_mesh):
    """Two results at one condition are two results at one condition, whatever
    density anyone later wants them at. Before results were normalised, the
    same two would have formed two separate databases -- and a library solved
    for salt water had nothing to offer a fresh-water simulation.
    """
    library, _, mesh = library_with_mesh
    library.add_result(mesh_id=mesh.id, data=make_dataset(omegas=(0.2,)), water_depth=np.inf)
    library.add_result(mesh_id=mesh.id, data=make_dataset(omegas=(0.5,)), water_depth=np.inf)

    (view,) = databases(library)
    assert len(view.result_ids) == 2, "one database, drawing on both"
    assert not hasattr(view.key, "rho")


def test_one_database_delivers_at_any_density(library_with_mesh):
    library, condition, mesh = library_with_mesh
    library.add_result(mesh_id=mesh.id, data=make_dataset(), water_depth=np.inf)
    (view,) = databases(library)

    fresh = assemble(library, view.key, rho=1.000)
    salt = assemble(library, view.key, rho=1.025)

    assert np.allclose(salt.amass(0.5), fresh.amass(0.5) * 1.025)
    assert np.allclose(salt.damping(0.5), fresh.damping(0.5) * 1.025)


# --------------------------------------------------------------------------
# Overlap is a conflict
# --------------------------------------------------------------------------


def test_two_results_covering_one_frequency_conflict(library_with_mesh):
    library, condition, mesh_a = library_with_mesh
    mesh_b = library.add_mesh(
        condition_id=condition.id,
        vertices=BOX_VERTICES,
        faces=BOX_FACES,
        pct=1.0,
        iterations=20,
        mesh_id="mesh-b",
    )
    library.add_result(
        mesh_id=mesh_a.id, data=make_dataset(omegas=(0.2, 0.5)), water_depth=np.inf, result_id="coarse"
    )
    library.add_result(
        mesh_id=mesh_b.id, data=make_dataset(omegas=(0.5, 0.9)), water_depth=np.inf, result_id="fine"
    )

    (view,) = databases(library)
    assert not view.usable
    (conflict,) = view.conflicts
    assert conflict.omega == pytest.approx(0.5)
    assert set(conflict.radiation) == {"coarse", "fine"}


def test_a_conflicted_key_produces_no_database(library_with_mesh):
    """Not a merge to arbitrate. The finer mesh does not silently win.

    An earlier draft of the spec resolved this automatically by lowest pct;
    that decided physics on the user's behalf and hid the disagreement.
    """
    library, condition, mesh_a = library_with_mesh
    mesh_b = library.add_mesh(
        condition_id=condition.id,
        vertices=BOX_VERTICES,
        faces=BOX_FACES,
        pct=1.0,
        iterations=20,
        mesh_id="mesh-b",
    )
    library.add_result(mesh_id=mesh_a.id, data=make_dataset(omegas=(0.5,)), water_depth=np.inf)
    library.add_result(mesh_id=mesh_b.id, data=make_dataset(omegas=(0.5,)), water_depth=np.inf)

    with pytest.raises(AssemblyError, match="in conflict"):
        assemble(library, key_of(library), rho=1.025)


def test_the_conflict_names_both_contributors_and_the_frequency(library_with_mesh):
    """ "This key is conflicted" is not actionable; a user needs to know which."""
    library, condition, mesh_a = library_with_mesh
    mesh_b = library.add_mesh(
        condition_id=condition.id,
        vertices=BOX_VERTICES,
        faces=BOX_FACES,
        pct=1.0,
        iterations=20,
        mesh_id="mesh-b",
    )
    library.add_result(
        mesh_id=mesh_a.id, data=make_dataset(omegas=(0.7,)), water_depth=np.inf, result_id="alpha"
    )
    library.add_result(
        mesh_id=mesh_b.id, data=make_dataset(omegas=(0.7,)), water_depth=np.inf, result_id="beta"
    )

    with pytest.raises(AssemblyError) as excinfo:
        assemble(library, key_of(library), rho=1.025)

    message = str(excinfo.value)
    assert "0.7" in message
    assert "alpha" in message and "beta" in message


# --------------------------------------------------------------------------
# Incompleteness is a different state
# --------------------------------------------------------------------------


def test_radiation_without_diffraction_is_incomplete_not_conflicted(library_with_mesh):
    library, _, mesh = library_with_mesh
    library.add_result(mesh_id=mesh.id, data=radiation_only((0.2, 0.5)), water_depth=np.inf)

    (view,) = databases(library)
    assert not view.conflicts
    assert len(view.incomplete) == 2
    assert "no diffraction" in view.incomplete[0].describe()


def test_a_frequency_covered_by_only_one_quantity_is_incomplete(library_with_mesh):
    library, condition, mesh_a = library_with_mesh
    mesh_b = library.add_mesh(
        condition_id=condition.id,
        vertices=BOX_VERTICES,
        faces=BOX_FACES,
        pct=1.0,
        iterations=20,
        mesh_id="mesh-b",
    )
    library.add_result(mesh_id=mesh_a.id, data=radiation_only((0.2, 0.5)), water_depth=np.inf)
    library.add_result(mesh_id=mesh_b.id, data=diffraction_only((0.2,)), water_depth=np.inf)

    (view,) = databases(library)
    assert [c.omega for c in view.incomplete] == pytest.approx([0.5])

    with pytest.raises(AssemblyError, match="incomplete"):
        assemble(library, view.key, rho=1.025)


def test_validation_reports_conflicts_as_errors_and_gaps_as_warnings(library_with_mesh):
    """Different remedies, so different severities.

    A conflict is a decision to make; incompleteness is work still to do.
    """
    library, condition, mesh_a = library_with_mesh
    mesh_b = library.add_mesh(
        condition_id=condition.id,
        vertices=BOX_VERTICES,
        faces=BOX_FACES,
        pct=1.0,
        iterations=20,
        mesh_id="mesh-b",
    )
    library.add_result(mesh_id=mesh_a.id, data=make_dataset(omegas=(0.5,)), water_depth=np.inf)
    library.add_result(mesh_id=mesh_b.id, data=make_dataset(omegas=(0.5,)), water_depth=np.inf)
    library.add_result(mesh_id=mesh_a.id, data=radiation_only((0.3,)), water_depth=10.0)

    findings = [f for f in validate(library) if f.entity == "database"]
    severities = {f.severity for f in findings}
    assert Severity.ERROR in severities, "the overlap"
    assert Severity.WARNING in severities, "the gap"
    assert any("conflict at" in f.message for f in findings)
    assert any("incomplete at" in f.message for f in findings)


def test_a_clean_library_reports_no_database_findings(library_with_mesh):
    library, _, mesh = library_with_mesh
    library.add_result(mesh_id=mesh.id, data=make_dataset(), water_depth=np.inf)
    assert [f for f in validate(library) if f.entity == "database"] == []


# --------------------------------------------------------------------------
# Resolving a conflict by deleting frequencies
# --------------------------------------------------------------------------


@pytest.fixture
def conflicted(library_with_mesh):
    """Two results overlapping at 0.5 only."""
    library, condition, mesh_a = library_with_mesh
    mesh_b = library.add_mesh(
        condition_id=condition.id,
        vertices=BOX_VERTICES,
        faces=BOX_FACES,
        pct=1.0,
        iterations=20,
        mesh_id="mesh-b",
    )
    library.add_result(
        mesh_id=mesh_a.id, data=make_dataset(omegas=(0.2, 0.5)), water_depth=np.inf, result_id="coarse"
    )
    library.add_result(
        mesh_id=mesh_b.id, data=make_dataset(omegas=(0.5, 0.9)), water_depth=np.inf, result_id="fine"
    )
    return library


def test_the_plan_predicts_exactly_what_the_deletion_does(conflicted):
    plan = conflicted.plan_frequency_deletion("coarse", [0.5])
    assert plan.frequencies_removed == {"coarse": (0.5,)}
    assert plan.results_removed == ()

    done = conflicted.delete_frequencies("coarse", [0.5])
    assert done == plan


def test_deleting_the_overlapping_frequency_resolves_the_conflict(conflicted):
    """The loser is often wrong over only part of its range.

    Binning a whole expensive run to fix three frequencies is what makes users
    keep duplicates instead of cleaning up.
    """
    assert databases(conflicted)[0].conflicts

    conflicted.delete_frequencies("coarse", [0.5])

    (view,) = databases(conflicted)
    assert view.usable
    assert np.allclose(view.omegas, (0.2, 0.5, 0.9))
    assert set(view.result_ids) == {"coarse", "fine"}, "both results survive"
    assert np.allclose(assemble(conflicted, view.key, rho=1.025).frequencies, (0.2, 0.5, 0.9))


def test_the_trimmed_result_keeps_its_remaining_data(conflicted):
    conflicted.delete_frequencies("coarse", [0.5])

    dataset = conflicted.result_dataset("coarse")
    assert np.allclose(dataset["omega"].values, (0.2,))
    assert dataset["excitation_force"].dtype == complex

    (result,) = [r for r in conflicted.results() if r.id == "coarse"]
    assert np.allclose(result.omegas, (0.2,)), "the recorded grid is updated with the data"


def test_removing_every_frequency_removes_the_result(conflicted):
    """An empty result is not a state worth representing."""
    plan = conflicted.plan_frequency_deletion("coarse", [0.2, 0.5])
    assert plan.results_removed == ("coarse",)
    assert plan.frequencies_removed == {}

    conflicted.delete_frequencies("coarse", [0.2, 0.5])
    assert [r.id for r in conflicted.results()] == ["fine"]


def test_deleting_a_frequency_that_is_not_there_does_nothing(conflicted):
    plan = conflicted.delete_frequencies("coarse", [3.3])
    assert plan.is_empty
    assert np.allclose(conflicted.result_dataset("coarse")["omega"].values, (0.2, 0.5))


def test_resolving_one_conflict_must_not_silently_create_a_gap(conflicted):
    """Trading a conflict for an unreported hole is worse than the conflict.

    Removing 0.5 from *both* leaves the key usable but shorter -- the plan says
    so in advance, which is the whole point of previewing.
    """
    first = conflicted.plan_frequency_deletion("coarse", [0.5])
    second = conflicted.plan_frequency_deletion("fine", [0.5])
    assert first.frequencies_removed and second.frequencies_removed

    conflicted.delete_frequencies("coarse", [0.5])
    conflicted.delete_frequencies("fine", [0.5])

    (view,) = databases(conflicted)
    assert view.usable
    assert np.allclose(view.omegas, (0.2, 0.9)), "0.5 is gone from the database entirely"


# --------------------------------------------------------------------------
# Deleting meshes and conditions
# --------------------------------------------------------------------------


def test_deleting_a_referenced_mesh_is_refused_and_names_the_dependants(library_with_mesh):
    """The previous implementation could orphan results because its reference
    lookup silently returned nothing.
    """
    library, _, mesh = library_with_mesh
    library.add_result(mesh_id=mesh.id, data=make_dataset(), water_depth=np.inf, result_id="dependant")

    with pytest.raises(LibraryError, match="dependant"):
        library.delete_mesh(mesh.id)

    assert len(library.meshes()) == 1, "nothing was removed"
    assert len(library.results()) == 1


def test_cascade_removes_the_dependants_explicitly(library_with_mesh):
    library, _, mesh = library_with_mesh
    library.add_result(mesh_id=mesh.id, data=make_dataset(), water_depth=np.inf, result_id="dependant")

    plan = library.delete_mesh(mesh.id, cascade=True)
    assert plan.results_removed == ("dependant",)
    assert library.meshes() == []
    assert library.results() == []


def test_an_unreferenced_mesh_deletes_without_cascade(library_with_mesh):
    library, _, mesh = library_with_mesh
    plan = library.delete_mesh(mesh.id)
    assert plan.results_removed == ()
    assert library.meshes() == []


def test_deleting_a_referenced_condition_is_refused(library_with_mesh):
    library, condition, mesh = library_with_mesh
    library.add_result(mesh_id=mesh.id, data=make_dataset(), water_depth=np.inf)

    with pytest.raises(LibraryError, match="1 mesh"):
        library.delete_condition(condition.id)

    plan = library.delete_condition(condition.id, cascade=True)
    assert plan.meshes_removed == ("mesh-a",)
    assert len(plan.results_removed) == 1
    assert library.conditions() == []


def test_the_library_is_still_valid_after_a_cascade(library_with_mesh):
    """A cascade must not leave anything dangling -- foreign keys would refuse,
    which is exactly why the order inside the transaction matters.
    """
    library, condition, mesh = library_with_mesh
    library.add_result(mesh_id=mesh.id, data=make_dataset(), water_depth=np.inf)

    library.delete_condition(condition.id, cascade=True)
    assert validate(library) == []


def test_unknown_ids_are_refused_by_name(library_with_mesh):
    library, _, _ = library_with_mesh
    with pytest.raises(LibraryError, match="no mesh"):
        library.delete_mesh("ghost")
    with pytest.raises(LibraryError, match="no condition"):
        library.delete_condition("ghost")
    with pytest.raises(LibraryError, match="no result"):
        library.delete_result("ghost")


# --------------------------------------------------------------------------
# Assembling by an unknown key
# --------------------------------------------------------------------------


def test_an_unknown_key_is_refused(library_with_mesh):
    library, _, _ = library_with_mesh
    with pytest.raises(AssemblyError, match="no results"):
        assemble(library, AssemblyKey("cond", 0.0, np.inf), rho=1.025)


def test_an_empty_library_has_no_databases(library):
    assert databases(library) == []

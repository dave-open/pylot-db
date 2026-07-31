"""Spec 11: the read side reached as methods on the library.

Two kinds of thing here. The **navigation** methods are thin delegations, so
what is worth testing is that they delegate to the right function with the
right arguments -- asserted by comparing against the free function on the same
library, which would also catch a method that quietly did something else.

The **probe editing** methods are not thin: adding or removing a probe has to
recompute every stored condition, and a library holding probes derived from two
different sets would rank conditions against inconsistent references with no
way to repair it afterwards.
"""

import inspect

import numpy as np
import pytest
from boxboat import make_dataset, make_library
from mafredo.hyddb1 import Hyddb1

from pylot_db.assembly import assemble, databases
from pylot_db.frames import transform
from pylot_db.matching import deliver, select
from pylot_db.probes import probes_for_condition
from pylot_db.storage import Library, LibraryError
from pylot_db.validation import validate

FILTERS = {"water_depth": np.inf, "forward_speed": 0.0}


@pytest.fixture
def library(tmp_path):
    lib = make_library(tmp_path / "box.pylot")
    condition = lib.add_condition(
        trim=0.0, heel=0.0, z_origin=-4.0, application_point=[30.0, 0.0, 2.0], condition_id="design"
    )
    mesh = lib.add_mesh(
        condition_id=condition.id,
        vertices=np.zeros((3, 3)),
        faces=np.zeros((1, 3), dtype=int),
        pct=2.0,
        iterations=20,
        mesh_id="fine",
    )
    lib.add_result(
        mesh_id=mesh.id,
        data=make_dataset(),
        water_depth=np.inf,
        solver_name="Capytaine",
        solver_version="2.3.1",
        result_id="run1",
    )
    yield lib
    lib.close()


# --------------------------------------------------------------------------
# Single-item lookups
# --------------------------------------------------------------------------


def test_a_mesh_can_be_fetched_by_id(library):
    assert library.mesh("fine").id == "fine"
    assert library.mesh("fine").condition_id == "design"


def test_fetching_one_mesh_reads_one_row(library):
    """The reason this exists. A mesh carries its geometry, so the alternative
    -- scanning meshes() -- loads every mesh in the library to return one.
    """
    scanned = next(m for m in library.meshes() if m.id == "fine")
    single = library.mesh("fine")

    assert np.array_equal(single.vertices, scanned.vertices)
    assert np.array_equal(single.faces, scanned.faces)
    assert single.is_xz_symmetric == scanned.is_xz_symmetric
    assert single.pct == scanned.pct


def test_a_result_can_be_fetched_by_id(library):
    assert library.result("run1").solver_name == "Capytaine"
    assert library.result("run1").id == library.results()[0].id


@pytest.mark.parametrize(("method", "message"), [("mesh", "no mesh"), ("result", "no result")])
def test_an_unknown_id_is_refused_by_name(library, method, message):
    with pytest.raises(LibraryError, match=message):
        getattr(library, method)("ghost")


# --------------------------------------------------------------------------
# Probe editing
# --------------------------------------------------------------------------


def test_adding_a_probe_returns_its_index_and_appends_it(library):
    before = len(library.probe_xy)
    index = library.add_probe(12.0, -3.0)

    assert index == before
    assert len(library.probe_xy) == before + 1
    assert library.probe_xy[index] == pytest.approx([12.0, -3.0])


def test_adding_a_probe_recomputes_every_stored_condition(library):
    """The whole reason this is not a one-line append.

    A condition's probes are its ``probe_xy`` solved onto the waterplane. Leave
    a stored condition alone and it keeps ranking against the old set, which
    cannot be detected afterwards -- the original positions are gone.
    """
    library.add_probe(12.0, -3.0)
    condition = library.condition("design")

    assert len(condition.probes) == len(library.probe_xy)
    assert condition.probes == pytest.approx(probes_for_condition(condition.transform, library.probe_xy))


def test_a_probe_added_to_an_upright_condition_lies_on_the_waterplane(library):
    """Independently of probes_for_condition: at z_origin = -4 and no
    heel or trim, every probe sits at vessel-local z = 4.
    """
    library.add_probe(12.0, -3.0)
    probes = library.condition("design").probes

    assert probes[:, 2] == pytest.approx(4.0)


def test_an_exact_match_still_scores_zero_after_editing_probes(library):
    """The property that makes probes worth anything, checked after a change."""
    library.add_probe(12.0, -3.0)
    ranking = select(library, z_origin=-4.0, **FILTERS)

    assert ranking.best.rms_error == pytest.approx(0.0, abs=1e-12)
    assert len(ranking.best.probe_errors) == 5


def test_removing_a_probe_renumbers_the_rest(library):
    library.set_probe_xy([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])
    library.remove_probe(0)

    assert library.probe_xy == pytest.approx(np.array([[1.0, 1.0], [2.0, 2.0]]))
    assert len(library.condition("design").probes) == 2


def test_removing_a_probe_out_of_range_is_refused(library):
    with pytest.raises(LibraryError, match="no probe at index"):
        library.remove_probe(99)


def test_the_last_probe_cannot_be_removed(library):
    """A library with no probes ranks every condition identically, which is a
    worse outcome than refusing -- and it looks like a working match.
    """
    library.set_probe_xy([[0.0, 0.0]])

    with pytest.raises(LibraryError, match="last probe"):
        library.remove_probe(0)

    assert len(library.probe_xy) == 1


# --------------------------------------------------------------------------
# Navigation
# --------------------------------------------------------------------------


def test_databases_matches_the_free_function(library):
    assert library.databases() == databases(library)
    assert len(library.databases()) == 1


def test_validate_matches_the_free_function(library):
    assert library.validate() == validate(library)
    assert library.validate() == []


def test_assemble_matches_the_free_function(library):
    key = library.databases()[0].key
    by_method = library.assemble(key, rho=1.025)
    by_function = assemble(library, key, rho=1.025)

    assert np.allclose(by_method.amass(0.5), by_function.amass(0.5))
    assert by_method.phase_origin == pytest.approx(by_function.phase_origin)


def test_select_matches_the_free_function(library):
    by_method = library.select(z_origin=-4.1, **FILTERS)
    by_function = select(library, z_origin=-4.1, **FILTERS)

    assert by_method.best.condition.id == by_function.best.condition.id
    assert by_method.best.rms_error == pytest.approx(by_function.best.rms_error)
    assert by_method.best.rms_error > 0.0, "a real mismatch, so equality is not two zeros"


def test_deliver_matches_the_free_function(library):
    candidate = library.select(z_origin=-4.0, **FILTERS).best
    by_method = library.deliver(candidate, rho=1.025)
    by_function = deliver(library, candidate, rho=1.025)

    assert np.allclose(by_method.hyddb.amass(0.5), by_function.hyddb.amass(0.5))
    assert by_method.application_point == pytest.approx(by_function.application_point)


def test_deliver_passes_the_offset_through(library):
    """A keyword-only argument is exactly the sort of thing a delegation drops."""
    candidate = library.select(z_origin=-4.0, **FILTERS).best
    shifted = library.deliver(candidate, offset=(1.0, 2.0, 3.0), rho=1.025)

    assert shifted.application_point == pytest.approx([31.0, 2.0, 5.0])


# --------------------------------------------------------------------------
# The database, in mafredo format
# --------------------------------------------------------------------------


def test_a_condition_yields_its_database_directly(library):
    """The route that does not go through an AssemblyKey or through matching."""
    hyddb = library.hyddb("design", rho=1.025)

    assert isinstance(hyddb, Hyddb1)
    assert hyddb.frequencies == pytest.approx([0.2, 0.5, 0.9])
    # Stored over 0..180 and delivered over the whole circle: the boxboat is
    # declared symmetric and this condition has no heel, so the port half is
    # the mirror image and is filled in on delivery (spec 04 section 8).
    assert hyddb.wave_directions == pytest.approx([0.0, 90.0, 180.0, 270.0]), (
        "degrees, direction of travel, expanded to the full circle"
    )


def test_it_agrees_with_assembling_the_key_by_hand(library):
    by_condition = library.hyddb("design", rho=1.025)
    by_key = library.assemble(library.databases()[0].key, rho=1.025)

    assert np.allclose(by_condition.amass(0.5), by_key.amass(0.5))
    assert by_condition.phase_origin == pytest.approx(by_key.phase_origin)


def test_it_takes_the_condition_object_too(library):
    assert np.allclose(
        library.hyddb(library.condition("design"), rho=1.025).amass(0.5),
        library.hyddb("design", rho=1.025).amass(0.5),
    )


def test_an_unknown_condition_is_refused(library):
    with pytest.raises(LibraryError, match="no condition"):
        library.hyddb("ghost", rho=1.025)


def test_a_condition_with_no_results_says_so(library):
    library.add_condition(
        trim=0.0, heel=0.0, z_origin=-2.0, application_point=[30.0, 0.0, 1.0], condition_id="bare"
    )

    with pytest.raises(LibraryError, match="no results at all"):
        library.hyddb("bare", rho=1.025)


def add_shallow_water(library):
    """A second result at the same condition, in 50 m of water instead of deep."""
    library.add_result(
        mesh_id="fine",
        data=make_dataset(),
        water_depth=50.0,
        solver_name="Capytaine",
        solver_version="2.3.1",
        result_id="run-shallow",
    )


def test_density_is_not_a_filter(library):
    """One database, delivered at whatever density is asked for.

    Before results were normalised, salt water and fresh water were separate
    databases with separate assembly keys, and a library solved for one had
    nothing at all to offer the other.
    """
    salt = library.hyddb("design", rho=1.025)
    fresh = library.hyddb("design", rho=1.000)

    assert np.allclose(salt.amass(0.5), fresh.amass(0.5) * 1.025)
    assert len(library.databases()) == 1, "one database, not one per density"


def test_two_databases_for_one_condition_are_reported_not_picked_between(library):
    """ADR-9. Deep water and 50 m of water are different physical situations
    and there is no sense in which one of them is the default.
    """
    add_shallow_water(library)

    with pytest.raises(LibraryError, match="has 2 databases") as excinfo:
        library.hyddb("design", rho=1.025)

    message = str(excinfo.value)
    assert "depth=inf" in message and "depth=50" in message, "both are named, so the choice is actionable"


def test_a_filter_narrows_an_ambiguous_condition(library):
    add_shallow_water(library)

    deep = library.hyddb("design", rho=1.025, water_depth=np.inf)
    shallow = library.hyddb("design", rho=1.025, water_depth=50.0)

    assert isinstance(deep, Hyddb1)
    assert isinstance(shallow, Hyddb1)


def test_a_filter_that_matches_nothing_lists_what_is_on_offer(library):
    with pytest.raises(LibraryError, match="no database for condition") as excinfo:
        library.hyddb("design", rho=1.025, water_depth=12.0)

    assert "depth=inf" in str(excinfo.value), "it says what the condition does have"


# --------------------------------------------------------------------------
# Introspection
# --------------------------------------------------------------------------


def public_methods(cls):
    return [
        (name, value)
        for name, value in vars(cls).items()
        if not name.startswith("_") and (inspect.isfunction(value) or isinstance(value, classmethod | staticmethod))
    ]


@pytest.mark.parametrize(("name", "method"), public_methods(Library), ids=lambda v: v if isinstance(v, str) else "")
def test_every_public_method_has_a_readable_signature(name, method):
    """``Library`` is what tools and users introspect, so its annotations have
    to resolve at runtime.

    Under PEP 649 an annotation is evaluated on demand in module globals, so a
    return type imported only under ``TYPE_CHECKING`` raises ``NameError``
    here -- which is exactly what ``databases``, ``assemble``, ``select``,
    ``deliver`` and ``validate`` did before ``storage`` imported those three
    modules for real. ``help()`` degrades gracefully and hides it; this does
    not.
    """
    signature = inspect.signature(method if not isinstance(method, classmethod | staticmethod) else method.__func__)

    assert signature.return_annotation is not inspect.Signature.empty, f"{name} declares no return type"


def test_the_signature_check_covers_the_methods_it_was_written_for():
    """The guard on the guard. A parametrisation that silently collected
    nothing would pass forever.
    """
    names = {name for name, _ in public_methods(Library)}

    assert {"databases", "assemble", "select", "deliver", "validate"} <= names
    assert len(names) > 20

"""Phase 1 exit criteria: a library round trips, and its integrity is real.

Two of these are easy to write in a way that cannot fail, and worthless if
written that way:

- *foreign keys are enforced* -- SQLite has them **off by default**, per
  connection. A test that only inserts valid rows passes either way, so the
  test here inserts a dangling reference and requires the engine to refuse it.
- *an interrupted write leaves the previous state* -- proven by interrupting a
  real multi-statement write, not by asserting that a successful one succeeded.
"""

import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import PureWindowsPath

import numpy as np
import pytest

from pylot_db.frames import decompose, transform
from pylot_db.probes import default_probe_xy
from pylot_db.storage import combination_differences, SCHEMA_VERSION, Library, LibraryError, _file_uri, _Rows
from boxboat import BOX_FACES, BOX_VERTICES, make_dataset, make_library

# --------------------------------------------------------------------------
# Create and open
# --------------------------------------------------------------------------


def test_create_then_open_round_trips_the_library_fields(tmp_path):
    path = tmp_path / "x.pylot"
    with make_library(path):
        pass
    with Library.open(path) as lib:
        assert lib.info.vessel_name == "Boxboat"
        assert lib.info.description == "a box that floats"
        assert lib.info.origin_description == "stern, centerline, keel"


def test_base_shape_round_trips_exactly(tmp_path):
    """Exactly, not approximately. STL would lose the face indices entirely."""
    path = tmp_path / "x.pylot"
    with make_library(path):
        pass
    with Library.open(path) as lib:
        base = lib.base_shape
        assert np.array_equal(base.vertices, BOX_VERTICES)
        assert np.array_equal(base.faces, BOX_FACES)
        assert base.faces.dtype == np.int64
        assert base.is_xz_symmetric is True


def test_probes_default_to_the_bounding_box_corners(library):
    assert np.allclose(library.probe_xy, default_probe_xy(BOX_VERTICES))
    assert library.probe_xy.shape == (4, 2)


def test_origin_description_is_required(tmp_path):
    with pytest.raises(LibraryError, match="origin_description"):
        make_library(tmp_path / "x.pylot", origin_description="   ")


def test_create_refuses_to_overwrite(tmp_path):
    path = tmp_path / "x.pylot"
    with make_library(path):
        pass
    with pytest.raises(LibraryError, match="already exists"):
        make_library(path)


def test_a_failed_create_leaves_no_file_behind(tmp_path):
    path = tmp_path / "x.pylot"
    with pytest.raises(LibraryError):
        make_library(path, origin_description="")
    assert not path.exists()


def test_open_reports_the_three_ways_a_file_can_be_wrong(tmp_path):
    missing = tmp_path / "nope.pylot"
    with pytest.raises(LibraryError, match="does not exist"):
        Library.open(missing)

    not_a_database = tmp_path / "text.pylot"
    not_a_database.write_text("this is not a database")
    with pytest.raises(LibraryError, match="not a readable pylot library"):
        Library.open(not_a_database)

    empty_db = tmp_path / "empty.pylot"
    sqlite3.connect(empty_db).close()
    with pytest.raises(LibraryError, match="no schema version|not a readable"):
        Library.open(empty_db)


def test_open_refuses_a_library_from_the_future(tmp_path):
    path = tmp_path / "x.pylot"
    with make_library(path):
        pass
    connection = sqlite3.connect(path)
    connection.execute(f"PRAGMA user_version = {SCHEMA_VERSION + 1}")
    connection.close()

    with pytest.raises(LibraryError, match="Upgrade pylot-db"):
        Library.open(path)


def test_schema_version_is_recorded_from_the_first_commit(tmp_path):
    path = tmp_path / "x.pylot"
    with make_library(path):
        pass
    connection = sqlite3.connect(path)
    assert connection.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
    connection.close()


# --------------------------------------------------------------------------
# Read-only
# --------------------------------------------------------------------------
#
# A reader that only wants to look at a vessel -- DAVE -- must be able to do so
# without altering the directory the library sits in and without needing write
# access to it. The tests here are about what happens *on disk*, because the
# part that goes wrong is invisible from the API: a normal open reads back
# perfectly well while quietly leaving two files behind.


def test_read_only_library_reads_the_same_values(tmp_path):
    path = tmp_path / "x.pylot"
    with make_library(path) as lib:
        condition = lib.add_condition(trim=0.0, heel=0.0, z_origin=-4.0, application_point=[30.0, 0.0, -2.0])

    with Library.open(path, read_only=True) as lib:
        assert lib.read_only is True
        assert lib.info.vessel_name == "Boxboat"
        assert np.array_equal(lib.base_shape.vertices, BOX_VERTICES)
        assert [c.id for c in lib.conditions()] == [condition.id]


def test_read_only_open_leaves_no_side_files(tmp_path):
    """The bug this exists for: ``-wal`` and ``-shm`` appearing next to a library.

    A read-write open creates both, which is fine where a library lives and not
    fine anywhere a reader is only passing through -- a temporary directory
    being packaged up, or a read-only share.
    """
    path = tmp_path / "x.pylot"
    with make_library(path):
        pass
    before = sorted(p.name for p in tmp_path.iterdir())

    with Library.open(path, read_only=True):
        assert sorted(p.name for p in tmp_path.iterdir()) == before

    assert sorted(p.name for p in tmp_path.iterdir()) == before


def test_read_only_open_works_without_write_access_to_the_directory(tmp_path):
    """A library on a read-only share is still a library."""
    path = tmp_path / "x.pylot"
    with make_library(path):
        pass

    directory = tmp_path / "readonly"
    directory.mkdir()
    path.rename(directory / "x.pylot")
    directory.chmod(0o500)
    try:
        with Library.open(directory / "x.pylot", read_only=True) as lib:
            assert lib.info.vessel_name == "Boxboat"
    finally:
        directory.chmod(0o700)


def test_read_only_falls_back_when_a_wal_file_is_present(tmp_path):
    """``immutable`` would answer from the main file and miss the ``-wal``.

    A writer that is still open, or one that died before it could check-point,
    leaves committed rows in the ``-wal`` only. Reading past those would not
    fail -- it would silently answer from an older library, which is the one
    outcome worse than refusing.
    """
    path = tmp_path / "x.pylot"
    writer = make_library(path)
    condition = writer.add_condition(trim=0.0, heel=0.0, z_origin=-4.0, application_point=[30.0, 0.0, -2.0])
    assert path.with_name(path.name + "-wal").exists(), "precondition: the writer is holding a WAL"

    with Library.open(path, read_only=True) as lib:
        assert [c.id for c in lib.conditions()] == [condition.id]

    writer.close()


def test_read_only_library_refuses_to_be_changed(tmp_path):
    path = tmp_path / "x.pylot"
    with make_library(path):
        pass

    with Library.open(path, read_only=True) as lib, pytest.raises(LibraryError, match="read-only"):
        lib.add_condition(trim=0.0, heel=0.0, z_origin=-4.0, application_point=[30.0, 0.0, -2.0])


def test_read_only_handles_a_name_a_uri_would_choke_on(tmp_path):
    """A file name is not a URI. ``?``, ``#`` and ``%`` all mean something in one."""
    path = tmp_path / "boxboat #2 (50% load).pylot"
    with make_library(path):
        pass

    with Library.open(path, read_only=True) as lib:
        assert lib.info.vessel_name == "Boxboat"


@pytest.mark.skipif(sqlite3.threadsafety == 0, reason="a single-thread SQLite build can not share a reader")
@pytest.mark.parametrize("writer_open", [False, True], ids=["immutable", "wal-fallback"])
def test_read_only_library_can_be_used_and_closed_from_another_thread(tmp_path, writer_open):
    """A reader caches its library, and the thread that first needed it is not the one that closes it.

    dave keeps one open library per vessel: a report or a background thread may
    be the first to read it, the main thread reads it afterwards, and the
    garbage collector closes it from whichever thread it runs on. sqlite3 ties a
    connection to the thread that made it unless told otherwise, so each of
    those raised ``ProgrammingError`` (dave#237).
    """
    path = tmp_path / "x.pylot"
    writer = make_library(path)
    if not writer_open:
        writer.close()

    opened = {}
    thread = threading.Thread(target=lambda: opened.setdefault("lib", Library.open(path, read_only=True)))
    thread.start()
    thread.join()

    lib = opened["lib"]
    assert lib.info.vessel_name == "Boxboat"
    lib.close()

    if writer_open:
        writer.close()


def test_fetched_rows_are_released_as_they_are_read():
    """A reader fetches its rows under the lock, but must not hold every one until the last is read.

    ``meshes()`` decodes each row's geometry BLOB as it goes; a buffer that kept
    the rows would hold all raw geometry next to all decoded geometry.
    """
    rows = _Rows([(1, b"a"), (2, b"b"), (3, b"c")])
    seen = []
    for row in rows:
        seen.append(row)
        assert len(rows) == 3 - len(seen)
    assert seen == [(1, b"a"), (2, b"b"), (3, b"c")]

    rows = _Rows([(1,), (2,)])
    assert rows.fetchone() == (1,)
    assert rows.fetchall() == [(2,)]
    assert rows.fetchone() is None


@pytest.mark.parametrize("threadsafety, shared", [(0, False), (1, True), (3, True)])
def test_read_only_library_crosses_threads_unless_sqlite_is_single_threaded(tmp_path, monkeypatch, threadsafety, shared):
    """Multi-thread SQLite (1) allows a connection in any thread, one at a time, which the lock ensures.

    Only a single-thread build (0) can not share a connection at all, so only there the check stays.
    """
    path = tmp_path / "x.pylot"
    with make_library(path):
        pass
    monkeypatch.setattr(sqlite3, "threadsafety", threadsafety)

    opened = {}
    thread = threading.Thread(target=lambda: opened.setdefault("lib", Library.open(path, read_only=True)))
    thread.start()
    thread.join()

    lib = opened["lib"]
    if shared:
        assert lib.info.vessel_name == "Boxboat"
        lib.close()
    else:
        with pytest.raises(sqlite3.ProgrammingError, match="same thread"):
            lib.info  # noqa: B018


@pytest.mark.skipif(sqlite3.threadsafety == 0, reason="a single-thread SQLite build can not share a reader")
def test_read_only_library_can_be_read_from_several_threads_at_once(tmp_path):
    path = tmp_path / "x.pylot"
    with make_library(path) as writer:
        writer.add_condition(trim=0.0, heel=0.0, z_origin=-4.0, application_point=[30.0, 0.0, -2.0])

    with Library.open(path, read_only=True) as lib, ThreadPoolExecutor(max_workers=8) as pool:
        names = list(pool.map(lambda _: (lib.info.vessel_name, len(lib.conditions())), range(200)))

    assert set(names) == {("Boxboat", 1)}


@pytest.mark.parametrize(
    ("windows_path", "expected"),
    [
        (r"C:\lib\x.pylot", "file:///C:/lib/x.pylot"),
        (r"\\fileserver\vessels\x.pylot", "file:////fileserver/vessels/x.pylot"),
        (r"C:\lib\a b#2.pylot", "file:///C:/lib/a%20b%232.pylot"),
    ],
)
def test_the_file_uri_keeps_a_unc_host_out_of_the_authority(windows_path, expected):
    """``Path.as_uri`` writes ``file://fileserver/...``, which sqlite refuses outright.

    *invalid uri authority* - so a library on a shared drive would not open at all. The host has
    to sit in the path, behind an empty authority. Pure string work, so it is checked on every
    platform rather than only where a UNC path can exist.
    """
    assert _file_uri(PureWindowsPath(windows_path)) == expected


def test_the_file_uri_matches_as_uri_where_as_uri_is_right(tmp_path):
    """Everything but UNC, so the escaping is not quietly its own dialect."""
    path = (tmp_path / "a b#2%.pylot").absolute()
    assert _file_uri(path) == path.as_uri()


def test_open_is_read_write_by_default(tmp_path):
    path = tmp_path / "x.pylot"
    with make_library(path):
        pass

    with Library.open(path) as lib:
        assert lib.read_only is False
        lib.add_condition(trim=0.0, heel=0.0, z_origin=-4.0, application_point=[30.0, 0.0, -2.0])


# --------------------------------------------------------------------------
# Integrity -- the reason SQLite was chosen at all
# --------------------------------------------------------------------------


def test_foreign_keys_are_actually_enforced(library):
    """SQLite has foreign keys OFF by default, per connection.

    Without this test the pragma could be dropped and everything would keep
    working until a library quietly grew an orphaned result -- which is one of
    the failures the previous implementation actually had.
    """
    with pytest.raises(sqlite3.IntegrityError):
        with library._transaction() as connection:
            connection.execute(
                "INSERT INTO mesh (id, condition_id, vertices, faces, is_xz_symmetric,"
                " pct, iterations) VALUES ('orphan', 'no-such-condition', ?, ?, 0, 2.0, 20)",
                (b"", b""),
            )


def test_the_pragma_is_set_on_the_connection(library):
    assert library._connection.execute("PRAGMA foreign_keys").fetchone()[0] == 1


def test_adding_a_mesh_to_an_unknown_condition_is_refused(library):
    with pytest.raises(LibraryError, match="no condition"):
        library.add_mesh(condition_id="nope", vertices=BOX_VERTICES, faces=BOX_FACES, pct=2.0, iterations=20)


def test_adding_a_result_to_an_unknown_mesh_is_refused(library):
    with pytest.raises(LibraryError, match="no mesh"):
        library.add_result(mesh_id="nope", data=make_dataset(), water_depth=np.inf)


def test_an_interrupted_write_leaves_the_previous_state(library, monkeypatch):
    """Interrupt a real multi-statement write, half way through.

    set_probe_xy updates the library row and then every condition. If the
    transaction were not atomic, the probes would be left derived from two
    different probe sets -- a state that cannot be repaired afterwards, because
    the original positions are gone.

    The interruption is injected into probes_for_condition rather than into the
    connection: sqlite3.Connection.execute is read-only and cannot be patched,
    and this fails at a more realistic point anyway -- after the library row and
    the first condition have already been written.
    """
    import pylot_db.storage as storage_module

    for i in range(3):
        library.add_condition(trim=0.0, heel=0.0, z_origin=-4.0 - i, application_point=[30.0, 0.0, -2.0])
    before_xy = library.probe_xy.copy()
    before_probes = [c.probes.copy() for c in library.conditions()]

    real = storage_module.probes_for_condition
    calls = {"n": 0}

    def fail_on_the_second_condition(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("simulated crash mid-write")
        return real(*args, **kwargs)

    monkeypatch.setattr(storage_module, "probes_for_condition", fail_on_the_second_condition)

    with pytest.raises(RuntimeError, match="simulated crash"):
        library.set_probe_xy(np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]))
    assert calls["n"] == 2, "the write must have got past the first condition to be a real test"

    monkeypatch.undo()
    assert np.array_equal(library.probe_xy, before_xy), "the library row was not rolled back"
    for got, expected in zip(library.conditions(), before_probes, strict=True):
        assert np.array_equal(got.probes, expected), "a condition kept a half-written probe set"


# --------------------------------------------------------------------------
# Conditions
# --------------------------------------------------------------------------


def test_condition_round_trips_with_its_derived_fields(populated):
    library, condition, _, _ = populated
    (stored,) = library.conditions()

    assert stored.id == condition.id
    assert stored.label == "design"
    assert np.allclose(stored.transform, transform(0.0, 0.0, -4.0))
    assert (stored.trim, stored.heel, stored.z_origin) == pytest.approx((0.0, 0.0, -4.0))
    assert np.allclose(stored.application_point, [30.0, 0.0, -2.0])


def test_stored_scalars_agree_with_the_stored_transform(library):
    condition = library.add_condition(trim=0.1, heel=-0.05, z_origin=-4.0, application_point=[30.0, 0.0, -2.0])
    stored = library.condition(condition.id)
    assert decompose(stored.transform) == pytest.approx((stored.trim, stored.heel, stored.z_origin), abs=1e-12)


def test_condition_probes_are_derived_not_supplied(library):
    """The caller cannot hand in probes, so they cannot disagree with the transform."""
    condition = library.add_condition(trim=0.1, heel=0.0, z_origin=-4.0, application_point=[30.0, 0.0, -2.0])
    probes = library.condition(condition.id).probes
    assert probes.shape == (4, 3)
    # Each probe lies on the diffraction waterplane.
    in_diffraction = (condition.transform @ np.c_[probes, np.ones(len(probes))].T).T
    assert np.allclose(in_diffraction[:, 2], 0.0, atol=1e-12)


def test_out_of_domain_condition_is_refused_before_anything_is_written(library):
    with pytest.raises(ValueError, match="slope"):
        library.add_condition(trim=15.0, heel=0.0, z_origin=-4.0, application_point=[30.0, 0.0, -2.0])
    assert library.conditions() == []


def test_unknown_condition_id_is_named_in_the_error(library):
    with pytest.raises(LibraryError, match="no condition with id 'ghost'"):
        library.condition("ghost")


# --------------------------------------------------------------------------
# Probe edits
# --------------------------------------------------------------------------


def test_editing_probe_xy_recomputes_every_condition(library):
    for i in range(3):
        library.add_condition(trim=0.05 * i, heel=0.0, z_origin=-4.0 - i, application_point=[30.0, 0.0, -2.0])

    new_xy = np.array([[0.0, 0.0], [60.0, 0.0], [30.0, 10.0]])
    library.set_probe_xy(new_xy)

    assert np.allclose(library.probe_xy, new_xy)
    for condition in library.conditions():
        assert condition.probes.shape == (3, 3)
        assert np.allclose(condition.probes[:, :2], new_xy)
        in_diffraction = (condition.transform @ np.c_[condition.probes, np.ones(3)].T).T
        assert np.allclose(in_diffraction[:, 2], 0.0, atol=1e-12)


# --------------------------------------------------------------------------
# Meshes
# --------------------------------------------------------------------------


def test_mesh_round_trips_exactly(populated):
    library, _, mesh, _ = populated
    (stored,) = library.meshes()
    assert np.array_equal(stored.vertices, BOX_VERTICES)
    assert np.array_equal(stored.faces, BOX_FACES)
    assert (stored.pct, stored.iterations) == (2.0, 20)
    assert stored.id == mesh.id


def test_mesh_symmetry_is_derived_from_the_condition_not_supplied(library):
    upright = library.add_condition(trim=0.1, heel=0.0, z_origin=-4.0, application_point=[30.0, 0.0, -2.0])
    heeled = library.add_condition(trim=0.0, heel=0.05, z_origin=-4.0, application_point=[30.0, 0.0, -2.0])

    a = library.add_mesh(condition_id=upright.id, vertices=BOX_VERTICES, faces=BOX_FACES, pct=2.0, iterations=20)
    b = library.add_mesh(condition_id=heeled.id, vertices=BOX_VERTICES, faces=BOX_FACES, pct=2.0, iterations=20)

    assert a.is_xz_symmetric is True
    assert b.is_xz_symmetric is False, "heel destroys the y <-> -y mirror"


def test_meshes_can_be_filtered_by_condition(populated):
    library, condition, mesh, _ = populated
    assert [m.id for m in library.meshes(condition.id)] == [mesh.id]
    assert library.meshes("other") == []


# --------------------------------------------------------------------------
# Results
# --------------------------------------------------------------------------


def test_result_metadata_round_trips(populated):
    library, condition, mesh, result = populated
    (stored,) = library.results()

    assert stored.id == result.id
    assert stored.mesh_id == mesh.id
    assert stored.condition_id == condition.id
    assert stored.water_depth == np.inf
    assert stored.g == 9.81
    assert stored.forward_speed == 0.0
    assert stored.solver_name == "Capytaine"
    assert stored.solver_version == "2.3.1"
    assert stored.lid_mode is None
    assert np.allclose(stored.omegas, [0.2, 0.5, 0.9])
    assert np.allclose(stored.wave_directions, [0.0, 90.0, 180.0])


def test_result_dataset_round_trips_including_complex_values(populated):
    """The netCDF complex trap: no complex type exists, so it is split on write."""
    library, _, _, result = populated
    original = make_dataset()
    stored = library.result_dataset(result.id)

    assert stored["excitation_force"].dtype == complex
    assert np.allclose(stored["excitation_force"].values, original["excitation_force"].values)
    assert np.allclose(stored["added_mass"].values, original["added_mass"].values)
    assert np.allclose(stored["radiation_damping"].values, original["radiation_damping"].values)
    assert list(stored["influenced_dof"].values) == list(original["influenced_dof"].values)
    assert stored.attrs["capytaine_version"] == "2.3.1"


def test_result_takes_its_condition_from_the_mesh(populated):
    """A result cannot claim a condition its mesh was not built at."""
    library, condition, _, result = populated
    assert library.results()[0].condition_id == condition.id


def test_result_records_lid_settings(library):
    condition = library.add_condition(trim=0.0, heel=0.0, z_origin=-4.0, application_point=[30.0, 0.0, -2.0])
    mesh = library.add_mesh(condition_id=condition.id, vertices=BOX_VERTICES, faces=BOX_FACES, pct=2.0, iterations=20)
    library.add_result(
        mesh_id=mesh.id,
        data=make_dataset(),
        water_depth=100.0,
        lid_mode="below_free_surface",
        lid_z=-0.1,
        lid_radius=1.5,
    )
    (stored,) = library.results()
    assert (stored.lid_mode, stored.lid_z, stored.lid_radius) == ("below_free_surface", -0.1, 1.5)


def test_result_dataset_is_not_loaded_with_the_metadata(populated):
    """Browsing a library must not cost the size of its result set."""
    library, _, _, _ = populated
    (stored,) = library.results()
    assert not hasattr(stored, "data")


def test_unknown_result_id_is_named_in_the_error(library):
    with pytest.raises(LibraryError, match="no result with id 'ghost'"):
        library.result_dataset("ghost")


# --------------------------------------------------------------------------
# Whole-library round trip
# --------------------------------------------------------------------------


def test_a_populated_library_round_trips_through_a_close_and_reopen(tmp_path):
    path = tmp_path / "x.pylot"
    with make_library(path) as lib:
        condition = lib.add_condition(
            trim=0.02, heel=-0.01, z_origin=-4.2, application_point=[30.0, 0.0, -2.1], label="ballast"
        )
        mesh = lib.add_mesh(
            condition_id=condition.id,
            vertices=BOX_VERTICES,
            faces=BOX_FACES,
            pct=1.5,
            iterations=40,
        )
        lib.add_result(mesh_id=mesh.id, data=make_dataset(), water_depth=50.0, forward_speed=2.0)

    with Library.open(path) as lib:
        (c,) = lib.conditions()
        (m,) = lib.meshes()
        (r,) = lib.results()

        assert c.label == "ballast"
        assert (c.trim, c.heel, c.z_origin) == pytest.approx((0.02, -0.01, -4.2))
        assert np.allclose(c.transform, transform(0.02, -0.01, -4.2))
        assert np.array_equal(m.faces, BOX_FACES)
        assert (m.pct, m.iterations) == (1.5, 40)
        assert (r.water_depth, r.forward_speed) == (50.0, 2.0)
        assert lib.result_dataset(r.id)["excitation_force"].dtype == complex


# --------------------------------------------------------------------------
# Coordinate dtypes the format cannot carry
# --------------------------------------------------------------------------


def test_categorical_coordinates_round_trip_as_strings(library):
    """capytaine hands back the dof coordinates as a pandas *category*.

    netCDF has no representation for one, and writing it fails deep inside
    numpy complaining about a CategoricalDtype. Every fixture in this file
    builds its coordinates as plain strings, so nothing here saw it -- it took
    an end-to-end test against a real solve to surface, which is the argument
    for having one.
    """
    import pandas as pd

    condition = library.add_condition(trim=0.0, heel=0.0, z_origin=-4.0, application_point=[30.0, 0.0, 2.0])
    mesh = library.add_mesh(condition_id=condition.id, vertices=BOX_VERTICES, faces=BOX_FACES, pct=2.0, iterations=20)

    dataset = make_dataset()
    dofs = list(dataset["influenced_dof"].values)
    dataset = dataset.assign_coords(influenced_dof=pd.Categorical(dofs), radiating_dof=pd.Categorical(dofs))
    assert str(dataset["influenced_dof"].dtype) == "category", "the premise of this test"

    result = library.add_result(mesh_id=mesh.id, data=dataset, water_depth=np.inf)

    stored = library.result_dataset(result.id)
    assert list(stored["influenced_dof"].values) == dofs
    assert list(stored["radiating_dof"].values) == dofs
    assert np.allclose(stored["added_mass"].values, dataset["added_mass"].values)


# --------------------------------------------------------------------------
# Editing the library's own fields
# --------------------------------------------------------------------------


def test_the_identity_fields_can_be_edited(library):
    library.set_info(vessel_name="Renamed", description="a note")
    info = library.info

    assert info.vessel_name == "Renamed"
    assert info.description == "a note"
    assert info.origin_description, "an unset field must be left alone, not blanked"


def test_editing_one_field_leaves_the_others(library):
    before = library.info
    library.set_info(description="only this")

    assert library.info.vessel_name == before.vessel_name
    assert library.info.origin_description == before.origin_description


def test_the_origin_description_cannot_be_blanked(library):
    """Required at creation for a reason that does not expire.

    It may be *corrected* -- the sentence is a human record and can be typed
    wrong -- but a library with none has lost the only statement of where
    (0, 0, 0) sits, and every condition in it is defined against that.
    """
    before = library.info.origin_description
    with pytest.raises(LibraryError, match="origin_description"):
        library.set_info(origin_description="   ")

    assert library.info.origin_description == before


def test_the_change_survives_reopening(library, tmp_path):
    library.set_info(vessel_name="Persisted")
    path = library.path
    library.close()

    with Library.open(path) as reopened:
        assert reopened.info.vessel_name == "Persisted"


# --------------------------------------------------------------------------
# When a result was solved
# --------------------------------------------------------------------------


def test_a_result_records_when_it_was_stored(populated):
    """Spec 09 section H: the date is one of the three things that tell two
    competing results apart, and resolving that is the main loop of building a
    library. Nothing derives it -- it has to be recorded.
    """
    from datetime import datetime

    _library, _condition, _mesh, result = populated
    assert result.created_at

    stamped = datetime.fromisoformat(result.created_at)
    assert stamped.tzinfo is not None, "a naive timestamp compares wrongly across machines"


def test_an_explicit_timestamp_is_kept(populated):
    """So a fixture can be reproducible."""
    library, _condition, mesh, _result = populated
    result = library.add_result(
        mesh_id=mesh.id,
        data=make_dataset(),
        water_depth=np.inf,
        result_id="r-stamp",
        created_at="2020-01-01T00:00:00+00:00",
    )

    assert result.created_at == "2020-01-01T00:00:00+00:00"
    assert library.result("r-stamp").created_at == "2020-01-01T00:00:00+00:00"


# --------------------------------------------------------------------------
# Renaming a condition
# --------------------------------------------------------------------------


def test_a_condition_can_be_renamed(populated):
    library, condition, _mesh, _result = populated
    renamed = library.set_condition_label(condition, "ballast arrival")

    assert renamed.label == "ballast arrival"
    assert library.condition(condition.id).label == "ballast arrival"


def test_renaming_changes_nothing_a_result_depends_on(populated):
    """The reason a label is exempt from a condition's immutability.

    z_origin, heel and trim are what every mesh and result below were computed
    against; a label is human display only and nothing parses it (ADR-4), so
    changing it cannot invalidate anything.
    """
    library, condition, mesh, result = populated
    library.set_condition_label(condition, "renamed")
    after = library.condition(condition.id)

    assert (after.z_origin, after.heel, after.trim) == (
        condition.z_origin,
        condition.heel,
        condition.trim,
    )
    assert np.array_equal(after.transform, condition.transform)
    assert np.array_equal(after.application_point, condition.application_point)
    assert np.array_equal(after.probes, condition.probes)
    assert library.mesh(mesh.id).condition_id == condition.id
    assert np.array_equal(library.result(result.id).omegas, result.omegas)


def test_renaming_an_unknown_condition_is_refused(library):
    with pytest.raises(LibraryError, match="no condition"):
        library.set_condition_label("nope", "x")


# --------------------------------------------------------------------------
# Renaming a result, and recording that one was cut short
# --------------------------------------------------------------------------


def test_a_result_can_be_renamed(populated):
    library, _condition, _mesh, result = populated
    renamed = library.set_result_label(result, "fine grid, no lid")

    assert renamed.label == "fine grid, no lid"
    assert library.result(result.id).label == "fine grid, no lid"


def test_renaming_a_result_changes_nothing_it_records(populated):
    """The label is display only and nothing parses it (ADR-4), which is the
    whole reason it is the one mutable field on a record of a computation.
    """
    library, _condition, _mesh, result = populated
    library.set_result_label(result, "renamed")
    after = library.result(result.id)

    assert np.array_equal(after.omegas, result.omegas)
    assert np.array_equal(after.wave_directions, result.wave_directions)
    assert (after.mesh_id, after.condition_id) == (result.mesh_id, result.condition_id)
    assert (after.water_depth, after.g, after.forward_speed) == (
        result.water_depth,
        result.g,
        result.forward_speed,
    )
    assert after.created_at == result.created_at


def test_renaming_an_unknown_result_is_refused(library):
    with pytest.raises(LibraryError, match="no result"):
        library.set_result_label("nope", "x")


def test_truncation_is_recorded_and_defaults_to_false(populated):
    """Nothing can derive it: what was *asked for* is stored nowhere else."""
    library, _condition, mesh, result = populated
    assert result.truncated is False

    cut_short = library.add_result(
        mesh_id=mesh.id,
        data=make_dataset(),
        water_depth=np.inf,
        result_id="short",
        truncated=True,
    )

    assert cut_short.truncated is True
    assert library.result("short").truncated is True


def test_truncation_survives_a_rename(populated):
    """The two used to share the label, which is why this is worth pinning."""
    library, _condition, mesh, _result = populated
    library.add_result(
        mesh_id=mesh.id, data=make_dataset(), water_depth=np.inf, result_id="short", truncated=True
    )
    library.set_result_label("short", "the one I stopped")

    after = library.result("short")
    assert after.truncated is True
    assert after.label == "the one I stopped"


# --------------------------------------------------------------------------
# Refusing an older library, for the right reason
# --------------------------------------------------------------------------


def test_an_older_library_is_refused_and_told_what_it_lacks(library, tmp_path):
    """The message names what *this* file is missing.

    It used to recite version 1's density change whatever version the file
    actually was, which sent a reader of a v3 file looking for a density
    problem they did not have.
    """
    import sqlite3

    path = library.path
    library.close()

    connection = sqlite3.connect(path)
    connection.execute("PRAGMA user_version = 3")
    connection.commit()
    connection.close()

    with pytest.raises(LibraryError) as caught:
        Library.open(path)

    message = str(caught.value)
    assert "schema version 3" in message
    assert "cut short" in message, "v4's change is what a v3 file is missing"
    assert "density" not in message, "v2's change is not what a v3 file is missing"


def test_a_much_older_library_is_told_about_every_change_since(library):
    import sqlite3

    path = library.path
    library.close()

    connection = sqlite3.connect(path)
    connection.execute("PRAGMA user_version = 1")
    connection.commit()
    connection.close()

    with pytest.raises(LibraryError) as caught:
        Library.open(path)

    message = str(caught.value)
    assert "density" in message, "v1 really is the density one"
    assert "cut short" in message, "and everything since"


# --------------------------------------------------------------------------
# Combining results, only where nothing is lost
# --------------------------------------------------------------------------


def combinable_pair(library):
    """Two results on one mesh differing only in which frequencies they cover."""
    condition = library.add_condition(
        trim=0.0, heel=0.0, z_origin=-4.0, application_point=[30.0, 0.0, 2.0], condition_id="c"
    )
    mesh = library.add_mesh(
        condition_id=condition.id, vertices=BOX_VERTICES, faces=BOX_FACES, pct=2.0, iterations=20, mesh_id="m"
    )
    low = library.add_result(mesh_id=mesh.id, data=make_dataset(), water_depth=np.inf, result_id="low")
    high = library.add_result(
        mesh_id=mesh.id,
        data=make_dataset().assign_coords(omega=[1.4, 1.7, 2.1]),
        water_depth=np.inf,
        result_id="high",
    )
    return low, high


def test_matching_results_combine_into_their_union(library):
    low, high = combinable_pair(library)
    combined = library.combine_results([low, high], primary=low)

    assert sorted(combined.omegas) == pytest.approx([0.2, 0.5, 0.9, 1.4, 1.7, 2.1])
    assert [r.id for r in library.results()] == [combined.id], "the originals are gone"
    assert combined.mesh_id == low.mesh_id


def test_combining_is_refused_when_a_property_differs(library):
    low, _high = combinable_pair(library)
    lidded = library.add_result(
        mesh_id="m",
        data=make_dataset().assign_coords(omega=[1.4, 1.7, 2.1]),
        water_depth=np.inf,
        lid_mode="free_surface",
        lid_z=0.0,
        result_id="lidded",
    )

    with pytest.raises(LibraryError, match="lid mode"):
        library.combine_results([low, lidded], primary=low)

    assert len(library.results()) == 3, "a refusal changes nothing"


def test_combination_differences_names_every_mismatch(library):
    low, _high = combinable_pair(library)
    odd = library.add_result(
        mesh_id="m",
        data=make_dataset().assign_coords(omega=[1.4, 1.7, 2.1]),
        water_depth=50.0,
        g=9.7,
        result_id="odd",
    )
    reasons = " ".join(combination_differences([low, odd]))

    assert "water depth" in reasons
    assert "gravity" in reasons
    assert combination_differences([low, library.result(low.id)]) == [], "identical is combinable"


def test_combining_refuses_a_primary_from_outside_the_set(library):
    low, high = combinable_pair(library)
    other_mesh = library.add_mesh(
        condition_id="c", vertices=BOX_VERTICES, faces=BOX_FACES, pct=8.0, iterations=20, mesh_id="m2"
    )
    stranger = library.add_result(
        mesh_id=other_mesh.id, data=make_dataset(), water_depth=np.inf, result_id="stranger"
    )

    with pytest.raises(LibraryError, match="not one of the results"):
        library.combine_results([low, high], primary=stranger)


def test_the_primary_supplies_a_shared_frequency(library):
    """Same settings, so the values should agree — but they are separate runs,
    which makes this a choice rather than a formality.
    """
    low, _high = combinable_pair(library)
    overlapping = make_dataset()
    overlapping["added_mass"] = overlapping["added_mass"] * 2.0
    other = library.add_result(
        mesh_id="m", data=overlapping, water_depth=np.inf, result_id="doubled"
    )

    from_low = library.combine_results([low, other], primary=low)
    kept = library.result_dataset(from_low.id).sel(omega=0.5)["added_mass"].values
    original = make_dataset().sel(omega=0.5)["added_mass"].values

    assert np.allclose(kept, original), "the primary won, not the doubled one"


def test_the_box_fixture_is_wound_outward():
    """Nothing in this package solves, so a normal here is just a number --
    which is exactly how this fixture spent its life wound inside out. It is
    imported next door by tests that *do* solve, and an inverted hull comes
    back with negative added mass. Checked here because here is where the
    numbers are written.
    """
    a = BOX_VERTICES[BOX_FACES[:, 0]]
    b = BOX_VERTICES[BOX_FACES[:, 1]]
    c = BOX_VERTICES[BOX_FACES[:, 2]]
    signed = float(np.sum(np.einsum("ij,ij->i", (a + b + c) / 3, np.cross(b - a, c - a))) / 6)

    assert signed == pytest.approx(60 * 20 * 10), "60 x 20 x 10, outward"

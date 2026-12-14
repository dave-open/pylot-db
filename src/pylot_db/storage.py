"""A library is one SQLite file.

Scalar fields are real typed columns; geometry and result datasets are blobs
(:mod:`pylot_db.blobs`). The choice is about **integrity**: the previous
implementation's storage failures were orphaned results, broken mesh-to-result
linkage and silently missing references, and engine-enforced foreign keys make
several of those unrepresentable rather than merely tested against.

The cost is real and worth stating: a broken library cannot be diagnosed in a
text editor, which makes :func:`pylot_db.validation.validate` the only
diagnostic there is.

Read *and* write both live here. Spec 07 section 4 assigns the write path to
the BEM package; splitting a format's reader from its writer across two
packages is the drift ADR-4 blames for the previous failure, and keeping them
together costs this package nothing -- ``sqlite3`` is in the standard library.
The split that matters, capytaine and pymeshup, is untouched.

**Why this module imports the three above it.** ``assembly``, ``matching`` and
``validation`` are conceptually layered on top of a library, and they are
imported here so :class:`Library` can carry navigation methods that return
their types. That inverts the natural direction, and the alternative was tried:
name the types under ``TYPE_CHECKING`` and import inside each method body. It
does not work. Under PEP 649 an annotation is evaluated on demand in module
globals, so a name that exists only for type checkers makes
``inspect.signature()`` raise ``NameError`` -- on ``Library``, which is the one
object every tool and every user introspects.

Something has to give in a two-way dependency. The three modules name
``Library`` under ``TYPE_CHECKING`` instead, which is why this is not a cycle,
and it costs them an unresolvable annotation on a parameter already called
``library``.

See the pylot specification, ``02_domain_model_and_storage.md`` section 5 and
``11_api.md`` section 3.
"""

import sqlite3
import threading
import uuid
from collections import deque
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path, PurePath
from typing import Any, Self
from urllib.parse import quote

import numpy as np
import xarray as xr
from mafredo.hyddb1 import Hyddb1

from pylot_db import frames

# assembly, matching and validation are imported for real, not under
# TYPE_CHECKING. See the module docstring -- it is a deliberate inversion.
from pylot_db.assembly import AssemblyKey, DatabaseView, assemble, databases
from pylot_db.blobs import array_from_bytes, array_to_bytes, dataset_from_bytes, dataset_to_bytes
from pylot_db.entities import (
    BaseShape,
    CalculationMesh,
    FloatArray,
    FloatingCondition,
    LibraryInfo,
    LidMode,
    Result,
)
from pylot_db.matching import Candidate, Ranking, Selection, deliver, select
from pylot_db.probes import default_probe_xy, probes_for_condition
from pylot_db.validation import Finding, validate

__all__ = [
    "SCHEMA_VERSION",
    "DeletionPlan",
    "Library",
    "LibraryError",
    "combination_differences",
]

# Bumped whenever the schema changes. Carried in PRAGMA user_version from the
# first commit, before there is anything to migrate -- adding versioning to a
# format that already has files in the wild is the expensive way to do it.
SCHEMA_VERSION = 4

# The oldest schema this build can still open. Version 1 stored a density per
# result and grouped databases by it; version 2 stores results per unit density
# and scales on delivery, so a v1 file has a column this code does not know
# about and is missing nothing it can infer. Version 3 adds ``result.created_at``,
# which nothing can infer either -- a v2 file simply does not record when its
# results were solved. Refused with a reason rather than failing later on a
# missing column. Version 4 adds ``result.truncated``, which frees ``label``
# to be the human name of a result -- a v3 file cannot say which of its
# results were cut short, and guessing from a label would be parsing one.
MINIMUM_SCHEMA_VERSION = 4

_SCHEMA = """
CREATE TABLE library (
    id                 INTEGER PRIMARY KEY CHECK (id = 1),
    vessel_name        TEXT NOT NULL,
    description        TEXT NOT NULL,
    origin_description TEXT NOT NULL,
    probe_xy           BLOB NOT NULL
);

CREATE TABLE base_shape (
    id              INTEGER PRIMARY KEY CHECK (id = 1),
    vertices        BLOB NOT NULL,
    faces           BLOB NOT NULL,
    is_xz_symmetric INTEGER NOT NULL
);

CREATE TABLE condition (
    id                TEXT PRIMARY KEY,
    transform         BLOB NOT NULL,
    trim              REAL NOT NULL,
    heel              REAL NOT NULL,
    z_origin          REAL NOT NULL,
    application_point BLOB NOT NULL,
    probes            BLOB NOT NULL,
    label             TEXT NOT NULL DEFAULT ''
);

CREATE TABLE mesh (
    id              TEXT PRIMARY KEY,
    condition_id    TEXT NOT NULL REFERENCES condition(id),
    vertices        BLOB NOT NULL,
    faces           BLOB NOT NULL,
    is_xz_symmetric INTEGER NOT NULL,
    pct             REAL NOT NULL,
    iterations      INTEGER NOT NULL
);

CREATE TABLE result (
    id              TEXT PRIMARY KEY,
    condition_id    TEXT NOT NULL REFERENCES condition(id),
    mesh_id         TEXT NOT NULL REFERENCES mesh(id),
    water_depth     REAL NOT NULL,
    g               REAL NOT NULL,
    forward_speed   REAL NOT NULL,
    omegas          BLOB NOT NULL,
    wave_directions BLOB NOT NULL,
    has_radiation   INTEGER NOT NULL,
    has_diffraction INTEGER NOT NULL,
    truncated       INTEGER NOT NULL DEFAULT 0,
    lid_mode        TEXT,
    lid_z           REAL,
    lid_radius      REAL,
    solver_name     TEXT NOT NULL DEFAULT '',
    solver_version  TEXT NOT NULL DEFAULT '',
    label           TEXT NOT NULL DEFAULT '',
    created_at      TEXT NOT NULL DEFAULT '',
    data            BLOB NOT NULL
);

CREATE INDEX mesh_by_condition ON mesh(condition_id);
CREATE INDEX result_by_mesh ON result(mesh_id);
CREATE INDEX result_by_assembly_key
    ON result(condition_id, forward_speed, water_depth);
"""


# What each version changed, so a refusal can name what *this* file lacks
# rather than reciting the oldest story in the list. The message used to
# explain version 1's density change whatever version the file actually was,
# which sent a reader looking for a density problem they did not have.
_SCHEMA_CHANGES = {
    2: (
        "v2 stopped recording a density per result and stopped grouping databases by one; "
        "results are stored per unit density and scaled on delivery, so a v1 file has a "
        "column this code does not know and cannot be migrated"
    ),
    3: "v3 added the date a result was solved, which nothing can infer",
    4: "v4 added whether a run was cut short, which nothing can infer",
}


class LibraryError(Exception):
    """The library refused an operation, or is not a library at all."""


class _SharedReader:
    """A read-only connection that any thread may use, one query at a time.

    SQLite allows the connection to cross threads (see :func:`_connect_read_only`),
    but not to be used by two threads *at the same time* -- a multi-thread build
    forbids it outright, and even a serialized one goes wrong in the sqlite3
    module: the threads' statements share the connection's cache and one thread's
    query can step another's, which shows up as rows going missing rather than
    as an error. So each query runs under a lock and its rows are fetched
    before the lock is released. A reader holds no cursor open between calls,
    which is what lets this stay this small.
    """

    def __init__(self, connection: sqlite3.Connection) -> None:
        self._connection = connection
        self._lock = threading.Lock()

    def execute(self, sql: str, parameters: Sequence[object] = ()) -> "_Rows":
        with self._lock:
            return _Rows(self._connection.execute(sql, parameters).fetchall())

    def close(self) -> None:
        with self._lock:
            self._connection.close()


class _Rows:
    """Rows already fetched, answering the cursor calls the library makes.

    Like a cursor, each row is handed out once and then let go: ``meshes()``
    decodes a geometry BLOB per row, and a buffer that kept the rows would hold
    all raw geometry next to all decoded geometry until the last row was read.
    """

    def __init__(self, rows: list[Any]) -> None:
        self._rows = deque(rows)

    def __len__(self) -> int:
        return len(self._rows)

    def __iter__(self) -> Iterator[Any]:
        while self._rows:
            yield self._rows.popleft()

    def fetchone(self) -> Any:
        return self._rows.popleft() if self._rows else None

    def fetchall(self) -> list[Any]:
        rows = list(self._rows)
        self._rows.clear()
        return rows


# Everything a Result records about *how* it was computed. Two results that
# agree on all of it differ only in which frequencies they cover, which is
# the one thing combining them changes -- so the combined result loses
# nothing. Disagree on any of it and folding them together would silently
# record one solve's frequencies under another solve's settings.
_COMBINABLE_FIELDS = (
    ("mesh_id", "the mesh solved"),
    ("water_depth", "water depth"),
    ("g", "gravity"),
    ("forward_speed", "forward speed"),
    ("lid_mode", "lid mode"),
    ("lid_z", "lid position"),
    ("lid_radius", "lid resolution"),
    ("has_radiation", "radiation coverage"),
    ("has_diffraction", "diffraction coverage"),
)


def combination_differences(results: Sequence[Result]) -> list[str]:
    """What stops these results being folded into one, as sentences.

    Empty when they can be combined losslessly: same mesh, same physical
    settings, same lid, same wave directions, same quantities. Then the only
    thing that differs is the frequency grid, and a single result covering
    the union records exactly what the originals did.

    One rule in one place, deliberately. The interface calls this to explain
    the refusal and :meth:`Library.combine_results` calls it to *make* the
    refusal, so a dialog cannot offer something storage would reject, nor
    talk anything past it.

    Args:
        results: Two or more results.

    Returns:
        A reason per property that differs; empty if none do.
    """
    if len(results) < 2:
        return ["there is only one result; combining needs at least two"]

    first, differences = results[0], []
    for name, described in _COMBINABLE_FIELDS:
        values = {getattr(r, name) for r in results}
        if len(values) > 1:
            differences.append(f"they disagree about {described} ({sorted(map(str, values))})")

    # Directions are an array, so they need comparing rather than hashing.
    # A combined result carries one direction grid; folding together two
    # that were solved over different headings would invent coverage.
    for other in results[1:]:
        if other.wave_directions.shape != first.wave_directions.shape or not np.allclose(
            other.wave_directions, first.wave_directions
        ):
            differences.append("they were solved over different wave directions")
            break

    return differences


def _new_id() -> str:
    return uuid.uuid4().hex


def _id_of(entity: object) -> str:
    """Accept an entity or its id, interchangeably.

    Ids are how the CLI and the application name things; objects are how a
    script holds them. Requiring ``.id`` at every call site is noise, and
    ``library.mesh(mesh)`` reading correctly is worth one line here.
    """
    return entity if isinstance(entity, str) else entity.id


@dataclass(frozen=True, slots=True)
class DeletionPlan:
    """What a deletion would do, before it does it.

    Deletion is irreversible and the data was expensive -- a solve runs for
    minutes. Resolving one problem by silently creating another is worse than
    the problem, so the blast radius is shown first.

    Attributes:
        results_removed: Results that would disappear entirely.
        frequencies_removed: ``{result_id: (omega, ...)}`` for results that
            would survive with a shorter grid.
        meshes_removed: Meshes that would disappear.
        conditions_removed: Conditions that would disappear.
    """

    results_removed: tuple[str, ...] = ()
    frequencies_removed: dict[str, tuple[float, ...]] = field(default_factory=dict)
    meshes_removed: tuple[str, ...] = ()
    conditions_removed: tuple[str, ...] = ()

    @property
    def is_empty(self) -> bool:
        return not (self.results_removed or self.frequencies_removed or self.meshes_removed or self.conditions_removed)


class Library:
    """An open hydrodynamic library.

    Use as a context manager, or call :meth:`close`.

    Every mutating method is **one transaction**: it happens completely or not
    at all. That is the property a directory of files could not offer.

    A library opened with ``read_only=True`` refuses every mutating method and
    touches nothing on disk -- see :meth:`open`.
    """

    def __init__(self, connection: sqlite3.Connection, path: Path, *, read_only: bool = False) -> None:
        # A reader is shared between threads; a writer stays with the thread that opened it.
        self._connection = _SharedReader(connection) if read_only else connection
        self._path = path
        self._read_only = read_only

    # -- lifecycle ---------------------------------------------------------

    @classmethod
    def create(
        cls,
        path: str | Path,
        *,
        vessel_name: str,
        origin_description: str,
        vertices: FloatArray,
        faces: np.ndarray,
        is_xz_symmetric: bool,
        description: str = "",
        probe_xy: FloatArray | None = None,
    ) -> Self:
        """Create a new library with its one base shape.

        Args:
            path: File to create. Must not already exist.
            vessel_name: Name of the vessel.
            origin_description: Where ``(0, 0, 0)`` sits on the vessel.
                Required -- see :class:`~pylot_db.entities.LibraryInfo`.
            vertices: ``(N, 3)`` vessel-local base shape coordinates.
            faces: ``(M, 3)`` triangle indices.
            is_xz_symmetric: Whether the geometry is symmetric about its XZ plane.
            description: Free text.
            probe_xy: ``(P, 2)`` surface probes. Defaults to the bounding-box
                corners.

        Returns:
            The open library.

        Raises:
            LibraryError: If ``path`` exists, or ``origin_description`` is blank.
        """
        path = Path(path)
        if path.exists():
            raise LibraryError(f"{path} already exists; refusing to overwrite a library")
        if not origin_description.strip():
            raise LibraryError(
                "origin_description is required: it is the only record of where the "
                "vessel reference origin sits, and every condition is meaningless without it"
            )

        vertices = np.asarray(vertices, dtype=float)
        faces = np.asarray(faces, dtype=np.int64)
        if probe_xy is None:
            probe_xy = default_probe_xy(vertices)
        probe_xy = np.asarray(probe_xy, dtype=float).reshape(-1, 2)

        connection = _connect(path)
        try:
            with connection:
                connection.executescript(_SCHEMA)
                connection.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
                connection.execute(
                    "INSERT INTO library (id, vessel_name, description, origin_description,"
                    " probe_xy) VALUES (1, ?, ?, ?, ?)",
                    (vessel_name, description, origin_description, array_to_bytes(probe_xy)),
                )
                connection.execute(
                    "INSERT INTO base_shape (id, vertices, faces, is_xz_symmetric) VALUES (1, ?, ?, ?)",
                    (array_to_bytes(vertices), array_to_bytes(faces), int(is_xz_symmetric)),
                )
        except Exception:
            connection.close()
            path.unlink(missing_ok=True)
            raise
        return cls(connection, path)

    @classmethod
    def open(cls, path: str | Path, *, read_only: bool = False) -> Self:
        """Open an existing library.

        Args:
            path: The library file.
            read_only: Open for reading only. Pass this from any consumer that
                never writes -- see the note below on what it buys.

        Returns:
            The open library.

        Raises:
            LibraryError: If the file is missing, is not a library, or was
                written by a newer schema version.

        Note:
            ``read_only`` is not merely a guard against a stray write. A normal
            open puts the file in WAL mode, which **writes**: it creates a
            ``-wal`` and a ``-shm`` next to the library, needs the directory to
            be writable, and takes locks the whole time it is open. A reader
            that only wants to look at a vessel then cannot open a library on a
            read-only share, and leaves two files behind wherever it can. A
            read-only open makes none of that happen.
        """
        path = Path(path)
        if not path.exists():
            raise LibraryError(f"{path} does not exist")

        # _connect issues pragmas, which is itself where a file that is not a
        # database first fails -- so it belongs inside the guard, not before it.
        try:
            connection = _connect(path, read_only=read_only)
        except sqlite3.DatabaseError as exc:
            raise LibraryError(f"{path} is not a readable pylot library: {exc}") from exc

        try:
            _check_openable(connection, path)
        except Exception:
            connection.close()
            raise
        return cls(connection, path, read_only=read_only)

    def close(self) -> None:
        self._connection.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    @property
    def path(self) -> Path:
        return self._path

    @property
    def read_only(self) -> bool:
        """Whether this library was opened for reading only."""
        return self._read_only

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        """One user-visible operation, atomically.

        Every mutating method goes through here, so this is also the one place
        a read-only library has to refuse -- as a :class:`LibraryError` naming
        what happened, rather than the ``OperationalError`` about a readonly
        database that sqlite would raise several frames deeper.
        """
        if self._read_only:
            raise LibraryError(f"{self._path} was opened read-only, so it can not be changed")
        connection = self._connection
        assert isinstance(connection, sqlite3.Connection)  # only a reader gets a _SharedReader
        with connection:
            yield connection

    # -- library level -----------------------------------------------------

    @property
    def info(self) -> LibraryInfo:
        row = self._connection.execute(
            "SELECT vessel_name, description, origin_description FROM library WHERE id = 1"
        ).fetchone()
        return LibraryInfo(*row)

    def set_info(
        self,
        *,
        vessel_name: str | None = None,
        description: str | None = None,
        origin_description: str | None = None,
    ) -> LibraryInfo:
        """Edit the library's descriptive fields.

        All three are free text that nothing parses, so unlike the base shape
        they are editable for the life of the library -- ``origin_description``
        included. That may look inconsistent with it being "the one thing that
        cannot be recovered later": the point is that the *frame* is fixed by
        every stored condition and cannot be changed, while the **sentence
        describing it** is a human record that may well have been typed wrong.
        Refusing to correct it would leave a library permanently mis-labelled.

        Args:
            vessel_name: New name, or ``None`` to leave it.
            description: New free text, or ``None``.
            origin_description: New origin description, or ``None``.

        Returns:
            The fields as they now stand.

        Raises:
            LibraryError: If ``origin_description`` is set to blank. It is
                required at creation for the same reason it is required here.
        """
        current = self.info
        wanted = LibraryInfo(
            vessel_name=current.vessel_name if vessel_name is None else vessel_name,
            description=current.description if description is None else description,
            origin_description=(
                current.origin_description if origin_description is None else origin_description
            ),
        )
        if not wanted.origin_description.strip():
            raise LibraryError(
                "origin_description cannot be blank: it is the only record of where (0, 0, 0) "
                "sits on the vessel, and every condition in the library is defined against it"
            )

        with self._transaction() as connection:
            connection.execute(
                "UPDATE library SET vessel_name = ?, description = ?, origin_description = ? WHERE id = 1",
                (wanted.vessel_name, wanted.description, wanted.origin_description),
            )
        return wanted

    @property
    def probe_xy(self) -> FloatArray:
        (raw,) = self._connection.execute("SELECT probe_xy FROM library WHERE id = 1").fetchone()
        return array_from_bytes(raw)

    @property
    def base_shape(self) -> BaseShape:
        vertices, faces, symmetric = self._connection.execute(
            "SELECT vertices, faces, is_xz_symmetric FROM base_shape WHERE id = 1"
        ).fetchone()
        return BaseShape(
            vertices=array_from_bytes(vertices),
            faces=array_from_bytes(faces),
            is_xz_symmetric=bool(symmetric),
            probe_xy=self.probe_xy,
        )

    def set_probe_xy(self, probe_xy: FloatArray) -> None:
        """Replace the surface probes, recomputing every condition's probes.

        A library holding probes derived from two different ``probe_xy`` sets
        would rank conditions against inconsistent references, and could not be
        repaired afterwards -- the original positions are gone. So the update
        and the recomputation are **one transaction**.

        Args:
            probe_xy: ``(P, 2)`` replacement probe positions.
        """
        probe_xy = np.asarray(probe_xy, dtype=float).reshape(-1, 2)
        with self._transaction() as connection:
            connection.execute("UPDATE library SET probe_xy = ? WHERE id = 1", (array_to_bytes(probe_xy),))
            for condition_id, raw in connection.execute("SELECT id, transform FROM condition").fetchall():
                probes = probes_for_condition(array_from_bytes(raw), probe_xy)
                connection.execute(
                    "UPDATE condition SET probes = ? WHERE id = ?",
                    (array_to_bytes(probes), condition_id),
                )

    def add_probe(self, x: float, y: float) -> int:
        """Append one surface probe.

        Args:
            x: Vessel-local x [m].
            y: Vessel-local y [m].

        Returns:
            The index of the new probe. Probes are identified by position in
            ``probe_xy``, which is what :attr:`Candidate.worst_probe
            <pylot_db.matching.Candidate.worst_probe>` reports.
        """
        probe_xy = np.vstack([self.probe_xy, [[float(x), float(y)]]])
        self.set_probe_xy(probe_xy)
        return len(probe_xy) - 1

    def remove_probe(self, index: int) -> None:
        """Remove one surface probe.

        Note that this **renumbers** every probe after it -- the index is a
        position, not an identity.

        Args:
            index: Which probe to remove.

        Raises:
            LibraryError: If the index is out of range, or it is the last probe
                left. A library with no probes ranks every condition equally
                well, which is worse than refusing.
        """
        probe_xy = self.probe_xy
        if not -len(probe_xy) <= index < len(probe_xy):
            raise LibraryError(f"no probe at index {index}; the library has {len(probe_xy)}")
        if len(probe_xy) == 1:
            raise LibraryError(
                "refusing to remove the last probe: matching scores conditions by probe "
                "error, so a library with none would rank every condition identically"
            )
        self.set_probe_xy(np.delete(probe_xy, index, axis=0))

    # -- conditions --------------------------------------------------------

    def add_condition(
        self,
        *,
        trim: float,
        heel: float,
        z_origin: float,
        application_point: FloatArray,
        label: str = "",
        condition_id: str | None = None,
    ) -> FloatingCondition:
        """Add a floating condition.

        ``transform``, ``probes`` and the decomposed scalars are derived here
        rather than accepted, so they cannot disagree with each other.

        Args:
            trim: Trim slope.
            heel: Heel slope.
            z_origin: z of the vessel origin in diffraction space [m].
            application_point: ``(3,)`` vessel-local. Derived from the
                submerged bounds by the mesh pipeline (spec 01 section 5.4.2).
            label: Human display only.
            condition_id: Explicit id, for tests and reproducible fixtures.

        Returns:
            The stored condition.

        Raises:
            ValueError: If the slopes are outside the valid domain.
        """
        transform = frames.transform(trim=trim, heel=heel, z_origin=z_origin)
        probes = probes_for_condition(transform, self.probe_xy)
        application_point = np.asarray(application_point, dtype=float).reshape(3)
        condition = FloatingCondition(
            id=condition_id or _new_id(),
            transform=transform,
            trim=float(trim),
            heel=float(heel),
            z_origin=float(z_origin),
            application_point=application_point,
            probes=probes,
            label=label,
        )
        with self._transaction() as connection:
            connection.execute(
                "INSERT INTO condition (id, transform, trim, heel, z_origin,"
                " application_point, probes, label) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    condition.id,
                    array_to_bytes(transform),
                    condition.trim,
                    condition.heel,
                    condition.z_origin,
                    array_to_bytes(application_point),
                    array_to_bytes(probes),
                    label,
                ),
            )
        return condition

    def set_condition_label(self, condition: FloatingCondition | str, label: str) -> FloatingCondition:
        """Rename a condition. **The only part of one that can be changed.**

        A floating condition is otherwise immutable, and for a reason that does
        not admit exceptions: every mesh and every result below it was computed
        *against* it, so editing ``z_origin``, heel or trim would not adjust
        that work -- it would invalidate it, silently, with the results still
        sitting there looking valid. To float the vessel differently, make
        another condition.

        A label is the one field that is exempt, and exempt by design rather
        than by oversight: it is human display only and **no behaviour may
        parse it** (ADR-4), so nothing downstream can be invalidated by it
        changing. Refusing to correct a typo would be strictness with no
        invariant behind it.

        Args:
            condition: The condition, or its id.
            label: The new label. May be empty.

        Returns:
            The condition as it now stands.

        Raises:
            LibraryError: If the condition is unknown.
        """
        current = self.condition(condition)
        with self._transaction() as connection:
            connection.execute("UPDATE condition SET label = ? WHERE id = ?", (label, current.id))
        return self.condition(current.id)

    def conditions(self) -> list[FloatingCondition]:
        return [
            self._condition_from_row(row)
            for row in self._connection.execute(
                "SELECT id, transform, trim, heel, z_origin, application_point, probes,"
                " label FROM condition ORDER BY id"
            )
        ]

    def condition(self, condition: FloatingCondition | str) -> FloatingCondition:
        """Fetch one condition. Accepts the entity or its id."""
        condition_id = _id_of(condition)
        row = self._connection.execute(
            "SELECT id, transform, trim, heel, z_origin, application_point, probes, label FROM condition WHERE id = ?",
            (condition_id,),
        ).fetchone()
        if row is None:
            raise LibraryError(f"no condition with id {condition_id!r}")
        return self._condition_from_row(row)

    @staticmethod
    def _condition_from_row(row: Sequence) -> FloatingCondition:
        return FloatingCondition(
            id=row[0],
            transform=array_from_bytes(row[1]),
            trim=row[2],
            heel=row[3],
            z_origin=row[4],
            application_point=array_from_bytes(row[5]),
            probes=array_from_bytes(row[6]),
            label=row[7],
        )

    # -- meshes ------------------------------------------------------------

    def add_mesh(
        self,
        *,
        condition_id: str,
        vertices: FloatArray,
        faces: np.ndarray,
        pct: float,
        iterations: int,
        mesh_id: str | None = None,
    ) -> CalculationMesh:
        """Add a calculation mesh.

        ``is_xz_symmetric`` is **derived** from the base shape and the
        condition's heel, never accepted as an argument: the previous
        implementation exposed the half-cut and the solver symmetry flag as two
        independent settings, so a half-vessel solve at a heeled condition was
        silently wrong.

        Args:
            condition_id: The condition the mesh was built at.
            vertices: ``(N, 3)`` diffraction-space coordinates.
            faces: ``(M, 3)`` triangle indices.
            pct: Regrid target percentage.
            iterations: Remeshing iterations.
            mesh_id: Explicit id, for tests and reproducible fixtures.

        Returns:
            The stored mesh.
        """
        condition = self.condition(condition_id)
        symmetric = frames.is_xz_symmetric(self.base_shape.is_xz_symmetric, condition.heel)

        mesh = CalculationMesh(
            id=mesh_id or _new_id(),
            condition_id=condition_id,
            vertices=np.asarray(vertices, dtype=float),
            faces=np.asarray(faces, dtype=np.int64),
            is_xz_symmetric=symmetric,
            pct=float(pct),
            iterations=int(iterations),
        )
        with self._transaction() as connection:
            connection.execute(
                "INSERT INTO mesh (id, condition_id, vertices, faces, is_xz_symmetric,"
                " pct, iterations) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    mesh.id,
                    condition_id,
                    array_to_bytes(mesh.vertices),
                    array_to_bytes(mesh.faces),
                    int(symmetric),
                    mesh.pct,
                    mesh.iterations,
                ),
            )
        return mesh

    # Interpolated into the two queries below, never built from an argument.
    # It is shared rather than written out twice because the column order and
    # the field order in _mesh_from_row have to agree, and two copies that
    # drift apart would misassign fields rather than fail. Hence the noqa: the
    # value is this constant and nothing else can reach it.
    _MESH_COLUMNS = "id, condition_id, vertices, faces, is_xz_symmetric, pct, iterations"

    def meshes(self, condition_id: str | None = None) -> list[CalculationMesh]:
        sql = f"SELECT {self._MESH_COLUMNS} FROM mesh"  # noqa: S608
        params: tuple = ()
        if condition_id is not None:
            sql += " WHERE condition_id = ?"
            params = (condition_id,)
        return [self._mesh_from_row(row) for row in self._connection.execute(sql + " ORDER BY id", params)]

    def mesh(self, mesh: CalculationMesh | str) -> CalculationMesh:
        """Fetch one mesh. Accepts the entity or its id.

        Distinct from :meth:`meshes` on cost, not convenience: a mesh carries
        its geometry, so scanning the list to find one loads every mesh in the
        library to return a single one.

        Raises:
            LibraryError: If the mesh does not exist.
        """
        mesh_id = _id_of(mesh)
        row = self._connection.execute(
            f"SELECT {self._MESH_COLUMNS} FROM mesh WHERE id = ?",  # noqa: S608
            (mesh_id,),
        ).fetchone()
        if row is None:
            raise LibraryError(f"no mesh with id {mesh_id!r}")
        return self._mesh_from_row(row)

    @staticmethod
    def _mesh_from_row(row: Sequence) -> CalculationMesh:
        return CalculationMesh(
            id=row[0],
            condition_id=row[1],
            vertices=array_from_bytes(row[2]),
            faces=array_from_bytes(row[3]),
            is_xz_symmetric=bool(row[4]),
            pct=row[5],
            iterations=row[6],
        )

    # -- results -----------------------------------------------------------

    def add_result(
        self,
        *,
        mesh_id: str,
        data: xr.Dataset,
        water_depth: float,
        g: float = 9.81,
        forward_speed: float = 0.0,
        lid_mode: LidMode | None = None,
        lid_z: float | None = None,
        lid_radius: float | None = None,
        solver_name: str = "",
        solver_version: str = "",
        label: str = "",
        result_id: str | None = None,
        created_at: str | None = None,
        truncated: bool = False,
    ) -> Result:
        """Add a solver result.

        ``condition_id`` is taken from the mesh rather than accepted, so a
        result can never claim a condition its mesh was not built at.

        Args:
            mesh_id: The mesh solved.
            data: The result dataset. Complex variables are split at this
                boundary and re-merged on read.
            water_depth: [m]; ``inf`` for infinite.
            g: Gravity [m/s2].
            forward_speed: [m/s].
            lid_mode: Lid setting used, or ``None``.
            lid_z: Lid position [m].
            lid_radius: Lid face radius [m].
            solver_name: Taken from what actually ran.
            solver_version: Taken from what actually ran.
            label: Human display only.
            result_id: Explicit id, for tests and reproducible fixtures.
            truncated: Whether fewer frequencies came back than were asked
                for. Not derivable -- what was requested is nowhere else.
            created_at: Explicit timestamp, for reproducible fixtures. Defaults
                to now, in UTC -- a library is a file that travels between
                machines, so a local time would compare wrongly against one
                written somewhere else.

        Returns:
            The stored result metadata.
        """
        mesh = self._mesh_row(mesh_id)
        # What the dataset actually provides, recorded rather than guessed:
        # assembly needs it to tell complementary coverage from a conflict.
        has_radiation = {"added_mass", "radiation_damping"} <= set(data.data_vars)
        has_diffraction = "excitation_force" in data.data_vars
        omegas = np.asarray(data["omega"].values, dtype=float) if "omega" in data.coords else np.array([])
        # rad -> deg. The dataset carries wave_direction in radians, as
        # Capytaine emits it; Result.wave_directions is documented in degrees
        # and is what a user reads. The same conversion, and the same absence
        # of an offset, as pylot_db.hyddb -- direction of travel either way.
        directions = (
            np.degrees(np.asarray(data["wave_direction"].values, dtype=float))
            if "wave_direction" in data.coords
            else np.array([])
        )

        result = Result(
            id=result_id or _new_id(),
            condition_id=mesh[1],
            mesh_id=mesh_id,
            water_depth=float(water_depth),
            g=float(g),
            forward_speed=float(forward_speed),
            omegas=omegas,
            wave_directions=directions,
            has_radiation=has_radiation,
            has_diffraction=has_diffraction,
            truncated=bool(truncated),
            solver_name=solver_name,
            solver_version=solver_version,
            lid_mode=lid_mode,
            lid_z=lid_z,
            lid_radius=lid_radius,
            label=label,
            created_at=created_at or datetime.now(UTC).isoformat(timespec="seconds"),
        )
        with self._transaction() as connection:
            connection.execute(
                "INSERT INTO result (id, condition_id, mesh_id, water_depth, g,"
                " forward_speed, omegas, wave_directions, has_radiation, has_diffraction,"
                " lid_mode, lid_z, lid_radius, solver_name, solver_version, label,"
                " created_at, truncated, data)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    result.id,
                    result.condition_id,
                    mesh_id,
                    result.water_depth,
                    result.g,
                    result.forward_speed,
                    array_to_bytes(omegas),
                    array_to_bytes(directions),
                    int(has_radiation),
                    int(has_diffraction),
                    lid_mode,
                    lid_z,
                    lid_radius,
                    solver_name,
                    solver_version,
                    label,
                    result.created_at,
                    int(result.truncated),
                    dataset_to_bytes(data),
                ),
            )
        return result

    def _mesh_row(self, mesh_id: str) -> Sequence:
        row = self._connection.execute("SELECT id, condition_id FROM mesh WHERE id = ?", (mesh_id,)).fetchone()
        if row is None:
            raise LibraryError(f"no mesh with id {mesh_id!r}")
        return row

    # Same reasoning as _MESH_COLUMNS above.
    _RESULT_COLUMNS = (
        "id, condition_id, mesh_id, water_depth, g, forward_speed,"
        " omegas, wave_directions, has_radiation, has_diffraction, lid_mode,"
        " lid_z, lid_radius, solver_name, solver_version, label, created_at, truncated"
    )

    def results(self) -> list[Result]:
        return [
            self._result_from_row(row)
            for row in self._connection.execute(f"SELECT {self._RESULT_COLUMNS} FROM result ORDER BY id")  # noqa: S608
        ]

    def result(self, result: Result | str) -> Result:
        """Fetch one result's metadata. Accepts the entity or its id.

        The dataset itself stays in the blob -- see :meth:`result_dataset`.

        Raises:
            LibraryError: If the result does not exist.
        """
        result_id = _id_of(result)
        row = self._connection.execute(
            f"SELECT {self._RESULT_COLUMNS} FROM result WHERE id = ?",  # noqa: S608
            (result_id,),
        ).fetchone()
        if row is None:
            raise LibraryError(f"no result with id {result_id!r}")
        return self._result_from_row(row)

    @staticmethod
    def _result_from_row(row: Sequence) -> Result:
        return Result(
            id=row[0],
            condition_id=row[1],
            mesh_id=row[2],
            water_depth=row[3],
            g=row[4],
            forward_speed=row[5],
            omegas=array_from_bytes(row[6]),
            wave_directions=array_from_bytes(row[7]),
            has_radiation=bool(row[8]),
            has_diffraction=bool(row[9]),
            lid_mode=row[10],
            lid_z=row[11],
            lid_radius=row[12],
            solver_name=row[13],
            solver_version=row[14],
            label=row[15],
            created_at=row[16],
            truncated=bool(row[17]),
        )

    def set_result_label(self, result: Result | str, label: str) -> Result:
        """Rename a result. Its **only** mutable field.

        Everything else on a result is a record of what was computed, and a
        record that can be edited is not one. The label is the exception for
        the same reason a condition's is: it is human display only and **no
        behaviour may parse it** (ADR-4), so nothing downstream can be
        invalidated by it changing.

        Not how a result's frequency grid is edited -- that is
        :meth:`delete_frequencies`, a different operation with real
        consequences for the databases the result feeds.

        Args:
            result: The result, or its id.
            label: The new label. May be empty.

        Returns:
            The result as it now stands.

        Raises:
            LibraryError: If the result is unknown.
        """
        current = self.result(result)
        with self._transaction() as connection:
            connection.execute("UPDATE result SET label = ? WHERE id = ?", (label, current.id))
        return self.result(current.id)

    def result_dataset(self, result_id: str) -> xr.Dataset:
        """Fetch a result's dataset. Loaded on demand, never eagerly."""
        row = self._connection.execute("SELECT data FROM result WHERE id = ?", (result_id,)).fetchone()
        if row is None:
            raise LibraryError(f"no result with id {result_id!r}")
        return dataset_from_bytes(row[0])

    # -- maintenance -------------------------------------------------------
    #
    # Removing superseded data is how conflicts get resolved (spec 02 section
    # 3.2), so it is a first-class workflow rather than tidying. Every
    # destructive call has a plan_* counterpart that reports the blast radius
    # without touching anything.

    def plan_frequency_deletion(
        self, result_id: str, omegas: Sequence[float], *, tolerance: float = 1e-9
    ) -> DeletionPlan:
        """What removing these frequencies from a result would do.

        Args:
            result_id: The result to trim.
            omegas: Frequencies to remove [rad/s].
            tolerance: Match window.

        Returns:
            The plan. If every frequency would go, the result itself is listed
            as removed -- an empty result is not a state worth representing.
        """
        stored = self._result_omegas(result_id)
        doomed = tuple(float(w) for w in stored if any(abs(w - t) <= tolerance for t in omegas))
        if not doomed:
            return DeletionPlan()
        if len(doomed) == len(stored):
            return DeletionPlan(results_removed=(result_id,))
        return DeletionPlan(frequencies_removed={result_id: doomed})

    def delete_frequencies(self, result_id: str, omegas: Sequence[float], *, tolerance: float = 1e-9) -> DeletionPlan:
        """Remove whole frequencies from a stored result.

        A result over a shorter grid is still a **complete** result, so this
        does not contradict the rule against mutating a result: that rule
        exists to stop a *recomputation* being written over an old one.

        Whole frequencies only. Removing part of a frequency's dof or direction
        coverage would leave the result ragged and unassemblable.

        Args:
            result_id: The result to trim.
            omegas: Frequencies to remove [rad/s].
            tolerance: Match window.

        Returns:
            What was done -- the same plan :meth:`plan_frequency_deletion`
            predicted.

        Raises:
            LibraryError: If the result does not exist.
        """
        plan = self.plan_frequency_deletion(result_id, omegas, tolerance=tolerance)
        if plan.is_empty:
            return plan

        if plan.results_removed:
            self.delete_result(result_id)
            return plan

        dataset = self.result_dataset(result_id)
        doomed = plan.frequencies_removed[result_id]
        keep = [
            w
            for w in np.asarray(dataset["omega"].values, dtype=float)
            if not any(abs(w - d) <= tolerance for d in doomed)
        ]
        trimmed = dataset.sel(omega=keep)

        with self._transaction() as connection:
            connection.execute(
                "UPDATE result SET data = ?, omegas = ? WHERE id = ?",
                (dataset_to_bytes(trimmed), array_to_bytes(np.asarray(keep, dtype=float)), result_id),
            )
        return plan

    def combine_results(
        self,
        results: Sequence[Result | str],
        *,
        primary: Result | str,
        label: str = "",
        result_id: str | None = None,
    ) -> Result:
        """Fold several results into one covering the union of their grids.

        **Only when nothing would be lost.** Every field recording *how* a
        result was computed -- mesh, depth, speed, gravity, lid, wave
        directions, which quantities it carries -- has to be the same across
        all of them, so that the single result which replaces them records
        exactly what they did. See :func:`combination_differences`; this
        refuses on anything it reports rather than trusting its caller.

        Where two of them cover the same frequency, ``primary`` supplies it.
        They agree on every setting so the numbers should match, but they are
        separate solver runs and Capytaine is not bit-reproducible in finite
        depth -- picking is therefore a real choice, and it is the caller's.

        The combined result is written **before** the originals are deleted.
        Interrupted in between, a library is left with a redundant result --
        which is a conflict, visible and fixable -- rather than a hole.

        Args:
            results: The results to fold together, or their ids.
            primary: Which one supplies a frequency they both cover.
            label: Label for the combined result.
            result_id: Explicit id; generated when omitted.

        Returns:
            The combined result.

        Raises:
            LibraryError: If fewer than two were given, if any property
                differs, or if ``primary`` is not one of them.
        """
        chosen = [self.result(r) for r in results]
        primary = self.result(primary)
        if primary.id not in {r.id for r in chosen}:
            raise LibraryError(f"the primary {primary.id!r} is not one of the results being combined")

        differences = combination_differences(chosen)
        if differences:
            raise LibraryError(
                "these results cannot be combined into one: "
                + "; ".join(differences)
                + ". Combining is only offered where it loses nothing, and a single result "
                "records one mesh and one set of settings"
            )

        merged = self._union_of(chosen, primary)
        combined = self.add_result(
            mesh_id=primary.mesh_id,
            data=merged,
            water_depth=primary.water_depth,
            g=primary.g,
            forward_speed=primary.forward_speed,
            lid_mode=primary.lid_mode,
            lid_z=primary.lid_z,
            lid_radius=primary.lid_radius,
            solver_name=primary.solver_name,
            solver_version=primary.solver_version,
            label=label or primary.label,
            result_id=result_id,
            # Truncation is a property of the run, and the combined result
            # inherits it from any contributor that was cut short: the grid
            # it covers is still short of what was asked for.
            truncated=any(r.truncated for r in chosen),
        )
        for result in chosen:
            self.delete_result(result.id)
        return combined

    def _union_of(self, chosen: list[Result], primary: Result) -> xr.Dataset:
        """Every frequency once, taken from the primary where they overlap."""
        datasets = [self.result_dataset(primary.id)]
        covered = [float(w) for w in primary.omegas]

        for result in chosen:
            if result.id == primary.id:
                continue
            extra = [
                float(w)
                for w in result.omegas
                if not any(abs(float(w) - c) <= 1e-9 for c in covered)
            ]
            if not extra:
                continue
            dataset = self.result_dataset(result.id)
            datasets.append(dataset.sel(omega=extra))
            covered.extend(extra)

        return xr.concat(datasets, dim="omega").sortby("omega")

    def delete_result(self, result_id: str) -> None:
        """Remove a result entirely.

        Raises:
            LibraryError: If the result does not exist.
        """
        with self._transaction() as connection:
            deleted = connection.execute("DELETE FROM result WHERE id = ?", (result_id,)).rowcount
        if not deleted:
            raise LibraryError(f"no result with id {result_id!r}")

    def plan_mesh_deletion(self, mesh_id: str) -> DeletionPlan:
        """What removing a mesh would take with it."""
        self._mesh_row(mesh_id)
        referencing = [
            row[0]
            for row in self._connection.execute("SELECT id FROM result WHERE mesh_id = ? ORDER BY id", (mesh_id,))
        ]
        return DeletionPlan(meshes_removed=(mesh_id,), results_removed=tuple(referencing))

    def delete_mesh(self, mesh_id: str, *, cascade: bool = False) -> DeletionPlan:
        """Remove a mesh, cascading only when told to.

        The previous implementation could orphan results because its reference
        lookup silently returned nothing. Foreign keys would refuse this
        anyway; refusing *with the list of dependants* is what makes the
        refusal actionable.

        Args:
            mesh_id: The mesh to remove.
            cascade: Whether to remove dependent results too.

        Returns:
            What was done.

        Raises:
            LibraryError: If the mesh does not exist, or results depend on it
                and ``cascade`` is false.
        """
        plan = self.plan_mesh_deletion(mesh_id)
        if plan.results_removed and not cascade:
            raise LibraryError(
                f"mesh {mesh_id!r} is used by {len(plan.results_removed)} result(s): "
                f"{list(plan.results_removed)}. Pass cascade=True to remove them too"
            )

        with self._transaction() as connection:
            connection.execute("DELETE FROM result WHERE mesh_id = ?", (mesh_id,))
            connection.execute("DELETE FROM mesh WHERE id = ?", (mesh_id,))
        return plan

    def plan_condition_deletion(self, condition_id: str) -> DeletionPlan:
        """What removing a condition would take with it."""
        self.condition(condition_id)
        meshes = [
            row[0]
            for row in self._connection.execute(
                "SELECT id FROM mesh WHERE condition_id = ? ORDER BY id", (condition_id,)
            )
        ]
        results = [
            row[0]
            for row in self._connection.execute(
                "SELECT id FROM result WHERE condition_id = ? ORDER BY id", (condition_id,)
            )
        ]
        return DeletionPlan(
            conditions_removed=(condition_id,),
            meshes_removed=tuple(meshes),
            results_removed=tuple(results),
        )

    def delete_condition(self, condition_id: str, *, cascade: bool = False) -> DeletionPlan:
        """Remove a condition, cascading only when told to.

        Raises:
            LibraryError: If the condition does not exist, or anything depends
                on it and ``cascade`` is false.
        """
        plan = self.plan_condition_deletion(condition_id)
        dependants = len(plan.meshes_removed) + len(plan.results_removed)
        if dependants and not cascade:
            raise LibraryError(
                f"condition {condition_id!r} is used by {len(plan.meshes_removed)} mesh(es) "
                f"and {len(plan.results_removed)} result(s). Pass cascade=True to remove them too"
            )

        with self._transaction() as connection:
            connection.execute("DELETE FROM result WHERE condition_id = ?", (condition_id,))
            connection.execute("DELETE FROM mesh WHERE condition_id = ?", (condition_id,))
            connection.execute("DELETE FROM condition WHERE id = ?", (condition_id,))
        return plan

    # -- navigation --------------------------------------------------------
    #
    # Thin delegations to :mod:`pylot_db.assembly`, :mod:`pylot_db.matching`
    # and :mod:`pylot_db.validation`. They exist so a caller needs one object
    # rather than one object and three module imports, and because a library is
    # what all five take as their first argument anyway.

    def databases(self) -> list[DatabaseView]:
        """Every assembly key in this library, with its coverage worked out.

        See :func:`pylot_db.assembly.databases`.
        """
        return databases(self)

    def assemble(self, key: AssemblyKey, *, rho: float) -> Hyddb1:
        """Build the runtime database for one assembly key, at a density.

        See :func:`pylot_db.assembly.assemble`.
        """
        return assemble(self, key, rho=rho)

    def hyddb(
        self,
        condition: FloatingCondition | str,
        *,
        rho: float,
        forward_speed: float | None = None,
        water_depth: float | None = None,
    ) -> Hyddb1:
        """The ``mafredo.Hyddb1`` for one condition, at a density.

        The direct route. :meth:`assemble` needs an
        :class:`~pylot_db.assembly.AssemblyKey`, which means fishing one out of
        :meth:`databases` first, and :meth:`deliver` goes through matching --
        neither is what you want when you already know which condition you mean.

        Note what ``rho`` is and is not. It is **not** a filter: results are
        stored per unit density and every database serves every density
        (:data:`~pylot_db.hyddb.STORED_RHO`), so it selects nothing and scales
        everything. It is required for exactly that reason -- there is no
        density in the stored numbers, so a default would quietly hand back a
        database wrong by a factor of about 1.025.

        ``forward_speed`` and ``water_depth`` *are* filters, and optional. Omit
        them and the condition must have exactly one database; a condition with
        several is not resolved by rule (ADR-9) -- it is reported, with what is
        on offer.

        Args:
            condition: The condition, or its id.
            rho: Water density to deliver at [t/m3], e.g. 1.025.
            forward_speed: [m/s], if the condition has databases at more than one.
            water_depth: [m], likewise.

        Returns:
            The runtime database.

        Raises:
            LibraryError: If the condition has no database, or has several and
                the filters do not narrow it to one.
            AssemblyError: If the one database found is in conflict or
                incomplete. That is a different problem, reported differently.
        """
        condition_id = self.condition(condition).id
        wanted = {"forward_speed": forward_speed, "water_depth": water_depth}

        views = [v for v in self.databases() if v.key.condition_id == condition_id]
        matching = [
            v
            for v in views
            if all(value is None or getattr(v.key, name) == value for name, value in wanted.items())
        ]

        if not matching:
            offered = [_describe_key(v.key) for v in views]
            asked = {name: value for name, value in wanted.items() if value is not None}
            raise LibraryError(
                f"no database for condition {condition_id!r}"
                + (f" at {asked}" if asked else "")
                + (f"; it has {offered}" if offered else ", which has no results at all")
            )

        if len(matching) > 1:
            raise LibraryError(
                f"condition {condition_id!r} has {len(matching)} databases: "
                f"{[_describe_key(v.key) for v in matching]}. Pass forward_speed or "
                "water_depth to say which -- these are different physical situations "
                "and there is no sense in which one of them is the default"
            )

        return self.assemble(matching[0].key, rho=rho)

    def select(
        self,
        *,
        z_origin: float,
        heel: float = 0.0,
        trim: float = 0.0,
        water_depth: float,
        forward_speed: float,
    ) -> Ranking:
        """Rank the stored conditions against how the vessel is floating.

        ``heel`` and ``trim`` are **slopes**, and density is not a filter --
        pass it to :meth:`deliver`. See :func:`pylot_db.matching.select`.
        """
        return select(
            self,
            z_origin=z_origin,
            heel=heel,
            trim=trim,
            water_depth=water_depth,
            forward_speed=forward_speed,
        )

    def deliver(
        self,
        candidate: Candidate,
        *,
        rho: float,
        offset: FloatArray = (0.0, 0.0, 0.0),
    ) -> Selection:
        """Materialise a candidate's database, at a density.

        See :func:`pylot_db.matching.deliver`.
        """
        return deliver(self, candidate, rho=rho, offset=offset)

    def validate(self) -> list[Finding]:
        """Check this library's contents and report every problem found.

        See :func:`pylot_db.validation.validate`.
        """
        return validate(self)

    def _result_omegas(self, result_id: str) -> FloatArray:
        row = self._connection.execute("SELECT omegas FROM result WHERE id = ?", (result_id,)).fetchone()
        if row is None:
            raise LibraryError(f"no result with id {result_id!r}")
        return array_from_bytes(row[0])


def _describe_key(key: AssemblyKey) -> str:
    """An assembly key as a person would read it, for a refusal message."""
    return f"speed={key.forward_speed:g} m/s, depth={key.water_depth:g} m"


def _connect(path: Path, *, read_only: bool = False) -> sqlite3.Connection:
    """Open a connection with the pragmas spec 02 section 5.1 marks non-negotiable.

    ``foreign_keys`` is the one to watch: SQLite has it **off by default**, per
    connection, which would quietly turn the main reason for choosing SQLite
    into decoration while everything still appeared to work. Neither pragma has
    anything to say to a connection that cannot write, so a read-only open
    issues neither -- and ``journal_mode`` in particular *must* not be issued,
    since setting it is itself a write.
    """
    if read_only:
        return _connect_read_only(path)

    connection = sqlite3.connect(path, isolation_level="DEFERRED")
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("PRAGMA journal_mode = WAL")
    return connection


def _connect_read_only(path: Path) -> sqlite3.Connection:
    """A connection that reads the file and does nothing else to it.

    ``mode=ro`` alone is not enough. A library is written in WAL mode and that
    is recorded in the file, so *reading* one still builds the wal-index: a
    ``-shm`` appears beside the library, a ``-wal`` with it, the directory has
    to be writable, and a reader that was only looking now leaves litter in
    whatever directory the library happened to be in. ``immutable=1`` is the
    flag that actually means read-only -- SQLite then takes no locks, keeps no
    wal-index, and can read a library on a read-only share.

    The promise ``immutable`` makes is that the file is not changing, and the
    one way it is broken in practice is a ``-wal`` holding committed data that
    the main file does not have yet -- a writer still open, or one that died
    before it could check-point. Reading past that would not fail, it would
    quietly answer from an older version of the library, so when a ``-wal`` is
    there this falls back to ``mode=ro`` and lets SQLite do it properly.

    A reader may share the connection between threads. A consumer keeps its
    library open and reads it from whichever thread needs it -- a report thread
    first, the main thread after, the garbage collector closing it -- and
    sqlite3 otherwise refuses every call from a thread other than the one that
    opened it (dave#237). A read-only library is used through
    :class:`_SharedReader`, whose lock lets one thread at a time use the
    connection -- all a multi-thread SQLite build (``threadsafety == 1``)
    asks, and less than a serialized one (``3``) allows. Only a single-thread
    build (``0``) can not share a connection at all, so there the check stays.
    """
    uri = _file_uri(path.absolute())
    shared = sqlite3.threadsafety != 0
    if path.with_name(path.name + "-wal").exists():
        return sqlite3.connect(f"{uri}?mode=ro", uri=True, check_same_thread=not shared)
    return sqlite3.connect(f"{uri}?mode=ro&immutable=1", uri=True, check_same_thread=not shared)


def _file_uri(path: PurePath) -> str:
    """An **absolute** ``path`` as a ``file:`` URI SQLite will accept, UNC paths included.

    :meth:`pathlib.Path.as_uri` cannot be used for this. Given a UNC path it
    puts the host in the URI's *authority* -- ``\\\\fileserver\\vessels\\x.pylot``
    becomes ``file://fileserver/vessels/x.pylot`` -- and SQLite accepts no
    authority but ``localhost``, so that is refused outright with *invalid uri
    authority*. A vessel library on a shared drive is the ordinary case rather
    than an exotic one, so the host goes in the path instead, behind an empty
    authority: ``file:////fileserver/vessels/x.pylot``.

    The three shapes, all of which end up as ``file://`` + a path beginning
    with a slash::

        C:\\lib\\x.pylot          -> file:///C:/lib/x.pylot
        \\\\fileserver\\lib\\x.pylot -> file:////fileserver/lib/x.pylot
        /home/lib/x.pylot       -> file:///home/lib/x.pylot
    """
    text = str(path).replace("\\", "/")
    if not text.startswith("/"):  # a drive letter; UNC and posix paths already do
        text = "/" + text
    # ? and # would start the query and fragment, and % would start an escape. Everything else
    # a file name can hold is fine, and the separators have to stay as they are.
    return "file://" + quote(text, safe="/:")


def _check_openable(connection: sqlite3.Connection, path: Path) -> None:
    """Refuse a file that is not a library this build can read.

    Three distinct failures, reported distinctly: not a database at all, not a
    *pylot* database, and a pylot database from the future.
    """
    try:
        version = connection.execute("PRAGMA user_version").fetchone()[0]
        connection.execute("SELECT vessel_name FROM library WHERE id = 1").fetchone()
    except sqlite3.DatabaseError as exc:
        raise LibraryError(f"{path} is not a readable pylot library: {exc}") from exc

    if version == 0:
        raise LibraryError(f"{path} carries no schema version, so it is not a pylot library")
    if version < MINIMUM_SCHEMA_VERSION:
        missing = "; ".join(_SCHEMA_CHANGES[v] for v in sorted(_SCHEMA_CHANGES) if v > version)
        raise LibraryError(
            f"{path} was written by schema version {version}; this build reads "
            f"{MINIMUM_SCHEMA_VERSION} and up. Since then: {missing}. "
            "This build does not migrate, so the library has to be rebuilt."
        )
    if version > SCHEMA_VERSION:
        raise LibraryError(
            f"{path} was written by schema version {version}; this build understands "
            f"up to {SCHEMA_VERSION}. Upgrade pylot-db."
        )

# pylot-db — API reference

```python
from pylot_db import Library
```

Open a library, inspect it, rank stored conditions against a vessel pose, and
deliver a `mafredo.Hyddb1`. Needs numpy, xarray and mafredo — **not** a BEM
solver. Building a library is [`pylot-bem`](../../pylot-bem), which depends on
this package and never the reverse.

[Units](#units-and-conventions) · [`Library`](#library--everything-a-library-can-do) · [Entities](#entities) · [Matching](#matching) · [Assembly](#assembly) · [Validation](#validation) · [Frames](#frames--pylot_db) · [Errors](#errors)

---

## Read one

```python
from pylot_db import Library
import numpy as np

with Library.open("tanker.pylot") as library:
    ranking   = library.select(z_origin=-11.6, heel=0.0, trim=0.004,
                               water_depth=np.inf, forward_speed=0.0)
    selection = library.deliver(ranking.best, rho=1.025)

    selection.hyddb              # a mafredo.Hyddb1
    selection.application_point  # (3,) vessel-local, where the forces apply
```

`Library` is a context manager, and `open()` and `create()` return the class
they were called on.

**A consumer that never writes should say so:** `Library.open(path, read_only=True)`.
A normal open puts the file in WAL mode, and that is a write — it drops a `-wal`
and a `-shm` next to the library, needs the directory to be writable, and holds
locks for as long as it is open. So a plain reader cannot open a library on a
read-only share, and litters every directory where it can. `read_only=True` does
none of that, and refuses every mutating method with a `LibraryError` rather than
an `OperationalError` from somewhere deep in sqlite.

A library opened with `read_only=True` may be used from any thread, and closed from any thread: a consumer that keeps it open can read it from a worker thread first and from the main thread afterwards. Queries from several threads run one at a time. A writable library stays with the thread that opened it, as sqlite3 requires.

---

## Units and conventions

Getting one of these wrong produces plausible output, which is why they are stated first.

| | | |
|---|---|---|
| **Length** | metres, everywhere | The only conversion is `scale` at mesh import |
| **`z_origin`** | metres, **negative** when floating | Height of the vessel origin above the waterplane. **Not the naval draft** — they differ by wherever the origin sits, and there is no `draft` argument anywhere |
| **`heel`, `trim`** | **slopes**, `sin(radians(deg))` | Degrees appear only in the CLI and the UI. **`sin`, not `tan`** — the slope is the z-component of a *unit* axis vector, which is what makes the domain a unit disc. `heel=5` is a slope of 5, which is outside that domain and raises |
| **sign of `heel`, `trim`** | a **positive rotation about the axis**, right-hand rule | Positive `heel` (about **+x**) puts **starboard down**; positive `trim` (about **+y**) puts the **bow down**. The frame is right-handed with z up and x forward, so **+y is port** |
| **Frequency** | `omega` [rad/s] | Periods in seconds are a UI convention: `omega = 2*pi/T` |
| **Wave direction** | degrees, **direction of travel** | Where the wave is going. Conversion from Capytaine is `×180/π`, no offset |
| **Density** | **t/m³** (1.025) | **Not a solve input.** Every solve runs at 1 t/m³; results are stored per unit density and scaled on delivery. Converted to SI at the Capytaine boundary |
| **Water depth** | metres, `np.inf` for infinite | |
| **Application point** | derived, stored **vessel-local** | Centre of the *submerged* bounds. You never supply it |
| **Phase origin** | `(x, y)` only | The diffraction origin. z is meaningless and is not carried |

The valid domain for a condition is `trim² + heel² ≤ 1` — a unit disc. Outside it, `transform` raises `ValueError`.

### Density is applied on delivery, not on solving

Added mass, damping and the excitation force are **exactly** linear in water density — measured, bitwise, to 0 ULP ([`test_rho_scaling.py`](../packages/pylot-bem/tests/test_rho_scaling.py)). Density enters linear potential flow only through the linearised Bernoulli pressure `p = −ρ ∂φ/∂t`; the potential problem itself contains no ρ.

So every solve runs at **ρ = 1 t/m³** and results are stored **per unit density**:

- `SolveSettings` has no `rho`, and neither does `Result`. There is nothing to get wrong.
- `rho` is **not** part of the assembly key and **not** a matching filter. One library serves salt water, fresh water and anything else.
- `to_hyddb1`, `assemble`, `deliver` and `Library.hyddb` take a **required** `rho`. No default — a forgotten argument would hand back a database wrong by 2.5% that looks entirely plausible.

### Half the circle in, all of it out

A delivered database always covers the **full 360°**, even when only 0–180 was solved. For an XZ-symmetric body at zero heel the port half is the mirror image, so the interface solves half and `to_hyddb1` fills in the rest — verified against a full-circle solve to 0.000% (spec 04 §8).

It happens only when the *floating body* is symmetric: the hull declared symmetric **and** the condition unheeled. `assemble` works that out from the condition; call `to_hyddb1` directly and you pass `is_xz_symmetric` yourself, defaulting to `False`.

Do not skip it on a half-circle database. mafredo does not refuse a heading past 180 — it interpolates across the unsolved half and returns a confident, wrong number.

```python
salt  = library.hyddb("design", rho=1.025)
fresh = library.hyddb("design", rho=1.000)   # same stored result, nothing re-solved
```

`Library.result_dataset()` gives you the raw stored dataset: SI **and** per unit density, so it is neither tonnes nor the density you want. `assemble` applies both conversions.

---


## `Library` — everything a library can do

```python
from pylot_db import Library
```

### Lifecycle

| | |
|---|---|
| `Library.create(path, *, vessel_name, origin_description, vertices, faces, is_xz_symmetric, description="", probe_xy=None)` | From arrays rather than a file |
| `Library.open(path, *, read_only=False)` | Refuses a non-library and a newer schema, distinctly |
| `close()`, `__enter__`, `__exit__` | |
| `path` | property |
| `read_only` | property |
| `info` | property → [`LibraryInfo`](#libraryinfo) |
| `set_info(*, vessel_name=None, description=None, origin_description=None)` | Edit the descriptive fields; omitted ones are left alone. Refuses a blank `origin_description` |
| `combine_results(results, *, primary, label="", result_id=None)` | Fold several results into one covering the union of their grids, and delete the originals. **Only where nothing is lost**: every field recording *how* a result was computed must match, or it refuses. `primary` supplies any frequency they both cover |
| `combination_differences(results)` | What stops them being folded into one, as sentences; empty when they can be. The single rule — the interface explains with it, `combine_results` refuses with it |
| `set_result_label(result, label)` | **The only mutator a result has.** Everything else on one is a record of what was computed, and a record that can be edited is not one |
| `set_condition_label(condition, label)` | **The only mutator a condition has.** `z_origin`, heel and trim are what every mesh and result below were computed against, so changing them would invalidate that work rather than update it. A label is display only and nothing parses it (ADR-4), so it carries no such risk |
| `base_shape` | property → [`BaseShape`](#baseshape) |

Every mutating method is **one transaction**: it happens completely or not at all.

### Probes

| | |
|---|---|
| `probe_xy` | property → `(P, 2)` vessel-local |
| `add_probe(x, y) -> int` | Returns the new index |
| `remove_probe(index)` | Refuses the last one |
| `set_probe_xy(probe_xy)` | Replace them all |

All three **recompute every stored condition's probes in the same transaction**. A library holding probes derived from two different sets would rank against inconsistent references and could not be repaired afterwards.

### Conditions, meshes, results

| | |
|---|---|
| `add_condition(*, trim, heel, z_origin, application_point, label="", condition_id=None)` | Low level. Prefer `Pylot.create_condition`, which derives the point |
| `conditions()`, `condition(x)` | `condition`, `mesh` and `result` all take the **entity or its id** |
| `add_mesh(*, condition_id, vertices, faces, pct, iterations, mesh_id=None)` | Low level. Prefer `Pylot.create_mesh` |
| `meshes(condition_id=None)`, `mesh(id)` | Use `mesh(id)` for one — a mesh carries its geometry, so scanning the list loads every mesh in the library |
| `add_result(*, mesh_id, data, water_depth, g=9.81, forward_speed=0.0, lid_mode=None, lid_z=None, lid_radius=None, solver_name="", solver_version="", label="", result_id=None)` | Low level. Prefer `Pylot.run_solve`, which cannot record settings the solve did not use. No density: the dataset must already be normalised |
| `results()`, `result(id)` | Metadata only |
| `result_dataset(id) -> xr.Dataset` | The raw stored dataset: **SI** (kg, not tonnes) **and per unit density**. `assemble` applies both conversions |

Ids are opaque: nothing parses them. Supply your own for scripts and fixtures, or let a `uuid4` be generated. **An id collision is refused, never replaced.**

### Navigation

| | |
|---|---|
| `databases() -> list[DatabaseView]` | Every assembly key, with its coverage |
| `assemble(key, *, rho) -> Hyddb1` | Refuses a conflicted or incomplete key. `rho` scales, it does not select |
| `hyddb(condition, *, rho, forward_speed=None, water_depth=None) -> Hyddb1` | **The database, in mafredo format.** The direct route: no `AssemblyKey`, no matching. `rho` is required and scales; the other two are optional filters |
| `select(*, z_origin, heel=0.0, trim=0.0, water_depth, forward_speed) -> Ranking` | Rank conditions against how the vessel is floating. Slopes, not degrees. **No density** — it is not a filter |
| `deliver(candidate, *, rho, offset=(0,0,0)) -> Selection` | Materialise one, at a density |
| `validate() -> list[Finding]` | |

These delegate to `pylot_db.assembly`, `.matching` and `.validation`, which you can call directly with the library as the first argument.

### Maintenance

Removing superseded data is **how conflicts get resolved**, so it is a first-class workflow. Every destructive call has a `plan_*` counterpart that reports the blast radius without touching anything.

| | |
|---|---|
| `plan_frequency_deletion(result_id, omegas, *, tolerance=1e-9)` / `delete_frequencies(...)` | Whole frequencies only. A result over a shorter grid is still a complete result |
| `plan_mesh_deletion(id)` / `delete_mesh(id, *, cascade=False)` | Refuses with the list of dependants |
| `plan_condition_deletion(id)` / `delete_condition(id, *, cascade=False)` | |
| `delete_result(id)` | |

All return a `DeletionPlan(results_removed, frequencies_removed, meshes_removed, conditions_removed, is_empty)`.

---

## Entities

Frozen dataclasses. Plain data — no methods that touch the database, and nothing derived is separately settable.

### `LibraryInfo`
`vessel_name`, `description`, `origin_description`

### `BaseShape`
`vertices` `(N,3)` vessel-local · `faces` `(M,3)` · `is_xz_symmetric` · `probe_xy` `(P,2)` · `bounds` → `(lo, hi)`

Exactly one per library, and immutable once any mesh or result exists.

### `FloatingCondition`
`id` · `transform` `(4,4)` · `trim` · `heel` · `z_origin` · `application_point` `(3,)` **vessel-local** · `probes` `(P,3)` **vessel-local** · `label`

`transform` is **the** definition; the scalars are a view of it. Everything but `id`, `transform` and `label` is derived.

### `CalculationMesh`
`id` · `condition_id` · `vertices` `(N,3)` **diffraction-space** · `faces` · `is_xz_symmetric` · `pct` · `iterations`

**When `is_xz_symmetric` is true the stored mesh is half a vessel** — use `solved_panels(mesh)` rather than doubling by hand.

### `Result`
`id` · `condition_id` · `mesh_id` · `water_depth` · `g` · `forward_speed` · `omegas` · `wave_directions` (degrees) · `has_radiation` · `has_diffraction` · `solver_name` · `solver_version` · `lid_mode` · `lid_z` · `lid_radius` · `label` · `created_at` · `truncated`

`truncated` says the run was cut short and fewer frequencies came back than were asked for. A field rather than a note in `label`, because the label is the result's name and cannot be both. Nothing downstream is misled without it — `omegas` *is* the grid solved — but what was *requested* is stored nowhere else, so it cannot be derived.

`created_at` is ISO-8601 **UTC**, and is not decoration: when two results contest the same frequency, *which did I run last* is one of the three things that tell them apart, and resolving that is the main loop of building a library.

**No density.** Results are stored per unit density, so there is nothing to record and no way for a stored result to be wrong about it.

The dataset is **not** a field — fetch it with `result_dataset(id)`. A results table shows every row and needs none of them.

`has_radiation` / `has_diffraction` are what let assembly tell **complementary** coverage from a **conflict**.

---

## Matching

Scoring is by **surface probes**: points in vessel coordinates that lie on the waterplane in a given condition. Place a candidate's probes at the vessel's floating condition and read their z — a perfect match reads zero everywhere.

One physical unit throughout, so there is nothing to weight, and it needs no geometry at runtime — which is what lets the read package stay independent of the meshing stack.

### `select(library, *, z_origin, heel=0.0, trim=0.0, water_depth, forward_speed) -> Ranking`

**Three numbers, not a transform.** Only the z of each transformed probe is read, so yaw and horizontal position cannot affect a match — exact algebra, not an approximation. A signature taking a `(4, 4)` would accept sixteen numbers and ignore thirteen, which invites the question of whether heading matters. It does not.

It also means the input can be **checked**: `heel=1.5, trim=1.5` is refused for lying outside the unit disc. An arbitrary transform had no wrong value.

`water_depth` and `forward_speed` are **hard filters**, not preferences: a result computed at a different one is not a worse match but an invalid one. **Density is not among them** — see above.

**There is no acceptance threshold.** Every survivor is returned, sorted; choosing among them is yours.

Holding a vessel-to-world transform — from a simulation, or a DAVE frame? Project it first:

```python
from pylot_db import condition_from_global, decompose

ranking = library.select(**decompose(condition_from_global(g))._asdict(),
                         water_depth=np.inf, forward_speed=0.0)
```

`condition_from_global` takes a plain matrix, never a DAVE `Frame` — that is what keeps this package installable without the DAVE stack.

### `Ranking`
`candidates` (sorted ascending by `rms_error`) · `reason` · `best` property (**`None`** when empty) · truthy when non-empty

An empty ranking carries a **reason** rather than raising — failing to select is an outcome to handle, not an error mid-simulation.

### `Candidate`
`key` · `condition` · `probe_errors` `(P,)` signed metres · `rms_error` · `max_error` (a **magnitude**) · `worst_probe` (an index) · `usable` · `reason`

A conflicted candidate is still ranked, with `usable=False` and a reason. Hiding it would only make it harder to understand why nothing was selected.

### `deliver(library, candidate, *, rho, offset=(0,0,0)) -> Selection`

Built **on demand**, not during ranking. `offset` is your alignment correction for when the vessel model and the library were built about different origins — it *corrects* the stored application point and is not the point itself.

### `Selection`
`hyddb` · `application_point` `(3,)` vessel-local, with the offset applied · `candidate`

---

## Assembly

A database is a **derived view over a query**, never a stored object: results sharing a condition, density, forward speed and water depth make one, and that may draw on several meshes — a coarse mesh for long waves and a fine one for short is legitimate and expected.

### `AssemblyKey`
`condition_id`, `forward_speed`, `water_depth` — **not** density

### `Coverage`
`omega` · `radiation` (result ids) · `diffraction` (result ids) · `conflicted` · `complete` · `describe()`

### `coverage_of(results) -> tuple[Coverage, ...]`

Who supplies what, frequency by frequency, for any list of results. Takes plain `Result` objects rather than reading a library, so a caller can hand it **hypothetical** ones — results with the grids they *would* have after a deletion — and get the coverage that would follow. That is how the application previews a merge without writing anything, using the same rule that will judge the outcome afterwards.

### `DatabaseView`
`key` · `result_ids` · `coverage` · `conflicts` · `incomplete` · `usable` · `omegas`

**Conflicts and gaps are different states with different remedies**, so they are reported separately:

- **conflicted** — two results claim the same quantity at the same frequency. *A decision to make.* Compare them and delete the loser, whole or by frequency.
- **incomplete** — a frequency has radiation but no diffraction, or vice versa. *Work still to do.*

`assemble` produces **nothing** for either. Silently picking a winner is the failure this design exists to remove.

---

## Validation

### `validate(library) -> list[Finding]`

Never a boolean and never log text. Does not stop at the first failure.

`Finding(severity, entity, entity_id, message)`, with `Severity.ERROR` or `Severity.WARNING`. Conflicts are errors; gaps are warnings.

Storage is a single SQLite file, so **this is the only diagnostic there is** — a broken library cannot be opened in a text editor.

---


## Free functions

### Frames — `pylot_db`

| | |
|---|---|
| `transform(trim, heel, z_origin) -> (4,4)` | Vessel-local → diffraction space. Raises outside the unit disc |
| `decompose(t) -> FloatingConditionScalars` | `(trim, heel, z_origin)`. Arithmetic on matrix entries — no `arctan`, no Euler ordering |
| `condition_from_global(g) -> (4,4)` | Project any pose onto a floating condition by dropping yaw and horizontal translation |
| `phase_origin_local(t) -> (x, y)` | The diffraction origin in vessel coordinates |
| `is_xz_symmetric(base_is_symmetric, heel) -> bool` | Both must hold |
| `transform_points(points, t) -> FloatArray` | Apply a `(4,4)` to a `(3,)` or an `(N,3)`. The homogeneous-coordinate bookkeeping in one place |

---

---

## Errors

| | Raised when |
|---|---|
| `LibraryError` | The file is not a library, is from a newer schema, an id is unknown, or a deletion would orphan something |
| `AssemblyError` | A key is unknown, in conflict, or incomplete |
| `MeshPipelineError` | A half mesh, nothing submerged, or a regrid that produced no faces |
| `SolverError` | The excitation identity failed, the problems are not frequency-major, or the dataset disagrees with the settings |
| `ValueError` | Slopes outside the valid domain; a non-positive `scale` |
| `BridgeError` | A dataset the bridge cannot convert, or a non-positive `rho` |
| `sqlite3.IntegrityError` | An id is already used |

---


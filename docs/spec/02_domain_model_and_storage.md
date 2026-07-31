# 02 — Domain model and storage

## 1. Entities

Fields marked **(D)** are derived and must never be user-set.

### BaseShape
Exactly **one per library**.

| Field | Type | Notes |
|---|---|---|
| `vertices` | `(N,3) float` | Vessel-local coordinates |
| `faces` | `(M,3) int` | Triangles |
| `is_XZ_symmetric` | `bool` | **Declared by the user.** Never derived, never checked against the geometry |
| `origin_description` | `str` | Human text, e.g. *"stern, centerline, keel"*. Required — spec 01 §2 is meaningless without it |
| `probe_xy` | `(P,2) float` | **Surface probe (x, y), vessel-local** (spec 05 §2.2). Defaults to the bounding-box corners; user-editable |

> **Symmetry is a statement by the modeller, not a property of the mesh — DECIDED.** A hull is XZ-symmetric *if and only if the user says so*. Do not derive it, and do not warn when the mesh disagrees: a real hull is modelled symmetric while its surface differs by a fraction of a millimetre and its **tessellation is not mirrored at all** — on the tanker fixture a nearest-vertex mirror test reports a 28 m deviation for a hull that is symmetric to under a millimetre. Any geometric check would reject legitimate models.
>
> **A full mesh is required.** A half mesh relying on symmetry is not supported — the pipeline derives symmetry from the condition and cuts the half itself (spec 03 §1). Detect and flag a mesh lying entirely on one side of `y = 0` at import.
>
> **Closedness is not checked.** After the waterline cut nothing is closed anyway, so the check carries no information.

> **No content hash.** A library has exactly one base shape and it is **immutable once any mesh or result exists**. Enforce that as a write-time rule instead: replacing the base shape of a populated library is refused, and the user creates a new library. This is simpler than hashing and detecting drift after the fact — a detected mismatch has no good remedy anyway, since every stored mesh would already be invalid.

### FloatingCondition

| Field | Type | Notes |
|---|---|---|
| `id` | `str` | Stable, opaque |
| `transform` | `(4,4) float` | **The** definition (spec 01 §3) |
| `trim`, `heel`, `z_origin` | `float` **(D)** | Decomposed view. Slopes, not angles |
| `application_point` | `(3,) float` **(D)** | **Vessel-local.** Derived from the submerged bounds (spec 01 §5.4) |
| `probes` | `(P,3) float` **(D)** | **Vessel-local.** `probe_xy` with z solved so each lies on the waterplane in this condition (spec 05 §2.2) |
| `label` | `str` | Human display only. **No behaviour may parse it** |

The application point lives here, not on the Result — see spec 01 §5.4.3. Being derived, it is a pure function of the base shape and the transform, so it cannot disagree with them.

`probes` is the matching key: it depends on the library's `probe_xy` *and* this transform. **Editing `probe_xy` must recompute `probes` for every condition in the library** (spec 05 §2.2) — a library holding probes from two different `probe_xy` sets ranks conditions against inconsistent references and cannot be repaired after the fact. Validation checks this (§6).

### CalculationMesh

| Field | Type | Notes |
|---|---|---|
| `id` | `str` | Stable, opaque |
| `condition_id` | ref | The condition it was built at |
| `vertices`, `faces` | arrays | **Diffraction-space** coordinates |
| `is_XZ_symmetric` | `bool` **(D)** | `base.is_XZ_symmetric and heel == 0` (spec 01 §4) |
| `pct`, `iterations` | `float`, `int` | Regrid settings (spec 03) |

> **No cached geometric properties.** Matching no longer needs them at all — it uses surface probes (spec 05 §2.2). Volume, wetted area and waterline length are computed **on demand from the stored mesh** where they are wanted for display or sanity checks. A cached derived value is a value that can go stale.
>
> **Trap:** when `is_XZ_symmetric` is true the stored mesh is a **half** vessel. Any such computation must double the result. Put that in one function, not at each call site.

### Result
One solver run.

| Field | Type | Notes |
|---|---|---|
| `id` | `str` | Stable, opaque |
| `condition_id`, `mesh_id` | refs | |
| `water_depth` | `float` | `inf` for infinite |
| `g` | `float` | Gravity |
| `forward_speed` | `float` | Default 0 |
| `has_radiation`, `has_diffraction` | `bool` **(D)** | What the dataset provides, recorded at write time. This is what lets assembly tell complementary coverage from a conflict (§3.1) |
| `data` | `xarray.Dataset` | `added_mass`, `radiation_damping`, `excitation_force` only — the Froude-Krylov and diffraction components are checked at solve time and dropped (spec 04 §3) |
| `lid_mode`, `lid_z`, `lid_radius` | | Lid settings used, or `None`. **A solver setting, not geometry** (spec 04 §2) — the lid mesh itself is regenerated, never stored |
| `solver_name`, `solver_version` | `str` | From dataset attributes |

No `application_point` — it is reached through `condition_id`. One value, one owner.

### Library

| Field | Notes |
|---|---|
| `vessel_name`, `description` | |
| `base_shape` | Exactly one |
| `conditions`, `meshes`, `results` | Collections keyed by id |

## 2. Relationships

```
Library ──1── BaseShape
   │
   ├──*── FloatingCondition ──┐
   │                          │
   ├──*── CalculationMesh ────┤   mesh → 1 condition
   │                          │
   └──*── Result ─────────────┘   result → 1 condition, 1 mesh
```

One condition → many meshes (different resolutions). One mesh → many results (different depth/speed).

## 3. Assembling a hydrodynamic database

> A hydrodynamic database can be assembled from results that share the same floating condition, forward speed and water depth. **This may come from multiple grids.**
>
> **Water density is deliberately absent.** It used to be a fourth component. Results are stored per unit density and scaled when a database is delivered (spec 04 §4), so every database serves every density and there is nothing to group by — a library solved for salt water used to have nothing at all to offer a fresh-water simulation.

```python
key = (condition_id, forward_speed, water_depth)
```

Results sharing a key are merged into one database. Spanning meshes is legitimate and expected — e.g. radiation and diffraction solved separately, or a coarse mesh for low frequencies and a fine one for high.

**Therefore:** a database is a *derived view over a query*, not a stored object. Do not persist assembled databases as primary data; assemble on demand and cache if measured to be slow.

### 3.1 Overlap is a conflict, not a merge — **DECIDED**

An earlier draft resolved overlapping frequencies automatically: *finest mesh wins, by lowest `pct`*. **That rule is withdrawn.**

Building a database is not a one-shot process. A user solves, looks at the results, and runs again — with a lid, without one, at a different `pct` — precisely because the right settings are not knowable in advance. **Which run is correct can only be decided afterwards, by the user, looking at the output.**

So for a given key and a given frequency, **exactly one result is correct**. If two exist, that is not a merge to arbitrate — it is **unresolved work**, and the tool's job is to surface it and help clean it up.

**Rule:** results at one key covering the same frequency **with the same quantity** put that key in **conflict**.

> **Per quantity, not per frequency.** Radiation from one result and diffraction from another *at the same frequency* is the complementary case this section explicitly blesses — a rule keyed on frequency alone would reject it. So a `Result` records `has_radiation` and `has_diffraction` (§1), and coverage is tracked per quantity. Two results both supplying added mass at one frequency is the conflict. A conflicted key produces **no database** until it is resolved. It is reported, precisely, with both contributors named per frequency.

Why the automatic rule was wrong:

- **It decided physics silently.** `pct` is not the only quality axis — a fine mesh without a lid can be worse than a coarse one with a lid near an irregular frequency (spec 04 §2). Any fixed precedence encodes an assumption the user never made and cannot see.
- **It hid exactly what the user needs to see.** A conflict means two runs disagree about the same physical situation. That is information, and shadowing one of them discards it.
- **It is the failure shape this restart exists to remove.** The previous implementation produced confident output from ambiguous input. "Log every override" would have been a log nobody reads.

**Complementary coverage stays legitimate** and is unaffected, because it does not overlap: radiation on one mesh and diffraction on another, or a coarse low band and a fine high band, assemble exactly as before. **Overlap specifically** is the conflict.

### 3.2 Supporting the clean-up is the feature

Reporting a conflict is not enough — a user cannot resolve one without seeing which run to keep, and the runs were expensive. Three things follow, and they are requirements, not niceties:

1. **Per-frequency conflict reporting.** Which frequencies, which results, and what differs about them (`pct`, lid settings, solve date). Not "this key is conflicted".
2. **Comparison before deletion.** Plot the competing results against each other — the same quantity, the same frequency range, both curves (spec 09 §I). This is the only way the decision can be made, so plotting must work on **results**, not only on assembled databases.
3. **Deletion at frequency granularity** (§5.5). The loser is often only wrong over *part* of its range. Binning a whole expensive run to resolve a conflict at three frequencies is the behaviour that makes users keep duplicates instead of cleaning up.

### 3.3 Incompleteness

A key with radiation but no diffraction (or vice versa) is **incomplete** — surface it as such rather than emitting a partial database. Incomplete and conflicted are different states and are reported differently: incomplete means *more work to do*, conflicted means *a decision to make*.

## 4. Identity — structural, never parsed (ADR-4)

**Rules**

1. Every entity has an explicit `id`, generated once and stored.
2. All parameters live in **typed fields**. Nothing is recovered by parsing a name.
3. Labels are display-only. Renaming must never change behaviour.
4. Deduplication compares **structured fields with tolerances**, never string equality.

**Equivalence for dedup**

| Entity | Considered equal when |
|---|---|
| `FloatingCondition` | `heel`, `trim` and `z_origin` each within **1e-3** |
| `CalculationMesh` | same condition + same `pct` / `iterations` |
| `Result` | same mesh + same lid settings + `allclose` on depth/g/speed + same omega & direction sets |

**Tolerance: a fixed `1e-3`** on `heel_slope`, `trim_slope` and `z_origin`. **DECIDED** — not configurable, so the same two conditions are always the same two conditions, in every library and every test.

Compare the **decomposed scalars**, not the matrix: the three scalars are what the condition means, they are independent, and 1e-3 has a clear physical reading in each (a millimetre of z; a slope of 1e-3 ≈ 0.057°). A matrix `atol` would mix these into one opaque number.

> Note the sharp edge this removes: the previous implementation *also* effectively worked to 1e-3, but by formatting floats into a name with `f"{v:.3f}"`. The tolerance was a side-effect of a string format rather than a stated rule, so nothing tested it and nothing could change it.

> **Why this matters.** The previous implementation formatted floats into names with `f"{v:.3f}"` and parsed them back with `replace("m","-").replace("p",".")`. Values closer than 1e-3 collided into one id; mesh names containing "m" or "p" corrupted parsing; and the writer's grammar (`..._ref_X_np_Y_nd_Z`) never matched the reader's regex (`..._wd_.._wl_.._fs_..`), so mesh↔result linkage, duplicate detection and selection all silently failed. Structured fields remove the entire failure class.

## 5. Storage format — **SQLite, DECIDED**

`DATABASE_DEFINITION.md` specifies the entities but not the file format. **A library is one SQLite file.**

### 5.1 Shape

Scalar fields are **real typed columns**; geometry and result datasets are `BLOB`s.

**Geometry uses numpy's `.npy`, not STL.** An earlier draft said STL, inherited from the directory layout where the point was that a mesh could be opened in an external viewer. That is no longer a goal (spec 09 §H), and STL **cannot round-trip**: it is float32 and stores a soup of triangles rather than shared vertices, so face indices are lost and vertices re-deduplicate on read. Datasets use netCDF via the **scipy** engine (§5.3).

| Table | Holds |
|---|---|
| `library` | One row: `vessel_name`, `description`, `origin_description`, `probe_xy`, schema version |
| `base_shape` | One row: vertices, faces |
| `condition` | `id`, `transform`, decomposed `trim`/`heel`/`z_origin`, `application_point`, `probes`, `label` |
| `mesh` | `id`, `condition_id` → `condition`, vertices, faces, `is_XZ_symmetric`, `pct`, `iterations` |
| `result` | `id`, `condition_id`, `mesh_id` → `mesh`, physical settings, lid settings, dataset blob, provenance |

Non-negotiables:

- **`PRAGMA foreign_keys = ON`.** It is *off by default in SQLite*, which quietly turns the main reason for choosing it into decoration. Set it on every connection, and test that a dangling reference is actually refused.
- **`PRAGMA user_version`** carries the schema version from the first commit, before there is anything to migrate.
- **One transaction per user-visible operation.** Adding a result, deleting frequencies (§5.5), resolving a conflict — each is atomic or it did not happen.
- **WAL mode**, so a reader is not blocked by a long write.

### 5.2 Why, and what it costs

The previous implementation's storage failures were **integrity** failures: orphaned results, broken mesh↔result linkage, silently missing references. Engine-enforced foreign keys make several of those *unrepresentable* rather than merely tested-against, and §3's assembly key becomes a `WHERE` clause instead of hand-written traversal.

Against a **directory or zip**: two Windows facts (spec 07 §0) count against a tree of generated per-result filenames — case-insensitive paths and a 260-character limit. And with no export (spec 09 §H) the library file *is* the deliverable, so a layout optimised for human browsing buys nothing that the application does not already show better.

Against **HDF5**: it reintroduces a hand-maintained internal schema and in-place mutation of a live file — the conditions under which the previous version drifted — and offers no transactions, no referential integrity and no migration story.

Storage adds **no dependency**: `sqlite3` is in the standard library (spec 07 §1.2). The directory option would have needed a YAML library.

> **The cost is real: a broken library cannot be diagnosed in a text editor.** That is not a footnote — it makes `validate()` (§6) the *only* diagnostic there is, so it has to be genuinely good rather than a smoke test. Everything else inspectable comes from inside the application: the 3D view, the results table, the conflict list.

### 5.3 Trap: complex values in netCDF

netCDF has no complex type. Capytaine's force datasets are complex. Writing requires splitting into real/imaginary and reading requires re-merging — this is why `mafredo.hyddb1.create_from_capytaine` calls `merge_complex_values(xr.open_dataset(...))` while `create_from_capytaine_dataset` takes an already-merged in-memory dataset.

**Rule:** use Capytaine's `separate_complex_values` / `merge_complex_values` on the persistence boundary only. In memory, datasets stay complex. Cover with a save→load→compare round-trip test.

### 5.4 Write discipline

- Write a new result to a temporary file, then move into place; append to the manifest only after the move succeeds.
- Never mutate an existing result file. A recomputation with different settings is a **new** result with a new id (ADR-4).
- Deleting a mesh must be refused while any result references it, or must cascade explicitly. The previous implementation could orphan results because its reference lookup silently returned nothing.

### 5.5 Removing data — including individual frequencies

Per spec 09 §I.1, the user removes superseded data by any combination of **condition**, **mesh** and **frequency**.

**This is the primary way conflicts (§3.1) get resolved**, not a maintenance afterthought. Design it as a first-class workflow.

The frequency case is the one with consequences: **a stored result's frequency grid is mutable by deletion.** That does not contradict §5.4's "never mutate an existing result" rule, which exists to stop a *recomputation* being written over an old one — a result with frequencies removed is not a recomputation, it is the same solved data over a shorter grid, and spec 06 §6.4 already establishes that as a valid result.

Rules:

- **Whole frequencies only.** Removing part of a frequency's DOF/direction coverage is not offered — it would make the result ragged and unassemblable.
- **Deletion is a write like any other:** transactional, and the result's recorded grid updated with it.
- **Removing the last frequency removes the result.** An empty result is not a state to represent.
- **Preview the blast radius before applying:** which results and frequencies are affected, which keys stop being conflicted, and which become **incomplete** as a consequence. Resolving one problem by creating another, silently, is worse than the conflict.
- **Deletion is irreversible and the data was expensive.** Compare first (§3.2), confirm explicitly, and never offer a "resolve all conflicts automatically" action — that is the withdrawn rule of §3.1 wearing a different hat.

## 6. Validation

A `validate()` over the library reports, per entity, exactly which required fields are missing or inconsistent:

- every `condition_id` / `mesh_id` reference resolves;
- every mesh's `is_XZ_symmetric` agrees with its condition's heel;
- every condition's stored `application_point` equals the value re-derived from the base shape and transform (spec 01 §5.4.2);
- every condition's `probes` have the library's `probe_xy` in x/y, and transform to `z == 0` under that condition's `T` (spec 05 §2.2);
- every result's dataset carries `added_mass`, `radiation_damping` and/or `excitation_force`, with omega and — where forces are present — direction coordinates;
- every stored transform satisfies the spec 01 §6 invariants;
- no two conditions are within the 1e-3 dedup tolerance of each other (§4);
- **no assembly key is in conflict** — two results covering the same frequency (§3.1). Report per frequency, naming both results;
- every incomplete key is listed as incomplete, distinctly from conflicted (§3.3).

Validation returns a **structured list of findings**, not a boolean and not log text — the UI and the tests both consume it.

## 7. Open decisions collected

**None.** §1 field set, §3.1 **overlap is a conflict, never auto-merged**, §4 fixed 1e-3 tolerance, §5 **SQLite**, §5.5 frequency-level deletion.

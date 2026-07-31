# 11 — The Python API (read side)

> Split when the two packages became separate repositories. Sections 1, 2, 4
> and 7 appear in both, because each is an argument about the pair and does
> not survive being told in halves. The rest is divided by side.

## 1. One object

```python
from pylot_bem import Pylot, SolveSettings

d = Pylot.create_new("tanker.pylot", "tanker.stl", "stern, centerline, keel",
                     is_xz_symmetric=True, scale=1.0)
d.add_probe(0.0, 5.0)
d.add_probe(20.0, -5.0)

condition = d.create_condition(z_origin=-5.0)
mesh      = d.create_mesh(condition, pct=2.0)
result    = d.run_solve(mesh, SolveSettings(omegas=[0.4, 0.5, 0.6],
                                            wave_directions=[0, 90, 180]))
```

Three properties, each a decision:

**`Pylot` *is* a `Library`, by subclassing.** Not a wrapper around one. One file on disk has one class name, every read method is on the builder for free, and there is no delegation layer to keep in step. `Pylot.open()` and `Pylot.create()` are inherited unchanged and return a `Pylot`, which is what `Self` in the signatures buys.

**Flat, not navigable.** `d.create_mesh(condition)`, never `condition.create_mesh()`. The entities are frozen dataclasses that spec 02 §1 calls plain data, and giving them methods means giving them a live database connection — a mutable twin of every entity. One object carries the behaviour; the rest carry values.

**Entity or id, interchangeably.** `d.create_mesh(condition)` and `d.create_mesh("design")` are the same call. Ids are how the CLI and the application name things; objects are how a script holds them.

## 2. What the API is actually for

Not convenience. **Three derivations span the two packages**, and before this layer existed each caller reimplemented them:

| Derivation | Where it goes wrong |
|---|---|
| **The application point** is computed from *submerged* geometry, stored **vessel-local**, and converted **back** into diffraction space to solve | Passing the stored point straight to `solve()` puts the moment reference out by the draft. Silently — the numbers stay plausible |
| **`is_xz_symmetric`** follows from the base shape *and* the condition's heel | A half-vessel solve at a heeled condition. This is the exact defect ADR-4 records from the previous attempt |
| **The physical settings** must be the same numbers in the solve and in the stored metadata | A result recording a depth it was not computed at is unmatchable forever, and nothing shows why |

The third was live in this codebase until this spec was written. `solve(..., settings)` and `add_result(..., rho=, g=, water_depth=, forward_speed=)` took the physical conditions independently; the CLI and the end-to-end test passed matching values by discipline, not by construction. `Pylot.run_solve` takes **one** `SolveSettings`, feeds both, and cross-checks the returned dataset against it — the dataset carries `rho`, `g`, `water_depth` and `forward_speed` as its own coordinates, so a disagreement is detectable and is now an error.

**Density is now a fourth derivation, solved by removing it.** Results are exactly linear in water density (spec 04 §4, measured bitwise), so every solve runs at 1 t/m³ and the density is applied when a database is delivered. `SolveSettings` has no `rho` and `Result` has no `rho`: there is no field to be wrong in. The check that used to compare the requested density against the dataset's now compares the dataset against `SOLVE_RHO_SI`, which turns "stored per unit density" from a convention of the writing code into a property of the file.

`lid_mode` is the same shape of problem one level down: it is a pure function of `lid_z`, so it is a **property** on `SolveSettings` rather than a second argument. It was previously passed by the CLI as its own flag spelling — `"below"`, a value outside `LidMode`'s `Literal`, stored with nothing to catch it.


## 3. The read side

Reached the same way, as methods on the same object:

```python
from pylot_db import Library

with Library.open("tanker.pylot") as library:
    ranking   = library.select(z_origin=-4.0, heel=0.0, trim=0.0,
                               water_depth=inf, forward_speed=0.0)
    selection = library.deliver(ranking.best, rho=1.025)
    selection.hyddb                # a mafredo.Hyddb1
    selection.application_point    # vessel-local, with the user's offset applied
```

**`select` takes three scalars, not a pose.** It used to take the vessel's 4×4 world transform, because that is what a simulation has and spec 05 §2.2 shows the probe evaluation works on it directly. But the same section proves yaw and horizontal position cannot reach the answer, so of those sixteen numbers exactly three were used — and a signature that accepts thirteen it ignores invites the question the invariance already answers.

Two things fall out of the narrower type. A caller holding a transform now goes through `condition_from_global` explicitly, which puts the projection where it can be seen rather than inside `select`. And **the input became checkable**: `heel=1.5, trim=1.5` is refused for lying outside the unit disc, where an arbitrary matrix had no wrong value to detect.

`select`, `deliver`, `databases`, `assemble` and `validate` remain free functions in their own modules — that is where the reasoning lives and they take a library as their first argument anyway. The methods are **thin delegations**.

Making them so inverts a dependency: `storage` imports the three modules layered on top of it. The alternative was tried — name the types under `TYPE_CHECKING` and import inside each method body — and it does not work. Under PEP 649 an annotation is evaluated on demand in module globals, so a name that exists only for type checkers makes `inspect.signature()` raise `NameError`, on the one object every tool and every user introspects. `help()` degrades gracefully and hides it. Something has to give in a two-way dependency; the three modules name `Library` under `TYPE_CHECKING` instead, which costs them an unresolvable annotation on a parameter already called `library`.

**A plain `Library` reads what a `Pylot` wrote**, with no calculation stack installed. That is ADR-7, and it is asserted directly rather than assumed.


## 4. Units at the boundary

| | API | Boundary |
|---|---|---|
| Heel, trim | **slopes** | Degrees only in the CLI and the UI |
| Frequency | **omega** [rad/s] | Periods in seconds in the CLI and the UI |
| Density | **t/m³** | Not a solve input at all. Solves run at 1 t/m³; delivery scales |
| Wave direction | **degrees**, direction of travel | Radians inside the dataset, as Capytaine emits them |
| Length | **metres** | `scale` at mesh import — the only unit conversion in the system |

`Result.wave_directions` stored **radians** until this work, contradicting its own docstring, three files from where `to_hyddb1` did the identical conversion correctly. Nothing behavioural depended on it, which is why it survived — and the `pylot_db` fixture fed degrees in, so the round-trip test compared degrees with degrees and passed. The fixture now stores radians like Capytaine does.

> **A fixture that is easier than the real thing tests the fixture.** This is the same failure mode as the categorical dof coordinates found in Phase 5, and both were found only by a test that ran the real path.


## 7. Open questions

| Ref | Question | Recommendation |
|---|---|---|
| §1 | `create_new` takes a mesh **file**. Should it also take vertices and faces? | No — `Library.create` already does, and is inherited |
| §2 | `lid_mode` is now derived from `lid_z`, so the stored column is redundant | Drop the column at the next schema change; not worth one on its own |
| §5 | Should `progress` also report the frequency in rad/s, not just a count? | Probably, when the application says what it wants to display |
| §7.1 | **Wave directions cannot be added to a frequency that already has some** | See below — needs a decision before the UI offers "add a direction" |

### 7.1 A diffraction-only solve is not producible

`make_problems` always emits the six radiation problems, so every result from `pylot_bem` carries `has_radiation = True`. Two consequences, measured rather than reasoned:

- **You cannot extend a frequency with another wave direction.** Solving 0° and then 90° at the same omega conflicts on *both* quantities. The diffraction conflict is arguably wrong on its own terms — the two results cover different directions — but `Coverage` is keyed on frequency alone, and `_merge` concatenates diffraction on `omega`, so neither the detection nor the merge supports it. Adding a direction today means deleting that frequency and solving it again with the full set.
- **The complementary case is unreachable from the build side.** Spec 02 §3.1 blesses radiation from one result and diffraction from another at one frequency, and assembly implements it — but nothing in `pylot_bem` can produce a result without radiation. It is reachable only by handing a dataset to `Library.add_result` directly, which is what the `pylot_db` tests do.

Three ways out, none of them free:

1. **A `radiation=False` switch on `SolveSettings`**, making the complementary case producible and letting a user add directions cheaply. Smallest change; leaves the direction conflict as it is.
2. **Key `Coverage` on `(omega, direction)` for diffraction**, so different directions at one frequency are complementary rather than conflicting. Truer to the physics, and it means `_merge` has to combine on two dimensions.
3. **Neither** — declare the direction set fixed per frequency and have the UI say so. Cheapest, and defensible: re-solving six radiation problems is a fraction of a solve that is already minutes long.

Not decided. It matters for the application, which will want an "add a direction" action.

# 04 — Results and delivery

> Split from a single *Solver and results* document when the two packages became
> separate repositories. What is here is turning a solved dataset into a
> `mafredo.Hyddb1`. Producing that dataset is
> `pylot-bem`'s `docs/spec/04_solving.md`.

The dataset this starts from carries `added_mass`, `radiation_damping` and
`excitation_force` on an `omega` grid, with `wave_direction` in **radians** as
Capytaine emits it, stored **per unit density**.

## 7. Bridge to `mafredo.Hyddb1` — via `create_from_data`

**Status: the `mafredo` change has landed and is published.** **2026.7.1** on public PyPI carries `phase_origin` and `Hyddb1.create_from_data(...)`, and fixes the four defects in `mafredo_bug_report.md`. Pinned as `mafredo>=2026.7.1`.

### 7.1 Use `create_from_data`, not `create_from_capytaine_dataset`

```python
Hyddb1.create_from_data(omega, added_mass, damping,
                        directions, force_amps, force_phase_rad,
                        phase_origin=(-ap_diffraction[0], -ap_diffraction[1]))
```

**Why this is the right entry point here**, and not merely an alternative:

- **A database is assembled from several results** (spec 02 §3) — radiation from one, diffraction from another, bands from different meshes. There is no single `xarray.Dataset` to hand over. `create_from_capytaine_dataset` presumes one solver run; `create_from_data` takes the arrays our assembly already produces.
- **The conversion becomes ours and is testable.** Units, direction convention and phase extraction stop being implicit in a converter and become explicit lines with a test each.
- **`phase_origin` is a parameter of this call.** No post-construction attribute poking.

### 7.2 What we take on by using it — **all of it**

`set_data` stores the arrays as given. It applies **no unit conversion and no convention change**, where `create_from_capytaine_dataset` applied several. Every one of them now has to be done here:

| Quantity | Conversion `create_from_capytaine_dataset` applied | Now our job |
|---|---|---|
| `added_mass` | `× 1/1000` — kg → **mt** | Yes |
| `radiation_damping` | `× 1/1000` — N → **kN** | Yes |
| Force amplitude | `× 1/1000` — N → **kN** | Yes |
| Wave direction | `× 180/π` — rad → **degrees** | Yes |
| Force amplitude / phase | `abs(...)` and `angle(...)` of the complex `excitation_force` | Yes |
| DOF names → 0…5 | `dof_names_to_numbers` | Yes — order is surge, sway, heave, roll, pitch, yaw |

> **Forgetting a factor of 1000 produces a database that is wrong by a factor of 1000 and looks entirely plausible.** Test each row of this table against `create_from_capytaine_dataset` on a single-result fixture: both routes must produce the same `Hyddb1`. That equivalence test is the whole safety net for this section, and it is cheap.

### 7.3 Array layout — one residual trap

Required layouts (`mafredo` 2026.7.1):

| Argument | Shape |
|---|---|
| `added_mass`, `damping` | `(n_omega, 6, 6)` |
| `force_amps`, `force_phase_rad` | `(6, n_omega, n_direction)` |

2026.7.1 fixed the docstring that documented the force arrays transposed, and replaced the bare `assert`s with `ValueError` naming both the expected layout and the actual shape.

**What remains, and is inherent:** the check compares *lengths*, so **a grid with as many frequencies as directions passes silently with the axes swapped**. Twelve frequencies and twelve directions at 30° spacing is an ordinary case, and the resulting database is wrong by whatever the transpose does to it.

Two cheap defences, both ours:

- **Assert the shape at our call site** before calling, with the layout named.
- **Make at least one fixture use unequal counts** — e.g. 12 frequencies, 36 directions — so a transposition cannot hide behind a square grid.

### 7.4 Wave-direction convention — **DECIDED: going to**

`wave_direction` is the direction the wave **travels toward**, not where it comes from. Capytaine's own statement is authoritative and confirmed: *"A wave direction of 0 rad corresponds to a wave propagating along the x-axis from x = −∞ to x = +∞"* (`docs/user_manual/problem_setup.rst`, v2.3.1).

**Conversion is therefore `× 180/π` and nothing else** — no 180° offset. This matches what `Rao.create_from_capytaine_wave_force_dataset` already does, so the existing converter is correct and the equivalence test of §7.2 covers this line too.

> **`mafredo`'s `set_data` docstring is wrong**, describing directions as *"[degrees, coming from]"*. Reported (see `mafredo_bug_report.md` §4). It is a documentation defect only — no stored data is affected — but it is the one statement of the convention a user of `create_from_data` would ever read, so do not take it as the reference.

**Write the convention down where the arrays are built**, and keep test 8 as a regression guard. It is cheap, and a 180° error would be silent and physically plausible.

### 7.5 `phase_origin` is stored, not applied

`mafredo` carries `phase_origin` through `copy`, `save_as`, `to_dict` / `from_dict` and `create_from`, and exposes it as a property. **Nothing inside `mafredo` uses it to shift a phase.** Force RAOs remain expressed about the phase origin; the application point is where forces and moments are applied.

So the offset is **metadata for the consumer**. `dave-dynamics` must apply it when forming moments (spec 05 §4). Do not assume a database is "corrected" because the field is populated — and cover that expectation with the acceptance test below, which is now a test of *our* arithmetic rather than of mafredo's.

### 7.6 Self-check

`set_data` calls `_check_dimensions()` as of 2026.7.1, and it **raises** rather than warning — so the malformed-input hazard of spec 07 §3.5 does not arise on this path at all.

That check runs *after* the arrays are accepted, though, and cannot see a square-grid transposition (§7.3). Validate shapes at our call site anyway: we build these arrays, so a mismatch is our bug and the error should name our variable, not `mafredo`'s.

This is the **only** supported route from solver output to runtime. No intermediate `.dhyd` export step, no external converter.

## 8. Symmetry

Two distinct, independent optimisations — do not conflate them:

1. **Geometric.** `ReflectionSymmetricMesh` (spec 03) makes the BEM solve cheaper for an XZ-symmetric body. Transparent to the results.
2. **Wave-direction.** For an XZ-symmetric body, results at `−θ` mirror those at `+θ`, so only half the directions need solving. `Hyddb1` supports this via its `symmetry` property and `expand360_using_symmetry()`.

**DECIDED: exploit (2), by expanding on delivery.** The condition this section set has been met — the full-direction path is verified, and `test_end_to_end.py` now contains exactly the comparison it asked for: a symmetric box solved over 0–180 and expanded matches the same box solved over the full circle to **0.000%**, at every direction and both quantities.

Validity is checked, not assumed: the expansion happens only when the **floating body** is symmetric — the hull declared symmetric *and* `heel == 0`, the same derivation that decides the mesh half-cut — and only when the stored directions actually lie within 0–180.

**It is not optional, given that the interface defaults to 0–180 for a symmetric mesh (spec 09 §E).** A half-circle database delivered as-is does not refuse a heading past 180: mafredo interpolates straight across the unsolved half and returns a confident, wrong number. Measured on the tanker fixture — 431 kN of sway at beam seas from port where starboard gave 64 000, with nothing to indicate anything was amiss. That is the failure mode this project exists to remove, so the default and the expansion ship together or not at all.

**Expanded eagerly, not by setting `Hyddb1.symmetry` and letting mafredo expand on demand.** Its lazy path is order-sensitive: requesting a direction past 180 first grows the direction grid with interpolated values, and `expand360_using_symmetry()` afterwards mirrors that corrupted grid. Expanding once, in `to_hyddb1`, means every database handed out covers the whole circle and carries `Symmetry.No` whatever is done to it next.


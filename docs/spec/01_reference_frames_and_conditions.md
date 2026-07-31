# 01 — Reference frames and floating conditions

> **This is the foundation document.** Every other spec depends on it. The single structural fault in the previous implementation was a confusion in this layer. Agree this before writing code.

## 1. The three spaces

All frames are **right-handed with z upwards**.

| Space | Definition | Role |
|---|---|---|
| **Vessel bound reference system** (local) | The frame the base shape is defined in. Origin typically *stern, centerline, keel*. | The vessel's own geometry. Independent of how it floats. |
| **Diffraction model space** | The world the diffraction solver works in. **Waterplane at z = 0.** | Where meshes are built and Capytaine solves. |
| **Dynamic simulation space** | Where the results are ultimately applied (DAVE). | Out of scope; see spec 05 for the interface only. |

The placement of the vessel bound reference system *inside* the diffraction model space is exactly what a **floating condition** describes.

## 2. The placement rule

Of the 6 DOF locating the vessel frame in diffraction space, **three are fixed by convention**:

1. The **X axis** of the vessel reference system lies in the **XZ plane** of diffraction space → no yaw.
2. The **origin** of the vessel reference system is at **x = 0 and y = 0** → no horizontal translation.

The remaining three DOF are the physically meaningful ones: **z_origin, heel and trim**.

*Why this is legitimate:* in simulation space the vessel may sit anywhere with any heading, but it always floats at the same draft/heel/trim. Horizontal position only affects the wave phase shift and heading only affects the incoming wave angle — **both are corrected by the simulator**, not baked into the hydrodynamics.

> This is the formal justification for treating horizontal translation and yaw as irrelevant to condition identity. The previous design reached the same conclusion by intuition but then labelled the stored result "global", which was self-contradictory. Here it is a stated convention with a reason.

## 3. The floating condition

**Definition.** A floating condition *is* the 4×4 transform of the vessel bound reference system into diffraction model space, constrained to:

- x translation = 0
- y translation = 0
- zero rotation about global z

It is stored as the **4×4 matrix**. The scalars (z_origin, heel, trim) are a *view* of it, not the stored form.

### 3.1 Canonical construction

Port `pylot/transformations.py` as the reference implementation, with the parameter renamed per §3.5.

```python
def transform(trim: float, heel: float, z_origin: float) -> np.ndarray:
    ux = np.array([np.sqrt(1 - trim**2), 0.0, -trim])      # y-component 0
    uy_x = -heel * trim / ux[0]                            # from ux . uy == 0
    uy_y = np.sqrt(1 - uy_x**2 - heel**2)                  # unit length
    uy = np.array([uy_x, uy_y, -heel])
    uz = np.cross(ux, uy)                                  # right-handed
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2] = ux, uy, uz
    T[:3, 3] = [0, 0, z_origin]
    return T
```

The rotation columns are the diffraction-space directions of the vessel's local unit axes.

### 3.2 Decomposition is arithmetic, not trigonometry

```python
trim     = -T[2, 0]
heel     = -T[2, 1]
z_origin =  T[2, 3]
```

No `arctan`, no Euler-angle ordering, no gimbal ambiguity. **This removes an entire class of bug** that the previous implementation was exposed to (it read `parent.rotation` as xyz-Euler degrees and reassembled matrices by hand).

### 3.3 trim and heel are SLOPES, not angles

> **Critical.** `trim` and `heel` are the *drop in z over the unit length* of the respective axis — dimensionless. The previous implementation used **degrees**. Any inherited value must be converted, never copied.

Relation to an angle: `slope = tan(angle)`, so `angle = arctan(slope)`. For small angles they coincide numerically in radians, which makes silent unit errors plausible — hence explicit naming and validation.

**Naming rule:** any variable holding these carries the suffix `_slope`, or the type carries it (`FloatingCondition.trim` is documented as a slope). Never name a slope `trim_deg`.

### 3.4 Domain limits (must be validated)

The construction is only real-valued when:

- `abs(trim) < 1`
- `uy_x**2 + heel**2 <= 1`, where `uy_x = -heel*trim/sqrt(1-trim**2)`

**The second condition is just the unit disc.** Expanding it:

```
uy_x² + heel²  =  heel²·trim²/(1-trim²) + heel²
              =  heel²·[trim² + (1-trim²)]/(1-trim²)
              =  heel²/(1-trim²)   ≤ 1
              ⇔  trim² + heel² ≤ 1
```

So **the domain is `trim² + heel² ≤ 1`**, minus the single excluded edge `abs(trim) == 1` (which puts a zero in the denominator of `uy_x`). Validate it in that form — it is easier to state, easier to display in a UI, and easier to reason about.

> **A useful consequence.** Row 2 of any proper rotation matrix is a unit vector, so `trim² + heel² ≤ 1` holds automatically for a condition read off a real vessel pose. `condition_from_global()` therefore cannot produce an out-of-domain condition — the only exception being a vessel pitched to exactly vertical, where `abs(trim) == 1`.

Outside the domain, `np.sqrt` yields `nan` and silently produces a corrupt matrix. **Validate on construction and raise**, before anything is computed rather than after.

> **The boundary is admitted, and needs care.** At `trim² + heel² == 1` exactly, `1 - uy_x² - heel²` is mathematically zero but can round *negative*, so `sqrt` would return `nan` on a condition that passed every check. Clamp at zero. A test covers `(trim, heel) = (0.6, 0.8)`, where the sum is exactly 1.

`decompose()` additionally rejects matrices with `T[1,0] != 0` or non-zero x/y translation — keep that guard. Its tolerance is a **numerical-noise** tolerance (1e-9), deliberately *not* the 1e-3 used to decide whether two conditions are the same condition (spec 02 §4). Sharing one constant between them would let a genuinely yawed matrix decompose without complaint.

### 3.5 **DECIDED** — the parameter is named `z_origin`

`z_origin` is the **z-coordinate of the vessel reference origin in diffraction space** — negative when the origin sits below the waterplane (the pylot example uses `-4`).

It is *not* the colloquial naval "draft" (depth of the keel below the waterline, positive). If the vessel origin is at the keel these differ only in sign; if it is not, they differ entirely. An earlier DEV012 note defined draft as "lowest point of the mesh relative to water-level", which is a **third** meaning.

**Rule:** the transform parameter, the stored field and every signature use `z_origin`. Where a colloquial draft is wanted for display, compute it from geometry and name it `draft` — never conflate the two, and never accept `draft` as an input to `transform()`.

## 4. Symmetry is a property of the *condition*, not just the shape

A calculation mesh may use XZ reflection symmetry (halving solve cost) **only if both**:

- the base shape is XZ symmetric, **and**
- `heel == 0`

Rotation about y (trim) preserves the y ↔ −y mirror; rotation about x (heel) destroys it. Therefore:

```
CalculationMesh.is_XZ_symmetric = base_shape.is_XZ_symmetric and (heel == 0)
```

This must be **derived, never user-set**. The previous implementation exposed the mesh half-cut and the solver symmetry flag as two independent settings with no consistency check — a half-vessel solve with an asymmetric condition is silently wrong.

## 5. Phase origin vs application point — the central disambiguation

The previous design had a single "POA" serving both roles, and translated the solver mesh by `−POA` to place it. **That moves the phase origin.** This section replaces that entirely.

### 5.1 Phase origin — fixed by construction

> From `DATABASE_DEFINITION.md`, Appendix: *changing the rotation center does not change the phase origin; the phase origin is at the 0,0,0 of the mesh.*

The calculation mesh is expressed in diffraction space, so:

**The phase origin is the diffraction space origin `(0, 0, 0)` — a point on the waterplane at the vessel frame's x = 0, y = 0.**

It is **not** a free parameter and **must not** be moved. In vessel-local coordinates it is derived:

```python
phase_origin_local = -R.T @ t          # R = T[:3,:3], t = T[:3,3]
# zero heel/trim:  = (0, 0, -z_origin)
```

> **Only (x, y) is meaningful.** Wave phase is a function of horizontal position; the z-coordinate of the phase origin carries no information and must never be used, compared, or presented. Everywhere the phase origin appears — storage, the mafredo field of §5.4.1, tests, UI — it is a **2-vector `(x, y)`**. Carrying a third component invites exactly the kind of accidental use this section exists to prevent.

**Consequence (the corrected rule):** never translate the calculation mesh to place a point at the origin. The mesh position in diffraction space is fully determined by the floating condition. The previous `mesh_translation = −candidate_poa` step is deleted.

### 5.2 Application point — a free, explicit choice

The point about which **moments** are taken and the rotational DOF are defined. Passed to Capytaine as:

```python
cpt.rigid_body_dofs(rotation_center=application_point)
```

It affects added mass, damping and moment RAOs in the rotational modes. It does **not** affect force RAO phases.

`DATABASE_DEFINITION.md` requires it be stored with the database ("application point for forces and moment").

### 5.3 The two are independent

| | Phase origin | Application point |
|---|---|---|
| Determined by | The floating condition (always diffraction `(0,0,0)`) | User / project choice |
| Free to vary? | **No** | Yes |
| Affects | Phase of all RAOs | Moment terms, rotational added mass & damping |
| Moves the mesh? | Never | Never |
| Stored as | Derived, `(x, y)` only | Field on the **FloatingCondition** (§5.4.3) |

`pylot/capytaine_and_pymeshup.py` demonstrates exactly this: two runners differing **only** in `rotation_center` ((0,0,0) vs (5,0,0)) are compared, isolating its effect.

### 5.4 The application point — **DECIDED**

Four rulings, which together remove this from the user's hands entirely.

#### 5.4.1 `mafredo` must learn that the two points differ — *upstream work*

`Hyddb1` currently **assumes the phase origin coincides with the force application point**. That assumption is false in this design and cannot be worked around downstream.

**Required change to mafredo:** add the **`(x, y)` position of the phase origin relative to the force application point** to `Hyddb1`, and apply it wherever phase is evaluated.

> **This has landed.** `mafredo` **2026.7.0** exposes `phase_origin` — *"phase origin relative to the force application point [m,m]"* — and passes it through `copy`, `save_as`, `to_dict`/`from_dict` and `create_from`. It is **carried, not applied**: nothing in `mafredo` shifts a phase by it, so the consumer must (spec 04 §7.5).
>
> Backwards compatibility: existing databases have the two points coincident, so the new field must **default to `(0, 0)`** and leave current behaviour bit-identical. This is a compatibility requirement for *existing saved data*, which ownership does not waive.

#### 5.4.2 It is derived, not specified

**The user does not supply an application point.** It is computed from the geometry:

> Take the **bounds of the submerged volume** (`pymeshup` `Volume.bounds`), evaluated **after `cut_at_waterline()` and before `cut_at_xz()`**.

The ordering is load-bearing. Before the waterline cut, the bounds cover dry structure that has no bearing on the hydrodynamics; after the XZ cut, the y-bounds describe half a vessel and the point would land off centreline for every symmetric hull.

**The point is the centre of that bounding box, in all three axes** — **DECIDED**. z is the bounds centre, i.e. mid-draft, not the waterplane.

```python
lo, hi = submerged_bounds            # after cut_at_waterline, before cut_at_xz
application_point = (lo + hi) / 2    # diffraction space; stored vessel-local (§5.4.4)

if base.is_XZ_symmetric and heel == 0:
    application_point[1] = 0.0       # exactly, whatever the bounds say
```

**y is forced to exactly zero when symmetry applies — DECIDED.** A hull the user declared symmetric, floating without heel, is symmetric *by definition*; an offset in the bounds is an artefact of how the surface was modelled, not a moment reference. The tanker fixture is out by 2 mm on a 58 m beam. The condition is the same one that governs the mesh half-cut (§4), so the mesh that is cut in half and the point its moments are taken about always agree.

Consequences to keep in mind:

- **Mind which frame you are reading it in.** The centre is computed in *diffraction* space, where its z is negative — mid-draft, below the waterplane. It is **stored vessel-local** (§5.4.4), where the sign depends entirely on the origin convention: for the usual keel origin it comes out **positive**, roughly half the draft above the keel. An earlier draft of this bullet claimed a positive z indicated a bug, which would have flagged every correct value for a keel-origin vessel. The sanity check is on the *diffraction*-space value, not the stored one.
- **It moves with the condition.** Deeper draft, deeper application point. That is intended: it is a property of the submerged geometry, so it is a pure function of the base shape and the transform and cannot disagree with them.
- **The phase origin does not follow it.** The phase origin stays at diffraction `(0, 0)` (§5.1). The offset between them is what `mafredo`'s `phase_origin` carries (§5.4.1).
- It **changes rotational added mass** relative to a waterplane-referenced point, and the difference is real, not a convention artefact. Every fixture must be generated against this choice.

#### 5.4.3 One application point per condition — stored on the condition

Every result assembled into a single hydrodynamic database must share an application point, and assembly keys on `condition_id` (spec 02 §3). Since the point is derived from the submerged geometry, it is a **function of the floating condition**.

**Therefore it is a field of `FloatingCondition`, not of `Result`.** Storing it per-result would allow a database to be assembled from results with inconsistent moment references — a defect that could not be detected after the fact.

#### 5.4.4 Stored in vessel coordinates

The stored representation is **vessel-local**. Convert to diffraction space with `T` at solve time to pass as `rotation_center`, and back through `T⁻¹` when handing it to the runtime (spec 05 §3).

Vessel-local is the only representation comparable across conditions, and it is the frame the runtime and the user both work in. Do not store the diffraction-space value as well — it is `T` applied to a stored number, and a second copy is a second thing that can disagree.

## 6. Invariants — assert these in tests

1. `decompose(transform(t, h, d)) == (t, h, d)` — round trip, both directions.
2. `R.T @ R == I` and `det(R) == +1`.
3. `T @ [1,0,0,0]` has zero y-component; `T @ [0,1,0,0]` has z-component `−heel`; `T @ [1,0,0,0]` has z-component `−trim`.
4. `T @ [0,0,0,1]` equals `[0, 0, z_origin]`.
5. Out-of-domain `trim`/`heel` raise, and never return a matrix containing `nan`.
6. `is_XZ_symmetric` is `False` whenever `heel != 0`, regardless of the base shape.
7. Phase origin `(x, y)` in vessel coordinates equals the first two components of `-R.T @ t`, and is unchanged by any change to the application point.
8. A condition built from a DAVE frame pose, then decomposed, reproduces the same z_origin/heel/trim after any pure yaw or horizontal translation of that frame (invariance property).
9. The derived application point is symmetric in y (i.e. `y == 0`) for any XZ-symmetric base shape at `heel == 0`.
10. Round-tripping the stored vessel-local application point through `T` and `T⁻¹` returns it exactly.

## 7. Presentation — **DECIDED**

**The UI presents heel and trim in degrees.** Storage, every API signature and every stored field remain **slopes** (§3.3).

Conversion happens in the presentation layer only, at the last possible moment:

```python
degrees = np.degrees(np.arctan(slope))
```

**Rule:** no value in degrees may cross an API boundary or be written to storage. A UI-layer variable holding degrees carries a `_deg` suffix so the two can never be assigned to one another unnoticed — this is the exact confusion that made the previous implementation's inherited values unusable.

## 8. Decisions still open

**None.** Every decision in this specification is closed — which matters more here than elsewhere: this is the layer the previous attempt left unpinned, and every other document assumes it.

# 05 — Matching and runtime

Ranks the stored conditions against a vessel's current state, and delivers the chosen one to dave-dynamics.

> **Note on §1 vs §2 — REVISED.** An earlier version of this document had selection take the vessel's 4×4 global transform `G` directly, on the grounds that the probe evaluation of §2.2 works on the frame and §1 was therefore an unnecessary detour.
>
> That was the wrong conclusion from a correct observation. §2.2's invariance means `G` contributes **exactly three numbers** to a match, so a signature taking `G` accepts sixteen and ignores thirteen — which raises the very question the invariance answers ("does my heading matter?"). `select` takes `z_origin`, `heel` and `trim`.
>
> §1 is unchanged and is now the documented bridge: a caller holding `G` projects it with `condition_from_global()` and passes what comes out. §2.2 is still what makes that projection lossless, and it is still evaluated on a transform internally — the invariance is a property of the arithmetic, not of the signature.
>
> A second reason, only visible once the scalars are the interface: **three slopes can be validated and an arbitrary transform cannot.** `heel=1.5, trim=1.5` is now refused for being outside the unit disc; as a matrix it had no wrong value.

## 1. From a DAVE frame pose to a floating condition

`DATABASE_DEFINITION.md` points at `pylot/transformations.py` for this. The derivation:

Given a global transform `G` (vessel-local → world), the floating condition is `G` with yaw and horizontal translation removed. Those three quantities can be read **directly off `G`**:

```python
def condition_from_global(G):
    trim     = -G[2, 0]
    heel     = -G[2, 1]
    z_origin =  G[2, 3]
    return transform(trim, heel, z_origin)   # rebuilt with zero yaw, zero x/y
```

### Why this is exact, not approximate

Row 2 of the matrix is **invariant under yaw** and under horizontal translation:

- Applying a yaw `Rz(ψ)` in world gives `(Rz @ G)[2, j] = G[2, j]`, because row 2 of `Rz` is `[0, 0, 1]`.
- Adding `[dx, dy, 0]` to the translation leaves `G[2, 3]` unchanged.

So the same three entries used by `decompose()` yield the correct trim, heel and z_origin for **any** vessel heading or position. Rebuilding through `transform()` then re-imposes the canonical form by construction.

> This makes "matching is invariant to horizontal translation and yaw" an **exact algebraic property**, not a modelling assumption. The previous implementation attempted the same thing by zeroing x/y in an ad-hoc helper and reading Euler-degree rotations, without an invariance guarantee.

## 2. Hard filters, then score

### 2.1 Hard filters — applied before any scoring

A candidate is **excluded** unless it matches on:

- `water_depth`
- `forward_speed`

These are physical boundary conditions, not preferences: a result computed at a different forward speed is not a worse match, it is an **invalid** one. Compare with tolerance, exclude on mismatch.

> **Water density was a third of these and is not any more.** Results are stored per unit density and scaled when a database is delivered (spec 04 §4), so every database serves every density — there is nothing to exclude on. It moved to `deliver`, where it is a required argument. Before this, a library solved for salt water was invisible to a fresh-water simulation.

> The previous implementation folded these into an additive penalty and always returned a "best" candidate, so a mismatched result could be selected. Filters must be filters.

### 2.2 Scoring the survivors — **surface probes**

Per `MATCHING.md`. This supersedes the geometric-property scoring previously proposed here.

**The idea.** A floating condition defines a set of points in the vessel reference system that, *in that condition*, lie exactly on the waterplane. These are the **surface probes**. To score a candidate, place its probes using the vessel's actual pose and read their z:

```python
error_i = (G @ [*probe_i, 1.0])[2]      # metres, signed. G = vessel-local -> world
```

`MATCHING.md` writes this as `frame.to_glob_position(...)[2]` against a DAVE `Frame`. **The interface here is the 4×4 global transform `G`, not a DAVE object** — `pylot_db` must not import DAVE (spec 07 §4). A DAVE caller supplies `G` from its frame; a standalone caller builds one from `transform()`. Same arithmetic, no dependency.

If the vessel floats exactly as the condition describes, every probe reads **exactly zero**.

#### Why this is the right metric

- **One physical unit.** Every term is a vertical distance in metres. The weighting problem disappears — there is nothing to weight, and no `[DECIDE]` left on the scoring function.
- **It weights itself.** A given heel error produces a large probe error at a wide beam and a small one at a narrow one. Attitude and draft errors combine on the scale that actually matters: how far the hull is from where the water is.
- **Yaw and horizontal invariance is automatic.** Only the *z* of a global position is read, and neither yaw nor horizontal translation affects it. §1's invariance property is obtained for free rather than being imposed.
- **It needs no geometry at runtime.** No transform of the base shape, no waterline cut, no mesh. Probes are stored numbers and the evaluation is a matrix-vector product per probe. This is what makes the retrieval package independent of the meshing stack (spec 07 §4).
- **Interpretable.** "Best match is 8 cm out at the bow" is a sentence a user can act on. A weighted sum of normalised volume and area differences is not.

#### Score

```python
score = sqrt(mean(error_i**2))       # RMS probe error, metres — lower is better
```

Report `max(abs(error_i))` and the worst probe alongside it; the maximum is what a user diagnoses with, the RMS is what ranks.

#### Defining the probes

- Probe **(x, y)** positions are stored **once per library**, next to the base shape (spec 02 §1). Default: the corners of the base shape's bounding box. **The user may edit them at any time.**
- Probe **z** is computed **per condition** at condition-creation time and stored with it as full `(x, y, z)` triples (spec 02 §1).

The z that puts a probe on the waterplane follows directly from the transform — no geometry, no iteration:

```python
# diffraction z of a local point must be 0:  R[2,:] @ p + t_z == 0
z = -(R[2, 0] * x + R[2, 1] * y + t_z) / R[2, 2]
```

`R[2,2] > 0` throughout the valid domain (spec 01 §3.4), so this never divides by zero for a valid condition.

> **Editing probe (x, y) invalidates every stored probe z.** They are recomputed for all conditions from their transforms — cheap, and pure arithmetic. Make it one function and call it on every edit; a library holding probes from two different (x, y) sets would rank conditions against inconsistent references and could not be detected afterwards.

Bounding-box corners give four distinct (x, y) — enough to resolve draft, heel and trim, and spread as widely as the hull allows, which maximises sensitivity. Users override where the corners are unrepresentative: a barge with a raked bow, or a semi-submersible whose bounding box corners sit in open water.

### 2.3 No acceptance threshold — **DECIDED**

An earlier draft proposed an acceptance threshold in metres, with a `[DECIDE]` on its default. **There is no threshold.** Ranking is complete on its own: the survivors of §2.1 are returned **sorted ascending by RMS probe error**, and choosing among them is the caller's business.

Why this is right rather than merely simpler:

- **There is no defensible default.** Whether 8 cm of probe error is acceptable depends on the vessel, the sea state and what the answer is for. A number invented here would be obeyed as if it meant something.
- **The score is already interpretable** — metres of distance from the water surface. A user reading "0.08 m" needs no pass/fail band to act on it.
- **The UI ranks; it does not judge** (spec 09 §J). The match view lists every candidate sorted by error and lets the user pick.

> **Consequence for the deferred DAVE runtime.** Spec 06 §10.2 wants a model warning on a poor match, and §4.2 below wants a failed selection to warn rather than raise. Neither has a threshold to test against any more. **Decide that when DAVE integration is taken up**, in the context of a real caller — that is the only place a threshold could be chosen honestly, and the choice does not block anything now. What remains unconditional: an *empty* candidate list after the hard filters is still a failure, and is still reported as data (§3).

## 3. Interface — DAVE-free

Selection is a **plain function** in `pylot_db`:

```python
select(library, *, z_origin, heel=0.0, trim=0.0, water_depth, forward_speed) -> Ranking
deliver(library, candidate, *, rho, offset=(0,0,0)) -> Selection
```

| In | Notes |
|---|---|
| `library` | Opened library. Also available as `library.select(...)` |
| `z_origin`, `heel`, `trim` | How the vessel is floating. **Slopes**, not degrees. The whole of what a match depends on |
| `water_depth`, `forward_speed` | Hard filters (§2.1) |
| `rho` | Water density [t/m³]. **Not a filter** — results are stored per unit density and scaled here (spec 04 §4), so it selects nothing and scales everything. Required, because a default would hand back a database wrong by 2.5% |
| `offset` | User alignment correction (§3.1). On `deliver`, not `select` — it does not affect the ranking |

A caller holding a 4×4 goes through §1:

```python
ranking = library.select(**decompose(condition_from_global(G))._asdict(),
                         water_depth=..., forward_speed=...)
```

Nothing here imports DAVE (spec 07 §4). `condition_from_global` takes a plain matrix; a DAVE caller supplies one from its frame.

| Out — `Ranking` | Notes |
|---|---|
| **Candidates** | Every survivor of §2.1, **sorted ascending by RMS probe error**. Per candidate: condition, RMS error, max error, worst probe, per-probe signed errors |
| **Empty reason** | When nothing survives the filters — data, not an exception |
| *Per candidate, on demand* | The assembled `Hyddb1` (spec 04 §7) and the application point, vessel-local with `offset` applied (spec 01 §5.4.4) |

> **Build the `Hyddb1` lazily.** The match view lists every candidate and the user opens one; assembling a database for each row would make browsing expensive for no benefit. Ranking is arithmetic on stored numbers — keep it that way, and materialise only what is selected.

### 3.2 Conflicted and incomplete candidates are ranked, not hidden

A candidate condition whose assembly key is **conflicted** (spec 02 §3.1) or **incomplete** (§3.3) cannot produce a database. It still appears in the ranking, at its true position, **marked unusable with the reason**.

Silently dropping it would be the worse behaviour: the user would see their closest condition missing and conclude it does not exist, when in fact it exists and needs ten seconds of clean-up. Rank it, say why it cannot be used, and — in the standalone application — link to the clean-up (spec 09 §H).

`pylot_db` therefore needs to *detect* a conflict, which is a query over stored frequency coverage. It never *resolves* one; resolution is a write, and the read package does not write.

No DAVE types cross this boundary in either direction. That is what keeps `pylot_db` installable without the DAVE stack, and it is what lets the standalone UI (spec 06) exercise the whole read path with no DAVE present.

### 3.1 Application point and the user offset stay separate

The `offset` is a **user alignment correction** for when the vessel model and the library used inconsistent origins. It is *not* the application point.

**Effective point = stored application point, corrected by the user offset.** Never assign one to the other.

> The previous implementation wrote the selected POA directly into the node's `offset`, destroying any correction the user had entered and making the two indistinguishable afterwards.

## 4. Runtime integration — **deferred**

> DAVE integration is postponed (spec 06). This section records the target so the interface above is not designed into a corner; **build nothing here yet.**

`dave_dynamics.frequency_domain.prepare_for_fd` will consume the top of a `Ranking`. Requirements:

1. Selection happens **once** per node per run; the result is reused.
2. A failed selection **skips that node with a clear warning** — it must not raise into the middle of a simulation setup, and must not silently apply a wrong database.
3. No file-format branching by extension at runtime. Selection hands over a `Hyddb1` object.
4. **Automatic selection needs an acceptance rule**, which §2.3 deliberately does not define. This is the caller that needs one; decide it here, with a real vessel in view.

*Deferred:* how the new node and `WaveInteraction1` coexist. The DEV012 integration note proposes a shared base class. Revisit when DAVE integration is taken up — it cannot be decided usefully in the abstract.

## 5. Tests

1. **Invariance:** a frame yawed and moved horizontally yields an identical floating condition (§1) — exact equality, not tolerance.
2. **Hard filters:** a candidate differing only in `forward_speed` is never selected, even when it is the sole candidate.
3. **Ordering:** across a fixture library spanning `z_origin` values, the nearest condition ranks first — and the whole list is sorted ascending, not merely correct at the top.
4. **No candidate is dropped.** Every survivor of the hard filters appears in the ranking; nothing is filtered by score.
4a. **Exact match reads zero.** A vessel posed at exactly a stored condition gives every probe error `== 0` to numerical tolerance — and still does after any yaw or horizontal translation of the frame.
4b. **Probe z derivation:** for every stored condition, transforming its probes by `T` gives `z == 0` in diffraction space.
4c. **Probe (x, y) edit:** changing the library probes recomputes z for all conditions; no condition retains a stale probe.
4d. **Sensitivity:** a heel error produces a larger probe error on a wide hull than on a narrow one (the self-weighting property of §2.2).
5. **Empty library / all filtered out:** returns an empty ranking carrying its reason; does not raise.
6. **Application point:** the value obtained for a candidate equals that condition's stored point with the user offset applied — and the user offset survives selection.
7. **End to end:** a fixture library plus a target `G` produces a `Hyddb1` whose coefficients match the directly-solved reference.
8. **No DAVE:** the whole of §2–3 runs with DAVE not installed (spec 07 §4).

All of these are written against a plain `(4,4)` matrix. None needs DAVE, and none should be written so that it would.

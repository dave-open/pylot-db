# 00 — Scope and terminology

## 1. Terminology (authoritative)

Taken verbatim in meaning from `DATABASE_DEFINITION.md`. These terms replace the previous vocabulary; use them exclusively in code, docs, UI and tests.

| Term | Definition |
|---|---|
| **Hydrodynamic database** | One *complete* set of added mass, damping and force RAOs for a **single** vessel condition. |
| **Floating condition** | The way a vessel floats: `z_origin`, heel and trim. Formally a 4×4 transform — see spec 01. Also owns the derived **application point** (spec 01 §5.4.3) and the **surface probes** (spec 05 §2.2). |
| **Surface probe** | A point in vessel coordinates that lies on the waterplane in a given floating condition. Matching scores a candidate by how far its probes are from the water surface in the model. See spec 05 §2.2. |
| **Library** | A collection of information from which hydrodynamic databases can be produced. Spans multiple conditions, tied to a **single vessel**. |
| **Vessel** | An object that can attract hydrodynamic loads. May be a ship or a fully submerged structure. |
| **Base shape** | The geometry of the volume representing the vessel. A mesh defined in the local (vessel) reference frame. There is exactly **one** per library. |
| **Calculation mesh** | A solver-ready mesh produced from the base shape at a given floating condition and grid density. Previously called "grid". |
| **Result** | The output of one solver run: for one calculation mesh, at one water depth / density / forward speed. |
| **Conflict** | Two results covering the **same frequency** for the same physical situation. Only one can be correct, so no database is produced until the user removes one. Never resolved automatically — see spec 02 §3.1. |

### Terminology deliberately retired

| Old term | Why it goes | Replacement |
|---|---|---|
| "case" / `case_id` | Encoded parameters into a parsed string; the parser and writer drifted apart | `Result` with structured fields and an explicit ID |
| "candidate" / "candidate mesh" | Conflated *mesh*, *condition* and *result* | `FloatingCondition` + `CalculationMesh` + `Result` |
| "POA" (single value) | Conflated the phase origin with the force/moment application point | `phase_origin` and `application_point` — see spec 01 §5 |
| "database" (meaning the whole file) | Clashes with the established meaning above | `Library` |

> The word **database** keeps its existing meaning (one condition's full set of coefficients). This is a deliberate compatibility choice stated in `DATABASE_DEFINITION.md`.

## 2. Scope

**In scope**

- Define a library for one vessel: one base shape, many floating conditions.
- Produce calculation meshes from the base shape at a floating condition.
- Solve radiation and diffraction problems with Capytaine, in-process.
- Persist meshes, conditions and results; assemble hydrodynamic databases from them.
- Select the best-matching condition for a vessel's current state at runtime.
- Deliver a `mafredo.Hyddb1` plus an application point to dave-dynamics.

**Out of scope**

- The dynamic simulation space itself (how DAVE applies the forces) — bounded by spec 05 only at the interface.
- Hydrostatics.
- Solvers other than Capytaine (but see ADR-3: the boundary stays solver-agnostic).

## 3. Architecture decision record

These are the decisions that make this a restart rather than a refactor.

### ADR-1 — Capytaine runs in-process; `fleetmaster.exe` is removed

*Context.* The previous design invoked `fleetmaster.exe` as an external subprocess and forbade in-process import of solver internals. The handover states the reason plainly: Capytaine was GPL-3, so it **could not be bundled with DAVE**.

*Change.* Capytaine has been **relicensed to Apache 2.0**. The legal constraint that forced the subprocess boundary no longer exists.

*Decision.* Call Capytaine directly (`cpt.BEMSolver`), as `pylot/capytaine_and_pymeshup.py` demonstrates.

*Consequences.* Removes: the executable-path setting, YAML settings round-tripping, stdout progress-line scraping, version gating on `export-dhyd`, and the process-failure diagnostic layer. Results arrive as in-memory `xarray.Dataset` objects. Roughly a third of the previous implementation's complexity disappears with no loss of capability.

### ADR-2 — `pymeshup` is the endorsed mesh engine

*Context.* The previous contract explicitly forbade importing `pymeshup` and mandated raw `pymeshlab` calls. The implementation imported `pymeshup` anyway, so code and contract disagreed from the start.

*Decision.* Use `pymeshup` directly. It is the engine used by `pylot`, it already provides `transform(4×4)`, `cut_at_xz`, `cut_at_waterline`, `regrid` and `bounds`, and it is already a declared dependency of this repository.

*Consequence.* The prohibition is reversed. Delete it from all inherited documentation so the contradiction does not resurface.

### ADR-6 — `mafredo`, `pymeshup` and `dave` are owned; fix defects at source

*Context.* All three are controlled by this project, so a defect in one is not a fixed constraint to work around locally — for example `mafredo` warning where it should raise (spec 07 §3.5).

*Decision.* When behaviour in an owned dependency is wrong for this design, **change that dependency**. Local workarounds are a documented fallback, not the default.

*Consequences.* Two items move out of this package: the phase-origin offset in `Hyddb1` (spec 01 §5.4.1) and the dimension-check warning becoming an exception (spec 07 §3.5); the `cadquery` weight question (spec 07 §3.6) is a third if it proves worth acting on. In exchange this package takes on **version-floor discipline** — a dependency's floor is raised in the same change that relies on its new behaviour (spec 07 §1.1).

*Do not over-apply it.* This ADR is a licence to fix real defects at source, not a reason to hunt for them. An earlier draft cited a "VTK conflict with `pymeshup`" here on the strength of a commit subject; the diff turned out to be a routine one-line import narrowing with no ongoing problem (spec 07 §3.2). Read the change before building an argument on it.

*Limit.* Ownership does not waive backwards compatibility with **saved user data**. New fields default to the previous behaviour.

### ADR-7 — Two packages: retrieval is independent of the calculation stack

*Context.* Per `PACKAGES.md`, end users should not have to install capytaine, pymeshup and cadquery in order to *use* a hydrodynamic database.

*Decision.* Split into `pylot_db` (open, retrieve, match, build `Hyddb1`, plot) and a BEM package (create libraries, conditions, meshes, results, UI, CLI) that depends on it. See spec 07 §4.

*Enabled by.* The surface-probe matching of `MATCHING.md` (spec 05 §2.2). Any scoring that needed the base shape transformed and cut would have put `pymeshup` on the retrieval path and made this split impossible. The two decisions are load-bearing for each other.

*Consequence.* An **import-guard test** is mandatory: `pylot_db` must import cleanly with the calculation stack absent. A split maintained by convention alone will not survive.

### ADR-8 — A standalone application first; DAVE integration is postponed

*Context.* The previous attempt built the DAVE node, editor, dock and visuals alongside the domain logic, so frame conventions, node lifecycle and VTK integration were all in flux at once.

*Decision.* Deliver a **dedicated application, separate from DAVE**, for creating and inspecting libraries (spec 06 Part A). DAVE integration is recorded in Part B and **not scheduled**.

*Consequences.*
- **No package in scope depends on DAVE.** `select()` takes a `(4,4)` global transform, not a `Frame` (spec 05 §3) — a better interface regardless, and one that keeps ADR-7's boundary honest by construction.
- Node lifecycle, scene serialisation and undo leave the critical path entirely.

*Limit.* Part B must remain reachable: no interface in specs 01–05 may assume a UI, a process boundary, or the absence of DAVE.

### ADR-9 — Ambiguity is surfaced, never resolved automatically

*Context.* Building a database is **iterative, not one-shot**. A user solves, looks at the output, and solves again — with a lid, without one, at a different `pct` — because the right settings are not knowable in advance. Which run is correct can only be decided **afterwards, by the user, looking at the results**.

*Decision.* Where two pieces of stored data make competing claims about the same physical situation, the tool **reports the ambiguity and helps resolve it**. It does not pick a winner by rule.

*Consequences.*
- Frequency overlap in an assembly key is a **conflict**, not a merge (spec 02 §3.1). The earlier *"finest mesh wins by lowest `pct`"* precedence is withdrawn: `pct` is not the only quality axis, so that rule encoded a physics judgement the user never made and could not see.
- Matching has **no acceptance threshold** (spec 05 §2.3). Every candidate is ranked and the caller chooses.
- What replaces the rules is **tooling**: per-frequency conflict reporting, comparison plots over competing results, and deletion at frequency granularity (spec 02 §3.2, §5.5). That clean-up loop is a primary workflow, not an error path.

*Why this is the theme of the restart.* The previous implementation's defining failure was producing confident output from ambiguous input — parsed names that silently mismatched, a "best" match that was never checked, hard-coded physical constants. Every automatic tie-break is another opportunity for the same failure, and it is always the cheaper thing to build.

*Limit.* This is not an argument for asking the user about everything. **Derived values stay derived** — symmetry, the application point, probe z are computed and read-only (spec 01). The rule concerns *competing claims*, not *unknowns*.

### ADR-3 — The solver boundary is a function, not a process

The seam that matters is *"mesh + physical settings → result dataset"*. Keep that as a narrow Python interface so a second solver could be added later. Do not reintroduce a process boundary to achieve it.

### ADR-4 — Identity is structural, never a parsed string

*Context.* The previous design encoded draft/trim/refinement/resolution into case-name strings and recovered them with regexes. Writer and reader used different grammars, so mesh↔case linkage, duplicate detection and selection all silently failed.

*Decision.* Every entity carries an explicit stable ID and **structured typed fields**. Names are for humans only. No behaviour may depend on parsing a name. See spec 02 §4.

### ADR-5 — Phase origin and application point are separate, explicit quantities

*Context.* The previous design had one "POA" that was simultaneously used to shift the solver mesh and to place the runtime force. The handover flags the consequence: *"Uncertain if the application point is correct."*

*Decision.* They are two independent quantities with different definitions (spec 01 §5). Neither is derived from an STL bounding box.

## 4. What this changes about how the work is built

The previous plan's *discipline* was good: numbered steps, explicit input/output contracts per step, a test file per step, and a rule not to wire step N+1 until step N's contract test passes. **Keep that.** It is reproduced in spec 08 with contracts attached to the corrected model.

What failed was not the process but the foundation the process was applied to: the entity model and the frame definitions were never pinned down first, so each step encoded its own interpretation.

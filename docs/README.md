# pylot-db documentation

The read side: open a library, inspect it, rank stored floating conditions
against a vessel pose, deliver a `mafredo.Hyddb1`.

**Start with [`spec/01_reference_frames_and_conditions.md`](spec/01_reference_frames_and_conditions.md).**
The frame conventions are what the previous attempt got wrong, and every other
document assumes them.

| | |
|---|---|
| [`api.md`](api.md) | The reference. What to call and what comes back |
| [`spec/00_scope_and_terminology.md`](spec/00_scope_and_terminology.md) | Vocabulary, and the ADRs behind the design |
| [`spec/01_reference_frames_and_conditions.md`](spec/01_reference_frames_and_conditions.md) | Vessel-local, diffraction space, and the transform between them |
| [`spec/02_domain_model_and_storage.md`](spec/02_domain_model_and_storage.md) | The entities, the SQLite schema, assembly and conflicts |
| [`spec/04_results_and_delivery.md`](spec/04_results_and_delivery.md) | Turning a solved dataset into a `Hyddb1`: units, density, symmetry |
| [`spec/05_matching_and_runtime.md`](spec/05_matching_and_runtime.md) | Surface probes, ranking, and what `deliver` hands over |
| [`spec/11_api.md`](spec/11_api.md) | Why the API is shaped the way it is |

## What is not here

The specification was written for both packages and split when they became
separate repositories. The mesh pipeline, the solver, the command line and the
application are documented in **`pylot-bem`**, along with the solving half of
what used to be one *Solver and results* document.

The numbering has gaps because of that split, and keeping the original numbers
was the lesser evil: every citation in the source still resolves, and the trail
back to the project's own history stays readable.

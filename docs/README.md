# pylot-db documentation

The read side: open a library, inspect it, rank stored floating conditions
against a vessel pose, deliver a `mafredo.Hyddb1`.

| | |
|---|---|
| [`api.md`](api.md) | The reference. What to call, what comes back, and in which units |

## The specification

The design documents — reference frames, the storage model, matching, the
delivery contract — live in the **`pylot`** repository under `docs/spec/`, and
cover both packages. They are cited throughout the source by filename, so a
docstring reading *the pylot specification, `02_domain_model_and_storage.md`
section 3* names a file you will find there.

They are deliberately not copied here. A specification written for two packages
does not survive being cut in half — a good part of it argues about the boundary
*between* the packages — and a copy that drifts is worse than a reference that
points somewhere.

**If you read one document first, make it
`01_reference_frames_and_conditions.md`.** The frame conventions are what the
previous attempt got wrong, and everything else assumes them.

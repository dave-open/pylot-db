"""Turning arrays and datasets into bytes, and back, without losing anything.

Two encodings, both lossless and both self-describing:

**Arrays** use numpy's own ``.npy`` format. Spec 02 section 5.1 inherited
"STL for meshes" from an earlier directory-based layout where the point was
that a mesh could be opened in an external viewer. That is no longer a goal
(there is no export -- the library file is the deliverable), and STL cannot round trip: it is
float32, it stores a soup of triangles rather than shared vertices, so face
indices are lost and vertices re-deduplicate differently on read. Phase 1
requires a library to round trip with **no loss**, so ``.npy`` it is.

**Datasets** use netCDF via the ``scipy`` engine, which is the only engine that
serialises to and from memory here: ``h5netcdf`` 1.8 made ``h5py`` an optional
extra and nothing in this dependency tree pulls it. ``scipy`` is already
required by ``mafredo``, so this adds nothing.

netCDF3's limits (no int64, no unsigned, 2 GB) are comfortable: a result
dataset holds 6x6 coefficient matrices per frequency, not panel data. It is
kilobytes.
"""

import io

import numpy as np
import xarray as xr

__all__ = [
    "array_from_bytes",
    "array_to_bytes",
    "dataset_from_bytes",
    "dataset_to_bytes",
    "separate_complex_values",
]


def array_to_bytes(array: np.ndarray) -> bytes:
    """Encode an array losslessly, preserving dtype and shape."""
    buffer = io.BytesIO()
    np.save(buffer, np.ascontiguousarray(array), allow_pickle=False)
    return buffer.getvalue()


def array_from_bytes(raw: bytes) -> np.ndarray:
    """Decode what :func:`array_to_bytes` produced."""
    return np.load(io.BytesIO(raw), allow_pickle=False)


def separate_complex_values(dataset: xr.Dataset) -> xr.Dataset:
    """Replace complex variables with a real ``complex=['re', 'im']`` axis.

    netCDF has no complex type, and Capytaine's force data is complex, so the
    split happens **at the persistence boundary only**. In memory, datasets
    stay complex.

    This is a port of ``capytaine.io.xarray.separate_complex_values``, which
    cannot be imported here: capytaine is the calculation stack and this is the
    read package (ADR-7). The encoding is deliberately identical, so a dataset
    written by this package is readable by capytaine's and mafredo's own
    ``merge_complex_values`` -- and ``pylot_bem`` carries a test asserting the
    two implementations agree, in the one place both are importable.

    Args:
        dataset: A dataset that may contain complex variables.

    Returns:
        A new dataset with no complex variables.
    """
    dataset = dataset.copy()
    for name in dataset.data_vars:
        if dataset[name].dtype == complex:
            da = dataset[name]
            dataset[name] = xr.DataArray(
                np.asarray((np.real(da).data, np.imag(da).data)),
                dims=("complex", *da.dims),
            )
            dataset.coords["complex"] = ["re", "im"]
    return dataset


def plain_coordinates(dataset: xr.Dataset) -> xr.Dataset:
    """Replace pandas *categorical* coordinates with plain strings.

    ``capytaine.assemble_dataset`` returns ``radiating_dof`` and
    ``influenced_dof`` as a pandas ``category``, which netCDF has no
    representation for -- writing one fails deep inside numpy with a message
    about interpreting a ``CategoricalDtype`` as a data type.

    Converted here rather than in the solver, because it is a property of the
    *format*, not of the solve. The dof names survive unchanged, which is all
    anything downstream selects on.
    """
    categorical = [name for name in dataset.coords if str(dataset[name].dtype) == "category"]
    if not categorical:
        return dataset
    return dataset.assign_coords({name: dataset[name].astype(str) for name in categorical})


def dataset_to_bytes(dataset: xr.Dataset) -> bytes:
    """Encode a result dataset as netCDF bytes.

    Two things the format cannot carry directly are handled here and only
    here: complex values, and categorical coordinates.
    """
    raw = separate_complex_values(plain_coordinates(dataset)).to_netcdf(engine="scipy")
    if raw is None:  # pragma: no cover - engine contract, not a runtime branch
        raise RuntimeError("the scipy netCDF engine did not return bytes")
    return bytes(raw)


def dataset_from_bytes(raw: bytes) -> xr.Dataset:
    """Decode what :func:`dataset_to_bytes` produced, re-merging complex values.

    Uses ``mafredo``'s merge rather than a second local implementation: a
    format whose reader and writer are both ours, in two places, is the drift
    ADR-4 exists to prevent. The writer here matches an encoding that mafredo
    and capytaine already read.
    """
    from mafredo.helpers import merge_complex_values

    with xr.open_dataset(io.BytesIO(raw), engine="scipy") as opened:
        return merge_complex_values(opened.load())

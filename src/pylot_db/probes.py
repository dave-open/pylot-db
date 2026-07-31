"""Surface probes: the points matching is scored against.

A **surface probe** is a point in vessel coordinates that lies exactly on the
waterplane in a given floating condition. To score a candidate condition
against a vessel's actual pose, place its probes with that pose and read their
z: a perfect match reads zero everywhere.

The whole method is a matrix-vector product on stored numbers -- no geometry,
no waterline cut, no mesh. That is what lets the read package stay independent
of the meshing stack (ADR-7), so the two decisions are load-bearing for each
other.

See the pylot specification, ``05_matching_and_runtime.md`` section 2.2.
"""

import numpy as np

from pylot_db.entities import FloatArray

__all__ = ["default_probe_xy", "probes_for_condition"]


def default_probe_xy(vertices: FloatArray) -> FloatArray:
    """The four ``(x, y)`` corners of the vertex set's bounding box.

    Four distinct positions spread as widely as the hull allows, which
    maximises sensitivity to heel and trim, and enough to resolve draft, heel
    and trim between them.

    Users override where the corners are unrepresentative -- a barge with a
    raked bow, or a semi-submersible whose bounding-box corners sit in open
    water.

    Args:
        vertices: ``(N, 3)`` vessel-local coordinates.

    Returns:
        ``(4, 2)`` probe positions.
    """
    lo = vertices.min(axis=0)
    hi = vertices.max(axis=0)
    return np.array([[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]], dtype=float)


def probes_for_condition(transform: FloatArray, probe_xy: FloatArray) -> FloatArray:
    """Solve the z that puts each probe on the waterplane in this condition.

    A local point ``p`` lands on the diffraction waterplane when its
    diffraction z is zero::

        R[2, :] @ p + t_z == 0
        z = -(R[2, 0] * x + R[2, 1] * y + t_z) / R[2, 2]

    Direct arithmetic -- no geometry and no iteration. ``R[2, 2] > 0``
    throughout the valid domain (spec 01 section 3.4), so this never divides by
    zero for a valid condition.

    Args:
        transform: ``(4, 4)`` floating-condition transform.
        probe_xy: ``(P, 2)`` probe positions, vessel-local.

    Returns:
        ``(P, 3)`` probes, vessel-local, each lying on the waterplane.
    """
    probe_xy = np.asarray(probe_xy, dtype=float).reshape(-1, 2)
    rotation, translation = transform[:3, :3], transform[:3, 3]

    x, y = probe_xy[:, 0], probe_xy[:, 1]
    z = -(rotation[2, 0] * x + rotation[2, 1] * y + translation[2]) / rotation[2, 2]
    return np.column_stack([x, y, z])

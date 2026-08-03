"""Reference frames and floating conditions.

A **floating condition** *is* the 4x4 transform of the vessel bound reference
system into diffraction model space, constrained so that

- x translation is 0,
- y translation is 0,
- there is no rotation about the global z axis (no yaw).

The remaining three degrees of freedom -- ``z_origin``, ``heel`` and ``trim`` --
are the physically meaningful ones. They are a *view* of the matrix, not the
stored form.

``heel`` and ``trim`` are **slopes**, not angles: the change in z over the unit
length of the respective axis, dimensionless. Degrees appear in the user
interface only, never in a signature or in storage.

**Sign convention.** Both are a **positive rotation about their own axis, by
the right-hand rule**, in a frame that is right-handed with z up and x forward
-- which puts +y to port. So:

- positive ``trim`` is a positive rotation about **+y**: the bow goes **down**;
- positive ``heel`` is a positive rotation about **+x**: **starboard** goes
  **down**, and port comes up.

The two therefore read differently off the matrix -- ``-t[2, 0]`` for trim but
``+t[2, 1]`` for heel -- and that asymmetry is correct rather than a slip. A
positive rotation about +y carries +x toward **-z**, while a positive rotation
about +x carries +y toward **+z**; the sign in the matrix follows the geometry,
not a house style. ``heel`` used to be negated here too, which made it the only
quantity in the system running backwards.

See the pylot specification, ``01_reference_frames_and_conditions.md``. This module is the
whole of Phase 0 and everything else depends on it.
"""

from typing import NamedTuple

import numpy as np

__all__ = [
    "FloatingConditionScalars",
    "check_domain",
    "condition_from_global",
    "decompose",
    "is_xz_symmetric",
    "phase_origin_local",
    "transform",
    "transform_points",
]

# Tolerance for *structural* checks on a matrix: is it really yaw-free, is the
# horizontal translation really zero.  These hold to floating-point noise, so
# the tolerance is tight.
#
# Deliberately NOT the 1e-3 used to decide whether two conditions are the same
# condition (spec 02 section 4).  That one is a modelling tolerance about
# physical equivalence; this one is about numerical noise.  Sharing a constant
# between them would let a genuinely yawed matrix decompose without complaint.
_STRUCTURAL_ATOL = 1e-9


class FloatingConditionScalars(NamedTuple):
    """The three free parameters of a floating condition.

    Ordered to match the signature of :func:`transform`, and comparable to a
    plain ``(trim, heel, z_origin)`` tuple.

    Attributes:
        trim: Slope, dimensionless. A positive rotation about the vessel's
            **+y** axis: positive trim puts the **bow down**, so the vessel x
            axis drops by ``trim`` per unit length.
        heel: Slope, dimensionless. A positive rotation about the vessel's
            **+x** axis: positive heel puts **starboard down**, so the vessel y
            axis (which points to port) *rises* by ``heel`` per unit length.
        z_origin: z of the vessel reference origin in diffraction space [m].
            Negative when the origin sits below the waterplane.
    """

    trim: float
    heel: float
    z_origin: float


def check_domain(trim: float, heel: float) -> None:
    """Raise if the slopes do not describe a real rotation.

    The construction in :func:`transform` takes two square roots. Outside the
    valid domain both yield ``nan`` and silently produce a corrupt matrix, so
    this is checked *before* anything is computed rather than after.

    The domain is the **unit disc**, ``trim**2 + heel**2 <= 1``, excluding
    ``abs(trim) == 1``. Spec section 3.4 states the second condition as
    ``uy_x**2 + heel**2 <= 1``; the two are the same::

        uy_x**2 + heel**2 = heel**2 * trim**2 / (1 - trim**2) + heel**2
                          = heel**2 / (1 - trim**2)          <= 1
                          <=> trim**2 + heel**2              <= 1

    A useful consequence: row 2 of any proper rotation matrix is a unit vector,
    so a condition read off a real vessel pose is always in domain.

    Args:
        trim: Trim slope.
        heel: Heel slope.

    Raises:
        ValueError: If the slopes are outside the domain, or are not finite.
    """
    if not (np.isfinite(trim) and np.isfinite(heel)):
        raise ValueError(f"trim and heel must be finite, got trim={trim!r}, heel={heel!r}")

    # abs(trim) == 1 is excluded separately: it satisfies the disc condition
    # only with heel == 0, and it puts a zero in the denominator of uy_x.
    if abs(trim) >= 1.0:
        raise ValueError(
            f"trim slope must satisfy abs(trim) < 1, got {trim!r}. "
            "Note that trim is a slope (dz per unit length), not an angle in degrees."
        )

    radius_squared = trim**2 + heel**2
    if radius_squared > 1.0:
        raise ValueError(
            f"trim**2 + heel**2 must not exceed 1, got {radius_squared!r} "
            f"for trim={trim!r}, heel={heel!r}. "
            "Note that these are slopes (dz per unit length), not angles in degrees."
        )


def transform(trim: float, heel: float, z_origin: float) -> np.ndarray:
    """Build the floating-condition transform.

    Maps vessel bound coordinates into diffraction model space. The rotation
    columns are the diffraction-space directions of the vessel's local unit
    axes.

    Args:
        trim: Trim slope, dimensionless.
        heel: Heel slope, dimensionless.
        z_origin: z of the vessel reference origin in diffraction space [m].

    Returns:
        A ``(4, 4)`` homogeneous transform.

    Raises:
        ValueError: If ``trim``/``heel`` are outside the domain (see
            :func:`check_domain`), or ``z_origin`` is not finite.
    """
    check_domain(trim, heel)
    if not np.isfinite(z_origin):
        raise ValueError(f"z_origin must be finite, got {z_origin!r}")

    ux = np.array([np.sqrt(1.0 - trim**2), 0.0, -trim])  # y-component is zero: no yaw
    # +heel, not -heel. Both slopes are a POSITIVE ROTATION about their own
    # axis by the right-hand rule, so positive heel puts starboard down. ``ux``
    # already had this: -trim on z is a positive rotation about +y, taking the
    # bow down. ``uy`` was the one exception, and it made heel the only
    # quantity in the system that ran backwards.
    #
    # ``uy_x`` comes from ux . uy == 0 and carries heel's sign, so the two flip
    # together. Flipping only the z component would leave uy non-orthogonal to
    # ux, and the matrix would quietly stop being a rotation.
    uy_x = heel * trim / ux[0]
    uy = np.array([uy_x, np.sqrt(max(0.0, 1.0 - uy_x**2 - heel**2)), heel])  # unit length
    uz = np.cross(ux, uy)  # right-handed

    t = np.eye(4)
    t[:3, 0], t[:3, 1], t[:3, 2] = ux, uy, uz
    t[:3, 3] = [0.0, 0.0, z_origin]
    return t


def decompose(t: np.ndarray) -> FloatingConditionScalars:
    """Read the three scalars off a floating-condition transform.

    Arithmetic, not trigonometry: no ``arctan``, no Euler-angle ordering, no
    gimbal ambiguity. This removes an entire class of bug that the previous
    implementation was exposed to.

    Args:
        t: A ``(4, 4)`` transform produced by :func:`transform`.

    Returns:
        The ``(trim, heel, z_origin)`` view of it.

    Raises:
        ValueError: If ``t`` is not a valid floating condition -- wrong shape,
            yawed, or horizontally translated. Use
            :func:`condition_from_global` to obtain a condition from an
            arbitrary vessel pose.
    """
    t = np.asarray(t, dtype=float)
    if t.shape != (4, 4):
        raise ValueError(f"a floating condition is a (4, 4) transform, got shape {t.shape}")

    # The vessel x axis must lie in the diffraction XZ plane: no yaw.
    if abs(t[1, 0]) > _STRUCTURAL_ATOL:
        raise ValueError(
            f"transform is yawed: T[1, 0] = {t[1, 0]!r}, expected 0. "
            "A floating condition has no rotation about global z; use "
            "condition_from_global() to project an arbitrary pose onto one."
        )

    if abs(t[0, 3]) > _STRUCTURAL_ATOL or abs(t[1, 3]) > _STRUCTURAL_ATOL:
        raise ValueError(
            f"transform is horizontally translated: x={t[0, 3]!r}, y={t[1, 3]!r}, "
            "expected both 0. A floating condition places the vessel origin on "
            "the diffraction z axis; use condition_from_global() instead."
        )

    return FloatingConditionScalars(trim=-t[2, 0], heel=t[2, 1], z_origin=t[2, 3])


def condition_from_global(g: np.ndarray) -> np.ndarray:
    """Project an arbitrary vessel pose onto a floating condition.

    Yaw and horizontal translation are removed. They can be read straight off
    the matrix because **row 2 is invariant under both**: applying a yaw
    ``Rz(psi)`` leaves ``(Rz @ G)[2, j] == G[2, j]`` since row 2 of ``Rz`` is
    ``[0, 0, 1]``, and adding ``[dx, dy, 0]`` to the translation does not touch
    ``G[2, 3]``.

    That makes the invariance an exact algebraic property rather than a
    modelling assumption.

    Args:
        g: A ``(4, 4)`` vessel-local to world transform, with any heading and
            any horizontal position.

    Returns:
        The corresponding floating condition, rebuilt in canonical form.

    Raises:
        ValueError: If ``g`` has the wrong shape, or its row 2 does not
            describe a real condition.
    """
    g = np.asarray(g, dtype=float)
    if g.shape != (4, 4):
        raise ValueError(f"a global transform is a (4, 4) matrix, got shape {g.shape}")

    return transform(trim=-g[2, 0], heel=g[2, 1], z_origin=g[2, 3])


def transform_points(points: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Apply a ``(4, 4)`` transform to one point or to a whole mesh.

    The homogeneous-coordinate bookkeeping in one place. It is three lines and
    every one of them is easy to get subtly wrong -- transposing the wrong
    operand gives an array of the right shape and the wrong numbers, which
    nothing downstream can detect.

    Args:
        points: ``(3,)`` or ``(N, 3)``.
        t: ``(4, 4)`` transform.

    Returns:
        The transformed points, in the same shape as the input.
    """
    points = np.asarray(points, dtype=float)
    t = np.asarray(t, dtype=float)
    if t.shape != (4, 4):
        raise ValueError(f"a transform is a (4, 4) matrix, got shape {t.shape}")

    flat = np.atleast_2d(points)
    if flat.shape[-1] != 3:
        raise ValueError(f"points are (3,) or (N, 3), got shape {points.shape}")

    moved = flat @ t[:3, :3].T + t[:3, 3]
    return moved.reshape(points.shape)


def phase_origin_local(t: np.ndarray) -> np.ndarray:
    """Return the phase origin in vessel coordinates, as ``(x, y)``.

    The phase origin is the diffraction space origin: a point on the waterplane
    at the vessel frame's x = 0, y = 0. It is fixed by construction and must
    never be moved -- in particular, the calculation mesh is never translated to
    place some point at the origin.

    **Only (x, y) is meaningful.** Wave phase is a function of horizontal
    position; the z-coordinate carries no information and is not returned.
    Carrying a third component invites exactly the accidental use this is meant
    to prevent.

    Args:
        t: A floating-condition transform.

    Returns:
        A ``(2,)`` array, the ``(x, y)`` of the phase origin in vessel
        coordinates.
    """
    t = np.asarray(t, dtype=float)
    rotation, translation = t[:3, :3], t[:3, 3]
    return (-rotation.T @ translation)[:2]


def is_xz_symmetric(base_shape_is_xz_symmetric: bool, heel: float) -> bool:
    """Whether a calculation mesh at this condition may use XZ reflection symmetry.

    Both conditions must hold: the base shape is symmetric, *and* there is no
    heel. Rotation about y (trim) preserves the ``y <-> -y`` mirror; rotation
    about x (heel) destroys it.

    This is **derived, never user-set**. The previous implementation exposed the
    mesh half-cut and the solver symmetry flag as two independent settings with
    no consistency check, so a half-vessel solve at a heeled condition was
    silently wrong.

    Args:
        base_shape_is_xz_symmetric: Whether the base shape geometry is
            symmetric about its own XZ plane.
        heel: Heel slope of the condition.

    Returns:
        True only if symmetry may be exploited. Always a Python ``bool``: a
        ``heel`` taken straight from :func:`decompose` is a ``numpy.float64``,
        which would otherwise make this a ``numpy.bool_`` and give it different
        identity and storage behaviour.
    """
    return bool(base_shape_is_xz_symmetric and heel == 0)

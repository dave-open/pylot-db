"""The ten invariants of spec 01 section 6.

Coverage map -- every invariant is accounted for, none silently skipped:

===  ===========================================================  ============
 #   Invariant                                                    Where
===  ===========================================================  ============
 1   decompose(transform(...)) round trip, both directions        here
 2   R.T @ R == I and det(R) == +1                                here
 3   column directions: zero y on ux, +heel and -trim on z        here
 4   T @ [0,0,0,1] == [0, 0, z_origin]                            here
 5   out-of-domain raises, and never returns a matrix with nan    here
 6   is_XZ_symmetric is False whenever heel != 0                  here
 7   phase origin (x, y) == first two of -R.T @ t                 here
 8   invariance under yaw and horizontal translation              here
 9   derived application point has y == 0 for a symmetric hull    Phase 2
10   application point round trips through T and T^-1             here
===  ===========================================================  ============

Invariant 9 needs a base shape and a waterline cut, so it belongs to the mesh
pipeline (spec 03 test 9). It is listed here so the gap is declared rather than
discovered.
"""

import numpy as np
import pytest

from pylot_db.frames import (
    FloatingConditionScalars,
    check_domain,
    condition_from_global,
    decompose,
    is_xz_symmetric,
    phase_origin_local,
    transform,
)

# Representative conditions: level, pure trim, pure heel, combined, negative,
# and one exactly on the domain boundary (0.6**2 + 0.8**2 == 1).
CONDITIONS = [
    (0.0, 0.0, 0.0),
    (0.0, 0.0, -4.0),
    (0.1, 0.0, -4.0),
    (0.0, 0.1, -4.0),
    (0.1, 0.05, -4.0),
    (-0.2, 0.3, -2.5),
    (0.05, -0.15, 1.5),
    (0.6, 0.8, -1.0),
]

OUT_OF_DOMAIN = [
    (1.0, 0.0),  # abs(trim) == 1: zero denominator in uy_x
    (-1.0, 0.0),
    (1.5, 0.0),
    (0.8, 0.7),  # 0.64 + 0.49 = 1.13 > 1
    (0.0, 1.5),
    (0.9, 0.9),
    (np.nan, 0.0),
    (0.0, np.nan),
    (np.inf, 0.0),
]


def rotation_of(t):
    return t[:3, :3]


def yaw_matrix(psi):
    """A pure rotation about global z, as a (4, 4)."""
    c, s = np.cos(psi), np.sin(psi)
    m = np.eye(4)
    m[0, 0], m[0, 1] = c, -s
    m[1, 0], m[1, 1] = s, c
    return m


def translation_matrix(dx, dy, dz=0.0):
    m = np.eye(4)
    m[:3, 3] = [dx, dy, dz]
    return m


# --------------------------------------------------------------------------
# Invariant 1 -- round trip
# --------------------------------------------------------------------------


@pytest.mark.parametrize(("trim", "heel", "z_origin"), CONDITIONS)
def test_decompose_inverts_transform(trim, heel, z_origin):
    got = decompose(transform(trim, heel, z_origin))
    assert got == pytest.approx((trim, heel, z_origin), abs=1e-15)


@pytest.mark.parametrize(("trim", "heel", "z_origin"), CONDITIONS)
def test_transform_inverts_decompose(trim, heel, z_origin):
    t = transform(trim, heel, z_origin)
    assert np.allclose(transform(*decompose(t)), t, atol=1e-15)


def test_decompose_returns_named_fields_and_compares_as_a_tuple():
    scalars = decompose(transform(0.1, 0.05, -4.0))
    assert isinstance(scalars, FloatingConditionScalars)
    assert scalars.trim == pytest.approx(0.1)
    assert scalars.heel == pytest.approx(0.05)
    assert scalars.z_origin == pytest.approx(-4.0)
    assert tuple(scalars) == (scalars.trim, scalars.heel, scalars.z_origin)


# --------------------------------------------------------------------------
# Invariant 2 -- the rotation block is a proper rotation
# --------------------------------------------------------------------------


@pytest.mark.parametrize(("trim", "heel", "z_origin"), CONDITIONS)
def test_rotation_is_orthonormal(trim, heel, z_origin):
    r = rotation_of(transform(trim, heel, z_origin))
    assert np.allclose(r.T @ r, np.eye(3), atol=1e-14)


@pytest.mark.parametrize(("trim", "heel", "z_origin"), CONDITIONS)
def test_rotation_is_right_handed(trim, heel, z_origin):
    r = rotation_of(transform(trim, heel, z_origin))
    assert np.linalg.det(r) == pytest.approx(1.0, abs=1e-14)


@pytest.mark.parametrize(("trim", "heel", "z_origin"), CONDITIONS)
def test_bottom_row_is_homogeneous(trim, heel, z_origin):
    assert np.array_equal(transform(trim, heel, z_origin)[3, :], [0.0, 0.0, 0.0, 1.0])


# --------------------------------------------------------------------------
# Invariant 3 -- what the columns mean
# --------------------------------------------------------------------------


@pytest.mark.parametrize(("trim", "heel", "z_origin"), CONDITIONS)
def test_vessel_x_axis_lies_in_the_diffraction_xz_plane(trim, heel, z_origin):
    """No yaw: the image of the local x axis has no y-component."""
    t = transform(trim, heel, z_origin)
    assert (t @ np.array([1.0, 0.0, 0.0, 0.0]))[1] == 0.0


@pytest.mark.parametrize(("trim", "heel", "z_origin"), CONDITIONS)
def test_axis_images_carry_the_slopes(trim, heel, z_origin):
    t = transform(trim, heel, z_origin)
    x_image = t @ np.array([1.0, 0.0, 0.0, 0.0])
    y_image = t @ np.array([0.0, 1.0, 0.0, 0.0])
    assert x_image[2] == pytest.approx(-trim, abs=1e-15)
    # +heel, not -heel: the signs differ because the geometry does. See
    # test_positive_heel_puts_starboard_down for what that means on a vessel.
    assert y_image[2] == pytest.approx(heel, abs=1e-15)


def test_slopes_are_a_drop_in_z_per_unit_length_not_an_angle():
    """A trim slope of 0.1 drops the local x axis by 0.1 m per metre.

    Guards the confusion that made the previous implementation's inherited
    values unusable: it stored degrees under these names.
    """
    t = transform(trim=0.1, heel=0.0, z_origin=0.0)
    bow = t @ np.array([10.0, 0.0, 0.0, 1.0])
    assert bow[2] == pytest.approx(-1.0)  # 10 m along x -> 1 m down
    # An angle interpretation would give -10 * sin(radians(0.1)) ~= -0.017 m.
    assert bow[2] != pytest.approx(-10.0 * np.sin(np.radians(0.1)), abs=1e-3)


# --------------------------------------------------------------------------
# Which way is positive
#
# The sign of heel was inverted for the life of this module and nothing
# caught it: transform(), decompose() and condition_from_global() all agreed
# with each other, so every round trip closed perfectly. What none of them
# said is which side of an actual vessel ends up in the water -- the words
# "port" and "starboard" appeared nowhere in the package. These tests are the
# missing anchor, and they are written in terms of the vessel rather than of
# matrix entries on purpose: an assertion phrased as T[2, 1] == heel restates
# the implementation and would have been just as happy inverted.
# --------------------------------------------------------------------------


def test_positive_heel_puts_starboard_down():
    """Positive heel is a positive rotation about +x, and x points forward.

    The frame is right-handed with z up and x forward, which puts **+y to
    port**. A positive rotation about +x by the right-hand rule carries +y
    toward +z, so port rises and **starboard goes down**.
    """
    t = transform(trim=0.0, heel=0.1, z_origin=0.0)

    port = t @ np.array([0.0, 10.0, 0.0, 1.0])  # +y
    starboard = t @ np.array([0.0, -10.0, 0.0, 1.0])  # -y

    assert starboard[2] < 0.0, "positive heel must put starboard down"
    assert port[2] > 0.0, "and port up"
    assert starboard[2] == pytest.approx(-port[2]), "symmetric about the centreline"


def test_positive_trim_puts_the_bow_down():
    """The companion, so the pair is stated together rather than assumed.

    Positive trim is a positive rotation about +y, which carries +x toward
    -z: the bow goes down. This one was always right; it is asserted here so
    that a future change cannot quietly bring the two conventions out of step
    with each other again.
    """
    t = transform(trim=0.1, heel=0.0, z_origin=0.0)

    bow = t @ np.array([10.0, 0.0, 0.0, 1.0])  # +x
    stern = t @ np.array([-10.0, 0.0, 0.0, 1.0])  # -x

    assert bow[2] < 0.0, "positive trim must put the bow down"
    assert stern[2] > 0.0, "and the stern up"


@pytest.mark.parametrize("slope", [0.05, 0.2, 0.5])
def test_both_slopes_are_a_positive_rotation_about_their_own_axis(slope):
    """The invariant the two cases above are each an instance of.

    Built from first principles -- an explicit right-hand-rule rotation matrix
    -- rather than from anything in ``frames``, so this cannot agree with
    ``transform`` by construction the way the round-trip tests do. The angle
    is recovered from the slope through ``arcsin`` because the slope is the
    z-component of a *unit* axis vector.
    """
    angle = np.arcsin(slope)
    c, s = np.cos(angle), np.sin(angle)

    # Positive rotation about +x, right-hand rule.
    about_x = np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])
    assert np.allclose(transform(trim=0.0, heel=slope, z_origin=0.0)[:3, :3], about_x, atol=1e-12)

    # Positive rotation about +y, right-hand rule.
    about_y = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    assert np.allclose(transform(trim=slope, heel=0.0, z_origin=0.0)[:3, :3], about_y, atol=1e-12)


# --------------------------------------------------------------------------
# Invariant 4 -- the origin lands at (0, 0, z_origin)
# --------------------------------------------------------------------------


@pytest.mark.parametrize(("trim", "heel", "z_origin"), CONDITIONS)
def test_vessel_origin_maps_to_z_origin_on_the_vertical_axis(trim, heel, z_origin):
    t = transform(trim, heel, z_origin)
    assert np.allclose(t @ np.array([0.0, 0.0, 0.0, 1.0]), [0.0, 0.0, z_origin, 1.0], atol=1e-15)


# --------------------------------------------------------------------------
# Invariant 5 -- out of domain raises, and nothing nan escapes
# --------------------------------------------------------------------------


@pytest.mark.parametrize(("trim", "heel"), OUT_OF_DOMAIN)
def test_out_of_domain_raises(trim, heel):
    with pytest.raises(ValueError):
        transform(trim, heel, -4.0)


@pytest.mark.parametrize(("trim", "heel"), OUT_OF_DOMAIN)
def test_check_domain_raises_for_the_same_inputs(trim, heel):
    with pytest.raises(ValueError):
        check_domain(trim, heel)


@pytest.mark.parametrize(("trim", "heel", "z_origin"), CONDITIONS)
def test_in_domain_never_produces_nan(trim, heel, z_origin):
    assert np.all(np.isfinite(transform(trim, heel, z_origin)))


def test_non_finite_z_origin_raises():
    with pytest.raises(ValueError, match="z_origin"):
        transform(0.0, 0.0, np.nan)


def test_domain_boundary_is_admitted_and_still_orthonormal():
    """trim**2 + heel**2 == 1 exactly is inside the domain, not outside it.

    The construction takes sqrt(1 - uy_x**2 - heel**2), which is zero here and
    can round negative. If that were not handled the matrix would be nan while
    passing every domain check.
    """
    t = transform(trim=0.6, heel=0.8, z_origin=-1.0)
    assert np.all(np.isfinite(t))
    assert np.allclose(rotation_of(t).T @ rotation_of(t), np.eye(3), atol=1e-14)


def test_error_messages_mention_slopes():
    """Out-of-domain is nearly always someone passing degrees."""
    with pytest.raises(ValueError, match="slope"):
        transform(15.0, 0.0, -4.0)


# --------------------------------------------------------------------------
# decompose() guards
# --------------------------------------------------------------------------


def test_decompose_rejects_a_yawed_transform():
    yawed = yaw_matrix(np.radians(30.0)) @ transform(0.1, 0.05, -4.0)
    with pytest.raises(ValueError, match="yawed"):
        decompose(yawed)


def test_decompose_rejects_horizontal_translation():
    moved = translation_matrix(12.0, -3.0) @ transform(0.1, 0.05, -4.0)
    with pytest.raises(ValueError, match="translated"):
        decompose(moved)


def test_decompose_rejects_the_wrong_shape():
    with pytest.raises(ValueError, match=r"\(4, 4\)"):
        decompose(np.eye(3))


def test_decompose_accepts_a_plain_nested_list():
    assert decompose(transform(0.1, 0.0, -4.0).tolist()) == pytest.approx((0.1, 0.0, -4.0))


# --------------------------------------------------------------------------
# Invariant 6 -- symmetry is a property of the condition
# --------------------------------------------------------------------------


@pytest.mark.parametrize("heel", [1e-12, 0.05, -0.05, 0.3])
def test_symmetry_is_refused_at_any_nonzero_heel(heel):
    assert is_xz_symmetric(True, heel) is False


def test_symmetry_requires_a_symmetric_base_shape_too():
    assert is_xz_symmetric(False, 0.0) is False
    assert is_xz_symmetric(True, 0.0) is True


@pytest.mark.parametrize("trim", [0.0, 0.1, -0.3, 0.6])
def test_trim_preserves_symmetry(trim):
    """Rotation about y keeps the y <-> -y mirror; only heel destroys it.

    Routed through a real transform and back so the heel actually comes from
    the condition, rather than being handed in as a literal zero.
    """
    heel = decompose(transform(trim=trim, heel=0.0, z_origin=-4.0)).heel
    assert is_xz_symmetric(True, heel) is True


# --------------------------------------------------------------------------
# Invariant 7 -- the phase origin
# --------------------------------------------------------------------------


@pytest.mark.parametrize(("trim", "heel", "z_origin"), CONDITIONS)
def test_phase_origin_matches_its_definition(trim, heel, z_origin):
    t = transform(trim, heel, z_origin)
    expected = (-rotation_of(t).T @ t[:3, 3])[:2]
    assert np.allclose(phase_origin_local(t), expected, atol=1e-15)


def test_phase_origin_is_two_dimensional():
    """z carries no information and must not be returned (spec 01 section 5.1)."""
    assert phase_origin_local(transform(0.1, 0.05, -4.0)).shape == (2,)


@pytest.mark.parametrize("z_origin", [0.0, -4.0, 2.0])
def test_phase_origin_is_on_the_vessel_axis_when_level(z_origin):
    assert np.allclose(phase_origin_local(transform(0.0, 0.0, z_origin)), [0.0, 0.0], atol=1e-15)


def test_phase_origin_maps_back_to_the_diffraction_origin():
    """The defining property: it *is* diffraction (0, 0), expressed locally."""
    t = transform(0.1, 0.05, -4.0)
    local_xy = phase_origin_local(t)
    # Recover the z that completes the local point, then push it through T.
    full_local = -rotation_of(t).T @ t[:3, 3]
    assert np.allclose(full_local[:2], local_xy, atol=1e-15)
    assert np.allclose((t @ np.append(full_local, 1.0))[:3], [0.0, 0.0, 0.0], atol=1e-14)


@pytest.mark.parametrize(("trim", "heel", "z_origin"), CONDITIONS)
def test_phase_origin_is_always_the_diffraction_origin(trim, heel, z_origin):
    """The defining property, checked for every condition.

    Whatever the condition, the local point returned maps to diffraction
    (0, 0) horizontally. This is what "the phase origin is not a free
    parameter" means operationally, and it is the rule the previous
    implementation broke by translating the mesh by -POA.
    """
    t = transform(trim, heel, z_origin)
    full_local = -rotation_of(t).T @ t[:3, 3]
    assert np.allclose(full_local[:2], phase_origin_local(t), atol=1e-15)
    assert np.allclose((t @ np.append(full_local, 1.0))[:2], [0.0, 0.0], atol=1e-13)


# --------------------------------------------------------------------------
# Invariant 8 -- yaw and horizontal translation are irrelevant
# --------------------------------------------------------------------------


@pytest.mark.parametrize(("trim", "heel", "z_origin"), CONDITIONS)
@pytest.mark.parametrize("yaw_deg", [0.0, 30.0, 90.0, 180.0, -47.0])
@pytest.mark.parametrize(("dx", "dy"), [(0.0, 0.0), (100.0, -250.0), (-1e4, 1e4)])
def test_condition_is_invariant_to_yaw_and_horizontal_translation(trim, heel, z_origin, yaw_deg, dx, dy):
    """Exact equality, not tolerance -- this is algebra, not approximation.

    Row 2 of a yaw matrix is [0, 0, 1], so the entries the condition is read
    from are untouched by the matrix product.
    """
    condition = transform(trim, heel, z_origin)
    posed = translation_matrix(dx, dy) @ yaw_matrix(np.radians(yaw_deg)) @ condition

    assert np.array_equal(condition_from_global(posed), condition)


def test_vertical_translation_is_not_discarded():
    """The guard on the invariance test: dz must still come through.

    If it did not, the test above would pass for the wrong reason.
    """
    condition = transform(0.1, 0.05, -4.0)
    raised = translation_matrix(0.0, 0.0, 1.5) @ condition
    assert decompose(condition_from_global(raised)).z_origin == pytest.approx(-2.5)


def test_condition_from_global_rejects_the_wrong_shape():
    with pytest.raises(ValueError, match=r"\(4, 4\)"):
        condition_from_global(np.eye(3))


def test_condition_from_global_accepts_any_proper_rotation():
    """Row 2 of a rotation matrix is a unit vector, so trim**2 + heel**2 <= 1.

    A pose read off a real vessel can therefore never be out of domain -- with
    one exception, a vessel pitched to exactly vertical.
    """
    rng = np.random.default_rng(20260728)
    for _ in range(200):
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        if np.linalg.det(q) < 0:
            q[:, 0] *= -1
        g = np.eye(4)
        g[:3, :3] = q
        g[:3, 3] = rng.normal(scale=50.0, size=3)
        if abs(q[2, 0]) >= 1.0 - 1e-12:  # vessel x axis vertical
            continue
        condition_from_global(g)  # must not raise


# --------------------------------------------------------------------------
# Invariant 10 -- a point round trips through T and T^-1
# --------------------------------------------------------------------------


@pytest.mark.parametrize(("trim", "heel", "z_origin"), CONDITIONS)
def test_a_vessel_local_point_round_trips_through_the_transform(trim, heel, z_origin):
    """The application point is stored vessel-local and converted at the solver
    call site; this is that conversion, there and back.
    """
    t = transform(trim, heel, z_origin)
    application_point = np.array([31.4, -2.7, -1.2, 1.0])

    diffraction = t @ application_point
    back = np.linalg.inv(t) @ diffraction

    assert np.allclose(back, application_point, atol=1e-12)


def test_symmetry_returns_a_plain_bool_not_a_numpy_bool():
    """heel arrives as numpy.float64 from decompose(), which makes
    ``heel == 0`` a numpy.bool_. That has different identity semantics and
    stores differently, so the result is coerced.
    """
    heel = decompose(transform(0.1, 0.0, -4.0)).heel
    assert isinstance(heel, np.floating)  # the condition this guards against
    assert type(is_xz_symmetric(True, heel)) is bool
    assert type(is_xz_symmetric(True, 0.3)) is bool
    assert type(is_xz_symmetric(False, 0.0)) is bool

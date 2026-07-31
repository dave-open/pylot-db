"""Spec 05 section 5: matching by surface probes.

Two properties do most of the work here and both are checked exactly rather
than to a tolerance, because both are algebra:

- a vessel posed at exactly a stored condition reads **zero** probe error;
- yaw and horizontal translation change **nothing**, because only the z of a
  transformed probe is read.
"""

import numpy as np
import pytest
from boxboat import BOX_FACES, BOX_VERTICES, make_dataset

from pylot_db.frames import transform
from pylot_db.matching import deliver, probe_errors, select

FILTERS = {"water_depth": np.inf, "forward_speed": 0.0}


def yaw_matrix(degrees):
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    m = np.eye(4)
    m[0, 0], m[0, 1], m[1, 0], m[1, 1] = c, -s, s, c
    return m


def moved(dx, dy, dz=0.0):
    m = np.eye(4)
    m[:3, 3] = [dx, dy, dz]
    return m


def add_condition_with_results(library, *, trim, heel, z_origin, condition_id, **overrides):
    """A condition with one complete result, so it forms a usable database."""
    condition = library.add_condition(
        trim=trim,
        heel=heel,
        z_origin=z_origin,
        application_point=[30.0, 0.0, abs(z_origin) / 2],
        condition_id=condition_id,
    )
    mesh = library.add_mesh(
        condition_id=condition.id,
        vertices=BOX_VERTICES,
        faces=BOX_FACES,
        pct=2.0,
        iterations=20,
        mesh_id=f"mesh-{condition_id}",
    )
    settings = {"water_depth": np.inf, "forward_speed": 0.0}
    settings.update(overrides)
    library.add_result(mesh_id=mesh.id, data=make_dataset(), result_id=f"result-{condition_id}", **settings)
    return condition


@pytest.fixture
def drafts(library):
    """Three conditions differing only in draft."""
    for i, z_origin in enumerate((-3.0, -4.0, -5.0)):
        add_condition_with_results(library, trim=0.0, heel=0.0, z_origin=z_origin, condition_id=f"d{i}")
    return library


# --------------------------------------------------------------------------
# 4a, 4b. An exact match reads exactly zero
# --------------------------------------------------------------------------


@pytest.mark.parametrize(("trim", "heel", "z_origin"), [(0.0, 0.0, -4.0), (0.1, 0.0, -4.0), (0.05, -0.08, -2.5)])
def test_a_vessel_at_a_stored_condition_reads_zero(library, trim, heel, z_origin):
    condition = add_condition_with_results(library, trim=trim, heel=heel, z_origin=z_origin, condition_id="c")
    assert np.allclose(probe_errors(condition, condition.transform), 0.0, atol=1e-12)


@pytest.mark.parametrize("yaw", [0.0, 37.0, 90.0, -145.0])
@pytest.mark.parametrize(("dx", "dy"), [(0.0, 0.0), (250.0, -80.0), (-1e4, 1e4)])
def test_zero_survives_any_yaw_and_horizontal_translation(library, yaw, dx, dy):
    """The invariance is algebraic: only the z of a global position is read."""
    condition = add_condition_with_results(library, trim=0.05, heel=-0.02, z_origin=-4.0, condition_id="c")
    posed = moved(dx, dy) @ yaw_matrix(yaw) @ condition.transform
    assert np.allclose(probe_errors(condition, posed), 0.0, atol=1e-9)


def test_vertical_movement_is_not_ignored(library):
    """The guard: if it were, the invariance test above would pass for the
    wrong reason.
    """
    condition = add_condition_with_results(library, trim=0.0, heel=0.0, z_origin=-4.0, condition_id="c")
    lifted = moved(0.0, 0.0, 1.5) @ condition.transform
    assert np.allclose(probe_errors(condition, lifted), 1.5, atol=1e-12)


# --------------------------------------------------------------------------
# 3, 4. Ordering, and nothing dropped
# --------------------------------------------------------------------------


def test_the_nearest_condition_ranks_first(drafts):
    ranking = select(drafts, z_origin=-4.02, **FILTERS)
    assert ranking.best.condition.id == "d1", "the -4.0 m condition"
    assert ranking.best.rms_error == pytest.approx(0.02, abs=1e-9)


def test_the_whole_list_is_sorted_not_just_the_top(drafts):
    ranking = select(drafts, z_origin=-3.1, **FILTERS)
    errors = [c.rms_error for c in ranking.candidates]
    assert errors == sorted(errors)
    assert [c.condition.id for c in ranking.candidates] == ["d0", "d1", "d2"]


def test_nothing_is_dropped_for_scoring_badly(drafts):
    """There is no threshold. A poor match is reported, not hidden."""
    ranking = select(drafts, z_origin=-40.0, **FILTERS)
    assert len(ranking.candidates) == 3
    assert ranking.best.rms_error > 30.0


def test_probe_errors_are_signed_so_the_direction_is_visible(drafts):
    too_deep = select(drafts, z_origin=-4.5, **FILTERS).candidates
    by_id = {c.condition.id: c for c in too_deep}
    assert np.all(by_id["d1"].probe_errors < 0), "vessel deeper than the condition"

    too_shallow = select(drafts, z_origin=-3.5, **FILTERS).candidates
    by_id = {c.condition.id: c for c in too_shallow}
    assert np.all(by_id["d1"].probe_errors > 0)


def test_the_worst_probe_is_identified(library):
    """The maximum is what a user diagnoses with; the RMS is what ranks."""
    condition = add_condition_with_results(library, trim=0.0, heel=0.0, z_origin=-4.0, condition_id="c")
    candidate = select(library, z_origin=-4.0, trim=0.05, **FILTERS).best

    assert candidate.max_error >= candidate.rms_error
    worst = candidate.probe_errors[candidate.worst_probe]
    assert abs(worst) == pytest.approx(candidate.max_error)
    # A trim error is worst at the ends, not amidships.
    assert abs(condition.probes[candidate.worst_probe][0]) > 1.0


# --------------------------------------------------------------------------
# 4d. The metric weights itself
# --------------------------------------------------------------------------


def test_a_heel_error_hurts_more_on_a_wide_hull(tmp_path):
    """The self-weighting property, and the reason no weights are needed.

    The same heel error on a 40 m beam must score worse than on a 4 m beam,
    because the hull is further from the water.
    """
    from pylot_db.storage import Library

    scores = {}
    for beam in (4.0, 40.0):
        vertices = np.array(
            [
                [0.0, -beam / 2, 0.0], [60.0, -beam / 2, 0.0],
                [60.0, beam / 2, 0.0], [0.0, beam / 2, 0.0],
                [0.0, -beam / 2, 10.0], [60.0, -beam / 2, 10.0],
                [60.0, beam / 2, 10.0], [0.0, beam / 2, 10.0],
            ]
        )  # fmt: skip
        with Library.create(
            tmp_path / f"beam{beam}.pylot",
            vessel_name="x",
            origin_description="stern, centerline, keel",
            vertices=vertices,
            faces=BOX_FACES,
            is_xz_symmetric=True,
        ) as lib:
            add_condition_with_results(lib, trim=0.0, heel=0.0, z_origin=-4.0, condition_id="c")
            scores[beam] = select(lib, z_origin=-4.0, heel=0.02, **FILTERS).best.rms_error

    assert scores[40.0] > scores[4.0] * 5, f"{scores}"


# --------------------------------------------------------------------------
# 2. Hard filters exclude, never penalise
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("field", "stored", "asked"),
    [
        ("forward_speed", 2.0, 0.0),
        ("water_depth", 50.0, np.inf),
    ],
)
def test_a_mismatched_boundary_condition_is_excluded_not_ranked(library, field, stored, asked):
    """Even as the sole candidate.

    The previous implementation folded these into an additive penalty and
    always returned a "best", so a result at the wrong forward speed could be
    selected. A filter must filter.

    Density used to be a third of these and is not a filter any more: results
    are stored per unit density, so every database serves every density. See
    ``test_density_is_not_a_filter`` below.
    """
    add_condition_with_results(library, trim=0.0, heel=0.0, z_origin=-4.0, condition_id="c", **{field: stored})
    filters = dict(FILTERS)
    filters[field] = asked

    ranking = select(library, z_origin=-4.0, **filters)
    assert not ranking
    assert ranking.reason
    assert "invalid" in ranking.reason


def test_matching_settings_survive_the_filter(library):
    add_condition_with_results(library, trim=0.0, heel=0.0, z_origin=-4.0, condition_id="c", water_depth=50.0)
    ranking = select(library, z_origin=-4.0, **{**FILTERS, "water_depth": 50.0})
    assert len(ranking.candidates) == 1


def test_infinite_depth_matches_infinite_depth(drafts):
    assert select(drafts, z_origin=-4.0, **FILTERS)


# --------------------------------------------------------------------------
# 5. Empty outcomes are data, not exceptions
# --------------------------------------------------------------------------


def test_an_empty_library_returns_a_reason(library):
    ranking = select(library, z_origin=-4.0, **FILTERS)
    assert not ranking
    assert ranking.best is None
    assert "no results" in ranking.reason


def test_a_library_with_no_matching_settings_says_what_it_has(drafts):
    ranking = select(drafts, z_origin=-4.0, **{**FILTERS, "forward_speed": 9.0})
    assert not ranking
    assert "3 database(s) at other settings" in ranking.reason


def test_slopes_outside_the_valid_domain_are_refused(library):
    """The old signature took an arbitrary transform, which has no wrong value
    -- it could only check the shape. Three scalars can be checked against the
    domain they actually have to lie in: trim^2 + heel^2 <= 1.
    """
    with pytest.raises(ValueError):
        select(library, z_origin=-4.0, heel=1.5, trim=1.5, **FILTERS)


# --------------------------------------------------------------------------
# 3.2. Unusable candidates are ranked, not hidden
# --------------------------------------------------------------------------


def test_a_conflicted_candidate_still_appears_with_its_reason(library):
    """Dropping it would make the user's closest condition look nonexistent,
    when in fact it exists and needs a moment's clean-up.
    """
    condition = add_condition_with_results(library, trim=0.0, heel=0.0, z_origin=-4.0, condition_id="c")
    second = library.add_mesh(
        condition_id=condition.id,
        vertices=BOX_VERTICES,
        faces=BOX_FACES,
        pct=1.0,
        iterations=20,
        mesh_id="mesh-2",
    )
    library.add_result(mesh_id=second.id, data=make_dataset(), water_depth=np.inf, result_id="overlap")

    ranking = select(library, z_origin=-4.0, **FILTERS)
    assert len(ranking.candidates) == 1
    assert ranking.best.usable is False
    assert "conflict" in ranking.best.reason
    assert ranking.best.rms_error == pytest.approx(0.0, abs=1e-12), "still scored honestly"


def test_an_unusable_candidate_is_ranked_by_score_like_any_other(library):
    """A near conflicted condition outranks a distant clean one, and says why
    it cannot be used. Hiding it would silently prefer the worse match.
    """
    near = add_condition_with_results(library, trim=0.0, heel=0.0, z_origin=-4.0, condition_id="near")
    add_condition_with_results(library, trim=0.0, heel=0.0, z_origin=-9.0, condition_id="far")

    extra = library.add_mesh(
        condition_id=near.id,
        vertices=BOX_VERTICES,
        faces=BOX_FACES,
        pct=1.0,
        iterations=20,
        mesh_id="mesh-extra",
    )
    library.add_result(mesh_id=extra.id, data=make_dataset(), water_depth=np.inf, result_id="overlap")

    ranking = select(library, z_origin=-4.0, **FILTERS)
    assert [c.condition.id for c in ranking.candidates] == ["near", "far"]
    assert ranking.candidates[0].usable is False
    assert ranking.candidates[1].usable is True


# --------------------------------------------------------------------------
# 6. Delivery, and the user offset
# --------------------------------------------------------------------------


def test_delivering_a_candidate_builds_its_database(drafts):
    ranking = select(drafts, z_origin=-4.0, **FILTERS)
    selection = deliver(drafts, ranking.best, rho=1.025)

    assert selection.hyddb.n_frequencies == 3
    assert selection.candidate is ranking.best


def test_the_application_point_is_the_stored_one_plus_the_offset(drafts):
    """They are different things and must never be assigned to one another.

    The previous implementation wrote the selected point into the node's
    offset, destroying whatever correction the user had entered and leaving the
    two indistinguishable afterwards.
    """
    ranking = select(drafts, z_origin=-4.0, **FILTERS)
    stored = ranking.best.condition.application_point

    plain = deliver(drafts, ranking.best, rho=1.025)
    corrected = deliver(drafts, ranking.best, offset=(1.5, -0.5, 0.25), rho=1.025)

    assert np.allclose(plain.application_point, stored)
    assert np.allclose(corrected.application_point, stored + np.array([1.5, -0.5, 0.25]))
    assert np.allclose(ranking.best.condition.application_point, stored), "the stored point is untouched"


def test_ranking_does_not_build_databases(drafts):
    """Browsing must not cost the size of the library.

    If ranking materialised each candidate, a conflicted one would raise during
    a plain listing -- which is exactly what the previous test asserts must not
    happen.
    """
    ranking = select(drafts, z_origin=-4.0, **FILTERS)
    assert all(not hasattr(c, "hyddb") for c in ranking.candidates)

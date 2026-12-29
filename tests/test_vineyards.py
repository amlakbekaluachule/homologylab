"""Vineyard-lite: tracking diagram points along a path of clouds.

The continuity claim is the stability theorem, measured on a
seeded path: one point of a 16-gon moves radially outward in steps
of 0.04, and the loop's trajectory must move less per step than the
point does.  The birth/death claim is checked on a one-step jump:
a point teleports far away, so its old short H0 bar dies and a new
long one is born, while the H1 loop survives the jump.
"""

import math

import numpy as np
import pytest

from homologylab import pointclouds
from homologylab.vineyards import Trajectory, VineyardEvent, vineyard


def radial_path(steps=8, step_size=0.04):
    base = pointclouds.circle(16)
    clouds = []
    for s in range(steps):
        cloud = base.copy()
        cloud[0] = base[0] * (1.0 + step_size * s)
        clouds.append(cloud)
    return clouds


def test_loop_trajectory_is_continuous():
    clouds = radial_path()
    result = vineyard(clouds, max_dim=1)
    assert result.n_steps == 8
    loop = result.longest_trajectory(dim=1)
    assert loop is not None
    # Alive at every step, born exactly at the unperturbed loop.
    assert loop.first_step == 0 and loop.last_step == 7
    assert loop.point_at(0)[0] == pytest.approx(0.390, abs=0.01)
    assert loop.point_at(0)[1] == pytest.approx(1.848, abs=0.01)
    # Continuity: no single-step move exceeds the 0.04 the cloud
    # point itself moved (measured max: 0.027, on the birth; the
    # death does not move at all on this path).
    assert loop.max_step_change() <= 0.04
    assert loop.max_step_change() == pytest.approx(0.0264, abs=0.005)
    deaths = [d for _, d in loop.points]
    assert max(deaths) - min(deaths) < 1e-9
    # And it is never born or killed along the way.
    assert not any(
        e.dim == 1 and e.point[1] - e.point[0] > 1.0 for e in result.events)


def test_max_step_change_report():
    result = vineyard(radial_path(), max_dim=1)
    # The vineyard-wide report in H1 is the loop's own change: every
    # other H1 trajectory is a zero-persistence flicker.
    assert result.max_step_change(dim=1) == pytest.approx(0.0264, abs=0.005)
    assert result.max_step_change() >= result.max_step_change(dim=1)


def test_jump_flags_birth_and_death_in_h0():
    base = pointclouds.circle(16)
    jumped = base.copy()
    jumped[0] = np.array([6.0, 6.0])
    result = vineyard([base, jumped], max_dim=1)
    births = [e for e in result.events if e.kind == "birth" and e.dim == 0]
    deaths = [e for e in result.events if e.kind == "death" and e.dim == 0]
    # The moved point's old component bar (0, 0.39) dies, and its new
    # isolated bar (0, ~7.49) is born, both at step 1.
    assert any(e.step == 1 and e.point[1] == pytest.approx(0.390, abs=0.01)
               for e in deaths)
    assert any(e.step == 1 and e.point[1] > 7.0 for e in births)
    # The loop survives the jump as one trajectory (its birth moves
    # from the 16-gon spacing to the 15-gon spacing, 0.39 -> 0.77).
    loop = result.longest_trajectory(dim=1)
    assert loop.first_step == 0 and loop.last_step == 1
    assert loop.point_at(1)[0] == pytest.approx(0.765, abs=0.01)
    assert loop.point_at(1)[1] == pytest.approx(loop.point_at(0)[1])


def test_essential_h0_trajectory_spans_path():
    result = vineyard(radial_path(steps=4), max_dim=1)
    essential = [
        t for t in result.trajectories_in_dim(0)
        if any(math.isinf(d) for _, d in t.points)
    ]
    assert len(essential) == 1
    traj = essential[0]
    assert traj.first_step == 0 and traj.last_step == 3
    assert all(math.isinf(d) for _, d in traj.points)
    assert traj.max_step_change() == 0.0  # births are all 0 in H0


def test_min_persistence_filters_noise():
    clouds = radial_path(steps=3)
    full = vineyard(clouds, max_dim=1)
    # At the default min_persistence=0 the diagonal points (zero
    # persistence) are already untracked: H1 contributes only the
    # loop trajectory, however many zero-persistence pairs the
    # diagrams contain.
    assert len(full.trajectories_in_dim(1)) == 1
    assert len(full.diagrams[0]) > len(full.trajectories)
    filtered = vineyard(clouds, max_dim=1, min_persistence=0.5)
    # The 0.39-persistence H0 bars are now filtered out too; only
    # the essential H0 trajectory and the loop remain.
    assert len(filtered.trajectories) < len(full.trajectories)
    assert len(filtered.trajectories_in_dim(0)) == 1
    # The loop is untouched by the filter.
    loop = filtered.longest_trajectory(dim=1)
    assert loop is not None and loop.last_step == 2
    # Diagrams are kept unfiltered regardless.
    assert filtered.diagrams[0] == full.diagrams[0]


def test_single_cloud_and_validation():
    cloud = pointclouds.circle(10)
    result = vineyard([cloud], max_dim=1)
    assert result.n_steps == 1
    assert result.events == []
    assert all(t.first_step == 0 for t in result.trajectories)
    with pytest.raises(ValueError):
        vineyard([])
    with pytest.raises(ValueError):
        vineyard([cloud, pointclouds.circle(11)])  # shape changes
    with pytest.raises(ValueError):
        vineyard([cloud], max_dim=-1)
    with pytest.raises(ValueError):
        vineyard([cloud], min_persistence=-0.5)
    bad = cloud.copy()
    bad[0, 0] = math.nan
    with pytest.raises(ValueError):
        vineyard([bad])


def test_trajectory_point_at_out_of_range():
    traj = Trajectory(dim=1, steps=[2, 3], points=[(0.1, 0.5), (0.2, 0.6)])
    assert traj.point_at(1) is None
    assert traj.point_at(2) == (0.1, 0.5)
    assert traj.point_at(4) is None
    assert traj.max_step_change() == pytest.approx(0.1)
    event = VineyardEvent(step=1, kind="birth", dim=1, point=(0.1, 0.5))
    assert event.kind == "birth"

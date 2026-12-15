"""Coverage-balanced start-position sampling (no simulator needed)."""

import importlib.util
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "balanced_sampling", ROOT / "packages/simulator/src/simulator/utils/balanced_sampling.py"
)
balanced_sampling = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(balanced_sampling)
CoverageSampler = balanced_sampling.CoverageSampler
SharedCoverageSampler = balanced_sampling.SharedCoverageSampler

AREAS = {
    "green_block": (3.18, 3.58, 0.61, 1.00),
    "blue_block": (3.23, 3.60, 0.62, 1.00),
    "red_block": (3.19, 3.56, 0.62, 1.00),
}


def _sampler(**kwargs):
    sampler = CoverageSampler(seed=0, **kwargs)
    sampler.set_areas(AREAS)
    return sampler


def test_samples_stay_in_area_and_apart():
    sampler = _sampler()
    for _ in range(200):
        positions = sampler.sample(0, min_distance=0.10)
        for name, (x, y) in positions.items():
            x0, x1, y0, y1 = AREAS[name]
            assert x0 <= x <= x1 and y0 <= y <= y1
        points = list(positions.values())
        for a in range(3):
            for b in range(a + 1, 3):
                assert np.hypot(*np.subtract(points[a], points[b])) >= 0.10


def test_only_successes_count():
    sampler = _sampler()
    sampler.sample(0, 0.10)
    sampler.record(0, success=False)
    assert sum(c.sum() for c in sampler.counts.values()) == 0
    sampler.sample(0, 0.10)
    sampler.record(0, success=True)
    assert all(c.sum() == 1 for c in sampler.counts.values())


def test_full_cells_are_skipped():
    sampler = _sampler(nx=2, ny=1, target=3)
    x0, x1, y0, y1 = AREAS["green_block"]
    for _ in range(3):
        sampler.add_existing({"green_block": (x0 + 0.01, y0 + 0.01)})
    middle = (x0 + x1) / 2
    assert all(sampler.sample(0, 0.0)["green_block"][0] >= middle for _ in range(100))


def test_existing_data_loaded_before_areas_is_counted():
    sampler = CoverageSampler(seed=0)
    sampler.add_existing({"green_block": (3.30, 0.80)})
    sampler.set_areas(AREAS)
    assert sampler.counts["green_block"].sum() == 1


def test_fills_every_cell_close_to_the_minimum():
    sampler = _sampler()
    saved = 0
    while not sampler.complete() and saved < 1000:
        sampler.sample(0, 0.10)
        sampler.record(0, success=True)
        saved += 1
    print("demonstrations needed:", saved)
    assert sampler.complete() and saved < 450


def test_stuck_cells_are_reported_until_they_succeed():
    sampler = _sampler(nx=1, ny=1)
    for _ in range(6):
        sampler.sample(0, 0.10)
        sampler.record(0, success=False)
    assert len(sampler.stuck()) == 3 and "6 failures" in sampler.stuck()[0]
    sampler.sample(0, 0.10)
    sampler.record(0, success=True)
    assert sampler.stuck() == []


def test_edge_cells_want_more():
    sampler = _sampler(target=3, edge_target=5)
    t = sampler.targets["green_block"]
    assert t[0, 0] == 5 and t[0, 5] == 5 and t[5, 9] == 5
    assert t[5, 5] == 3 and t[1, 1] == 3
    assert not sampler.complete()
    for name in AREAS:
        sampler.counts[name][:] = t
    assert sampler.complete()


def test_shared_workers_count_together(tmp_path):
    path = str(tmp_path / "state.json")
    a = SharedCoverageSampler(path, seed=1, target=1)
    b = SharedCoverageSampler(path, seed=2, target=1)
    a.set_areas(AREAS)
    b.set_areas(AREAS)
    # both workers draw before either finishes: they must not pick the same cells
    pa = a.sample(0, 0.10)
    pb = b.sample(0, 0.10)
    for name in AREAS:
        assert a._cell(name, *pa[name]) != b._cell(name, *pb[name])
    a.record(0, True)
    b.record(0, False)
    a.refresh()
    b.refresh()
    for name in AREAS:
        assert a.counts[name].sum() == 1
        assert (a.counts[name] == b.counts[name]).all()
        assert a.fails[name].sum() == 1  # b's failure is visible to a too


def _total(sampler):
    return {name: int(c.sum()) for name, c in sampler.counts.items()}


def _check_two_envs(sampler):
    """One round of two envs (lockstep): env 0 succeeds, env 1 fails. Only env 0's positions may be counted,
    and in the cells they were drawn in (not env 1's)."""
    drawn = {env_id: sampler.sample(env_id, min_distance=0.10) for env_id in (0, 1)}
    sampler.record(0, True)
    sampler.record(1, False)
    assert _total(sampler) == {name: 1 for name in AREAS}
    for name in AREAS:
        cell = sampler._cell(name, *drawn[0][name])
        assert sampler.counts[name][cell] == 1
    # the next round: both succeed -> two more demonstrations per object
    for env_id in (0, 1):
        sampler.sample(env_id, min_distance=0.10)
    sampler.record(0, True)
    sampler.record(1, True)
    assert _total(sampler) == {name: 3 for name in AREAS}


def test_two_envs_in_one_process_are_counted_separately():
    _check_two_envs(_sampler())


def test_two_envs_shared_state_are_counted_separately(tmp_path):
    sampler = SharedCoverageSampler(str(tmp_path / "state.json"), seed=0)
    sampler.set_areas(AREAS)
    _check_two_envs(sampler)
    # a second process reading the same file sees the same totals
    other = SharedCoverageSampler(str(tmp_path / "state.json"), seed=1)
    other.set_areas(AREAS)
    other.refresh()
    assert _total(other) == {name: 3 for name in AREAS}

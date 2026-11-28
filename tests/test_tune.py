import numpy as np
import pytest

from policy.config import DEFAULT_PARAMS, load_params
from tools.expert.expert import EpisodeResult
from tools.tune.cem import BOUNDS, CEM, Outcome, scenario_split, summarize
from tools.tune.rollout import Batch
from tools.tune.search import SearchSpec, tune


def test_lexicographic_objective():
    fast = summarize([Outcome(True, 0.4, 80), Outcome(True, 0.4, 100)])
    slow = summarize([Outcome(True, 0.4, 100), Outcome(True, 0.4, 120)])
    precise = summarize([Outcome(True, 0.5, 200), Outcome(True, 0.5, 220)])
    incomplete = summarize([Outcome(True, 1.0, 30), Outcome(False, None, 1200)])
    assert precise.rank > fast.rank > slow.rank > incomplete.rank
    assert fast.median_steps == 90


def test_cem_updates_from_ranked_elites_and_preserves_types():
    search = CEM(seed=2, population=4, elite=2)
    samples = np.array([[0.1], [0.2], [0.4], [0.9]]) * np.ones(len(BOUNDS))
    metrics = [summarize([Outcome(True, q, 100)]) for q in [0.1, 0.3, 0.9, 0.8]]
    search.update(samples, metrics)
    np.testing.assert_allclose(search.mean, 0.65)
    np.testing.assert_allclose(search.sigma, 0.25)
    for row in search.sample():
        assert np.all((0 <= row) & (row <= 1))
        assert isinstance(search.decode(row).grasp_wait_steps, int)


def test_seed_split_pairs_all_tasks_with_disjoint_seeds():
    train, held_out = scenario_split(("a", "b"), range(2), range(100, 103))
    assert len(train) == 4 and len(held_out) == 6
    assert {s.seed for s in train} == {0, 1}
    assert {s.seed for s in held_out} == {100, 101, 102}
    with pytest.raises(ValueError, match="disjoint"):
        scenario_split(("a", "b"), range(2), range(1, 3))


@pytest.mark.parametrize("held_out_win", [False, True])
def test_search_validates_only_training_winner_and_exports_only_on_win(
    monkeypatch, tmp_path, held_out_win
):
    monkeypatch.setattr("tools.tune.search.venue_revision", lambda: "f864e36a")
    seen = []

    def dispatch(jobs):
        for job in jobs:
            is_held_out = job.scenarios[0].seed >= 10000
            seen.append((job.params, is_held_out))
            q = 0.5 if job.params == DEFAULT_PARAMS else job.params.cart_speed_mps + 0.5
            if is_held_out and not held_out_win and job.params != DEFAULT_PARAMS:
                q = 0.4
            yield Batch([EpisodeResult(case.seed, True, 100, q, [], 0.01)
                         for case in job.scenarios], 0.01)

    spec = SearchSpec(tasks="ex_bolt_m16_to_tray")
    out = tmp_path / "search"
    report = tune(spec, dispatch, out, backend="test")
    assert not any(is_held_out for _, is_held_out in seen[:-2])
    train_candidates = [params for params, held_out in seen[1:-2] if not held_out]
    winner = max(train_candidates, key=lambda p: p.cart_speed_mps)
    assert seen[-2:] == [(DEFAULT_PARAMS, True), (winner, True)]
    path = out / "config.json"
    assert path.is_file() == report["exported_config"] == held_out_win
    if held_out_win:
        assert load_params(path) == winner

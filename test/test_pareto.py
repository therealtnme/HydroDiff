import pytest

from pareto import analyze, dominates, frontier
from sampler_study import result_key


def point(fid, latency, name):
    return {"fid": fid, "ms_per_image": latency, "gen": {"name": name}}


def test_pareto_removes_only_dominated_points():
    fast_low_quality = point(20, 2, "fast")
    slow_high_quality = point(10, 5, "quality")
    dominated = point(21, 6, "bad")
    assert dominates(fast_low_quality, dominated)
    assert dominates(slow_high_quality, dominated)
    assert not dominates(fast_low_quality, slow_high_quality)
    assert frontier([fast_low_quality, slow_high_quality, dominated]) == [fast_low_quality, slow_high_quality]


def test_analyze_pairs_seeds_and_separates_eval_contexts():
    base = {"model_id": "model", "n": 100, "eval_id": "fixture", "ref_size": 100}
    rows = []
    for seed, offset in [(1, 0), (2, 1)]:
        for gen, fid, ms in [("fast", 20, 2), ("quality", 10, 5), ("dominated", 30, 6)]:
            rows.append({**base, "seed": seed, "gen": {"mode": gen}, "fid": fid + offset,
                         "ms_per_image": ms + offset, "compute": 0.5})
    reports = analyze(rows)
    assert len(reports) == 1
    assert reports[0]["shared_seeds"] == [1, 2]
    assert {row["gen"]["mode"] for row in reports[0]["frontier"]} == {"fast", "quality"}
    assert [row["gen"]["mode"] for row in reports[0]["dominated"]] == ["dominated"]


def test_analyze_refuses_unpaired_settings():
    common = {"model_id": "model", "n": 100, "eval_id": "fixture", "ref_size": 100,
              "fid": 10, "ms_per_image": 2, "compute": 0.5}
    rows = [{**common, "seed": seed, "gen": {"step": step}} for seed, step in [(1, 1), (2, 2)]]
    with pytest.raises(ValueError, match="no shared seeds"):
        analyze(rows)


@pytest.mark.parametrize("compute", [None, float("nan"), float("inf"), -0.1])
def test_analyze_rejects_invalid_compute_metadata(compute):
    row = {"model_id": "m", "n": 1, "eval_id": "e", "ref_size": 1, "seed": 1,
           "gen": {"steps": 4}, "fid": 1, "ms_per_image": 2, "compute": compute}
    with pytest.raises(ValueError, match="compute"):
        analyze([row])


def test_sampler_study_resume_key_includes_seed():
    assert result_key("dense: steps=16 seed=2", "model", 100, "fixture") != result_key(
        "dense: steps=16 seed=3", "model", 100, "fixture"
    )
    assert result_key("dense: steps=16", "model", 100, "fixture")[-1] == 0

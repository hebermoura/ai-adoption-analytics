import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import pandas as pd  # noqa: E402

from analysis import aht_effect, classify, csat_guardrail, first_flag_week, team_week  # noqa: E402
from generate_data import simulate  # noqa: E402


def _data(**kw):
    a, w = simulate(**kw)
    return a, w, team_week(w)


def test_generator_is_deterministic():
    _, w1 = simulate(seed=3, agents_per_team=4)
    _, w2 = simulate(seed=3, agents_per_team=4)
    pd.testing.assert_frame_equal(w1, w2)


def test_each_stuck_team_gets_its_own_diagnosis():
    _, _, tw = _data()
    assert classify(tw, "T07", 16)["status"] == "decaying"
    assert classify(tw, "T08", 16)["status"] == "low trust"
    assert classify(tw, "T09", 16)["status"] == "poor fit"
    assert all(classify(tw, t, 16)["status"] == "healthy" for t in ["T01", "T02", "T03", "T04", "T05", "T06", "T11", "T12"])


def test_late_starter_is_never_flagged():
    _, _, tw = _data()
    assert first_flag_week(tw, "T10") is None
    assert classify(tw, "T10", 9)["status"] in ("not started", "ramping")


def test_stuck_teams_are_flagged_before_the_end():
    _, _, tw = _data()
    for t in ["T07", "T08", "T09"]:
        assert first_flag_week(tw, t) <= 11


def test_naive_comparison_overstates_and_within_agent_is_close_to_truth():
    a, w, _ = _data()
    e = aht_effect(a, w, n_boot=100)
    assert abs(e["naive"]) > 2 * abs(e["truth"])
    assert abs(e["did"] - e["truth"]) < 5
    assert e["did_low"] < e["did"] < e["did_high"]


def test_with_no_real_time_saving_the_within_agent_estimate_is_near_zero():
    a, w, _ = _data(tool_effect=0.0)
    e = aht_effect(a, w, n_boot=100)
    assert abs(e["did"]) < 6  # the naive heavy-vs-light number would still look like a big win
    assert abs(e["naive"]) > 20


def test_satisfaction_guardrail_catches_only_the_poor_fit_team():
    _, w, _ = _data()
    g = csat_guardrail(w)
    assert g.loc[g["breach"], "team"].tolist() == ["T09"]

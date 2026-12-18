"""Adoption analytics for an AI assist tool: where is adoption healthy, where is it stuck, why, and what is it worth?

The main idea: usage alone does not tell you what to do. Usage and acceptance together do.

  low usage, suggestions accepted when used  -> a habit or awareness problem: coach, remind, make it the default
  low usage, suggestions mostly rejected     -> a trust or quality problem: fix or retrain before pushing adoption
  suggestions mostly rewritten               -> a fit problem for that queue: improve the content for that queue
  usage still climbing after a late start    -> wait: it is not failing yet
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from generate_data import SECONDS_SAVED

COST_PER_AGENT_HOUR = 28.0  # R$ (illustrative)
# thresholds used by the rules below
HEALTHY_USAGE, HEALTHY_ACCEPT = 0.55, 0.35
DECAY_RATIO, LOW_ACCEPT, HIGH_REJECT, HIGH_EDIT = 0.6, 0.30, 0.45, 0.45


def team_week(weekly: pd.DataFrame) -> pd.DataFrame:
    g = weekly.groupby(["team", "week"]).agg(contacts=("contacts", "sum"), shown=("shown", "sum"), accepted=("accepted", "sum"),
                                             edited=("edited", "sum"), rejected=("rejected", "sum"), csat=("csat", "mean")).reset_index()
    g["usage"] = g["shown"] / g["contacts"]
    s = g["shown"].replace(0, np.nan)
    g["accept_rate"], g["edit_rate"], g["reject_rate"] = g["accepted"] / s, g["edited"] / s, g["rejected"] / s
    g["hours_saved"] = (g["accepted"] * SECONDS_SAVED["accepted"] + g["edited"] * SECONDS_SAVED["edited"]) / 3600
    return g


def classify(tw: pd.DataFrame, team: str, as_of: int) -> dict:
    """What would a weekly adoption review say about this team using only data up to `as_of`?"""
    d = tw[(tw["team"] == team) & (tw["week"] <= as_of)].sort_values("week")
    started = d[d["usage"] >= 0.05]
    if started.empty or as_of - started["week"].iloc[0] + 1 < 3:
        return {"status": "not started", "usage": 0.0, "accept": np.nan, "reason": "usage has not begun"}
    since = as_of - started["week"].iloc[0] + 1
    last = d.tail(3)
    usage = last["shown"].sum() / last["contacts"].sum()
    shown = max(last["shown"].sum(), 1)
    acc, edi, rej = last["accepted"].sum() / shown, last["edited"].sum() / shown, last["rejected"].sum() / shown
    peak = d["usage"].max()
    recent2, prior2 = d.tail(2)["usage"].mean(), d.iloc[-4:-2]["usage"].mean() if len(d) >= 4 else 0
    base = {"usage": usage, "accept": acc, "edit": edi, "reject": rej, "peak": peak}
    if since <= 6 and recent2 > prior2 + 0.03 and usage < HEALTHY_USAGE:
        return {**base, "status": "ramping", "reason": "still climbing after a late or recent start"}
    if peak >= 0.4 and usage <= DECAY_RATIO * peak:
        return {**base, "status": "decaying", "reason": f"usage {usage:.0%} against a peak of {peak:.0%}"}
    if acc < LOW_ACCEPT and rej >= HIGH_REJECT:
        return {**base, "status": "low trust", "reason": f"{rej:.0%} of suggestions rejected"}
    if edi >= HIGH_EDIT and acc < LOW_ACCEPT:
        return {**base, "status": "poor fit", "reason": f"{edi:.0%} of suggestions rewritten"}
    if usage < HEALTHY_USAGE:
        return {**base, "status": "low usage", "reason": f"usage {usage:.0%}"}
    return {**base, "status": "healthy", "reason": "usage and acceptance in range"}


ACTION = {
    "decaying": "Habit problem: agents who use it accept it. Coach, make it the default view, review usage weekly.",
    "low trust": "Trust problem: most suggestions are rejected. Fix the content or retrain before pushing adoption.",
    "poor fit": "Fit problem: suggestions need heavy rewriting for this queue. Improve the knowledge for this queue first.",
    "low usage": "Find out why: usage is low without a clear quality signal. Interview agents.",
    "ramping": "Wait: usage is still climbing. Re-check in two weeks.",
    "not started": "Check the rollout: training or access may be missing.",
    "healthy": "Nothing to do. Use as the reference.",
}


def first_flag_week(tw: pd.DataFrame, team: str, bad: set[str] | None = None, start: int = 3) -> int | None:
    bad = bad or {"decaying", "low trust", "poor fit", "low usage"}
    for wk in range(start, int(tw["week"].max()) + 1):
        if classify(tw, team, wk)["status"] in bad:
            return wk
    return None


def value_left(tw: pd.DataFrame, statuses: dict[str, dict], recent: int = 4) -> pd.DataFrame:
    """Hours saved a week now versus what the team would save at the level of the healthy teams."""
    last = tw[tw["week"] > tw["week"].max() - recent]
    healthy = [t for t, s in statuses.items() if s["status"] == "healthy"]
    ref = last[last["team"].isin(healthy)]
    ref_usage = ref["shown"].sum() / ref["contacts"].sum()
    ref_saved_per_shown = ref["hours_saved"].sum() / ref["shown"].sum()
    rows = []
    for team, g in last.groupby("team"):
        actual = g["hours_saved"].sum() / recent
        potential = (g["contacts"].sum() / recent) * ref_usage * ref_saved_per_shown
        gap = max(potential - actual, 0.0)
        rows.append({"team": team, "status": statuses[team]["status"], "hours_saved_per_week": actual, "potential_hours_per_week": potential,
                     "gap_hours_per_week": gap, "value_left_per_year": gap * 52 * COST_PER_AGENT_HOUR})
    return pd.DataFrame(rows).sort_values("value_left_per_year", ascending=False).reset_index(drop=True)


def aht_effect(agents: pd.DataFrame, weekly: pd.DataFrame, post_weeks=(12, 16), n_boot: int = 500, seed: int = 0) -> dict:
    """Naive heavy-vs-light comparison, and a before/after comparison that removes who chooses to use the tool."""
    pre = weekly[weekly["week"] == 1].set_index("agent_id")["aht_sec"]
    post_w = weekly[(weekly["week"] >= post_weeks[0]) & (weekly["week"] <= post_weeks[1])]
    post = post_w.groupby("agent_id")["aht_sec"].mean()
    use = post_w.groupby("agent_id").apply(lambda d: d["shown"].sum() / d["contacts"].sum(), include_groups=False)
    saved = post_w.groupby("agent_id").apply(
        lambda d: (d["accepted"].sum() * SECONDS_SAVED["accepted"] + d["edited"].sum() * SECONDS_SAVED["edited"]) / d["contacts"].sum(), include_groups=False)
    df = pd.DataFrame({"pre": pre, "post": post, "use": use, "saved": saved}).dropna()
    heavy = (df["use"] >= df["use"].median()).to_numpy()

    def est(d, h):
        naive = d.loc[h, "post"].mean() - d.loc[~h, "post"].mean()
        did = (d.loc[h, "post"] - d.loc[h, "pre"]).mean() - (d.loc[~h, "post"] - d.loc[~h, "pre"]).mean()
        truth = -(d.loc[h, "saved"].mean() - d.loc[~h, "saved"].mean())
        return naive, did, truth

    naive, did, truth = est(df, heavy)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(df), len(df))
        d = df.iloc[idx].reset_index(drop=True)
        boots.append(est(d, (d["use"] >= d["use"].median()).to_numpy())[1])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"naive": naive, "did": did, "did_low": lo, "did_high": hi, "truth": truth, "n_heavy": int(heavy.sum()), "n_light": int((~heavy).sum())}


def csat_guardrail(weekly: pd.DataFrame, post_weeks=(12, 16), threshold: float = -0.08) -> pd.DataFrame:
    pre = weekly[weekly["week"] == 1].groupby("team")["csat"].mean()
    post = weekly[(weekly["week"] >= post_weeks[0]) & (weekly["week"] <= post_weeks[1])].groupby("team")["csat"].mean()
    out = pd.DataFrame({"csat_before": pre, "csat_after": post})
    out["change"] = out["csat_after"] - out["csat_before"]
    out["breach"] = out["change"] <= threshold
    return out.reset_index()

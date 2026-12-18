"""Simulate 16 weeks of an AI reply-assist tool rolled out to 12 customer-service teams (240 agents).

Each week, for each agent: contacts handled, suggestions shown, and what the agent did with them (accepted as
written, edited, or rejected), plus handling time and customer satisfaction.

Planted team stories (hidden from the analysis, which has to find them):
  T01-T06, T11, T12  healthy: usage climbs for a few weeks and stays high
  T07                habit decay: starts well, then usage fades although agents who use it still accept it
  T08                low trust: agents rarely use it and reject most suggestions
  T09                poor fit: a billing queue where suggestions need heavy rewriting; satisfaction dips slightly
  T10                late start: training was delayed, usage starts in week 8 (it should NOT be flagged as failing)

Faster agents adopt more, so comparing heavy and light users overstates what the tool does. That is a trap on
purpose: the analysis has to separate the tool's effect from who chooses to use it.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

WEEKS = 16
TEAMS = [f"T{i:02d}" for i in range(1, 13)]
SECONDS_SAVED = {"accepted": 60.0, "edited": 25.0}  # per contact where the suggestion was accepted / edited

PROFILE = {  # ceiling, start week, shape, (accept, edit, reject), csat dip per unit of usage
    "healthy": dict(ceil=0.72, start=2, shape="ramp", split=(0.50, 0.30, 0.20), csat=0.0),
    "T07": dict(ceil=0.65, start=2, shape="decay", split=(0.55, 0.28, 0.17), csat=0.0),
    "T08": dict(ceil=0.30, start=2, shape="ramp", split=(0.12, 0.25, 0.63), csat=0.0),
    "T09": dict(ceil=0.55, start=2, shape="ramp", split=(0.18, 0.57, 0.25), csat=0.22),
    "T10": dict(ceil=0.68, start=8, shape="ramp", split=(0.50, 0.30, 0.20), csat=0.0),
}


def team_curve(profile: dict, week: int) -> float:
    if week < profile["start"]:
        return 0.0
    x = week - profile["start"] + 1
    ramp = profile["ceil"] * (1 - np.exp(-x / 2.0))
    if profile["shape"] == "decay" and week > 5:
        return float(profile["ceil"] * np.exp(-0.13 * (week - 5)))
    return float(ramp)


def simulate(seed: int = 8, agents_per_team: int = 20, tool_effect: float = 1.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """tool_effect=0 switches off the real time saving (used as a control in tests)."""
    rng = np.random.default_rng(seed)
    rows_a, rows_w = [], []
    aid = 0
    for team in TEAMS:
        prof = dict(PROFILE.get(team, PROFILE["healthy"]))
        prof["ceil"] = prof["ceil"] * rng.normal(1.0, 0.06)                      # every team is a little different
        sp = np.array(prof["split"]) * (1 + rng.normal(0, 0.06, 3))
        prof["split"] = tuple(sp / sp.sum())
        for _ in range(agents_per_team):
            skill = rng.normal()                          # higher = faster, better agent
            base_aht = 420 - 40 * skill + rng.normal(0, 15)
            tenure = float(np.round(rng.gamma(2.0, 8.0), 1))
            propensity = np.exp(0.25 * skill + rng.normal(0, 0.25))  # faster agents adopt more
            rows_a.append({"agent_id": aid, "team": team, "tenure_months": tenure, "base_aht_sec": round(base_aht, 1)})
            for week in range(1, WEEKS + 1):
                contacts = int(rng.poisson(130))
                usage = float(np.clip(team_curve(prof, week) * propensity, 0, 0.95))
                shown = int(rng.binomial(contacts, usage))
                acc, edi, rej = rng.multinomial(shown, prof["split"]) if shown else (0, 0, 0)
                saved = tool_effect * (acc * SECONDS_SAVED["accepted"] + edi * SECONDS_SAVED["edited"]) / contacts
                aht = base_aht + rng.normal(0, 20) - saved
                csat = 4.40 + 0.10 * skill - prof["csat"] * usage + rng.normal(0, 0.12)
                rows_w.append({"agent_id": aid, "team": team, "week": week, "contacts": contacts, "shown": shown,
                               "accepted": int(acc), "edited": int(edi), "rejected": int(rej),
                               "aht_sec": round(aht, 1), "csat": round(float(csat), 3)})
            aid += 1
    return pd.DataFrame(rows_a), pd.DataFrame(rows_w)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=8)
    ap.add_argument("--out", type=Path, default=Path("data"))
    a = ap.parse_args()
    a.out.mkdir(exist_ok=True)
    agents, weekly = simulate(a.seed)
    agents.to_csv(a.out / "agents.csv", index=False)
    weekly.to_csv(a.out / "weekly.csv", index=False)
    print(f"wrote {len(agents)} agents and {len(weekly):,} agent-weeks to {a.out}")


if __name__ == "__main__":
    main()

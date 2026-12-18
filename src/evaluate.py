"""Run the adoption review on 16 weeks of data and write the report and charts."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from analysis import (COST_PER_AGENT_HOUR, ACTION, aht_effect, classify, csat_guardrail, first_flag_week, team_week, value_left)
from generate_data import TEAMS, simulate

GREEN, RED, GREY, BLUE, AMBER = "#1e8449", "#c0392b", "#aab7b8", "#2e86c1", "#d68910"
COST_NOTE = f"at R$ {COST_PER_AGENT_HOUR:.0f} per agent hour, 20 agents per team"
STORY = {"T07": "habit decay", "T08": "low trust", "T09": "poor fit", "T10": "late start"}  # planted, for checking only
STATUS_COLOR = {"decaying": RED, "low trust": RED, "poor fit": RED, "low usage": RED, "healthy": GREEN, "ramping": BLUE, "not started": GREY}


def main(out: Path = Path(__file__).resolve().parent.parent / "results", seed: int = 8) -> dict:
    out.mkdir(exist_ok=True)
    agents, weekly = simulate(seed)
    tw = team_week(weekly)
    last = int(tw["week"].max())
    status = {t: classify(tw, t, last) for t in TEAMS}
    value = value_left(tw, status)
    eff = aht_effect(agents, weekly)
    csat = csat_guardrail(weekly)
    flags = {t: first_flag_week(tw, t) for t in TEAMS}
    at9 = {t: classify(tw, t, 9)["status"] for t in TEAMS}

    # --- chart 1: adoption curves ---------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9, 4.4))
    for t in TEAMS:
        p = tw[tw["team"] == t]
        if t in STORY:
            ax.plot(p["week"], p["usage"] * 100, lw=2.4, color=STATUS_COLOR[status[t]["status"]] if t != "T10" else BLUE)
            ax.annotate(f"{t} {STORY[t]}", (last, p["usage"].iloc[-1] * 100), xytext=(6, 0), textcoords="offset points", fontsize=9, va="center")
        else:
            ax.plot(p["week"], p["usage"] * 100, lw=1, color=GREY)
    ax.plot([], [], color=GREY, label="healthy teams (8)")
    ax.set_xlim(1, last + 4)
    ax.set_xticks(range(1, last + 1))
    ax.set_xlabel("week since launch")
    ax.set_ylabel("% of contacts where a suggestion was shown")
    ax.set_title("Four teams tell four different stories, the other eight look alike")
    ax.legend(frameon=False, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "adoption_curves.png", dpi=150)
    plt.close(fig)

    # --- chart 2: usage vs acceptance map ---------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 5))
    rec = tw[tw["week"] > last - 3].groupby("team").agg(shown=("shown", "sum"), contacts=("contacts", "sum"), accepted=("accepted", "sum"))
    for t, r in rec.iterrows():
        x, y = r["shown"] / r["contacts"] * 100, r["accepted"] / max(r["shown"], 1) * 100
        ax.scatter(x, y, s=90, color=STATUS_COLOR[status[t]["status"]])
        ax.annotate(f"{t}", (x, y), xytext=(6, 4), textcoords="offset points", fontsize=9)
    ax.axvline(55, color=GREY, ls="--", lw=1)
    ax.axhline(30, color=GREY, ls="--", lw=1)
    ax.text(3, 62, "low usage, accepted when used\n= habit problem", fontsize=9, color=RED, va="top")
    ax.text(3, 3, "low usage, rejected\n= trust problem", fontsize=9, color=RED)
    ax.text(57, 3, "used but rewritten\n= fit problem", fontsize=9, color=RED)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 65)
    ax.set_xlabel("usage, last 3 weeks (%)")
    ax.set_ylabel("suggestions accepted as written, when shown (%)")
    ax.set_title("Usage alone does not say what to do. Usage plus acceptance does.")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "usage_vs_acceptance.png", dpi=150)
    plt.close(fig)

    # --- chart 3: what the tool really does to handling time --------------------------------------
    fig, ax = plt.subplots(figsize=(8, 3.8))
    labels = ["Heavy vs light users\n(naive)", "Change within agent\n(before vs after, vs light users)", "Real saving in the\nsimulation (known)"]
    vals = [eff["naive"], eff["did"], eff["truth"]]
    bars = ax.bar(labels, vals, color=[RED, BLUE, GREEN])
    ax.errorbar([1], [eff["did"]], yerr=[[eff["did"] - eff["did_low"]], [eff["did_high"] - eff["did"]]], color="black", capsize=5)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, 1.5, f"{v:.0f} s", ha="center", va="bottom", fontsize=11, weight="bold")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel("change in handling time (seconds)")
    ax.set_ylim(min(vals) - 6, 9)
    ax.set_title(f"Faster agents adopt more, so the naive comparison claims {eff['naive'] / eff['truth']:.1f}x the real saving")
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "handling_time_effect.png", dpi=150)
    plt.close(fig)

    # --- report ---------------------------------------------------------------------------------------
    lines = ["# Adoption review, week %d\n" % last, "| Team | Status | Usage | Accepted as written | Why | First flagged | What to do |", "|---|---|---|---|---|---|---|"]
    for t in TEAMS:
        s = status[t]
        if s["status"] == "healthy":
            continue
        lines.append(f"| {t} | {s['status']} | {s['usage']:.0%} | {s['accept']:.0%} | {s['reason']} | week {flags[t] or '-'} | {ACTION[s['status']]} |")
    lines += ["", f"Healthy teams: {sum(s['status'] == 'healthy' for s in status.values())} of {len(TEAMS)}.", "",
              "## Value left on the table (annualised, against the healthy teams)\n", value[value["status"] != "healthy"][["team", "status", "hours_saved_per_week", "potential_hours_per_week", "value_left_per_year"]].round(1).to_markdown(index=False), "",
              f"Total for the {int((value['status'] != 'healthy').sum())} teams that need action: R$ {value.loc[value['status'] != 'healthy', 'value_left_per_year'].sum():,.0f} a year ({COST_NOTE}).\n", "## Handling time\n",
              f"- Naive heavy vs light users: {eff['naive']:.1f} s", f"- Within-agent comparison: {eff['did']:.1f} s (95% CI {eff['did_low']:.1f} to {eff['did_high']:.1f})",
              f"- What the tool really saved in the simulation: {eff['truth']:.1f} s\n", "## Satisfaction guardrail\n", csat[csat["breach"]].round(3).to_markdown(index=False) or "none", "",
              "## Check on week 9 (could the review have been run earlier?)\n", pd.Series(at9).to_frame("status at week 9").T.to_markdown()]
    (out / "report.md").write_text("\n".join(lines))
    value.round(2).to_csv(out / "value_left.csv", index=False)
    print("\n".join(lines))
    return {"status": status, "value": value, "eff": eff, "csat": csat, "flags": flags, "at9": at9}


if __name__ == "__main__":
    main()

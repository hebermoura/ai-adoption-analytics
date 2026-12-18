# ai-adoption-analytics

**Launching an AI tool is the easy part. Which teams are not using it, why, and what is that worth?**

> Anonymized and modified data inspired by real operations I have worked with: 12 service teams, 240 agents and 16 weeks of an AI reply-assist tool. Company, customer and employee identifiers have been removed, and some details and values have been changed to protect confidential information. The results shown here illustrate the analytical approach and should not be interpreted as exact figures from any original operation.

## In one minute

| | |
|---|---|
| **Question** | The tool is live. Some teams use it, others do not. What should each team do next, and how do you know the tool is saving time at all? |
| **What I built** | A weekly adoption review. It reads usage and acceptance together and separates three different problems (habit, trust, fit), tells a late start apart from a failure, puts a value on what is left on the table, and measures the time saving in a way that is not fooled by who chooses to use the tool. |
| **Result** | 9 of 12 teams are healthy. Three need different actions: **T07** (habit decay, usage fell from 75% to 25% while those who use it still accept 56%), **T08** (trust: 63% of suggestions rejected), **T09** (fit: 58% rewritten, and satisfaction fell by 0.14). Together they leave about **R$ 53k a year** unused. The tool saves **about 16 seconds per contact**; comparing heavy and light users would have claimed 51. |
| **The honest part** | Decay was only visible by week 10 and the other two by week 8. The review does not predict, it reads. T10 started late and was correctly left alone. |
| **The catch** | The patterns are planted and the teams are simple. Real adoption has more causes and noisier data. The R$ figure is small because the simulated operation is small. The method scales, the number does not. |

![Adoption curves](results/adoption_curves.png)

## Why usage alone is not enough

Three teams look "behind", and each needs the opposite of what the others need.

![Usage against acceptance](results/usage_vs_acceptance.png)

| Pattern | Reading | What to do |
|---|---|---|
| Low usage, suggestions accepted when used | A habit problem. The tool works, people forget it | Coach, make it the default view, review weekly |
| Low usage, most suggestions rejected | A trust problem. Pushing adoption makes it worse | Fix the content or retrain, then push |
| Good usage, most suggestions rewritten | A fit problem for that queue. People use it and fix it | Improve the knowledge for that queue first |
| Usage still climbing after a late start | Not a problem yet | Wait two weeks and look again |

Rules in `src/analysis.py`, thresholds at the top so you can argue with them. A team is classified using only the data available up to that week, so you can see when each one would have been caught.

## A satisfaction guardrail

T09 uses the tool a lot, and it looks like a success on a usage dashboard. But satisfaction in that team fell by 0.14 points (the guardrail is -0.08), because heavily rewritten suggestions are slower and read worse. Pushing adoption there would have cost more than it saved. The guardrail is the reason to look at outcomes next to usage.

## Is the tool really saving time?

Agents who are faster and more experienced adopt the tool more. Comparing heavy and light users therefore credits the tool with what those agents were already doing.

![Naive versus within-agent](results/handling_time_effect.png)

The within-agent comparison looks at how each agent's handling time changed from before the launch, then compares heavy and light users on that change. In the simulation it recovers the true saving (-16 s, interval -21 to -9), and with the saving switched off it correctly finds about nothing while the naive comparison still shows a large win (a test covers this).

## What the review prints

`results/report.md` is the weekly output: a table of teams that need action with the reason, when they were first flagged and what to do; the value left on the table against the healthy teams; the time saving; and the satisfaction guardrail. Value uses R$ 28 per agent hour (an assumption, change it in `src/analysis.py`).

## Limitations

- **Anonymized and modified data.** The dataset is inspired by real operations, but details and values have been changed to protect confidential information. The analysis demonstrates the method on this adapted dataset; its results should not be interpreted as exact figures from any original operation.
- The time saving per accepted or edited suggestion (60 s and 25 s) is an assumption of the simulation. In real data you measure it.
- The within-agent estimate compares heavy and light users, who both use the tool, so it measures the difference in exposure rather than the full effect of the tool against no tool. A staggered rollout or a holdout team gives a cleaner answer; see `impact-measurement` in this series.
- Weekly counts per team are small, so one noisy week can move a team. In practice I would require two consecutive weeks before raising a flag.
- Nothing here looks at *why* a suggestion is rejected. That needs the text of the suggestion and the edit, which is the next thing to read.

## Run it

```bash
pip install -r requirements.txt
python src/generate_data.py      # writes data/agents.csv and data/weekly.csv
python src/evaluate.py           # writes results/report.md, value_left.csv and three charts
python -m pytest -q              # 7 tests
```

```
src/generate_data.py   simulate agents, teams and weekly usage with planted stories
src/analysis.py        classification rules, value left, within-agent estimate, guardrail
src/evaluate.py        runs the review and draws the charts
tests/                 each diagnosis, the late starter, the effect estimate, the guardrail
```

MIT license.

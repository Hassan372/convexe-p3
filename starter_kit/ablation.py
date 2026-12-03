"""Question 5.3: ablation study. Each variant is the full controller with ONE component switched off.

Run from starter_kit/:   python scripts/ablation.py
Prints the per-scenario score and hazard rate (20 training seeds per scenario) as LaTeX tables.
"""
import os
import sys

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)
sys.path.insert(0, os.path.join(_here, "..", "submissions"))
sys.path.insert(0, os.path.join(_here, ".."))

import numpy as np

from lander.evaluate import evaluate
from lander.scenarios import SCENARIOS
from lander.wind import GustEstimator
from submission import HazardCascade


def full(spec):
    return HazardCascade(spec)


def no_margin(spec):
    # 5.2 off: the safety margin is 1.645 * 0 = 0
    p = HazardCascade(spec)
    p.e_std = 0 * p.e_std
    return p


class NoHazards(HazardCascade):
    def _halfspaces(self, path, tgo):
        # 0 >= -1: constraints that are always true
        return [(np.zeros((self.N + 1, 2)), -np.ones(self.N + 1)) for _ in self.obstacles]


def no_hazards(spec):
    return NoHazards(spec)


def no_gust(spec):
    # gust estimator off: the controller never compensates the gust
    p = HazardCascade(spec)
    p.gust.enabled = False
    return p


def no_wind_plan(spec):
    # the planner believes there is no wind (the controller still knows it)
    calm = dict(spec, wind=dict(spec["wind"], mean=0.0, shear=0.0))
    p = HazardCascade(calm)
    p.spec_wind = spec["wind"]
    p.gust = GustEstimator(spec)
    return p


VARIANTS = ["full", "no_margin", "no_hazards", "no_gust", "no_wind_plan"]

if __name__ == "__main__":
    seeds, sids = range(20), list(SCENARIOS)
    score, hazard = {}, {}
    for name in VARIANTS:
        rows = evaluate(f"ablation:{name}", seeds, sids, processes=10)
        score[name] = [np.mean([r["score"] for r in rows if r["scenario"] == s]) for s in sids]
        hazard[name] = [np.mean([r["outcome"] == "hazard" for r in rows if r["scenario"] == s]) for s in sids]
        print(f"{name:13s} score {np.mean(score[name]):5.1f}   hazard {100 * np.mean(hazard[name]):4.1f} %")

    for title, table, fmt in [("Score", score, "{:.0f}"), ("Hazard rate (\\%)", hazard, "{:.0f}")]:
        print(f"\n% {title}")
        print(" & ".join(["Variant"] + sids + ["Mean"]) + r" \\")
        for name in VARIANTS:
            vals = table[name] if table is score else [100 * v for v in table[name]]
            cells = [fmt.format(v) for v in vals] + [fmt.format(np.mean(vals))]
            print(" & ".join([name.replace("_", " ")] + cells) + r" \\")

"""Question 5.3: failure analysis. Flies S05 without the 5.2 margin, finds a crash, and plots
the planned trajectories against the flown one.

Run from starter_kit/:   python scripts/failure_plot.py      ->  failure_S05.png
"""
import os
import sys

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)
sys.path.insert(0, os.path.join(_here, "..", "submissions"))
sys.path.insert(0, os.path.join(_here, ".."))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from lander.env import FuelLander
from lander.geometry import obstacle_polygons
from lander.scenarios import SCENARIOS
from ablation import no_margin

sc = SCENARIOS["S05"]
spec = sc.public_dict()

for seed in range(20):
    env, pol = FuelLander(sc), no_margin(spec)
    obs, info = env.reset(seed=seed)
    pol.reset()
    flown, plans, last = [], [], None
    while True:
        a = pol.act(obs, info)
        flown.append(info["state"][:2].copy())
        if pol.plan is not None and pol.plan is not last:     # a new plan was made
            plans.append(pol.plan["p"])
            last = pol.plan
        obs, _, term, trunc, info = env.step(a)
        if term or trunc:
            break
    if info["outcome"] == "hazard":
        break
print(f"S05 seed {seed}: {info['outcome']}")

flown = np.array(flown)
fig, ax = plt.subplots(figsize=(5, 5))
raw, _ = obstacle_polygons(spec)
for P, G in zip(raw, pol.obstacles):
    ax.fill(*np.array(P).T, color="0.6")
    ax.fill(*G.T, color="0.85", zorder=0)
for p in plans[::3]:
    ax.plot(p[:, 0], p[:, 1], color="tab:blue", lw=0.8, alpha=0.6)
ax.plot([], [], color="tab:blue", label="planned (every 3rd replan)")
ax.plot(flown[:, 0], flown[:, 1], color="tab:red", lw=2, label="flown")
ax.plot(*flown[-1], "x", color="k", ms=10, label="collision")
ax.set_xlim(-5, 5)
ax.set_ylim(-1, 10)
ax.set_aspect("equal")
ax.set_xlabel("x (m, pad frame)")
ax.set_ylabel("y (m)")
ax.legend(loc="upper right", fontsize=8)
ax.set_title(f"S05 without margin, seed {seed}")
fig.tight_layout()
fig.savefig("failure_S05.png", dpi=200)
print("saved failure_S05.png")

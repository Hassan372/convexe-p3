"""Question 5  """

import os
import sys

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)
sys.path.insert(0, os.path.join(_here, ".."))

import numpy as np
from scipy.spatial import ConvexHull

from lander.geometry import obstacle_polygons, closest_point_convex
from lander.params import R_X, R_Y
from lander.wind import known_wind
from my_cascade import CascadeController
from my_lcvx import LanderSOCP, is_lossless


def inflate(poly, rx, ry):
    # grow the polygon by the lander box
    corners = [(-rx, -ry), (rx, -ry), (rx, ry), (-rx, ry)]
    pts = []
    for v in poly:
        for c in corners:
            pts.append((v[0] + c[0], v[1] + c[1]))
    pts = np.array(pts)
    return pts[ConvexHull(pts).vertices]


class HazardCascade(CascadeController):

    def __init__(self, spec):
        super().__init__(gravity=spec["gravity"], spec=spec)

        # map limits
        c = 0.5 * (spec["pad"][0] + spec["pad"][1])
        lim = ((0.8 - c, 20.0 - 0.8 - c), 400 / 30.0 + 1.0 - (spec["pad"][2] + 0.6))

        # inflated obstacles
        self.margin = 0.0
        polys, _ = obstacle_polygons(spec)
        self.obstacles = [inflate(P, R_X + self.margin, R_Y + self.margin) for P in polys]

        # known wind
        self.wind = np.full(self.N, float(known_wind(spec["wind"], 0.0)))

        # SOCP with shear and obstacles
        self.G = LanderSOCP(self.p, self.N, self.g,
                            mode="fuel",
                            terminal="gate",
                            theta_max_deg=25.0,
                            gamma_deg=30.0,
                            glide_from=1,
                            thrust_frac=self.derate,
                            y_gate=self.y_gate, v_gate=self.v_gate,
                            x_tol=self.x_tol,
                            map_limits=lim,
                            shear=spec["wind"]["shear"],
                            n_obs=len(self.obstacles))

        self.scp_iters = 3
        self.slack_tol = 1e-3

    def _run_socp(self, s, tgo, halfspaces):
        return self.G.solve(s[:4], tgo, s[6], wind=self.wind, halfspaces=halfspaces,
                            allow_off=not self.hover_possible)

    def _halfspaces(self, path):
        # one tangent line per obstacle and node
        out = []
        for poly in self.obstacles:
            H = np.zeros((self.N + 1, 2))
            b = np.zeros(self.N + 1)
            for k in range(self.N + 1):
                q, _, n = closest_point_convex(poly, path[k])
                H[k] = n
                b[k] = n @ q
            out.append((H, b))
        return out

    def _no_obstacles(self):
        # constraints that are always true
        return [(np.zeros((self.N + 1, 2)), -np.ones(self.N + 1)) for _ in self.obstacles]

    def _first_path(self, s, tgo):
        # start from the old plan
        if self.plan is not None:
            old = self.plan
            t_old = np.arange(self.N + 1) * old["dt"]
            t_new = self.k_since / 50 + np.arange(self.N + 1) * tgo / self.N
            x = np.interp(t_new, t_old, old["p"][:, 0])
            y = np.interp(t_new, t_old, old["p"][:, 1])
            return np.c_[x, y]
        # or from the plan without obstacles
        sol = self._run_socp(s, tgo, self._no_obstacles())
        return None if sol is None else sol.p

    def _solve(self, s, tgo, certify=True):
        path = self._first_path(s, tgo)
        if path is None:
            return None

        # SCP
        for _ in range(self.scp_iters):
            sol = self._run_socp(s, tgo, self._halfspaces(path))
            if sol is None:
                return None
            if sol.slack <= self.slack_tol:
                break
            path = sol.p

        # search: keep only safe plans
        if certify and (sol.slack > self.slack_tol or not is_lossless(sol, 1e-3)):
            return None
        return dict(kind="lcvx", tgo=tgo, dt=tgo / self.N, p=sol.p, v=sol.v, a=sol.u, m=np.exp(sol.z),
                    sol=sol)


def make_policy(spec):
    return HazardCascade(spec)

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
    P = np.asarray(poly, float)
    corners = np.array([[-rx, -ry], [rx, -ry], [rx, ry], [-rx, ry]])
    pts = (P[:, None, :] + corners[None, :, :]).reshape(-1, 2)
    hull = ConvexHull(pts)
    return pts[hull.vertices]


class HazardCascade(CascadeController):

    def __init__(self, spec):
        super().__init__(gravity=spec["gravity"], spec=spec)
        self.spec = spec

        # map limits
        c = 0.5 * (spec["pad"][0] + spec["pad"][1])
        lim = ((0.8 - c, 20.0 - 0.8 - c), 400 / 30.0 + 1.0 - (spec["pad"][2] + 0.6))

        # obstacles (rocks, zones, terrain), inflated
        self.margin = 0.0
        raw, self.obs_kinds = obstacle_polygons(spec)
        self.obstacles = [inflate(P, R_X + self.margin, R_Y + self.margin) for P in raw]

        # shear is in the SOCP, the rest of the wind is constant
        self.wind_const = float(known_wind(spec["wind"], 0.0))

        # same SOCP as Q4 but with shear and obstacles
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

    def _halfspaces(self, pbar):
        # one half-plane per obstacle and node, tangent at the closest point
        out = []
        for poly in self.obstacles:
            H = np.zeros((self.N + 1, 2))
            b = np.zeros(self.N + 1)
            for k in range(self.N + 1):
                q, _, n = closest_point_convex(poly, pbar[k])
                H[k], b[k] = n, n @ q
            out.append((H, b))
        return out

    def _free_halfspaces(self):
        # always satisfied, used to solve without obstacles
        return [(np.zeros((self.N + 1, 2)), -np.ones(self.N + 1)) for _ in self.obstacles]

    def _initial_guess(self, s, tgo):
        # old plan if we have one, otherwise solve without obstacles
        if self.plan is not None:
            P = self.plan
            t_old = np.arange(self.N + 1) * P["dt"]
            t_new = self.k_since / 50 + np.arange(self.N + 1) * tgo / self.N
            return np.c_[np.interp(t_new, t_old, P["p"][:, 0]), np.interp(t_new, t_old, P["p"][:, 1])]
        sol = self.G.solve(s[:4], tgo, s[6], wind=self._wind(), halfspaces=self._free_halfspaces(),
                           allow_off=not self.hover_possible)
        return None if sol is None else sol.p

    def _wind(self):
        return np.full(self.N, self.wind_const)

    def _solve(self, s, tgo, certify=True):
        # a few SCP iterations
        pbar = self._initial_guess(s, tgo)
        if pbar is None:
            return None
        sol = None
        for _ in range(self.scp_iters):
            sol = self.G.solve(s[:4], tgo, s[6], wind=self._wind(), halfspaces=self._halfspaces(pbar),
                               allow_off=not self.hover_possible)
            if sol is None:
                return None
            if sol.slack <= self.slack_tol:
                break
            pbar = sol.p

        # during the search we only keep safe plans
        if certify and (sol.slack > self.slack_tol or not is_lossless(sol, 1e-3)):
            return None
        return dict(kind="lcvx", tgo=tgo, dt=tgo / self.N, p=sol.p, v=sol.v, a=sol.u, m=np.exp(sol.z),
                    sol=sol)


def make_policy(spec):
    return HazardCascade(spec)

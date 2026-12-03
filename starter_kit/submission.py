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
from lander.wind import known_wind, GustEstimator
from lander.controllers import CascadeController
from lander.lcvx import LanderSOCP, is_lossless


def inflate(poly, rx, ry):
    # grow the polygon by the lander box
    corners = [(-rx, -ry), (rx, -ry), (rx, ry), (-rx, ry)]
    pts = []
    for v in poly:
        for c in corners:
            pts.append((v[0] + c[0], v[1] + c[1]))
    pts = np.array(pts)
    return pts[ConvexHull(pts).vertices]


def gust_error_std(wind, kp, kd, t_max=16.0, dt=0.01):
    # std of the x tracking error due to the gust:  e'' = -kp e - kd e' + xi
    s, tau = wind["gust_std"], wind["gust_tau"]
    A = np.array([[0, 1, 0], [-kp, -kd, 1], [0, 0, -1 / tau]])
    Q = np.diag([0, 0, 2 * s * s / tau])
    P = np.diag([0, 0, s * s])
    std = [0.0]
    for _ in range(int(t_max / dt)):
        P = P + dt * (A @ P + P @ A.T + Q)
        std.append(np.sqrt(P[0, 0]))
    return np.arange(len(std)) * dt, np.array(std)


class HazardCascade(CascadeController):

    def __init__(self, spec):
        self.spec_wind = spec["wind"]
        self.gust = GustEstimator(spec)

        # softer gains in low gravity
        low_g = spec["gravity"] > -8.0
        if low_g:
            gains = dict(kp_trk=(1.5, 2.0), kd_trk=(2.5, 3.0))
        else:
            gains = dict(kp_trk=(3.0, 2.0), kd_trk=(3.5, 3.0))
        # replan every 0.2 s
        super().__init__(gravity=spec["gravity"], spec=spec, replan_every=10, **gains)

        # map limits
        c = 0.5 * (spec["pad"][0] + spec["pad"][1])
        lim = ((0.8 - c, 20.0 - 0.8 - c), 400 / 30.0 + 1.0 - (spec["pad"][2] + 0.6))

        # obstacles grown by the lander size
        polys, _ = obstacle_polygons(spec)
        self.obstacles = [inflate(P, R_X, R_Y) for P in polys]

        # known wind (shear added in the SOCP)
        self.wind = np.full(self.N, float(known_wind(spec["wind"], 0.0)))

        self.G = LanderSOCP(self.p, self.N, self.g,
                            mode="fuel",
                            terminal="gate",
                            theta_max_deg=25.0 if low_g else 20.0,
                            gamma_deg=30.0,
                            glide_from=1,
                            thrust_frac=self.derate,
                            y_gate=self.y_gate, v_gate=self.v_gate,
                            x_tol=self.x_tol,
                            map_limits=lim,
                            shear=spec["wind"]["shear"],
                            n_obs=len(self.obstacles))

        # 5.2: margin = 1.645 * std  (95 %)
        self.t_std, self.e_std = gust_error_std(spec["wind"], self.kp_trk[0], self.kd_trk[0])

    def reset(self):
        super().reset()
        self.gust.reset()
        self.a_prev = np.zeros(2)

    def act(self, obs, info=None):
        self.gust.update(info["state"], self.a_prev)
        self.a_prev = super().act(obs, info)
        return self.a_prev

    def _to_action(self, s, a_cmd, **kw):
        # cancel the gust (and the known wind when there is no plan)
        wind = self.gust.xi_hat
        if self.phase == "TERMINAL" or self.plan is None:
            wind += float(known_wind(self.spec_wind, s[1]))
        return super()._to_action(s, a_cmd - np.array([wind, 0.0]), **kw)

    def _terminal(self, s):
        # final descent to the pad centre
        v_ref = np.array([np.clip(-0.6 * s[0], -0.6, 0.6), -self.v_gate])
        a_cmd = np.array([0.0, -self.g]) + np.array([3.0, 3.0]) * (v_ref - s[2:4])
        engine = self.a_min(s[6]) < -self.g or s[3] < -self.v_gate
        return self._to_action(s, a_cmd, engine=engine)

    def _run_socp(self, s, tgo, halfspaces):
        # glide slope chosen so the lander starts inside the cone
        slope = 0.85 * (s[1] - self.y_gate) / max(abs(s[0]), 1.0)
        self.G.tg.value = min(np.tan(np.radians(30.0)), max(0.15, slope))
        return self.G.solve(s[:4], tgo, s[6], wind=self.wind, halfspaces=halfspaces,
                            allow_off=not self.hover_possible)

    def _halfspaces(self, path, tgo):
        # tangent half-planes, shifted by the margin
        t = np.arange(self.N + 1) * tgo / self.N
        margin = 1.645 * np.interp(t, self.t_std, self.e_std)
        out = []
        for poly in self.obstacles:
            H = np.zeros((self.N + 1, 2))
            b = np.zeros(self.N + 1)
            for k in range(self.N + 1):
                q, _, n = closest_point_convex(poly, path[k])
                H[k] = n
                b[k] = n @ q + margin[k] * abs(n[0])   # gust acts on x only
            out.append((H, b))
        return out

    def _first_path(self, s, tgo):
        # reuse the previous plan
        if self.plan is not None:
            old = self.plan
            t_old = np.arange(self.N + 1) * old["dt"]
            t_new = self.k_since / 50 + np.arange(self.N + 1) * tgo / self.N
            x = np.interp(t_new, t_old, old["p"][:, 0])
            y = np.interp(t_new, t_old, old["p"][:, 1])
            return np.c_[x, y]
        # first plan: above the obstacles, then down to the gate
        y_top = self.y_gate
        for P in self.obstacles:
            if P[:, 0].max() >= min(s[0], 0) and P[:, 0].min() <= max(s[0], 0):
                y_top = max(y_top, P[:, 1].max() + 0.3)
        y_top = min(y_top, max(s[1], self.y_gate))
        top, gate = np.array([0.0, y_top]), np.array([0.0, self.y_gate])
        half = self.N // 2
        return np.r_[np.linspace(s[:2], top, half + 1), np.linspace(top, gate, self.N - half + 1)[1:]]

    def _solve(self, s, tgo, certify=True):
        path = self._first_path(s, tgo)
        sol = self._run_socp(s, tgo, self._halfspaces(path, tgo))

        # reject plans that cut an obstacle
        if sol is None or sol.slack > 1e-3 or (certify and not is_lossless(sol, 1e-3)):
            return None
        return dict(kind="lcvx", tgo=tgo, dt=tgo / self.N, p=sol.p, v=sol.v, a=sol.u, m=np.exp(sol.z),
                    sol=sol)


def make_policy(spec):
    return HazardCascade(spec)

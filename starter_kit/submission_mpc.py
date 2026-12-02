"""Question 5 submission: convex receding-horizon (MPC) lander controller.

It extends the Q4 cascade controller (lander/controllers.py), whose planner is the lossless-convexification SOCP
of lander/lcvx.py solved from the measured state every 0.5 s. Three additions:

  1. Wind. The known mean wind and shear enter the SOCP dynamics, and the expected future gust
     xi_hat * exp(-t / tau) (from the provided GustEstimator) enters as a known drift on every interval.
     The terminal descent and the fallback law cancel the current wind as well.
  2. Hazards. Every rock and no-fly zone is inflated by the lander's bounding box (R_X, R_Y) plus a safety margin.
     At every node the plan must stay on the outer side of a separating half-plane (successive convexification):
     the half-plane is the tangent at the point of the inflated polygon closest to a reference trajectory
     (the previous plan, or at the first solve a path that passes over the hazards and descends above the pad).
     The half-plane constraints have slack variables, so the SOCP stays feasible.
  3. A hazard margin that can be tuned (and switched off for the ablation study).

Local test:  python -m lander.evaluate --policy submission_mpc.py --split train --n 20
For the leaderboard, zip a copy of this file renamed submission.py together with the lander/ folder.
"""
import numpy as np

from lander.controllers import CascadeController
from lander.geometry import closest_point_convex, to_pad
from lander.lcvx import LanderSOCP, is_lossless
from lander.model import main_action
from lander.params import LEG_DOWN, R_X, R_Y
from lander.wind import GustEstimator, known_wind


def _convex_hull(points):
    """Counter-clockwise convex hull (Andrew's monotone chain)."""
    pts = sorted({(float(x), float(y)) for x, y in points})
    if len(pts) <= 2:
        return np.array(pts)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.array(lower[:-1] + upper[:-1])


def inflate(poly, margin):
    """Minkowski sum of a convex polygon with the lander's bounding box (half-width R_X, half-height R_Y)."""
    corners = [(sx * (R_X + margin), sy * (R_Y + margin)) for sx in (-1, 1) for sy in (-1, 1)]
    return _convex_hull([np.asarray(v) + c for v in np.asarray(poly) for c in corners])


class Q5Controller(CascadeController):
    name = "LCvx MPC with wind and hazards"

    def __init__(self, spec, use_wind=True, use_hazards=True, margin=0.2, d_active=4.0,
                 kp_trk=(3.0, 2.0), kd_trk=(3.5, 3.0), term=(0.6, 0.6, 3.0), x_tol=0.5, ceiling=True,
                 cycle=False, replan_every=25, tgo_margin=1.1, cone_deg=None, t_cone=2.0, lead=0.0,
                 theta_plan=25.0):
        self.spec, self.wind = spec, spec["wind"]
        self.lead = lead            # lead time (s) added to the tilt command to offset the attitude-loop lag
        self.t_cone = t_cone        # duration of the final-approach cone before the gate (if cone_deg is given)
        self.cycle = cycle          # plan with the engine allowed off and pulse it, even if it could hover
        # engine cut-off height (pad frame): 1.5 m below the top edge of the map (episode ends at 400/30 + 3 m)
        self.y_cap = 400 / 30.0 + 3.0 - (spec["pad"][2] + LEG_DOWN) - 1.5 if ceiling else np.inf
        self.use_wind, self.use_hazards = use_wind, use_hazards
        self.margin, self.d_active = margin, d_active
        self.term = term            # terminal descent: lateral speed slope, lateral speed limit, lateral damping
        self.gust = GustEstimator(spec, enabled=use_wind)
        self.xi_hat, self.a_prev = 0.0, np.zeros(2)
        super().__init__(gravity=spec["gravity"], spec=spec, kp_trk=kp_trk, kd_trk=kd_trk, x_tol=x_tol,
                         replan_every=replan_every, tgo_margin=tgo_margin)
        # hazards in the pad frame, inflated by the bounding box of the lander
        self.haz = [inflate(to_pad(spec, h["poly"]), margin) for h in spec["hazards"]] if use_hazards else []
        # rebuild the planner with the known wind shear and one half-plane constraint per hazard
        c = 0.5 * (spec["pad"][0] + spec["pad"][1])
        lim = ((0.8 - c, 20.0 - 0.8 - c), 400 / 30.0 + 1.0 - (spec["pad"][2] + 0.6))
        self.G = LanderSOCP(self.p, self.N, self.g, mode="fuel", terminal="gate", theta_max_deg=theta_plan,
                            gamma_deg=30.0, glide_from=1, thrust_frac=self.derate, y_gate=self.y_gate,
                            v_gate=self.v_gate, x_tol=self.x_tol, map_limits=lim,
                            shear=self.wind["shear"] if use_wind else 0.0, n_obs=len(self.haz), cone_deg=cone_deg)
        self.tan_gamma0 = float(np.tan(np.radians(30.0)))

    def reset(self):
        super().reset()
        if hasattr(self, "gust"):
            self.gust.reset()
        self.xi_hat, self.a_prev = 0.0, np.zeros(2)
        self.theta_d_prev, self.omega_d = 0.0, 0.0

    # ------------------------------------------------------------------ attitude command with lead
    def _to_action(self, s, a_cmd, engine=True, theta_ff=None, omega_ref=0.0, c_ff=0.0):
        """Same as the cascade, but the tilt command is advanced by `lead` seconds of its own (filtered) rate
        of change, and that rate is fed to the attitude loop as the angular-rate reference."""
        if self.lead <= 0.0:
            return super()._to_action(s, a_cmd, engine, theta_ff, omega_ref, c_ff)
        theta_d = np.arctan2(-a_cmd[0], a_cmd[1]) if theta_ff is None else theta_ff
        theta_d = float(np.clip(theta_d, -self.theta_trk, self.theta_trk))
        self.omega_d = 0.7 * self.omega_d + 0.3 * (theta_d - self.theta_d_prev) / 0.02
        self.theta_d_prev = theta_d
        throttle = self._throttle(s, a_cmd) if engine else 0.0
        theta_cmd = theta_d + self.lead * self.omega_d
        return np.array([main_action(throttle), self._attitude(s, theta_cmd, self.omega_d, c_ff)])

    # ------------------------------------------------------------------ wind
    def _wind_now(self, s):
        """Current known wind plus the estimated gust (m/s^2)."""
        return float(known_wind(self.wind, s[1]) + self.xi_hat) if self.use_wind else 0.0

    def _wind_nodes(self, tgo):
        """Wind acceleration on each of the N intervals, apart from the shear term that the SOCP already
        carries: mean + shear * LEG_DOWN / 10 + expected gust at the middle of the interval."""
        if not self.use_wind:
            return None
        t = (np.arange(self.N) + 0.5) * tgo / self.N
        w = self.wind
        return w["mean"] + w["shear"] * LEG_DOWN / 10.0 + self.xi_hat * np.exp(-t / w["gust_tau"])

    # ------------------------------------------------------------------ hazards
    def _line_reference(self, s):
        """First reference: fly to a point above the pad that clears every hazard, then descend to the gate."""
        x0, y0 = s[0], s[1]
        y_wp = self.y_gate
        lo, hi = min(x0, 0.0), max(x0, 0.0)
        for poly in self.haz:
            if poly[:, 0].max() >= lo and poly[:, 0].min() <= hi:
                y_wp = max(y_wp, poly[:, 1].max() + 0.3)
        y_wp = min(y_wp, max(y0, self.y_gate))
        pts = np.array([[x0, y0], [0.0, y_wp], [0.0, self.y_gate]])
        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        arc = np.r_[0.0, np.cumsum(seg)]
        u = np.linspace(0.0, arc[-1], self.N + 1)
        return np.c_[np.interp(u, arc, pts[:, 0]), np.interp(u, arc, pts[:, 1])]

    def _hazard_reference(self, s, tgo):
        """Reference positions at the N+1 nodes of a new plan: the previous plan, or a simple line at first."""
        if self.plan is None:
            return self._line_reference(s)
        P = self.plan
        t_plan = np.arange(self.N + 1) * P["dt"]
        t_new = self.k_since / 50.0 + np.arange(self.N + 1) * tgo / self.N
        ref = np.c_[np.interp(t_new, t_plan, P["p"][:, 0]), np.interp(t_new, t_plan, P["p"][:, 1])]
        ref[0] = s[:2]
        return ref

    def _halfspaces(self, s, tgo):
        """One (H, b) per hazard: H[k] . r_k >= b[k], the tangent of the inflated hazard at the point closest
        to the reference node k. Nodes farther than d_active from the hazard get an inactive constraint."""
        ref = self._hazard_reference(s, tgo)
        out = []
        for poly in self.haz:
            H, b = np.zeros((self.N + 1, 2)), np.full(self.N + 1, -1e3)
            for k in range(1, self.N + 1):
                q, d, n = closest_point_convex(poly, ref[k])
                H[k] = n
                if d < self.d_active:
                    b[k] = n @ q
            out.append((H, b))
        return out

    # ------------------------------------------------------------------ planning with wind and hazards
    def _glide_slope(self, s):
        """Slope tan(gamma) of the glide cone with its apex at the gate. The cone must contain the current state,
        otherwise a start far from the pad and low (scenario S10) makes the SOCP infeasible."""
        dx = max(abs(s[0]), 1.0)
        return float(min(self.tan_gamma0, max(0.15, 0.85 * (s[1] - self.y_gate) / dx)))

    def _solve(self, s, tgo, certify=True):
        self.log["n_solves"] += 1
        self.G.tg.value = self._glide_slope(s)
        halfspaces = self._halfspaces(s, tgo) if self.haz else None
        sol = self.G.solve(s[:4], tgo, s[6], wind=self._wind_nodes(tgo), halfspaces=halfspaces,
                           t_cone=self.t_cone, allow_off=not self.hover_possible)
        if sol is None or (certify and not is_lossless(sol, 1e-3)):
            return None
        return dict(kind="lcvx", tgo=tgo, dt=tgo / self.N, p=sol.p, v=sol.v, a=sol.u, m=np.exp(sol.z), sol=sol)

    # ------------------------------------------------------------------ the two laws that ignore the plan
    def _fallback(self, s):
        v_ref = np.array([np.clip(-0.5 * s[0], -1.5, 1.5), -np.clip(0.5 * s[1], 0.6, 3.0)])
        a_cmd = np.array([-self._wind_now(s), -self.g]) + np.array([1.5, 2.0]) * (v_ref - s[2:4])
        engine = self.hover_possible or s[3] < v_ref[1] - 0.3
        return self._to_action(s, a_cmd, engine=engine)

    def _terminal(self, s):
        k, vmax, kd = self.term
        v_ref = np.array([np.clip(-k * s[0], -vmax, vmax), -self.v_gate])
        a_cmd = np.array([-self._wind_now(s), -self.g]) + np.array([kd, 3.0]) * (v_ref - s[2:4])
        engine = self.a_min(s[6]) < -self.g or s[3] < -self.v_gate
        return self._to_action(s, a_cmd, engine=engine)

    def _step(self, s):
        out = super()._step(s)
        if s[1] > self.y_cap and s[3] > 0.0:          # rising near the top of the map: cut the main engine
            out = np.array([-1.0, out[1]])
        return out

    # ------------------------------------------------------------------ main entry
    def act(self, obs, info=None):
        if self.cycle and self.hover_possible is None:
            self.hover_possible, self.phase = False, "POWERED"
        self.xi_hat =self.gust.update(info["state"], self.a_prev) if self.use_wind else 0.0
        out = super().act(obs, info)
        self.a_prev = out
        return out


def narrow_corridor(spec, limit=1.1):
    """True if hazards stand close to the pad on both sides (canyon walls): the free half-width on each side,
    after subtracting the half-width R_X of the lander, is below `limit` metres."""
    gaps = {-1: np.inf, 1: np.inf}
    for h in spec["hazards"]:
        poly = to_pad(spec, h["poly"])
        if poly[:, 1].min() > 4.0 or poly[:, 1].max() < 0.0:   # high above, or below, the landing height
            continue
        if poly[:, 0].max() < 0:
            gaps[-1] = min(gaps[-1], -poly[:, 0].max())
        elif poly[:, 0].min() > 0:
            gaps[1] = min(gaps[1], poly[:, 0].min())
    return max(gaps[-1], gaps[1]) - R_X < limit


def make_policy(spec):
    # replan every 0.2 s; plan with at most 20 degrees of tilt, because the side thrusters cannot flip a larger
    # tilt fast enough and the lander then swings sideways
    kw = dict(margin=0.1, replan_every=10, theta_plan=20.0)
    if spec["gravity"] > -8.0:
        # low gravity: the engine cannot hover and is pulsed; softer tracking gains and the full 25 degrees of
        # tilt avoid timeouts
        kw.update(kp_trk=(1.5, 2.0), kd_trk=(2.5, 3.0), theta_plan=25.0)
    if narrow_corridor(spec):
        kw.update(x_tol=0.2)                            # aim for the middle of the corridor
    return Q5Controller(spec, **kw)

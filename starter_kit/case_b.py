import numpy as np
import matplotlib.pyplot as plt

from lander.params import P
from lander.lcvx import LanderSOCP, solve_min_fuel, is_lossless
from lander.lcvx import LanderSOCP, solve_min_landing_error, is_lossless
from lander.pointmass import simulate

# ============================================================
# 1. PARAMETERS
# ============================================================

N = 40
gamma_deg = 45.0
theta_max_deg = 30.0
g = -10.0

# Full propellant tank
initial_fuel = 0.17
m0 = P.m_dry + initial_fuel

# Initial state: [x, y, vx, vy]
# MODIFY THESE VALUES to use your desired initial condition.
x0 = np.array([-6.0, 9.0, -6.0, 0.0])

gamma = np.radians(gamma_deg)
tan_gamma = np.tan(gamma)

# Search parameters
n_grid = 80
tol = 0.02


# ============================================================
# 2. BUILD AND SOLVE THE OPTIMIZATION PROBLEM (CASE B)
# ============================================================

best_sol, d_star, evaluations = solve_min_landing_error(
    p=P,
    x0=x0,
    m0=m0,
    N=N,
    g=g,
    n_grid=n_grid,
    tol=tol,
    certify=True,
    theta_max_deg=theta_max_deg,
    gamma_deg=gamma_deg
)

if best_sol is None:
    raise RuntimeError("No feasible certified solution was found.")


# ============================================================
# 3. REPORT RESULTS
# ============================================================

certified = is_lossless(best_sol)

print("\n========== CASE B: MINIMUM LANDING ERROR ==========")
print(f"Minimum landing error d*: {d_star:.6f} m")
print(f"Corresponding flight time: {best_sol.tgo:.4f} s")
print(f"Fuel consumption:          {best_sol.fuel:.6f} kg")
print(f"Fuel consumption:          {best_sol.fuel_s:.4f} s of full thrust")
print(f"Maximum relaxation gap:    {np.max(best_sol.relaxation_gap):.6e} m/s²")
print(f"Certified lossless:        {certified}")
print(f"Solver status:             {best_sol.status}")
print("===================================================\n")

if not certified:
    print("WARNING: The solution does not satisfy the losslessness certificate.")

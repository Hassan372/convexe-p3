import time
import numpy as np

from lander.params import P
from lander.lcvx import LanderSOCP, solve_min_fuel, is_lossless
from lander.nonconvex import nonconvex_baseline


# ============================================================
# 1. PARAMETERS
# ============================================================

N = 20
gamma_deg = 45.0
theta_max_deg = 30.0
g = -10.0

m0 = P.m_wet

# Same initial condition as the previous SOCP experiment
x0 = np.array([-6.0, 10.0, -2.0, -1.0])

n_starts = 12
seed = 0

n_grid = 80
tol = 0.02


# ============================================================
# 2. FIND THE OPTIMAL TIME OF FLIGHT USING THE SOCP
# ============================================================

print("\n==============================================")
print("       SOCP TIME-OF-FLIGHT OPTIMIZATION")
print("==============================================")

prob = LanderSOCP(
    p=P,
    N=N,
    g=g,
    mode="fuel",
    terminal="ground",
    theta_max_deg=theta_max_deg,
    gamma_deg=gamma_deg
)

t_start = time.perf_counter()

best_sol, evaluations = solve_min_fuel(
    prob,
    x0,
    m0=m0,
    n_grid=n_grid,
    tol=tol,
    certify=True
)

search_time = time.perf_counter() - t_start

if best_sol is None:
    raise RuntimeError("No feasible certified SOCP solution found.")

tf = best_sol.tgo

print(f"Optimal time of flight: {tf:.6f} s")
print(f"SOCP fuel consumption:  {best_sol.fuel:.6f} kg")
print(f"SOCP certified:         {is_lossless(best_sol)}")
print(f"Search computation time: {search_time:.4f} s")


# ============================================================
# 3. SOLVE THE SOCP AGAIN WITH FIXED N AND tf
# ============================================================

print("\n==============================================")
print("          FIXED-TIME SOCP SOLUTION")
print("==============================================")

t_start = time.perf_counter()

socp_sol = prob.solve(
    x0=x0,
    tgo=tf,
    m0=m0
)

socp_time = time.perf_counter() - t_start

if socp_sol is None:
    raise RuntimeError("The fixed-time SOCP failed.")

socp_fuel = socp_sol.fuel
socp_certified = is_lossless(socp_sol)

print(f"Time of flight:          {tf:.6f} s")
print(f"Fuel consumption:        {socp_fuel:.6f} kg")
print(f"Relaxation gap:          {np.max(socp_sol.relaxation_gap):.6e}")
print(f"Lossless relaxation:     {socp_certified}")
print(f"Solver status:           {socp_sol.status}")
print(f"Computation time:        {socp_time:.4f} s")


# ============================================================
# 4. SOLVE THE ORIGINAL NONCONVEX PROBLEM USING SLSQP
# ============================================================

print("\n==============================================")
print("       NONCONVEX SLSQP BASELINE")
print("==============================================")

t_start = time.perf_counter()

runs = nonconvex_baseline(
    x0=x0,
    tf=tf,
    m0=m0,
    N=N,
    n_starts=n_starts,
    seed=seed,
    p=P,
    g=g,
    gamma_deg=gamma_deg,
    theta_max_deg=theta_max_deg
)

baseline_total_time = time.perf_counter() - t_start

# Extract convergence and feasibility information
converged_runs = [run for run in runs if run["converged"]]
feasible_runs = [run for run in runs if run["feasible"]]

# Only feasible solutions are considered when comparing fuel
feasible_fuels = [run["fuel"] for run in feasible_runs]

if feasible_fuels:
    baseline_best_fuel = min(feasible_fuels)
    baseline_mean_fuel = np.mean(feasible_fuels)
else:
    baseline_best_fuel = np.nan
    baseline_mean_fuel = np.nan

baseline_mean_time = np.mean([run["time"] for run in runs])

print(f"Number of initial guesses: {n_starts}")
print(f"Converged runs:            {len(converged_runs)}/{n_starts}")
print(f"Feasible runs:             {len(feasible_runs)}/{n_starts}")
print(f"Best feasible fuel:        {baseline_best_fuel:.6f} kg")
print(f"Mean feasible fuel:        {baseline_mean_fuel:.6f} kg")
print(f"Total computation time:    {baseline_total_time:.4f} s")
print(f"Mean time per run:         {baseline_mean_time:.4f} s")


# ============================================================
# 5. COMPARISON TABLE
# ============================================================

print("\n")
print("=" * 90)
print("                  SOCP vs NONCONVEX BASELINE")
print("=" * 90)

print(f"Initial state: {x0}")
print(f"Initial mass:  {m0:.3f} kg")
print(f"N = {N}")
print(f"Fixed time of flight: {tf:.6f} s")

print("-" * 90)

print(
    f"{'Method':<22}"
    f"{'Fuel (kg)':>14}"
    f"{'Converged':>16}"
    f"{'Feasible':>14}"
    f"{'Time (s)':>14}"
)

print("-" * 90)

print(
    f"{'SOCP':<22}"
    f"{socp_fuel:>14.6f}"
    f"{'1/1':>16}"
    f"{'1/1':>14}"
    f"{socp_time:>14.4f}"
)

print(
    f"{'SLSQP (best)':<22}"
    f"{baseline_best_fuel:>14.6f}"
    f"{len(converged_runs)}/{n_starts:>14}"
    f"{len(feasible_runs)}/{n_starts:>12}"
    f"{baseline_total_time:>14.4f}"
)

print("-" * 90)

print(f"SOCP lossless certificate: {socp_certified}")

if np.isfinite(baseline_best_fuel):
    fuel_difference = baseline_best_fuel - socp_fuel

    print(f"\nFuel difference (SLSQP - SOCP): {fuel_difference:.6f} kg")

    if socp_fuel > 0:
        print(
            f"Relative fuel difference: "
            f"{100 * fuel_difference / socp_fuel:.4f} %"
        )

print("=" * 90)


# ============================================================
# 6. INDIVIDUAL SLSQP RUNS
# ============================================================

print("\nINDIVIDUAL SLSQP RESULTS")
print("-" * 65)

print(
    f"{'Run':<8}"
    f"{'Converged':<14}"
    f"{'Feasible':<12}"
    f"{'Fuel (kg)':<14}"
    f"{'Time (s)':<12}"
)

for i, run in enumerate(runs):

    print(
        f"{i+1:<8}"
        f"{str(run['converged']):<14}"
        f"{str(run['feasible']):<12}"
        f"{run['fuel']:<14.6f}"
        f"{run['time']:<12.4f}"
    )

print("-" * 65)
import numpy as np
import matplotlib.pyplot as plt

from lander.params import P
from lander.lcvx import LanderSOCP, solve_min_fuel, is_lossless
from lander.pointmass import simulate

# ============================================================
# 1. PARAMETERS
# ============================================================

N = 40
gamma_deg = 45.0
theta_max_deg = 30.0
g = -10.0

# Full propellant tank
m0 = P.m_wet

# Initial state: [x, y, vx, vy]
# MODIFY THESE VALUES to use your desired initial condition.
x0 = np.array([-6.0, 10.0, -2.0, -1.0])

gamma = np.radians(gamma_deg)
tan_gamma = np.tan(gamma)

# Search parameters
n_grid = 80
tol = 0.02


# ============================================================
# 2. BUILD AND SOLVE THE OPTIMIZATION PROBLEM
# ============================================================

prob = LanderSOCP(
    p=P,
    N=N,
    g=g,
    mode="fuel",
    terminal="ground",
    theta_max_deg=theta_max_deg,
    gamma_deg=gamma_deg
)

best_sol, evaluations = solve_min_fuel(
    prob,
    x0,
    m0=m0,
    n_grid=n_grid,
    tol=tol,
    certify=True
)

if best_sol is None:
    raise RuntimeError("No feasible certified solution was found.")

# Certification
certified = is_lossless(best_sol)

print("\n========== OPTIMAL LANDING SOLUTION ==========")
print(f"Time of flight:       {best_sol.tgo:.4f} s")
print(f"Fuel consumption:     {best_sol.fuel:.6f} kg")
print(f"Fuel consumption:     {best_sol.fuel_s:.4f} s of full thrust")
print(f"Landing error:        {best_sol.landing_error:.6e} m")
print(f"Maximum relaxation gap: {np.max(best_sol.relaxation_gap):.6e} m/s²")
print(f"Certified lossless:   {certified}")
print(f"Solver status:        {best_sol.status}")
print("==============================================\n")

if not certified:
    print("WARNING: The solution does not satisfy the losslessness certificate.")


# ============================================================
# 3. EXTRACT OPTIMAL TRAJECTORY AND THRUST
# ============================================================

t = best_sol.t
r = best_sol.p

# Time at the middle of each discretization interval
dt = best_sol.tgo / N
t_mid = t[:-1] + dt / 2

# Actual thrust magnitude (N)
T = best_sol.thrust
T_norm = np.linalg.norm(T, axis=1)

# Thrust limits
rho1 = P.rho1
rho2 = P.rho2

# Relaxation gap (m/s²)
gap = best_sol.relaxation_gap


# ============================================================
# 4. FIGURE 1: OPTIMAL TRAJECTORY AND GLIDE-SLOPE CONE
# ============================================================

fig1, ax1 = plt.subplots(figsize=(8, 7))

# Optimal trajectory
ax1.plot(
    r[:, 0], r[:, 1],
    "b-o",
    markersize=3,
    linewidth=2,
    label="Optimal trajectory"
)

# Initial and final positions
ax1.plot(r[0, 0], r[0, 1], "go", markersize=9, label="Initial position")
ax1.plot(r[-1, 0], r[-1, 1], "ro", markersize=9, label="Touchdown")

# Glide-slope cone (apex at the touchdown point)
xN, yN = r[-1]

y_cone = np.linspace(yN, max(r[:, 1]) * 1.05, 200)

x_left = xN - (y_cone - yN) / tan_gamma
x_right = xN + (y_cone - yN) / tan_gamma

ax1.fill_betweenx(
    y_cone,
    x_left,
    x_right,
    alpha=0.15,
    color="orange",
    label=fr"Glide-slope cone ($\gamma={gamma_deg:.0f}^\circ$)"
)

ax1.plot(x_left, y_cone, "r--", linewidth=1)
ax1.plot(x_right, y_cone, "r--", linewidth=1)

ax1.set_xlabel("Horizontal position x (m)")
ax1.set_ylabel("Vertical position y (m)")
ax1.set_title("Optimal landing trajectory")
ax1.grid(True)
ax1.axis("equal")
ax1.legend()


# ============================================================
# 5. FIGURE 2: THRUST MAGNITUDE AND THRUST LIMITS
# ============================================================

fig2, ax2 = plt.subplots(figsize=(9, 5))

ax2.plot(
    t_mid,
    T_norm,
    "b-o",
    markersize=3,
    label=r"$\|T_k\|$"
)

ax2.axhline(
    rho1,
    color="r",
    linestyle="--",
    label=fr"$\rho_1={rho1:.2f}$ N"
)

ax2.axhline(
    rho2,
    color="g",
    linestyle="--",
    label=fr"$\rho_2={rho2:.2f}$ N"
)

ax2.set_xlabel("Time (s)")
ax2.set_ylabel("Thrust magnitude (N)")
ax2.set_title("Optimal thrust profile")
ax2.grid(True)
ax2.legend()


# ============================================================
# 6. FIGURE 3: NODAL RELAXATION GAP
# ============================================================

fig3, ax3 = plt.subplots(figsize=(9, 5))

ax3.plot(
    t_mid,
    gap,
    "m-o",
    markersize=3,
    label=r"$\sigma_k-\|u_k\|$"
)

ax3.axhline(0, color="k", linestyle="--")

ax3.set_xlabel("Time (s)")
ax3.set_ylabel(r"$\sigma_k-\|u_k\|$ (m/s²)")
ax3.set_title("Nodal relaxation gap")
ax3.grid(True)
ax3.legend()


# ============================================================
# 7. FIGURE 4: FUEL CONSUMPTION AS A FUNCTION OF FLIGHT TIME
# ============================================================

# Keep only finite (feasible and certified) evaluations
feasible_evals = [
    (tf, fuel)
    for tf, fuel in evaluations
    if np.isfinite(fuel)
]

if not feasible_evals:
    raise RuntimeError("No feasible evaluations available for plotting.")

feasible_evals.sort(key=lambda item: item[0])

tf_values = np.array([item[0] for item in feasible_evals])
fuel_values = np.array([item[1] for item in feasible_evals])

fig4, ax4 = plt.subplots(figsize=(9, 5))

ax4.plot(
    tf_values,
    fuel_values,
    "b.-",
    markersize=6,
    label="Feasible evaluations"
)

# Optimal point
ax4.plot(
    best_sol.tgo,
    best_sol.fuel,
    "r*",
    markersize=15,
    label="Optimal solution"
)

ax4.set_xlabel(r"Time of flight $t_f$ (s)")
ax4.set_ylabel("Fuel consumption (kg)")
ax4.set_title("Fuel consumption versus time of flight")
ax4.grid(True)
ax4.legend()


# ============================================================
# 8. SIMULATE UNDER BOTH ACTUATION MODES
# ============================================================

def compare_trajectories(best_sol, P, x0, m0, g=-10.0, n_sub=40):
    """
    Simulate the optimal solution using accel and thrust modes.

    Compare the simulated trajectories with the planned trajectory.

    Returns:
        results: dictionary containing simulations, error histories,
                 and terminal position and velocity errors.
    """

    modes = ("accel", "thrust")
    results = {}

    # Planned trajectory
    t_plan = best_sol.t
    p_plan = best_sol.p
    v_plan = best_sol.v

    for mode in modes:

        # ----------------------------------------------------
        # Simulate
        # ----------------------------------------------------

        sim = simulate(
            best_sol,
            p=P,
            g=g,
            mode=mode,
            n_sub=n_sub,
            x0=x0,
            m0=m0
        )

        traj = sim["traj"]

        # Simulation time vector
        t_sim = np.linspace(0, best_sol.tgo, len(traj))

        # Extract simulated position and velocity
        p_sim = traj[:, :2]
        v_sim = traj[:, 2:4]

        # ----------------------------------------------------
        # Interpolate planned trajectory onto simulation grid
        # ----------------------------------------------------

        p_ref = np.column_stack([
            np.interp(t_sim, t_plan, p_plan[:, 0]),
            np.interp(t_sim, t_plan, p_plan[:, 1])
        ])

        v_ref = np.column_stack([
            np.interp(t_sim, t_plan, v_plan[:, 0]),
            np.interp(t_sim, t_plan, v_plan[:, 1])
        ])

        # ----------------------------------------------------
        # Calculate tracking errors
        # ----------------------------------------------------

        # Position error vector
        position_error_vector = p_sim - p_ref

        # Velocity error vector
        velocity_error_vector = v_sim - v_ref

        # Euclidean norms
        position_error = np.linalg.norm(
            position_error_vector, axis=1
        )

        velocity_error = np.linalg.norm(
            velocity_error_vector, axis=1
        )

        # ----------------------------------------------------
        # Terminal errors relative to planned terminal state
        # ----------------------------------------------------

        terminal_position_error = position_error[-1]
        terminal_velocity_error = velocity_error[-1]

        # Also retain errors relative to the landing conditions
        landing_position_error = sim["final_pos_err"]
        landing_velocity_error = sim["final_vel_err"]

        # ----------------------------------------------------
        # Store results
        # ----------------------------------------------------

        results[mode] = {
            "simulation": sim,
            "time": t_sim,
            "planned_position": p_ref,
            "planned_velocity": v_ref,
            "simulated_position": p_sim,
            "simulated_velocity": v_sim,
            "position_error_vector": position_error_vector,
            "velocity_error_vector": velocity_error_vector,
            "position_error": position_error,
            "velocity_error": velocity_error,
            "terminal_position_error": terminal_position_error,
            "terminal_velocity_error": terminal_velocity_error,
            "landing_position_error": landing_position_error,
            "landing_velocity_error": landing_velocity_error,
            "fuel": sim["fuel"],
            "thrust_violation": sim["thrust_violation"]
        }

        # ----------------------------------------------------
        # Display terminal results
        # ----------------------------------------------------

        print(f"\n========== {mode.upper()} MODE ==========")

        print(
            f"Terminal position tracking error: "
            f"{terminal_position_error:.8f} m"
        )

        print(
            f"Terminal velocity tracking error: "
            f"{terminal_velocity_error:.8f} m/s"
        )

        print(
            f"Landing position error (target): "
            f"{landing_position_error:.8f} m"
        )

        print(
            f"Landing velocity error (zero): "
            f"{landing_velocity_error:.8f} m/s"
        )

        print(f"Fuel consumed: {sim['fuel']:.6f} kg")

        print(
            f"Thrust violation: "
            f"{sim['thrust_violation']:.6f} N"
        )

    return results


# ============================================================
# 9. RUN BOTH SIMULATIONS
# ============================================================

simulations = compare_trajectories(
    best_sol=best_sol,
    P=P,
    x0=x0,
    m0=m0,
    g=g,
    n_sub=40
)


# ============================================================
# 10. FIGURE 5: PLANNED AND SIMULATED TRAJECTORIES
# ============================================================

fig5, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 7))

# Planned trajectory
ax1.plot(
    best_sol.p[:, 0],
    best_sol.p[:, 1],
    "k--",
    linewidth=2,
    label="Planned trajectory"
)

# Acceleration mode
ax1.plot(
    simulations["accel"]["simulated_position"][:, 0],
    simulations["accel"]["simulated_position"][:, 1],
    linewidth=1.8,
    label="Simulation (accel)"
)

# Thrust mode
ax1.plot(
    simulations["thrust"]["simulated_position"][:, 0],
    simulations["thrust"]["simulated_position"][:, 1],
    linewidth=1.8,
    label="Simulation (thrust)"
)

ax1.set_xlabel("Horizontal position x [m]")
ax1.set_ylabel("Vertical position y [m]")
ax1.set_title("Complete trajectories")
ax1.grid(True)
ax1.axis("equal")
ax1.legend()

# Zoom around touchdown
ax2.plot(
    best_sol.p[:, 0],
    best_sol.p[:, 1],
    "k--",
    linewidth=2,
    label="Planned trajectory"
)

ax2.plot(
    simulations["accel"]["simulated_position"][:, 0],
    simulations["accel"]["simulated_position"][:, 1],
    linewidth=1.8,
    label="Simulation (accel)"
)

ax2.plot(
    simulations["thrust"]["simulated_position"][:, 0],
    simulations["thrust"]["simulated_position"][:, 1],
    linewidth=1.8,
    label="Simulation (thrust)"
)

x_final = best_sol.p[-1, 0]
y_final = best_sol.p[-1, 1]

ax2.set_xlim(x_final - 0.2, x_final + 0.2)
ax2.set_ylim(y_final - 0.2, y_final + 0.2)

ax2.set_xlabel("Horizontal position x [m]")
ax2.set_ylabel("Vertical position y [m]")
ax2.set_title("Zoom near touchdown")
ax2.grid(True)
ax2.legend()
ax2.set_aspect("equal", adjustable="box")

plt.tight_layout()


# ============================================================
# 11. FIGURE 6: POSITION AND VELOCITY TRACKING ERRORS
# ============================================================

fig6, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 9))

# ------------------------------------------------------------
# Position tracking error
# ------------------------------------------------------------

ax1.plot(
    simulations["accel"]["time"],
    simulations["accel"]["position_error"],
    linewidth=2,
    label="Accel mode"
)

ax1.plot(
    simulations["thrust"]["time"],
    simulations["thrust"]["position_error"],
    linewidth=2,
    label="Thrust mode"
)

ax1.set_xlabel("Time [s]")
ax1.set_ylabel("Position error [m]")
ax1.set_title("Position tracking error")
ax1.grid(True)
ax1.legend()

# ------------------------------------------------------------
# Velocity tracking error
# ------------------------------------------------------------

ax2.plot(
    simulations["accel"]["time"],
    simulations["accel"]["velocity_error"],
    linewidth=2,
    label="Accel mode"
)

ax2.plot(
    simulations["thrust"]["time"],
    simulations["thrust"]["velocity_error"],
    linewidth=2,
    label="Thrust mode"
)

ax2.set_xlabel("Time [s]")
ax2.set_ylabel("Velocity error [m/s]")
ax2.set_title("Velocity tracking error")
ax2.grid(True)
ax2.legend()

plt.tight_layout()


# ============================================================
# 12. FIGURE 7: POSITION ERROR COMPONENTS
# ============================================================

fig7, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))

# Horizontal position error
for mode in ("accel", "thrust"):
    ax1.plot(
        simulations[mode]["time"],
        simulations[mode]["position_error_vector"][:, 0],
        linewidth=2,
        label=f"{mode.capitalize()} mode"
    )

ax1.axhline(0, color="k", linestyle="--", linewidth=0.8)
ax1.set_xlabel("Time [s]")
ax1.set_ylabel("Horizontal error [m]")
ax1.set_title("Horizontal position tracking error")
ax1.grid(True)
ax1.legend()

# Vertical position error
for mode in ("accel", "thrust"):
    ax2.plot(
        simulations[mode]["time"],
        simulations[mode]["position_error_vector"][:, 1],
        linewidth=2,
        label=f"{mode.capitalize()} mode"
    )

ax2.axhline(0, color="k", linestyle="--", linewidth=0.8)
ax2.set_xlabel("Time [s]")
ax2.set_ylabel("Vertical error [m]")
ax2.set_title("Vertical position tracking error")
ax2.grid(True)
ax2.legend()

plt.tight_layout()


# ============================================================
# 13. SUMMARY OF TERMINAL ERRORS
# ============================================================

print("\n")
print("=" * 65)
print("       COMPARISON OF TERMINAL TRACKING ERRORS")
print("=" * 65)

print(
    f"{'Actuation mode':<18}"
    f"{'Position error [m]':<24}"
    f"{'Velocity error [m/s]':<24}"
)

print("-" * 65)

for mode in ("accel", "thrust"):

    ep = simulations[mode]["terminal_position_error"]
    ev = simulations[mode]["terminal_velocity_error"]

    print(f"{mode:<18}{ep:<24.8e}{ev:<24.8e}")

print("=" * 65)

print("\n")
print("=" * 100)
print("             COMPARISON OF TERMINAL POSITION AND VELOCITY ERRORS")
print("=" * 100)

print(
    f"{'Actuation mode':<18}"
    f"{'Position error x [m]':<22}"
    f"{'Position error y [m]':<22}"
    f"{'Velocity error x [m/s]':<22}"
    f"{'Velocity error y [m/s]':<22}"
)

print("-" * 100)

for mode in ("accel", "thrust"):

    # Terminal position error components
    ep_x = simulations[mode]["position_error_vector"][-1, 0]
    ep_y = simulations[mode]["position_error_vector"][-1, 1]

    # Terminal velocity error components
    ev_x = simulations[mode]["velocity_error_vector"][-1, 0]
    ev_y = simulations[mode]["velocity_error_vector"][-1, 1]

    print(
        f"{mode:<18}"
        f"{ep_x:<22.6e}"
        f"{ep_y:<22.6e}"
        f"{ev_x:<22.6e}"
        f"{ev_y:<22.6e}"
    )

print("=" * 100)
# ============================================================
# 14. DISPLAY ALL FIGURES
# ============================================================

plt.show()


# ============================================================
# 15. RETURNED RESULTS
# ============================================================

# The dictionary 'simulations' contains all results.
#
# Examples:
#
# simulations["accel"]["terminal_position_error"]
# simulations["accel"]["terminal_velocity_error"]
#
# simulations["thrust"]["terminal_position_error"]
# simulations["thrust"]["terminal_velocity_error"]
#
# Complete error histories:
#
# simulations["accel"]["position_error"]
# simulations["accel"]["velocity_error"]
# simulations["thrust"]["position_error"]
# simulations["thrust"]["velocity_error"]
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from scipy.integrate import solve_ivp
import os

# ==================================
# 1. PHYSICAL PARAMETERS
# ==================================

m1 = 1.0
m2 = 1.0

L1 = 1.0
L2 = 1.0

g = 9.81

# Initial angles (degrees converted to radians)
theta1 = np.radians(120)
theta2 = np.radians(-10)

omega1 = 0.0
omega2 = 0.0

initial_state = [theta1, omega1, theta2, omega2]

duration = 20
fps = 30

os.makedirs("output", exist_ok=True)


# ==================================
# 2. EQUATIONS OF MOTION
# ==================================

def derivatives(t, state):

    theta1, omega1, theta2, omega2 = state

    delta = theta1 - theta2

    denominator = m1 + m2 - m2 * np.cos(delta)**2

    alpha1 = (
        m2 * g * np.sin(theta2) * np.cos(delta)
        - m2 * np.sin(delta) *
        (L1 * omega1**2 * np.cos(delta)
         + L2 * omega2**2)
        - (m1 + m2) * g * np.sin(theta1)
    ) / (L1 * denominator)

    alpha2 = (
        (m1 + m2) *
        (L1 * omega1**2 * np.sin(delta)
         - g * np.sin(theta2)
         + g * np.sin(theta1) * np.cos(delta))
        + m2 * L2 * omega2**2 *
        np.sin(delta) * np.cos(delta)
    ) / (L2 * denominator)

    return [omega1, alpha1, omega2, alpha2]


# ==================================
# 3. NUMERICAL SIMULATION
# ==================================

time_points = np.linspace(0, duration, duration * fps)

solution = solve_ivp(
    derivatives,
    [0, duration],
    initial_state,
    t_eval=time_points,
    method="DOP853",
    rtol=1e-9,
    atol=1e-9
)

if not solution.success:
    raise RuntimeError(solution.message)

states = solution.y.T

print("Simulation completed!")


# ==================================
# 4. CALCULATE POSITIONS
# ==================================

theta1_values = states[:, 0]
theta2_values = states[:, 2]

x1 = L1 * np.sin(theta1_values)

y1 = -L1 * np.cos(theta1_values)

x2 = x1 + L2 * np.sin(theta2_values)

y2 = y1 - L2 * np.cos(theta2_values)


# ==================================
# 5. CREATE ANIMATION
# ==================================

fig, ax = plt.subplots(figsize=(7, 7))

ax.set_title(
    "DOUBLE PENDULUM - CHAOTIC MOTION",
    fontsize=14
)

ax.set_xlim(-2.3, 2.3)
ax.set_ylim(-2.3, 2.3)

ax.set_aspect("equal")
ax.grid(True, alpha=0.3)

ax.set_xlabel("X Position (m)")
ax.set_ylabel("Y Position (m)")

rod, = ax.plot(
    [],
    [],
    "o-",
    linewidth=2.5,
    markersize=9
)

trail, = ax.plot([], [], "-", linewidth=1.2)

time_text = ax.text(
    0.03, 0.95, "",
    transform=ax.transAxes
)


def initialize():

    rod.set_data([], [])
    trail.set_data([], [])

    time_text.set_text("")

    return rod, trail, time_text


def animate(frame):

    rod.set_data(
        [0, x1[frame], x2[frame]],
        [0, y1[frame], y2[frame]]
    )

    start = max(0, frame - 180)

    trail.set_data(
        x2[start:frame + 1],
        y2[start:frame + 1]
    )

    time_text.set_text(
        f"Time: {time_points[frame]:.2f} seconds"
    )

    return rod, trail, time_text


animation = FuncAnimation(
    fig,
    animate,
    frames=range(0, len(time_points), 2),
    init_func=initialize,
    interval=1000 / fps,
    blit=True
)

animation.save(
    "output/double_pendulum_animation.gif",
    writer=PillowWriter(fps=fps)
)

plt.close(fig)

print("Animation saved successfully!")


# ==================================
# 6. ENERGY CONSERVATION
# ==================================

def calculate_energy(states):

    theta1, omega1, theta2, omega2 = states.T

    y1 = -L1 * np.cos(theta1)

    y2 = y1 - L2 * np.cos(theta2)

    v1_squared = (L1 * omega1)**2

    v2_squared = (
        v1_squared
        + (L2 * omega2)**2
        + 2 * L1 * L2 * omega1 * omega2
        * np.cos(theta1 - theta2)
    )

    kinetic = (
        0.5 * m1 * v1_squared
        + 0.5 * m2 * v2_squared
    )

    potential = (
        m1 * g * y1
        + m2 * g * y2
    )

    return kinetic + potential


energy = calculate_energy(states)

plt.figure(figsize=(9, 5))

plt.plot(time_points, energy)

plt.title("Double Pendulum Energy Conservation")

plt.xlabel("Time (seconds)")
plt.ylabel("Total Mechanical Energy (Joules)")

plt.grid(True)

plt.tight_layout()

plt.savefig(
    "output/energy_conservation.png",
    dpi=180
)

plt.show()

print("Energy graph saved!")

print("PROJECT COMPLETED SUCCESSFULLY!")

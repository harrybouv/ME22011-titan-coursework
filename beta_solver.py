import numpy as np
import matplotlib.pyplot as plt
from Titan_atm import atmospheric_profile


G = 6.67430e-11
M = 1.3452e23
R = 2574000
m = 2000
Cd = 1.2
A = 14


def state_deriv(t, state):
    x, y, vx, vy = state

    r = np.sqrt(x**2 + y**2)
    V = np.sqrt(vx**2 + vy**2)
    rho = atmospheric_profile(r - R)

    ax = -G * M * x / r**3 - rho * Cd * A * V * vx / (2 * m)
    ay = -G * M * y / r**3 - rho * Cd * A * V * vy / (2 * m)

    return np.array([vx, vy, ax, ay])


def step_rk(state_deriv, t, dt, z):
    k1 = state_deriv(t, z)
    k2 = state_deriv(t + dt / 2, z + dt * k1 / 2)
    k3 = state_deriv(t + dt / 2, z + dt * k2 / 2)
    k4 = state_deriv(t + dt, z + dt * k3)

    return z + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6


def solve_ivp(state_deriv, t0, tend, dt, z0):
    t = np.array([float(t0)])
    z = z0[:, np.newaxis]

    while t[-1] < tend:
        h = min(dt, tend - t[-1])

        znext = step_rk(state_deriv, t[-1], h, z[:, -1])

        t = np.append(t, t[-1] + h)
        z = np.column_stack((z, znext))

        if znext[0]**2 + znext[1]**2 <= R**2:
            break

    return t, z


def run_trajectory(beta):
    angle = np.radians(beta)

    x0 = 12000000
    y0 = 2000000
    vx0 = -6500 * np.cos(angle)
    vy0 = 6500 * np.sin(angle)

    initial_state = np.array([x0, y0, vx0, vy0])

    return solve_ivp(state_deriv, 0, 60000, 1, initial_state)


def find_apoapsis(states):
    heights = np.sqrt(states[0]**2 + states[1]**2) - R

    for i in range(1, len(heights) - 1):
        if heights[i] <= 0:
            break

        if heights[i] > heights[i - 1] and heights[i] >= heights[i + 1]:
            return heights[i], i

    raise ValueError("no apoapsis found")


def trajectory_error(beta):
    time, states = run_trajectory(beta)

    height, index = find_apoapsis(states)

    error = height - 9000000

    print("beta:", beta, "error:", error / 1000, "km")

    return error


def secant(beta1, beta2, tolerance=1000):
    error1 = trajectory_error(beta1)
    error2 = trajectory_error(beta2)

    for n in range(20):
        if abs(error2) < tolerance:
            return beta2

        if error2 == error1:
            raise ValueError("errors are equal")

        beta3 = beta2 - error2 * (beta2 - beta1) / (error2 - error1)

        beta1 = beta2
        error1 = error2

        beta2 = beta3
        error2 = trajectory_error(beta2)

    raise ValueError("Secant did not converge")


def main():
    beta = secant(4.88, 4.885)

    print("Calculated beta:", beta, "degrees")

    time, states = run_trajectory(beta)

    H_max, apoapsis_index = find_apoapsis(states)

    print("Apoapsis altitude:", H_max / 1000, "km")

    impact_found = states[0, -1]**2 + states[1, -1]**2 <= R**2

    if impact_found:
        print("Impact x:", states[0, -1] / 1000, "km")
        print("Impact y:", states[1, -1] / 1000, "km")
        print("Impact time:", time[-1], "s")
    else:
        print("No impact reached during this simulation")

    x = states[0] / 1000
    y = states[1] / 1000

    theta = np.linspace(0, 2 * np.pi, 200)

    plt.fill(
        R * np.cos(theta) / 1000,
        R * np.sin(theta) / 1000,
        color="orange",
        label="Titan"
    )

    plt.plot(x, y, label="Spacecraft")

    plt.scatter(x[0], y[0], color="blue", label="Start")

    plt.scatter(
        x[apoapsis_index],
        y[apoapsis_index],
        color="red",
        label="Apoapsis"
    )

    if impact_found:
        plt.scatter(x[-1], y[-1], color="black", label="Impact")

    plt.xlabel("x (km)")
    plt.ylabel("y (km)")
    plt.title(f"Trajectory: beta = {beta:.5f} degrees")
    plt.axis("equal")
    plt.grid()
    plt.legend()
    plt.show()


if __name__ == "__main__":
    main()
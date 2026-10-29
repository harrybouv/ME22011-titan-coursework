import numpy as np
import matplotlib.pyplot as plt
from Titan_atm import atmospheric_profile

G = 6.67430e-11
M = 1.3452e23
R = 2574000
m = 2000
Cd = 1.2
A = 14

data = np.loadtxt("titan_height_density.txt")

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

    return t, z


def main():
    beta =  4.884167459646686
    angle = np.radians(beta)

    x0 = 12000000
    y0 = 2000000
    vx0 = -6500 * np.cos(angle)
    vy0 = 6500 * np.sin(angle)

    initial_state = np.array([x0, y0, vx0, vy0])

    t0 = 0
    tend = 50000
    dt = 1

    time, states = solve_ivp(
        state_deriv, t0, tend, dt, initial_state
    )

    heights = np.sqrt(states[0] ** 2 + states[1] ** 2) - R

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
    plt.scatter(x[0], y[0], label="Start")
    plt.xlabel("x (km)")
    plt.ylabel("y (km)")
    plt.title(f"Trial trajectory: beta = {beta} degrees")
    plt.axis("equal")
    plt.grid()
    plt.legend()
    plt.show()


if __name__ == "__main__":
    main()
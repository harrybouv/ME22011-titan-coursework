import numpy as np


data = np.loadtxt("titan_height_density.txt")

z0 = data[:, 0]
rh0 = data[:, 1]


def atmospheric_profile(z):

    rho = np.interp(z, z0, rh0, left=rh0[0], right=0)

    return np.asarray(rho)


# Test code
if __name__ == '__main__':

    # Generate a table
    print('Altitude (m) | Density (kg/m^3)')

    # Function accepts single values
    print(f'{-1:12.1e} | {atmospheric_profile(-1).item():.3e}')
    print(f'{0:12.1e} | {atmospheric_profile(0).item():.3e}')

    # Function also accepts multiple values as a list or NumPy array
    heights = [0.1, 1, 10, 100, 1e3, 1e4, 1e5, 1e6]
    densities = atmospheric_profile(heights)
    for n, height in enumerate(heights):
        print(f'{height:12.1e} | {densities[n]:.3e}')
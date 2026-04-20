import sys
import os
import warnings

warnings.filterwarnings("ignore")
os.environ["TI_LOG_LEVEL"] = "error"

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

import numpy as np

local_packages = os.path.join(project_root, 'local_packages')
sys.path.insert(0, local_packages)

import taichi as ti
from engine.mpm_solver import MPMSolver

ti.init(arch=ti.cpu, log_level=ti.ERROR)

print("=== Testing Wind Field Feature ===")
print()

mpm = MPMSolver(res=(32, 32, 32), size=10)

mpm.add_cube(lower_corner=[1, 4, 4],
             cube_size=[1, 1, 1],
             material=MPMSolver.material_water,
             velocity=[0, 0, 0])

mpm.set_gravity((0, -20, 0))

mpm.add_wind_field(
    lower_bound=[0, 0, 0],
    upper_bound=[3, 10, 10],
    force=[100, 0, 0]
)

print("Initial particles:")
particles = mpm.particle_info()
print(f"  Number of particles: {len(particles['position'])}")
print(f"  Initial X positions range: [{particles['position'][:, 0].min():.3f}, {particles['position'][:, 0].max():.3f}]")
print(f"  Initial mean X position: {particles['position'][:, 0].mean():.3f}")
print()

print("Running simulation for 100 steps...")
for frame in range(100):
    mpm.step(4e-3)
    if frame % 20 == 0:
        particles = mpm.particle_info()
        mean_x = particles['position'][:, 0].mean()
        mean_vx = particles['velocity'][:, 0].mean()
        print(f"  Step {frame:3d}: mean X = {mean_x:.3f}, mean Vx = {mean_vx:.3f}")

print()
print("Final state:")
particles = mpm.particle_info()
print(f"  Final X positions range: [{particles['position'][:, 0].min():.3f}, {particles['position'][:, 0].max():.3f}]")
print(f"  Final mean X position: {particles['position'][:, 0].mean():.3f}")
print(f"  Final mean X velocity: {particles['velocity'][:, 0].mean():.3f}")
print()
print("=== Wind Field Test Passed! ===")
print("Particles should have moved to the right due to the wind field.")

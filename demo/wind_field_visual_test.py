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

ti.init(arch=ti.cpu)

print("=" * 60)
print("Wind Field Visual Test")
print("=" * 60)
print()
print("Scene setup:")
print("  - Simulation size: 10 units, 64x64x64 resolution")
print("  - Wind field: X from 0 to 3, Y from 0 to 10, Z from 0 to 10")
print("  - Wind force: (150, 0, 0) - pushing particles to the right")
print("  - Particles: water cube at (1, 4, 4) with size 1x1x1")
print("  - Gravity: (0, -30, 0)")
print()

mpm = MPMSolver(res=(64, 64, 64), size=10)

mpm.add_cube(lower_corner=[1, 4, 4],
             cube_size=[1, 1, 1],
             material=MPMSolver.material_water,
             velocity=[0, 0, 0])

mpm.set_gravity((0, -30, 0))

mpm.add_wind_field(
    lower_bound=[0, 0, 0],
    upper_bound=[3, 10, 10],
    force=[150, 0, 0]
)

gui = ti.GUI("Wind Field Test", res=800, background_color=0x112F41)

colors = np.array([0x068587, 0xED553B, 0xEEEEF0, 0xFFFF00], dtype=np.uint32)

print("Press ESC to exit. Press SPACE to pause/resume.")
print()

paused = False
frame = 0

while gui.running:
    for e in gui.get_events(ti.GUI.PRESS):
        if e.key == ti.GUI.ESCAPE:
            gui.running = False
        elif e.key == ti.GUI.SPACE:
            paused = not paused
            print(f"Paused: {paused}")

    if not paused:
        mpm.step(4e-3)
        frame += 1

    particles = mpm.particle_info()
    np_x = particles['position'] / 10.0

    screen_x = ((np_x[:, 0] + np_x[:, 2]) / 2**0.5) - 0.2
    screen_y = np_x[:, 1]
    screen_pos = np.stack([screen_x, screen_y], axis=-1)

    gui.circles(screen_pos, radius=2.0, color=colors[particles['material']])

    gui.line((0.0, 0.0), (0.3, 0.0), color=0xFF0000, radius=3)
    gui.line((0.3, 0.0), (0.3, 1.0), color=0xFF0000, radius=3)

    mean_x = particles['position'][:, 0].mean()
    mean_vx = particles['velocity'][:, 0].mean()

    gui.text(f"Frame: {frame}", pos=(0.02, 0.98), color=0xFFFFFF, font_size=20)
    gui.text(f"Mean X: {mean_x:.2f}", pos=(0.02, 0.93), color=0xFFFFFF, font_size=20)
    gui.text(f"Mean Vx: {mean_vx:.2f}", pos=(0.02, 0.88), color=0xFFFFFF, font_size=20)

    wind_zone_text = "Wind Zone (X < 3)"
    gui.text(wind_zone_text, pos=(0.02, 0.83), color=0xFF6666, font_size=16)

    if frame % 50 == 0 and not paused:
        print(f"Frame {frame:4d}: Mean X = {mean_x:6.3f}, Mean Vx = {mean_vx:6.3f}")

    gui.show()

print()
print("=" * 60)
print("Test completed!")
print("=" * 60)

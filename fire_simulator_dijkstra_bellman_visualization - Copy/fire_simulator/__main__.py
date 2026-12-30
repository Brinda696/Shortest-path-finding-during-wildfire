# fire_simulator/__main__.py
import os
import numpy as np

from .fire_grid        import FireGrid
from .fire_simulation  import FireSimulation
from .visualize        import save_static_map, visualize_fire
from .prepare_data     import validate_alignment
from . import lcm10

# ── Land-cover tables: official LCM-10 legend, defined once in lcm10.py ──────
CLASS_TO_FLAMM  = lcm10.FLAMMABILITY
CLASS_COLOR_MAP = lcm10.COLORS
CLASS_NAME_MAP  = lcm10.LEGEND


def main():
    # ── Simulation parameters ────────────────────────────────────────────
    dt                 = 1.0          # seconds per step
    wind_speed_mu      = 10.0         # m/s
    wind_speed_sigma   = 1.0          # m/s
    wind_dir_mu_rad    = -np.pi / 4   # fire is pushed toward this MATHS angle: 0=east, +90deg=north
    wind_dir_sigma_rad = 0.05
    steps_per_frame    = 40           # 60 steps x dt = 1 simulated minute per frame
    delay_sec          = 0.2

    RECORD        = False  # set True only after FFmpeg is installed
    RECORD_PATH   = "my_fire_dijkstra.mp4"          # written to the folder you run from
    INITIAL_FIRE  = None                            # e.g. (100, 60) to start a fire without clicking

    # ── Data: the PREPARED rasters (run `python -m fire_simulator.prepare_data` once) ──
    pkg_dir = os.path.dirname(__file__)
    lc_path  = os.path.join(pkg_dir, "data", "sample_lc_native.tif")
    dem_path = os.path.join(pkg_dir, "data", "sample_dem_native.tif")
    for p in (lc_path, dem_path):
        if not os.path.exists(p):
            raise SystemExit(f"Missing {p}\nRun:  python -m fire_simulator.prepare_data")

    # One check, one place: same shape / CRS / transform, finite DEM.
    _, elevation = validate_alignment(lc_path, dem_path)

    grid = FireGrid.from_raster(lc_path, CLASS_TO_FLAMM)
    print(f"Elevation: {float(elevation.min()):.0f} .. {float(elevation.max()):.0f} m  "
          f"| grid {grid.rows}x{grid.cols} | cell {grid.cell_size:.1f} m")

    save_static_map(
        grid,
        class_color_map=CLASS_COLOR_MAP,
        class_name_map=CLASS_NAME_MAP,
        unknown_color=(0.6, 0.8, 1.0),
        unknown_label="Not in legend",
        output_path="landcover_and_flammability.png",
    )

    sim = FireSimulation(
        grid=grid, dt=dt,
        wind_speed_mu=wind_speed_mu, wind_speed_sigma=wind_speed_sigma,
        wind_dir_mu_rad=wind_dir_mu_rad, wind_dir_sigma_rad=wind_dir_sigma_rad,
    )
    if INITIAL_FIRE is not None:
        sim.ignite(*INITIAL_FIRE)

    # (row, column) grid coordinates, NOT lat/lon.
    #start = (grid.rows // 2, grid.cols // 10)
    #goal  = (grid.rows // 2, (grid.cols * 9) // 10)

    start = (104, 116)
    goal  = (107, 219)

    visualize_fire(
        sim, CLASS_COLOR_MAP, delay_sec, steps_per_frame,
        record=RECORD, record_path=RECORD_PATH, record_fps=1,
        start=start, goal=goal, elevation=elevation,
        path_stride=1,            # plan on the native ~9 m grid: fast and exact
        unknown_color=(0.6, 0.8, 1.0),
        replan_every_frames=1,
        walking_speed_mps=1.2,       # assumed average walking speed
        uphill_seconds_per_m=6.0,    # assumed extra seconds per metre climbed
        fire_safety_margin_s=10.0,   # predicted fire should arrive at least 60 s later
    )


if __name__ == "__main__":
    main()

# fire_simulator/fire_model.py

import numpy as np
from .fire_grid import FireGrid

# 8-connected neighbor offsets, plus their (dx,dy) for wind alignment
# Note: dx is +x step (cols), dy is –y step (rows), matching your old convention.
_NEIGHBORS = [
    {'shift': (-1, -1), 'dx': -1, 'dy': +1},
    {'shift': (-1,  0), 'dx':  0, 'dy': +1},
    {'shift': (-1, +1), 'dx': +1, 'dy': +1},
    {'shift': ( 0, -1), 'dx': -1, 'dy':  0},
    {'shift': ( 0, +1), 'dx': +1, 'dy':  0},
    {'shift': (+1, -1), 'dx': -1, 'dy': -1},
    {'shift': (+1,  0), 'dx':  0, 'dy': -1},
    {'shift': (+1, +1), 'dx': +1, 'dy': -1},
]

def update_fire(grid: FireGrid, dt: float, wind_speed: float, wind_dir_rad: float):
    """Advance fire by one time step.

    Each unburned cell receives at most one ignition-progress increment per
    step, based on the fastest active burning neighbour. This avoids counting
    the same time step repeatedly when several neighbours are burning.
    """
    if dt <= 0:
        raise ValueError("dt must be > 0")
    if wind_speed < 0:
        raise ValueError("wind_speed must be >= 0")

    gs = grid.grid_state
    bp = grid.burn_progress
    ip = grid.ignition_progress
    fl = grid.flammability
    cs = grid.cell_size

    # Burn existing burning cells. Newly ignited cells below do not burn until
    # the next simulation step.
    burning = (gs == FireGrid.BURNING)
    burn_i, burn_j = np.nonzero(burning)
    if len(burn_i):
        durations = np.asarray(burn_duration(cs, fl[burning], wind_speed), dtype=float)
        durations = np.maximum(durations, 1e-6)
        progress = bp[burning] + dt / durations
        done = progress >= 1.0
        gs[burn_i[done], burn_j[done]] = FireGrid.BURNED
        bp[burn_i[done], burn_j[done]] = 1.0
        bp[burn_i[~done], burn_j[~done]] = progress[~done]

    # Use the maximum ignition rate from any burning neighbour, so each cell
    # accumulates progress once per step rather than once per neighbour.
    active_burning = (gs == FireGrid.BURNING)
    unburned = (gs == FireGrid.UNBURNED)
    max_rate = np.zeros(gs.shape, dtype=np.float32)

    for nb in _NEIGHBORS:
        shifted = np.roll(active_burning, shift=nb['shift'], axis=(0, 1))
        si, sj = nb['shift']
        if si == -1:
            shifted[-1, :] = False
        elif si == 1:
            shifted[0, :] = False
        if sj == -1:
            shifted[:, -1] = False
        elif sj == 1:
            shifted[:, 0] = False

        candidates = shifted & unburned & (fl > 0)
        if not np.any(candidates):
            continue
        duration = ignition_duration(
            cs, fl[candidates], wind_speed, wind_dir_rad,
            dx=nb['dx'], dy=nb['dy']
        )
        rates = np.divide(1.0, duration, out=np.zeros_like(duration, dtype=float),
                          where=np.isfinite(duration) & (duration > 0))
        current = max_rate[candidates]
        max_rate[candidates] = np.maximum(current, rates).astype(np.float32)

    has_source = unburned & (max_rate > 0)
    # Progress only accumulates while at least one burning neighbour can ignite
    # this cell. This avoids stale partial progress surviving after the fire front
    # has moved away.
    ip[unburned & ~has_source] = 0.0
    ip[has_source] += (dt * max_rate[has_source]).astype(np.float32)

    # One ignition trial when the accumulated progress reaches one. If the
    # stochastic trial fails, reset progress so a cell can try again later.
    ready = has_source & (ip >= 1.0)
    ready_i, ready_j = np.nonzero(ready)
    if len(ready_i):
        probabilities = ignition_probability(fl[ready_i, ready_j])
        ignite = np.random.random(len(ready_i)) < probabilities
        ignite_i, ignite_j = ready_i[ignite], ready_j[ignite]
        fail_i, fail_j = ready_i[~ignite], ready_j[~ignite]
        gs[ignite_i, ignite_j] = FireGrid.BURNING
        bp[ignite_i, ignite_j] = 0.0
        ip[ignite_i, ignite_j] = 0.0
        ip[fail_i, fail_j] = 0.0

    grid.grid_state = gs
    grid.burn_progress = bp
    grid.ignition_progress = ip

# probability of ignition based on flammability
def ignition_probability(flammability, base_prob: float = 1.0):
    """
    Vectorized probability [0–1] of igniting.  Works on scalars or arrays.
    """
    return np.minimum(1.0, base_prob * np.asarray(flammability, dtype=float))

def fire_travel_time(cell_size: float,
                     flammability,
                     wind_speed: float,
                     wind_dir_rad: float,
                     dx: float,
                     dy: float) -> np.ndarray:
    """
    Returns an array of travel times.  Zero‐flammability → infinite time.
    """
    # --- compute distance & direction once (scalars) ---
    if dx or dy:
        distance      = np.hypot(dx, dy) * cell_size
        cell_direction = np.arctan2(dy, dx)
    else:
        distance       = cell_size
        cell_direction = 0.0

    # wind‐alignment (scalar)
    delta     = cell_direction - wind_dir_rad
    sharpness = 1.5
    align     = ((1 + np.cos(delta)) / 2) ** sharpness
    wind_factor = 1.0 / (1.0 + wind_speed * align)

    # force flammability into a float array
    f = np.asarray(flammability, dtype=float)

    # compute (vectorized) but avoid warnings:
    with np.errstate(divide='ignore', invalid='ignore'):
        flame_factor = 1.0 / f
        result = (distance / 0.2) * flame_factor * wind_factor
        # wherever f <= 0, force to inf
        result = np.where(f <= 0, np.inf, result)

    return result

# delay before neighbor ignites
def ignition_duration(cell_size: float, flammability: float, wind_speed: float, wind_dir_rad: float, dx: float, dy: float) -> float:
    "Delay before neighbor ignites"
    return fire_travel_time(cell_size, flammability, wind_speed, wind_dir_rad, dx, dy)

# time for a cell to burn out in place
def burn_duration(cell_size: float, flammability, wind_speed: float) -> np.ndarray:
    """Approximate time a cell burns in place, in seconds.

    This intentionally uses the same simplified rate relationship as spread.
    It is a model assumption, not a calibrated physical fire model.
    Non-flammable cells have infinite duration and should not normally ignite.
    """
    return 5.0 * fire_travel_time(
        cell_size, flammability, wind_speed, 0.0, dx=0, dy=0
    )

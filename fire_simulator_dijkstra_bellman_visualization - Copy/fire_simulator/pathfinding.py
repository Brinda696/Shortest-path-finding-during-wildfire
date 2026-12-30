"""
Dijkstra pathfinding for the wildfire evacuation demonstration.

Coordinates use (row, column), matching NumPy arrays.
This is a teaching prototype, not a real-world evacuation system.

Cost model (everything is expressed in "equivalent metres of flat walking"):

    step_cost = step_length_m * terrain_factor * (1 + flammability_weight * flammability_of_destination)
              + uphill_weight * climb_m

  * step_length_m : 1 or sqrt(2) cells, times the real cell size in metres.
  * climb_m       : positive elevation gain in METRES (descents are free).
  * uphill_weight : 8 by default, i.e. 1 m of climbing "costs" like 8 m of flat
                    walking (Naismith's rule: ~600 m ascent ~ 5 km of flat walking).
"""
import heapq
import math
import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling
from .fire_grid import FireGrid
from .fire_model import fire_travel_time
from . import lcm10


# ───────────────────────── DEM helpers ─────────────────────────
'''def load_aligned_dem(dem_path, landcover_path, max_nan_fraction=0.001):
    """
    Reproject a DEM onto the land-cover grid.

    Unlike a naive version, missing data stays NaN (instead of silently becoming
    0 m, which would create 2000 m "cliffs") and a large gap raises an error.
    """
    with rasterio.open(landcover_path) as lc:
        shape = (lc.height, lc.width)
        lc_transform, lc_crs = lc.transform, lc.crs
    dst = np.full(shape, np.nan, dtype=np.float32)
    with rasterio.open(dem_path) as dem:
        reproject(
            source=rasterio.band(dem, 1),
            destination=dst,
            src_nodata=dem.nodata,
            dst_transform=lc_transform,
            dst_crs=lc_crs,
            dst_nodata=np.nan,
            resampling=Resampling.bilinear,
        )
    nan_fraction = float(np.isnan(dst).mean())
    if nan_fraction > max_nan_fraction:
        raise ValueError(f"{100*nan_fraction:.2f}% of the aligned DEM is empty - "
                         "the DEM does not fully cover the land-cover area.")
    if nan_fraction > 0:
        dst = np.where(np.isnan(dst), np.nanmedian(dst), dst).astype(np.float32)
    return dst'''


# ───────────────────── fast (vectorised) coarsening ─────────────────────
def _edges(n, stride):
    return np.arange(0, n, stride)


def _block_sum(a, stride):
    rows, cols = a.shape
    return np.add.reduceat(np.add.reduceat(a, _edges(rows, stride), axis=0),
                           _edges(cols, stride), axis=1)


def _coarsen_any(mask: np.ndarray, stride: int) -> np.ndarray:
    """True if ANY original cell in a stride x stride block is True."""
    if stride == 1:
        return mask.astype(bool).copy()
    return _block_sum(mask.astype(np.int32), stride) > 0


def _coarsen_mean(array: np.ndarray, stride: int) -> np.ndarray:
    """Block mean; edge blocks that are smaller than stride are averaged correctly."""
    if stride == 1:
        return array.astype(np.float32)
    a = array.astype(np.float64)
    return (_block_sum(a, stride) / _block_sum(np.ones_like(a), stride)).astype(np.float32)


def _dilate(mask: np.ndarray, n: int) -> np.ndarray:
    """Grow True regions by n cells (square neighbourhood) without SciPy."""
    out = mask.copy()
    rows, cols = out.shape
    for _ in range(n):
        p = np.pad(out, 1)
        grown = out.copy()
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                grown |= p[1 + dr:1 + dr + rows, 1 + dc:1 + dc + cols]
        out = grown
    return out


def _nearest_open(cell, blocked):
    """Nearest traversable coarse cell (vectorised; no Python double loop)."""
    rows, cols = blocked.shape
    sr, sc = cell
    if 0 <= sr < rows and 0 <= sc < cols and not blocked[sr, sc]:
        return (sr, sc)
    open_cells = np.argwhere(~blocked)
    if len(open_cells) == 0:
        return None
    d2 = (open_cells[:, 0] - sr) ** 2 + (open_cells[:, 1] - sc) ** 2
    r, c = open_cells[int(np.argmin(d2))]
    return (int(r), int(c))


# ───────────────────────────── Dijkstra ─────────────────────────────
def dijkstra_path(
    grid: FireGrid,
    start: tuple[int, int],
    goal: tuple[int, int],
    elevation: np.ndarray | None = None,
    *,
    stride: int = 1,
    uphill_weight: float = 8.0,
    flammability_weight: float = 1.0,
    fire_buffer_m: float = 20.0,
    obstacle_landcover_codes=lcm10.OBSTACLE_CODES,
    terrain_cost_factor=lcm10.TERRAIN_COST_FACTOR,
    verbose: bool = False,
):
    """
    Return a path [(row, col), ...] in ORIGINAL grid coordinates, or [] if none.

    Blocked: obstacle_landcover_codes (LCM-10: water, snow/ice, unclassifiable,
    nodata), BURNING and BURNED cells, plus a safety buffer of `fire_buffer_m`
    metres around them.  Built-up (90) is WALKABLE (it contains roads) and is
    cheaper than vegetation through `terrain_cost_factor`.
    `stride` > 1 plans on a coarser grid (rarely needed once the data has been
    resampled to its native ~9 m resolution; keep stride=1).
    """
    if not isinstance(stride, int) or stride < 1:
        raise ValueError("stride must be a positive integer")
    if uphill_weight < 0 or flammability_weight < 0 or fire_buffer_m < 0:
        raise ValueError("uphill_weight, flammability_weight and fire_buffer_m must be >= 0")
    rows, cols = grid.rows, grid.cols
    if grid.landcover is None:
        raise ValueError("The grid has no land-cover data.")
    if elevation is None:
        elevation = np.zeros((rows, cols), dtype=np.float32)
    if elevation.shape != (rows, cols):
        raise ValueError("elevation shape must match the fire grid.")
    if not np.isfinite(elevation).all():
        raise ValueError("elevation contains NaN/inf values.")

    cell_m = grid.cell_size * stride                      # metres per planning cell

    static_obstacle = np.isin(grid.landcover, obstacle_landcover_codes)
    fire = (grid.grid_state == FireGrid.BURNING) | (grid.grid_state == FireGrid.BURNED)

    fire_c = _coarsen_any(fire, stride)
    buffer_cells = int(math.ceil(fire_buffer_m / cell_m)) if fire_buffer_m > 0 else 0
    if buffer_cells and fire_c.any():
        fire_c = _dilate(fire_c, buffer_cells)
    blocked = _coarsen_any(static_obstacle, stride) | fire_c
    coarse_flam = _coarsen_mean(grid.flammability, stride)
    factor = np.ones((rows, cols), dtype=np.float32)
    for code, f in (terrain_cost_factor or {}).items():
        factor[grid.landcover == code] = f
    coarse_factor = _coarsen_mean(factor, stride)
    coarse_elev = _coarsen_mean(elevation, stride)
    coarse_rows, coarse_cols = blocked.shape

    def to_coarse(point):
        if len(point) != 2:
            raise ValueError("start and goal must be (row, column) pairs")
        r, c = point
        if not (0 <= int(r) < rows and 0 <= int(c) < cols):
            raise ValueError(f"endpoint {point} is outside the grid bounds {rows}x{cols}")
        return (int(r) // stride, int(c) // stride)

    requested_start = to_coarse(start)
    requested_goal = to_coarse(goal)
    # Do not silently move endpoints: a path to a substitute cell could be
    # displayed as if it reached the user's actual destination.
    if blocked[requested_start]:
        if verbose:
            print(f"[route] start {start} is blocked; no route returned")
        return []
    if blocked[requested_goal]:
        if verbose:
            print(f"[route] goal {goal} is blocked; no route returned")
        return []
    start_cell, goal_cell = requested_start, requested_goal

    distances = {start_cell: 0.0}
    previous = {}
    queue = [(0.0, start_cell[0], start_cell[1])]
    neighbors = [
        (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
        (-1, -1, math.sqrt(2)), (-1, 1, math.sqrt(2)),
        (1, -1, math.sqrt(2)), (1, 1, math.sqrt(2)),
    ]

    while queue:
        cost_so_far, r, c = heapq.heappop(queue)
        current = (r, c)
        if cost_so_far != distances.get(current, float("inf")):
            continue
        if current == goal_cell:
            break
        for dr, dc, dist_factor in neighbors:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < coarse_rows and 0 <= nc < coarse_cols):
                continue
            if blocked[nr, nc]:
                continue
            if dr and dc and (blocked[r, nc] or blocked[nr, c]):
                continue                                   # no squeezing diagonally

            step_m = dist_factor * cell_m
            climb_m = max(0.0, float(coarse_elev[nr, nc] - coarse_elev[r, c]))
            veg = flammability_weight * max(0.0, float(coarse_flam[nr, nc]))
            new_cost = (cost_so_far + step_m * float(coarse_factor[nr, nc]) * (1.0 + veg)
                        + uphill_weight * climb_m)
            nxt = (nr, nc)
            if new_cost < distances.get(nxt, float("inf")):
                distances[nxt] = new_cost
                previous[nxt] = current
                heapq.heappush(queue, (new_cost, nr, nc))

    if goal_cell != start_cell and goal_cell not in previous:
        return []

    coarse_path = [goal_cell]
    while coarse_path[-1] != start_cell:
        coarse_path.append(previous[coarse_path[-1]])
    coarse_path.reverse()

    return [(min(r * stride + stride // 2, rows - 1),
             min(c * stride + stride // 2, cols - 1)) for r, c in coarse_path]


# ─────────────────── time-aware wildfire evacuation ───────────────────
def predict_fire_arrival_times(
    grid: FireGrid,
    *,
    wind_speed: float,
    wind_dir_rad: float,
    obstacle_landcover_codes=lcm10.OBSTACLE_CODES,
) -> np.ndarray:
    """Estimate the earliest fire-arrival time (seconds) for each cell.

    This is a simplified, deterministic forecast from cells that are BURNING
    now. It uses the simulator's fire_travel_time() equation, a fixed snapshot
    of current wind, and flammable unburned cells. BURNED/static-obstacle cells
    are not traversed. It is an educational estimate, NOT a calibrated wildfire
    forecast. Cells unreachable by this model retain +inf.
    """
    if wind_speed < 0:
        raise ValueError("wind_speed must be >= 0")
    if grid.landcover is None:
        raise ValueError("The grid has no land-cover data.")

    rows, cols = grid.rows, grid.cols
    arrival = np.full((rows, cols), np.inf, dtype=np.float64)
    burning = grid.grid_state == FireGrid.BURNING
    burned = grid.grid_state == FireGrid.BURNED
    static_obstacle = np.isin(grid.landcover, obstacle_landcover_codes)
    blocked = burned | static_obstacle
    # Current burning cells are sources, even though they are otherwise blocked.
    source_cells = np.argwhere(burning & ~static_obstacle)
    queue = []
    for r, c in source_cells:
        arrival[r, c] = 0.0
        heapq.heappush(queue, (0.0, int(r), int(c)))

    neighbors = [
        (-1, 0, 0, 1), (1, 0, 0, -1), (0, -1, -1, 0), (0, 1, 1, 0),
        (-1, -1, -1, 1), (-1, 1, 1, 1), (1, -1, -1, -1), (1, 1, 1, -1),
    ]
    # Land-cover flammability has only a small number of distinct values.
    # Cache directional delays to avoid recalculating trigonometry per edge.
    delay_cache = {}
    while queue:
        time_so_far, r, c = heapq.heappop(queue)
        if time_so_far != arrival[r, c]:
            continue
        for dr, dc, dx, dy in neighbors:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < rows and 0 <= nc < cols):
                continue
            if blocked[nr, nc] or grid.flammability[nr, nc] <= 0:
                continue
            # The same directional travel-time equation used by the fire model.
            cache_key = (float(grid.flammability[nr, nc]), dx, dy)
            if cache_key not in delay_cache:
                delay_cache[cache_key] = float(fire_travel_time(
                    grid.cell_size, cache_key[0], wind_speed, wind_dir_rad,
                    dx=dx, dy=dy
                ))
            delay = delay_cache[cache_key]
            candidate = time_so_far + delay
            if candidate < arrival[nr, nc]:
                arrival[nr, nc] = candidate
                heapq.heappush(queue, (candidate, nr, nc))
    return arrival


def time_aware_dijkstra_path(
    grid: FireGrid,
    start: tuple[int, int],
    goal: tuple[int, int],
    elevation: np.ndarray,
    fire_arrival: np.ndarray,
    *,
    walking_speed_mps: float = 1.2,
    uphill_seconds_per_m: float = 6.0,
    safety_margin_s: float = 60.0,
    obstacle_landcover_codes=lcm10.OBSTACLE_CODES,
) -> list[tuple[int, int]]:
    """Find the fastest route that reaches each cell before predicted fire.

    Trekker arrival time is accumulated along the path. A candidate cell is
    rejected when predicted fire arrival <= trekker arrival + safety_margin_s.
    The objective is minimum estimated walking time among paths satisfying this
    constraint. Uphill movement adds uphill_seconds_per_m per metre of ascent.

    Inputs use original grid coordinates. Returns [] when no feasible path is
    found. Fire arrival times come from predict_fire_arrival_times().
    """
    if walking_speed_mps <= 0:
        raise ValueError("walking_speed_mps must be > 0")
    if uphill_seconds_per_m < 0 or safety_margin_s < 0:
        raise ValueError("uphill_seconds_per_m and safety_margin_s must be >= 0")
    rows, cols = grid.rows, grid.cols
    if elevation.shape != (rows, cols) or fire_arrival.shape != (rows, cols):
        raise ValueError("elevation and fire_arrival must match the fire grid shape")
    if not np.isfinite(elevation).all():
        raise ValueError("elevation contains NaN/inf values")
    if not (0 <= start[0] < rows and 0 <= start[1] < cols):
        raise ValueError(f"start {start} is outside the grid")
    if not (0 <= goal[0] < rows and 0 <= goal[1] < cols):
        raise ValueError(f"goal {goal} is outside the grid")

    static_obstacle = np.isin(grid.landcover, obstacle_landcover_codes)
    currently_blocked = (
        static_obstacle
        | (grid.grid_state == FireGrid.BURNING)
        | (grid.grid_state == FireGrid.BURNED)
    )
    if currently_blocked[start] or currently_blocked[goal]:
        return []
    # The starting cell must also remain safe for the initial margin interval.
    if np.isfinite(fire_arrival[start]) and fire_arrival[start] <= safety_margin_s:
        return []

    # One best estimated arrival time per cell. Since the objective is travel
    # time, Dijkstra's label is both the route cost and trekker arrival time.
    best_time = np.full((rows, cols), np.inf, dtype=np.float64)
    previous = {}
    best_time[start] = 0.0
    queue = [(0.0, int(start[0]), int(start[1]))]
    neighbors = [
        (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
        (-1, -1, math.sqrt(2)), (-1, 1, math.sqrt(2)),
        (1, -1, math.sqrt(2)), (1, 1, math.sqrt(2)),
    ]
    while queue:
        elapsed, r, c = heapq.heappop(queue)
        if elapsed != best_time[r, c]:
            continue
        current = (r, c)
        if current == goal:
            break
        for dr, dc, distance_factor in neighbors:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < rows and 0 <= nc < cols):
                continue
            if currently_blocked[nr, nc]:
                continue
            # Prevent cutting diagonally across the corner of a blocked cell.
            if dr and dc and (currently_blocked[r, nc] or currently_blocked[nr, c]):
                continue
            step_m = grid.cell_size * distance_factor
            climb_m = max(0.0, float(elevation[nr, nc] - elevation[r, c]))
            step_seconds = step_m / walking_speed_mps + climb_m * uphill_seconds_per_m
            new_elapsed = elapsed + step_seconds
            fire_time = fire_arrival[nr, nc]
            if np.isfinite(fire_time) and fire_time <= new_elapsed + safety_margin_s:
                if (nr, nc) == goal:
                    print(
                        f"Goal rejected: fire arrives in {fire_time:.1f}s, "
                        f"trekker arrives in {new_elapsed:.1f}s, "
                        f"margin is {safety_margin_s:.1f}s"
                    )
                continue
            if new_elapsed < best_time[nr, nc]:
                best_time[nr, nc] = new_elapsed
                previous[(nr, nc)] = current
                heapq.heappush(queue, (new_elapsed, nr, nc))

    if start != goal and goal not in previous:
        return []
    path = [goal]
    while path[-1] != start:
        path.append(previous[path[-1]])
    path.reverse()
    return path



def time_aware_bellman_ford_path(
    grid: FireGrid,
    start: tuple[int, int],
    goal: tuple[int, int],
    elevation: np.ndarray,
    fire_arrival: np.ndarray,
    *,
    walking_speed_mps: float = 1.2,
    uphill_seconds_per_m: float = 6.0,
    safety_margin_s: float = 60.0,
    obstacle_landcover_codes=lcm10.OBSTACLE_CODES,
) -> list[tuple[int, int]]:
    """Bellman-Ford baseline for the same time-aware walking-cost graph.

    All edge costs are non-negative walking seconds. A cell is relaxed only
    when the trekker can reach it before predicted fire arrival minus the
    requested safety margin. Returns [] if no feasible route exists.

    This implementation is intended for small/coarsened comparison grids;
    Bellman-Ford is much slower than Dijkstra on large raster grids.
    """
    if walking_speed_mps <= 0:
        raise ValueError("walking_speed_mps must be > 0")
    if uphill_seconds_per_m < 0 or safety_margin_s < 0:
        raise ValueError("uphill_seconds_per_m and safety_margin_s must be >= 0")
    rows, cols = grid.rows, grid.cols
    if elevation.shape != (rows, cols) or fire_arrival.shape != (rows, cols):
        raise ValueError("elevation and fire_arrival must match the fire grid shape")
    if not np.isfinite(elevation).all():
        raise ValueError("elevation contains NaN/inf values")
    for cell, name in ((start, "start"), (goal, "goal")):
        if not (0 <= cell[0] < rows and 0 <= cell[1] < cols):
            raise ValueError(f"{name} {cell} is outside the grid")

    blocked = (np.isin(grid.landcover, obstacle_landcover_codes)
               | (grid.grid_state == FireGrid.BURNING)
               | (grid.grid_state == FireGrid.BURNED))
    if blocked[start] or blocked[goal]:
        return []
    if np.isfinite(fire_arrival[start]) and fire_arrival[start] <= safety_margin_s:
        return []

    # Create the directed edge list once. Edge costs are seconds and are
    # non-negative, matching time_aware_dijkstra_path exactly.
    neighbors = ((-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
                 (-1, -1, math.sqrt(2)), (-1, 1, math.sqrt(2)),
                 (1, -1, math.sqrt(2)), (1, 1, math.sqrt(2)))
    edges = []
    for r in range(rows):
        for c in range(cols):
            if blocked[r, c]:
                continue
            for dr, dc, factor in neighbors:
                nr, nc = r + dr, c + dc
                if not (0 <= nr < rows and 0 <= nc < cols) or blocked[nr, nc]:
                    continue
                # Match Dijkstra's no-corner-cutting rule.
                if dr and dc and (blocked[r, nc] or blocked[nr, c]):
                    continue
                step_m = grid.cell_size * factor
                climb_m = max(0.0, float(elevation[nr, nc] - elevation[r, c]))
                cost = step_m / walking_speed_mps + climb_m * uphill_seconds_per_m
                edges.append(((r, c), (nr, nc), cost))

    dist = np.full((rows, cols), np.inf, dtype=np.float64)
    previous = {}
    dist[start] = 0.0
    # Standard Bellman-Ford: at most V-1 full edge-relaxation passes.
    vertex_count = int(np.count_nonzero(~blocked))
    for _ in range(max(0, vertex_count - 1)):
        changed = False
        for u, v, weight in edges:
            du = dist[u]
            if not np.isfinite(du):
                continue
            candidate = du + weight
            fire_time = fire_arrival[v]
            if np.isfinite(fire_time) and fire_time <= candidate + safety_margin_s:
                continue
            if candidate + 1e-12 < dist[v]:
                dist[v] = candidate
                previous[v] = u
                changed = True
        if not changed:
            break

    if not np.isfinite(dist[goal]):
        return []
    path = [goal]
    while path[-1] != start:
        parent = previous.get(path[-1])
        if parent is None:
            return []
        path.append(parent)
    path.reverse()
    return path

def route_metrics(path, grid: FireGrid, elevation: np.ndarray, *, walking_speed_mps: float = 1.2,
                  uphill_seconds_per_m: float = 6.0) -> dict:
    """Return comparable basic metrics for a route; no path -> reachable=False."""
    if not path:
        return {"reachable": False, "cells": 0, "distance_m": float("inf"),
                "uphill_gain_m": float("inf"), "estimated_time_s": float("inf")}
    distance = 0.0
    uphill = 0.0
    for (r1, c1), (r2, c2) in zip(path, path[1:]):
        step = grid.cell_size * (math.sqrt(2) if r1 != r2 and c1 != c2 else 1.0)
        distance += step
        uphill += max(0.0, float(elevation[r2, c2] - elevation[r1, c1]))
    return {"reachable": True, "cells": len(path), "distance_m": distance,
            "uphill_gain_m": uphill,
            "estimated_time_s": distance / walking_speed_mps + uphill * uphill_seconds_per_m}

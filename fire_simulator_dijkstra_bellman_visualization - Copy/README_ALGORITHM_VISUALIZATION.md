# Dijkstra vs Bellman-Ford visualization

## How to open the comparison

1. Activate your project's virtual environment.
2. Run the normal wildfire simulator:

   ```powershell
   python -m fire_simulator
   ```

3. Click on a flammable cell to ignite the fire (or use `INITIAL_FIRE` in
   `fire_simulator/__main__.py`).
4. With the wildfire animation window active, press **C**.
5. A separate comparison window opens. The original fire animation is not
   closed or stopped. The comparison uses a snapshot of the current fire state
   and current wind at the moment C is pressed.
6. Press **C** again to refresh the comparison after the fire has spread.
7. Press **Q** or **Esc** in the original animation to quit as before.

## What the comparison window displays

- Left: time-aware Dijkstra route (blue).
- Right: time-aware Bellman-Ford route (orange).
- Both panels use the same current fire snapshot, start/goal, elevation,
  walking speed, uphill penalty, and fire safety margin.
- The title reports the estimated global minimum travel cost, route metrics,
  and execution time for each algorithm.

## Why the comparison uses a coarse grid

The land-cover raster is 216 x 218 cells. Bellman-Ford has O(VE) complexity,
so running it on every native cell during an interactive animation can make
the application unresponsive. The comparison therefore builds a shared coarse
grid with no more than about 30 cells along the longer dimension. Both
algorithms are run on exactly this same coarse graph. Static obstacles and
burning/burned cells are conservatively blocked if any native cell in the
coarse block is blocked, and the earliest predicted fire-arrival time in each
block is used. Elevation is averaged within each block.

This is an algorithm-comparison visualization, not a replacement for the
native-resolution Dijkstra route used by the simulator. The coarsened routes
and metrics are approximate relative to the native raster. The comparison
window reports the stride and coarse grid dimensions.

## Implementation

- `fire_simulator/pathfinding.py`: adds `time_aware_bellman_ford_path()`.
- `fire_simulator/visualize.py`: adds the C-key comparison window.
- `tests/test_time_aware.py`: tests that Bellman-Ford agrees with Dijkstra on
  a no-fire test grid and rejects a cell that violates a fire deadline.

The existing time-aware Dijkstra animation and its route overlay are otherwise
left unchanged.

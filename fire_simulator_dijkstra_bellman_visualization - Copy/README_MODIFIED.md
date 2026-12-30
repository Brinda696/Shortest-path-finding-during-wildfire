# Modified wildfire simulation and Dijkstra routing prototype

This is an educational DSA prototype. It is **not** a real-world evacuation or wildfire prediction system.

## Main changes in this revision

- `fire_model.py`: ignition progress is updated once per cell per time step, using the fastest active burning-neighbour contribution. Failed stochastic ignition trials reset progress; progress is reset when no burning neighbour remains. Added checks for positive `dt` and non-negative wind speed.
- `pathfinding.py`: validates parameter values and endpoint bounds. A blocked start or goal now returns an empty path rather than silently changing the endpoint. This makes route outcomes easier to interpret and test.
- `fire_grid.py`: `set_state()` validates the state and synchronizes burn/ignition progress.
- `__main__.py`: video recording is disabled by default so a missing FFmpeg installation does not block the initial run.
- `tests/test_core.py`: includes basic deterministic regression tests for route finding, blocked goals, invalid endpoints, state consistency and time-step validation.

## Install and run (Windows PowerShell)

From the folder containing `setup.py`:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e .
python -m unittest discover -s tests -v
python -m fire_simulator
```

If PowerShell blocks activation, use the VS Code terminal or run the venv's Python directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m fire_simulator
```

To enable MP4 recording, set `RECORD = True` in `fire_simulator/__main__.py` and ensure Matplotlib can access FFmpeg.

## Interpretation and limitations

- The spread and burnout formulas are simplified assumptions and are not calibrated against measured wildfire data.
- A cell's flammability value is a model input, not a validated real-world probability.
- The route cost is a weighted Dijkstra cost (distance, terrain multiplier, flammability and uphill gain), not a probability of survival.
- Burning/burned cells plus a geometric buffer are treated as blocked. This is not equivalent to predicting fire arrival time.
- Land-cover class 90 combines roads and buildings in this product; this raster alone cannot tell them apart.
- Geographic cell size is approximated in metres at the raster's centre latitude. This is adequate for this small demo, but a projected metric CRS is preferable for rigorous distance analysis.
- The Munnar raster subset must be independently checked against source metadata and trail geometry before describing it as a validated trail route.

## Suggested evaluation

Run the same fire scenarios and compare a plain distance baseline against the weighted Dijkstra route. Record path length, cumulative uphill gain, route cost, number of replans, planning time, and whether/when the route becomes unavailable. Use fixed random seeds for repeatable runs and report the cost weights as assumptions.

## Time-aware route planning (new)

The visualization now replans with `time_aware_dijkstra_path()` after each fire update. `predict_fire_arrival_times()` estimates arrival times from currently burning cells using the same simplified directional travel-time equation as the fire model and a snapshot of current wind. The path planner accumulates estimated trekker time (`distance / walking_speed_mps` plus an uphill time penalty) and rejects cells whose predicted fire arrival is within the configured safety margin.

The terminal prints a comparison between a distance-only Dijkstra baseline and the time-aware route using route reachability, distance, uphill gain and estimated travel time. The displayed route is the time-aware route.

Defaults used in the demonstration: walking speed 1.2 m/s, uphill penalty 6 seconds per metre climbed, and a 60-second fire-arrival margin. These are illustrative assumptions and should be varied in experiments. If no cell is currently burning, predicted fire arrival is infinity everywhere and the planner reduces to fastest terrain-aware walking subject to static obstacles.

**Limitation:** this is a simplified forecast, not a calibrated fire-behaviour model. It assumes current wind remains fixed for the prediction and does not model smoke, ember spotting, fire intensity, terrain-driven fire spread, or a trekker's changing speed. Do not use it for real-world evacuation decisions.

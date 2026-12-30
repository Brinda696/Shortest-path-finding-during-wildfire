# Fire simulator – corrected sources (v2, for LCM Global 10m Yearly V1 + Copernicus DEM)

## Layout (setup.py is ONE LEVEL ABOVE the package)
```
fire_simulator_fixed/
  setup.py
  fire_simulator/   __main__.py  lcm10.py  prepare_data.py  pathfinding.py
                    visualize.py  fire_grid.py  fire_model.py  fire_simulation.py
                    data/munnar_lc_native.tif  data/munnar_dem_native.tif
```
Copy these files over your own. `align.py` and `check_alignment.py` are superseded by
`prepare_data.py` (resample + validate) and can be deleted.

## Run (PowerShell, from the folder containing setup.py)
```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -e .
python -m fire_simulator.prepare_data     # only for NEW Copernicus exports
python -m fire_simulator                  # click the map to ignite; q / Esc quits (video is saved either way)
```
New area: export land-cover AND DEM with the SAME bounding box and SAME image size, then
`python -m fire_simulator.prepare_data --lc a.tiff --dem b.tiff --prefix myarea`
and point `lc_path` / `dem_path` in `__main__.py` at `myarea_lc_native.tif` / `myarea_dem_native.tif`.
Tip: in Copernicus Browser choose image width/height = round(box size in degrees x 12000) and the
export is already on the native grid.

## Where the product facts come from
`lcm10.py` encodes Table 5 of the LCFM LCM-10 V1 Product User Manual (codes 10..110, 254, 255=NoData;
90 Built-up = buildings AND roads; native grid 1/12000 deg). Flammability values are YOUR assumptions.

## Changes
1. lcm10.py (new): one source of truth for legend, colours, flammability, obstacles, terrain factors.
2. prepare_data.py (new): validates source codes against the legend, resamples to the native grid
   (mode for classes, average for DEM, never finer than the source), checks alignment, flags NoData.
3. pathfinding.py: Built-up is WALKABLE (roads) with a 0.6 cost factor; obstacles = water, snow/ice,
   unclassifiable, nodata; vectorised (9 s -> 0.5 s per plan); consistent metre-based cost with Naismith
   uphill weight; 20 m fire buffer; warnings when start/goal are moved; safe DEM loader.
4. visualize.py: wind arrow no longer mirrored; mp4 always finalised; first frame no longer advances the
   simulation; pastel background so the fire front is not confused with red Built-up / orange Shrubland;
   legend lists only classes present; scale bar scales with the raster; debug prints removed.
5. fire_grid.py / fire_model.py: cannot ignite non-flammable cells; unmapped-code warning; just-ignited
   cell not re-processed in the same step; dead code removed.
6. setup.py moved up one level so the package actually installs.

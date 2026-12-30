"""
Step 1 of the pipeline: bring the Copernicus Browser exports onto ONE sensible grid.

Why this exists
---------------
Copernicus Browser lets you export any area at any pixel size, so the files you get
can be far finer than the data really is.  For Munnar:
    * land-cover is blocky at ~11 px  (native cell ~ 1/12000 deg ~ 9 m)
    * the DEM has almost no information below ~60-100 m
    * but the file is exported at ~0.8 m / pixel  (2500 x 2488 = 6.2 million cells)
Simulating 6.2 M cells of 0.8 m is slow AND physically wrong (the fire model was
calibrated for ~10 m cells).  This script resamples both rasters to the land-cover's
native cell size and then verifies that they are cell-for-cell aligned.

Usage (from the project root, the folder containing setup.py):
    python -m fire_simulator.prepare_data
    python -m fire_simulator.prepare_data --lc fire_simulator/data/munnar.tiff --dem fire_simulator/data/munnar_dem.tiff --prefix munnar
"""
import argparse
import os
import numpy as np
import rasterio
from . import lcm10
from rasterio.enums import Resampling
from rasterio.transform import Affine

NATIVE_RES_DEG = lcm10.NATIVE_RES_DEG   # 1/12000 deg: the LCM-10 native grid (PUM, section 4.4.1)


def _resample(src_path, out_path, out_shape, resampling, dtype, nodata=None):
    with rasterio.open(src_path) as src:
        data = src.read(1, out_shape=out_shape, resampling=resampling)
        scale = Affine.scale(src.width / out_shape[1], src.height / out_shape[0])
        transform = src.transform * scale
        profile = src.profile.copy()
        profile.update(driver="GTiff", height=out_shape[0], width=out_shape[1],
                       transform=transform, dtype=dtype, count=1, compress="lzw",
                       nodata=nodata)
        for k in ("TIFFTAG_XRESOLUTION", "TIFFTAG_YRESOLUTION", "TIFFTAG_RESOLUTIONUNIT"):
            profile.pop(k, None)
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(data.astype(dtype), 1)
    return data


def check_source_codes(lc_path):
    """The SOURCE land-cover must contain only whole-number, official LCM-10 codes.
    Bilinear/bicubic resampling (or a visualised 'RGB' export) creates fake codes."""
    with rasterio.open(lc_path) as s:
        a = s.read(1)
    if not np.array_equal(a, np.round(a)):
        raise ValueError(f"{os.path.basename(lc_path)} has non-integer values: it was resampled with "
                         "interpolation. Export the class map with nearest-neighbour / raw values.")
    bad = sorted(set(np.unique(a).astype(int).tolist()) - set(lcm10.LEGEND))
    if bad:
        raise ValueError(f"{os.path.basename(lc_path)} contains codes {bad} that are not in the "
                         "official LCM-10 legend (wrong layer, or invented by interpolation).")


def validate_alignment(lc_path, dem_path):
    """Raise a clear error unless both rasters share shape, CRS and transform,
    and the DEM contains only finite values.  Returns (landcover, elevation)."""
    with rasterio.open(lc_path) as lc, rasterio.open(dem_path) as dem:
        problems = []
        if lc.shape != dem.shape:
            problems.append(f"shape differs: land-cover {lc.shape} vs DEM {dem.shape}")
        if lc.crs != dem.crs:
            problems.append(f"CRS differs: {lc.crs} vs {dem.crs}")
        if not lc.transform.almost_equals(dem.transform, precision=1e-12):
            problems.append("affine transform differs (different bounds or pixel size)")
        if problems:
            raise ValueError("Land-cover and DEM are NOT aligned:\n  - " + "\n  - ".join(problems))
        landcover = lc.read(1)
        bad_codes = sorted(set(np.unique(landcover).astype(int).tolist()) - set(lcm10.LEGEND))
        if bad_codes:
            raise ValueError(f"Land-cover contains codes {bad_codes} that are not in the official "
                             "LCM-10 legend. Wrong product, or the export was resampled with "
                             "bilinear/average (which invents class codes). Re-export the layer.")
        if (landcover == lcm10.NODATA).any():
            print(f"WARNING: {100*(landcover == lcm10.NODATA).mean():.2f}% of the land-cover is NoData (255).")
        elevation = dem.read(1).astype(np.float32)
        if dem.nodata is not None and not np.isnan(dem.nodata):
            elevation[elevation == dem.nodata] = np.nan
    bad = ~np.isfinite(elevation)
    if bad.any():
        raise ValueError(f"DEM has {int(bad.sum())} NaN/nodata cells "
                         f"({100*bad.mean():.2f}%). Re-export it with a slightly larger area.")
    return landcover, elevation


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    data = os.path.join(here, "data")
    ap = argparse.ArgumentParser()
    ap.add_argument("--lc",  default=os.path.join(data, "munnar.tiff"))
    ap.add_argument("--dem", default=os.path.join(data, "munnar_dem.tiff"))
    ap.add_argument("--prefix", default="munnar")
    ap.add_argument("--res-deg", type=float, default=NATIVE_RES_DEG,
                    help="output pixel size in degrees (default: land-cover native 1/12000 deg)")
    a = ap.parse_args()

    with rasterio.open(a.lc) as lc, rasterio.open(a.dem) as dem:
        if lc.shape != dem.shape or lc.bounds != dem.bounds or lc.crs != dem.crs:
            raise SystemExit("The two exports cover different areas/sizes. In Copernicus Browser "
                             "use the SAME bounding box and the SAME image size for both.")
        width_deg  = lc.width  * abs(lc.res[0])
        height_deg = lc.height * abs(lc.res[1])
    # Never resample FINER than the source (that only invents pixels) - per axis.
    with rasterio.open(a.lc) as lc:
        res_x = max(a.res_deg, abs(lc.res[0]))
        res_y = max(a.res_deg, abs(lc.res[1]))
    out_shape = (max(1, round(height_deg / res_y)), max(1, round(width_deg / res_x)))
    check_source_codes(a.lc)

    lc_out  = os.path.join(data, f"{a.prefix}_lc_native.tif")
    dem_out = os.path.join(data, f"{a.prefix}_dem_native.tif")
    # Categorical data -> 'mode' (majority); never average class codes.
    _resample(a.lc,  lc_out,  out_shape, Resampling.mode,    "uint8", nodata=lcm10.NODATA)
    # Continuous data -> 'average'.
    _resample(a.dem, dem_out, out_shape, Resampling.average, "float32")

    landcover, elevation = validate_alignment(lc_out, dem_out)
    print(f"Wrote {lc_out}\nWrote {dem_out}")
    print(f"Grid: {landcover.shape[0]} x {landcover.shape[1]} cells  (was {lc_rows_cols(a.lc)})")
    codes, counts = np.unique(landcover, return_counts=True)
    print("Classes found:")
    for c, n in zip(codes.tolist(), counts.tolist()):
        print(f"  {c:>3}  {lcm10.LEGEND[c]:<24} {n:>7} cells  {100*n/landcover.size:5.1f}%")
    print(f"Elevation: {elevation.min():.1f} .. {elevation.max():.1f} m   (all finite, aligned OK)")


def lc_rows_cols(path):
    with rasterio.open(path) as s:
        return f"{s.height} x {s.width}"


if __name__ == "__main__":
    main()

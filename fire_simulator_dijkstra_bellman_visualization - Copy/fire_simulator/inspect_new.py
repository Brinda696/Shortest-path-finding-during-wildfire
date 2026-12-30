import rasterio
import numpy as np

files = [
    "new_land.tiff",
    "new_dem.tiff"
]

for filename in files:
    path = "fire_simulator/data/" + filename

    with rasterio.open(path) as src:
        data = src.read(1, masked=True)
        values = data.compressed()

        non_integer = values[
            ~np.isclose(values, np.round(values))
        ]

        print("\n" + "=" * 45)
        print("FILE:", filename)
        print("=" * 45)

        print("Shape:", data.shape)
        print("Data type:", src.dtypes[0])
        print("Minimum:", values.min())
        print("Maximum:", values.max())
        print("Unique values:", len(np.unique(values)))
        print("Non-integer pixel count:", len(non_integer))
        print("First 20 unique values:", np.unique(values)[:20])
        print("CRS:", src.crs)
        print("Bounds:", src.bounds)
        
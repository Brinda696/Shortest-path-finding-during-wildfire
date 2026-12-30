"""
Official coding of the Copernicus LCFM "LCM Global 10m Yearly V1" MAP layer
(Product User Manual LCM-10 V1 I1.0, Table 5 and the GeoTIFF `legend` attribute).

Everything that depends on class codes lives HERE, so the table cannot drift
between prepare_data.py, pathfinding.py, __main__.py and the plots.

Facts about this product (from the PUM):
  * native grid: EPSG:4326, 1/12000 degree (= 0.3 arcsec, ~9-10 m)
  * data type UINT8, NoData = 255 (outside the area of interest)
  * 254 = "Unclassifiable" (no/insufficient Sentinel-1/2 data)
  * 90 "Built-up" = buildings AND ROADS, railroads, solar panels
  * the Copernicus Browser export carries NO legend and NO nodata flag, so the
    table below is the only place the meaning of a code is recorded.
"""

NATIVE_RES_DEG = 1.0 / 12000.0
NODATA = 255

# code -> official name
LEGEND = {
    10: "Tree cover",
    20: "Shrubland",
    30: "Grassland",
    40: "Cropland",
    50: "Herbaceous wetland",
    60: "Mangroves",
    70: "Moss and lichen",
    80: "Bare/sparse vegetation",
    90: "Built-up",
    100: "Permanent water bodies",
    110: "Snow and ice",
    254: "Unclassifiable",
    255: "NoData",
}

# Official browser palette (hex from the product), as 0-1 RGB.
COLORS = {
    10:  (0.000, 0.392, 0.000),
    20:  (1.000, 0.733, 0.133),
    30:  (1.000, 1.000, 0.298),
    40:  (0.941, 0.588, 1.000),
    50:  (0.000, 0.588, 0.588),
    60:  (0.000, 0.812, 0.459),
    70:  (0.980, 0.902, 0.627),
    80:  (0.706, 0.706, 0.706),
    90:  (0.980, 0.000, 0.000),
    100: (0.000, 0.392, 0.784),
    110: (0.941, 0.941, 0.941),
    254: (0.039, 0.039, 0.039),
}

# ── Model assumptions (YOURS to tune; values kept from your __main__.py) ──────
# NOTE: fire_travel_time() divides by flammability, so a higher value means a
# FASTER fire. In most fire-behaviour practice, grass spreads fire faster than
# forest litter, so Tree=1.0 > Grass=0.6 is an assumption worth reviewing.
FLAMMABILITY = {
    10: 1.0, 20: 0.7, 30: 0.6, 40: 0.5, 50: 0.4, 60: 0.7,
    70: 0.1, 80: 0.1, 90: 0.0, 100: 0.0, 110: 0.0, 254: 0.0, 255: 0.0,
}

# ── Routing assumptions ───────────────────────────────────────────────────────
# Cells nobody can walk across.
OBSTACLE_CODES = (100, 110, 254, 255)      # water, snow/ice, unclassifiable, nodata

# Built-up (90) contains ROADS, so it must stay walkable.  A road is cheaper to
# walk than forest or grass, so give it a cost multiplier < 1.
# (At 10 m the product cannot separate a road from a building; set to 1.0 for
#  a neutral treatment.)
TERRAIN_COST_FACTOR = {90: 0.6}

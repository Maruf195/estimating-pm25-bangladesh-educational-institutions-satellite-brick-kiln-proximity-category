"""Distance from each institution to its nearest brick kiln.

For each institution, kiln pixels are read from the mask tile that contains it
and from the eight tiles around that one. Institutions with no kiln pixel in
those tiles are left out.

    python -m kiln_pm25.distance --districts DIR --institutions FILE.xlsx --out OUT.csv

DIR holds one folder per district with GeoTIFF masks named patch_ROW_COL.tif in
DIR/<district>/annotations. FILE needs INSTITUTE_NAME, Longitude and Latitude.
"""

import argparse
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from geopy.distance import geodesic

EARTH_RADIUS_KM = 6371.0
KILN_VALUE = 202  # value of kiln pixels in the annotation masks
TILE_NAME = re.compile(r"_(\d+)_(\d+)\.tif$")


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 2 * EARTH_RADIUS_KM * np.arctan2(np.sqrt(a), np.sqrt(1 - a))


def nearest_kiln(lat, lon, kiln_lat, kiln_lon):
    """Return (distance_km, kiln_lat, kiln_lon), or None if there are no kilns.

    Distances are geodesic on the WGS84 ellipsoid. The faster haversine formula
    differs from it by less than 1%, so it safely narrows down the candidates.
    """
    if len(kiln_lat) == 0:
        return None
    rough = haversine_km(lat, lon, kiln_lat, kiln_lon)
    candidates = np.flatnonzero(rough <= rough.min() * 1.02 + 1e-6)
    exact = [geodesic((lat, lon), (kiln_lat[i], kiln_lon[i])).km for i in candidates]
    best = int(np.argmin(exact))
    i = candidates[best]
    return exact[best], float(kiln_lat[i]), float(kiln_lon[i])


@lru_cache(maxsize=64)
def read_kiln_pixels(path, kiln_value):
    """Latitudes and longitudes of the kiln pixel centres in one mask."""
    import rasterio
    from rasterio.transform import xy

    with rasterio.open(path) as src:
        rows, cols = np.nonzero(src.read(1) == kiln_value)
        if rows.size == 0:
            return np.empty(0), np.empty(0)
        lon, lat = xy(src.transform, rows, cols)
    return np.asarray(lat), np.asarray(lon)


def neighbour_tiles(path):
    """The tile itself and those around it that exist on disk."""
    path = Path(path)
    match = TILE_NAME.search(path.name)
    row, col = int(match[1]), int(match[2])
    prefix = path.name[: match.start()]
    tiles = [path.with_name(f"{prefix}_{r:03d}_{c:03d}.tif")
             for r in range(row - 1, row + 2) for c in range(col - 1, col + 2)
             if r >= 0 and c >= 0]
    return [t for t in tiles if t.exists()]


def process_district(mask_dir, institutions, kiln_value=KILN_VALUE):
    import rasterio

    rows = []
    for tile in sorted(Path(mask_dir).glob("*.tif")):
        with rasterio.open(tile) as src:
            b = src.bounds
        inside = institutions[institutions.Longitude.between(b.left, b.right)
                              & institutions.Latitude.between(b.bottom, b.top)]
        if inside.empty:
            continue
        pixels = [read_kiln_pixels(str(t), kiln_value) for t in neighbour_tiles(tile)]
        kiln_lat = np.concatenate([p[0] for p in pixels])
        kiln_lon = np.concatenate([p[1] for p in pixels])
        for inst in inside.itertuples():
            found = nearest_kiln(inst.Latitude, inst.Longitude, kiln_lat, kiln_lon)
            if found:
                rows.append((inst.Index, inst.INSTITUTE_NAME, inst.Latitude,
                             inst.Longitude, *found))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--districts", type=Path, required=True)
    parser.add_argument("--institutions", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--kiln-value", type=int, default=KILN_VALUE)
    args = parser.parse_args()

    read = pd.read_csv if args.institutions.suffix == ".csv" else pd.read_excel
    institutions = read(args.institutions).dropna(subset=["Longitude", "Latitude"])

    rows = []
    for mask_dir in sorted(args.districts.glob("*/annotations")):
        found = process_district(mask_dir, institutions, args.kiln_value)
        print(f"{mask_dir.parent.name}: {len(found)} institutions", flush=True)
        rows += found
    table = pd.DataFrame(rows, columns=["institution", "name", "latitude", "longitude",
                                        "distance_km", "kiln_lat", "kiln_lon"])
    # District rasters overlap at their borders: keep the nearest kiln found.
    table = table.sort_values("distance_km").drop_duplicates("institution")
    table.sort_values("institution").to_csv(args.out, index=False)
    print(f"{len(table)} of {len(institutions)} institutions written to {args.out}")


if __name__ == "__main__":
    main()

"""Kiln category (FCK, Zigzag or Unrecognized) for each institution.

Each institution's nearest kiln pixel takes the category of the closest
annotated kiln centroid, measured in degrees of latitude and longitude.

    python -m kiln_pm25.category              # check the labels in the shipped table
    python -m kiln_pm25.category --table IN.csv --out OUT.csv   # label a new table
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from . import config as cfg
from .distance import haversine_km


def assign_category(kiln_lat, kiln_lon, centroids):
    """Return the category and the distance (km) to the centroid it came from."""
    tree = cKDTree(centroids[["latitude", "longitude"]].to_numpy())
    _, idx = tree.query(np.column_stack([kiln_lat, kiln_lon]))
    match = centroids.iloc[idx]
    offset = haversine_km(np.asarray(kiln_lat), np.asarray(kiln_lon),
                          match.latitude.to_numpy(), match.longitude.to_numpy())
    return match.category.to_numpy(), offset


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--table", type=Path, default=cfg.DATA_PATH)
    parser.add_argument("--centroids", type=Path, default=cfg.KILN_PATH)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    table = pd.read_csv(args.table)
    labels, offset = assign_category(table.kiln_lat, table.kiln_lon,
                                     pd.read_csv(args.centroids))
    print(f"Offset to the matched centroid: median {np.median(offset):.2f} km, "
          f"over 1 km for {np.mean(offset > 1):.1%} of rows")
    if cfg.CATEGORY in table:
        same = int((labels == table[cfg.CATEGORY]).sum())
        print(f"Labels matching the table: {same} of {len(table)}")
    if args.out:
        table[cfg.CATEGORY] = labels
        table["category_offset_km"] = offset
        table.to_csv(args.out, index=False)


if __name__ == "__main__":
    main()

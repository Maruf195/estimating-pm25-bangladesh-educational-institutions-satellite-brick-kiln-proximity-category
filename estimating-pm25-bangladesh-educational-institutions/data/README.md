# Data

## `institutions_features.csv`

One row for each of 17,982 institutions. Satellite values are for February 2019.

| Column | Description | Source |
|---|---|---|
| `id` | Row identifier | |
| `kiln_lat`, `kiln_lon` | Nearest kiln pixel, degrees | Kiln segmentation masks |
| `kiln_category` | FCK, Zigzag or Unrecognized | Annotated centroids |
| `distance_km` | Geodesic (WGS84) distance to that pixel, km | Computed |
| `NO2`, `SO2`, `CO`, `O3`, `CH4`, `HCHO` | Column retrievals, in the units of the extracted product | Sentinel-5P |
| `NH3` | Column retrieval, in the units of the extracted product | IASI Metop-B |
| `AOD` | Aerosol optical depth at 0.55 µm | MODIS MAIAC |
| `pm25_ug_m3` | **Target.** PM2.5, µg/m³ | GHAP, 0.01° |

Names and coordinates of the institutions are left out. The register belongs to BANBEIS and most coordinates came from Google geocoding services, so their release depends on those terms. The models do not use them. `id` links each row to the full table held by the authors.

## `kiln_centroids.csv`

6,467 annotated kilns in 64 districts: district, source image, box index, category, and centroid latitude and longitude. Derived from the kiln dataset at https://doi.org/10.7910/DVN/DVQ0XJ.

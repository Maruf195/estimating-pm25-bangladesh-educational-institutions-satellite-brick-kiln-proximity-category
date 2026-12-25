# Estimating PM2.5 at educational institutions in Bangladesh

Code and data for the paper *Estimating PM2.5 at educational institutions in Bangladesh using satellite observations, brick-kiln proximity and kiln category* (Khan, Rouf, Rashid, Mahmud, Amin and Rahman; CCDS, Independent University, Bangladesh).

The project estimates February 2019 PM2.5 at 17,982 educational institutions. It compares six regression models on two feature sets to measure what brick-kiln information adds to satellite data:

| Feature set | Inputs |
|---|---|
| FS-1 | NO2, SO2, CO, O3, CH4, HCHO, NH3, AOD |
| FS-2 | FS-1, distance to the nearest kiln, category of that kiln (FCK, Zigzag, Unrecognized) |

The target is PM2.5 from the GHAP 0.01° product, not a ground measurement.

## Quick start

Requires Python 3.10 or later.

```bash
pip install -r requirements.txt
python -m kiln_pm25.ablation     # cross-validation, writes results/
python -m kiln_pm25.figures      # writes figures/
python -m pytest                 # tests
```

The cross-validation takes a few minutes on two CPU cores. Add `--settings tuned` for the second set of model settings, which takes longer.


## Repository layout

```
kiln_pm25/
  config.py      paths, feature sets, model settings
  distance.py    distance to the nearest kiln, from the segmentation masks
  category.py    category of the nearest kiln, from the annotated centroids
  modeling.py    preprocessing and the six models
  ablation.py    five-fold cross-validation, FS-1 against FS-2
  figures.py     result figures
data/            modelling table and kiln centroids (see data/README.md)
results/         scores, coefficients and feature importances
figures/         figures drawn by figures.py
tests/
```

## Rebuilding the kiln variables

`category.py` runs on the included files and reproduces all 17,982 labels:

```bash
python -m kiln_pm25.category
```

`distance.py` needs the raw masks from [Harvard Dataverse](https://doi.org/10.7910/DVN/DVQ0XJ) and the institution list, which is not included:

```bash
python -m kiln_pm25.distance --districts masks/ --institutions institutions.xlsx --out distances.csv
```

It searches the mask tile that holds the institution and the eight around it. Institutions with no kiln in those tiles are left out.

## Not included

- Institution names and coordinates (see `data/README.md`)
- Code for geocoding the institutions and for sampling the satellite products at each location


## Citation

See `CITATION.cff`.

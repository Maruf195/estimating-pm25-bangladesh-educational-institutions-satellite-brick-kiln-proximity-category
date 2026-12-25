import numpy as np
import pandas as pd
import pytest
from geopy.distance import geodesic

from kiln_pm25 import config as cfg
from kiln_pm25.ablation import compare
from kiln_pm25.category import assign_category
from kiln_pm25.distance import KILN_VALUE, nearest_kiln, process_district
from kiln_pm25.modeling import feature_names, get_xy, load_data, make_model


@pytest.fixture(scope="module")
def df():
    return load_data()


def test_table_is_complete(df):
    assert len(df) == 17982
    assert not df.isna().any().any()
    assert df.id.is_unique
    assert set(df[cfg.CATEGORY]) == {"FCK", "Zigzag", "Unrecognized"}
    assert df[cfg.TARGET].between(30, 151).all()


def test_table_has_no_institution_names_or_coordinates(df):
    assert not {"name", "school_name", "latitude", "longitude"} & set(df.columns)


def test_categories_can_be_rebuilt(df):
    labels, _ = assign_category(df.kiln_lat, df.kiln_lon, pd.read_csv(cfg.KILN_PATH))
    assert (labels == df[cfg.CATEGORY]).all()


def test_nearest_kiln_matches_brute_force():
    rng = np.random.default_rng(0)
    for _ in range(20):
        lat, lon = rng.uniform(21, 26), rng.uniform(88, 92)
        klat, klon = lat + rng.normal(0, 0.03, 200), lon + rng.normal(0, 0.03, 200)
        brute = min(geodesic((lat, lon), p).km for p in zip(klat, klon))
        assert nearest_kiln(lat, lon, klat, klon)[0] == pytest.approx(brute, abs=1e-12)
    assert nearest_kiln(23, 90, np.empty(0), np.empty(0)) is None


def test_kiln_in_neighbouring_tile_is_found(tmp_path):
    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import from_origin

    for col in range(3):
        mask = np.zeros((10, 10), "uint8")
        if col == 1:
            mask[5, 0] = KILN_VALUE
        with rasterio.open(tmp_path / f"patch_000_{col:03d}.tif", "w", driver="GTiff",
                           height=10, width=10, count=1, dtype="uint8", crs="EPSG:4326",
                           transform=from_origin(90 + col * 0.01, 23, 0.001, 0.001)) as f:
            f.write(mask, 1)
    schools = pd.DataFrame({"INSTITUTE_NAME": ["A"], "Longitude": [90.0095],
                            "Latitude": [22.9945]})
    rows = process_district(tmp_path, schools)
    assert len(rows) == 1
    assert rows[0][4] == pytest.approx(geodesic((22.9945, 90.0095), (22.9945, 90.0105)).km)


def test_linear_models_leave_out_fck(df):
    X, y = get_xy(df, "FS-2")
    for name, categories in (("linear", 2), ("gb", 3)):
        names = feature_names(make_model(name, "FS-2").fit(X[:500], y[:500]))
        assert len(names) == 9 + categories
        assert ("FCK" in names) == (categories == 3)


def test_gain_uses_the_same_statistic_for_both_feature_sets():
    folds = pd.DataFrame({"model": "m", "feature_set": ["FS-1"] * 2 + ["FS-2"] * 2,
                          "fold": [1, 2, 1, 2], "r2": [.5, .7, .6, .8],
                          "rmse": [4., 2., 3., 1.]})
    row = compare(folds).iloc[0]
    assert row.r2_fs1 == pytest.approx(.6) and row.r2_fs2 == pytest.approx(.7)
    assert row.rmse_drop == pytest.approx(1) and row.folds_improved == 2

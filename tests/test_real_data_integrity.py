"""Pruebas sobre los datos reales de entrenamiento (se omiten si no están disponibles)."""
import numpy as np
import pandas as pd
import pytest
from src.utils.data.loaders import find_project_root, load_config, load_panel_base, load_stock_eow, load_sales_clean, weekly_units_by_type, _safe
from src.utils.features.population import build_universe, verify_absent_targets
from src.utils.features.build_features import make_matrices, build_feature_table

ROOT = find_project_root(__import__("pathlib").Path(__file__).parent)
pytestmark = pytest.mark.skipif(not (ROOT / "src/data/processed/panel_weekly_modeling_base_train.csv").is_file(), reason="sin datos")


@pytest.fixture(scope="module")
def built():
    cfg = load_config(ROOT); panel, stock, sales = load_panel_base(ROOT, cfg), load_stock_eow(ROOT, cfg), load_sales_clean(ROOT, cfg)
    uni, _ = verify_absent_targets(build_universe(panel, 40), sales)
    M = make_matrices(panel, stock, weekly_units_by_type(sales), cfg, sales.groupby("Product Category")["Product Division"].agg(lambda s: s.mode()[0]).to_dict())
    return cfg, panel, uni, build_feature_table(uni, M, cfg)


def test_population_counts(built):
    cfg, panel, uni, X = built
    assert len(uni) == 29937 and int(uni.target_observed.sum()) == 29795 and int((uni.target_observed == 0).sum()) == 142
    assert X.week_idx.max() == 39 and len(X) == len(uni)


def test_independent_recomputation_on_sample(built):
    cfg, panel, uni, X = built; have = {k: dict(zip(g.week_idx, g.units_sold)) for k, g in panel.groupby(["Store", "Product Category"])}
    for r in X.sample(400, random_state=1).itertuples():
        h = have[(r.Store, r._2)]; t = r.week_idx
        w4 = [h[w] for w in range(max(0, t - 4), t) if w in h]; sold = [w for w, v in h.items() if w < t and v > 0]
        assert np.isclose(r.roll_mean_4, np.mean(w4)); assert r.n_obs_4 == len(w4)
        assert np.isclose(r.weeks_since_last_sale, t - max(sold) if sold else np.nan, equal_nan=True)
        assert r.weeks_observed == sum(1 for w in h if w < t)


def test_restricted_folder_is_blocked():
    from pathlib import Path
    with pytest.raises(PermissionError): _safe(Path("x/data/restricted/full_period_data/a.csv"))

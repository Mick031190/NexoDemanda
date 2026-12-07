import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CFG = {"period": {"start_monday": "2025-06-02", "n_weeks": 14}, "windows": [4, 8], "lags": [1, 2, 4, 8], "mature_min_prior_weeks": 8}


@pytest.fixture(scope="session")
def cfg():
    return CFG


@pytest.fixture(scope="session")
def synth(cfg):
    """Panel sintético: 6 series, 14 semanas, huecos, inicios tardíos y snapshots de stock con faltantes."""
    rng = np.random.default_rng(7); n = cfg["period"]["n_weeks"]; rows, srows, tr = [], [], []
    for i in range(6):
        store, cat = f"S{i % 3}", f"C{i % 2}"
        start = rng.integers(0, 4); weeks = [w for w in range(start, n) if rng.random() > (0.25 if i == 5 else 0.05)]
        for w in weeks:
            u = float(rng.poisson(3)); rows.append(dict(Store=store, **{"Product Category": cat}, week_idx=w, units_sold=u,
                       returned_units=float(rng.integers(0, 2)), sales_amount_gross=u * 100.0, cogs_gross=u * 40.0))
            if rng.random() > 0.1:
                srows.append(dict(Store=store, **{"Product Category": cat}, week_idx=w, stock_qty_positive_eow=float(rng.integers(0, 50)),
                       stock_sku_count_eow=5.0, stock_sku_positive_count_eow=3.0, stock_sku_negative_count_eow=0.0, stock_sku_zero_count_eow=1.0))
            tr.append(dict(Store=store, **{"Product Category": cat}, week_idx=w, Promo=float(rng.integers(0, int(u) + 1)) if u > 0 else 0.0))
    panel = pd.DataFrame(rows).drop_duplicates(["Store", "Product Category", "week_idx"])
    panel = panel.sort_values(["Store", "Product Category", "week_idx"]).reset_index(drop=True)
    stock = pd.DataFrame(srows).drop_duplicates(["Store", "Product Category", "week_idx"])
    ut = pd.DataFrame(tr).drop_duplicates(["Store", "Product Category", "week_idx"])
    return panel, stock, ut

from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from src.utils.data.rebuild import clean_sales, clean_inventory, weekly_panel, stock_eow, modeling_base, TRAIN_CUTOFF, HOLDOUT_CUTOFF

ROOT = Path(__file__).resolve().parents[1]
ORIG = ROOT / "src/data/restricted/full_period_data/retail_sales_ml_apl.csv"
pytestmark = pytest.mark.skipif(not ORIG.is_file(), reason="sin CSV originales (datos privados, no versionados)")


def test_cutoff_after_training_requires_permission():
    with pytest.raises(PermissionError):
        clean_sales(ROOT, HOLDOUT_CUTOFF)
    with pytest.raises(PermissionError):
        clean_inventory(ROOT, HOLDOUT_CUTOFF)


def _same(new: pd.DataFrame, rel: str, keys: list[str]) -> bool:
    old = pd.read_csv(ROOT / rel, low_memory=False); new = new[old.columns].copy()
    for df in (new, old):
        for c in [c for c in df.columns if "date" in c.lower() or c.startswith("week_start") or c.startswith("week_end")]:
            df[c] = pd.to_datetime(df[c]).dt.strftime("%Y-%m-%d")
    a, b = new.sort_values(keys).reset_index(drop=True), old.sort_values(keys).reset_index(drop=True)
    if a.shape != b.shape:
        return False
    for c in old.columns:
        if pd.api.types.is_numeric_dtype(b[c]) or pd.api.types.is_bool_dtype(b[c]):
            if not np.allclose(a[c].astype(float), b[c].astype(float), equal_nan=True, atol=1e-6): return False
        elif not (a[c].fillna("").astype(str) == b[c].fillna("").astype(str)).all():
            return False
    return True


def test_rebuild_reproduces_training_files_exactly():
    s, i = clean_sales(ROOT, TRAIN_CUTOFF), clean_inventory(ROOT, TRAIN_CUTOFF)
    p, st = weekly_panel(s, i, TRAIN_CUTOFF), stock_eow(i, TRAIN_CUTOFF)
    k = ["Store", "Product Category", "week_start"]
    assert _same(s, "src/data/interim/retail_sales_clean_train_period.csv", list(s.columns))
    assert _same(i, "src/data/interim/retail_inventory_intervals_train_period.csv", list(i.columns))
    assert _same(p, "src/data/processed/panel_weekly_store_category_train.csv", k)
    assert _same(st, "src/data/processed/stock_weekly_eow_store_category_train.csv", k)
    assert _same(modeling_base(p, st), "src/data/processed/panel_weekly_modeling_base_train.csv", k)
    assert pd.to_datetime(s["Transaction Date"]).max() <= TRAIN_CUTOFF and pd.to_datetime(i["End Date"]).max() <= TRAIN_CUTOFF

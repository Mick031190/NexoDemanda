from pathlib import Path
import pandas as pd
import pytest
from src.utils.data.rebuild import (clean_sales, clean_inventory, weekly_panel, stock_eow, modeling_base, same_content,
                                    TRAIN_CUTOFF, HOLDOUT_CUTOFF)

ROOT = Path(__file__).resolve().parents[1]
ORIG = ROOT / "src/data/restricted/full_period_data/retail_sales_ml_apl.csv"
PROC = ROOT / "src/data/processed/panel_weekly_store_category_train.csv"
pytestmark = pytest.mark.skipif(not (ORIG.is_file() and PROC.is_file()), reason="sin CSV originales o procesados (datos privados, no versionados)")
K = ["Store", "Product Category", "week_start"]


def test_cutoff_after_training_requires_permission():
    with pytest.raises(PermissionError):
        clean_sales(ROOT, HOLDOUT_CUTOFF)
    with pytest.raises(PermissionError):
        clean_inventory(ROOT, HOLDOUT_CUTOFF)


def test_rebuild_reproduces_training_files_exactly():
    s, i = clean_sales(ROOT, TRAIN_CUTOFF), clean_inventory(ROOT, TRAIN_CUTOFF)
    p, st = weekly_panel(s, i, TRAIN_CUTOFF), stock_eow(i, TRAIN_CUTOFF)
    d = ROOT / "src/data"
    assert same_content(s, d / "interim/retail_sales_clean_train_period.csv")
    assert same_content(i, d / "interim/retail_inventory_intervals_train_period.csv")
    assert same_content(p, d / "processed/panel_weekly_store_category_train.csv", K)
    assert same_content(st, d / "processed/stock_weekly_eow_store_category_train.csv", K)
    assert same_content(modeling_base(p, st), d / "processed/panel_weekly_modeling_base_train.csv", K)
    assert pd.to_datetime(s["Transaction Date"]).max() <= TRAIN_CUTOFF and pd.to_datetime(i["End Date"]).max() <= TRAIN_CUTOFF


def test_same_content_detects_changes(tmp_path):
    df = pd.DataFrame({"a": [1.0, 2.0], "b": ["x", "y"]}); df.to_csv(tmp_path / "f.csv", index=False)
    assert same_content(df.iloc[::-1], tmp_path / "f.csv")                      # el orden de filas no importa
    assert not same_content(df.assign(a=[1.0, 2.5]), tmp_path / "f.csv")        # un valor distinto sí

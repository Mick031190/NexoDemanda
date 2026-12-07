import numpy as np
import pandas as pd
import pytest
from src.utils.features.population import build_universe, verify_absent_targets
from src.utils.evaluation.backtesting import make_folds, assert_no_holdout, validate_phase_layout
from src.utils.evaluation.metrics import mase_scale, mase, wape


def _sales(rows):
    return pd.DataFrame(rows, columns=["Store", "Product Category", "week_idx", "Qty Sold", "Gross Units Sold", "Returned Units"])


def _panel():
    return pd.DataFrame({"Store": ["S"] * 3, "Product Category": ["C"] * 3, "week_idx": [0, 1, 3], "units_sold": [2.0, 1.0, 4.0]})


def test_absent_zero_requires_no_gross_sales():
    uni = build_universe(_panel(), 6)           # t=1 (obs), t=2 (ausente), t=4 (ausente)
    ok, chk = verify_absent_targets(uni, _sales([["S", "C", 0, 2, 2, 0]]))
    assert ok.loc[ok.week_idx == 2, "target"].iloc[0] == 0 and chk.loc["TOTAL ausentes", "unidades_brutas"] == 0
    with pytest.raises(ValueError):
        verify_absent_targets(uni, _sales([["S", "C", 2, 3, 3, 0]]))


def test_returns_only_week_is_flagged_not_hidden():
    uni = build_universe(_panel(), 6); ok, _ = verify_absent_targets(uni, _sales([["S", "C", 2, -1, 0, 1]]))
    assert ok.loc[ok.week_idx == 2, "target_basis"].iloc[0] == "verified_returns_only_zero_gross"


def test_phase_layout_and_holdout_guard():
    lay = validate_phase_layout(); assert lay.set_index("phase").loc["tuning", ["origin_from", "origin_to"]].tolist() == [23, 30]
    assert lay.set_index("phase").loc["comparison", ["target_from", "target_to"]].tolist() == [32, 39]
    f = make_folds("tuning"); assert f.target_week.min() == 24 and f.target_week.max() == 31 and (f.origin == f.target_week - 1).all()
    with pytest.raises(PermissionError): make_folds("holdout")
    assert make_folds("holdout", allow_holdout=True).target_week.tolist() == list(range(40, 46))
    with pytest.raises(PermissionError): assert_no_holdout([38, 39, 40])
    assert_no_holdout(range(0, 40))


def test_mase_scale_validity_and_no_fallback():
    X = np.array([[1, 2, 3, 4, 5, 6.], [0, 0, 0, 0, 0, 0.], [1, np.nan, 3, np.nan, 5, 6.], [1, 3, np.nan, np.nan, np.nan, np.nan]])
    s = mase_scale(X, origin=5, min_pairs=4)
    assert s.valid.tolist() == [True, False, False, False] and s.scale.iloc[0] == 1.0 and s.scale.iloc[1:].isna().all()
    assert np.isclose(mase([1, 2], [2, 4], [1.0, np.nan]), 1.0)


def test_scale_ignores_future_weeks():
    X = np.array([[1, 2, 3, 4, 5, 100.]]); assert mase_scale(X, origin=4, min_pairs=4).scale.iloc[0] == 1.0


def test_wape():
    assert np.isclose(wape([2, 2], [1, 3]), 0.5)

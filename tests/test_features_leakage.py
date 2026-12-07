import numpy as np
import pandas as pd
import pytest
from src.utils.features import build_features as bf
from src.utils.features.build_features import make_matrices, compute_week_features, build_feature_table, feature_specs
from src.utils.features.population import build_universe
from src.utils.features.validation import check_no_future_dependence, FORBIDDEN


def _M(synth, cfg):
    panel, stock, ut = synth
    return make_matrices(panel, stock, ut, cfg)


def test_future_perturbation_does_not_change_features(synth, cfg):
    M = _M(synth, cfg)
    out = check_no_future_dependence(M, cfg, range(1, cfg["period"]["n_weeks"]))
    assert out["variables_que_cambian"].sum() == 0


def test_negative_control_detects_leak(synth, cfg, monkeypatch):
    """Una variable que lea la semana t debe ser detectada por la prueba de perturbación."""
    M = _M(synth, cfg); orig = bf.compute_week_features

    def leaky(t, M_, cfg_):
        F = orig(t, M_, cfg_); F["lag_1"] = M_["units"][:, t]; return F
    monkeypatch.setattr("src.utils.features.validation.compute_week_features", leaky)
    with pytest.raises(AssertionError):
        check_no_future_dependence(M, cfg, [5, 6])


def test_lags_follow_calendar_not_row_order(synth, cfg):
    panel, _, _ = synth; M = _M(synth, cfg)
    for (s, c), g in panel.groupby(["Store", "Product Category"]):
        i = M["sidx"].get_loc((s, c)); have = dict(zip(g.week_idx, g.units_sold))
        for t in range(1, cfg["period"]["n_weeks"]):
            F = compute_week_features(t, M, cfg)
            for k in cfg["lags"]:
                exp = have.get(t - k, np.nan) if t - k >= 0 else np.nan
                assert np.isclose(F[f"lag_{k}"][i], exp, equal_nan=True)


def test_rolling_uses_only_observed_weeks(synth, cfg):
    panel, _, _ = synth; M = _M(synth, cfg)
    for (s, c), g in panel.groupby(["Store", "Product Category"]):
        i = M["sidx"].get_loc((s, c)); have = dict(zip(g.week_idx, g.units_sold))
        for t in range(1, cfg["period"]["n_weeks"]):
            vals = [have[w] for w in range(max(0, t - 4), t) if w in have]
            F = compute_week_features(t, M, cfg)
            assert F["n_obs_4"][i] == len(vals)
            assert np.isclose(F["roll_mean_4"][i], np.mean(vals) if vals else np.nan, equal_nan=True)


def test_missing_stock_is_nan_not_zero(synth, cfg):
    M = _M(synth, cfg); panel, stock, ut = synth
    X = build_feature_table(_uni(panel, cfg), M, cfg)
    assert (X["stock_pos_l1"].isna() == X["stock_missing_l1"].astype(bool)).all()
    assert X["stock_missing_l1"].sum() > 0


def _uni(panel, cfg):
    u = build_universe(panel, cfg["period"]["n_weeks"]); u["target"] = u["units_panel"].fillna(0.0)
    u["target_basis"] = np.where(u.target_observed == 1, "observed_in_panel", "verified_no_transactions"); return u.drop(columns="units_panel")


def test_no_forbidden_columns_in_catalog(cfg):
    assert not set(FORBIDDEN) & set(feature_specs(cfg))


def test_universe_requires_row_at_t_minus_1(synth, cfg):
    panel, _, _ = synth; u = build_universe(panel, cfg["period"]["n_weeks"]); have = set(zip(panel.Store, panel["Product Category"], panel.week_idx))
    assert all((s, c, t - 1) in have for s, c, t in zip(u.Store, u["Product Category"], u.week_idx))
    assert u.week_idx.min() >= 1 and u.week_idx.max() <= cfg["period"]["n_weeks"] - 1

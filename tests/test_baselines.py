import numpy as np
import pandas as pd
import pytest
from src.utils.features.build_features import make_matrices, compute_week_features, build_feature_table
from src.utils.features.population import build_universe
from src.utils.models.baselines import BASELINES, predict_baselines, recompute_from_matrix, maturity_segment
from src.utils.evaluation.scoring import units_matrix, attach_mase_scale, score

# folds reducidos para el panel sintético de 14 semanas (misma estructura: objetivo t, origen t-1)
PH = {"phases": {"tuning": {"target_weeks": [4, 8]}, "comparison": {"target_weeks": [9, 13]}, "holdout": {"target_weeks": [40, 45]}}}


def _X(synth, cfg):
    panel, stock, ut = synth; M = make_matrices(panel, stock, ut, cfg)
    u = build_universe(panel, cfg["period"]["n_weeks"]); u["target"] = u["units_panel"].fillna(0.0)
    u["target_basis"] = np.where(u.target_observed == 1, "observed_in_panel", "verified_no_transactions")
    return build_feature_table(u.drop(columns="units_panel"), M, cfg), M


def test_baselines_match_hand_computation(synth, cfg):
    """Recálculo independiente por serie (diccionario semana -> unidades): solo semanas < t, huecos ignorados."""
    panel, _, _ = synth; X, _ = _X(synth, cfg)
    have = {(s, c): dict(zip(g.week_idx, g.units_sold)) for (s, c), g in panel.groupby(["Store", "Product Category"])}
    P = pd.concat([predict_baselines(X, ph, PH) for ph in ("tuning", "comparison")])
    for r in P.to_dict("records"):
        h, t = have[(r["Store"], r["Product Category"])], r["week_idx"]
        win = {"naive": 1, "ma_4": 4, "ma_8": 8, "hist_mean": t}[r["baseline"]]
        vals = [h[w] for w in range(max(0, t - win), t) if w in h]
        assert np.isclose(r["pred"], np.mean(vals) if vals else np.nan, equal_nan=True)
    assert set(P.baseline) == set(BASELINES) and P.week_idx.between(4, 13).all() and (P.origin == P.week_idx - 1).all()


def test_matrix_recompute_equals_feature_engineering(synth, cfg):
    _, M = _X(synth, cfg)
    for t in range(1, cfg["period"]["n_weeks"]):
        F, R = compute_week_features(t, M, cfg), recompute_from_matrix(M["units"], t)
        for b, col in BASELINES.items():
            assert np.allclose(F[col], R[b], equal_nan=True), (t, b)


def test_future_perturbation_does_not_change_baselines(synth, cfg):
    _, M = _X(synth, cfg); rng = np.random.default_rng(0)
    for t in range(1, cfg["period"]["n_weeks"]):
        M2 = dict(M); U2 = M["units"].copy(); U2[:, t:] = rng.poisson(50, U2[:, t:].shape); M2["units"] = U2
        F, F2 = compute_week_features(t, M, cfg), compute_week_features(t, M2, cfg)
        R, R2 = recompute_from_matrix(M["units"], t), recompute_from_matrix(U2, t)
        for b, col in BASELINES.items():
            assert np.allclose(F[col], F2[col], equal_nan=True) and np.allclose(R[b], R2[b], equal_nan=True)


def test_unobserved_weeks_are_not_zero():
    U = np.array([[4.0, np.nan, np.nan, 4.0, 9.0], [4.0, 2.0, np.nan, np.nan, 9.0]])
    R = recompute_from_matrix(U, 4)
    assert R["ma_4"][0] == 4.0 and R["hist_mean"][0] == 4.0 and R["naive"][0] == 4.0   # huecos no bajan la media
    assert np.isnan(R["naive"][1]) and R["ma_4"][1] == 3.0                               # t-1 desconocido -> naive NaN, no 0


def test_holdout_is_blocked(synth, cfg):
    X, _ = _X(synth, cfg)
    with pytest.raises(PermissionError):
        predict_baselines(X, "holdout", PH)
    with pytest.raises(PermissionError):
        predict_baselines(pd.concat([X, X.head(1).assign(week_idx=40)]), "tuning", PH)
    with pytest.raises(PermissionError):
        units_matrix(pd.DataFrame({"Store": ["S"], "Product Category": ["C"], "week_idx": [41], "units_sold": [1.0]}),
                     pd.MultiIndex.from_tuples([("S", "C")]), 46)


def test_population_A_excludes_absent_targets(synth, cfg):
    X, _ = _X(synth, cfg)
    assert (X.target_observed == 0).any()
    B, A = predict_baselines(X, "comparison", PH, "B"), predict_baselines(X, "comparison", PH, "A")
    assert (A.target_observed == 1).all() and len(B) - len(A) == 4 * int(((X.target_observed == 0) & X.week_idx.between(9, 13)).sum())


def test_units_matrix_keeps_nan_and_mase_scale_uses_origin():
    sidx = pd.MultiIndex.from_tuples([("S", "A"), ("S", "B")], names=["Store", "Product Category"])
    panel = pd.DataFrame({"Store": "S", "Product Category": ["A"] * 7 + ["B"] * 3,
                          "week_idx": list(range(7)) + [0, 1, 6], "units_sold": [1, 2, 3, 4, 5, 6, 100, 1, 2, 3.0]})
    U = units_matrix(panel, sidx, 7)
    assert np.isnan(U[1, 2:6]).all() and U[0, 6] == 100
    preds = pd.DataFrame({"Store": "S", "Product Category": ["A", "B"], "week_idx": 6, "target": [100.0, 3.0], "pred": [6.0, 2.0]})
    out = attach_mase_scale(preds, U, sidx, 4)
    assert out.mase_scale.iloc[0] == 1.0 and np.isnan(out.mase_scale.iloc[1]) and out.mase_reason.iloc[1] == "insufficient_pairs"
    s = score(out.assign(baseline="x"), ["baseline"]).iloc[0]
    assert s.n_obs == 2 and s.mase_n == 1 and s.mase_coverage_pct == 50 and s.mase_undef_insufficient_pairs == 1
    assert np.isclose(s.MASE, 94.0) and np.isclose(s.MAE, 47.5) and np.isclose(s.WAPE, 95 / 103)


def test_zero_scale_mase_undefined():
    sidx = pd.MultiIndex.from_tuples([("S", "Z")], names=["Store", "Product Category"])
    U = units_matrix(pd.DataFrame({"Store": "S", "Product Category": "Z", "week_idx": range(6), "units_sold": 0.0}), sidx, 6)
    out = attach_mase_scale(pd.DataFrame({"Store": ["S"], "Product Category": ["Z"], "week_idx": [5], "target": [0.0], "pred": [0.0]}), U, sidx)
    s = score(out.assign(b=1), ["b"]).iloc[0]
    assert np.isnan(s.MASE) and s.mase_undef_zero_scale == 1 and np.isnan(s.WAPE)


def test_maturity_segment():
    d = pd.DataFrame({"weeks_observed": [3, 10, 10], "n_obs_8": [3, 6, 8]})
    assert maturity_segment(d).tolist() == ["corta (<8 sem. obs.)", "madura con huecos (n_obs_8<8)", "madura completa"]

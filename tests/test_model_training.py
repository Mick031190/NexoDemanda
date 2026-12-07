import numpy as np
import pandas as pd
import pytest
from src.utils.features.build_features import make_matrices, build_feature_table
from src.utils.features.population import build_universe
from src.utils.models.model_training import resolve_features, prepare, walk_forward, fit_final, spec_name

PH = {"phases": {"tuning": {"target_weeks": [4, 8]}, "comparison": {"target_weeks": [9, 13]}, "holdout": {"target_weeks": [40, 45]}}}
FEATS = ["Store", "Product Category", "lag_1", "lag_2", "roll_mean_4", "hist_mean", "n_obs_4", "stock_pos_l1"]
SPECS = [{"family": "xgb", "params": {"n_estimators": 30, "max_depth": 3}}, {"family": "rf", "params": {"n_estimators": 20}},
         {"family": "poisson", "params": {"alpha": 1.0}}]


@pytest.fixture(scope="module")
def X(synth, cfg):
    panel, stock, ut = synth; M = make_matrices(panel, stock, ut, cfg)
    u = build_universe(panel, cfg["period"]["n_weeks"]); u["target"] = u["units_panel"].fillna(0.0)
    u["target_basis"] = np.where(u.target_observed == 1, "observed_in_panel", "verified_no_transactions")
    return build_feature_table(u.drop(columns="units_panel"), M, cfg)


@pytest.mark.parametrize("spec", SPECS, ids=lambda s: s["family"])
def test_future_labels_do_not_change_predictions(X, spec):
    """Cambiar los objetivos de las semanas >= t no altera la predicción de t (ni las anteriores)."""
    base = walk_forward(X, "tuning", spec, FEATS, PH, n_jobs=1)
    for t in (5, 7):
        Xp = X.copy(); m = Xp.week_idx >= t
        Xp.loc[m, "target"] = np.random.default_rng(t).poisson(80, m.sum()).astype(float)
        pert = walk_forward(Xp, "tuning", spec, FEATS, PH, n_jobs=1)
        keep = base.week_idx <= t
        assert np.allclose(base.loc[keep, "pred"], pert.loc[keep, "pred"]), (spec["family"], t)
    assert (base.pred >= 0).all() and (base.origin == base.week_idx - 1).all() and base.week_idx.between(4, 8).all()


def test_holdout_blocked(X):
    with pytest.raises(PermissionError):
        walk_forward(X, "holdout", SPECS[2], FEATS, PH)
    with pytest.raises(PermissionError):
        walk_forward(pd.concat([X, X.head(1).assign(week_idx=40)]), "tuning", SPECS[2], FEATS, PH)
    with pytest.raises(PermissionError):
        fit_final(X, SPECS[2], FEATS, 40)


def test_categories_come_from_training_only(X):
    tr, te = X[X.Store != "S2"], X[X.Store == "S2"]
    a, b = prepare(tr, te, FEATS, "xgb")
    assert "S2" not in a.Store.cat.categories and b.Store.isna().all()
    _, b_rf = prepare(tr, te, FEATS, "rf")
    assert b_rf.Store.isna().all()


def test_resolve_features_rejects_target_information():
    G = {"groups": {"ok": ["lag_1"], "bad": ["target_observed"], "bad2": ["week_idx"]},
         "ablation_sets": {"A": ["ok"], "B": ["ok", "bad"], "C": ["bad2"], "G2": "PENDIENTE"}}
    assert resolve_features(G, "A") == ["lag_1"]
    for s in ("B", "C"):
        with pytest.raises(ValueError):
            resolve_features(G, s)
    with pytest.raises(ValueError):
        resolve_features(G, "G2")


def test_saved_model_predicts_like_in_memory(X, tmp_path):
    import joblib
    from src.utils.models.model_training import save_model, predict_saved
    spec = SPECS[0]; m, Xtr = fit_final(X, spec, FEATS, 8)
    save_model(tmp_path / "m.joblib", m, Xtr, spec, FEATS)
    te = X[X.week_idx == 9]; _, Xte = prepare(X[X.week_idx <= 8], te, FEATS, "xgb")
    assert np.allclose(predict_saved(joblib.load(tmp_path / "m.joblib"), te), np.clip(m.predict(Xte), 0, None))


def test_holdout_needs_explicit_permission(X):
    Xh = pd.concat([X, X[X.week_idx == 13].assign(week_idx=40)])
    with pytest.raises(PermissionError):
        walk_forward(Xh, "holdout", SPECS[2], FEATS, PH)
    out = walk_forward(Xh, "holdout", SPECS[2], FEATS, {"phases": {**PH["phases"], "holdout": {"target_weeks": [40, 40]}}}, allow_holdout=True)
    assert out.week_idx.eq(40).all() and out.origin.eq(39).all()


def test_spec_name_is_stable():
    assert spec_name({"family": "xgb", "params": {"b": 2, "a": 1}}) == "xgb|a=1|b=2"

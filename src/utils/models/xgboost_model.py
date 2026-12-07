"""Fábrica de XGBoost (categorías nativas, NaN nativos). Semilla fija y un hilo por defecto para reproducibilidad."""
from __future__ import annotations
from xgboost import XGBRegressor

XGB_DEFAULTS = {"n_estimators": 400, "learning_rate": 0.05, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 1.0,
                "tree_method": "hist", "enable_categorical": True, "max_cat_to_onehot": 1, "random_state": 42}


def make_xgb(params: dict | None = None, n_jobs: int = -1) -> XGBRegressor:
    return XGBRegressor(**{**XGB_DEFAULTS, **(params or {}), "n_jobs": n_jobs})

"""Fábrica de Random Forest (scikit-learn admite NaN de forma nativa; las categorías llegan como códigos ordinales)."""
from __future__ import annotations
from sklearn.ensemble import RandomForestRegressor

RF_DEFAULTS = {"n_estimators": 300, "max_depth": None, "random_state": 42}


def make_rf(params: dict | None = None, n_jobs: int = -1) -> RandomForestRegressor:
    return RandomForestRegressor(**{**RF_DEFAULTS, **(params or {}), "n_jobs": n_jobs})

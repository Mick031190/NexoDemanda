"""Entrenamiento walk-forward (origen móvil expansivo, horizonte 1 semana) de modelos de ML.

Para la semana objetivo t el modelo se entrena con las filas de semanas <= t-1 (sus objetivos son unidades de semanas
<= t-1 y sus variables usan semanas < t-1) y predice las filas de la semana t. Ninguna etiqueta de t o posterior entra
en el ajuste, y el holdout (> 39) está bloqueado. El preprocesado (categorías, imputación, escalado) se ajusta en cada fold
solo con las filas de entrenamiento.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from ..data.loaders import KEYS
from ..evaluation.backtesting import make_folds, assert_no_holdout
from ..features.validation import FORBIDDEN
from .random_forest import make_rf
from .xgboost_model import make_xgb

CAT_COLS = ["Store", "Product Category", "Product Division"]
NON_FEATURES = {"target", "target_observed", "target_basis", "week_idx", "week_start"}   # metadatos de t: nunca predictores
CONTEXT = ["target_observed", "n_obs_4", "n_obs_8", "weeks_observed", "is_mature"]


def resolve_features(groups_json: dict, set_name: str) -> list[str]:
    """Lista de variables de un conjunto de ablación de `feature_groups.json` (fase 02)."""
    groups = groups_json["ablation_sets"][set_name]
    if isinstance(groups, str):
        raise ValueError(f"Conjunto {set_name} no disponible: {groups}")
    cols = [c for g in groups for c in groups_json["groups"][g]]
    bad = set(cols) & (NON_FEATURES | set(FORBIDDEN))
    if bad:
        raise ValueError(f"Columnas no permitidas como predictores: {sorted(bad)}")
    return cols


def spec_name(spec: dict) -> str:
    return spec["family"] + "|" + "|".join(f"{k}={v}" for k, v in sorted(spec.get("params", {}).items()))


def prepare(train: pd.DataFrame, test: pd.DataFrame, features: list[str], family: str):
    """Matrices de entrenamiento y predicción. Las categorías se definen SOLO con el entrenamiento (no vistas -> NaN)."""
    Xtr, Xte = train[features].copy(), test[features].copy()
    if family in ("xgb", "rf"):
        for c in [c for c in CAT_COLS if c in features]:
            dt = pd.CategoricalDtype(sorted(train[c].dropna().unique()))
            Xtr[c], Xte[c] = Xtr[c].astype(dt), Xte[c].where(Xte[c].isin(dt.categories)).astype(dt)
            if family == "rf":   # códigos ordinales; categoría no vista -> NaN (RF de sklearn admite NaN)
                Xtr[c], Xte[c] = (s.cat.codes.astype(float).replace(-1.0, np.nan) for s in (Xtr[c], Xte[c]))
    return Xtr, Xte


def build_model(spec: dict, features: list[str], n_jobs: int = -1):
    fam, params = spec["family"], spec.get("params", {})
    if fam == "xgb":
        return make_xgb(params, n_jobs)
    if fam == "rf":
        return make_rf(params, n_jobs)
    if fam == "poisson":
        cats = [c for c in CAT_COLS if c in features]; nums = [c for c in features if c not in cats]
        pre = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), cats),
                                 ("num", Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)),
                                                   ("sc", StandardScaler())]), nums)])
        return Pipeline([("pre", pre), ("glm", PoissonRegressor(max_iter=3000, **params))])
    raise ValueError(f"Familia desconocida: {fam}")


def walk_forward(X: pd.DataFrame, phase: str, spec: dict, features: list[str], cfg: dict | None = None,
                 n_jobs: int = -1, name: str | None = None, allow_holdout: bool = False) -> pd.DataFrame:
    """Predicciones de `spec` para cada semana objetivo de `phase` (población B), reentrenando en cada origen t-1.
    `allow_holdout=True` solo en 06_final_holdout_evaluation.ipynb (abre la fase holdout y las semanas > 39)."""
    folds = make_folds(phase, cfg, allow_holdout=allow_holdout)   # sin permiso, la fase holdout lanza PermissionError
    if not allow_holdout:
        assert_no_holdout(X["week_idx"])
    ctx, out = [c for c in CONTEXT if c in X], []
    for f in folds.itertuples():
        tr, te = X[X["week_idx"] <= f.origin], X[X["week_idx"] == f.target_week]
        if tr["week_idx"].max() >= f.target_week:
            raise AssertionError("Fuga: filas de entrenamiento con semana >= objetivo")
        Xtr, Xte = prepare(tr, te, features, spec["family"])
        m = build_model(spec, features, n_jobs).fit(Xtr, tr["target"].to_numpy())
        out.append(te[KEYS + ["week_idx", "target"] + ctx].assign(pred=np.clip(m.predict(Xte), 0, None), origin=f.origin))
    res = pd.concat(out, ignore_index=True)
    res.insert(0, "phase", phase); res.insert(1, "model", name or spec_name(spec))
    return res


def fit_final(X: pd.DataFrame, spec: dict, features: list[str], last_week: int, n_jobs: int = -1):
    """Ajusta el modelo con las filas de semanas <= last_week (para importancias o producción). Devuelve (modelo, X_train)."""
    assert_no_holdout([last_week]); tr = X[X["week_idx"] <= last_week]
    Xtr, _ = prepare(tr, tr.head(0), features, spec["family"])
    return build_model(spec, features, n_jobs).fit(Xtr, tr["target"].to_numpy()), Xtr


def save_model(path, model, Xtr: pd.DataFrame, spec: dict, features: list[str], meta: dict | None = None) -> None:
    """Guarda modelo + contrato de entrada (variables, categorías vistas en entrenamiento, familia) con joblib."""
    import joblib
    cats = {c: list(Xtr[c].cat.categories) for c in Xtr.columns if isinstance(Xtr[c].dtype, pd.CategoricalDtype)}
    if spec["family"] == "rf":
        cats = {c: sorted(Xtr[c].dropna().unique().tolist()) for c in CAT_COLS if c in features}   # códigos ordinales
    joblib.dump({"model": model, "spec": spec, "features": features, "categories": cats, "meta": meta or {}}, path, compress=3)


def predict_saved(bundle: dict, rows: pd.DataFrame) -> np.ndarray:
    """Predice con un modelo guardado por `save_model`. `rows` debe contener las variables (construidas con info <= t-1)."""
    X = rows[bundle["features"]].copy(); fam = bundle["spec"]["family"]
    if fam == "xgb":
        for c, cats in bundle["categories"].items():
            X[c] = X[c].where(X[c].isin(cats)).astype(pd.CategoricalDtype(cats))
    elif fam == "rf":   # mismos códigos ordinales que en el entrenamiento; categoría no vista -> NaN
        for c, cats in bundle["categories"].items():
            X[c] = X[c].map({v: i for i, v in enumerate(cats)}).astype(float)
    return np.clip(bundle["model"].predict(X), 0, None)

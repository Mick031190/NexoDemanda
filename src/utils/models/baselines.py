"""Baselines de referencia (fase 03): Naive, media móvil 4 y 8 semanas y media histórica.

Las predicciones NO se recalculan: son columnas de `features_train.csv` que la fase 02 construyó solo con columnas < t
de la matriz serie × semana (información hasta t-1). Semanas no observadas = NaN (no cuentan como cero en las medias).
`recompute_from_matrix` es una implementación independiente que solo sirve para verificar que no hay fuga temporal.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from ..data.loaders import KEYS
from ..evaluation.backtesting import make_folds, assert_no_holdout

# baseline -> (columna de FE, ventana en semanas de calendario; None = toda la historia hasta t-1)
BASELINES = {"naive": "lag_1", "ma_4": "roll_mean_4", "ma_8": "roll_mean_8", "hist_mean": "hist_mean"}
WINDOWS = {"naive": 1, "ma_4": 4, "ma_8": 8, "hist_mean": None}
CONTEXT = ["target_observed", "n_obs_4", "n_obs_8", "weeks_observed", "is_mature"]


def select_population(X: pd.DataFrame, population: str = "B") -> pd.DataFrame:
    """B (principal): todas las filas (fila en t-1). A (sensibilidad): solo semanas objetivo observadas en el panel."""
    if population == "B":
        return X
    if population == "A":
        return X[X["target_observed"] == 1]
    raise ValueError(f"Población desconocida: {population}")


def predict_baselines(X: pd.DataFrame, phase: str, cfg: dict | None = None, population: str = "B",
                      allow_holdout: bool = False) -> pd.DataFrame:
    """Predicciones en formato largo (una fila por serie × semana objetivo × baseline) para las semanas de `phase`.
    La fase holdout está bloqueada por `make_folds`; cualquier semana > 39 en la tabla de entrada lanza PermissionError
    salvo con `allow_holdout=True` (solo en 06_final_holdout_evaluation.ipynb)."""
    folds = make_folds(phase, cfg, allow_holdout=allow_holdout)
    if not allow_holdout:
        assert_no_holdout(X["week_idx"])
    sub = select_population(X[X["week_idx"].isin(folds["target_week"])], population)
    ctx = [c for c in CONTEXT if c in sub]
    long = sub.melt(id_vars=KEYS + ["week_idx", "target"] + ctx, value_vars=list(BASELINES.values()),
                    var_name="feature", value_name="pred")
    long["baseline"] = long["feature"].map({v: k for k, v in BASELINES.items()})
    long.insert(0, "phase", phase); long.insert(1, "population", population)
    long["origin"] = long["week_idx"] - 1
    return long.reset_index(drop=True)


def recompute_from_matrix(U: np.ndarray, t: int) -> dict:
    """Recálculo independiente de los 4 baselines para la semana objetivo t usando SOLO U[:, :t] (fila a fila).
    Media de las semanas observadas en la ventana; NaN si la ventana no tiene ninguna observación."""
    H = np.asarray(U, float)[:, :t]
    out = {}
    for name, w in WINDOWS.items():
        W = H if w is None else H[:, max(0, t - w):]
        out[name] = np.array([r[~np.isnan(r)].mean() if (~np.isnan(r)).any() else np.nan for r in W])
    return out


def maturity_segment(df: pd.DataFrame, mature_min: int = 8) -> pd.Series:
    """Segmento de madurez con información hasta t-1: historia corta, madura con huecos en t-8..t-1, o madura completa."""
    seg = np.where(df["weeks_observed"] < mature_min, f"corta (<{mature_min} sem. obs.)",
                   np.where(df["n_obs_8"] < 8, "madura con huecos (n_obs_8<8)", "madura completa"))
    return pd.Series(seg, index=df.index, name="segmento")

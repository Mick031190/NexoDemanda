"""Evaluación de predicciones por grupos reutilizando `metrics.py`, con cobertura de MASE y nº de observaciones."""
from __future__ import annotations
import numpy as np
import pandas as pd
from ..data.loaders import KEYS
from .backtesting import assert_no_holdout
from .metrics import mae, rmse, wape, bias_pct, mase, mase_scale


def units_matrix(panel: pd.DataFrame, sidx: pd.MultiIndex, n_weeks: int, col: str = "units_sold",
                 allow_holdout: bool = False) -> np.ndarray:
    """Matriz serie × semana de unidades; NaN = semana no observada (nunca 0). Rechaza semanas del holdout salvo
    `allow_holdout=True` (solo en 06_final_holdout_evaluation.ipynb)."""
    if not allow_holdout:
        assert_no_holdout(panel["week_idx"])
    pos = sidx.get_indexer(pd.MultiIndex.from_frame(panel[KEYS]))
    keep = pos >= 0                                  # series del panel sin fila evaluable se ignoran
    U = np.full((len(sidx), n_weeks), np.nan)
    U[pos[keep], panel["week_idx"].to_numpy()[keep]] = panel[col].to_numpy(float)[keep]
    return U


def attach_mase_scale(preds: pd.DataFrame, U: np.ndarray, sidx: pd.MultiIndex, min_pairs: int = 4) -> pd.DataFrame:
    """Añade la escala MASE de cada serie calculada en el origen t-1 de su fold (solo semanas <= t-1)."""
    out = preds.copy(); out["mase_scale"] = np.nan; out["mase_reason"] = ""
    for t, g in preds.groupby("week_idx"):
        ii = sidx.get_indexer(pd.MultiIndex.from_frame(g[KEYS]))
        if (ii < 0).any():
            raise ValueError(f"Series sin fila en la matriz de unidades (semana {t})")
        sc = mase_scale(U, int(t) - 1, min_pairs)
        out.loc[g.index, "mase_scale"] = sc["scale"].to_numpy()[ii]
        out.loc[g.index, "mase_reason"] = sc["reason"].to_numpy()[ii]
    return out


def _metrics(g: pd.DataFrame) -> dict:
    ok = g["pred"].notna(); y, p, s = g.loc[ok, "target"], g.loc[ok, "pred"], g.loc[ok, "mase_scale"]
    has_y = len(y) > 0 and y.sum() != 0
    return {"n_obs": len(g), "n_pred": int(ok.sum()), "units": float(y.sum()),
            "MAE": mae(y, p) if len(y) else np.nan, "RMSE": rmse(y, p) if len(y) else np.nan,
            "WAPE": wape(y, p) if has_y else np.nan, "MASE": mase(y, p, s) if len(y) else np.nan,
            "bias_pct": bias_pct(y, p) if has_y else np.nan,
            "mase_n": int(s.notna().sum()), "mase_coverage_pct": 100 * s.notna().mean() if len(s) else np.nan,
            "mase_undef_insufficient_pairs": int((g.loc[ok, "mase_reason"] == "insufficient_pairs").sum()),
            "mase_undef_zero_scale": int((g.loc[ok, "mase_reason"] == "zero_scale").sum())}


def score(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Métricas agregadas (MAE, RMSE, WAPE, MASE, sesgo %) por grupo. Predicciones NaN se excluyen y se cuentan."""
    rows = [{**dict(zip(by, k if isinstance(k, tuple) else (k,))), **_metrics(g)} for k, g in df.groupby(by, sort=True)]
    return pd.DataFrame(rows)

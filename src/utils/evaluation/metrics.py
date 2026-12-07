"""Métricas de pronóstico. MASE solo con escala válida; sin denominador alternativo."""
from __future__ import annotations
import numpy as np
import pandas as pd


def mae(y, p): y, p = np.asarray(y, float), np.asarray(p, float); return float(np.mean(np.abs(y - p)))
def rmse(y, p): y, p = np.asarray(y, float), np.asarray(p, float); return float(np.sqrt(np.mean((y - p) ** 2)))
def wape(y, p): y, p = np.asarray(y, float), np.asarray(p, float); return float(np.abs(y - p).sum() / np.abs(y).sum())
def bias_pct(y, p): y, p = np.asarray(y, float), np.asarray(p, float); return float((p - y).sum() / y.sum() * 100)


def mase_scale(units: np.ndarray, origin: int, min_pairs: int = 4) -> pd.DataFrame:
    """Escala MASE por serie con información hasta `origin` (incluido): MAE del naive de 1 semana entre semanas
    CONSECUTIVAS ambas observadas. Válida si hay >= min_pairs pares y escala > 0; si no, NaN (MASE no definido)."""
    X = units[:, : origin + 1]
    d = np.abs(np.diff(X, axis=1)); ok = ~np.isnan(d)
    n = ok.sum(1); sc = np.where(n > 0, np.nansum(np.where(ok, d, 0), 1) / np.maximum(n, 1), np.nan)
    valid = (n >= min_pairs) & (sc > 0)
    reason = np.where(n < min_pairs, "insufficient_pairs", np.where(~(sc > 0), "zero_scale", "ok"))
    return pd.DataFrame({"n_pairs": n, "scale": np.where(valid, sc, np.nan), "valid": valid, "reason": reason})


def mase(y, p, scale) -> float:
    """MASE agregado = media de |e|/escala sobre las filas con escala válida (NaN se excluyen y deben reportarse)."""
    y, p, s = (np.asarray(a, float) for a in (y, p, scale)); m = ~np.isnan(s)
    return float(np.mean(np.abs(y[m] - p[m]) / s[m])) if m.any() else float("nan")

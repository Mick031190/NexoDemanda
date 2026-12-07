"""Validaciones de entrada: contrato con el EDA y consistencia entre fuentes (sin modificar datos)."""
from __future__ import annotations
import pandas as pd
from .loaders import KEYS


def validate_inputs(panel: pd.DataFrame, stock: pd.DataFrame, sales: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Devuelve una tabla de comprobaciones (check, esperado, observado, ok). Lanza error si alguna falla."""
    ex, n_weeks = cfg["expected_shapes"], cfg["period"]["n_weeks"]
    s_panel, s_stock = set(map(tuple, panel[KEYS].drop_duplicates().values)), set(map(tuple, stock[KEYS].drop_duplicates().values))
    rows = [
        ("filas panel base", ex["panel_base"][0], len(panel)),
        ("filas stock EOW", ex["stock_eow"][0], len(stock)),
        ("filas ventas limpias", ex["sales_clean"][0], len(sales)),
        ("series en panel", ex["n_series"], len(s_panel)),
        ("claves panel duplicadas", 0, int(panel.duplicated(KEYS + ["week_idx"]).sum())),
        ("claves stock duplicadas", 0, int(stock.duplicated(KEYS + ["week_idx"]).sum())),
        ("unidades brutas panel", ex["gross_units_total"], float(panel["units_sold"].sum())),
        ("unidades brutas ventas", ex["gross_units_total"], float(sales["Gross Units Sold"].sum())),
        ("week_idx fuera de 0..n-1", 0, int((~panel["week_idx"].between(0, n_weeks - 1)).sum())),
        ("units_sold negativas", 0, int((panel["units_sold"] < 0).sum())),
        ("series de stock ausentes en panel", 0, len(s_stock - s_panel)),
        ("ventas posteriores al corte", 0, int((sales["week_idx"] > n_weeks - 1).sum())),
    ]
    out = pd.DataFrame(rows, columns=["check", "esperado", "observado"])
    out["ok"] = out["esperado"] == out["observado"]
    if not out["ok"].all():
        raise ValueError("Validación de entrada fallida:\n" + out[~out["ok"]].to_string())
    return out

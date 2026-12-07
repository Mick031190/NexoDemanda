"""Validaciones de la tabla de variables: fuga de información, política de NaN y consistencia con el panel."""
from __future__ import annotations
import copy
import numpy as np
import pandas as pd
from .build_features import compute_week_features, feature_specs

FORBIDDEN = ["sales_amount_gross", "cogs_gross", "sales_rows", "gross_sales_rows", "return_rows", "transaction_count",
             "returned_units", "units_sold", "active_by_sales", "active_by_stock", "known_zero", "inventory_match",
             "week_end_demand", "week_end_stock", "week_end", "eligible_prev_known", "week_idx"]


def check_no_future_dependence(M: dict, cfg: dict, weeks, seed: int = 0) -> pd.DataFrame:
    """Prueba de perturbación: se reemplazan TODAS las columnas >= t por ruido; las variables de t no pueden cambiar."""
    rng = np.random.default_rng(seed); rows = []
    for t in weeks:
        base = compute_week_features(int(t), M, cfg)
        M2 = copy.copy(M)
        for k, v in M.items():
            if isinstance(v, np.ndarray) and v.ndim == 2 and v.shape[1] == M["n_weeks"]:
                v2 = v.copy(); v2[:, t:] = rng.uniform(0, 1e4, v2[:, t:].shape); M2[k] = v2
        pert = compute_week_features(int(t), M2, cfg)
        changed = [k for k in base if not np.allclose(base[k], pert[k], equal_nan=True)]
        rows.append({"target_week": int(t), "variables": len(base), "variables_que_cambian": len(changed), "detalle": ",".join(changed)})
    out = pd.DataFrame(rows)
    if out["variables_que_cambian"].sum() > 0:
        raise AssertionError("Fuga: variables dependen de semanas >= t\n" + out[out.variables_que_cambian > 0].to_string())
    return out


def validate_feature_table(X: pd.DataFrame, M: dict, cfg: dict) -> pd.DataFrame:
    """Comprobaciones estructurales de la tabla final. Lanza error si falla alguna."""
    specs = feature_specs(cfg); feats = list(specs)
    sidx = M["sidx"]; pos = sidx.get_indexer(pd.MultiIndex.from_frame(X[["Store", "Product Category"]]))
    t = X["week_idx"].to_numpy(); U = M["units"]
    lag1_panel = U[pos, t - 1]
    chk = [
        ("clave (serie, semana) única", 0, int(X.duplicated(["Store", "Product Category", "week_idx"]).sum())),
        ("columnas de variables = catálogo", 0, len(set(feats) ^ (set(X.columns) & set(feats)))),
        ("columnas prohibidas presentes", 0, len(set(FORBIDDEN) & set(feats))),
        ("semanas objetivo fuera de 1..39", 0, int((~X.week_idx.between(1, cfg["period"]["n_weeks"] - 1)).sum())),
        ("objetivo negativo o NaN", 0, int((X["target"].isna() | (X["target"] < 0)).sum())),
        ("infinitos en variables", 0, int(np.isinf(X[[c for c in feats if X[c].dtype.kind == "f"]].to_numpy()).sum())),
        ("universo sin fila en t-1 (lag_1 NaN)", 0, int(np.isnan(lag1_panel).sum())),
        ("lag_1 distinto del panel en t-1", 0, int((~np.isclose(X["lag_1"], lag1_panel, equal_nan=True)).sum())),
        ("lag_2 distinto del panel en t-2 (por calendario)", 0,
         int((~np.isclose(X["lag_2"], np.where(t - 2 >= 0, U[pos, np.maximum(t - 2, 0)], np.nan), equal_nan=True)).sum())),
        ("lag_k NaN sin semana no observada (ceros inventados)", 0,
         int(sum(((X[f"lag_{k}"].fillna(-1) == 0) & np.isnan(np.where(t - k >= 0, U[pos, np.maximum(t - k, 0)], np.nan))).sum() for k in cfg["lags"]))),
        ("stock imputado (stock_pos NaN != stock_missing)", 0, int((X["stock_pos_l1"].isna() != X["stock_missing_l1"].astype(bool)).sum())),
        ("target_observed=1 con target_basis distinto", 0, int(((X.target_observed == 1) != (X.target_basis == "observed_in_panel")).sum())),
        ("target ausente != 0", 0, int((X.loc[X.target_observed == 0, "target"] != 0).sum())),
    ]
    out = pd.DataFrame(chk, columns=["check", "esperado", "observado"]); out["ok"] = out.esperado == out.observado
    if not out.ok.all():
        raise AssertionError("Validación de la tabla de variables fallida:\n" + out[~out.ok].to_string())
    return out

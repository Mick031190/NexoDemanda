"""Población evaluable: todas las series con fila en t-1 (Opción B, principal). La Opción A es la sensibilidad."""
from __future__ import annotations
import numpy as np
import pandas as pd
from ..data.loaders import KEYS


def build_universe(panel: pd.DataFrame, n_weeks: int) -> pd.DataFrame:
    """Una fila por (serie, t) con t = 1..n_weeks-1 y fila del panel en t-1. Define elegibilidad con información de t-1.
    `target_observed` indica si el panel tiene fila en t (población A); no se usa como variable predictora."""
    prev = panel[KEYS + ["week_idx"]].copy()
    prev["t"] = prev["week_idx"] + 1
    uni = prev[prev["t"] <= n_weeks - 1].drop(columns="week_idx").rename(columns={"t": "week_idx"})
    obs = panel[KEYS + ["week_idx", "units_sold"]].rename(columns={"units_sold": "units_panel"})
    uni = uni.merge(obs, on=KEYS + ["week_idx"], how="left")
    uni["target_observed"] = uni["units_panel"].notna().astype("int8")
    return uni.sort_values(KEYS + ["week_idx"]).reset_index(drop=True)


def verify_absent_targets(uni: pd.DataFrame, sales: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Para filas ausentes en t comprueba contra las transacciones. Solo se asigna 0 si NO existen ventas brutas.
    Devuelve (universo con `target` y `target_basis`, tabla de verificación). Lanza error si hay ventas brutas > 0."""
    tx = sales.groupby(KEYS + ["week_idx"]).agg(n_tx=("Qty Sold", "size"), gross=("Gross Units Sold", "sum"),
                                                 returns=("Returned Units", "sum")).reset_index()
    u = uni.merge(tx, on=KEYS + ["week_idx"], how="left")
    ab = u["target_observed"] == 0
    if (u.loc[ab, "gross"].fillna(0) > 0).any():
        raise ValueError("Filas ausentes en el panel con ventas brutas > 0: el panel y las ventas son inconsistentes.")
    u["target_basis"] = np.where(~ab, "observed_in_panel",
                         np.where(u["n_tx"].isna(), "verified_no_transactions", "verified_returns_only_zero_gross"))
    u["target"] = np.where(ab, 0.0, u["units_panel"])
    check = (u[ab].groupby("target_basis").size().rename("filas").to_frame()
             .assign(unidades_brutas=u[ab].groupby("target_basis")["gross"].sum().fillna(0)))
    check.loc["TOTAL ausentes"] = [int(ab.sum()), float(u.loc[ab, "gross"].fillna(0).sum())]
    return u.drop(columns=["n_tx", "gross", "returns", "units_panel"]), check

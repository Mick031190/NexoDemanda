"""Ingeniería de variables para el pronóstico semanal tienda × categoría.

Regla única: las variables del objetivo en la semana t solo usan columnas < t de las matrices (serie × semana).
Una semana no observada es NaN (nunca 0). Cada variable pertenece a un grupo para poder hacer ablaciones.
"""
from __future__ import annotations
import warnings
import numpy as np
import pandas as pd
from ..data.loaders import KEYS

# ---------------------------------------------------------------- catálogo (nombre -> grupo, definición)
def feature_specs(cfg: dict) -> dict:
    L, W = cfg["lags"], cfg["windows"]
    s = {"Store": ("identifiers", "Tienda (categórica)"), "Product Category": ("identifiers", "Categoría (categórica)"),
         "Product Division": ("identifiers", "División de la categoría (categórica)")}
    for k in L: s[f"lag_{k}"] = ("lags", f"Unidades en t-{k}; NaN si esa semana no se observó")
    for w in W:
        for st, d in [("mean", "media"), ("median", "mediana"), ("std", "desv. típica (≥2 obs.)"), ("min", "mínimo"), ("max", "máximo")]:
            s[f"roll_{st}_{w}"] = ("rolling", f"{d} de las semanas observadas en t-{w}..t-1")
        s[f"n_obs_{w}"] = ("rolling", f"Semanas observadas en t-{w}..t-1")
    s["mean_ratio_4_8"] = ("rolling", "roll_mean_4 / roll_mean_8 (momentum); NaN si la media 8 es 0")
    for w in W: s[f"freq_pos_{w}"] = ("intermittency", f"Proporción de semanas observadas con ventas>0 en t-{w}..t-1")
    s["freq_pos_hist"] = ("intermittency", "Proporción histórica de semanas con ventas>0 hasta t-1")
    s["weeks_since_last_sale"] = ("intermittency", "t - última semana con ventas>0; NaN si nunca vendió")
    s["never_sold_yet"] = ("intermittency", "1 si no hay ventas>0 observadas hasta t-1")
    s["zero_streak"] = ("intermittency", "Semanas observadas consecutivas con 0 unidades terminando en t-1")
    s["hist_mean"] = ("maturity", "Media histórica de semanas observadas hasta t-1")
    s["weeks_observed"] = ("maturity", "Semanas observadas hasta t-1")
    s["series_age"] = ("maturity", "t - primera semana observada")
    s["gap_count_8"] = ("maturity", "Semanas no observadas en t-8..t-1 posteriores al inicio de la serie")
    s["is_mature"] = ("maturity", "1 si weeks_observed >= mature_min_prior_weeks")
    for n, d in [("stock_pos_l1", "Stock positivo al cierre de t-1"), ("log_stock_pos_l1", "log1p del anterior"),
                 ("stock_sku_pos_l1", "SKU con stock positivo en t-1"), ("stock_sku_total_l1", "SKU con intervalo activo en t-1"),
                 ("share_sku_pos_l1", "SKU positivos / SKU activos en t-1"), ("share_sku_zero_l1", "SKU con stock cero / activos en t-1"),
                 ("stock_available_l1", "1 si stock positivo>0, 0 si =0, NaN si falta snapshot"),
                 ("negative_stock_flag_l1", "1 si algún SKU con stock negativo en t-1"),
                 ("stock_cover_l1", "stock_pos_l1 / roll_mean_4 (NaN si media 4 = 0)"),
                 ("stock_delta_l1", "stock_pos(t-1) - stock_pos(t-2)"), ("sku_delta_l1", "SKU activos(t-1) - SKU activos(t-2)"),
                 ("stock_avail_share_4", "Proporción de snapshots con stock>0 en t-4..t-1 (sobre los disponibles)"),
                 ("stock_missing_l1", "1 si no existe snapshot en t-1 (stock NO imputado)")]:
        s[n] = ("stock", d)
    s["returned_l1"] = ("returns", "Unidades devueltas en t-1 (NaN si semana no observada)")
    s["return_rate_4"] = ("returns", "Devueltas / vendidas en t-4..t-1 (NaN si vendidas=0)")
    for sc in ["store", "cat", "global"]:
        s[f"ctx_{sc}_l1"] = ("context", f"Unidades totales ({sc}) en t-1")
        s[f"ctx_{sc}_mean4"] = ("context", f"Media de unidades totales ({sc}) en t-4..t-1")
    s["promo_share_l1"] = ("promo", "Fracción de unidades en Promo en t-1 (NaN si no hubo ventas)")
    s["promo_share_4"] = ("promo", "Fracción de unidades en Promo en t-4..t-1")
    s["markdown_share_l1"] = ("promo", "Fracción de unidades en Markdown 1/2 y Clearance en t-1")
    s["markdown_share_4"] = ("promo", "Idem en t-4..t-1")
    s["price_l1"] = ("price", "Precio medio por unidad bruta en t-1 (importe/unidades)")
    s["price_mean_4"] = ("price", "Precio medio ponderado en t-4..t-1")
    s["price_ratio_l1_prev4"] = ("price", "price_l1 / precio medio ponderado en t-5..t-2")
    s["margin_l1"] = ("price", "1 - cogs/importe en t-1")
    s["cal_month"] = ("calendar_g3", "Mes de la semana objetivo t (jueves de la semana)")
    s["cal_weekofyear"] = ("calendar_g3", "Semana ISO de la semana objetivo t")
    return {k: {"group": g, "description": d} for k, (g, d) in s.items()}


# ---------------------------------------------------------------- matrices serie × semana
def _wide(df, value_col, sidx, n_weeks):
    pos = sidx.get_indexer(pd.MultiIndex.from_frame(df[KEYS]))
    if (pos < 0).any():
        raise ValueError(f"Series fuera del índice al construir {value_col}")
    out = np.full((len(sidx), n_weeks), np.nan)
    out[pos, df["week_idx"].to_numpy()] = df[value_col].to_numpy(dtype=float)
    return out


def make_matrices(panel, stock, units_by_type, cfg, division_map=None) -> dict:
    """Matrices (serie × semana). NaN = no observado. `panel` y `stock` deben contener solo semanas de entrenamiento."""
    n = cfg["period"]["n_weeks"]
    sidx = pd.MultiIndex.from_frame(panel[KEYS].drop_duplicates().sort_values(KEYS).reset_index(drop=True))
    M = {"sidx": sidx, "n_weeks": n, "start": pd.Timestamp(cfg["period"]["start_monday"])}
    for k, c in [("units", "units_sold"), ("returned", "returned_units"), ("amount", "sales_amount_gross"), ("cogs", "cogs_gross")]:
        M[k] = _wide(panel, c, sidx, n)
    for k, c in [("stock_pos", "stock_qty_positive_eow"), ("sku_total", "stock_sku_count_eow"), ("sku_pos", "stock_sku_positive_count_eow"),
                 ("sku_neg", "stock_sku_negative_count_eow"), ("sku_zero", "stock_sku_zero_count_eow")]:
        M[k] = _wide(stock, c, sidx, n)
    # unidades por tipo de venta: solo donde la serie-semana está observada en el panel (0 si no hubo ese tipo)
    ut = units_by_type.copy()
    for c in ["Promo", "Markdown Tier 1", "Markdown Tier 2", "Clearance"]:
        if c not in ut: ut[c] = 0.0
    ut["markdown"] = ut["Markdown Tier 1"] + ut["Markdown Tier 2"] + ut["Clearance"]
    M["promo_u"] = _wide(ut, "Promo", sidx, n); M["markdown_u"] = _wide(ut, "markdown", sidx, n)
    obs = ~np.isnan(M["units"])
    for k in ["promo_u", "markdown_u"]:
        if (~np.isnan(M[k]) & ~obs).any():
            raise ValueError(f"{k}: ventas por tipo en series-semana no observadas en el panel")
        M[k] = np.where(obs, np.nan_to_num(M[k]), np.nan)
    st = sidx.get_level_values(0); ct = sidx.get_level_values(1)
    M["store_code"] = pd.factorize(st)[0]; M["cat_code"] = pd.factorize(ct)[0]
    M["division"] = np.array([division_map.get(c, "NA") for c in ct]) if division_map else np.array(["NA"] * len(ct))
    return M


# ---------------------------------------------------------------- cálculo para una semana objetivo t (solo columnas < t)
def _nan_stat(fn, X):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return fn(X, axis=1)


def _wsum(X):  # suma ignorando NaN pero devolviendo NaN si no hay ninguna observación
    n = (~np.isnan(X)).sum(1)
    return np.where(n > 0, np.nansum(X, axis=1), np.nan)


def compute_week_features(t: int, M: dict, cfg: dict) -> dict:
    """Devuelve {variable: vector por serie} para la semana objetivo t. NO accede a columnas >= t."""
    U = M["units"][:, :t]; ns = U.shape[0]; F = {}
    obs = ~np.isnan(U); cols = np.arange(t)
    for k in cfg["lags"]: F[f"lag_{k}"] = M["units"][:, t - k] if t - k >= 0 else np.full(ns, np.nan)
    for w in cfg["windows"]:
        X = U[:, max(0, t - w):t]; n = (~np.isnan(X)).sum(1); F[f"n_obs_{w}"] = n.astype(float)
        F[f"roll_mean_{w}"] = _nan_stat(np.nanmean, X); F[f"roll_median_{w}"] = _nan_stat(np.nanmedian, X)
        F[f"roll_min_{w}"] = _nan_stat(np.nanmin, X); F[f"roll_max_{w}"] = _nan_stat(np.nanmax, X)
        F[f"roll_std_{w}"] = np.where(n >= 2, _nan_stat(lambda a, axis: np.nanstd(a, axis=axis, ddof=1), X), np.nan)
        pos = np.nansum(np.where(np.isnan(X), 0, X > 0), axis=1)
        F[f"freq_pos_{w}"] = np.where(n > 0, pos / np.maximum(n, 1), np.nan)
    m4, m8 = F["roll_mean_4"], F["roll_mean_8"]
    F["mean_ratio_4_8"] = np.where(m8 > 0, m4 / np.where(m8 > 0, m8, 1), np.nan)
    n_all = obs.sum(1); pos_all = np.where(obs, U > 0, False).sum(1)
    F["freq_pos_hist"] = np.where(n_all > 0, pos_all / np.maximum(n_all, 1), np.nan)
    last = np.where(np.where(obs, U > 0, False), cols, -1).max(1)
    F["weeks_since_last_sale"] = np.where(last >= 0, t - last, np.nan); F["never_sold_yet"] = (last < 0).astype(float)
    alive = np.ones(ns, bool); streak = np.zeros(ns)
    for k in range(1, t + 1):
        alive &= (U[:, t - k] == 0); streak += alive
    F["zero_streak"] = streak
    F["hist_mean"] = _nan_stat(np.nanmean, U); F["weeks_observed"] = n_all.astype(float)
    first = np.where(obs.any(1), obs.argmax(1), t); F["series_age"] = np.where(obs.any(1), t - first, np.nan)
    X8 = U[:, max(0, t - 8):t]; c8 = np.arange(max(0, t - 8), t)
    F["gap_count_8"] = (np.isnan(X8) & (c8[None, :] >= first[:, None])).sum(1).astype(float)
    F["is_mature"] = (n_all >= cfg["mature_min_prior_weeks"]).astype(float)
    # --- stock (snapshots t-1 y t-2; NaN = sin snapshot, no se imputa)
    g = lambda k, j: M[k][:, t - j] if t - j >= 0 else np.full(ns, np.nan)
    sp, st_tot, sku_pos, sku_neg, sku_zero = g("stock_pos", 1), g("sku_total", 1), g("sku_pos", 1), g("sku_neg", 1), g("sku_zero", 1)
    miss = np.isnan(sp)
    F["stock_pos_l1"] = sp; F["log_stock_pos_l1"] = np.log1p(sp)
    F["stock_sku_pos_l1"] = sku_pos; F["stock_sku_total_l1"] = st_tot
    F["share_sku_pos_l1"] = np.where(st_tot > 0, sku_pos / np.where(st_tot > 0, st_tot, 1), np.nan)
    F["share_sku_zero_l1"] = np.where(st_tot > 0, sku_zero / np.where(st_tot > 0, st_tot, 1), np.nan)
    F["stock_available_l1"] = np.where(miss, np.nan, (sp > 0).astype(float))
    F["negative_stock_flag_l1"] = np.where(miss, np.nan, (sku_neg > 0).astype(float))
    F["stock_cover_l1"] = np.where(m4 > 0, sp / np.where(m4 > 0, m4, 1), np.nan)
    F["stock_delta_l1"] = sp - g("stock_pos", 2); F["sku_delta_l1"] = st_tot - g("sku_total", 2)
    S4 = M["stock_pos"][:, max(0, t - 4):t]; n4 = (~np.isnan(S4)).sum(1)
    F["stock_avail_share_4"] = np.where(n4 > 0, np.where(np.isnan(S4), 0, S4 > 0).sum(1) / np.maximum(n4, 1), np.nan)
    F["stock_missing_l1"] = miss.astype(float)
    # --- devoluciones
    R = M["returned"][:, :t]
    F["returned_l1"] = M["returned"][:, t - 1]
    X4U, X4R = U[:, max(0, t - 4):t], R[:, max(0, t - 4):t]; su = _wsum(X4U)
    F["return_rate_4"] = np.where(su > 0, _wsum(X4R) / np.where(su > 0, su, 1), np.nan)
    # --- contexto agregado (solo semanas < t)
    Uz = np.nan_to_num(U); tots = {}
    for nm, code in [("store", M["store_code"]), ("cat", M["cat_code"])]:
        T = np.zeros((code.max() + 1, t)); np.add.at(T, code, Uz); tots[nm] = T[code]
    tots["global"] = np.tile(Uz.sum(0), (ns, 1))
    for nm, T in tots.items():
        F[f"ctx_{nm}_l1"] = T[:, t - 1]; F[f"ctx_{nm}_mean4"] = T[:, max(0, t - 4):t].mean(1)
    # --- promociones y precios (rezagados)
    for key, nm in [("promo_u", "promo"), ("markdown_u", "markdown")]:
        P = M[key][:, :t]; u1 = U[:, t - 1]
        F[f"{nm}_share_l1"] = np.where(u1 > 0, P[:, t - 1] / np.where(u1 > 0, u1, 1), np.nan)
        s4 = _wsum(P[:, max(0, t - 4):t])
        F[f"{nm}_share_4"] = np.where(su > 0, s4 / np.where(su > 0, su, 1), np.nan)
    A, C = M["amount"][:, :t], M["cogs"][:, :t]; u1, a1 = U[:, t - 1], A[:, t - 1]
    F["price_l1"] = np.where(u1 > 0, a1 / np.where(u1 > 0, u1, 1), np.nan)
    F["price_mean_4"] = np.where(su > 0, _wsum(A[:, max(0, t - 4):t]) / np.where(su > 0, su, 1), np.nan)
    if t >= 2:
        up, ap = _wsum(U[:, max(0, t - 5):t - 1]), _wsum(A[:, max(0, t - 5):t - 1])
        pp = np.where(up > 0, ap / np.where(up > 0, up, 1), np.nan)
    else:
        pp = np.full(ns, np.nan)
    F["price_ratio_l1_prev4"] = np.where(pp > 0, F["price_l1"] / np.where(pp > 0, pp, 1), np.nan)
    F["margin_l1"] = np.where(a1 > 0, 1 - C[:, t - 1] / np.where(a1 > 0, a1, 1), np.nan)
    # --- calendario G3 (conocido de antemano; no entra en G0)
    wk = M["start"] + pd.Timedelta(weeks=t)
    F["cal_month"] = np.full(ns, float((wk + pd.Timedelta(days=3)).month)); F["cal_weekofyear"] = np.full(ns, float(wk.isocalendar()[1]))
    return F


def build_feature_table(universe: pd.DataFrame, M: dict, cfg: dict) -> pd.DataFrame:
    """Tabla (serie, t) para la población `universe` con todas las variables y los metadatos de objetivo."""
    specs = feature_specs(cfg); sidx = M["sidx"]
    pos_all = sidx.get_indexer(pd.MultiIndex.from_frame(universe[KEYS]))
    parts = []
    for t, grp in universe.groupby("week_idx"):
        F = compute_week_features(int(t), M, cfg); ii = pos_all[grp.index.to_numpy()]
        d = {k: v[ii] for k, v in F.items()}
        d["Store"] = sidx.get_level_values(0)[ii]; d["Product Category"] = sidx.get_level_values(1)[ii]
        d["Product Division"] = M["division"][ii]
        parts.append(pd.DataFrame(d, index=grp.index))
    X = pd.concat(parts).loc[universe.index]
    meta = ["Store", "Product Category", "week_idx", "target", "target_observed", "target_basis"]
    out = pd.concat([universe[[c for c in meta if c in universe]].reset_index(drop=True),
                     X[[c for c in specs if c not in meta]].reset_index(drop=True)], axis=1)
    out.insert(3, "week_start", M["start"] + pd.to_timedelta(out["week_idx"] * 7, unit="D"))
    return out

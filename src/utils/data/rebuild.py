"""Reconstrucción de la limpieza y de los paneles semanales a partir de los CSV originales (ventas e inventario).

Reproduce las reglas documentadas en `reports/eda/cleaning_report.md` y `data_dictionary.md` para un corte arbitrario:
- Desarrollo: corte 2026-03-08 (40 semanas). Debe reproducir exactamente los archivos de `src/data/interim` y `processed`.
- Holdout: corte 2026-04-19 (46 semanas). SOLO se usa en `06_final_holdout_evaluation.ipynb`.
Las filas posteriores al corte se descartan nada más leer los originales.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from .loaders import KEYS

PERIOD_START = pd.Timestamp("2025-06-02")
TRAIN_CUTOFF = pd.Timestamp("2026-03-08")
HOLDOUT_CUTOFF = pd.Timestamp("2026-04-19")
OPEN_END = "9999-12-31"


def _restricted_dir(root: Path) -> Path:
    return root / "src/data/restricted/full_period_data"


def clean_sales(root: Path, cutoff: pd.Timestamp, allow_restricted: bool = False) -> pd.DataFrame:
    """Ventas limpias entre PERIOD_START y `cutoff` (incluido)."""
    if cutoff > TRAIN_CUTOFF and not allow_restricted:
        raise PermissionError("Cortes posteriores a 2026-03-08 solo en 06_final_holdout_evaluation.ipynb (allow_restricted=True).")
    s = pd.read_csv(_restricted_dir(root) / "retail_sales_ml_apl.csv", low_memory=False)
    d = pd.to_datetime(s["Transaction Date"], format="mixed")
    s = s[(d >= PERIOD_START) & (d <= cutoff)].copy()
    s["Transaction Date"] = pd.to_datetime(s["Transaction Date"], format="mixed").dt.strftime("%Y-%m-%d")
    s = s.drop(columns=["Reason of Return", "Sales Channel"])
    ret = s["Is Return"] == 1
    s["Gross Units Sold"] = np.where(ret, 0.0, s["Qty Sold"]).astype(float)
    s["Returned Units"] = np.where(ret, s["Qty Sold"].abs(), 0.0).astype(float)
    s["Is Zero Quantity"] = (s["Qty Sold"] == 0).astype(int)
    return s.reset_index(drop=True)


def clean_inventory(root: Path, cutoff: pd.Timestamp, allow_restricted: bool = False) -> pd.DataFrame:
    """Intervalos que intersectan [PERIOD_START, cutoff]; los que se prolongan más allá del corte se truncan."""
    if cutoff > TRAIN_CUTOFF and not allow_restricted:
        raise PermissionError("Cortes posteriores a 2026-03-08 solo en 06_final_holdout_evaluation.ipynb (allow_restricted=True).")
    i = pd.read_csv(_restricted_dir(root) / "retail_inventory_ml_apl.csv", low_memory=False)
    i["Was Open Ended in Source"] = (i["End Date"].astype(str) == OPEN_END).astype(int)
    start = pd.to_datetime(i["Start Date"], format="mixed")
    end = pd.to_datetime(i["End Date"].astype(str).replace(OPEN_END, "2262-04-11"), format="mixed")
    keep = (start <= cutoff) & (end >= PERIOD_START)
    i, start, end = i[keep].copy(), start[keep], end[keep]
    i["Was Truncated at Training Cutoff"] = (end > cutoff).astype(int)
    i["Start Date"] = start.dt.strftime("%Y-%m-%d"); i["End Date"] = end.clip(upper=cutoff).dt.strftime("%Y-%m-%d")
    i = i.drop(columns=["Store Type", "Sales Channel"])
    i["Is Negative Stock"] = (i["Qty on hand"] < 0).astype(int); i["Is Zero Stock"] = (i["Qty on hand"] == 0).astype(int)
    i["Is Negative Unit Cost"] = (i["Stock Unit Cost Price"] < 0).astype(int)
    i["Is Zero Unit Selling Price"] = (i["Stock Unit Selling Price"] == 0).astype(int)
    return i.reset_index(drop=True)


def _weeks(cutoff: pd.Timestamp) -> pd.DatetimeIndex:
    return pd.date_range(PERIOD_START, cutoff - pd.Timedelta(days=6), freq="7D")


def weekly_panel(sales: pd.DataFrame, inv: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    """Panel tienda × categoría × semana: fila si hubo unidades brutas > 0 o stock positivo en algún momento de la semana."""
    s = sales.copy(); d = pd.to_datetime(s["Transaction Date"])
    s["week_start"] = d - pd.to_timedelta(d.dt.day_of_week, unit="D")
    gross = s["Is Return"] == 0
    s["amt_g"], s["cogs_g"] = np.where(gross, s["Sales Amount"], 0.0), np.where(gross, s["Cogs"], 0.0)
    agg = s.groupby(KEYS + ["week_start"]).agg(units_sold=("Gross Units Sold", "sum"), returned_units=("Returned Units", "sum"),
                                               sales_amount_gross=("amt_g", "sum"), cogs_gross=("cogs_g", "sum"),
                                               sales_rows=("Qty Sold", "size"), gross_sales_rows=("Is Return", lambda x: int((x == 0).sum())),
                                               return_rows=("Is Return", "sum"), transaction_count=("Number of Transactions", "sum")).reset_index()
    weeks = _weeks(cutoff)
    pos = inv[inv["Qty on hand"] > 0]; st, en = pd.to_datetime(pos["Start Date"]), pd.to_datetime(pos["End Date"])
    w0 = np.searchsorted(weeks.values, (st - pd.to_timedelta(st.dt.day_of_week, unit="D")).values)
    w1 = np.searchsorted(weeks.values, (en - pd.to_timedelta(en.dt.day_of_week, unit="D")).values)
    w1 = np.minimum(w1, len(weeks) - 1)
    k = pos[KEYS].to_numpy(); rows = [(k[j, 0], k[j, 1], w) for j in range(len(pos)) for w in range(w0[j], w1[j] + 1)]
    act = pd.DataFrame(rows, columns=KEYS + ["week_idx"]).drop_duplicates()
    act["week_start"] = weeks[act["week_idx"].to_numpy()]; act["active_by_stock"] = 1
    p = agg.merge(act.drop(columns="week_idx"), on=KEYS + ["week_start"], how="outer")
    p = p[p["week_start"].isin(weeks)]
    for c in ["units_sold", "returned_units", "sales_amount_gross", "cogs_gross", "sales_rows", "gross_sales_rows", "return_rows", "transaction_count", "active_by_stock"]:
        p[c] = p[c].fillna(0)
    p["active_by_sales"] = (p["units_sold"] > 0).astype(int); p["active_by_stock"] = p["active_by_stock"].astype(int)
    p = p[(p["active_by_sales"] == 1) | (p["active_by_stock"] == 1)].copy()
    p["known_zero"] = ((p["units_sold"] == 0) & (p["active_by_stock"] == 1)).astype(int)
    p["week_idx"] = ((p["week_start"] - PERIOD_START).dt.days // 7).astype(int)
    p["week_end"] = p["week_start"] + pd.Timedelta(days=6)
    prev = set(zip(p["Store"], p["Product Category"], p["week_idx"]))
    p["eligible_prev_known"] = [int((a, b, w - 1) in prev) for a, b, w in zip(p["Store"], p["Product Category"], p["week_idx"])]
    for c in ["sales_rows", "gross_sales_rows", "return_rows", "transaction_count"]:
        p[c] = p[c].astype(int)
    cols = KEYS + ["week_start", "units_sold", "returned_units", "sales_amount_gross", "cogs_gross", "sales_rows", "gross_sales_rows",
                   "return_rows", "transaction_count", "active_by_sales", "active_by_stock", "known_zero", "week_idx", "week_end", "eligible_prev_known"]
    return p[cols].sort_values(KEYS + ["week_idx"]).reset_index(drop=True)


def stock_eow(inv: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    """Snapshot de existencias al domingo de cada semana (intervalos activos ese día)."""
    st, en = pd.to_datetime(inv["Start Date"]), pd.to_datetime(inv["End Date"]); parts = []
    for ws in _weeks(cutoff):
        sun = ws + pd.Timedelta(days=6); a = inv[(st <= sun) & (en >= sun)]
        q = a["Qty on hand"]
        g = a.assign(qp=q.clip(lower=0), qn=q.clip(upper=0), sp=(q > 0).astype(int), sn=(q < 0).astype(int), sz=(q == 0).astype(int))
        g = g.groupby(KEYS).agg(stock_qty_eow=("Qty on hand", "sum"), stock_qty_positive_eow=("qp", "sum"), stock_qty_negative_eow=("qn", "sum"),
                                stock_sku_count_eow=("Product No", "size"), stock_sku_positive_count_eow=("sp", "sum"),
                                stock_sku_negative_count_eow=("sn", "sum"), stock_sku_zero_count_eow=("sz", "sum"),
                                stock_selling_value_eow=("Stocks Selling Amount", "sum"), stock_cost_value_eow=("Cost of Stocks", "sum")).reset_index()
        parts.append(g.assign(week_start=ws, week_end=sun))
    return pd.concat(parts, ignore_index=True).sort_values(KEYS + ["week_start"]).reset_index(drop=True)


def same_content(new: pd.DataFrame, path: Path, keys: list[str] | None = None) -> bool:
    """True si `new` tiene el mismo contenido que el CSV `path`, sin depender del orden de filas ni del formato
    (fechas normalizadas, números con tolerancia 1e-6, NaN == NaN)."""
    old = pd.read_csv(path, low_memory=False)
    if set(new.columns) != set(old.columns) or len(new) != len(old):
        return False
    new = new[old.columns].copy(); keys = keys or list(old.columns)
    for df in (new, old):
        for c in [c for c in df.columns if "date" in c.lower() or c.startswith("week_start") or c.startswith("week_end")]:
            df[c] = pd.to_datetime(df[c]).dt.strftime("%Y-%m-%d")
    a, b = new.sort_values(keys).reset_index(drop=True), old.sort_values(keys).reset_index(drop=True)
    for c in old.columns:
        if pd.api.types.is_numeric_dtype(b[c]) or pd.api.types.is_bool_dtype(b[c]):
            if not np.allclose(a[c].astype(float), b[c].astype(float), equal_nan=True, atol=1e-6):
                return False
        elif not (a[c].fillna("").astype(str) == b[c].fillna("").astype(str)).all():
            return False
    return True


def modeling_base(panel: pd.DataFrame, stock: pd.DataFrame) -> pd.DataFrame:
    """Panel de demanda (fuente principal) + snapshot de stock de la MISMA semana (left join, solo descriptivo)."""
    m = panel.rename(columns={"week_end": "week_end_demand"}).merge(stock.rename(columns={"week_end": "week_end_stock"}),
                                                                     on=KEYS + ["week_start"], how="left", indicator=True)
    m["inventory_match"] = m.pop("_merge") == "both"
    return m

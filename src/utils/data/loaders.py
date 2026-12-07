"""Carga de datos de entrenamiento de NexoDemanda. Rutas relativas a una raíz dinámica; nunca toca src/data/restricted/."""
from __future__ import annotations
from pathlib import Path
import copy
import numpy as np
import pandas as pd

KEYS = ["Store", "Product Category"]

DEFAULTS = {
    "period": {"start_monday": "2025-06-02", "n_weeks": 40},
    "windows": [4, 8], "lags": [1, 2, 4, 8], "mature_min_prior_weeks": 8,
    "expected_shapes": {"panel_base": [30770, 28], "stock_eow": [30866, 13], "sales_clean": [109377, 18],
                        "gross_units_total": 108506, "n_series": 881},
}


def find_project_root(start: Path | None = None) -> Path:
    cwd = Path(start or Path.cwd()).resolve()
    root = next((p for p in [cwd, *cwd.parents] if (p / "src" / "utils").is_dir() and (p / "src" / "data").is_dir()), None)
    if root is None:
        raise FileNotFoundError("No se encontró la raíz del proyecto (carpetas src/utils/ y src/data/).")
    return root


def load_config(root: Path) -> dict:
    """Combina valores por defecto con configs/*.yaml si existen (PyYAML opcional)."""
    cfg = copy.deepcopy(DEFAULTS)
    try:
        import yaml
    except ImportError:
        return cfg
    for name in ["features_config.yaml", "evaluation_config.yaml"]:
        f = root / "configs" / name
        if f.is_file():
            cfg.update(yaml.safe_load(f.read_text(encoding="utf8")) or {})
    return cfg


def _safe(path: Path) -> Path:
    if "restricted" in {p.lower() for p in path.parts}:
        raise PermissionError(f"Acceso denegado a data restringida durante la fase de desarrollo: {path}")
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def add_week_idx(df: pd.DataFrame, start: str, col: str = "week_start") -> pd.DataFrame:
    df = df.copy()
    df[col] = pd.to_datetime(df[col])
    df["week_idx"] = ((df[col] - pd.Timestamp(start)).dt.days // 7).astype(int)
    return df


def load_panel_base(root: Path, cfg: dict) -> pd.DataFrame:
    df = pd.read_csv(_safe(root / "src/data/processed/panel_weekly_modeling_base_train.csv"),
                     parse_dates=["week_start", "week_end_demand", "week_end_stock"])
    return df.sort_values(KEYS + ["week_idx"]).reset_index(drop=True)


def load_stock_eow(root: Path, cfg: dict) -> pd.DataFrame:
    df = pd.read_csv(_safe(root / "src/data/processed/stock_weekly_eow_store_category_train.csv"),
                     parse_dates=["week_start", "week_end"])
    return add_week_idx(df, cfg["period"]["start_monday"]).sort_values(KEYS + ["week_idx"]).reset_index(drop=True)


def load_sales_clean(root: Path, cfg: dict) -> pd.DataFrame:
    df = pd.read_csv(_safe(root / "src/data/interim/retail_sales_clean_train_period.csv"), parse_dates=["Transaction Date"])
    df["week_start"] = df["Transaction Date"] - pd.to_timedelta(df["Transaction Date"].dt.day_of_week, unit="D")
    return add_week_idx(df, cfg["period"]["start_monday"])


def weekly_units_by_type(sales: pd.DataFrame) -> pd.DataFrame:
    """Unidades brutas por serie-semana y tipo de venta (Promo, Markdown, Clearance...). Solo filas de venta."""
    s = sales[sales["Gross Units Sold"] > 0]
    out = s.pivot_table(index=KEYS + ["week_idx"], columns="Sales Type", values="Gross Units Sold", aggfunc="sum", fill_value=0.0)
    out.columns = [str(c) for c in out.columns]
    return out.reset_index()

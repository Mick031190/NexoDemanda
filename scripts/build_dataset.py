"""Paso 0 del pipeline: regenera los datos limpios del periodo de DESARROLLO desde los CSV originales.

Requiere los originales en src/data/restricted/full_period_data/ (retail_sales_ml_apl.csv y retail_inventory_ml_apl.csv).
Produce, con corte 2026-03-08 (el holdout NO se incluye):
    src/data/interim/retail_sales_clean_train_period.csv
    src/data/interim/retail_inventory_intervals_train_period.csv
    src/data/processed/panel_weekly_store_category_train.csv
    src/data/processed/stock_weekly_eow_store_category_train.csv
    src/data/processed/panel_weekly_modeling_base_train.csv
    reports/eda/unit_economics.json      (precio y coste medios por unidad, usados en la memoria)

Seguridad: si un CSV ya existe NO se sobrescribe; solo se verifica que su contenido coincide con la reconstrucción
(los ficheros validados conservan sus bytes y su hash). Usa --force solo para regenerarlos a propósito.

Uso (desde la raíz del repositorio):  python scripts/build_dataset.py [--force]
Después: notebooks 00 -> 06 de src/notebooks/ y src/memoria.ipynb.
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.utils.data.rebuild import (clean_sales, clean_inventory, weekly_panel, stock_eow, modeling_base,  # noqa: E402
                                    same_content, TRAIN_CUTOFF, _restricted_dir)

KEYS_W = ["Store", "Product Category", "week_start"]


def main() -> None:
    ap = argparse.ArgumentParser(description="Regenera interim/ y processed/ desde los CSV originales (sin holdout).")
    ap.add_argument("--force", action="store_true", help="sobrescribir ficheros existentes (por defecto solo se verifican)")
    force = ap.parse_args().force
    missing = [f for f in ["retail_sales_ml_apl.csv", "retail_inventory_ml_apl.csv"] if not (_restricted_dir(ROOT) / f).is_file()]
    if missing:
        raise SystemExit(f"Faltan los CSV originales en {_restricted_dir(ROOT)}: {missing}")
    interim, processed = ROOT / "src/data/interim", ROOT / "src/data/processed"
    for d in (interim, processed, ROOT / "reports/eda"): d.mkdir(parents=True, exist_ok=True)

    sales, inv = clean_sales(ROOT, TRAIN_CUTOFF), clean_inventory(ROOT, TRAIN_CUTOFF)
    panel, stock = weekly_panel(sales, inv, TRAIN_CUTOFF), stock_eow(inv, TRAIN_CUTOFF)
    base = modeling_base(panel, stock)
    outputs = [(interim / "retail_sales_clean_train_period.csv", sales, None),
               (interim / "retail_inventory_intervals_train_period.csv", inv, None),
               (processed / "panel_weekly_store_category_train.csv", panel, KEYS_W),
               (processed / "stock_weekly_eow_store_category_train.csv", stock, KEYS_W),
               (processed / "panel_weekly_modeling_base_train.csv", base, KEYS_W)]
    mismatches = []
    for path, df, keys in outputs:
        rel = path.relative_to(ROOT)
        if path.is_file() and not force:
            ok = same_content(df, path, keys); mismatches += [] if ok else [str(rel)]
            print(f"{rel}: existe -> {'contenido idéntico, no se modifica' if ok else 'DIFIERE de la reconstrucción (no se modifica)'}")
        else:
            df.to_csv(path, index=False); print(f"{rel}: escrito ({df.shape[0]:,} × {df.shape[1]})")

    econ = {"period": ["2025-06-02", str(TRAIN_CUTOFF.date())], "currency": "u.m. (los datos no indican moneda)",
            "avg_price_per_unit": round(float(base.sales_amount_gross.sum() / base.units_sold.sum()), 4),
            "avg_cost_per_unit": round(float(base.cogs_gross.sum() / base.units_sold.sum()), 4),
            "units_total": float(base.units_sold.sum())}
    (ROOT / "reports/eda/unit_economics.json").write_text(json.dumps(econ, ensure_ascii=False, indent=2), encoding="utf8")
    print("reports/eda/unit_economics.json:", econ)
    if mismatches:
        raise SystemExit(f"ATENCIÓN: ficheros existentes distintos de la reconstrucción: {mismatches}. Revísalos antes de usar --force.")


if __name__ == "__main__":
    main()

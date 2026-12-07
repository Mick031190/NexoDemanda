"""Pronóstico con el modelo de producción de NexoDemanda.

Uso (desde la raíz del repositorio):
    python scripts/predict.py                      # semana 40 de src/data/test.csv
    python scripts/predict.py --week 45 --out pred.csv

Las variables de cada fila deben estar calculadas con información hasta la semana anterior (como en test.csv).
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.utils.models.model_training import predict_saved  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="Pronóstico semanal tienda × categoría con el modelo de producción.")
    ap.add_argument("--data", default=str(ROOT / "src/data/test.csv"), help="CSV con las variables (formato de test.csv)")
    ap.add_argument("--week", type=int, default=None, help="semana objetivo (week_idx); por defecto, la primera del fichero")
    ap.add_argument("--model", default=str(ROOT / "src/model/production/xgb_nexodemanda.joblib"))
    ap.add_argument("--out", default=None, help="ruta del CSV de salida (opcional)")
    a = ap.parse_args()

    bundle = joblib.load(a.model)
    df = pd.read_csv(a.data, parse_dates=["week_start"])
    week = a.week if a.week is not None else int(df["week_idx"].min())
    rows = df[df["week_idx"] == week]
    if rows.empty:
        raise SystemExit(f"No hay filas para la semana {week} en {a.data}")
    out = rows[["Store", "Product Category", "week_idx", "week_start"]].assign(pred_units=predict_saved(bundle, rows).astype(float).round(2))
    if "target" in rows:
        out["real_units"] = rows["target"].to_numpy()
    meta = bundle["meta"]
    print(f"Modelo: {meta.get('model')} (entrenado hasta {meta.get('trained_through_date')}) · semana {week} "
          f"({out.week_start.iloc[0]:%Y-%m-%d}) · {len(out)} series · total previsto {out.pred_units.sum():,.0f} uds")
    if "real_units" in out:
        wape = (out.pred_units - out.real_units).abs().sum() / out.real_units.sum()
        print(f"Real {out.real_units.sum():,.0f} uds · WAPE {wape:.3f}")
    print(out.sort_values("pred_units", ascending=False).head(10).to_string(index=False))
    if a.out:
        out.to_csv(a.out, index=False); print("Guardado en", a.out)


if __name__ == "__main__":
    main()

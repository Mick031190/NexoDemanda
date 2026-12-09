<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.png">
    <img src="assets/logo-light.png" alt="NexoDemanda" width="440">
  </picture>
</p>

# NexoDemanda
**Inteligencia predictiva para decisiones comerciales**

**Demo interactiva:** [mick031190.github.io/NexoDemanda/demo](https://mick031190.github.io/NexoDemanda/demo/)

Pronóstico semanal de la demanda de una cadena minorista (40 tiendas, 27 categorías y 2.326 productos de calzado y ropa infantil) para cada combinación **tienda × categoría**, una semana vista. El objetivo es ayudar a decidir cuánto reponer en cada tienda cada semana.

Es el proyecto de Machine Learning del bootcamp de Data Science: recogida y limpieza de datos, EDA, feature engineering, baselines, varios modelos, validación temporal rigurosa, evaluación final en un periodo reservado e interpretación.

---

## Resultado

Evaluación final en el **holdout**: 6 semanas (del 2026-03-09 al 2026-04-19) que no se consultaron hasta tener el modelo congelado.

| Método | WAPE ↓ | MAE | MASE | Sesgo | Mejora frente a Naive |
|---|---|---|---|---|---|
| **XGBoost (producción)** | **0,532** | 1,61 | 0,84 | +2,9 % | **−17,2 %** |
| Regresión Poisson | 0,561 | 1,70 | 0,91 | −0,4 % | −12,5 % |
| Random Forest | 0,565 | 1,71 | 0,92 | +13,3 % | −12,0 % |
| Media móvil 4 semanas (mejor baseline) | 0,634 | 1,92 | 0,95 | +18,0 % | −1,3 % |
| Naive (semana anterior) | 0,642 | 1,94 | 1,02 | +9,1 % | — |

- XGBoost es **el mejor en las tres fases** de validación (ajuste, comparación y holdout) y **supera al mejor baseline las 6 semanas del holdout**. El intervalo de confianza del 95 % de su mejora frente a Naive (bootstrap por series) no incluye el cero.
- **Impacto estimado:** 1.643 unidades menos de error en 6 semanas frente a repetir la semana anterior. Eso equivale a unas 13.300 u.m. por semana entre stock repuesto de más y margen en riesgo (estimación ilustrativa en [`src/memoria.ipynb`](src/memoria.ipynb)).
- **Variables más influyentes (SHAP):** medias móviles recientes (30 %), stock de la semana anterior (22 %), contexto de tienda y categoría (18 %) e identidad tienda/categoría (15 %).

## Metodología en breve

- **Problema:** regresión supervisada sobre unas 880 series temporales. Objetivo: unidades brutas vendidas (sin devoluciones). Métrica principal: **WAPE**; no se usa MAPE porque el 33 % de las semanas tienen cero ventas.
- **Sin fuga temporal:** toda variable de la semana *t* usa solo semanas < *t*. Pruebas automáticas alteran el futuro y verifican que nada cambia.
- **Una semana desconocida no es un cero:** solo se fija a cero una ausencia cuando se verifica contra las transacciones que no hubo ventas.
- **Validación walk-forward:** para cada semana se reentrena con todo lo anterior.

  | Fase | Semanas objetivo | Uso |
  |---|---|---|
  | Ajuste | 24–31 | hiperparámetros (36 configuraciones) y ablación de variables |
  | Comparación | 32–39 | confirmación única de la elección |
  | Holdout | 40–45 | evaluación final con la configuración congelada (huella SHA-256) |

- **Modelos:** 4 baselines (Naive, medias móviles de 4 y 8 semanas, media histórica), XGBoost (pérdidas cuadrática, Poisson y Tweedie), Random Forest y regresión de Poisson regularizada.
- **Variables:** 62 candidatas (retardos, ventanas móviles, intermitencia, madurez de la serie, stock en *t-1*, contexto, promociones, precio y devoluciones). El modelo final usa 50. El calendario se descartó porque, con menos de un año de datos, actúa como un identificador del tiempo.

## Estructura del repositorio

```text
NexoDemanda/
├── src/
│   ├── memoria.ipynb              # memoria del proyecto (resumen limpio de todo el trabajo)
│   ├── data/
│   │   ├── train.csv              # semanas objetivo 1–39: identificadores, objetivo y 62 variables
│   │   ├── test.csv               # semanas objetivo 40–45 (holdout)
│   │   ├── raw/ interim/ processed/   # datos limpios y paneles (no versionados)
│   │   └── restricted/            # CSV originales del periodo completo (no versionados)
│   ├── notebooks/
│   │   ├── 00_data_audit.ipynb
│   │   ├── 01_EDA.ipynb
│   │   ├── 02_feature_engineering.ipynb
│   │   ├── 03_baseline_models.ipynb
│   │   ├── 04_model_training.ipynb
│   │   ├── 05_model_evaluation.ipynb
│   │   └── 06_final_holdout_evaluation.ipynb
│   ├── model/
│   │   ├── production/xgb_nexodemanda.joblib    # modelo elegido + contrato de entrada
│   │   └── trained/                             # Random Forest y regresión Poisson
│   └── utils/                     # módulos reutilizables
│       ├── data/                  # carga, validación y reconstrucción desde los originales
│       ├── features/              # población evaluable y construcción de variables
│       ├── evaluation/            # folds temporales, métricas y scoring
│       └── models/                # baselines, entrenamiento walk-forward y guardado
├── configs/                       # periodos, folds, variables y MASE
├── reports/                       # tablas de resultados y figuras de cada fase
├── scripts/predict.py             # pronóstico con el modelo de producción
├── demo/index.html                # demo interactiva de las predicciones del holdout
├── assets/                        # logo del proyecto (claro, oscuro e icono)
├── tests/                         # pruebas automáticas (pytest)
└── requirements.txt
```

## Cómo reproducirlo

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt
python -m ipykernel install --user --name nexodemanda --display-name "Python (NexoDemanda)"

python -m pytest -q               # pruebas (las que requieren datos privados se omiten si no están)
python scripts/predict.py --week 40   # pronóstico de una semana con el modelo de producción
```

Sin los datos privados funcionan las pruebas, `scripts/predict.py` y `src/memoria.ipynb`, que leen solo ficheros versionados.

### Regenerar todo desde los datos originales

Los CSV originales de ventas e inventario son privados y no se versionan. Colócalos en `src/data/restricted/full_period_data/` (`retail_sales_ml_apl.csv` y `retail_inventory_ml_apl.csv`) y ejecuta, **desde la raíz del repositorio y en este orden**:

| Paso | Qué ejecutar | Lee | Escribe |
|---|---|---|---|
| 0 | `python scripts/build_dataset.py` | originales (solo hasta 2026-03-08) | `src/data/interim/`, `src/data/processed/` (paneles), `reports/eda/unit_economics.json` |
| 1 | `00_data_audit.ipynb` | `interim/`, `processed/` | (solo comprobaciones) |
| 2 | `01_EDA.ipynb` | `interim/`, `processed/` | `reports/eda/`, figuras 01–17 |
| 3 | `02_feature_engineering.ipynb` | `processed/` | `processed/features_train.csv`, `reports/feature_engineering/` |
| 4 | `03_baseline_models.ipynb` | `features_train.csv` | `reports/model_comparison/baseline_*` |
| 5 | `04_model_training.ipynb` | `features_train.csv`, baselines | `reports/model_comparison/model_selection.json` (configuración congelada), `model_*_tuning.csv` |
| 6 | `05_model_evaluation.ipynb` | `features_train.csv`, selección congelada | `reports/model_comparison/evaluation_*` |
| 7 | `06_final_holdout_evaluation.ipynb` | originales hasta 2026-04-19 (**único** notebook que toca el holdout) | `src/data/train.csv`, `test.csv`, `src/model/`, `reports/final_results/` |
| 8 | `src/memoria.ipynb` | `reports/` | (resumen) |

`build_dataset.py` nunca sobrescribe ficheros existentes: si ya están, comprueba que su contenido coincide con la reconstrucción y avisa si no (usa `--force` solo para regenerarlos a propósito). Los notebooks localizan la raíz del repositorio por sí mismos, así que funcionan tanto desde Jupyter como desde VS Code.

## Demo interactiva

[`demo/index.html`](demo/index.html) es una página autónoma: se abre con doble clic en cualquier navegador y no necesita Python ni conexión. Muestra las predicciones reales del holdout (`reports/final_results/holdout_predictions.csv`):

- **Una serie, seis semanas:** eliges tienda y categoría y comparas las ventas reales con XGBoost y con Naive.
- **Una predicción por dentro:** qué sabía el modelo el lunes, qué predijo y cuántas unidades sobrarían o faltarían si se repusiera lo previsto.
- **Toda la cadena:** unidades totales por semana y WAPE de los siete métodos.

Los nombres de las categorías se muestran traducidos al español solo en la demo; en los datos, anonimizados, siguen en inglés.

## Usar el modelo

```python
import joblib, pandas as pd
from src.utils.models.model_training import predict_saved

bundle = joblib.load("src/model/production/xgb_nexodemanda.joblib")
rows = pd.read_csv("src/data/test.csv").query("week_idx == 40")
pred = predict_saved(bundle, rows)          # unidades previstas por tienda × categoría
```

## Limitaciones y próximos pasos

- Menos de un año de histórico: sin estacionalidad anual ni festivos (no se puede identificar el país).
- Las ventas observadas pueden estar censuradas por roturas de stock.
- Próximos pasos: pronóstico por cuantiles para fijar el stock de seguridad, nivel SKU con reconciliación jerárquica, festivos y estacionalidad con más histórico, y despliegue en un panel semanal (Streamlit).

## Tecnologías

Python · pandas · NumPy · scikit-learn · XGBoost · Matplotlib · Jupyter · pytest

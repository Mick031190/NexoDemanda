# Diccionario de datos derivados

## retail_sales_clean_train_period.csv
Contiene únicamente registros del periodo de desarrollo (2025-06-02 a 2026-03-08).
- `Gross Units Sold`: `Qty Sold` cuando `Is Return=0`; cero para devoluciones.
- `Returned Units`: valor absoluto de `Qty Sold` cuando `Is Return=1`; cero para ventas.
- `Is Zero Quantity`: indicador de `Qty Sold=0`.
- `Transaction Date`: fecha normalizada `YYYY-MM-DD`.
- `Reason of Return` se elimina por estar completamente vacío; `Sales Channel` se elimina por ser constante.

## retail_inventory_intervals_train_period.csv
Contiene intervalos que intersectan el periodo de desarrollo. Los intervalos que terminaban después del 2026-03-08 se truncaron a esa fecha.
- `Was Open Ended in Source`: el registro original tenía `End Date=9999-12-31`.
- `Was Truncated at Training Cutoff`: el intervalo original se prolongaba más allá del corte.
- `Is Negative Stock`, `Is Zero Stock`: indicadores de calidad de `Qty on hand`.
- `Is Negative Unit Cost`, `Is Zero Unit Selling Price`: indicadores de calidad de precios.
- `Store Type` y `Sales Channel` se eliminaron por ser constantes.

## panel_weekly_store_category_train.csv
Panel de desarrollo tienda-categoría-semana, primeras 40 semanas.
- `units_sold`: variable objetivo, unidades brutas (devoluciones excluidas).
- `returned_units`: unidades devueltas, solo análisis complementario.
- `sales_amount_gross`, `cogs_gross`: valores contemporáneos descriptivos; no usarlos como predictores de `units_sold`.
- `active_by_sales`: hubo unidades brutas positivas.
- `active_by_stock`: hubo stock positivo en algún momento de la semana.
- `known_zero`: cero unidades con evidencia de stock positivo.
- `week_idx`: índice cronológico desde 0.
- `eligible_prev_known`: la misma serie estuvo activa la semana anterior. Usar para definir la población evaluable, no como sustituto de variables predictoras.

## stock_weekly_eow_store_category_train.csv
Snapshot al domingo de cada una de las primeras 40 semanas de desarrollo.
- `stock_qty_eow`: suma neta de existencias, incluye cantidades negativas.
- `stock_qty_positive_eow`, `stock_qty_negative_eow`: componentes positivos y negativos.
- `stock_sku_count_eow`: SKU con intervalo activo.
- `stock_sku_positive_count_eow`, `stock_sku_negative_count_eow`, `stock_sku_zero_count_eow`: conteos por condición.
- `stock_selling_value_eow`, `stock_cost_value_eow`: valores declarados en la fuente.

**Regla temporal:** para predecir semana t, solo usar snapshot de semana t-1. No utilizar el snapshot de la semana objetivo.

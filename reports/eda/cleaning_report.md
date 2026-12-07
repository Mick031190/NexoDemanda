# Informe de auditoría y limpieza de datos

## Alcance y protección del holdout
Se inspeccionó el ZIP original, que contiene los dos CSV fuente. Los originales no se modificaron.
Este paquete de desarrollo contiene únicamente las primeras **40 semanas completas**, desde **2025-06-02 hasta 2026-03-08**.
Las seis semanas finales (2026-03-09 a 2026-04-19) se mantienen fuera de los CSV de ventas, inventario procesado y panel incluidos aquí. No se incluyen etiquetas del holdout.

## 1. Ventas
- Fuente original: 125,751 filas × 17 columnas.
- Periodo original: 2025-06-01 a 2026-04-24.
- Archivo de desarrollo: **109,377 filas** correspondientes a las 40 semanas completas.
- Duplicados exactos en fuente: 0.
- Claves repetidas fecha-tienda-SKU en fuente: 1,823; no se eliminaron porque no son duplicados exactos.
- Devoluciones en periodo de desarrollo: 6,596 filas.
- Unidades brutas en periodo de desarrollo: 108,506.
- Filas de cantidad cero en periodo de desarrollo: 2.

### Decisiones
- Se eliminaron `Reason of Return` (100 % vacío) y `Sales Channel` (constante).
- Se estandarizó `Transaction Date` a `YYYY-MM-DD`.
- Se conservaron las filas de venta y devolución del periodo de desarrollo.
- Se añadieron `Gross Units Sold`, `Returned Units` e `Is Zero Quantity`.
- Las devoluciones no forman parte de la variable objetivo de unidades brutas.

## 2. Inventario
- Fuente original: 284,755 filas × 18 columnas.
- Archivo de desarrollo: 257,756 intervalos que intersectan el periodo de desarrollo.
- Intervalos abiertos en la fuente: 22,701.
- Intervalos con stock negativo en periodo de desarrollo: 1,051.
- Intervalos con stock cero en periodo de desarrollo: 11,885.
- Intervalos con costo unitario negativo en periodo de desarrollo: 25.

### Decisiones
- Se eliminaron `Store Type` y `Sales Channel` por ser constantes.
- Se conservaron las cantidades negativas y cero; se añadieron banderas de calidad.
- Se añadió `Was Open Ended in Source`.
- Los intervalos que se prolongaban más allá del 2026-03-08 se truncaron a esa fecha y se marcaron con `Was Truncated at Training Cutoff`. Esto evita exponer información de vigencia posterior al corte.
- No se imputaron ni corrigieron automáticamente anomalías.

## 3. Integridad entre fuentes
- Las fuentes contienen los mismos 40 establecimientos y 2,326 SKU.
- La jerarquía comercial por SKU coincide entre ventas e inventario.
- En la auditoría de fuente completa, el 72.27 % de las claves de venta positiva coincidió con un intervalo de inventario activo el mismo día y el 86.92 % el día anterior. Esta discrepancia justifica no asumir que el stock es fiable como predictor sin validación adicional.

## 4. Panel semanal tienda × categoría
- Semanas de desarrollo: **40**, de 2025-06-02 a 2026-03-08.
- Filas del panel: **30,770**.
- Series tienda-categoría presentes: **881**.
- Unidades brutas de desarrollo: **108,506**.
- Proporción de filas con cero unidades conocidas: **33.14%**.
- Filas elegibles por conocimiento de la serie en la semana anterior: **29,795 (96.83%)**.
- Proporción de unidades fuera de la población elegible: **1.95%**.

Una combinación se incluye si tuvo unidades brutas positivas o stock positivo en algún momento de la semana. Si hubo stock positivo y ninguna venta, se registra cero conocido. Si no hubo ventas ni stock positivo, queda fuera y no se imputa como cero.

## 5. Snapshot de inventario
Se generó una tabla separada de existencias al domingo para las 40 semanas de desarrollo. Incluye cantidades netas, positivas, negativas y conteos de SKU por condición. No se fusionó automáticamente con el panel. Para predecir la semana t, solo debe utilizarse el snapshot de t-1 y después de validar la calidad.

## 6. Limitaciones
- Los días sin registros no se etiquetan como cierres confirmados sin evidencia externa.
- El inventario contiene anomalías conservadas y documentadas.
- Las ventas observadas no equivalen necesariamente a demanda no restringida por stock.
- El histórico disponible es inferior a un año completo.
- El holdout de seis semanas debe permanecer cerrado hasta congelar el modelo y la metodología.

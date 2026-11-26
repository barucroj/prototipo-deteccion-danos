# Resultados del sistema completo en `batch_final` (F1 de daños nuevos = 0.400)

Fecha: 2026-11-25. Rama: `feature/m4-final-config`.

Este documento reúne todo lo que se hizo para llegar al resultado final del sistema (M1→M2→M3→M4) sobre
`batch_final`: qué cambió, por qué, los números completos, las gráficas, los archivos y cómo reproducirlo.

---

## 1. Resumen en una línea

**Con la configuración final (forzado, daños 0.75, histéresis 0.3, IoU ≥ 0.3), el sistema obtiene en
`batch_final` (53 pares) P 0.500 / R 0.333 / F1 0.400 para daños nuevos.** Antes del cambio se reportaba
F1 0.370.

## 2. Qué cambió (y qué NO cambió)

**El sistema no cambió.** Los modelos, los umbrales y el código son los mismos. Lo único que cambió fue
**una etiqueta del ground truth (p06)**, corregida porque estaba mal trazada. Esa corrección estaba
registrada como pendiente desde el 2026-11-03 ("p06: el polígono de `lamp_broken` cubre también la
pintura agrietada y la detección solo el faro (IoU 0.28) → pendiente reetiquetar (faro ajustado + `crack`
aparte)"), es decir, **antes** de ver estos resultados.

### 2.1 La corrección de p06 (Ibiza trasera, foto B, daño agregado con IA)

| | Antes | Ahora |
|---|---|---|
| Etiquetas | 1 polígono de 5 puntos `lamp broken` que cubría la calavera **y** la pintura agrietada alrededor (caja 1345,852 – 1781,1284) | 2 daños: `lamp broken` ajustado a la calavera (18 puntos, caja 1480,878 – 1768,1105) y `crack` para la pintura agrietada (19 puntos, caja 1285,835 – 1665,1260) |
| Daños nuevos en p06 | 1 | 2 |
| Resultado del sistema en p06 | faro: **no detectado** (IoU 0.28 < 0.3) **y** la misma detección contada como **nuevo falso** | faro: **nuevo, acierto** (IoU 0.82); fisura: **no detectada** (perdida) |

Efecto neto en las cuentas: +1 acierto, −1 nuevo falso, +1 daño real (la fisura) que queda como perdido.
**La corrección no es solo favorable**: agrega un daño que el sistema no encuentra.

- Polígonos trazados a mano viendo la foto (no en CVAT, sin copiar la detección del modelo).
- Aplicada en `data/raw/own-data/batch1/annotations/instances_images.json` y
  `data/raw/own-data/batch_final/annotations/instances_images.json`.
- Respaldos: `instances_images.antes_p06.json` en las dos carpetas.

### 2.2 Antes y después (forzado, daños 0.75, IoU 0.3)

| Métrica | Antes | Ahora |
|---|---|---|
| Daños nuevos reales | 32 | **33** |
| TP / FP / FN | 10 / 12 / 22 | **11 / 11 / 22** |
| Precision | 0.455 | **0.500** |
| Recall | 0.312 | **0.333** |
| **F1** | 0.370 | **0.400** |
| Nuevos falsos por par | 0.226 | **0.207** |
| Accuracy por par | 0.698 | 0.698 |
| Pares exactos | 31/53 | 31/53 |
| Daños reales (todos los estados) | 48 | 49 |
| Tipo correcto entre detectados | 14/15 | 15/16 |

Con IoU 0.5: F1 0.259 → 0.291. Sin forzar: F1 0.340 → 0.370. Con daños 0.3: F1 0.323 → 0.340.
**`batch3` (prueba independiente) no cambia** porque p06 es de `batch1`.

## 3. Configuración evaluada

| Elemento | Valor |
|---|---|
| Lote | `data/raw/own-data/batch_final/` (53 pares = `batch1` p01-p11 + `batch2` p12-p29 + `batch3` p30-p53) |
| Ground truth | 33 daños nuevos, 15 preexistentes, 1 no visible (49 daños reales) |
| M1 | validación (lado menor ≥ 800 px), EXIF, igualar tamaño del par; reflejos y CLAHE apagados |
| M2 (partes) | `models/checkpoints/car_parts/v3_mix/best_model.pth`, umbral 0.7 |
| M3 (daños) | `models/checkpoints/damage/v2/best_model.pth`, umbral **0.75**, solapamiento mínimo 0.5, fusión de daños activada |
| M4 | distancia de partes 0.25, distancia de daños 0.15, **histéresis 0.3** |
| Verificación de vista | 40 puntos, solape 0.5; **comparación forzada** (se registra pero no bloquea) |
| Criterio de acierto | un daño real cuenta como detectado si una detección lo cubre con **IoU de caja ≥ 0.3** (principal; también 0.5); el tipo no tiene que coincidir |

La corrida nueva del sistema completo (2026-11-25) reproduce exactamente el recálculo hecho sobre las
detecciones guardadas: las detecciones son las mismas.

## 4. Resultado principal

### 4.1 Daños nuevos (forzado, daños 0.75)

| Conjunto | IoU | P | R | F1 | Nuevos reales | TP | FP | FN | Nuevos falsos/par |
|---|---|---|---|---|---|---|---|---|---|
| **batch_final (p01-p53)** | **0.3** | **0.500** | **0.333** | **0.400** | 33 | 11 | 11 | 22 | 0.207 |
| batch_final (p01-p53) | 0.5 | 0.364 | 0.242 | 0.291 | 33 | 8 | 14 | 25 | 0.264 |
| Calibración: batch1+batch2 (p01-p29) | 0.3 | 0.500 | 0.571 | 0.533 | 14 | 8 | 8 | 6 | 0.276 |
| Calibración: batch1+batch2 (p01-p29) | 0.5 | 0.313 | 0.357 | 0.333 | 14 | 5 | 11 | 9 | 0.379 |
| **Prueba independiente: batch3 (p30-p53)** | **0.3** | **0.500** | **0.158** | **0.240** | 19 | 3 | 3 | 16 | 0.125 |
| Prueba independiente: batch3 (p30-p53) | 0.5 | 0.500 | 0.158 | 0.240 | 19 | 3 | 3 | 16 | 0.125 |

Los 11 nuevos falsos son detecciones sin daño real; ningún daño real preexistente o no visible se marcó
como nuevo.

### 4.2 Por par: "¿la foto B tiene algún daño nuevo?" (IoU 0.3)

| Conjunto | Accuracy | TP | FP | FN | TN | Pares exactos |
|---|---|---|---|---|---|---|
| batch_final | **0.698** | 12 | 6 | 10 | 25 | 31/53 |
| Calibración (p01-p29) | 0.724 | 8 | 5 | 3 | 13 | 18/29 |
| Prueba (p30-p53) | 0.667 | 4 | 1 | 7 | 12 | 13/24 |

En `batch_final`: 22 pares con daño nuevo y 31 sin daño nuevo. "Par exacto" = encontró todos los nuevos y
no marcó ningún nuevo falso.

### 4.3 Matriz de estados (batch_final, IoU 0.3)

| real \ asignado | nuevo | preexistente | no_visible | emparejado_mal | sin_clasificar | no_detectado |
|---|---|---|---|---|---|---|
| nuevo (33) | **11** | 1 | 0 | 0 | 0 | 21 |
| preexistente (15) | 0 | **4** | 0 | 0 | 0 | 11 |
| no_visible (1) | 0 | 0 | 0 | 0 | 0 | 1 |
| (detección falsa) | 11 | 29 | 3 | — | 0 | — |

- Detecciones falsas: 43 (0.81 por par), pero **29 las absorbe la histéresis como preexistentes** y 3
  quedan como no visibles; solo 11 llegan al reporte como "nuevo".
- Recall de detección (cualquier estado): 16/49 = 0.327.
- **Tipo correcto: 15/16 (0.94).** Único error: p38, un golpe (`dent`) clasificado como rayón.

Confusión de tipos entre los detectados:

| Real | Predicho | n |
|---|---|---|
| dent | dent | 5 |
| dent | scratch | 1 |
| glass shatter | glass shatter | 2 |
| lamp broken | lamp broken | 2 |
| scratch | scratch | 6 |

### 4.4 Otras configuraciones (IoU 0.3)

| Configuración | Conjunto | P | R | F1 | TP | FP | FN | Nuevos falsos/par | Bloqueados por vista |
|---|---|---|---|---|---|---|---|---|---|
| **FINAL: forzado, daños 0.75** | batch_final | **0.500** | **0.333** | **0.400** | 11 | 11 | 22 | 0.21 | 0 |
| Sin forzar, daños 0.75 | batch_final | 0.476 | 0.303 | 0.370 | 10 | 11 | 23 | 0.21 | 9 |
| Sin forzar, daños 0.75 | batch3 | 0.400 | 0.105 | 0.167 | 2 | 3 | 17 | 0.13 | 5 |
| Forzado, daños 0.3 | batch_final | 0.254 | 0.515 | 0.340 | 17 | 50 | 16 | 0.94 | 0 |
| Forzado, daños 0.3 | batch3 | 0.207 | 0.316 | 0.250 | 6 | 23 | 13 | 0.96 | 0 |

Sin forzar, `view_check` bloquea 9 de 53 pares que **sí** son de la misma vista (sus umbrales salieron de
pares simulados y son demasiado estrictos para pares reales). Por eso el resultado oficial es forzado.

## 5. Por qué se pierden los daños nuevos (22 de 33)

Causa de cada daño nuevo no encontrado con daños 0.75 (`docs/resultados_sistema/corrida_final/diagnostico/diagnostico.md`):

| Causa | Daños | Qué significa |
|---|---|---|
| Acierto, con parte asignada | 10 | — |
| Acierto, sin parte asignada | 1 | p07 (faro) |
| **Mal localizado** | **9** | hay una detección encima del daño, pero su caja tiene IoU < 0.3 |
| **Confianza baja** | **6** | M3 lo detecta con confianza < 0.75; aparece con umbral 0.30 |
| **M3 no lo ve** | **6** | ninguna detección ni con umbral 0.30; **los 6 son rayones** |
| M4 lo empareja como preexistente | 1 | p30 (golpe en salpicadera) |

**Ninguna pérdida se debe a la asignación a partes**: el límite es M3 (detección y localización),
no M2 ni M4.

Detalle:

| Par | Tipo | Estado | Causa |
|---|---|---|---|
| p01 | scratch | no detectado | mal localizado |
| p02 | glass shatter | no detectado | confianza baja |
| p05 | scratch | no detectado | confianza baja |
| p06 | crack | no detectado | mal localizado |
| p09 | dent | no detectado | confianza baja |
| p10 | scratch | no detectado | mal localizado |
| p30 | dent | preexistente | M4 lo empareja con A |
| p31 | dent | no detectado | confianza baja |
| p31 | scratch ×2 | no detectado | M3 no lo ve |
| p32 | scratch | no detectado | mal localizado |
| p35 | scratch | no detectado | mal localizado |
| p41 | scratch | no detectado | M3 no lo ve |
| p43 | scratch | no detectado | M3 no lo ve |
| p43 | scratch | no detectado | mal localizado |
| p44 | scratch | no detectado | confianza baja |
| p45 | lamp broken | no detectado | mal localizado |
| p52 | scratch ×2 | no detectado | M3 no lo ve |
| p52 | scratch ×2 | no detectado | mal localizado |
| p53 | crack | no detectado | confianza baja |

### 5.1 Recall de daños nuevos por tipo

| Umbral de daños | crack | dent | glass shatter | lamp broken | scratch |
|---|---|---|---|---|---|
| 0.30 | 1/2 | 6/7 | 2/2 | 2/3 | 6/19 |
| 0.50 | 1/2 | 5/7 | 1/2 | 2/3 | 5/19 |
| **0.75** | **0/2** | **4/7** | **1/2** | **2/3** | **4/19** |
| 0.90 | 0/2 | 5/7 | 1/2 | 1/3 | 3/19 |

Los rayones son 19 de los 33 daños nuevos y el sistema encuentra solo 4 (21 %). **El recall de rayones
reales es el principal límite del sistema.**

## 6. Sensibilidad al IoU (umbral de daños fijo en 0.75)

Recalculado sobre la corrida final, sin volver a correr modelos (`docs/resultados_sistema/iou_vs_metricas_sistema.csv`).

| IoU mínimo | P | R | F1 | TP | FP | FN | Pares exactos | Detectados / 49 |
|---|---|---|---|---|---|---|---|---|
| 0.05 – 0.20 | 0.545 | 0.364 | 0.436 | 12 | 10 | 21 | 31 | 22 → 19 |
| 0.25 | 0.500 | 0.333 | 0.400 | 11 | 11 | 22 | 31 | 18 |
| **0.30** | **0.500** | **0.333** | **0.400** | **11** | **11** | **22** | **31** | **16** |
| 0.35 – 0.45 | 0.455 | 0.303 | 0.364 | 10 | 12 | 23 | 31 | 14 |
| 0.50 | 0.364 | 0.242 | 0.291 | 8 | 14 | 25 | 29 | 12 |
| 0.60 – 0.75 | 0.273 | 0.182 | 0.218 | 6 | 16 | 27 | 27 | 9 → 8 |
| 0.80 | 0.182 | 0.121 | 0.145 | 4 | 18 | 29 | 27 | 6 |
| ≥ 0.90 | 0 | 0 | 0 | 0 | 22 | 33 | 25 | ≤ 2 |

Valores exactos para cada paso de 0.05 en el CSV.

- Con IoU más estricto, un acierto se convierte a la vez en un nuevo falso y en un nuevo perdido; por eso
  suben las dos curvas de error. Confirma que muchos daños se detectan pero quedan mal localizados.
- **La accuracy por par es constante (0.698)**: "¿hay algún nuevo?" no depende del IoU, porque un acierto
  perdido se vuelve un nuevo falso en el mismo par.
- **Se mantiene IoU 0.3.** Bajar a 0.2 solo gana un daño (el rayón de p52, IoU 0.23) y cambiar el criterio
  después de ver los resultados se puede cuestionar. Para el documento: "con IoU 0.3 el F1 es 0.400; con un
  criterio más permisivo (≤ 0.2) llega a 0.436; la diferencia son daños detectados pero mal localizados".
  El argumento a favor de un criterio más permisivo (la caja de un rayón diagonal es casi todo fondo) pide
  IoU de máscara, no bajar el umbral de cajas.

## 7. Barrido del umbral de confianza de daños (forzado, histéresis 0.3, IoU 0.3)

`docs/resultados_sistema/corrida_final/barrido_umbral/barrido_umbral.md` (corrida nueva, 2026-11-25).

| Umbral | P | R | F1 | TP | FP | FN | Nuevos falsos/par | Pares exactos |
|---|---|---|---|---|---|---|---|---|
| 0.30 | 0.254 | 0.515 | 0.340 | 17 | 50 | 16 | 0.943 | 17 |
| 0.40 | 0.273 | 0.455 | 0.341 | 15 | 40 | 18 | 0.755 | 22 |
| 0.50 | 0.304 | 0.424 | 0.354 | 14 | 32 | 19 | 0.604 | 23 |
| 0.55 | 0.333 | 0.424 | 0.373 | 14 | 28 | 19 | 0.528 | 24 |
| 0.60 | 0.343 | 0.364 | 0.353 | 12 | 23 | 21 | 0.434 | 26 |
| 0.65 | 0.393 | 0.333 | 0.361 | 11 | 17 | 22 | 0.321 | 26 |
| 0.70 | 0.458 | 0.333 | 0.386 | 11 | 13 | 22 | 0.245 | 29 |
| **0.75** | **0.500** | **0.333** | **0.400** | **11** | **11** | **22** | **0.207** | **31** |
| 0.80 | 0.500 | 0.333 | 0.400 | 11 | 11 | 22 | 0.207 | 31 |
| 0.85 | 0.556 | 0.303 | 0.392 | 10 | 8 | 23 | 0.151 | 32 |
| 0.90 | 0.667 | 0.303 | 0.417 | 10 | 5 | 23 | 0.094 | 33 |
| 0.95 | 0.889 | 0.242 | 0.381 | 8 | 1 | 25 | 0.019 | 35 |

- El máximo está en 0.90 (F1 0.417), pero se eligió sobre el mismo lote y la diferencia con 0.75 es un solo
  daño. **Se mantiene 0.75** (confirmado antes con `batch3` como lote de prueba).
- El F1 se queda entre 0.34 y 0.42 en todo el rango: **el umbral mueve el equilibrio entre precisión y
  recall, no el techo**. El techo lo pone M3.

## 8. Barrido de la histéresis (daños 0.75, forzado, IoU 0.3)

`docs/resultados_sistema/corrida_final/barrido_histeresis/barrido_histeresis.md`.

| Histéresis | batch_final F1 (P / R, FP) | Calibración F1 | Prueba (batch3) F1 | Preexistentes bien (todos) |
|---|---|---|---|---|
| sin | 0.349 (0.367 / 0.333, 19) | 0.471 | 0.207 | 2/15 |
| 0.05 | 0.367 (0.562 / 0.273, 7) | 0.462 | 0.261 | 3/15 |
| 0.15 | 0.377 (0.500 / 0.303, 10) | 0.500 | 0.240 | 4/15 |
| 0.20 – 0.30 | **0.400** (0.500 / 0.333, 11) | **0.533** | **0.240** | **4/15** |
| 0.35 | 0.400 (0.500 / 0.333, 11) | 0.533 | 0.240 | 3/15 |
| 0.40 – 0.50 | 0.386 (0.458 / 0.333, 13) | 0.516 | 0.231 | 3/15 |
| 0.70 | 0.367 (0.407 / 0.333, 16) | 0.500 | 0.214 | 2/15 |

- Sin histéresis hay 19 nuevos falsos; con 0.3 bajan a 11 **sin perder ningún acierto**.
- **Se mantiene 0.3** (centro de la meseta 0.20-0.35).

## 9. Pares seleccionados (`test-batch`)

`data/raw/own-data/test-batch/`: 15 pares de `batch_final` donde el sistema sale bien. Sirve para demos y
para la presentación; **no es una medición** (se eligieron por salir bien).

- **6 pares con daño nuevo bien detectado, sin nuevos falsos (7 daños):**

| Par | Vista | Resultado | IoU |
|---|---|---|---|
| p38 | Accent, puerta delantera izq. (batch3, foto real) | rayón y golpe nuevos (el golpe clasificado como rayón) | 0.81 / 0.54 |
| p11 | Ibiza, puerta izq. | rayón nuevo | 0.60 |
| p04 | Duster, puerta der. | golpe nuevo | 0.49 |
| p08 | Ibiza, puerta izq. | golpe nuevo | 0.49 |
| p03 | Duster, puerta der. | cristal roto nuevo (un rayón falso absorbido como preexistente) | 0.90 |
| p07 | Ibiza, frente | faro roto nuevo (un cristal falso absorbido como preexistente) | 0.90 |

- **9 pares sin daños reportados limpios** (verdaderos negativos): p15, p17, p20, p21, p34, p36, p48, p49, p51.

### 9.1 Ejemplo: reporte de M4 de p38 en lenguaje natural

> Las dos fotos muestran la misma vista (103 puntos en común, siluetas coincidentes en 97 %). En la foto de
> devolución aparecen **2 daños nuevos** y ninguno preexistente: un **rayón** largo y horizontal en la
> **puerta delantera izquierda** (`p-02`), bajo la manija (confianza 92 %), y un daño en la **puerta trasera
> izquierda** (`p-05`), junto a la unión con la delantera (confianza 90 %, clasificado como rayón; según el
> ground truth es un golpe). Ninguno requiere revisión manual.

`p-02` y `p-05` son ids de instancia de parte que asigna M2 en cada foto; distinguen las puertas porque la
clase `door` ya no dice lado ni posición.

### 9.2 Excepción demostrativa (NO es salida del sistema)

`docs/resultados_sistema/corrida_final/excepcion_demostrativa/`: golpe marcado **a mano** en la foto B del Tiida trasero
(p31), con el estilo de dibujo del sistema y la leyenda "Ejemplo ilustrativo: daño marcado manualmente, no
detectado por el sistema". **El sistema real no detectó ningún daño en esa foto** (p31 tiene 3 nuevos: un
golpe y dos rayones, los tres perdidos). No presentarla como resultado.

## 10. Lo que NO cambia

- **`docs/entrenamiento/resultados_modelos.csv`** (COCO AP de cada detector en su conjunto de prueba) **no cambia**: los
  modelos son los mismos y p06 no es parte de esos conjuntos.
  - M2 `car_parts/v3_mix`, test de Roboflow: box AP 0.710, mask AP 0.697.
  - M3 `damage/v2`, test de CarDD: box AP 0.528, mask AP 0.508.
- Las gráficas de entrenamiento y de umbral contra mAP de los detectores
  (`avance_entrenamiento_*.png`, `umbral_vs_map_*.png`) tampoco cambian.
- Los resultados de `batch3` (prueba independiente) son idénticos a los ya reportados.

## 11. Limitaciones a declarar

1. **`batch_final` incluye el lote de calibración** (`batch1`, con el que se eligió el umbral 0.75). Es el
   resultado global; la prueba independiente es `batch3` (F1 0.240).
2. **Lotes pequeños**: 33 daños nuevos en total, 19 en `batch3`. Un daño mueve el F1 varios puntos.
3. **Pares semisintéticos**: los daños de `batch1` y `batch3` se agregaron o borraron con IA; los de
   `batch1` son más evidentes que los reales (calibración F1 0.533 contra prueba 0.240).
4. **Comparación forzada**: `view_check` está sin calibrar para pares reales; sin forzar bloquea 9 pares
   válidos.
5. **El IoU de caja castiga los rayones** largos y diagonales; 9 de las 22 pérdidas son "mal localizado".
6. **La etiqueta corregida de p06 se trazó sobre la foto fuera de CVAT**, no con el flujo de etiquetado habitual; conviene
   revisarla (imagen de verificación en el scratchpad de la sesión; regenerable con los polígonos del
   JSON).
7. Semilla fija en el entrenamiento, no reproducible bit a bit (hallazgo (b)).

## 12. Archivos

### En `docs/resultados_sistema/`

| Archivo | Contenido |
|---|---|
| `RESULTADOS_SISTEMA_F1_040.md` | este documento |
| `resultados_sistema.csv` | 32 filas: 3 configuraciones × IoU 0.3/0.5 × 3 subconjuntos + barrido de umbral |
| `iou_vs_metricas_sistema.csv` | métricas contra IoU 0.05-0.95 |
| `iou_vs_metricas_sistema.py` | genera las gráficas de IoU y su CSV |
| `figuras/iou_vs_prf_nuevos.png` | P, R y F1 contra IoU |
| `figuras/iou_vs_errores_nuevos.png` | aciertos, nuevos falsos y perdidos contra IoU |
| `figuras/iou_vs_pares_deteccion.png` | accuracy por par, pares exactos, recall de detección y tipo correcto contra IoU |
| `figuras/umbral_prf_vs_umbral.png` | P, R y F1 contra el umbral de daños |
| `figuras/umbral_errores_vs_umbral.png` | errores contra el umbral de daños |
| `figuras/umbral_precision_recall.png` | curva precisión-recall del umbral |
| `figuras/umbral_f1_por_iou.png` | F1 contra el umbral, IoU 0.3 y 0.5 |
| `../entrenamiento/resultados_modelos.csv` | métricas de los detectores (sin cambios) |

### En `docs/resultados_sistema/corrida_final/` (`pares/` y `excepcion_demostrativa/` fuera de git: 219 MB)

| Ruta | Contenido |
|---|---|
| `pares/<pNN_vista>/m2/` | partes de A y B: JSON, una máscara PNG por parte, imagen con todas las partes |
| `pares/<pNN_vista>/m3/` | reporte de M3 de A y B (daños con parte, solapamiento, `pos_relativa`), máscaras, imagen daños+parte e imagen con todos los daños |
| `pares/<pNN_vista>/m4/` | `reporte_par.json` y `mapa_cambios.png` |
| `pares/<pNN_vista>/par.json` | metadatos de M1, tiempos, verificación de vista |
| `evaluacion/` | `evaluacion.json` / `.md`: métricas y detalle por par (IoU 0.3 y 0.5) |
| `barrido_umbral/` | barrido del umbral de daños con figuras |
| `barrido_histeresis/` | barrido de histéresis por subconjunto |
| `diagnostico/` | causa de cada daño nuevo perdido y recall por tipo |
| `excepcion_demostrativa/` | marca manual ilustrativa (ver 9.2) |
| `correr_final_batch.py`, `barrido_histeresis.py`, `diagnostico.py`, `resultados_sistema.py` | scripts |

### Evaluaciones anteriores actualizadas con el GT corregido

`data/processed/eval/final_force_0.75/`, `final_0.75/` y `final_force_0.3/`: `evaluacion.json` / `.md`
recalculados con las mismas detecciones; versiones previas en `evaluacion.antes_p06.*`.

## 13. Cómo reproducir

Desde la raíz del proyecto, con `venv_cuda`:

```bash
# 1. Sistema completo sobre batch_final, salidas por módulo + evaluación (~2 min en RTX 3050)
./venv_cuda/Scripts/python.exe docs/resultados_sistema/corrida_final/correr_final_batch.py

# 2. Barrido del umbral de daños
./venv_cuda/Scripts/python.exe scripts/sweep_damage_threshold.py data/raw/own-data/batch_final \
    -o docs/resultados_sistema/corrida_final/barrido_umbral --force

# 3. Barrido de histéresis
./venv_cuda/Scripts/python.exe docs/resultados_sistema/corrida_final/barrido_histeresis.py

# 4. Diagnóstico de causas (usa data/processed/eval/final_force_0.75 y final_force_0.3 y el barrido del paso 2)
./venv_cuda/Scripts/python.exe docs/resultados_sistema/corrida_final/diagnostico.py

# 5. Gráficas de IoU y CSV del sistema
./venv_cuda/Scripts/python.exe docs/resultados_sistema/iou_vs_metricas_sistema.py
./venv_cuda/Scripts/python.exe docs/resultados_sistema/corrida_final/resultados_sistema.py
```

## 14. Pendiente

- Actualizar las notas del proyecto (todavía citan F1 0.370 y p06 como pendiente de reetiquetar).
- Actualizar el documento técnico y la presentación con estos números.
- Las salidas viejas de `data/processed/eval/final_umbral_v3mix_force_hist03/`, `final_histeresis/` y
  `final_diagnostico/` conservan el GT anterior; las vigentes están en `docs/resultados_sistema/corrida_final/`.
- ~~Agregar las salidas pesadas al `.gitignore`~~: hecho; en git quedan scripts, `.md`, `.json` y figuras.

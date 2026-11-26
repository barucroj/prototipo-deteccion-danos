# Pruebas de aceptación

## Objetivo
Comprobar, requisito por requisito, que el sistema hace lo que promete el documento técnico (RF01-RF11,
RNF01-RNF10), desde el punto de vista de quien lo usa: entra un par de fotos A/B y sale un reporte.

Esta carpeta solo reúne **evidencia que ya existía** (pruebas automatizadas y mediciones hechas durante el
desarrollo). Donde no hay evidencia, se dice.

## Configuración evaluada
Modelos `car_parts/v3_mix` (partes) y `damage/v2` (daños); umbral de partes 0.7, de daños 0.75, histéresis
0.3, distancias de M4 0.25 / 0.15. Equipo de referencia: laptop con NVIDIA RTX 3050 de 6 GB.

## Matriz de aceptación

| Req. | Criterio de aceptación | Evidencia | Resultado | ¿Cumple? |
|---|---|---|---|---|
| **RF01** Carga del par | Se aceptan dos fotos JPG o PNG | `test_validation.py::test_jpg_and_png_at_minimum_size_pass`; la interfaz solo ofrece `jpg`, `jpeg` y `png` | JPG y PNG pasan | Sí (sin prueba manual en navegador) |
| **RF02** Validación | Se rechaza formato no admitido, archivo dañado y lado menor < 800 px, con un mensaje para el usuario | `test_validation.py` (18 pruebas) | 18/18 pasan | **Sí** |
| **RF03** Preprocesamiento | EXIF corregido; reflejos y CLAHE opcionales y apagados por defecto; sin redimensionar | `test_pipeline.py` (17 pruebas); `par.json` de cada par | 17/17 pasan | **Sí** |
| **RF04** Partes | Partes con máscara, una de 10 clases y confianza | COCO AP de `v3_mix` en el test de Roboflow: **caja 0.710, máscara 0.697**; con umbral 0.7: P 0.925 / R 0.870 / F1 0.896 (114 imágenes de test) | Medido | **Sí** |
| **RF05** Daños | Daños con máscara, uno de 6 tipos y confianza | COCO AP de `damage/v2` en el test de CarDD (374 imágenes): **caja 0.528, máscara 0.508** | Medido | **Sí** (rayón, golpe y fisura son las clases más débiles, ~0.31) |
| **RF06** Asignación a parte | Cada daño se asocia a la parte de mayor solapamiento | `test_assign.py` (15 pruebas); en `batch1`+`batch2`, 49 de 52 daños asignados (94 %) | Medido | **Sí** |
| **RF07** Ubicación relativa | `pos_relativa` normalizada a la caja de la parte | `test_assign.py`; campo presente en todos los reportes | Pasa | **Sí** |
| **RF08** Comparación antes/después | Cada daño queda como nuevo, preexistente o no visible | `test_classify_damages.py` (13 pruebas); evaluación sobre **53 pares etiquetados** (`evidencia/evaluacion.md`) | Daños nuevos: **P 0.500 / R 0.333 / F1 0.400**; por par "¿hay daño nuevo?": accuracy 0.698; lote de prueba independiente (`batch3`, 24 pares reales): F1 0.240 | Funcionalidad **sí**; desempeño limitado por el recall de M3 (ver abajo) |
| **RF09** Reporte | JSON con tipo, parte, ubicación, confianza y estado, más mapa PNG sobre B | `test_report.py`, `test_render.py` (21 pruebas); 53 reportes reales | Pasa | **Sí** |
| **RF10** Visualización | Interfaz web con imágenes, mapa y lista de daños | La interfaz se renderizó con `AppTest` de Streamlit y un resultado real | Sin prueba manual en navegador | **Pendiente** |
| **RF11** Misma vista | Se avisa si A y B no son la misma vista y se puede forzar | `test_view_check.py` (9) y `test_orchestrator.py`; con 12 fotos propias: 12/12 mismas vistas aceptadas y 66/66 vistas o coches distintos rechazados | Pasa | **Sí**; con pares reales bloquea 9 de 53 válidos (umbrales sin calibrar), por eso los resultados se reportan forzados |
| **RNF01** Ejecución local | Ninguna foto sale del equipo | Por diseño: no hay código de red; los modelos se cargan de `models/checkpoints/` | Sin prueba automatizada | Sí, por inspección |
| **RNF02** GPU de 6 GB | El par completo cabe en 6 GB | Medido el 2026-11-10 con fotos de 4000×3000: **pico 2.05 GB asignados / 2.81 GB reservados** | Medido | **Sí** |
| **RNF03** Tiempo | Una inspección ≤ 5 min | Medido: **mediana 3.01 s por par** (4000×3000); inspección de 8 pares ≈ 24 s + carga de modelos | Medido | **Sí** |
| **RNF04** Carga única | Modelos cargados una vez y reutilizados | `PairPipeline` los recibe ya cargados; `st.cache_resource` en la interfaz | Por diseño | Sí |
| **RNF05** Trazabilidad | Cada resultado registra modelo, umbrales y transformaciones | `test_report_records_the_checkpoints`, `test_thresholds_come_from_settings`; campos `modelos`, `umbral_*` y `transformaciones` en cada reporte | Pasa | **Sí** |
| **RNF06** Métricas estándar | COCO AP en test independiente; P/R/F1 contra pares anotados | `evidencia/resultados_modelos.csv`, `evidencia/resultados_sistema.csv` | Hecho | **Sí** |
| **RNF07** Modularidad | Módulos comunicados por estructuras definidas y probados por separado | 42 archivos de pruebas por módulo (`01_unitarias`) | Pasa | **Sí** |
| **RNF08** Pruebas automatizadas | Todo módulo con pruebas pytest | 436 pruebas, 436 pasan | Pasa | **Sí** |
| **RNF09** Usabilidad | Operable sin conocimientos técnicos | Flujo único: cargar A y B → analizar → ver reporte | No evaluado con usuarios | **Pendiente** |
| **RNF10** Entorno reproducible | Versiones fijadas en un único archivo | `requirements-cuda.txt` (torch 2.7.1+cu118, torchvision 0.22.1+cu118, opencv 5.0.0.93, streamlit 1.50.0, …) | Existe | **Sí** |

## Detalle de RF08 (el requisito central)
Ver `evidencia/RESULTADOS_SISTEMA_F1_040.md` y `evidencia/evaluacion.md`.

| Conjunto | Pares | Daños nuevos reales | P | R | F1 | Nuevos falsos por par |
|---|---|---|---|---|---|---|
| `batch_final` (todos) | 53 | 33 | 0.500 | 0.333 | 0.400 | 0.21 |
| Calibración (`batch1`+`batch2`) | 29 | 14 | 0.500 | 0.571 | 0.533 | 0.28 |
| **Prueba independiente (`batch3`)** | 24 | 19 | 0.500 | 0.158 | 0.240 | 0.13 |

- **Tipo correcto entre los daños detectados: 15 de 16.**
- De los 22 daños nuevos perdidos, ninguno se perdió por M2 ni por M4: 9 están mal localizados, 6 tienen
  confianza < 0.75 y 6 (todos rayones) no los ve M3 (`evidencia/diagnostico_perdidos.md`).
- El umbral de daños cambia el equilibrio entre P y R, no el techo: el F1 queda entre 0.34 y 0.42 en todo el
  barrido (`evidencia/barrido_umbral_prf.png`).

## Evidencia
| Archivo | Contenido |
|---|---|
| `evidencia/RESULTADOS_SISTEMA_F1_040.md` | Resultado completo del sistema en 53 pares |
| `evidencia/evaluacion.md` | Métricas y matriz de estados (IoU 0.3 y 0.5) |
| `evidencia/resultados_modelos.csv` | COCO AP de los detectores por época y en test |
| `evidencia/resultados_sistema.csv` | P/R/F1 del sistema por configuración y subconjunto |
| `evidencia/barrido_umbral_prf.png` | P, R y F1 contra el umbral de daños |
| `evidencia/diagnostico_perdidos.md` | Causa de cada daño nuevo perdido |

## Pendiente
RF10 y RNF09 necesitan una prueba manual en el navegador (cargar un par, analizar, ver el reporte) con
capturas de pantalla. No hay una prueba automatizada por requisito: la evidencia está repartida entre
pruebas unitarias y mediciones.

# Pruebas del sistema de detección de daños vehiculares

TT 2027-1-0005, ESCOM-IPN. Sistema que compara dos fotos del mismo vehículo, antes (A) y después (B) de la
renta, y reporta los daños nuevos: M1 preprocesamiento → M2 partes → M3 daños → M4 comparación, con una
interfaz web en Streamlit.

## Dos carpetas

| Carpeta | Qué contiene |
|---|---|
| [`1_con_pruebas_nuevas/`](1_con_pruebas_nuevas/) | **Plan de pruebas completo.** Lo que ya existía más pruebas nuevas: integración y aceptación con los modelos reales, seguridad, expresión regular y estrés. Incluye los hallazgos que encontraron. |
| [`2_solo_existentes/`](2_solo_existentes/) | **Solo lo que ya existía** antes de este plan (pruebas unitarias y mediciones del desarrollo), organizado por tipo de prueba, con sus límites declarados. |

Las dos tienen la misma estructura:

| Subcarpeta | Tipo de prueba | Pregunta que responde |
|---|---|---|
| `01_unitarias/` | Unitarias | ¿Cada función hace lo que debe, aislada? |
| `02_integracion/` | Integración | ¿Los módulos funcionan juntos? |
| `03_aceptacion/` | Aceptación | ¿El sistema cumple cada requisito del documento técnico? |
| `04_estres/` | Estrés | ¿Dónde está el límite del sistema? |
| `05_seguridad/` | Seguridad | ¿Una entrada maliciosa lo rompe? |
| `06_expresion_regular/` | Validación de expresión regular | ¿La regex acepta solo lo que debe? |

Cada subcarpeta tiene un `README.md` con **objetivo, requisitos que cubre, procedimiento (comando para
reproducir), criterio de aceptación, resultado y evidencia**, y una carpeta `evidencia/` con las salidas
reales.

## Resumen de resultados (`1_con_pruebas_nuevas`, 2026-11-26)

| Tipo | Pruebas | Resultado |
|---|---|---|
| Unitarias | 436 | 436 pasan |
| Integración (modelos reales) | 6 nuevas + 13 del orquestador | todas pasan |
| Aceptación (modelos reales) | 17 nuevas, una o más por requisito + prueba manual en navegador | todas pasan; la manual dejó la observación D-4 (corregida); desempeño de RF08 medido en 53 pares: F1 0.400 |
| Estrés | 3 experimentos (tamaño, 106 pares seguidos, inspección) | inspección 58 s de 300 s; 106 pares sin fallas ni fuga; 12 MP usa 2.04 GB de GPU; límite ~30 MP (**hallazgo E-2**) |
| Seguridad | 21 nuevas + prueba sin red | antes 19/21 (**hallazgo S-1**); después de corregir **21/21** |
| Expresión regular | 25 nuevas | antes 22/25 (**hallazgo S-2**); después de corregir **25/25** |
| **Suite completa** | **505** | **505 pasan** en 64 s (`1_con_pruebas_nuevas/01_unitarias/evidencia/pytest_completa.txt`) |

## Hallazgos

| Id | Hallazgo | Gravedad | Estado |
|---|---|---|---|
| S-1 | Un PNG "bomba de descompresión" producía un error interno en vez del mensaje de foto inválida | Baja | **Corregido** (`validation.py`: se captura `DecompressionBombError`) |
| S-2 | La regex de nombres de lote aceptaba `/` y `\` en la vista | Baja | **Corregido** (`ground_truth.py`: vista `([^/\\]+)`) |
| D-4 | En la interfaz, tras cargar archivos inválidos sigue visible el resultado del análisis anterior | Media | **Corregido** (`streamlit_app_v2.py`: el resultado se descarta si cambian las fotos; prueba `test_d4_*`) |
| E-1 | Dos instancias del sistema a la vez agotan la RAM de la laptop (16 GB) | Informativo | Documentado: el uso previsto es una sola instancia |
| E-2 | Con fotos de más de ~30 MP la GPU de 6 GB desborda a la RAM: el par termina, pero tarda 31-76 s | Informativo | Documentado: las fotos del protocolo (12 MP) usan 2 GB |

## Ejecutar todo

```powershell
./venv_cuda/Scripts/python.exe -m pytest -q                       # unitarias + sistema + seguridad + regex
./venv_cuda/Scripts/python.exe scripts/stress_test.py -o docs/pruebas/1_con_pruebas_nuevas/04_estres/evidencia
```

Las pruebas de sistema (`tests/system/`) usan la GPU y los modelos entrenados; si faltan, se saltan solas.

## Trazabilidad: requisito → prueba

| Requisito | Unitaria | Integración | Aceptación | Estrés | Seguridad / regex |
|---|---|---|---|---|---|
| RF01 Carga del par | `test_validation` | `test_command_line_runs_the_whole_chain` | `test_rf01_*` | | |
| RF02 Validación | `test_validation` | | `test_rf02_*` | | `test_malicious_inputs` |
| RF03 Preprocesamiento | `test_pipeline`, `test_pair_size` | `test_m1_output_*` | `test_rf03_*` | | |
| RF04 Partes | `test_class_map*` | `test_m2_parts_*` | `test_rf04_*` + COCO AP | | |
| RF05 Daños | | `test_m3_damages_*` | `test_rf05_*` + COCO AP | | |
| RF06 Asignación | `test_assign` | `test_m3_damages_*` | `test_rf06_rf07_*` | | |
| RF07 Ubicación relativa | `test_assign` | `test_m3_damages_*` | `test_rf06_rf07_*` | | |
| RF08 Comparación | `test_classify_damages` | `test_m4_classifies_*` | `test_rf08_*` + 53 pares | | |
| RF09 Reporte | `test_report`, `test_render` | `test_report_and_change_map_*` | `test_rf09_*` | | |
| RF10 Interfaz | `tests/app` | | `test_rf10_*` + prueba manual (hecha) | | |
| RF11 Misma vista | `test_view_check` | `test_orchestrator` | `test_rf11_*` | | |
| RNF01 Local | | | `test_rnf01_*` | | sin red |
| RNF02 GPU 6 GB | | | | tamaño + resistencia | |
| RNF03 Tiempo | | | `test_rnf03_*` | inspección | |
| RNF04 Carga única | | `test_orchestrator` | `test_rnf04_*` | resistencia | |
| RNF05 Trazabilidad | `test_report` | | `test_rnf05_*` | | |
| RNF06 Métricas | `test_coco_eval`, `test_metrics` | | COCO AP + P/R/F1 | | regex de lotes |
| RNF07 Modularidad | 42 archivos | todas | | | |
| RNF08 Pruebas | 436 | | | | |
| RNF09 Usabilidad | | | prueba manual | | |
| RNF10 Entorno | | | `requirements-cuda.txt` | | |

El reporte formal de este ciclo está en `Reporte_de_Pruebas_TT2027-1-0005.docx` (y `.pdf`).

# Pruebas unitarias

## Objetivo
Verificar que cada función del sistema hace lo que debe, **aislada** del resto: sin modelos entrenados,
con imágenes y reportes pequeños construidos dentro de la prueba. Si una prueba unitaria falla, el error
queda localizado en una sola función.

## Requisitos que cubre
| Requisito | Cómo lo cubre |
|---|---|
| **RNF08** Pruebas automatizadas | Cada módulo tiene pruebas con pytest, ejecutables con un solo comando. |
| **RNF07** Modularidad | Cada módulo se prueba por separado con estructuras de datos definidas. |
| RF02, RF03, RF06, RF07, RF08, RF09, RF11 | Su lógica se prueba función por función (tabla de abajo). |

## Procedimiento
Desde la raíz del proyecto:

```powershell
./venv_cuda/Scripts/python.exe -m pytest -q --junitxml=docs/pruebas/1_con_pruebas_nuevas/01_unitarias/evidencia/pytest_existentes.xml
```

## Criterio de aceptación
El 100 % de las pruebas unitarias pasa.

## Resultado (2026-11-26)
**436 pruebas unitarias, 436 pasan, 0 fallan. Tiempo: 69 s.**

| Módulo | Archivo de pruebas | Pruebas | Qué verifica |
|---|---|---|---|
| **M1** Preprocesamiento | `test_validation.py` | 18 | Formato JPG/PNG decidido por contenido, lado menor ≥ 800 px, archivo inexistente, truncado o que no es imagen, orientación EXIF (RF02) |
| | `test_pipeline.py` | 17 | Carga con EXIF, reflejos y CLAHE opcionales, metadatos de transformaciones, sin redimensionar (RF03) |
| | `test_pair_size.py` | 6 | Igualar la escala del par: se reduce la foto grande y la chica nunca se agranda |
| | `test_specular_removal.py` | 14 | Reducción de reflejos (Shen & Cai) y protección de superficies oscuras |
| | `test_normalization.py`, `test_torch_transform.py`, `test_ap_experiment.py`, `test_denoise.py` | 35 | CLAHE, transform de entrenamiento, experimento de AP y reducción de ruido |
| **M2** Partes | `test_class_map*.py` (3) | 33 | Reducción de clases: fusión izq./der., descartes, ids contiguos |
| | `test_compare_versions.py`, `test_compare_10c.py`, `test_decide_mix.py` | 30 | COCO AP por imagen igual al de pycocotools, bootstrap pareado, regla de adopción del modelo |
| | `test_hitl_dataset.py`, `test_mix_dataset.py` | 25 | Conversión del dataset HITL a COCO y mezcla de datasets |
| **M3** Daños | `test_assign.py` | 15 | Asignación del daño a la parte con mayor solapamiento (mín. 0.5) y posición relativa (RF06, RF07) |
| | `test_analyze.py`, `test_merge.py` | 25 | Reporte JSON por imagen y fusión de daños del mismo tipo |
| **M4** Comparación | `test_match_parts.py` | 10 | Emparejamiento de partes por clase y posición con el método húngaro |
| | `test_classify_damages.py` | 13 | Clasificación nuevo / preexistente / no visible, con histéresis (RF08) |
| | `test_report.py`, `test_render.py` | 21 | Reporte JSON y mapa de cambios PNG (RF09) |
| | `test_view_check.py` | 9 | Verificación de la misma vista con SIFT + RANSAC (RF11) |
| Pipeline compartido de detección | `tests/detection_common/` (10 archivos) | 114 | Dataset COCO, modelo, configuración, COCO AP, augmentation, auditoría de entrenamiento |
| Evaluación | `tests/evaluation/` (5 archivos) | 30 | Ground truth de pares A/B, P/R/F1, barrido de umbral |
| Orquestador | `test_orchestrator.py` | 13 | M1→M4 con modelos falsos |
| Interfaz | `tests/app/` (2 archivos) | 8 | Tablas y textos que muestra Streamlit |
| **Total** | **42 archivos** | **436** | |

Las pruebas nuevas (sistema, seguridad y expresión regular) se documentan en sus carpetas. **Suite completa
con todas ellas, después de corregir S-1 y S-2: 505 pruebas, 505 pasan, 64 s**
(`evidencia/pytest_completa.txt` y `.xml`).

## Evidencia
- `evidencia/pytest_completa.txt` / `.xml`: suite completa (436 unitarias + 23 de sistema + 46 de seguridad
  y regex).
- `evidencia/pytest_existentes.txt`: salida completa de pytest.
- `evidencia/pytest_existentes.xml`: reporte JUnit con el nombre, el resultado y el tiempo de cada prueba.

# Documentación

| Carpeta | Contenido |
|---|---|
| [`entrenamiento/`](entrenamiento/) | Runbook para reentrenar M2 y M3, dataset HITL, etiquetas de los modelos, curvas de entrenamiento y métricas (COCO AP) de los detectores |
| [`resultados_sistema/`](resultados_sistema/) | Resultado del sistema completo en 53 pares (`RESULTADOS_SISTEMA_F1_040.md`), tablas, figuras y scripts de la corrida final (`corrida_final/`) |
| [`pruebas/`](pruebas/) | Plan de pruebas (unitarias, integración, aceptación, estrés, seguridad, expresión regular), evidencia y reporte de pruebas |
| [`presentacion/`](presentacion/) | Scripts que generan el material visual de la presentación (las imágenes no se versionan) |

Las salidas pesadas (`resultados_sistema/corrida_final/pares/`, imágenes de `presentacion/`) se regeneran con
los scripts de cada carpeta y no se versionan.

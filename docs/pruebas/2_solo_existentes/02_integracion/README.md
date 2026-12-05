# Pruebas de integración

## Objetivo
Verificar que los módulos funcionan **juntos**: que la salida de M1 es una entrada válida para M2 y M3, y
que los reportes de M3 son una entrada válida para M4, hasta producir el reporte y el mapa de cambios.

## Requisitos que cubre
| Requisito | Cómo lo cubre |
|---|---|
| **RNF07** Modularidad | Los módulos se comunican con las estructuras de la sección 4.9.2 y se conectan sin adaptadores. |
| **RNF04** Carga única de los modelos | El orquestador recibe los modelos ya cargados y los reutiliza para A, B y los pares siguientes. |
| RF01 a RF09, RF11 | El flujo completo produce cada salida que piden. |

## Qué existe
### a) Orquestador con modelos falsos: `tests/pipeline/test_orchestrator.py` (13 pruebas)
Corre M1 → M2 → M3 → M4 real (validación, asignación, emparejamiento, reporte, mapa) con detectores
**simulados** que devuelven cajas y máscaras fijas. Verifica:

| Prueba | Qué comprueba |
|---|---|
| `test_pair_runs_m1_and_m3_on_both_images` | A y B pasan por M1 y por M2+M3 |
| `test_pair_includes_the_m4_report_and_change_map` | El par termina con el reporte de M4 y el mapa PNG |
| `test_m4_finds_a_new_damage_and_records_the_thresholds` | Un daño solo en B sale como nuevo y los umbrales quedan registrados |
| `test_unrelated_photos_are_blocked_without_classifying` | Fotos de vistas distintas se bloquean (RF11) |
| `test_blocked_pair_can_be_forced_and_every_damage_needs_review` | Se puede forzar y todo queda para revisión |
| `test_forcing_a_comparable_pair_is_not_recorded_as_forced` | Forzar un par válido no se registra como forzado |
| `test_report_records_the_checkpoints` | El reporte guarda qué modelos lo produjeron (RNF05) |
| `test_to_json_is_serializable` | El resultado completo se puede guardar como JSON |
| `test_thresholds_come_from_settings` | Los umbrales de la interfaz llegan a cada módulo |
| `test_low_resolution_is_rejected_before_any_inference` | Una foto inválida se rechaza antes de correr modelos |
| `test_larger_photo_is_reduced_to_the_other_long_side` / `test_equalizing_can_be_turned_off` | Igualar el tamaño del par |
| `test_hysteresis_finds_a_weak_partner_in_a` | La histéresis de M4 recibe las detecciones de apoyo de M3 |

### b) Corrida del sistema completo con los modelos reales sobre 53 pares
`docs/resultados_sistema/corrida_final/correr_final_batch.py` corrió M1→M4 con `car_parts/v3_mix` y `damage/v2` sobre los
53 pares de `batch_final` y guardó la salida **de cada módulo** por par
(`docs/resultados_sistema/corrida_final/pares/<par>/m2`, `m3`, `m4`). Los 53 pares terminaron sin error y cada uno tiene
su reporte de M4 y su mapa de cambios.

## Procedimiento
```powershell
./venv_cuda/Scripts/python.exe -m pytest -v tests/pipeline/test_orchestrator.py
./venv_cuda/Scripts/python.exe docs/resultados_sistema/corrida_final/correr_final_batch.py   # ~2 min en la RTX 3050
```

## Criterio de aceptación
Las 13 pruebas pasan y los 53 pares reales producen `reporte_par.json` y `mapa_cambios.png`.

## Resultado
- 13/13 pruebas del orquestador pasan (incluidas en las 436 de `01_unitarias/evidencia/`).
- 53/53 pares reales completan el flujo.

## Evidencia: ejemplo real (par p38, Accent, puerta delantera izquierda)
`evidencia/ejemplo_p38/` contiene la salida de cada módulo para un par:

| Archivo | Módulo | Contenido |
|---|---|---|
| `par.json` | M1 | Metadatos (tamaño original, transformaciones), tiempos y verificación de vista |
| `m2/A_partes.json`, `m2/B_partes.json`, `m2/*_partes.jpg` | M2 | Partes con clase, confianza y caja; imagen con las máscaras |
| `m3/A.json`, `m3/B.json`, `m3/*_anotada.jpg`, `m3/*_danos.jpg` | M3 | Daños con tipo, confianza, parte asignada, solapamiento y `pos_relativa` |
| `m4/reporte_par.json`, `m4/mapa_cambios.png` | M4 | 2 daños nuevos (rayones en dos puertas), misma vista (103 puntos, solape 0.97) |

Cada archivo usa los ids del anterior: el daño `B-01` de M3 tiene `parte_id` `p-02` de M2, y M4 lo
reporta con `id_b: "B-01"` y `parte_id: "p-02"`.

## Limitación
Las 13 pruebas automatizadas usan modelos falsos. La integración con los modelos reales está demostrada
por la corrida de 53 pares, pero **no hay una prueba automatizada** que la repita.

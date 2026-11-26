# Pruebas de integración

## Objetivo
Verificar que los módulos funcionan **juntos con los modelos reales**: que la salida de M1 es la imagen que
analizan M2 y M3, que los daños de M3 apuntan a partes de M2, que M4 clasifica cada daño de M3 exactamente
una vez y que el flujo completo escribe el reporte y el mapa de cambios.

## Requisitos que cubre
| Requisito | Cómo lo cubre |
|---|---|
| **RNF07** Modularidad | La salida real de cada módulo es una entrada válida para el siguiente. |
| RF01-RF09 | El flujo completo produce cada salida que piden. |

## Qué se prueba
### a) Nuevo: `tests/system/test_integration.py` (6 pruebas, modelos reales)
Corre M1→M2→M3→M4 con `car_parts/v3_mix` y `damage/v2` sobre un par real: **p38** (Accent, puerta
delantera izquierda; foto original de 3024×4032 y su versión editada de 896×1195).

| Prueba | Frontera | Qué comprueba |
|---|---|---|
| `test_m1_output_is_the_image_m2_m3_analyze` | M1 → M2/M3 | El tamaño que reporta M1 es el de la imagen que analizan los detectores (3 canales) |
| `test_m2_parts_have_the_fields_m3_needs` | M2 → M3 | Cada parte trae id, clase, confianza ≥ umbral, caja y área, con una máscara por parte |
| `test_m3_damages_are_assigned_to_m2_parts` | M2 + M3 | Cada daño asignado apunta a una parte que existe, con solapamiento ≥ 0.5 y `pos_relativa` en [0, 1] |
| `test_m4_classifies_every_m3_damage_exactly_once` | M3 → M4 | Cada daño de B aparece una sola vez en el reporte, con un estado válido; los conteos cuadran |
| `test_report_and_change_map_are_written` | M4 → disco | `reporte_par.json` se escribe y se relee igual; el mapa PNG tiene el tamaño de B |
| `test_command_line_runs_the_whole_chain` | Sistema completo | `scripts/analyze_pair.py` en un proceso aparte termina sin error y escribe el reporte y el mapa |

Las pruebas se saltan solas si faltan los checkpoints, las fotos o la GPU, así que la suite sigue corriendo
en cualquier equipo.

### b) Ya existía: `tests/pipeline/test_orchestrator.py` (13 pruebas, modelos falsos)
El mismo flujo con detectores simulados: bloqueo por vista distinta, forzar, umbrales, histéresis,
validación antes de la inferencia. Detalle en `../../2_solo_existentes/02_integracion/README.md`.

### c) Ya existía: corrida real sobre 53 pares
`docs/resultados_sistema/corrida_final/correr_final_batch.py`: los 53 pares de `batch_final` completaron M1→M4 y dejaron
la salida de cada módulo en `docs/resultados_sistema/corrida_final/pares/<par>/`.

## Procedimiento
```powershell
./venv_cuda/Scripts/python.exe -m pytest -v tests/system
```

## Criterio de aceptación
Las 6 pruebas nuevas y las 13 del orquestador pasan.

## Resultado (2026-11-26, RTX 3050 Laptop 6 GB)
**6/6 pruebas de integración pasan** (en la misma corrida que las 17 de aceptación: 23/23 en 61 s).
13/13 del orquestador pasan.

### Hallazgo durante la prueba
En la primera corrida, `test_command_line_runs_the_whole_chain` falló con
`cv2.error: Insufficient memory` dentro de SIFT (verificación de vista). La CLI se lanzó **mientras el
proceso de pytest ya tenía los dos modelos y los resultados de varios pares de 12 MP en memoria**, y entre
los dos procesos se agotó la RAM de la laptop (16 GB). Sola, la CLI pasa. Se ordenó la prueba para que corra
primero. Conclusión: **dos instancias del sistema a la vez no caben en este equipo**. El uso previsto es una
sola instancia, pero queda como límite documentado (ver `04_estres`).

## Evidencia
| Archivo | Contenido |
|---|---|
| `evidencia/sistema.txt` | Salida de pytest (23 pruebas de sistema, con tiempos) |
| `evidencia/sistema.xml` | Reporte JUnit |
| `evidencia/ejemplo_p38/` | Salida real de cada módulo para p38 (M1 `par.json`, M2 partes, M3 daños, M4 reporte y mapa) |

En el ejemplo, cada archivo usa los ids del anterior: el daño `B-01` de M3 tiene `parte_id` `p-02` de M2, y
M4 lo reporta como **nuevo** con `id_b: "B-01"` y `parte_id: "p-02"`.

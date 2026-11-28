# Pruebas de aceptación

## Objetivo
Comprobar, requisito por requisito, que el sistema hace lo que promete el documento técnico (RF01-RF11,
RNF01-RNF10), usándolo como lo usaría el personal de la arrendadora: entra un par de fotos A/B y sale un
reporte.

Hay dos niveles de evidencia:
1. **Pruebas automatizadas de aceptación** (`tests/system/test_acceptance.py`, nuevas): corren el sistema
   real con los modelos entrenados y verifican lo que promete cada requisito.
2. **Evaluación de desempeño** sobre 53 pares etiquetados a mano: mide *qué tan bien* se cumple RF08, que es
   el objetivo del sistema.

## Configuración evaluada
Modelos `car_parts/v3_mix` (partes) y `damage/v2` (daños); umbral de partes 0.7, de daños 0.75, histéresis
0.3, distancias de M4 0.25 / 0.15. Equipo de referencia: laptop con NVIDIA RTX 3050 de 6 GB y 16 GB de RAM.

Pares usados por las pruebas automatizadas (de `batch_final`):
- **p38**: Accent, puerta delantera izquierda; B tiene 2 daños nuevos que el sistema encuentra.
- **p15**: puerta trasera izquierda; sin daños nuevos y el sistema no reporta ninguno.

## Procedimiento
```powershell
./venv_cuda/Scripts/python.exe -m pytest -v tests/system/test_acceptance.py
```

## Resultado: 17/17 pruebas de aceptación pasan (2026-11-26, 61 s junto con las de integración)

| Req. | Criterio de aceptación | Prueba automatizada (nueva) | Resultado | ¿Cumple? |
|---|---|---|---|---|
| **RF01** Carga del par | Se acepta un par JPG + PNG | `test_rf01_accepts_a_jpg_and_png_pair`: A en JPG, B convertida a PNG | Pasa; M1 registra `JPG` y `PNG` | **Sí** |
| **RF02** Validación | Foto < 800 px, archivo que no es imagen y formato no admitido se rechazan con un mensaje que nombra el archivo | `test_rf02_invalid_photo_is_reported_to_the_user` (3 casos: `resolucion`, `ilegible`, `formato`) | 3/3 pasan | **Sí** |
| **RF03** Preprocesamiento | EXIF corregido; reflejos y CLAHE apagados por defecto | `test_rf03_*`: foto con EXIF "rotar 90°" → ancho y alto intercambiados, paso `orientacion_exif` registrado, sin `reflejos_especulares` ni `clahe` | Pasa | **Sí** |
| **RF04** Partes | Partes de las 10 clases, con máscara y confianza | `test_rf04_*` | Pasa | **Sí** |
| **RF05** Daños | Daños de los 6 tipos, con máscara, área y confianza | `test_rf05_*` | Pasa | **Sí** |
| **RF06/RF07** Parte y ubicación | Daño asignado a una parte, con `pos_relativa` en [0, 1] | `test_rf06_rf07_*` | Pasa | **Sí** |
| **RF08** Comparación | Un daño nuevo sale como nuevo; un par sin cambios no reporta nuevos | `test_rf08_new_damage_is_reported_as_new` (p38) y `test_rf08_pair_without_changes_reports_no_new_damage` (p15) | 2/2 pasan | **Sí** (desempeño abajo) |
| **RF09** Reporte | JSON con tipo, parte, ubicación, confianza y estado, más el mapa PNG | `test_rf09_*` | Pasa | **Sí** |
| **RF10** Interfaz web | La interfaz arranca y se muestra sin errores | `test_rf10_web_interface_starts_without_errors` (AppTest de Streamlit sobre `streamlit_app_v2.py`) + prueba manual en navegador (abajo) | Pasa | **Sí** (D-4 corregido) |
| **RF11** Misma vista | Dos vistas distintas se bloquean sin clasificar; al forzar, todo queda para revisión | `test_rf11_*`: A de p38 contra B de p15 | Pasa | **Sí** |
| **RNF01** Ejecución local | El análisis no usa la red | `test_rnf01_*`: sockets bloqueados durante un par completo | Pasa | **Sí** |
| **RNF02** GPU de 6 GB | El par cabe en 6 GB | Prueba de estrés (`04_estres`): foto del protocolo de 12 MP | Pico 2.04 GB reservados; cabe hasta ~27 MP | **Sí** |
| **RNF03** Tiempo | Inspección ≤ 5 min | `test_rnf03_*` (un par < 30 s) + prueba de estrés: carga de modelos + 8 pares desde el arranque | 58.2 s de 300 s | **Sí** |
| **RNF04** Carga única | Los modelos no se vuelven a cargar entre pares | `test_rnf04_*`: `load_checkpoint` bloqueado mientras se analizan 2 pares; los modelos son los mismos objetos | Pasa | **Sí** |
| **RNF05** Trazabilidad | Modelos, umbrales y transformaciones en cada resultado | `test_rnf05_*` | Pasa | **Sí** |
| **RNF06** Métricas estándar | COCO AP en test; P/R/F1 en pares anotados | Evaluación (abajo) y `evidencia/resultados_modelos.csv` | Hecho | **Sí** |
| **RNF07** Modularidad | Módulos probados por separado y juntos | `01_unitarias` + `02_integracion` | Pasa | **Sí** |
| **RNF08** Pruebas automatizadas | Todo módulo con pytest | 436 unitarias + 23 de sistema + 46 de seguridad y regex | Ver `../README.md` | **Sí** |
| **RNF09** Usabilidad | Operable sin conocimientos técnicos | Flujo único verificado en la prueba manual; sin evaluación con usuarios | No evaluado con usuarios | **Pendiente** |
| **RNF10** Entorno reproducible | Versiones fijadas en un único archivo | `requirements-cuda.txt` (torch 2.7.1+cu118, torchvision 0.22.1+cu118, opencv 5.0.0.93, streamlit 1.50.0, …) | Existe | **Sí** |

## Desempeño (RF04, RF05, RF08)

### Detectores, en conjuntos de prueba independientes (COCO AP)
| Módulo | Modelo | Conjunto de prueba | AP caja | AP máscara |
|---|---|---|---|---|
| M2 partes | `car_parts/v3_mix` | Roboflow, 16 imágenes | 0.710 | 0.697 |
| M3 daños | `damage/v2` | CarDD, 374 imágenes | 0.528 | 0.508 |

### Sistema completo: daños nuevos (IoU ≥ 0.3, comparación forzada)
| Conjunto | Pares | Daños nuevos reales | P | R | F1 | Nuevos falsos por par |
|---|---|---|---|---|---|---|
| `batch_final` (todos) | 53 | 33 | 0.500 | 0.333 | 0.400 | 0.21 |
| Calibración (`batch1`+`batch2`) | 29 | 14 | 0.500 | 0.571 | 0.533 | 0.28 |
| **Prueba independiente (`batch3`, fotos reales)** | 24 | 19 | 0.500 | 0.158 | 0.240 | 0.13 |

- Por par, "¿B tiene un daño nuevo?": accuracy 0.698 (53 pares).
- Tipo correcto entre los daños detectados: 15 de 16.
- De los 22 nuevos perdidos, ninguno se debe a M2 ni a M4: 9 están mal localizados, 6 tienen confianza
  < 0.75 y 6 rayones no los ve M3 (`evidencia/diagnostico_perdidos.md`). **El límite del sistema es el
  recall de M3 en rayones reales.**

## Prueba manual en navegador (RF10), 26-nov-2026
`./venv_cuda/Scripts/python.exe -m streamlit run src/app/streamlit_app_v2.py`

| Paso | Resultado esperado | Resultado | Captura |
|---|---|---|---|
| Cargar p38 A y B y pulsar "Analizar" | Veredicto con 2 daños nuevos, A y B lado a lado, daños dibujados sobre B, tabla con estado, tipo, parte y confianza | **Pasa**: "2 daño(s) nuevo(s) en la devolución"; rayón en puerta (0.92) y rayón en puerta (0.90), ninguno a revisar | `capturas/Screenshot 2026-11-26 110538.png` |
| Cargar como A y B un archivo de texto renombrado a `.jpg` | Rechazo sin analizar | **Pasa**: el cargador muestra "text/plain files are not allowed" y "Analizar" queda deshabilitado | `capturas/Screenshot 2026-11-26 110833.png` |

**Observación D-4 (defecto, severidad media, corregido):** con los archivos inválidos cargados, la página sigue
mostrando el resultado del análisis anterior ("2 daño(s) nuevo(s)…"). Un usuario podría tomarlo como el
resultado de los archivos nuevos. Corrección sugerida: borrar el resultado guardado cuando cambian las fotos.

**Corrección (26-nov-2026):** el resultado se guarda junto con la identidad de las dos fotos que lo produjeron
(`uploads_key` en `src/app/view.py`); si cualquiera de las dos cambia, se quita o el cargador la rechaza, la
interfaz descarta el resultado (`discard_result` en `streamlit_app_v2.py`). Se sube la severidad a media: en un
reporte de daños, mostrar el resultado de otras fotos puede atribuir daños al cliente equivocado. Pruebas:
`tests/app/test_streamlit_app_v2.py::test_d4_previous_result_is_not_shown_when_the_photos_change` (AppTest; falla
sin la corrección) y `tests/app/test_view.py::test_uploads_key_identifies_the_pair_and_needs_both_photos`.
Suite completa después de corregir: 507 pasan.

## Evidencia
| Archivo | Contenido |
|---|---|
| `evidencia/sistema.txt`, `evidencia/sistema.xml` | Salida de las 23 pruebas de sistema (17 de aceptación + 6 de integración) |
| `evidencia/RESULTADOS_SISTEMA_F1_040.md` | Resultado completo del sistema en 53 pares |
| `evidencia/evaluacion.md` | Métricas y matriz de estados (IoU 0.3 y 0.5) |
| `evidencia/resultados_modelos.csv` | COCO AP de los detectores |
| `evidencia/resultados_sistema.csv` | P/R/F1 del sistema por configuración y subconjunto |
| `evidencia/barrido_umbral_prf.png` | P, R y F1 contra el umbral de daños |
| `evidencia/diagnostico_perdidos.md` | Causa de cada daño nuevo perdido |
| `evidencia/capturas/` | Capturas de la prueba manual en navegador |

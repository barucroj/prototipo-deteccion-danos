# Pruebas de estrés

## Objetivo
Llevar el sistema más allá del uso normal para saber dónde está su límite: fotos mucho más grandes que las del
protocolo, muchos pares seguidos sin reiniciar y una inspección completa desde el arranque.

No aplica la carga concurrente (muchos usuarios a la vez): el prototipo es de un solo usuario en una laptop.

## Requisitos que cubre
| Requisito | Qué se mide |
|---|---|
| **RNF02** GPU de 6 GB | Pico de memoria de GPU según el tamaño de la foto |
| **RNF03** Inspección ≤ 5 min | Carga de modelos + 8 pares, desde el arranque |
| **RNF04** Carga única | 106 pares con los mismos modelos cargados, sin fugas ni degradación |

## Equipo
Laptop con NVIDIA GeForce RTX 3050 6 GB Laptop (driver 595.79, CUDA 11.8), 16 GB de RAM, Windows 11.
Configuración del sistema: la oficial (umbral de daños 0.75, histéresis 0.3, igualar tamaño del par, comparación
forzada).

## Procedimiento
Script nuevo `scripts/stress_test.py`, que carga los modelos **una sola vez** y corre tres experimentos:

```powershell
./venv_cuda/Scripts/python.exe scripts/stress_test.py -o docs/pruebas/1_con_pruebas_nuevas/04_estres/evidencia
```

1. **Inspección**: arranque en frío, carga de los dos modelos y 8 pares de `batch_final`.
2. **Tamaño**: una foto real (p38 B, 3024×4032) escalada a 1.3, 3, 6.8, 12.2, 27, 48 y 75 megapíxeles,
   usada como A y B.
3. **Resistencia**: 106 pares seguidos (dos vueltas a los 53 de `batch_final`), midiendo tiempo y memoria
   después de cada par.

## Criterios de aceptación
- Las fotos del protocolo (hasta 12 MP, 4000×3000) caben en los 6 GB de la GPU (RNF02).
- Una inspección completa, con la carga de modelos, tarda ≤ 300 s (RNF03).
- En 106 pares seguidos: ninguna falla, la memoria de GPU no crece y el tiempo no se degrada.

## Resultados (2026-11-26)

### 1. Inspección completa: **58.2 s ≤ 300 s → cumple RNF03**
Carga de los dos modelos 6.7 s + 8 pares 51.5 s, desde el arranque en frío.

### 2. Tamaño de imagen (`evidencia/estres_tamano.png`, `evidencia/tamano.csv`)

| Foto (px) | MP | ¿Termina? | Segundos | GPU pico asignada (GB) | GPU pico reservada (GB) |
|---|---|---|---|---|---|
| 1000×1333 | 1.3 | sí | 6.4 | 0.76 | 1.97 |
| 1500×2000 | 3.0 | sí | 5.8 | 0.78 | 1.37 |
| 2250×3000 | 6.8 | sí | 5.0 | 1.11 | 1.71 |
| **3024×4032 (foto del protocolo)** | **12.2** | **sí** | **5.5** | **1.48** | **2.04** |
| 4500×6000 | 27.0 | sí | 16.4 | 3.15 | 5.05 |
| 6000×8000 | 48.0 | sí, **desbordando a la RAM** | 30.8 | 4.91 | **8.47** |
| 7500×10000 | 75.0 | sí, **desbordando a la RAM** | 75.7 | 7.42 | **10.21** |

- **RNF02 cumple** para las fotos del protocolo: 12 MP usan 2.04 GB de los 6 GB. Hasta 27 MP aún caben (5.05 GB).
- **Límite encontrado (hallazgo E-2):** a partir de ~30 MP la memoria pedida supera los 6 GB físicos. El
  sistema **no falla**: el driver de NVIDIA en Windows (≥ 536, "CUDA Sysmem Fallback") desborda a la RAM
  del sistema, por eso aparecen 8.47 y 10.21 GB "reservados" en una GPU de 6 GB. El costo es la velocidad:
  75 MP tarda 75.7 s, unas 14 veces más que 12 MP. En Linux, o con ese desbordamiento desactivado, el mismo
  caso terminaría en `CUDA out of memory`.
- Los primeros tamaños tardan ~5-6 s aunque son pequeños: cada tamaño nuevo de imagen es una forma de entrada
  nueva para la GPU (arranque en frío por forma; causa probable, no verificada). En resistencia, con tamaños
  repetidos, un par tarda ~1.5 s.

### 3. Resistencia: 106 pares seguidos (`evidencia/estres_resistencia.png`, `evidencia/resistencia.csv`)

| Medida | Resultado |
|---|---|
| Pares con error | **0 de 106** |
| Memoria de GPU asignada después de cada par | **0.355 GB en los 106 pares, sin variación** → sin fuga |
| Tiempo por par, 1.ª vuelta (53 pares) | mediana 1.51 s |
| Tiempo por par, 2.ª vuelta (los mismos 53) | mediana 1.46 s → **sin degradación** |
| Tiempo por par, global | mediana 1.47 s, p95 4.78 s, máximo 9.45 s |
| Pico de GPU reservada en toda la corrida | 2.84 GB |

Los ~8 primeros pares tardan 4.7-9.4 s: arranque en frío (primera lectura de cada foto del disco y primeras
formas de entrada). Desde el par 9 el tiempo se estabiliza en 1-2 s y no vuelve a subir.

> Nota de método: la "RAM del proceso" (tercer panel) es el *working set* de Windows, que el sistema
> operativo recorta. Sirve para ver que no crece, pero no mide la RAM total usada (≈ 0.15 GB es solo lo que
> está residente en ese momento).

### Hallazgo E-1 (de la prueba de integración): dos instancias a la vez
Una segunda instancia del sistema (la CLI) lanzada **mientras** otro proceso tenía los modelos y varios
resultados de 12 MP en memoria se quedó sin RAM en la verificación de vista (`cv2.error: Insufficient
memory`). Sola, termina sin problema. El uso previsto es una sola instancia; queda como límite del equipo.

## Conclusiones
| Requisito | Resultado | ¿Cumple? |
|---|---|---|
| RNF02 | 2.04 GB con la foto del protocolo; cabe hasta ~27 MP | **Sí** |
| RNF03 | Inspección de 8 pares desde el arranque: 58.2 s de 300 s | **Sí** |
| RNF04 | 106 pares con los mismos modelos, 0 fallas, memoria de GPU constante | **Sí** |

**Recomendación:** limitar el lado largo de las fotos (por ejemplo, a 6000 px) antes de M2/M3 evitaría el
desbordamiento a la RAM con fotos de cámaras de más de 30 MP. No se implementó: las fotos del protocolo
(12 MP) quedan muy por debajo del límite.

## Evidencia
| Archivo | Contenido |
|---|---|
| `evidencia/resumen.md`, `evidencia/resumen.json` | Resumen generado por el script |
| `evidencia/tamano.csv` | Una fila por tamaño: tiempo, GPU asignada y reservada, RAM, error |
| `evidencia/resistencia.csv` | Una fila por par (106): par, tiempo, GPU, RAM, daños, error |
| `evidencia/estres_tamano.png` | Tiempo y pico de GPU contra megapíxeles, con la línea de 6 GB |
| `evidencia/estres_resistencia.png` | Tiempo, GPU y RAM de cada uno de los 106 pares |
| `evidencia/estres.txt` | Salida de la consola durante la corrida |

# Pruebas de estrés

## Objetivo
Llevar el sistema más allá del uso normal para saber dónde está su límite: fotos más grandes que las del
protocolo, muchos pares seguidos y memoria al límite de la GPU de 6 GB.

## Requisitos que cubre
**RNF02** (GPU de 6 GB) y **RNF03** (inspección completa en ≤ 5 minutos).

## Qué existe
No hay una prueba de estrés como tal. Hay **mediciones de carga máxima** hechas durante el desarrollo con la
foto más grande del protocolo (4000×3000 px, 12 MP) en la RTX 3050 Laptop de 6 GB:

| Fecha | Qué se midió | Resultado |
|---|---|---|
| 2026-10-30 | Par completo M1→M4 con `car_parts/v2` (modelo anterior), 4 corridas | Mediana ~5 s por par; **pico 5.5 GB asignados / 6.5 GB reservados**: al límite de RNF02 |
| **2026-11-10** | Par completo con **`car_parts/v3_mix`** (vigente), calentamiento + 4 corridas | **Mediana 3.01 s (2.88-3.03); pico 2.05 GB asignados / 2.81 GB reservados** |
| 2026-11-10 | El mismo par con `car_parts/v2`, misma corrida | 3.87 s; 5.42 / 6.42 GB (reproduce la medición anterior) |
| Notebook de M2 | Solo el detector de partes v2, 4000×3000 | Modelo ~265 ms; copia de máscaras 250-370 ms (90-1100 ms); pico 4.07 GB |
| Notebook de M3 | Solo el detector de daños, 4000×3000 | Mediana ~810 ms, muy variable (260-2980 ms); pico 2.72 GB |

Hallazgo de esas mediciones: con el modelo anterior el par apenas cabía en la GPU. El cambio a `v3_mix`
redujo el pico de memoria a menos de la mitad.

## Resultado frente a los requisitos
- **RNF02:** con el modelo vigente, el pico (2.81 GB reservados) deja más de 3 GB libres. **Cumple.**
- **RNF03:** 3 s por par; una inspección de 8 pares tarda ~24 s más la carga de los modelos. **Cumple** con
  mucho margen.

## Lo que no se probó
- Fotos **más grandes** que 4000×3000: no se sabe dónde se acaba la memoria.
- **Muchos pares seguidos**: no se comprobó si la memoria crece con cada par (fuga) ni si el tiempo se degrada.
- Las mediciones están en las notas del proyecto, no en archivos de evidencia
  propios.

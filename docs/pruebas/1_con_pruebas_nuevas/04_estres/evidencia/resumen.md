# Resultados de la prueba de estrés

Equipo: NVIDIA GeForce RTX 3050 6GB Laptop GPU (6.0 GB), RAM 15.6 GB. Fecha: 2026-11-26 10:52.

Carga de los dos modelos: 6.7 s.

## 1. Tamaño de imagen

| Foto (px) | MP | Resultado | Segundos | GPU pico asignada (GB) | GPU pico reservada (GB) | RAM proceso (GB) | Error |
|---|---|---|---|---|---|---|---|
| 1000×1333 | 1.3 | ok | 6.39 | 0.76 | 1.97 | 1.07 |  |
| 1500×2000 | 3.0 | ok | 5.76 | 0.78 | 1.37 | 1.1 |  |
| 2250×3000 | 6.8 | ok | 5.01 | 1.11 | 1.71 | 1.14 |  |
| 3024×4032 | 12.2 | ok | 5.47 | 1.48 | 2.04 | 1.26 |  |
| 4500×6000 | 27.0 | ok | 16.39 | 3.15 | 5.05 | 0.53 |  |
| 6000×8000 | 48.0 | ok | 30.77 | 4.91 | 8.47 | 2.23 |  |
| 7500×10000 | 75.0 | ok | 75.71 | 7.42 | 10.21 | 0.54 |  |

## 2. Resistencia (106 pares seguidos)

| Medida | Primeros 10 pares | Últimos 10 pares |
|---|---|---|
| Segundos por par (media) | 5.387 | 1.534 |
| GPU asignada (GB) | 0.355 | 0.355 |
| RAM del proceso (GB) | 0.178 | 0.154 |

Fallas: 0. Tiempo por par: mediana 1.47 s, p95 4.78 s, máximo 9.45 s. Pico de GPU reservada en toda la corrida: 2.842 GB.

## 3. Inspección (RNF03: ≤ 300 s)

Carga de modelos + 8 pares: **58.2 s** → cumple.

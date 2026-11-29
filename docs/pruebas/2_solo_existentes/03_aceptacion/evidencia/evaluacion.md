# Evaluación A/B: C:\Users\barucroj\Desktop\IPN\TTR\Code\prototipo-deteccion-danos\data\raw\own-data\batch_final

- Pares: 53 (bloqueados por la verificación de vista: 0); forzados: sí
- Umbrales: partes 0.7, daños 0.75, distancia de partes 0.25, distancia de daños 0.15, histéresis 0.3

## IoU ≥ 0.3 (principal)

### Daños nuevos

| Precision | Recall | F1 | Nuevos reales | TP | FP | FN | Nuevos falsos por par |
|---|---|---|---|---|---|---|---|
| 0.500 | 0.333 | 0.400 | 33 | 11 | 11 | 22 | 0.207 |

FP = 11 detecciones sin daño real + 0 daños reales preexistentes o no visibles marcados como nuevos.

### Por par: ¿B tiene un daño nuevo?

- Accuracy: 0.698 (TP 12, FP 6, FN 10, TN 25; 22 pares con nuevo, 31 sin nuevo)
- Pares exactos (todos los nuevos encontrados y ningún nuevo falso): 31/53

### Informativo

- Daños reales: 49; detectados: 16 (recall de detección 0.327)
- Detecciones falsas: 43 (0.811 por par); marcadas como nuevo: 11
- Tipo correcto entre los detectados: 15/16

Matriz (filas: estado real; columnas: estado asignado):

| real \ asignado | nuevo | preexistente | no_visible | emparejado_mal | sin_clasificar | no_detectado |
|---|---|---|---|---|---|---|
| nuevo | 11 | 1 | 0 | 0 | 0 | 21 |
| preexistente | 0 | 4 | 0 | 0 | 0 | 11 |
| no_visible | 0 | 0 | 0 | 0 | 0 | 1 |
| (falso) | 11 | 29 | 3 | — | 0 | — |

## IoU ≥ 0.5

### Daños nuevos

| Precision | Recall | F1 | Nuevos reales | TP | FP | FN | Nuevos falsos por par |
|---|---|---|---|---|---|---|---|
| 0.364 | 0.242 | 0.291 | 33 | 8 | 14 | 25 | 0.264 |

FP = 14 detecciones sin daño real + 0 daños reales preexistentes o no visibles marcados como nuevos.

### Por par: ¿B tiene un daño nuevo?

- Accuracy: 0.698 (TP 12, FP 6, FN 10, TN 25; 22 pares con nuevo, 31 sin nuevo)
- Pares exactos (todos los nuevos encontrados y ningún nuevo falso): 29/53

### Informativo

- Daños reales: 49; detectados: 12 (recall de detección 0.245)
- Detecciones falsas: 47 (0.887 por par); marcadas como nuevo: 14
- Tipo correcto entre los detectados: 11/12

Matriz (filas: estado real; columnas: estado asignado):

| real \ asignado | nuevo | preexistente | no_visible | emparejado_mal | sin_clasificar | no_detectado |
|---|---|---|---|---|---|---|
| nuevo | 8 | 0 | 0 | 0 | 0 | 25 |
| preexistente | 0 | 4 | 0 | 0 | 0 | 11 |
| no_visible | 0 | 0 | 0 | 0 | 0 | 1 |
| (falso) | 14 | 30 | 3 | — | 0 | — |

## Detalle por par

| Par | Vista | Comparado | Daños reales | Asignados (real → asignado, IoU B) | Falsos |
|---|---|---|---|---|---|
| p01 | b1-duster-front | sí | 2 | scratch: nuevo → no_detectado; scratch: nuevo → nuevo (0.301) | lamp broken 0.77 → preexistente, glass shatter 0.73 → preexistente |
| p02 | b1-duster-right-back | sí | 1 | glass shatter: nuevo → no_detectado | — |
| p03 | b1-duster-right-door1 | sí | 1 | glass shatter: nuevo → nuevo (0.896) | scratch 0.96 → preexistente |
| p04 | b1-duster-right-door2 | sí | 1 | dent: nuevo → nuevo (0.487) | — |
| p05 | b1-duster-right-front | sí | 1 | scratch: nuevo → no_detectado | — |
| p06 | b1-ibiza-back | sí | 2 | lamp broken: nuevo → nuevo (0.818); crack: nuevo → no_detectado | — |
| p07 | b1-ibiza-front | sí | 1 | lamp broken: nuevo → nuevo (0.897) | glass shatter 0.99 → preexistente |
| p08 | b1-ibiza-left-door | sí | 1 | dent: nuevo → nuevo (0.493) | — |
| p09 | b1-ibiza-right-back | sí | 1 | dent: nuevo → no_detectado | — |
| p10 | b1-ibiza-right-back | sí | 2 | dent: nuevo → nuevo (0.754); scratch: nuevo → no_detectado | — |
| p11 | b1-ibiza-left-door | sí | 1 | scratch: nuevo → nuevo (0.597) | — |
| p12 | b2-chevy-left-door | sí | 0 | — | scratch 0.92 → preexistente |
| p13 | b2-chevy-left-front | sí | 0 | — | scratch 0.89 → nuevo |
| p14 | b2-chevy-left-back | sí | 0 | — | — |
| p15 | b2-gris-left-back | sí | 0 | — | — |
| p16 | b2-gris-left-doors | sí | 0 | — | — |
| p17 | b2-gris-left-front | sí | 0 | — | — |
| p18 | b2-gris-left-door | sí | 0 | — | scratch 0.83 → nuevo, scratch 0.82 → nuevo |
| p19 | b2-versa-left | sí | 0 | — | — |
| p20 | b2-corolla-left | sí | 0 | — | — |
| p21 | b2-suv-left-door | sí | 0 | — | — |
| p22 | b2-buick-left-front | sí | 1 | dent: preexistente → no_detectado | scratch 0.99 → preexistente, lamp broken 0.60 → preexistente, scratch 0.91 → no_visible |
| p23 | b2-plata-left-door | sí | 1 | dent: no_visible → no_detectado | — |
| p24 | b2-negro-left-back | sí | 1 | dent: preexistente → no_detectado | — |
| p25 | b2-blanco-left-door | sí | 1 | scratch: preexistente → preexistente (0.584) | scratch 0.97 → preexistente, dent 0.94 → nuevo, scratch 0.92 → preexistente, scratch 0.88 → nuevo, scratch 0.85 → nuevo, scratch 0.40 → preexistente |
| p26 | b2-negro-left-back | sí | 1 | dent: preexistente → no_detectado | scratch 0.76 → preexistente |
| p27 | b2-gris-left-front | sí | 0 | — | scratch 0.96 → preexistente, scratch 0.96 → preexistente, tire flat 0.85 → preexistente |
| p28 | b2-buick-left-front | sí | 1 | dent: preexistente → preexistente (0.595) | scratch 0.99 → preexistente, crack 0.94 → preexistente, scratch 0.82 → nuevo |
| p29 | b2-gris-left-door | sí | 1 | glass shatter: preexistente → preexistente (0.953) | scratch 0.96 → nuevo, scratch 0.90 → preexistente, scratch 0.88 → preexistente |
| p30 | b3-jetta-right-front | sí | 1 | dent: nuevo → preexistente (0.322) | tire flat 0.99 → preexistente |
| p31 | b3-tiida-back | sí | 3 | dent: nuevo → no_detectado; scratch: nuevo → no_detectado; scratch: nuevo → no_detectado | — |
| p32 | b3-tiida-right-back | sí | 1 | scratch: nuevo → no_detectado | scratch 0.98 → preexistente, tire flat 0.58 → preexistente |
| p33 | b3-tiida-right-back-door | sí | 1 | scratch: preexistente → no_detectado | — |
| p34 | b3-tiida-right-front-door | sí | 0 | — | — |
| p35 | b3-tiida-right-front | sí | 1 | scratch: nuevo → no_detectado | tire flat 0.84 → preexistente |
| p36 | b3-tiida-front | sí | 0 | — | — |
| p37 | b3-accent-left-front | sí | 0 | — | dent 0.93 → nuevo |
| p38 | b3-accent-left-front-door | sí | 2 | scratch: nuevo → nuevo (0.807); dent: nuevo → nuevo (0.544) | — |
| p39 | b3-accent-left-back-door | sí | 2 | scratch: preexistente → no_detectado; scratch: preexistente → no_detectado | scratch 0.99 → preexistente, scratch 0.97 → preexistente |
| p40 | b3-accent-left-back | sí | 1 | scratch: preexistente → no_detectado | scratch 0.92 → preexistente |
| p41 | b3-infiniti-back | sí | 1 | scratch: nuevo → no_detectado | crack 0.93 → preexistente |
| p42 | b3-infiniti-right-back | sí | 1 | scratch: preexistente → no_detectado | — |
| p43 | b3-infiniti-right-back-door | sí | 2 | scratch: nuevo → no_detectado; scratch: nuevo → no_detectado | — |
| p44 | b3-infiniti-right-front-door | sí | 1 | scratch: nuevo → no_detectado | — |
| p45 | b3-infiniti-right-front1 | sí | 2 | scratch: nuevo → nuevo (0.783); lamp broken: nuevo → no_detectado | crack 0.84 → no_visible |
| p46 | b3-infiniti-right-front2 | sí | 0 | — | scratch 0.92 → no_visible |
| p47 | b3-infiniti-front | sí | 4 | lamp broken: preexistente → no_detectado; scratch: preexistente → no_detectado; scratch: preexistente → preexistente (0.903); scratch: preexistente → no_detectado | glass shatter 0.95 → preexistente, scratch 0.82 → preexistente |
| p48 | b3-focus-left-back | sí | 0 | — | — |
| p49 | b3-focus-left-back-door | sí | 0 | — | — |
| p50 | b3-focus-left-front-door | sí | 0 | — | — |
| p51 | b3-focus-left-front | sí | 0 | — | — |
| p52 | b3-sentra-back | sí | 4 | scratch: nuevo → no_detectado; scratch: nuevo → no_detectado; scratch: nuevo → no_detectado; scratch: nuevo → no_detectado | glass shatter 0.84 → preexistente, scratch 0.83 → nuevo |
| p53 | b3-jeep-back | sí | 1 | crack: nuevo → no_detectado | scratch 0.81 → nuevo |

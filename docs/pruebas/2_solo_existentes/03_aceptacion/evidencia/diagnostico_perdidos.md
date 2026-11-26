# Diagnóstico de batch_final (53 pares, 33 daños nuevos)

v3_mix, histéresis 0.3, comparación forzada, IoU ≥ 0.3. Causa de cada daño nuevo con umbral 0.75.

## Causas

| Causa | Daños |
|---|---|
| acierto, con parte | 10 |
| mal localizado (detección encima, IoU < 0.3) | 9 |
| confianza baja (sí a 0.30) | 6 |
| M3 no lo ve (nada ni a 0.30) | 6 |
| acierto, SIN parte asignada | 1 |
| M4: emparejado con A (parte) | 1 |

## Detalle

| Par | Tipo | Estado a 0.75 | Causa | Nota |
|---|---|---|---|---|
| p01 | scratch | no_detectado | mal localizado (detección encima, IoU < 0.3) |  |
| p01 | scratch | nuevo | acierto, con parte | hood |
| p02 | glass shatter | no_detectado | confianza baja (sí a 0.30) | a 0.30 queda nuevo |
| p03 | glass shatter | nuevo | acierto, con parte | glass |
| p04 | dent | nuevo | acierto, con parte | door |
| p05 | scratch | no_detectado | confianza baja (sí a 0.30) | a 0.30 queda nuevo |
| p06 | lamp broken | nuevo | acierto, con parte | light |
| p06 | crack | no_detectado | mal localizado (detección encima, IoU < 0.3) |  |
| p07 | lamp broken | nuevo | acierto, SIN parte asignada |  |
| p08 | dent | nuevo | acierto, con parte | door |
| p09 | dent | no_detectado | confianza baja (sí a 0.30) | a 0.30 queda nuevo |
| p10 | dent | nuevo | acierto, con parte | fender |
| p10 | scratch | no_detectado | mal localizado (detección encima, IoU < 0.3) |  |
| p11 | scratch | nuevo | acierto, con parte | door |
| p30 | dent | preexistente | M4: emparejado con A (parte) | fender |
| p31 | dent | no_detectado | confianza baja (sí a 0.30) | a 0.30 queda nuevo |
| p31 | scratch | no_detectado | M3 no lo ve (nada ni a 0.30) |  |
| p31 | scratch | no_detectado | M3 no lo ve (nada ni a 0.30) |  |
| p32 | scratch | no_detectado | mal localizado (detección encima, IoU < 0.3) |  |
| p35 | scratch | no_detectado | mal localizado (detección encima, IoU < 0.3) |  |
| p38 | scratch | nuevo | acierto, con parte | door |
| p38 | dent | nuevo | acierto, con parte | door |
| p41 | scratch | no_detectado | M3 no lo ve (nada ni a 0.30) |  |
| p43 | scratch | no_detectado | M3 no lo ve (nada ni a 0.30) |  |
| p43 | scratch | no_detectado | mal localizado (detección encima, IoU < 0.3) |  |
| p44 | scratch | no_detectado | confianza baja (sí a 0.30) | a 0.30 queda nuevo |
| p45 | scratch | nuevo | acierto, con parte | fender |
| p45 | lamp broken | no_detectado | mal localizado (detección encima, IoU < 0.3) |  |
| p52 | scratch | no_detectado | M3 no lo ve (nada ni a 0.30) |  |
| p52 | scratch | no_detectado | mal localizado (detección encima, IoU < 0.3) |  |
| p52 | scratch | no_detectado | mal localizado (detección encima, IoU < 0.3) |  |
| p52 | scratch | no_detectado | M3 no lo ve (nada ni a 0.30) |  |
| p53 | crack | no_detectado | confianza baja (sí a 0.30) | a 0.30 queda nuevo |

## Recall de daños nuevos por clase y umbral

| Umbral | crack | dent | glass shatter | lamp broken | scratch |
|---|---|---|---|---|---|
| 0.30 | 1/2 | 6/7 | 2/2 | 2/3 | 6/19 |
| 0.35 | 1/2 | 5/7 | 1/2 | 2/3 | 6/19 |
| 0.40 | 1/2 | 5/7 | 1/2 | 2/3 | 6/19 |
| 0.45 | 1/2 | 5/7 | 1/2 | 2/3 | 5/19 |
| 0.50 | 1/2 | 5/7 | 1/2 | 2/3 | 5/19 |
| 0.55 | 1/2 | 5/7 | 1/2 | 2/3 | 5/19 |
| 0.60 | 0/2 | 5/7 | 1/2 | 2/3 | 4/19 |
| 0.65 | 0/2 | 4/7 | 1/2 | 2/3 | 4/19 |
| 0.70 | 0/2 | 4/7 | 1/2 | 2/3 | 4/19 |
| 0.75 | 0/2 | 4/7 | 1/2 | 2/3 | 4/19 |
| 0.80 | 0/2 | 5/7 | 1/2 | 1/3 | 4/19 |
| 0.85 | 0/2 | 5/7 | 1/2 | 1/3 | 3/19 |
| 0.90 | 0/2 | 5/7 | 1/2 | 1/3 | 3/19 |
| 0.95 | 0/2 | 4/7 | 1/2 | 1/3 | 2/19 |
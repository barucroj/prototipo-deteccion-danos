# Validación de expresión regular

## Objetivo
Comprobar que las expresiones regulares del sistema aceptan exactamente lo que deben y rechazan lo demás.

## Expresiones regulares del sistema
En todo `src/` hay **una sola**, en `src/evaluation/ground_truth.py:27`:

```python
PAIR_FILE_PATTERN = re.compile(r"^(p\d+)_(.+)_([AB])\.(?:jpe?g|png)$", re.IGNORECASE)
```

Valida el nombre de cada foto de un lote etiquetado (`pNN_<vista>_A.jpg` / `_B.jpg`) y extrae tres grupos:
número de par, vista y lado (A = antes, B = después). Con ellos `load_batch()` arma los pares. Un nombre mal
interpretado emparejaría fotos equivocadas.

| Parte | Significado |
|---|---|
| `^(p\d+)` | Empieza con `p` y uno o más dígitos: número de par |
| `_(.+)_` | Vista, cualquier texto entre guiones bajos |
| `([AB])` | Lado: A o B |
| `\.(?:jpe?g\|png)$` | Extensión `.jpg`, `.jpeg` o `.png`, al final |
| `re.IGNORECASE` | Mayúsculas y minúsculas indistintas |

La validación de las fotos que sube el usuario (RF02) **no** usa expresiones regulares: decide el formato
por el contenido del archivo.

## Qué existe
`tests/evaluation/test_ground_truth.py` (8 pruebas) usa la expresión de forma indirecta, a través de
`load_batch()`:

| Caso | Prueba |
|---|---|
| `p01_duster-front_A.jpg`, `p02_duster-back_B.jpg` → pares p01 y p02 con su vista | `test_pairs_are_built_from_the_names_and_boxes_become_corners` |
| `foto_B.jpg` → rechazado ("formato") | `test_bad_batches_are_rejected` |
| Par sin foto B → rechazado | `test_bad_batches_are_rejected` |
| Mismo número de par con vistas distintas → rechazado | `test_bad_batches_are_rejected` |

## Procedimiento
```powershell
./venv_cuda/Scripts/python.exe -m pytest -v tests/evaluation/test_ground_truth.py
```

## Resultado
8/8 pasan (`evidencia/pruebas_relacionadas.txt`).

## Limitación
Solo hay **un** caso de nombre inválido (`foto_B.jpg`). No se prueban mayúsculas, extensiones no admitidas,
lados distintos de A/B, vistas vacías ni nombres con separadores de ruta.

# Validación de expresión regular

## Objetivo
Comprobar que la expresión regular del sistema acepta exactamente los nombres válidos, extrae bien sus
partes y rechaza todo lo demás.

## La expresión
En todo `src/` hay **una sola**, en `src/evaluation/ground_truth.py:27`:

```python
# antes (hasta el 2026-11-26)
PAIR_FILE_PATTERN = re.compile(r"^(p\d+)_(.+)_([AB])\.(?:jpe?g|png)$", re.IGNORECASE)
# después de corregir el hallazgo S-2
PAIR_FILE_PATTERN = re.compile(r"^(p\d+)_([^/\\]+)_([AB])\.(?:jpe?g|png)$", re.IGNORECASE)
```

Valida el nombre de cada foto de un lote etiquetado (`pNN_<vista>_A.jpg` / `_B.jpg`) y extrae número de par,
vista y lado. Con eso `load_batch()` forma los pares de la evaluación (RNF06). Un nombre mal interpretado
emparejaría fotos equivocadas.

| Parte | Significado |
|---|---|
| `^(p\d+)` | Empieza con `p` y uno o más dígitos: número de par |
| `_([^/\\]+)_` | Vista: texto entre guiones bajos, sin separadores de ruta (`/` ni `\`) |
| `([AB])` | Lado: A (antes) o B (después) |
| `\.(?:jpe?g\|png)$` | Extensión `.jpg`, `.jpeg` o `.png`, al final |
| `re.IGNORECASE` | Mayúsculas y minúsculas indistintas |

La validación de las fotos que sube el usuario (RF02) no usa expresiones regulares: decide el formato por el
contenido (ver `05_seguridad`).

## Qué se prueba
### Nuevo: `tests/evaluation/test_pair_file_pattern.py` (25 pruebas)

**Nombres válidos (8): se aceptan y se separan en (par, vista, lado)**

| Nombre | Par | Vista | Lado |
|---|---|---|---|
| `p01_duster-front_A.jpg` | p01 | duster-front | A |
| `p01_duster-front_B.jpg` | p01 | duster-front | B |
| `p53_b3-jeep-left_B.jpeg` | p53 | b3-jeep-left | B |
| `p7_x_A.png` | p7 | x | A |
| `p100_vista_B.jpg` | p100 | vista | B |
| `P12_Jetta-Lado_b.JPG` | P12 | Jetta-Lado | b |
| `p02_con_guion_bajo_A.jpg` | p02 | con_guion_bajo | A |
| `p03_vista con espacio_B.png` | p03 | vista con espacio | B |

**Nombres inválidos (14): se rechazan**

| Nombre | Por qué debe rechazarse |
|---|---|
| `01_duster_A.jpg` | falta la `p` del número de par |
| `p_duster_A.jpg` | el par no tiene número |
| `pXX_duster_A.jpg` | el número de par no es numérico |
| `p01_A.jpg` | falta la vista |
| `p01__A.jpg` | vista vacía |
| `p01_duster_C.jpg` | lado distinto de A o B |
| `p01_duster_AB.jpg` | lado de dos letras |
| `p01_duster_A.gif` | extensión no admitida |
| `p01_duster_A.jpg.exe` | extensión doble |
| `p01_duster_A` | sin extensión |
| `p01_duster-A.jpg` | lado separado con guion |
| ` p01_duster_A.jpg` | espacio al inicio |
| `p01_duster_A.jpg ` | espacio al final |
| `images/p01_duster_A.jpg` | ruta antes del nombre |

**Nombres con separadores de ruta (3): deben rechazarse**

| Nombre | Riesgo |
|---|---|
| `p01_x/../../secreto_A.jpg` | `load_batch()` buscaría la foto fuera de `images/` |
| `p01_..\..\secreto_A.jpg` | lo mismo con separadores de Windows |
| `p01_../fuera_B.png` | lo mismo |

### Ya existía
`tests/evaluation/test_ground_truth.py` (8 pruebas) usa la expresión a través de `load_batch()`, con un solo
caso inválido (`foto_B.jpg`).

## Procedimiento
```powershell
./venv_cuda/Scripts/python.exe -m pytest -v tests/evaluation/test_pair_file_pattern.py
```

## Criterio de aceptación
Los 8 válidos se aceptan con los grupos correctos y los 17 inválidos se rechazan.

## Resultado (2026-11-26)
| Corrida | Resultado | Evidencia |
|---|---|---|
| Antes de corregir | **22 de 25 pasan; 3 fallan** (nombres con separadores de ruta) | `evidencia/pytest_antes_de_corregir.txt` |
| **Después de corregir** | **25 de 25 pasan** | `evidencia/pytest_despues_de_corregir.txt` |

- Los 8 nombres válidos se aceptan y se separan correctamente, incluidas mayúsculas, `.jpeg` y vistas con
  guion bajo o espacios.
- Los 14 inválidos se rechazan.
- **Hallazgo S-2 (CORREGIDO): los 3 nombres con separadores de ruta se aceptaban.** El grupo de la vista `(.+)`
  admitía cualquier carácter, incluidos `/` y `\`, y `load_batch()` une ese nombre a la carpeta `images/`.
  - **Gravedad:** baja. Solo afecta al modo de evaluación, que lee lotes del propio desarrollador; no afecta a
    las fotos que sube el usuario. Aun así, un JSON de anotaciones alterado podía hacer que se leyera una
    imagen fuera del lote.
  - **Corrección aplicada:** la vista pasó de `(.+)` a `([^/\\]+)` (cualquier carácter menos los separadores
    de ruta).
  - **Sin regresiones:** se verificaron con la regex nueva las 212 fotos reales de los lotes (`batch1` 22,
    `batch2` 34, `batch3` 50, `batch_final` 106): ninguna se rechaza, y `batch1`, `batch3` y `batch_final`
    cargan sus 11, 24 y 53 pares. (`batch2` no carga por otra causa, anterior a este cambio: su JSON
    menciona `p14_blanco-left-door_A.jpg`, que no está en la carpeta.)

## Evidencia
- `evidencia/pytest_antes_de_corregir.txt`: salida de pytest con las 3 fallas.
- `evidencia/pytest_despues_de_corregir.txt`: la misma corrida después de la corrección; todas pasan.

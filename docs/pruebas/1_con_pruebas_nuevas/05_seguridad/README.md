# Pruebas de seguridad

## Objetivo
Comprobar que una entrada maliciosa o dañada termina siempre en un **rechazo controlado** (mensaje para el
usuario), nunca en un error sin manejar, en un archivo escrito fuera de su carpeta o en el agotamiento de la
memoria, y que las fotos no salen del equipo.

## Superficie de ataque
El prototipo **no tiene** usuarios ni contraseñas, base de datos, API pública ni conexión a servicios
externos (RNF01). Por eso **no aplican** inyección SQL, XSS almacenado, autenticación, manejo de sesiones ni
cifrado en tránsito. Lo único que entra al sistema es:

1. Las **dos fotos** que el usuario sube en la interfaz web: el vector principal.
2. Los **lotes etiquetados** del modo de evaluación (ver `06_expresion_regular`).

## Requisitos que cubre
**RF02** (validación de las imágenes) y **RNF01** (ejecución local, sin enviar fotos a servicios externos).

## Qué se prueba
### Nuevo: `tests/security/test_malicious_inputs.py` (21 pruebas, sin modelos)

| Grupo | Casos | Resultado esperado |
|---|---|---|
| **Contenido disfrazado** con extensión `.jpg`/`.png` | archivo vacío, texto, script de shell, HTML con `<script>`, ejecutable de Windows (`MZ`), PDF | Rechazo `ilegible` |
| **Formato real no admitido** renombrado a `.jpg` | GIF, BMP, TIFF, WEBP | Rechazo `formato` |
| **Archivo dañado** | JPG cortado a 200 bytes | Rechazo |
| **Metadatos inválidos** | orientación EXIF = 99 | Se ignora (orientación 1) |
| **Bomba de descompresión** | PNG de < 1 KB que declara 20000×20000 y 60000×60000 px | Rechazo con mensaje, sin decodificar |
| **Proporción extrema** | 60000×10 px | Rechazo `resolucion` |
| **Path traversal** en el nombre subido | `../../fuera.jpg`, `..\..\fuera.jpg`, `C:\Windows\System32\fuera.jpg`, `/etc/fuera.jpg`, `carpeta/../../fuera.jpg` | El archivo queda dentro de su carpeta temporal |
| **Colisión de nombres** | A y B con el mismo nombre | No se sobrescriben |

### Nuevo: `tests/system/test_acceptance.py::test_rnf01_analysis_runs_without_network`
Bloquea los sockets del proceso (cualquier intento de conexión hace fallar la prueba) y corre un par completo
con los modelos reales. **Pasa**: el análisis no usa la red (RNF01).

### Ya existía
`tests/m1_preprocessing/test_validation.py` (18) y `test_orchestrator.py::test_low_resolution_is_rejected_before_any_inference`.

## Procedimiento
```powershell
./venv_cuda/Scripts/python.exe -m pytest -v tests/security
./venv_cuda/Scripts/python.exe -m pytest -v tests/system/test_acceptance.py -k rnf01
```

## Criterio de aceptación
Todas las pruebas pasan: ningún caso termina en una excepción sin manejar ni escribe fuera de su carpeta.

## Resultado (2026-11-26)
| Corrida | Resultado | Evidencia |
|---|---|---|
| Antes de corregir | **19 de 21 pasan; 2 fallan** (bomba de descompresión) | `evidencia/pytest_antes_de_corregir.txt` |
| **Después de corregir** | **21 de 21 pasan** | `evidencia/pytest_despues_de_corregir.txt` |

Prueba sin red (RNF01): **pasa**.

### Hallazgo S-1: la bomba de descompresión no se reportaba como foto inválida (CORREGIDO)
- **Caso:** un PNG de menos de 1 KB que declara 20000×20000 px (400 millones de píxeles).
- **Qué pasa:** Pillow detecta la bomba y **no** decodifica la imagen, así que la memoria no se agota. Pero
  lanza `DecompressionBombError`, que `validate_image()` no captura (solo captura `UnidentifiedImageError`,
  `OSError`, `SyntaxError` y `ValueError`). La interfaz solo atrapa `ImageValidationError`, así que el usuario
  vería un error interno en lugar del mensaje "el archivo no es una imagen válida".
- **Gravedad:** baja. No hay agotamiento de recursos ni ejecución de código; es un error sin manejar.
- **Corrección aplicada (2026-11-26):** `inspect_image()` (`src/m1_preprocessing/validation.py:82`) captura
  también `Image.DecompressionBombError`. Ahora el archivo se rechaza con el código `ilegible` y el mensaje
  "el archivo no es una imagen válida o está dañado", igual que cualquier otro archivo dañado.

### Hallazgo S-2: la expresión regular de nombres aceptaba rutas (CORREGIDO)
Ver `06_expresion_regular`. Afecta solo al modo de evaluación (lotes del desarrollador), no a la carga de fotos.

### Lo que sí quedó demostrado
- El contenido decide: ningún archivo disfrazado pasa la validación.
- `save_upload()` usa `os.path.basename()`: ningún nombre malicioso escribe fuera de la carpeta temporal,
  probado con rutas relativas, absolutas de Windows y de Unix.
- A y B se guardan en carpetas distintas: el mismo nombre no sobrescribe la otra foto.
- El análisis completo corre sin red.

## Evidencia
- `evidencia/pytest_antes_de_corregir.txt`: salida de pytest con las 2 fallas (y las 3 de la regex).
- `evidencia/pytest_despues_de_corregir.txt`: la misma corrida después de las correcciones; 46 de 46 pasan.

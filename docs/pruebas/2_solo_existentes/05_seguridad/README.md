# Pruebas de seguridad

## Objetivo
Comprobar que una entrada maliciosa o dañada no rompe el sistema ni compromete el equipo, y que las fotos
del cliente no salen del equipo.

## Superficie de ataque
El prototipo **no tiene** usuarios ni contraseñas, base de datos, API pública ni conexión a servicios
externos (RNF01). Por eso **no aplican** inyección SQL, XSS almacenado, autenticación, control de sesiones
ni cifrado en tránsito. Lo único que entra al sistema es:

1. Las **dos fotos** que el usuario sube en la interfaz web.
2. Los **lotes etiquetados** (carpeta + JSON de CVAT) del modo de evaluación, que solo usa el desarrollador.

## Requisitos que cubre
**RF02** (validación de las imágenes) y **RNF01** (ejecución local).

## Qué existe

| Amenaza | Control en el código | Prueba existente | Resultado |
|---|---|---|---|
| Archivo que no es imagen con extensión `.jpg` | `validate_image()` decide el formato por **contenido** con Pillow, no por la extensión | `test_non_image_file_is_rejected` | Pasa |
| Imagen real en otro formato renombrada | Solo se aceptan los formatos JPEG y PNG detectados | `test_format_is_decided_by_content_not_extension` | Pasa |
| Archivo truncado o dañado | `Image.verify()` antes de decodificar | `test_truncated_file_is_rejected` | Pasa |
| Ruta inexistente | Error `no_encontrado` con mensaje | `test_missing_file_is_rejected` | Pasa |
| Foto inválida que consume GPU | Se validan **las dos** fotos antes de correr cualquier modelo | `test_low_resolution_is_rejected_before_any_inference` | Pasa |
| Nombre de archivo subido con `../` (path traversal) | `save_upload()` usa `os.path.basename()` y guarda en una carpeta temporal propia | Ninguna (solo revisión de código) | Sin prueba |
| Fotos A y B con el mismo nombre | A y B se guardan en carpetas distintas | Ninguna | Sin prueba |
| Fotos enviadas a un servicio externo | No hay código de red; modelos locales | Ninguna | Sin prueba |
| "Bomba de descompresión" (archivo pequeño que declara millones de píxeles) | Ninguno propio; Pillow tiene un límite interno | Ninguna | **No probado** |

## Procedimiento
```powershell
./venv_cuda/Scripts/python.exe -m pytest -v tests/m1_preprocessing/test_validation.py tests/pipeline/test_orchestrator.py
```

## Resultado
Las 31 pruebas relacionadas (18 de validación y 13 del orquestador) pasan
(`evidencia/pruebas_relacionadas.txt`).

## Limitación
Las pruebas existentes cubren archivos dañados o disfrazados, pero no la bomba de descompresión ni los
nombres de archivo maliciosos, y RNF01 no tiene una prueba automatizada.

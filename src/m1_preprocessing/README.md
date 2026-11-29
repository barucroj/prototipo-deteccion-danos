# M1 – Preprocesamiento

Punto de entrada: `pipeline.preprocess_file(path, config, ...)` (un archivo) o `pipeline.run_m1(image_bgr, config, ...)` (imagen en memoria). En el sistema completo lo llama `src/pipeline/orchestrator.py` (`PairPipeline.analyze_pair` / `analyze_session`).

## Presets

| Preset | Uso | Pasos |
|---|---|---|
| `PreprocessConfig()` | comportamiento anterior (checkpoints actuales, entrenados con imágenes crudas) | reflejos especulares, tamaño original |
| `TRAINING_CONFIG` (variante `m1_v2` del trainer) | reentrenar M2/M3 | balance de blancos → gamma si está oscura → **Full HD (encuadre completo)** → quitar ruido si está oscura → CLAHE. **Sin** quitar el fondo: muchas fotos del dataset son acercamientos sin el auto completo |
| `INFERENCE_CONFIG` | interfaz web, con modelos reentrenados con `m1_v2` | lo de entrenamiento + vehículo presente (Mask R-CNN) + máscara U2-Net + especificación de histograma B→A + CLAHE solo sobre el auto + **fondo gris** (124,116,104) |

Reentrenar: `--preprocess m1_v2` (o `m1_v2_specular`) en el trainer compartido. Las cajas, máscaras y áreas de las anotaciones se transforman con la misma matriz (`torch_transform.transform_target`).

## Orden (con todo activado)

1. Formato y tamaño mínimo del archivo (`validation.py`). 2. Carga con orientación EXIF.
3. Vehículo presente (Mask R-CNN COCO) → si no hay, rechazo `sin_vehiculo`.
4. Máscara del vehículo con U2-Net reentrenada, **sobre la foto original** (en el cuadro Full HD las bandas grises harían que toda la foto pareciera "saliente").
5. Balance de blancos (gray-world, escena completa) y gamma si la foto está oscura.
6. **Full HD exacto sin deformar** (`full_hd.py`): vertical → 1080×1920, horizontal → 1920×1080. La máscara se transforma con la misma afín.
7. Quitar ruido (solo fotos oscuras con ruido). 8. Reflejos especulares (opcional).
9. Especificación de histograma B → A (solo píxeles del auto). 10. CLAHE (solo sobre el auto si hay máscara). 11. Fondo gris.

## Orientación y tamaño

- `full_hd.fhd_size(orientation)`: `"vertical"` → (1080, 1920); `"horizontal"` → (1920, 1080).
- En una sesión, la orientación viene de la tabla de tomas (`session.SHOTS`, 6 verticales + 4 horizontales; **por confirmar** nombres y orden). Una foto con otra orientación se rechaza (`orientacion`). Fuera de una sesión se lee de la foto (alto > ancho = vertical).

## Umbral de resolución (`full_hd.MAX_UPSCALE = 2.0`)

Una foto menor a Full HD se amplía, pero solo hasta ×2. Una ampliación ×s solo tiene 1/s² de sus píxeles respaldados por una muestra de la cámara. Con ×2 eso es el 25 % y la octava superior de frecuencias (el detalle de 1–2 px, donde están los rayones finos) queda vacía, es decir, la inventa por completo la interpolación. Por encima de ×2 la foto se rechaza (`resolucion`). Para una foto completa equivale a un lado corto mínimo de 540 px (960×540). Se mide con la escala real que se aplica, incluido el encuadre.

## Errores para el usuario

`ImageValidationError(code, message)`; `str(error)` es el mensaje que muestra la interfaz. Códigos: `no_encontrado`, `ilegible`, `formato`, `resolucion`, `orientacion`, `sin_vehiculo`, `sesion`. Las advertencias (p. ej. "se amplió ×1.6") van en `metadata["advertencias"]`.

## Modelos (no van a git; `models/checkpoints/vehicle_seg/`)

- `u2net_vehicle.pth`: U2-Net reentrenada con batch1/batch2 (IoU de validación 0.985). Se reentrena con `scripts/vehicle_seg/` (`prepare_masks.py` → `build_backgrounds.py` → `train_u2net.py`). Los datos están en `data/processed/vehicle_seg/`.
- `u2net.pth`: pesos oficiales (punto de partida del reentrenamiento).
- `maskrcnn_resnet50_fpn_v2_coco.pth`: detector de vehículos (COCO, sin reentrenar).
- La arquitectura de U2-Net está copiada en `vehicle_seg/u2net_arch.py` (Apache 2.0, `LICENSE_U2NET`).

## Probar

```powershell
venv_cuda\Scripts\python scripts\run_m1.py --input data\raw\own-data\batch3\images --output data\processed\m1_runs\batch3
venv_cuda\Scripts\python scripts\run_m1.py --input ... --output ... --session      # 10 tomas con su orientación
venv_cuda\Scripts\python scripts\run_m1.py --input ... --output ... --config training
```

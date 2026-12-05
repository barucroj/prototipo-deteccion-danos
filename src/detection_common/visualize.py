"""Ayudas para dibujar predicciones y verdad de referencia de los detectores.

Separadas del CLI de predicción para que los notebooks (``tests/m2_parts/*.ipynb``,
``tests/m3_damage/detector/*.ipynb``) dibujen igual que el CLI sin copiar el código.
"""

from __future__ import annotations

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

#: Colores BGR distintos que se ciclan por id de clase, para que dos partes contiguas
#: o dos tipos de daño se distingan en una misma superposición.
_PALETTE = [
    (56, 168, 0), (0, 165, 255), (255, 128, 0), (0, 0, 255), (255, 0, 255),
    (0, 255, 255), (128, 0, 255), (255, 255, 0), (0, 128, 255), (128, 255, 0),
]


def color_for_label(label: int):
    """Color BGR estable para un id de clase."""
    return _PALETTE[int(label) % len(_PALETTE)]


def put_label(image_bgr, text: str, origin, scale: float, color) -> None:
    """Texto sobre fondo relleno, dentro de la imagen."""
    thickness = max(1, int(round(scale * 2)))
    (text_w, text_h), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    height, width = image_bgr.shape[:2]
    x = int(min(max(origin[0], 0), max(width - text_w, 0)))
    y = int(min(max(origin[1], text_h + baseline), height - baseline))
    cv2.rectangle(image_bgr, (x, y - text_h - baseline), (x + text_w, y + baseline), color, -1)
    cv2.putText(image_bgr, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness, cv2.LINE_AA)


def draw_detections(image_bgr, boxes, labels, scores, categories,
                    masks=None, mask_alpha: float = 0.45, thickness: int = 2):
    """Dibuja cajas, nombres de clase, scores y (opcionalmente) máscaras sobre una imagen.

    Argumentos:
        image_bgr: Imagen BGR uint8 HxWx3; se modifica en sitio y se devuelve.
        boxes: Arreglo xyxy (N, 4).
        labels: Ids de clase (N,).
        scores: Scores de confianza (N,).
        categories: Mapa id -> nombre, para las etiquetas.
        masks: Arreglo float opcional (N, 1, H, W) o (N, H, W) de probabilidades
            de máscara, como las da Mask R-CNN. Los valores >= 0.5 se rellenan
            con el color de la clase a opacidad ``mask_alpha``.
        mask_alpha: Opacidad de la máscara.
        thickness: Grosor de línea de las cajas.
    """
    if cv2 is None:  # pragma: no cover
        raise ImportError("opencv-python is required for draw_detections")

    if masks is not None and len(masks):
        masks = np.asarray(masks)
        if masks.ndim == 4:  # (N, 1, H, W) -> (N, H, W)
            masks = masks[:, 0]
        overlay = image_bgr.copy()
        for mask, label in zip(masks, labels):
            overlay[mask >= 0.5] = color_for_label(label)
        cv2.addWeighted(overlay, mask_alpha, image_bgr, 1 - mask_alpha, 0, image_bgr)

    for box, label, score in zip(boxes, labels, scores):
        x1, y1, x2, y2 = [int(v) for v in box]
        color = color_for_label(label)
        name = categories.get(int(label), str(int(label)))
        cv2.rectangle(image_bgr, (x1, y1), (x2, y2), color, thickness)
        cv2.putText(image_bgr, f"{name} {score:.2f}", (x1, max(y1 - 5, 0)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return image_bgr

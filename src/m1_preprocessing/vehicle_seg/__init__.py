"""Vehicle detection and segmentation for M1 (Mask R-CNN COCO + fine-tuned U2-Net).

Heavy imports (torch models) happen on first use, through :func:`get_segmenter`.
"""

"""Entrenamiento compartido: un CLI y un ciclo de entrenamiento para ambos detectores.

``src/m2_parts/train.py`` y ``src/m3_damage/detector/train.py`` son envoltorios
que pasan aquí su :class:`DetectorConfig`, así los dos modelos no divergen en
optimizador, formato de checkpoint ni métricas.

Los checkpoints se describen solos: guardan ``num_classes``, ``arch``,
``with_masks`` y el mapa id->nombre ``categories``, así ``predict.py`` reconstruye
el modelo sin saber de qué detector vino.

Cada corrida se audita (ver :mod:`src.detection_common.audit`): además de los
checkpoints y ``metrics.json`` escribe ``run_info.json``, un ``status.json`` en
vivo y ``train.log``. Se sigue con
``python -m src.detection_common.watch <output_dir>``.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
import traceback
from dataclasses import asdict

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.detection_common.audit import (
    RunAuditor, dataset_summary, environment_info, format_duration, git_info,
)
from src.detection_common.coco_dataset import build_dataset, collate_fn
from src.detection_common.coco_eval import PYCOCOTOOLS_AVAILABLE, evaluate_coco
from src.detection_common.model import ARCHITECTURES, build_model, set_input_size
from src.detection_common.transforms import Compose, build_train_transforms
from src.m1_preprocessing.torch_transform import BASELINE as RAW_PREPROCESS
from src.m1_preprocessing.torch_transform import VARIANTS as PREPROCESS_VARIANTS
from src.m1_preprocessing.torch_transform import build_preprocess_transform

SELECT_BY = ("bbox", "segm")


def build_arg_parser(cfg) -> argparse.ArgumentParser:
    """CLI compartido por ambos puntos de entrada de entrenamiento, con defaults por dataset."""
    parser = argparse.ArgumentParser(description=f"Train the {cfg.description}.")
    parser.add_argument("--data-root", default=cfg.data_root,
                        help="Dataset root containing the split folders.")
    parser.add_argument("--output", default=cfg.default_output,
                        help="Folder to write checkpoints and metrics.json to.")
    parser.add_argument("--epochs", type=int, default=cfg.default_epochs)
    parser.add_argument("--batch-size", type=int, default=cfg.default_batch_size)
    parser.add_argument("--lr", type=float, default=cfg.default_lr)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--workers", type=int, default=0,
                        help="DataLoader worker processes (0 = load in the main process). With "
                             "Full HD images 2-4 keep the GPU fed; each worker costs RAM.")
    parser.add_argument("--val-workers", type=int, default=None,
                        help="DataLoader workers for validation (default: min(--workers, 2)).")
    parser.add_argument("--min-size", type=int, default=None,
                        help="Short side the model resizes every image to (torchvision default "
                             "800). Saved in the checkpoint and applied again at inference.")
    parser.add_argument("--max-size", type=int, default=None,
                        help="Cap of the long side after --min-size (torchvision default 1333).")
    parser.add_argument("--arch", default=cfg.arch, choices=ARCHITECTURES)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--amp", dest="amp", action="store_true", default=None,
                        help="Force mixed precision on (default: on when device is cuda).")
    parser.add_argument("--no-amp", dest="amp", action="store_false",
                        help="Force mixed precision off.")
    parser.add_argument("--augment", dest="augment", action="store_true", default=True,
                        help="Train-time augmentation: horizontal flip plus brightness, "
                             "contrast and saturation jitter. On by default; never applied "
                             "to the validation split.")
    parser.add_argument("--no-augment", dest="augment", action="store_false",
                        help="Disable train-time augmentation.")
    parser.add_argument("--hflip-prob", type=float, default=0.5,
                        help="Probability of the horizontal flip (default 0.5).")
    parser.add_argument("--jitter-prob", type=float, default=0.5,
                        help="Probability of the photometric jitter (default 0.5).")
    parser.add_argument("--metric", default="coco" if PYCOCOTOOLS_AVAILABLE else "simple",
                        choices=("coco", "simple"),
                        help="'coco' = standard COCO AP via pycocotools (comparable to "
                             "published numbers; the one to quote). 'simple' = the "
                             "from-scratch mAP@0.5 fallback. The two are NOT comparable.")
    parser.add_argument("--eval-every", type=int, default=1,
                        help="Evaluate every N epochs (the final epoch is always "
                             "evaluated). Validation is ~20%% of a CarDD epoch, so 2 "
                             "meaningfully shortens a long run at the cost of a coarser curve.")
    parser.add_argument("--lr-step-size", type=int, default=None,
                        help="If set, StepLR every N epochs (gamma 0.1).")
    parser.add_argument("--max-train-images", type=int, default=None,
                        help="If set, cap the training set to this many images (smoke tests).")
    parser.add_argument("--max-val-images", type=int, default=None,
                        help="If set, cap the validation set to this many images (smoke tests). "
                             "mAP from a capped split is not comparable to a full-split run.")
    parser.add_argument("--select-by", default=cfg.default_select_by, choices=SELECT_BY,
                        help="COCO AP@0.5:0.95 that picks best_model.pth: 'bbox' (box AP) or "
                             "'segm' (mask AP, Mask R-CNN only). Default comes from the config.")
    parser.add_argument("--no-class-map", dest="class_map", action="store_false",
                        default=True,
                        help="Ignore the config's class_map and train on the dataset's "
                             "original categories (e.g. to reproduce car_parts/v1's 47 "
                             "classes). No effect on configs without a class_map.")
    parser.add_argument("--freeze-bn", action="store_true", default=False,
                        help="Keep every BatchNorm2d in eval mode while training, so the "
                             "COCO-pretrained running stats are not re-estimated from "
                             "batches of 2 images. Off by default (pending an A/B run).")
    parser.add_argument("--preprocess", default=RAW_PREPROCESS, choices=list(PREPROCESS_VARIANTS),
                        help="M1 optical preprocessing applied to the train AND validation "
                             "images before augmentation (default: raw = none). A model trained "
                             "with it must also be fed preprocessed images at inference.")
    parser.add_argument("--init-from", default=None, metavar="CHECKPOINT",
                        help="Start from this checkpoint's weights instead of the COCO-pretrained "
                             "ones (e.g. stage 2 from a stage-1 best_model.pth). Same arch, and "
                             "the same categories unless --reset-predictors. Optimizer and epoch "
                             "start fresh: this is initialization, not resuming.")
    parser.add_argument("--reset-predictors", action="store_true", default=False,
                        help="With --init-from: keep backbone, FPN, RPN and head trunks, but "
                             "re-initialize the final box predictor and mask predictor.")
    parser.add_argument("--seed", type=int, default=42,
                        help="Seeds python, numpy and torch (shuffling, augmentation, head "
                             "init). Pass -1 to leave unseeded. cuDNN kernels are still not "
                             "bit-deterministic, so two seeded GPU runs agree closely, not exactly.")
    return parser


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def format_per_class(stats: dict) -> str:
    """``"bumper 0.612  door -  ..."``: AP@0.5:0.95 por clase ('-' sin referencia)."""
    return "  ".join(f"{name} {'-' if v['AP'] is None else format(v['AP'], '.3f')}"
                     for name, v in sorted(stats.items()))


PREDICTOR_PREFIXES = ("roi_heads.box_predictor.", "roi_heads.mask_predictor.")


def load_initial_weights(model, checkpoint_path: str, arch: str, categories: dict,
                         reset_predictors: bool = False) -> dict:
    """Carga los pesos de ``--init-from`` en un ``model`` recién construido.

    Sin ``reset_predictors`` se cargan todos los pesos, así el checkpoint debe
    predecir exactamente ``categories`` (mismos ids y nombres). Con él, los
    predictores de cajas y máscaras conservan la inicialización de
    ``build_model`` y las listas de clases pueden diferir.

    Devuelve:
        Lo que se registra en ``run_info.json`` y en el checkpoint.
    """
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    ckpt_arch = ckpt.get("arch", "faster_rcnn")
    if ckpt_arch != arch:
        raise SystemExit(f"--init-from is a {ckpt_arch} checkpoint; this run builds {arch}")
    ckpt_categories = {int(k): v for k, v in ckpt.get("categories", {}).items()}
    same_classes = ckpt_categories == {int(k): v for k, v in categories.items()}
    if not reset_predictors and not same_classes:
        raise SystemExit("--init-from predicts other classes than this run "
                         f"({ckpt_categories} vs {categories}); pass --reset-predictors")
    state = ckpt["model_state_dict"]
    if reset_predictors:
        state = {k: v for k, v in state.items() if not k.startswith(PREDICTOR_PREFIXES)}
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected or any(not k.startswith(PREDICTOR_PREFIXES) for k in missing):
        raise SystemExit(f"--init-from does not fit the model: missing {missing}, "
                         f"unexpected {unexpected}")
    return {"path": checkpoint_path, "reset_predictors": reset_predictors,
            "reinitialized": sorted(missing), "same_classes": same_classes,
            "source_epoch": ckpt.get("epoch"), "source_detector": ckpt.get("detector"),
            "source_val_map": ckpt.get("val_map")}


def validate_args(cfg, args) -> None:
    """Falla antes de cargar nada si las banderas se contradicen."""
    if getattr(args, "reset_predictors", False) and not getattr(args, "init_from", None):
        raise SystemExit("--reset-predictors only makes sense with --init-from")
    if args.metric == "coco" and not PYCOCOTOOLS_AVAILABLE:
        raise SystemExit("--metric coco requires pycocotools; install it or pass --metric simple")
    if cfg.with_masks and args.arch != "mask_rcnn":
        raise SystemExit(f"{cfg.name} produces masks; --arch must be mask_rcnn")
    if args.select_by == "segm":
        if not cfg.with_masks:
            raise SystemExit("--select-by segm needs a config with masks (Mask R-CNN)")
        if args.metric != "coco":
            raise SystemExit("--select-by segm needs --metric coco (the simple metric is boxes-only)")


def build_checkpoint_payload(model, dataset, cfg, args, epoch, augmented: bool,
                             val_map=None, val_map50=None, coco_stats=None) -> dict:
    """Todo lo que guarda un checkpoint, para que ``predict`` no necesite saber su origen.

    ``class_map`` es la tabla aplicada a los datos (``None`` si la config no tiene
    o se pasó ``--no-class-map``) y ``categories`` las clases finales que predice
    el modelo.
    """
    payload = {
        "model_state_dict": model.state_dict(),
        "num_classes": dataset.num_classes,
        "categories": dataset.categories,
        "class_map": dataset.class_map,
        "arch": args.arch,
        "with_masks": cfg.with_masks,
        "detector": cfg.name,
        "metric": args.metric,
        "select_by": args.select_by,
        "seed": args.seed,
        "freeze_bn": args.freeze_bn,
        "augmented": augmented,
        "preprocess": getattr(args, "preprocess", RAW_PREPROCESS),
        "init_from": getattr(args, "init_from", None),
        "reset_predictors": getattr(args, "reset_predictors", False),
        "epoch": epoch,
    }
    transform = getattr(model, "transform", None)  # GeneralizedRCNNTransform de las R-CNN
    if transform is not None:
        payload["min_size"] = int(transform.min_size[0])
        payload["max_size"] = int(transform.max_size)
    # Con --metric coco, val_map es AP@0.5:0.95 y val_map50 es AP50 del
    # tipo IoU de --select-by; con --metric simple ambos son el mismo
    # mAP@0.5 de cajas propio.
    if val_map is not None:
        payload["val_map"] = val_map
        payload["val_map50"] = val_map50
    if coco_stats:
        payload["coco"] = coco_stats
    return payload


def run_training(cfg, args) -> float:
    """Entrena y evalúa en validación cada ``--eval-every`` épocas.

    Escribe en ``args.output`` ``best_model.pth`` (mejor AP de validación según
    ``--select-by``), ``last_model.pth``, ``metrics.json`` y los archivos de
    auditoría (``run_info.json``, ``status.json``, ``train.log``).

    Devuelve:
        El mejor valor de validación de la métrica de selección.
    """
    validate_args(cfg, args)
    os.makedirs(args.output, exist_ok=True)
    device = torch.device(args.device)
    use_amp = args.amp if args.amp is not None else (device.type == "cuda")
    if args.seed >= 0:
        seed_everything(args.seed)

    auditor = RunAuditor(args.output, args.epochs)
    log = auditor.log

    # La aumentación va solo en entrenamiento: aumentar validación haría
    # incomparables sus scores entre corridas.
    train_transforms = build_train_transforms(
        hflip_prob=args.hflip_prob, jitter_prob=args.jitter_prob
    ) if args.augment else None

    # El preprocesamiento M1 es parte de la entrada, no una aumentación: va en
    # ambos splits y, en entrenamiento, antes de la aumentación.
    preprocess = build_preprocess_transform(args.preprocess)
    train_pipeline = train_transforms
    if preprocess is not None:
        train_pipeline = Compose([preprocess] + ([train_transforms] if train_transforms else []))

    train_dataset = build_dataset(cfg, cfg.train_split, args.data_root,
                                  use_class_map=args.class_map, transforms=train_pipeline)
    valid_dataset = build_dataset(cfg, cfg.val_split, args.data_root,
                                  use_class_map=args.class_map,
                                  transforms=build_preprocess_transform(args.preprocess))

    if args.max_train_images is not None:
        train_dataset.samples = train_dataset.samples[: args.max_train_images]
    if args.max_val_images is not None:
        valid_dataset.samples = valid_dataset.samples[: args.max_val_images]

    # No persistentes: los workers de entrenamiento terminan antes de validar, así
    # nunca coexisten con los de validación (cada uno carga su copia de torch en RAM).
    loader_options = {"collate_fn": collate_fn, "pin_memory": device.type == "cuda",
                      "persistent_workers": False}
    val_workers = min(args.workers, 2) if args.val_workers is None else args.val_workers
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers, **loader_options)
    valid_loader = DataLoader(valid_dataset, batch_size=args.batch_size, shuffle=False,
                              num_workers=val_workers, **loader_options)

    train_summary = dataset_summary(train_dataset)
    auditor.write_run_info({
        "detector": cfg.name,
        "description": cfg.description,
        "args": vars(args),
        "config": {k: (sorted(v) if isinstance(v, frozenset) else v)
                   for k, v in asdict(cfg).items()},
        "git": git_info(),
        "environment": environment_info(device),
        "amp": use_amp,
        "freeze_bn": args.freeze_bn,
        "augmentation": repr(train_transforms) if train_transforms else None,
        "preprocess": {"variant": args.preprocess,
                       "config": (asdict(PREPROCESS_VARIANTS[args.preprocess])
                                  if PREPROCESS_VARIANTS[args.preprocess] is not None else None)},
        "class_map": train_dataset.class_map,
        "class_map_stats": {"train": train_dataset.class_map_stats,
                            "valid": valid_dataset.class_map_stats},
        "datasets": {"train": train_summary, "valid": dataset_summary(valid_dataset)},
    })

    log(f"\n{'='*80}")
    log(f"Detector: {cfg.name} — {cfg.description}")
    log(f"Train images: {len(train_dataset)}  |  Valid images: {len(valid_dataset)}")
    log(f"Classes: {train_dataset.num_classes}  |  Arch: {args.arch}  |  Masks: {cfg.with_masks}")
    log(f"Device: {device}  |  AMP: {use_amp}  |  Metric: {args.metric}  |  "
        f"best_model by: {args.select_by} AP  |  Seed: {args.seed if args.seed >= 0 else 'none'}")
    log(f"Augmentation: {train_transforms if train_transforms else 'off'}  |  "
        f"Freeze BN stats: {args.freeze_bn}  |  M1 preprocess: {args.preprocess}")
    log(f"Epochs: {args.epochs}  |  Batch size: {args.batch_size}  |  LR: {args.lr}"
        f"  |  LR step: {args.lr_step_size or 'none'}")
    if train_dataset.class_map is not None:
        for split_name, ds in (("train", train_dataset), ("valid", valid_dataset)):
            st = ds.class_map_stats
            log(f"Class map ({split_name}): {len(st['final_categories'])} final classes  |  "
                f"{sum(st['instances_discarded'].values())} instances discarded  |  "
                f"{st['images_emptied']} images left without annotations (dropped)")
    elif cfg.class_map is not None:
        log("Class map: OFF (--no-class-map), training on the original categories")
    if train_summary["classes_without_instances"]:
        log("WARNING: classes with no training instances: "
            + ", ".join(train_summary["classes_without_instances"]))
    log(f"Output: {args.output}  (watch: python -m src.detection_common.watch {args.output})")
    log(f"{'='*80}\n")

    model = build_model(train_dataset.num_classes, arch=args.arch, pretrained=True)
    min_size, max_size = set_input_size(model, getattr(args, "min_size", None), getattr(args, "max_size", None))
    auditor.update_run_info({"input_size": {"min_size": min_size, "max_size": max_size}})
    log(f"Model input size: short side {min_size}, long side <= {max_size}  |  "
        f"DataLoader workers: {args.workers} train / {val_workers} val")
    if args.init_from:
        init_info = load_initial_weights(model, args.init_from, args.arch,
                                         train_dataset.categories, args.reset_predictors)
        auditor.update_run_info({"init_from": init_info})
        log(f"Init from: {args.init_from} (epoch {init_info['source_epoch']})  |  "
            f"predictors {'re-initialized' if args.reset_predictors else 'loaded'}")
    model.to(device)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=args.lr, momentum=args.momentum,
                                weight_decay=args.weight_decay)
    lr_scheduler = (
        torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.lr_step_size, gamma=0.1)
        if args.lr_step_size else None
    )
    scaler = torch.amp.GradScaler(device.type) if use_amp else None

    # Se importa aquí para que el módulo cargue sin las dependencias pesadas.
    from src.detection_common.engine import evaluate, train_one_epoch

    auditor.configure(cfg.name, args.select_by, len(train_loader), len(valid_loader),
                      optimizer=optimizer, device=device)

    def checkpoint_payload(epoch, val_map=None, val_map50=None, coco_stats=None):
        return build_checkpoint_payload(model, train_dataset, cfg, args, epoch,
                                        bool(train_transforms), val_map, val_map50, coco_stats)

    history = []
    best_map = -1.0
    start_time = time.time()

    try:
        for epoch in range(1, args.epochs + 1):
            is_eval_epoch = (epoch % args.eval_every == 0) or (epoch == args.epochs)
            lr_now = optimizer.param_groups[0]["lr"]
            epoch_start = time.time()
            auditor.start_epoch(epoch, is_eval_epoch)
            log(f"\n[Epoch {epoch}/{args.epochs}]  lr {lr_now:g}")

            auditor.start_phase("train", len(train_loader))
            train_loss = train_one_epoch(model, optimizer, train_loader, device, scaler=scaler,
                                         on_batch=auditor.on_batch, freeze_bn=args.freeze_bn)
            loss_components = auditor.epoch_loss_components()

            val_map = val_map50 = None
            coco_stats = {}
            per_class_ap = {}
            per_class_coco = {}

            if is_eval_epoch:
                auditor.start_phase("eval", len(valid_loader))
                if args.metric == "coco":
                    coco_stats = evaluate_coco(
                        model, valid_loader, device, valid_dataset.coco_gt,
                        image_ids=valid_dataset.coco_image_ids, with_masks=cfg.with_masks,
                        on_batch=auditor.on_batch, per_class=per_class_coco,
                    )
                    # El checkpoint se elige por el AP@0.5:0.95 de --select-by.
                    selected = coco_stats.get(args.select_by, {})
                    val_map = selected.get("AP", 0.0)
                    val_map50 = selected.get("AP50", 0.0)
                else:
                    val_map50, per_class_ap = evaluate(model, valid_loader, device)
                    val_map = val_map50

            if lr_scheduler is not None:
                lr_scheduler.step()

            epoch_time = time.time() - epoch_start
            elapsed = time.time() - start_time
            eta_seconds = (elapsed / epoch) * (args.epochs - epoch)

            is_best = val_map is not None and val_map > best_map
            status = " * NEW BEST!" if is_best else ""

            if val_map is None:
                map_text = "eval skipped"
            elif args.metric == "coco":
                box = coco_stats.get("bbox", {})
                map_text = f"box AP {box.get('AP', 0.0):.4f} | box AP50 {box.get('AP50', 0.0):.4f}"
                if coco_stats.get("segm"):
                    map_text += (f" | mask AP {coco_stats['segm']['AP']:.4f}"
                                 f" | mask AP50 {coco_stats['segm']['AP50']:.4f}")
                map_text += status
            else:
                map_text = f"mAP@0.5 {val_map:.4f}{status}"

            log(f"\n  Loss: {train_loss:.4f}  |  {map_text}")
            if loss_components:
                log("  Loss terms: " + "  ".join(
                    f"{k.replace('loss_', '')} {v:.4f}" for k, v in sorted(loss_components.items())))
            for iou_type, label in (("bbox", "box"), ("segm", "mask")):
                if per_class_coco.get(iou_type):
                    log(f"  {label} AP per class: " + format_per_class(per_class_coco[iou_type]))
            log(f"  Time: {format_duration(epoch_time)}  |  Elapsed: {format_duration(elapsed)}"
                f"  |  ETA: {format_duration(eta_seconds)}\n")

            record = {
                "epoch": epoch,
                "train_loss": train_loss,
                "loss_components": loss_components,
                "lr": lr_now,
                "epoch_time_s": round(epoch_time, 1),
                "gpu_peak_memory_gb": auditor.peak_gpu_memory_gb(),
                "metric": args.metric,
                "select_by": args.select_by,
                "val_map": val_map,      # AP@0.5:0.95 de --select-by, o el mAP@0.5 simple
                "val_map50": val_map50,
                "is_best": is_best,
            }
            if coco_stats:
                record["coco"] = coco_stats
            if per_class_coco:
                record["per_class"] = per_class_coco  # {iou_type: {clase: AP, AP50, AP75, AR_100, instances}}
            if per_class_ap:
                record["per_class_ap"] = {str(k): v for k, v in sorted(per_class_ap.items())}
            history.append(record)

            torch.save(checkpoint_payload(epoch, val_map, val_map50, coco_stats),
                       os.path.join(args.output, "last_model.pth"))
            if is_best:
                best_map = val_map
                torch.save(checkpoint_payload(epoch, val_map, val_map50, coco_stats),
                           os.path.join(args.output, "best_model.pth"))

            with open(os.path.join(args.output, "metrics.json"), "w", encoding="utf-8") as f:
                json.dump(history, f, indent=2)
            auditor.end_epoch(record, is_best, val_map)

    except KeyboardInterrupt:
        auditor.finish("interrupted")
        raise
    except BaseException:
        auditor.finish("failed", error=traceback.format_exc())
        raise

    total_time = time.time() - start_time
    metric_label = (f"COCO {args.select_by} AP@0.5:0.95" if args.metric == "coco"
                    else "mAP@0.5 (simple)")
    best_epoch = auditor.best["epoch"] if auditor.best else None
    log(f"\n{'='*80}")
    log("Training complete.")
    log(f"  Best val {metric_label}: {best_map:.4f}  (epoch {best_epoch})")
    log(f"  Total time: {format_duration(total_time)}")
    log(f"  Checkpoints saved to: {args.output}")
    log(f"{'='*80}\n")
    auditor.finish("completed")
    return best_map


def main(cfg):
    """Punto de entrada que usan ambos envoltorios ``train.py``."""
    run_training(cfg, build_arg_parser(cfg).parse_args())

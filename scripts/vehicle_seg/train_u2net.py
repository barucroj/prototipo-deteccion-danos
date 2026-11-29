"""Fine-tuning de U2-Net para vehiculos con composiciones sinteticas (batch1/2 + fondos reales).

Uso:
  python scripts/vehicle_seg/train_u2net.py --iters 3000

Guarda:
  models/checkpoints/vehicle_seg/u2net_vehicle.pth   mejor checkpoint (IoU en validacion)
  models/checkpoints/vehicle_seg/runs/<nombre>/log.csv               perdida y metricas
  models/checkpoints/vehicle_seg/runs/<nombre>/val_samples/          ejemplos de validacion (entrada | GT | pred)
  models/checkpoints/vehicle_seg/runs/<nombre>/train_samples.jpg     muestras sinteticas de entrenamiento (control visual)
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.m1_preprocessing.vehicle_seg.model import WEIGHTS_DIR, _MEAN, _STD, load_u2net  # noqa: E402
from src.m1_preprocessing.vehicle_seg.train_data import CompositeVehicleDataset, load_split  # noqa: E402


def multi_bce(outputs, target):
    """Perdida del paper: BCE en la salida fusionada + 6 salidas laterales (deep supervision)."""
    losses = [F.binary_cross_entropy(o.float().clamp(1e-6, 1 - 1e-6), target) for o in outputs]
    return sum(losses), losses[0]


def iou_loss(pred, target):
    inter = (pred * target).sum((1, 2, 3))
    union = (pred + target - pred * target).sum((1, 2, 3))
    return (1 - inter / union.clamp(min=1e-6)).mean()


@torch.no_grad()
def evaluate(net, loader, device):
    net.eval()
    ious, maes, fms = [], [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            p = net(x)[0].float()
        mn = p.amin((2, 3), keepdim=True)
        mx = p.amax((2, 3), keepdim=True)
        p = (p - mn) / (mx - mn + 1e-8)  # normPRED como en inferencia
        b = (p >= 0.5).float()
        inter = (b * y).sum((1, 2, 3))
        union = ((b + y) > 0).float().sum((1, 2, 3))
        ious += (inter / union.clamp(min=1)).tolist()
        maes += (p - y).abs().mean((1, 2, 3)).tolist()
        prec = inter / b.sum((1, 2, 3)).clamp(min=1)
        rec = inter / y.sum((1, 2, 3)).clamp(min=1)
        fms += ((1.3 * prec * rec) / (0.3 * prec + rec).clamp(min=1e-6)).tolist()  # F-beta, beta^2=0.3
    net.train()
    return {"iou": float(np.mean(ious)), "mae": float(np.mean(maes)), "fbeta": float(np.mean(fms))}


def denorm(x):
    img = x.cpu().numpy().transpose(1, 2, 0) * _STD + _MEAN
    return (np.clip(img, 0, 1) * 255).astype(np.uint8)[:, :, ::-1]


@torch.no_grad()
def save_val_samples(net, ds, device, out: Path, n=8):
    out.mkdir(parents=True, exist_ok=True)
    net.eval()
    rows = []
    for i in range(min(n, len(ds))):
        x, y = ds[i]
        p = net(x[None].to(device))[0][0, 0].float().cpu().numpy()
        p = (p - p.min()) / (p.max() - p.min() + 1e-8)
        rows.append(np.hstack([denorm(x), cv2.cvtColor((y[0].numpy() * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR),
                               cv2.cvtColor((p * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)]))
    cv2.imwrite(str(out / "val.jpg"), np.vstack(rows))
    net.train()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=ROOT / "data/processed/vehicle_seg/train_src")
    ap.add_argument("--backgrounds", type=Path, default=ROOT / "data/processed/vehicle_seg/backgrounds")
    ap.add_argument("--name", default="u2net_vehicle")
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--size", type=int, default=320)
    ap.add_argument("--val-every", type=int, default=250)
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--workers", type=int, default=0, help="0 recomendado en Windows (cada worker carga CUDA)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run = ROOT / "models" / "checkpoints" / "vehicle_seg" / "runs" / args.name
    run.mkdir(parents=True, exist_ok=True)

    train_files, val_files = load_split(args.src, args.val_frac, args.seed)
    bgs = sorted(args.backgrounds.glob("*.jpg"))
    rng = random.Random(args.seed)
    rng.shuffle(bgs)
    n_vbg = max(1, len(bgs) // 10)
    val_bgs, train_bgs = bgs[:n_vbg], bgs[n_vbg:]  # fondos de validacion tampoco se ven en entrenamiento
    (run / "split.json").write_text(json.dumps({"train": train_files, "val": val_files,
                                                "n_train_bg": len(train_bgs), "n_val_bg": len(val_bgs)}, indent=1))
    print(f"train: {len(train_files)} imgs | val: {len(val_files)} imgs | fondos {len(train_bgs)}/{len(val_bgs)}")

    train_ds = CompositeVehicleDataset(args.src, train_files, train_bgs, args.size, length=args.iters * args.batch)
    val_ds = CompositeVehicleDataset(args.src, val_files, val_bgs, args.size, length=len(val_files) * 8, train=False)
    train_dl = DataLoader(train_ds, args.batch, shuffle=True, num_workers=args.workers,
                          persistent_workers=args.workers > 0, pin_memory=True, drop_last=True)
    val_dl = DataLoader(val_ds, args.batch, num_workers=args.workers)

    # Muestras de entrenamiento para revisar el compuesto
    xs = [train_ds[i] for i in range(8)]
    cv2.imwrite(str(run / "train_samples.jpg"), np.vstack([
        np.hstack([denorm(x), cv2.cvtColor((y[0].numpy() * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)]) for x, y in xs]))

    net = load_u2net("u2net", device)
    net.train()
    base = evaluate(net, val_dl, device)
    print(f"[baseline u2net preentrenado] {base}")

    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    warm = max(1, args.iters // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1.0, (i + 1) / warm) * 0.5 * (1 + np.cos(np.pi * min(i, args.iters) / args.iters)))

    log = open(run / "log.csv", "w", newline="", encoding="utf-8")
    writer = csv.writer(log)
    writer.writerow(["iter", "loss", "loss_fused", "val_iou", "val_mae", "val_fbeta", "lr", "elapsed_s"])
    writer.writerow([0, "", "", base["iou"], base["mae"], base["fbeta"], 0, 0])
    best, t0, run_loss, run_fused = base["iou"], time.time(), 0.0, 0.0
    best_path = WEIGHTS_DIR / f"{args.name}.pth"

    for it, (x, y) in enumerate(train_dl, 1):
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            outs = net(x)
        loss_bce, fused = multi_bce(outs, y)
        loss = loss_bce + iou_loss(outs[0].float(), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step()
        sched.step()
        run_loss += loss.item()
        run_fused += fused.item()

        if it % args.val_every == 0 or it == args.iters:
            m = evaluate(net, val_dl, device)
            n = args.val_every if it % args.val_every == 0 else it % args.val_every
            el = time.time() - t0
            writer.writerow([it, run_loss / n, run_fused / n, m["iou"], m["mae"], m["fbeta"], sched.get_last_lr()[0], el])
            log.flush()
            flag = ""
            if m["iou"] > best:
                best = m["iou"]
                torch.save(net.state_dict(), best_path)
                save_val_samples(net, val_ds, device, run / "val_samples")
                flag = " *mejor*"
            print(f"it {it:5d} | loss {run_loss / n:.4f} | val IoU {m['iou']:.4f} MAE {m['mae']:.4f} "
                  f"Fb {m['fbeta']:.4f} | {el / 60:.1f} min{flag}", flush=True)
            run_loss = run_fused = 0.0
        if it >= args.iters:
            break
    log.close()
    print(f"\nBaseline IoU {base['iou']:.4f} -> mejor IoU {best:.4f} | pesos: {best_path if best > base['iou'] else '(sin mejora)'}")


if __name__ == "__main__":
    main()

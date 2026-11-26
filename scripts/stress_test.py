"""Stress test of the whole system (M1 -> M4) on the reference laptop (RNF02, RNF03).

Three experiments, with both models loaded once:

1. **Size**: one real photo enlarged or reduced to a long side of 1333 ... 8000 px
   and used as A and B. Records time, GPU peak (allocated / reserved) and RAM of
   the process, and whether the pair finished or which error stopped it.
2. **Endurance**: ``--iterations`` pairs of ``batch_final`` in a row (cycling
   over the 53 pairs). Records time, GPU and RAM after each pair to look for a
   leak (memory that grows with every pair) and for slowdowns.
3. **Inspection** (RNF03): model loading plus ``--inspection-pairs`` pairs, timed as
   one inspection, compared with the 5-minute budget.

    ./venv_cuda/Scripts/python.exe scripts/stress_test.py -o docs/pruebas/1_con_pruebas_nuevas/04_estres/evidencia

Writes ``tamano.csv``, ``resistencia.csv``, ``resumen.json``, ``resumen.md`` and the figures.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys
import tempfile
import time

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import psutil  # noqa: E402
import torch  # noqa: E402

from src.pipeline.orchestrator import PairPipeline, PipelineSettings  # noqa: E402

BATCH_IMAGES = os.path.join(PROJECT_ROOT, "data", "raw", "own-data", "batch_final", "images")
DEFAULT_PHOTO = os.path.join(BATCH_IMAGES, "p38_b3-accent-left-front-door_B.jpg")
GPU_LIMIT_GB = 6.0  # RNF02
INSPECTION_BUDGET_S = 300.0  # RNF03
GB = 1024 ** 3

INK, MUTED, SERIES, BAD = "#1F2328", "#6E7781", "#2A6FDB", "#C2410C"


def ram_gb() -> float:
    return psutil.Process().memory_info().rss / GB


def run_pair(pipeline, path_a, path_b, settings):
    """Analyze one pair; return (seconds, error or None, number of damages in B)."""
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    try:
        result = pipeline.analyze_pair(path_a, path_b, settings, force=True)
        error, damages = None, len(result.b.analysis.report["danos"])
        del result
    except Exception as exc:  # the point of a stress test is to see what breaks
        error, damages = f"{type(exc).__name__}: {str(exc).splitlines()[0][:160]}", None
    seconds = time.perf_counter() - start
    torch.cuda.synchronize()
    return seconds, error, damages


def size_experiment(pipeline, photo, long_sides, settings, folder):
    base = cv2.imread(photo)
    rows = []
    for long_side in long_sides:
        height, width = base.shape[:2]
        scale = long_side / max(height, width)
        image = cv2.resize(base, (round(width * scale), round(height * scale)),
                           interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
        path_a = os.path.join(folder, f"A_{long_side}.jpg")
        path_b = os.path.join(folder, f"B_{long_side}.jpg")
        cv2.imwrite(path_a, image, [cv2.IMWRITE_JPEG_QUALITY, 95])
        cv2.imwrite(path_b, image, [cv2.IMWRITE_JPEG_QUALITY, 95])
        del image
        seconds, error, damages = run_pair(pipeline, path_a, path_b, settings)
        row = {"lado_largo": long_side, "ancho": round(width * scale), "alto": round(height * scale),
               "megapixeles": round(width * scale * height * scale / 1e6, 1),
               "segundos": round(seconds, 2),
               "gpu_pico_asignada_gb": round(torch.cuda.max_memory_allocated() / GB, 2),
               "gpu_pico_reservada_gb": round(torch.cuda.max_memory_reserved() / GB, 2),
               "ram_proceso_gb": round(ram_gb(), 2), "danos_b": damages,
               "resultado": "ok" if error is None else "falla", "error": error or ""}
        rows.append(row)
        print(f"[tamaño] {row['ancho']}x{row['alto']} ({row['megapixeles']} MP): {row['resultado']} "
              f"{row['segundos']} s, GPU {row['gpu_pico_reservada_gb']} GB, RAM {row['ram_proceso_gb']} GB {row['error']}",
              flush=True)
        os.remove(path_a)
        os.remove(path_b)
        torch.cuda.empty_cache()
    return rows


def batch_pairs():
    pairs = []
    for path_a in sorted(glob.glob(os.path.join(BATCH_IMAGES, "*_A.jpg"))):
        path_b = path_a[:-len("_A.jpg")] + "_B.jpg"
        if os.path.isfile(path_b):
            pairs.append((os.path.basename(path_a)[:-len("_A.jpg")], path_a, path_b))
    return pairs


def endurance_experiment(pipeline, pairs, iterations, settings):
    rows = []
    for i in range(iterations):
        name, path_a, path_b = pairs[i % len(pairs)]
        seconds, error, damages = run_pair(pipeline, path_a, path_b, settings)
        row = {"iteracion": i + 1, "par": name, "segundos": round(seconds, 3),
               "gpu_asignada_gb": round(torch.cuda.memory_allocated() / GB, 3),
               "gpu_reservada_gb": round(torch.cuda.memory_reserved() / GB, 3),
               "gpu_pico_reservada_gb": round(torch.cuda.max_memory_reserved() / GB, 3),
               "ram_proceso_gb": round(ram_gb(), 3), "danos_b": damages,
               "resultado": "ok" if error is None else "falla", "error": error or ""}
        rows.append(row)
        if (i + 1) % 10 == 0 or error:
            print(f"[resistencia] {i + 1}/{iterations} {name}: {row['segundos']} s, GPU {row['gpu_asignada_gb']} GB, "
                  f"RAM {row['ram_proceso_gb']} GB {row['error']}", flush=True)
    return rows


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def style(ax, title, ylabel, xlabel):
    ax.set_title(title, loc="left", color=INK, fontsize=11)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.set_xlabel(xlabel, color=MUTED)
    ax.grid(axis="y", color="#E5E7EB", linewidth=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#D0D7DE")
    ax.tick_params(colors=MUTED)


def plot_size(rows, folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ok = [r for r in rows if r["resultado"] == "ok"]
    failed = [r for r in rows if r["resultado"] != "ok"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), dpi=150)
    for ax, key, title, ylabel in ((axes[0], "segundos", "Tiempo por par", "segundos"),
                                   (axes[1], "gpu_pico_reservada_gb", "Pico de memoria de GPU (reservada)", "GB")):
        ax.plot([r["megapixeles"] for r in ok], [r[key] for r in ok], color=SERIES, linewidth=2, marker="o",
                markersize=7, label="par completado")
        if failed:
            ax.plot([r["megapixeles"] for r in failed], [r[key] for r in failed], linestyle="none", marker="X",
                    markersize=10, color=BAD, label="falla")
        style(ax, title, ylabel, "megapíxeles por foto")
    axes[1].axhline(GPU_LIMIT_GB, color=MUTED, linestyle="--", linewidth=1)
    axes[1].text(axes[1].get_xlim()[0], GPU_LIMIT_GB, " 6 GB de la GPU (RNF02)", color=MUTED, va="bottom", fontsize=8)
    axes[1].legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0, 0.92))
    fig.tight_layout()
    fig.savefig(os.path.join(folder, "estres_tamano.png"))
    plt.close(fig)


def plot_endurance(rows, folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = [r["iteracion"] for r in rows]
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), dpi=150, sharex=True)
    for ax, key, title, ylabel in ((axes[0], "segundos", "Tiempo de cada par", "segundos"),
                                   (axes[1], "gpu_asignada_gb", "Memoria de GPU asignada después de cada par", "GB"),
                                   (axes[2], "ram_proceso_gb", "RAM del proceso después de cada par", "GB")):
        ax.plot(x, [r[key] for r in rows], color=SERIES, linewidth=1.5)
        style(ax, title, ylabel, "par analizado (en orden)" if ax is axes[2] else "")
        ax.set_ylim(bottom=0)
    fig.tight_layout()
    fig.savefig(os.path.join(folder, "estres_resistencia.png"))
    plt.close(fig)


def summarize_endurance(rows, window=10):
    first, last = rows[:window], rows[-window:]

    def mean(rs, key):
        return round(float(np.mean([r[key] for r in rs])), 3)

    times = [r["segundos"] for r in rows]
    return {
        "pares": len(rows), "fallas": sum(r["resultado"] != "ok" for r in rows),
        "segundos_mediana": round(float(np.median(times)), 2),
        "segundos_p95": round(float(np.percentile(times, 95)), 2),
        "segundos_max": round(max(times), 2),
        "gpu_asignada_primeros": mean(first, "gpu_asignada_gb"), "gpu_asignada_ultimos": mean(last, "gpu_asignada_gb"),
        "ram_primeros": mean(first, "ram_proceso_gb"), "ram_ultimos": mean(last, "ram_proceso_gb"),
        "segundos_primeros": mean(first, "segundos"), "segundos_ultimos": mean(last, "segundos"),
        "gpu_pico_reservada_max": max(r["gpu_pico_reservada_gb"] for r in rows),
    }


def write_markdown(path, summary):
    size, endurance, inspection = summary["tamano"], summary["resistencia"], summary["inspeccion"]
    lines = ["# Resultados de la prueba de estrés", "",
             f"Equipo: {summary['equipo']['gpu']} ({summary['equipo']['gpu_gb']} GB), "
             f"RAM {summary['equipo']['ram_gb']} GB. Fecha: {summary['fecha']}.", "",
             f"Carga de los dos modelos: {summary['carga_modelos_s']} s.", "",
             "## 1. Tamaño de imagen", "",
             "| Foto (px) | MP | Resultado | Segundos | GPU pico asignada (GB) | GPU pico reservada (GB) | RAM proceso (GB) | Error |",
             "|---|---|---|---|---|---|---|---|"]
    for r in size:
        lines.append(f"| {r['ancho']}×{r['alto']} | {r['megapixeles']} | {r['resultado']} | {r['segundos']} | "
                     f"{r['gpu_pico_asignada_gb']} | {r['gpu_pico_reservada_gb']} | {r['ram_proceso_gb']} | {r['error']} |")
    e = endurance
    lines += ["", f"## 2. Resistencia ({e['pares']} pares seguidos)", "",
              "| Medida | Primeros 10 pares | Últimos 10 pares |", "|---|---|---|",
              f"| Segundos por par (media) | {e['segundos_primeros']} | {e['segundos_ultimos']} |",
              f"| GPU asignada (GB) | {e['gpu_asignada_primeros']} | {e['gpu_asignada_ultimos']} |",
              f"| RAM del proceso (GB) | {e['ram_primeros']} | {e['ram_ultimos']} |", "",
              f"Fallas: {e['fallas']}. Tiempo por par: mediana {e['segundos_mediana']} s, p95 {e['segundos_p95']} s, "
              f"máximo {e['segundos_max']} s. Pico de GPU reservada en toda la corrida: {e['gpu_pico_reservada_max']} GB.",
              "", f"## 3. Inspección (RNF03: ≤ {INSPECTION_BUDGET_S:.0f} s)", "",
              f"Carga de modelos + {inspection['pares']} pares: **{inspection['segundos']} s** "
              f"→ {'cumple' if inspection['cumple'] else 'NO cumple'}."]
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-o", "--output", required=True)
    parser.add_argument("--photo", default=DEFAULT_PHOTO, help="photo enlarged/reduced in the size experiment")
    parser.add_argument("--long-sides", type=int, nargs="+", default=[1333, 2000, 3000, 4032, 6000, 8000, 10000])
    parser.add_argument("--iterations", type=int, default=106, help="pairs in a row (106 = two rounds of batch_final)")
    parser.add_argument("--inspection-pairs", type=int, default=8)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        print("Se necesita una GPU CUDA (equipo de referencia de RNF02).")
        return 1
    os.makedirs(args.output, exist_ok=True)
    settings = PipelineSettings()
    pairs = batch_pairs()

    # 3. inspection first, from a cold start: model loading counts for the user.
    start = time.perf_counter()
    pipeline = PairPipeline.from_checkpoints()
    load_seconds = time.perf_counter() - start
    for _, path_a, path_b in pairs[:args.inspection_pairs]:
        pipeline.analyze_pair(path_a, path_b, settings, force=True)
    inspection_seconds = time.perf_counter() - start
    print(f"[inspección] carga {load_seconds:.1f} s + {args.inspection_pairs} pares = {inspection_seconds:.1f} s", flush=True)

    with tempfile.TemporaryDirectory() as folder:
        size_rows = size_experiment(pipeline, args.photo, args.long_sides, settings, folder)
    endurance_rows = endurance_experiment(pipeline, pairs, args.iterations, settings)

    write_csv(os.path.join(args.output, "tamano.csv"), size_rows)
    write_csv(os.path.join(args.output, "resistencia.csv"), endurance_rows)
    plot_size(size_rows, args.output)
    plot_endurance(endurance_rows, args.output)
    props = torch.cuda.get_device_properties(0)
    summary = {
        "fecha": time.strftime("%Y-%m-%d %H:%M"),
        "equipo": {"gpu": props.name, "gpu_gb": round(props.total_memory / GB, 1),
                   "ram_gb": round(psutil.virtual_memory().total / GB, 1)},
        "carga_modelos_s": round(load_seconds, 1),
        "inspeccion": {"pares": args.inspection_pairs, "segundos": round(inspection_seconds, 1),
                       "presupuesto_s": INSPECTION_BUDGET_S, "cumple": inspection_seconds <= INSPECTION_BUDGET_S},
        "tamano": size_rows,
        "resistencia": summarize_endurance(endurance_rows),
    }
    with open(os.path.join(args.output, "resumen.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
    write_markdown(os.path.join(args.output, "resumen.md"), summary)
    print(f"Listo: {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

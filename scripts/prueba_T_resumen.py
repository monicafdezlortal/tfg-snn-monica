"""
Prueba (rama prueba-T) - resumen por T de results/prueba_T/T<TTT>_seed<N>/.

Escribe en results/prueba_T/:
  resumen.csv          una fila por T: media y desviacion (poblacional, como
                       aggregate_seeds.py) de cada metrica
  tabla_resumen.md     la misma tabla en Markdown
  accuracy_vs_T.png    accuracy de test frente a T (media +- desviacion),
                       con la ANN equivalente (02, 4 canales) como referencia

Uso: C:\\venvs\\snn_env\\Scripts\\python scripts/prueba_T_resumen.py
"""

import csv
import glob
import json
import os
import re
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, "results", "prueba_T")
RUN_RE = re.compile(r"T(\d+)_seed(\d+)$")

INK, MUTED, GRID = "#1F2328", "#6B7280", "#E5E7EB"
SERIES, REF = "#2F5FD0", "#8A8F98"


def ann_reference():
    with open(os.path.join(REPO, "results", "summary.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["experimento"] == "02_ann_cross_subject" and r["canales"] == "4ch":
                return float(r["accuracy_media"]), float(r["accuracy_std"])
    return None


def main():
    runs = defaultdict(list)
    for path in sorted(glob.glob(os.path.join(OUT, "T*_seed*", "metrics.json"))):
        m = RUN_RE.search(os.path.basename(os.path.dirname(path)))
        with open(path, encoding="utf-8") as f:
            runs[int(m.group(1))].append(json.load(f))
    if not runs:
        raise SystemExit("No hay resultados en results/prueba_T/")

    def ms(vals):
        return float(np.mean(vals)), float(np.std(vals))

    rows = []
    for T in sorted(runs):
        rs = runs[T]
        g = lambda f: ms([f(r) for r in rs])
        row = {"T": T, "n_semillas": len(rs), "semillas": " ".join(str(r["seed"]) for r in rs)}
        for name, f in [
            ("accuracy", lambda r: r["accuracy"]),
            ("f1_macro", lambda r: r["f1_macro"]),
            ("best_epoch", lambda r: r["best_epoch"]),
            ("train_s_por_epoch", lambda r: r["tiempos"]["train_s_por_epoch_media"]),
            ("val_s_por_epoch", lambda r: r["tiempos"]["val_s_por_epoch_media"]),
            ("inferencia_ms_por_muestra", lambda r: r["tiempos"]["test_inferencia_ms_por_muestra"]),
            ("tasa_lif1_por_paso", lambda r: r["tasa_spikes_test"]["lif1"]["tasa_media_por_paso"]),
            ("tasa_lif2_por_paso", lambda r: r["tasa_spikes_test"]["lif2"]["tasa_media_por_paso"]),
            ("spikes_lif1_por_muestra", lambda r: r["tasa_spikes_test"]["lif1"]["tasa_media_por_paso"] * r["T"]),
            ("pct_silenciosas_lif1", lambda r: r["tasa_spikes_test"]["lif1"]["pct_neuronas_silenciosas"]),
            ("pct_silenciosas_lif2", lambda r: r["tasa_spikes_test"]["lif2"]["pct_neuronas_silenciosas"]),
        ]:
            row[f"{name}_media"], row[f"{name}_std"] = g(f)
        rows.append(row)

    with open(os.path.join(OUT, "resumen.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})

    pm = lambda r, k, d: f"{r[k + '_media']:.{d}f} ± {r[k + '_std']:.{d}f}"
    lines = ["| T | Semillas | Accuracy | F1 macro | Mejor epoch | Entrenamiento (s/epoch) | "
             "Inferencia test (ms/muestra) | Tasa capa oculta 1 (spikes/paso) | "
             "Spikes por neurona y muestra, capa 1 | Tasa capa oculta 2 (spikes/paso) |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['T']} | {r['n_semillas']} | {pm(r, 'accuracy', 4)} | {pm(r, 'f1_macro', 4)} | "
                     f"{pm(r, 'best_epoch', 1)} | {pm(r, 'train_s_por_epoch', 1)} | "
                     f"{pm(r, 'inferencia_ms_por_muestra', 3)} | {pm(r, 'tasa_lif1_por_paso', 3)} | "
                     f"{pm(r, 'spikes_lif1_por_muestra', 1)} | {pm(r, 'tasa_lif2_por_paso', 3)} |")
    with open(os.path.join(OUT, "tabla_resumen.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))

    # --- figura ---
    Ts = np.array([r["T"] for r in rows])
    acc = np.array([r["accuracy_media"] for r in rows])
    sd = np.array([r["accuracy_std"] for r in rows])
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=150)
    ann = ann_reference()
    if ann:
        ax.axhline(ann[0], color=REF, lw=1.5, ls=(0, (4, 3)), zorder=1)
        ax.text(Ts.min() / 1.3, ann[0], f"  ANN equivalente (02, 4 canales): {ann[0]:.3f}",
                color=MUTED, va="bottom", ha="left", fontsize=8.5)
    ax.errorbar(Ts, acc, yerr=sd, color=SERIES, lw=2, marker="o", ms=6, capsize=4,
                capthick=1.5, elinewidth=1.5, zorder=3,
                markeredgecolor="white", markeredgewidth=1.5)
    for T, a in zip(Ts, acc):
        if T in (Ts.min(), 50, Ts.max()):
            ax.annotate(f"{a:.3f}", (T, a), textcoords="offset points", xytext=(0, 10),
                        ha="center", fontsize=8.5, color=INK)
    ax.set_xscale("log")
    ax.set_xticks(Ts)
    ax.set_xticklabels([str(t) for t in Ts])
    ax.minorticks_off()
    ax.set_xlabel("T (pasos temporales del rate coding, escala log)", color=INK)
    ax.set_ylabel("Accuracy de test (sujetos 1-3)", color=INK)
    n_seeds = sorted({r["n_semillas"] for r in rows})
    ax.set_title(f"SNN 4 canales: accuracy frente a T (media ± desv., "
                 f"{'/'.join(map(str, n_seeds))} semillas)",
                 color=INK, fontsize=11, loc="left")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)
    ax.set_xlim(Ts.min() / 1.4, Ts.max() * 1.4)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "accuracy_vs_T.png"), bbox_inches="tight")
    print(f"\nGuardado en {OUT}: resumen.csv, tabla_resumen.md, accuracy_vs_T.png")


if __name__ == "__main__":
    main()

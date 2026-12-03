"""
Experimento 05e - importa al repositorio los resultados medidos en la placa
(paso 9 de akida/CHECKLIST.md).

1. Copia cada carpeta paquete_placa/resultados/<fecha>/ a
   results/05e_akida_hardware/<fecha>/, y el log de la medida completa dentro
   de su carpeta. Los latencias_ms_*.npy se copian pero no van a git (*.npy en
   .gitignore).
2. De la medida completa (todas las muestras, sin --prueba-en-seco), escribe un
   resultado por semilla en el formato del resto de experimentos:
     results/05e_akida_hardware/<4ch|62ch>_<entrada>_seed<N>/
       config.json, metrics.json, confusion_matrix.csv
   para que scripts/aggregate_seeds.py incluya 05e en results/summary.csv.

Uso (entorno .venv-akida, desde la raiz del repo):
  .venv-akida\\Scripts\\python scripts/05e_importar_resultados.py
  .venv-akida\\Scripts\\python scripts/05e_importar_resultados.py --src <ruta>/paquete_placa
"""

import argparse
import csv
import json
import shutil
from pathlib import Path

import numpy as np

from eeg_emotion.results import save_run

REPO = Path(__file__).resolve().parents[1]
DEST = REPO / "results" / "05e_akida_hardware"
EXPERIMENT = "05e_akida_hardware"
MODEL = "MLP32_akida_hw"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", default=str(REPO / "paquete_placa"),
                   help="carpeta del paquete con resultados/ y resultados_log_*.txt")
    return p.parse_args()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def f1_from_cm(cm):
    cm = np.asarray(cm)
    denom = cm.sum(0) + cm.sum(1)
    return np.where(denom > 0, 2 * np.diag(cm) / np.maximum(denom, 1), 0.0)


def is_full_run(run):
    e = read_json(run / "entorno.json")
    a = e["argumentos"]
    return (not e["prueba_en_seco"] and a["max_samples"] is None and "precision" in a["fases"]
            and read_json(run / "resumen.json")["status"] == "completed")


def main():
    args = parse_args()
    src = Path(args.src)
    runs = sorted(p for p in (src / "resultados").iterdir() if p.is_dir())
    if not runs:
        raise SystemExit(f"No hay carpetas en {src / 'resultados'}")

    # --- 1. copiar ---
    for run in runs:
        out = DEST / run.name
        shutil.copytree(run, out, dirs_exist_ok=True)
        log = src / f"resultados_log_{run.name}.txt"
        if log.exists():
            shutil.copyfile(log, out / log.name)
        print(f"copiado {run.name}" + (f" + {log.name}" if log.exists() else "")
              + ("  (medida completa)" if is_full_run(run) else "  (prueba)"))

    # --- 2. un resultado por semilla de la ultima medida completa ---
    full = [r for r in runs if is_full_run(r)]
    if not full:
        raise SystemExit("Ninguna carpeta es una medida completa: no se escribe nada por semilla")
    run = full[-1]
    entorno, resumen = read_json(run / "entorno.json"), read_json(run / "resumen.json")
    manifest = entorno["manifest"]
    clases = manifest["clases"]
    by_id = {m["id"]: m for m in manifest["modelos"]}
    rows = list(csv.DictReader(open(run / "precision_placa.csv", encoding="utf-8")))
    for r in rows:
        if r["status"] != "completed":
            raise SystemExit(f"{r['modelo']}: status {r['status']} en {run.name}")
        m = by_id[r["modelo"]]
        cm = resumen["matrices_confusion_placa"][r["modelo"]]
        f1 = f1_from_cm(cm)
        acc = float(np.trace(cm) / np.sum(cm))
        assert abs(acc - float(r["accuracy_placa"])) < 1e-12
        assert abs(float(f1.mean()) - float(r["f1_macro_placa"])) < 1e-12
        config = {
            "experiment": EXPERIMENT, "model": MODEL, "channels": m["canales"], "seed": m["semilla"],
            "variant": m["entrada"], "input": "uint8 con valores 0..15",
            "source_model": m["origen"] + "/model.fbz",
            "backend": "placa BrainChip AKD1000 (PCIe) en Raspberry Pi 5",
            "mapeo": "model.map(device, hw_only=True), MapMode por defecto",
            "medida": f"results/{EXPERIMENT}/{run.name}",
            "fecha": entorno["inicio"], "placa_version": entorno["placa_version"],
            "secuencias": int(r["secuencias"]), "programa_bytes": int(r["programa_bytes"]),
            "versions": {"akida": entorno["akida"], "numpy": entorno["numpy"],
                         "python": entorno["python"].split()[0], "platform": entorno["platform"]},
        }
        metrics = {
            "seed": m["semilla"], "accuracy": acc, "f1_macro": float(f1.mean()),
            "f1_per_class": {c: float(v) for c, v in zip(clases, f1)},
            "confusion_matrix": cm, "n_test": int(r["n_muestras"]),
            "accuracy_05d": float(r["accuracy_simulador"]),
            "coincidencia_vs_05d": float(r["coincidencia_vs_simulador"]),
            "logits_identicos_vs_05d": float(r["logits_identicos"]),
            "max_dif_logits_vs_05d": float(r["max_dif_logits"]),
            "seconds": float(r["seconds"]),
        }
        save_run(str(DEST / f"{r['modelo']}"), config, metrics)
    print(f"\n{len(rows)} resultados por semilla de {run.name} en {DEST}")


if __name__ == "__main__":
    main()

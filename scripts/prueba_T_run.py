"""
Prueba (rama prueba-T) - lanza scripts/prueba_T_snn.py para todos los T y
semillas, de noche y sin vigilancia.

  1. T=50 con las semillas 0-4 y comparacion exacta con el experimento 03
     (accuracy, F1, matriz de confusion, test_loss, mejor epoch e historial).
     Si algo no coincide, para aqui (codigo 3) y lo deja en
     results/prueba_T/verificacion_T50.json.
  2. El resto de T, de menor a mayor (T=200 al final).
  3. scripts/prueba_T_resumen.py (tabla y figura).

5 procesos a la vez con 3 hilos de torch cada uno (como el experimento 03).
Mientras corre, pide a Windows que no se suspenda (SetThreadExecutionState;
no cambia la configuracion de energia). Si se corta, al relanzarlo se salta
las ejecuciones que ya tienen metrics.json.

Uso (entorno con torch):
  C:\\venvs\\snn_env\\Scripts\\python scripts/prueba_T_run.py
  C:\\venvs\\snn_env\\Scripts\\python scripts/prueba_T_run.py --T 35    (solo esos T)
Logs: results/prueba_T/logs/ (runner.log y uno por ejecucion; no van a git)
"""

import argparse
import ctypes
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results" / "prueba_T"
LOGS = OUT / "logs"
REF = REPO / "results" / "03_snn_cross_subject"
T_VERIF = 50
T_REST = [1, 2, 5, 10, 25, 100, 200]
SEEDS = [0, 1, 2, 3, 4]
KEYS = ["accuracy", "f1_macro", "f1_per_class", "confusion_matrix", "test_loss",
        "best_val_acc", "best_epoch", "history"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--T", type=int, nargs="+", default=T_REST,
                   help="valores de T de la fase 2 (por defecto %(default)s)")
    return p.parse_args()


def log(msg):
    line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    with open(LOGS / "runner.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def keep_awake(on):
    if os.name == "nt":
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(
            ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if on else 0))


def run_dir(T, seed):
    return OUT / f"T{T:03d}_seed{seed}"


def done(T, seed):
    return (run_dir(T, seed) / "metrics.json").exists()


def run_pool(jobs, workers, threads):
    env = {**os.environ, "OMP_NUM_THREADS": str(threads), "MKL_NUM_THREADS": str(threads),
           "PYTHONIOENCODING": "utf-8"}
    pending, running, failed = list(jobs), {}, []
    while pending or running:
        while pending and len(running) < workers:
            T, s = pending.pop(0)
            f = open(LOGS / f"T{T:03d}_seed{s}.log", "w", encoding="utf-8")
            p = subprocess.Popen([sys.executable, "-u", str(REPO / "scripts" / "prueba_T_snn.py"),
                                  "--T", str(T), "--seed", str(s)],
                                 cwd=REPO, env=env, stdout=f, stderr=subprocess.STDOUT)
            running[p] = (T, s, f, time.time())
            log(f"inicio  T={T:3d} semilla {s}  ({len(pending)} en cola)")
        time.sleep(10)
        for p in [p for p in running if p.poll() is not None]:
            T, s, f, t0 = running.pop(p)
            f.close()
            mins = (time.time() - t0) / 60
            ok = p.returncode == 0 and done(T, s)
            if not ok:
                failed.append((T, s))
            log(f"{'fin   ' if ok else 'FALLO '}  T={T:3d} semilla {s}  {mins:.1f} min"
                + ("" if ok else f"  (codigo {p.returncode}, ver logs/T{T:03d}_seed{s}.log)"))
    return failed


def verify_t50():
    report, ok = {}, True
    for s in SEEDS:
        a = json.loads((REF / f"4ch_seed{s}" / "metrics.json").read_text(encoding="utf-8"))
        b = json.loads((run_dir(T_VERIF, s) / "metrics.json").read_text(encoding="utf-8"))
        diff = [k for k in KEYS if a.get(k) != b.get(k)]
        report[f"seed{s}"] = {"identico": not diff, "claves_distintas": diff,
                              "accuracy_03": a["accuracy"], "accuracy_prueba": b["accuracy"]}
        ok &= not diff
    (OUT / "verificacion_T50.json").write_text(
        json.dumps({"identico_en_todas": ok, "comparado": KEYS, "semillas": report},
                   indent=2, ensure_ascii=False), encoding="utf-8")
    return ok, report


def main():
    args = parse_args()
    LOGS.mkdir(parents=True, exist_ok=True)
    keep_awake(True)
    try:
        log(f"=== prueba_T: T={T_VERIF} (verificacion) y luego {args.T}; semillas {SEEDS}; "
            f"{args.workers} procesos x {args.threads} hilos ===")
        failed = run_pool([(T_VERIF, s) for s in SEEDS if not done(T_VERIF, s)],
                          args.workers, args.threads)
        if failed:
            log(f"PARO: fallaron ejecuciones de T=50: {failed}")
            return 3
        ok, report = verify_t50()
        for s, r in report.items():
            log(f"verificacion T=50 {s}: {'IDENTICO' if r['identico'] else 'DISTINTO ' + str(r['claves_distintas'])}"
                f"  (03 {r['accuracy_03']:.4f} / prueba {r['accuracy_prueba']:.4f})")
        if not ok:
            log("PARO: T=50 no reproduce el experimento 03 (ver verificacion_T50.json)")
            return 3
        log("T=50 reproduce exactamente el experimento 03. Sigo con el resto de T.")

        failed = run_pool([(T, s) for T in args.T for s in SEEDS if not done(T, s)],
                          args.workers, args.threads)
        log("resumen: scripts/prueba_T_resumen.py")
        subprocess.run([sys.executable, str(REPO / "scripts" / "prueba_T_resumen.py")], cwd=REPO,
                       env={**os.environ, "PYTHONIOENCODING": "utf-8"})
        log(f"=== terminado; fallos: {failed or 'ninguno'} ===")
        return 1 if failed else 0
    finally:
        keep_awake(False)


if __name__ == "__main__":
    raise SystemExit(main())

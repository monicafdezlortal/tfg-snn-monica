#!/usr/bin/env python3
"""
Experimento 05e - los modelos .fbz de 05d en la placa BrainChip AKD1000
(Raspberry Pi 5 + AKD1000).

Se ejecuta dentro de la carpeta paquete_placa/ que crea
scripts/05e_preparar_paquete.py en el PC. El paquete lleva los .fbz, las
entradas de test ya cuantizadas (uint8, 0..15), las etiquetas, las salidas del
simulador (05d) y manifest.json. Solo necesita akida y numpy: no usa el resto
del repositorio, TensorFlow ni SEED en bruto.

Fases, en este orden:
  0. Comprobaciones. Si alguna falla, para sin medir nada (codigo de salida 2):
       - integridad de los ficheros (SHA256SUMS)
       - que se detecta la placa AKD1000
       - que el governor de la CPU queda en "performance" (hace falta sudo;
         --no-governor lo salta y lo deja anotado)
  1. Precision en placa: los 10 modelos (4 y 62 canales x semillas 0-4),
     mapeados con hw_only=True, sobre todo el test. Compara con el simulador:
     % de predicciones que coinciden y % de logits identicos.
  2. Barrido de 9 modos (ClockMode x MapMode) x 5 repeticiones, solo con la
     semilla 0 (un modelo de 4 canales y otro de 62). Medida de Alvaro Poveda
     (akida-model-deployment-pipeline, run_hardware_sweep), en cada repeticion:
       cargar el .fbz, fijar el reloj, activar la medida de potencia, mapear
       con hw_only=True, 5 muestras de calentamiento, latencia de predict
       muestra a muestra y una pasada en lote para la potencia.
     Energia estimada (uJ) = potencia media (mW) x latencia media (ms).
La latencia es la observada desde el host alrededor de model.predict (no la
interna del chip) y la potencia es la que da la API de Akida, no la de todo
el sistema.

Uso (en la Raspberry Pi, desde paquete_placa/; ver CHECKLIST.md):
  sudo -E $PY 05e_akida_hardware.py                      # todo
  sudo -E $PY 05e_akida_hardware.py --max-samples 1000 --repeats 1   # prueba rapida
  sudo -E $PY 05e_akida_hardware.py --fases precision    # solo la fase 1
  $PY 05e_akida_hardware.py --prueba-en-seco             # sin placa (PC)
--prueba-en-seco usa el AKD1000 virtual del SDK para mapear (hw_only=True) y
el simulador para ejecutar: comprueba todo menos el chip. Sus latencias no
valen como medida.

Salida: resultados/<AAAAMMDD_HHMMSS>/ dentro del paquete
  entorno.json              versiones, placa, governor antes/despues, Raspberry
  precision_placa.csv       fase 1: una fila por modelo
  barrido_repeticiones.csv  fase 2: una fila por repeticion
  barrido_9modos.csv        fase 2: media y desviacion por modelo y modo
  resumen.json              estado, precision por canales, modo de menor energia, avisos
  latencias_ms_<modelo>.npy latencia de cada muestra (modo, repeticion, muestra)
Codigos de salida: 0 todo bien; 1 alguna medida fallo; 2 parado en las comprobaciones.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CLOCKS = ["Performance", "Economy", "LowPower"]
MAPS = ["AllNps", "HwPr", "Minimal"]
FASES = ["precision", "barrido"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--paquete", default=str(HERE),
                   help="carpeta del paquete (por defecto, la de este script)")
    p.add_argument("--fases", nargs="+", choices=FASES, default=FASES)
    p.add_argument("--semilla-barrido", type=int, default=0)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--max-samples", type=int, default=None,
                   help="usar solo las primeras N muestras de test (pruebas)")
    p.add_argument("--no-governor", action="store_true",
                   help="no tocar el governor de la CPU (queda anotado)")
    p.add_argument("--prueba-en-seco", action="store_true",
                   help="sin placa: AKD1000 virtual para mapear y simulador para ejecutar")
    p.add_argument("--out", default=None,
                   help="carpeta de salida (por defecto resultados/<fecha> en el paquete)")
    return p.parse_args()


# ------------------------------------------------------------ utilidades
def is_number(v):
    return isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool) \
        and math.isfinite(float(v))


def run_cmd(args):
    try:
        r = subprocess.run(args, capture_output=True, text=True, timeout=5)
        return r.stdout.strip() if r.returncode == 0 else f"error: {r.stderr.strip()}"
    except Exception as exc:
        return f"no disponible: {type(exc).__name__}"


def rpi_state():
    return {"temp": run_cmd(["vcgencmd", "measure_temp"]),
            "arm_clock": run_cmd(["vcgencmd", "measure_clock", "arm"]),
            "throttled": run_cmd(["vcgencmd", "get_throttled"])}


def cpu_files(name):
    return sorted(Path("/sys/devices/system/cpu").glob(f"cpu*/cpufreq/{name}"))


def read_cpu(name):
    out = {}
    for p in cpu_files(name):
        try:
            out[p.parts[-3]] = p.read_text(encoding="utf-8").strip()
        except Exception as exc:
            out[p.parts[-3]] = f"error: {exc!r}"
    return out


def governor_ok(gov):
    return bool(gov) and all(v == "performance" for v in gov.values())


def set_governor_performance():
    before, errors = read_cpu("scaling_governor"), {}
    for p in cpu_files("scaling_governor"):
        try:
            p.write_text("performance\n", encoding="utf-8")
        except Exception as exc:
            errors[p.parts[-3]] = f"{type(exc).__name__}: {exc}"
    after = read_cpu("scaling_governor")
    return {"antes": before, "despues": after, "errores": errors,
            "todo_performance": governor_ok(after)}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_integrity(pkg):
    sums = pkg / "SHA256SUMS"
    if not sums.exists():
        return 0, ["falta SHA256SUMS"]
    n, bad = 0, []
    for line in sums.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, name = line.split(maxsplit=1)
        name = name.strip().lstrip("*")
        n += 1
        if not (pkg / name).exists():
            bad.append(f"falta {name}")
        elif sha256(pkg / name) != digest:
            bad.append(f"sha256 distinto: {name}")
    return n, bad


def metrics(y, pred, n_classes):
    cm = np.zeros((n_classes, n_classes), dtype=int)
    np.add.at(cm, (y, pred), 1)
    tp = np.diag(cm)
    denom = cm.sum(0) + cm.sum(1)
    f1 = np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)
    return {"accuracy": float(np.mean(pred == y)), "f1_macro": float(np.mean(f1)),
            "confusion_matrix": cm.tolist()}


def power_summary(model):
    """Potencia de la API de Akida tras una pasada (como summarize_power de Alvaro)."""
    stats = getattr(model, "statistics", None)
    powers = getattr(stats, "powers", None)
    d = {}
    if isinstance(powers, dict):
        d = {str(k): float(v) for k, v in powers.items() if is_number(v)}
    elif powers is not None:
        for k in ("Avg", "Min", "Max", "avg", "min", "max"):
            v = getattr(powers, k, None)
            if is_number(v):
                d[k] = float(v)
    return {"power_mw_mean": d.get("Avg", d.get("avg")),
            "power_mw_floor": d.get("Min", d.get("min")), "power_raw": d}


def write_csv(path, rows):
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def stop(msg):
    bar = "=" * 72
    print(f"\n{bar}\n{msg.strip()}\n{bar}\n", file=sys.stderr)
    return 2


NO_BOARD = """
NO SE DETECTA LA PLACA AKD1000: se para aqui y no se ha medido nada.
Comprueba, en este orden:
  1. lspci | grep -i brainchip     -> la placa aparece en el bus PCIe
  2. lsmod | grep -i akida         -> el driver esta cargado
  3. ls -l /dev/akd*               -> existe el dispositivo
  4. $PY -c "import akida; print(akida.devices())"
Si falla 1: apaga la Raspberry y revisa la conexion de la placa.
Si falla 2 o 3: vuelve a instalar o cargar el driver (manual de akd1000-bringup).
Para probar el script sin placa: --prueba-en-seco
"""


# ------------------------------------------------------------ modelos
class Paquete:
    def __init__(self, pkg, max_samples):
        self.pkg = pkg
        self.manifest = json.loads((pkg / "manifest.json").read_text(encoding="utf-8"))
        self.n_classes = len(self.manifest["clases"])
        self.max_samples = max_samples
        self._data = {}

    @property
    def modelos(self):
        return self.manifest["modelos"]

    def data(self, m):
        """(X uint8 0..15, y, logits del simulador) del modelo m, con --max-samples."""
        key = m["datos"]
        if key not in self._data:
            d = self.manifest["datos"][key]
            X = np.load(self.pkg / d["entradas"])
            y = np.load(self.pkg / d["etiquetas"]).astype(np.int64)
            if X.dtype != np.uint8 or X.ndim != 2 or X.min() < 0 or X.max() > 15:
                raise ValueError(f"{d['entradas']}: se esperaba uint8 (N, F) en 0..15, "
                                 f"hay {X.dtype} {X.shape} en {X.min()}..{X.max()}")
            if len(X) != len(y):
                raise ValueError(f"{key}: {len(X)} entradas y {len(y)} etiquetas")
            self._data[key] = (np.ascontiguousarray(X), y)
        X, y = self._data[key]
        sim = np.load(self.pkg / m["sim_logits"]).astype(np.float32)
        n = self.max_samples or len(y)
        return X[:n], y[:n], sim[:n]


def load_mapped(akida, fbz, device, map_mode, dry):
    """Carga el .fbz y lo mapea con hw_only=True (falla si algo no cabe en el chip).
    En la prueba en seco se mapea al AKD1000 virtual y se ejecuta en el simulador."""
    model = akida.Model(str(fbz))
    kwargs = {"hw_only": True}
    if map_mode is not None:
        kwargs["mode"] = map_mode
    model.map(device, **kwargs)
    seqs = list(getattr(model, "sequences", []) or [])
    info = {"secuencias": len(seqs),
            "backend": ";".join(str(getattr(s, "backend", "")) for s in seqs),
            "programa_bytes": sum(len(s.program) for s in seqs if getattr(s, "program", None))}
    if dry:
        model = akida.Model(str(fbz))
    return model, info


def predict(model, X):
    out = model.predict(np.ascontiguousarray(X, dtype=np.uint8))
    return np.asarray(out, dtype=np.float32).reshape(len(X), -1)


# ------------------------------------------------------------ fase 1
def fase_precision(akida, paq, device, dry, out_dir, avisos):
    rows, cms = [], {}
    print(f"\n--- Fase 1: precision en {'simulador (prueba en seco)' if dry else 'placa'}, "
          f"{len(paq.modelos)} modelos ---")
    for m in paq.modelos:
        row = {"modelo": m["id"], "canales": m["canales"], "semilla": m["semilla"],
               "entrada": m["entrada"], "status": "running"}
        t0 = time.perf_counter()
        try:
            X, y, sim = paq.data(m)
            model, info = load_mapped(akida, paq.pkg / m["fbz"], device, None, dry)
            logits = predict(model, X)
            pred, sim_pred = logits.argmax(1), sim.argmax(1)
            met = metrics(y, pred, paq.n_classes)
            cms[m["id"]] = met.pop("confusion_matrix")
            row.update({"n_muestras": len(y), "map_mode": "por defecto", **info,
                        "accuracy_placa": met["accuracy"], "f1_macro_placa": met["f1_macro"],
                        "accuracy_simulador": float(np.mean(sim_pred == y)),
                        "coincidencia_vs_simulador": float(np.mean(pred == sim_pred)),
                        "logits_identicos": float(np.mean(np.all(logits == sim, axis=1))),
                        "max_dif_logits": float(np.max(np.abs(logits - sim))),
                        "status": "completed"})
            if row["coincidencia_vs_simulador"] < 1.0:
                avisos.append(f"{m['id']}: la placa coincide con el simulador en "
                              f"{row['coincidencia_vs_simulador']:.2%} de las predicciones")
        except Exception as exc:
            row.update({"status": "failed", "error": f"{type(exc).__name__}: {exc}",
                        "traceback": traceback.format_exc()[-2000:]})
        row["seconds"] = round(time.perf_counter() - t0, 2)
        rows.append(row)
        write_csv(out_dir / "precision_placa.csv", rows)
        if row["status"] == "completed":
            print(f"{m['id']:22s} acc={row['accuracy_placa']:.4f}  (simulador "
                  f"{row['accuracy_simulador']:.4f})  coincide {row['coincidencia_vs_simulador']:.2%}  "
                  f"logits identicos {row['logits_identicos']:.2%}  {row['seconds']} s")
        else:
            print(f"{m['id']:22s} FALLO: {row['error']}")
    return rows, cms


def resumen_precision(rows):
    out = {}
    for ch in sorted({r["canales"] for r in rows}):
        done = [r for r in rows if r["canales"] == ch and r["status"] == "completed"]
        d = {"n_modelos": len(done)}
        for k in ("accuracy_placa", "accuracy_simulador", "coincidencia_vs_simulador",
                  "logits_identicos"):
            vals = [r[k] for r in done]
            d[k] = {"media": float(np.mean(vals)), "std": float(np.std(vals))} if vals else None
        out[f"{ch}ch"] = d
    return out


# ------------------------------------------------------------ fase 2
def fase_barrido(akida, paq, device, dry, args, out_dir, avisos):
    from akida import MapMode
    try:
        from akida.core.soc import ClockMode
    except Exception:
        ClockMode = None
    modelos = [m for m in paq.modelos if m["semilla"] == args.semilla_barrido]
    soc = getattr(device, "soc", None)
    original_clock = getattr(soc, "clock_mode", None)
    print(f"\n--- Fase 2: barrido {len(CLOCKS)}x{len(MAPS)} modos x {args.repeats} repeticiones, "
          f"semilla {args.semilla_barrido}: {', '.join(m['id'] for m in modelos)} ---")
    if dry:
        print("(prueba en seco: el reloj y la potencia no existen en el AKD1000 virtual "
              "y las latencias son del simulador; no valen como medida)")
    rows, summary = [], []
    for m in modelos:
        X, y, sim = paq.data(m)
        sim_pred = sim.argmax(1)
        lat_all = np.full((len(CLOCKS) * len(MAPS), args.repeats, len(y)), np.nan, dtype=np.float32)
        for ci, clock in enumerate(CLOCKS):
            for mi, mode in enumerate(MAPS):
                k = ci * len(MAPS) + mi
                for rep in range(args.repeats):
                    row = {"modelo": m["id"], "canales": m["canales"], "clock_mode": clock,
                           "map_mode": mode, "repeat": rep, "status": "running"}
                    t_rep = time.perf_counter()
                    try:
                        try:      # como Alvaro: si falla, se anota en la fila y se sigue
                            device.soc.clock_mode = getattr(ClockMode, clock)
                            row["clock_mode_leido"] = str(device.soc.clock_mode)
                        except Exception as exc:
                            row["aviso_reloj"] = f"{type(exc).__name__}: {exc}"
                        try:
                            device.soc.power_measurement_enabled = True
                            row["power_measurement_enabled"] = True
                        except Exception as exc:
                            row["power_measurement_enabled"] = False
                            row["aviso_potencia"] = f"{type(exc).__name__}: {exc}"
                        model, info = load_mapped(akida, paq.pkg / m["fbz"], device,
                                                  getattr(MapMode, mode), dry)
                        row.update(info)
                        for s in X[: args.warmup]:
                            model.predict(s.reshape(1, -1))
                        logits = np.empty((len(X), paq.n_classes), dtype=np.float32)
                        for i, s in enumerate(X):
                            t0 = time.perf_counter()
                            out = model.predict(s.reshape(1, -1))
                            lat_all[k, rep, i] = (time.perf_counter() - t0) * 1000.0
                            logits[i] = np.asarray(out, dtype=np.float32).reshape(-1)
                        pred = logits.argmax(1)
                        lat = lat_all[k, rep]
                        met = metrics(y, pred, paq.n_classes)
                        row.update({"accuracy": met["accuracy"], "f1_macro": met["f1_macro"],
                                    "coincidencia_vs_simulador": float(np.mean(pred == sim_pred)),
                                    "latency_mean_ms": float(np.mean(lat)),
                                    "latency_std_ms": float(np.std(lat)),
                                    "latency_median_ms": float(np.median(lat)),
                                    "latency_p95_ms": float(np.percentile(lat, 95)),
                                    "latency_p99_ms": float(np.percentile(lat, 99))})
                        model.predict(np.ascontiguousarray(X))   # pasada en lote para la potencia
                        p = power_summary(model)
                        row["power_mw_mean"] = p["power_mw_mean"]
                        row["power_mw_floor"] = p["power_mw_floor"]
                        row["power_raw"] = json.dumps(p["power_raw"])
                        row["energy_uJ"] = (p["power_mw_mean"] * row["latency_mean_ms"]
                                            if is_number(p["power_mw_mean"]) else None)
                        row["throughput_ips"] = 1000.0 / row["latency_mean_ms"]
                        row["status"] = "completed"
                    except Exception as exc:
                        row.update({"status": "failed", "error": f"{type(exc).__name__}: {exc}",
                                    "traceback": traceback.format_exc()[-2000:]})
                    row["temp_rpi"] = run_cmd(["vcgencmd", "measure_temp"])
                    row["seconds"] = round(time.perf_counter() - t_rep, 2)
                    rows.append(row)
                    write_csv(out_dir / "barrido_repeticiones.csv", rows)
                    if row["status"] == "completed":
                        print(f"{m['id']:22s} {clock:11s} {mode:7s} rep {rep}: acc={row['accuracy']:.4f}  "
                              f"coincide {row['coincidencia_vs_simulador']:.2%}  "
                              f"lat={row['latency_mean_ms']:.4f} ms  P={row['power_mw_mean']} mW  "
                              f"{row['temp_rpi']}")
                    else:
                        print(f"{m['id']:22s} {clock:11s} {mode:7s} rep {rep}: FALLO {row['error']}")
        np.save(out_dir / f"latencias_ms_{m['id']}.npy", lat_all)

        for clock in CLOCKS:
            for mode in MAPS:
                done = [r for r in rows if r["modelo"] == m["id"] and r["clock_mode"] == clock
                        and r["map_mode"] == mode and r["status"] == "completed"]
                s = {"modelo": m["id"], "canales": m["canales"], "clock_mode": clock, "map_mode": mode,
                     "status": "completed" if len(done) == args.repeats else ("partial" if done else "failed"),
                     "repeticiones": len(done)}
                for key in ("accuracy", "f1_macro", "coincidencia_vs_simulador", "latency_mean_ms",
                            "latency_p95_ms", "power_mw_mean", "power_mw_floor", "energy_uJ",
                            "throughput_ips"):
                    vals = [float(r[key]) for r in done if is_number(r.get(key))]
                    s[f"{key}_media"] = float(np.mean(vals)) if vals else None
                    s[f"{key}_std"] = float(np.std(vals)) if vals else None
                summary.append(s)
        write_csv(out_dir / "barrido_9modos.csv", summary)
        mine = [r for r in rows if r["modelo"] == m["id"]]
        if not dry and not any(r.get("power_measurement_enabled") for r in mine):
            avisos.append(f"{m['id']}: no se pudo activar la medida de potencia (sin energia)")
        n_clock = sum(1 for r in mine if r.get("aviso_reloj"))
        if not dry and n_clock:
            avisos.append(f"{m['id']}: no se pudo fijar el reloj en {n_clock} de {len(mine)} "
                          f"repeticiones (ver aviso_reloj)")

    if original_clock is not None:
        try:
            device.soc.clock_mode = original_clock
        except Exception:
            pass
    return rows, summary


def menor_energia(summary):
    out = {}
    for mid in sorted({s["modelo"] for s in summary}):
        ok = [s for s in summary if s["modelo"] == mid and s["status"] == "completed"
              and is_number(s["energy_uJ_media"])]
        out[mid] = min(ok, key=lambda s: s["energy_uJ_media"]) if ok else None
    return out


# ------------------------------------------------------------ principal
def main():
    args = parse_args()
    pkg = Path(args.paquete).resolve()
    dry = args.prueba_en_seco
    t_start = time.time()
    print(f"05e - paquete {pkg}" + ("  [PRUEBA EN SECO, sin placa]" if dry else ""))

    # --- 0. Comprobaciones: si alguna falla se para sin crear resultados ---
    if not (pkg / "manifest.json").exists():
        return stop(f"No encuentro {pkg / 'manifest.json'}: lanza el script desde paquete_placa/ "
                    "o pasa --paquete <carpeta>.")
    n_files, bad = check_integrity(pkg)
    if bad:
        return stop("FICHEROS DANADOS O INCOMPLETOS (SHA256SUMS): se para aqui.\n  "
                    + "\n  ".join(bad[:20]) + "\nVuelve a copiar paquete_placa/ desde el USB.")
    print(f"Integridad: {n_files} ficheros OK (SHA256SUMS)")
    paq = Paquete(pkg, args.max_samples)

    try:
        import akida
    except Exception as exc:
        return stop(f"No se puede importar akida ({type(exc).__name__}: {exc}).\n"
                    "Usa el python del entorno de akd1000-bringup (variable $PY de CHECKLIST.md).")
    avisos = []
    if akida.__version__ != paq.manifest.get("akida_version"):
        avisos.append(f"akida {akida.__version__} en la placa; los .fbz se crearon con "
                      f"{paq.manifest.get('akida_version')}")
        print(f"AVISO: {avisos[-1]}")

    if dry:
        device, devices_repr = akida.AKD1000(), "AKD1000 virtual del SDK (prueba en seco)"
    else:
        try:
            devs = akida.devices()
        except Exception as exc:
            devs, devices_repr = [], f"error: {type(exc).__name__}: {exc}"
        else:
            devices_repr = repr(devs)
        if not devs:
            return stop(NO_BOARD + f"\nakida.devices() -> {devices_repr}")
        device = devs[0]
    print(f"Placa: {devices_repr}")

    gov_files = cpu_files("scaling_governor")
    if args.no_governor:
        governor = {"omitido": "--no-governor", "actual": read_cpu("scaling_governor")}
        avisos.append("governor sin tocar (--no-governor)")
    elif not gov_files and dry:
        governor = {"omitido": "sin /sys/devices/system/cpu/*/cpufreq (prueba en seco fuera de Linux)"}
    else:
        governor = set_governor_performance()
        if not governor["todo_performance"]:
            return stop("NO SE PUDO PONER EL GOVERNOR DE LA CPU EN 'performance': se para aqui.\n"
                        f"Governor actual: {governor['despues'] or 'no disponible'}\n"
                        f"Errores: {governor['errores']}\n"
                        "Lanza el script con sudo -E (ver CHECKLIST.md) o, si de verdad no se "
                        "puede, con --no-governor (quedara anotado).")
    print(f"Governor: {governor.get('despues', governor.get('omitido'))}")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S") + ("_prueba_en_seco" if dry else "")
    out_dir = Path(args.out) if args.out else pkg / "resultados" / stamp
    out_dir.mkdir(parents=True, exist_ok=True)
    entorno = {
        "inicio": datetime.now().astimezone().isoformat(), "prueba_en_seco": dry,
        "argumentos": vars(args), "paquete": str(pkg), "manifest": paq.manifest,
        "integridad": f"{n_files} ficheros OK",
        "akida": akida.__version__, "numpy": np.__version__, "python": sys.version,
        "platform": platform.platform(), "placa": devices_repr,
        "placa_version": repr(getattr(device, "version", None)),
        "clock_mode_inicial": repr(getattr(getattr(device, "soc", None), "clock_mode", None)),
        "governor": governor, "cpu_freq_inicio": read_cpu("scaling_cur_freq"),
        "rpi_inicio": rpi_state(),
        "notas": ["latencia observada desde el host alrededor de model.predict, no la interna del chip",
                  "potencia de la API de Akida, no la de todo el sistema",
                  "energia_uJ = potencia_media_mW x latencia_media_ms (por repeticion)"],
    }
    write_json(out_dir / "entorno.json", entorno)

    # --- 1 y 2 ---
    resumen = {"prueba_en_seco": dry, "fases": args.fases}
    failed = False
    if "precision" in args.fases:
        rows, cms = fase_precision(akida, paq, device, dry, out_dir, avisos)
        resumen["precision"] = resumen_precision(rows)
        resumen["matrices_confusion_placa"] = cms
        failed |= any(r["status"] != "completed" for r in rows)
    if "barrido" in args.fases:
        rows, summary = fase_barrido(akida, paq, device, dry, args, out_dir, avisos)
        resumen["barrido_menor_energia"] = menor_energia(summary)
        failed |= any(s["status"] != "completed" for s in summary)

    entorno.update({"fin": datetime.now().astimezone().isoformat(),
                    "governor_final": read_cpu("scaling_governor"),
                    "cpu_freq_fin": read_cpu("scaling_cur_freq"), "rpi_fin": rpi_state()})
    write_json(out_dir / "entorno.json", entorno)
    if governor.get("todo_performance") and not governor_ok(entorno["governor_final"]):
        avisos.append(f"el governor cambio durante la medida: {entorno['governor_final']}")
    resumen.update({"status": "failed" if failed else "completed", "avisos": avisos,
                    "minutos": round((time.time() - t_start) / 60, 1)})
    write_json(out_dir / "resumen.json", resumen)

    print(f"\nGuardado en {out_dir}  ({resumen['minutos']} min)")
    for ch, d in resumen.get("precision", {}).items():
        if d["accuracy_placa"]:
            print(f"Precision {ch}: placa {d['accuracy_placa']['media']:.4f} +- "
                  f"{d['accuracy_placa']['std']:.4f}, coincidencia con el simulador "
                  f"{d['coincidencia_vs_simulador']['media']:.2%}")
    for mid, b in resumen.get("barrido_menor_energia", {}).items():
        if b:
            print(f"Menor energia {mid}: {b['clock_mode']} / {b['map_mode']}  "
                  f"{b['energy_uJ_media']:.2f} uJ ({b['latency_mean_ms_media']:.4f} ms, "
                  f"{b['power_mw_mean_media']} mW)")
    for a in avisos:
        print(f"AVISO: {a}")
    print("ESTADO:", "ALGO FALLO (ver columnas 'error' de los CSV)" if failed else "todo completado")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

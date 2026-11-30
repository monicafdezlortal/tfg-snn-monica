"""
Experimento 05e - prepara paquete_placa/, la carpeta que se copia al USB para
medir en la Raspberry Pi 5 + AKD1000 sin el resto del repositorio.

Contenido:
  05e_akida_hardware.py   script de medida (solo necesita akida y numpy)
  CHECKLIST.md            comandos en orden para la Raspberry (de akida/CHECKLIST.md)
  requirements.txt        akida y numpy, por si hay que crear un entorno nuevo
  manifest.json           modelos, datos y resultados del simulador (05d)
  SHA256SUMS              sha256 de cada .fbz y .npy (sha256sum -c SHA256SUMS)
  modelos/<4ch|62ch>_<entrada>_seed<N>/model.fbz, sim_logits.npy
  datos/<4ch|62ch>_<entrada>/test_inputs_uint8.npy, test_labels.npy
Las entradas y etiquetas de test son las mismas en las 5 semillas (se
comprueba), asi que van una vez por configuracion.

Comprobaciones antes de escribir nada:
  - el sha256 de cada .fbz es el que anoto 05d en config.json
  - las entradas son uint8 en 0..15 e iguales en todas las semillas
  - en el simulador, cada .fbz da exactamente los sim_logits.npy guardados
    y la accuracy de metrics.json de 05d

paquete_placa/ no se sube a git: los .npy son datos de SEED.

Uso (entorno .venv-akida, desde la raiz del repo):
  .venv-akida\\Scripts\\python scripts/05e_preparar_paquete.py
  .venv-akida\\Scripts\\python scripts/05e_preparar_paquete.py --force   # rehacerlo
"""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "results"
SEEDS = [0, 1, 2, 3, 4]
CHANNELS = [4, 62]
CLASES = ["negativa", "neutra", "positiva"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=str(REPO / "paquete_placa"))
    p.add_argument("--force", action="store_true", help="borrar y rehacer la carpeta si existe")
    return p.parse_args()


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def copy_text_lf(src, dst):
    """Copia con finales de linea LF (en Windows git puede dejar CRLF)."""
    text = Path(src).read_text(encoding="utf-8").replace("\r\n", "\n")
    Path(dst).write_text(text, encoding="utf-8", newline="\n")


def git_commit():
    try:
        return subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return None


def main():
    args = parse_args()
    import akida

    out = Path(args.out)
    if out.exists():
        if not args.force:
            sys.exit(f"{out} ya existe: usa --force para rehacerlo")
        shutil.rmtree(out)

    seleccion = read_json(RESULTS / "05b_akida_int_input" / "seleccion.json")
    modelos, datos, staged = [], {}, []        # staged: (origen, destino relativo) o (array, destino)
    for ch in CHANNELS:
        variant = seleccion["canales"][f"{ch}ch"]["elegida"]
        key = f"{ch}ch_{variant}"
        X0 = y0 = None
        for seed in SEEDS:
            src = RESULTS / "05d_akida_sim" / f"{key}_seed{seed}"
            cfg, met = read_json(src / "config.json"), read_json(src / "metrics.json")
            fbz = src / "model.fbz"
            if sha256(fbz) != cfg["fbz"]["sha256"]:
                sys.exit(f"{fbz}: el sha256 no es el de config.json (se regenero despues de 05d?)")
            X = np.load(src / "test_inputs_uint8.npy")
            y = np.load(src / "test_labels.npy")
            sim = np.load(src / "sim_logits.npy")
            if X.dtype != np.uint8 or X.min() < 0 or X.max() > 15 or X.shape[1] != cfg["input_dim"]:
                sys.exit(f"{src}: entradas no son uint8 0..15 con {cfg['input_dim']} features")
            if X0 is None:
                X0, y0 = X, y
            elif not (np.array_equal(X, X0) and np.array_equal(y, y0)):
                sys.exit(f"{src}: las entradas de test no son iguales a las de la semilla {SEEDS[0]}")
            logits = np.asarray(akida.Model(str(fbz)).predict(X), dtype=np.float32).reshape(len(X), -1)
            acc = float(np.mean(logits.argmax(1) == y))
            if not np.array_equal(logits, sim) or abs(acc - met["accuracy"]) > 1e-9:
                sys.exit(f"{src}: el simulador no reproduce sim_logits.npy / metrics.json")
            mid = f"{key}_seed{seed}"
            staged += [(fbz, f"modelos/{mid}/model.fbz"), (src / "sim_logits.npy", f"modelos/{mid}/sim_logits.npy")]
            modelos.append({
                "id": mid, "canales": ch, "semilla": seed, "entrada": variant, "datos": key,
                "fbz": f"modelos/{mid}/model.fbz", "sim_logits": f"modelos/{mid}/sim_logits.npy",
                "fbz_bytes": fbz.stat().st_size, "n_test": int(len(y)),
                "accuracy_simulador_05d": met["accuracy"], "f1_macro_simulador_05d": met["f1_macro"],
                "accuracy_qat_05c": met["accuracy_05c"],
                "coincidencia_simulador_vs_qat": met["coincidencia_vs_05c"],
                "origen": str(src.relative_to(REPO).as_posix()),
            })
            print(f"OK {mid}: sha256, entradas y simulador (acc {acc:.4f})")
        staged += [(src / "test_inputs_uint8.npy", f"datos/{key}/test_inputs_uint8.npy"),
                   (src / "test_labels.npy", f"datos/{key}/test_labels.npy")]
        datos[key] = {"entradas": f"datos/{key}/test_inputs_uint8.npy",
                      "etiquetas": f"datos/{key}/test_labels.npy",
                      "forma": list(X0.shape), "dtype": "uint8", "rango": [0, 15],
                      "sujetos_test": cfg["test_subjects"],
                      "cuantizacion": variant, "muestras_por_clase": np.bincount(y0).tolist()}

    # --- escribir ---
    for src, rel in staged:
        (out / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, out / rel)
    copy_text_lf(REPO / "scripts" / "05e_akida_hardware.py", out / "05e_akida_hardware.py")
    copy_text_lf(REPO / "akida" / "CHECKLIST.md", out / "CHECKLIST.md")
    (out / "requirements.txt").write_text(f"akida=={akida.__version__}\nnumpy\n",
                                          encoding="utf-8", newline="\n")
    manifest = {"experimento": "05e_akida_hardware", "creado": datetime.now().astimezone().isoformat(),
                "commit": git_commit(), "akida_version": akida.__version__, "clases": CLASES,
                "semilla_barrido": 0, "modelos": modelos, "datos": datos}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
                                       encoding="utf-8", newline="\n")
    sums = sorted(p for p in out.rglob("*") if p.suffix in (".fbz", ".npy"))
    with open(out / "SHA256SUMS", "w", encoding="utf-8", newline="\n") as f:
        for p in sums:
            f.write(f"{sha256(p)}  {p.relative_to(out).as_posix()}\n")

    total = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"\n{out}: {len(modelos)} modelos, {len(datos)} juegos de datos, "
          f"{len(sums)} ficheros en SHA256SUMS, {total / 1e6:.1f} MB")


if __name__ == "__main__":
    main()

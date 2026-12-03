"""
Prueba (rama prueba-T) - la SNN del experimento 03 con distintos valores de T
(pasos temporales del rate coding).

Es el protocolo de scripts/03_snn_cross_subject.py sin ningun cambio salvo T:
mismo split cross-subject (test 1-3, val 4-5, train 6-15), z-score por sujeto
mapeado a [0,1] (clip +-4 sigma), EmotionSNN 20 -> 128 -> 64 -> 3 con LIF,
Adam lr 1e-3 + weight decay 1e-4, dropout 0.3, batch 256, 50 epochs,
ReduceLROnPlateau y mejor epoch por val_acc.

El bucle de entrenamiento es una copia de eeg_emotion.training.fit con
cronometros (no consumen numeros aleatorios), asi que con T=50, la misma
semilla y 3 hilos de torch da exactamente lo mismo que el experimento 03.

Ademas de las metricas guarda:
  - segundos por epoch de entrenamiento y de validacion
  - tiempo de inferencia en test (con la generacion de spikes incluida)
  - tasa de spikes de las dos capas ocultas LIF (128 y 64 neuronas), medida
    en una pasada aparte sobre test despues de calcular las metricas

Uso (entorno con torch, 3 hilos como el experimento 03):
  set OMP_NUM_THREADS=3 && C:\\venvs\\snn_env\\Scripts\\python scripts/prueba_T_snn.py --T 50 --seed 0
Salida:
  results/prueba_T/T<TTT>_seed<N>/config.json, metrics.json, confusion_matrix.csv, model.pth
"""

import argparse
import os
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from spikingjelly.activation_based import functional

from eeg_emotion import config as cfg
from eeg_emotion.data import (load_seed_features, zscore_per_subject, to_spike_rate,
                              cross_subject_masks, describe_split,
                              SpikeDataset, spike_collate)
from eeg_emotion.models import EmotionSNN
from eeg_emotion.training import (set_seed, class_weights, n_params, evaluate,
                                  compute_metrics, save_run)

EXPERIMENT = "prueba_T"
REFERENCE  = "03_snn_cross_subject"

# Hiperparametros del experimento 03 (todos salvo T)
HIDDEN       = 128
EPOCHS       = 50
BATCH_SIZE   = 256
LR           = 1e-3
WEIGHT_DECAY = 1e-4
DROPOUT      = 0.3


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--T", type=int, required=True, help="pasos temporales del rate coding")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=EPOCHS,
                   help="solo para pruebas rapidas (por defecto %(default)s)")
    p.add_argument("--out", default=None)
    return p.parse_args()


def fit_timed(model, train_loader, val_loader, optim, sched, loss_fn, epochs, ckpt_path, device):
    """Copia de eeg_emotion.training.fit (spiking=True) con cronometros."""
    os.makedirs(os.path.dirname(str(ckpt_path)), exist_ok=True)
    best_val_acc, best_epoch, history = 0.0, 0, []
    train_s, val_s = [], []
    print(f"{'Ep':>4} {'train_loss':>10} {'val_loss':>9} {'val_acc':>8} {'lr':>8} {'s_train':>8} {'best':>5}")
    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        model.train()
        train_losses = []
        for x, y_batch in train_loader:
            x, y_batch = x.to(device), y_batch.to(device)
            optim.zero_grad()
            loss = loss_fn(model(x), y_batch)
            loss.backward()
            optim.step()
            train_losses.append(loss.item())
            functional.reset_net(model)
        t1 = time.perf_counter()
        val_loss, val_acc, _, _ = evaluate(model, val_loader, device, spiking=True)
        t2 = time.perf_counter()
        train_s.append(t1 - t0)
        val_s.append(t2 - t1)
        sched.step(val_acc)
        current_lr = optim.param_groups[0]["lr"]
        marker = ""
        if val_acc > best_val_acc:
            best_val_acc, best_epoch = val_acc, epoch
            torch.save(model.state_dict(), ckpt_path)
            marker = " <--"
        history.append({"epoch": epoch, "train_loss": float(np.mean(train_losses)),
                        "val_loss": val_loss, "val_acc": val_acc, "lr": current_lr})
        print(f"{epoch:4d} {np.mean(train_losses):10.4f} {val_loss:9.4f} {val_acc:8.4f} "
              f"{current_lr:8.2e} {t1 - t0:8.1f}{marker}", flush=True)
    print(f"\nMejor val_acc: {best_val_acc:.4f} (epoch {best_epoch})")
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    return best_val_acc, best_epoch, history, train_s, val_s


@torch.no_grad()
def spike_rates(model, loader, device):
    """Tasa de spikes de lif1 y lif2 sobre todo el loader (modo eval)."""
    model.eval()
    acc = {"lif1": None, "lif2": None}
    counts = {"lif1": 0, "lif2": 0}

    def hook(name):
        def f(_module, _inp, out):
            s = out.detach().float().sum(0)                  # (neuronas,)
            acc[name] = s if acc[name] is None else acc[name] + s
            counts[name] += out.shape[0]                     # muestras x pasos
        return f

    handles = [model.lif1.register_forward_hook(hook("lif1")),
               model.lif2.register_forward_hook(hook("lif2"))]
    input_spikes, input_n = 0.0, 0
    for x, _ in loader:
        x = x.to(device)
        input_spikes += float(x.sum())
        input_n += x.numel()
        model(x)
        functional.reset_net(model)
    for h in handles:
        h.remove()
    out = {"entrada_por_paso": input_spikes / input_n}
    for name in ("lif1", "lif2"):
        per_neuron = (acc[name] / counts[name]).cpu().numpy()   # P(spike) por paso y neurona
        out[name] = {"neuronas": int(per_neuron.size),
                     "tasa_media_por_paso": float(per_neuron.mean()),
                     "tasa_mediana_por_paso": float(np.median(per_neuron)),
                     "pct_neuronas_silenciosas": float(np.mean(per_neuron == 0) * 100),
                     "pct_neuronas_saturadas": float(np.mean(per_neuron >= 0.99) * 100)}
    return out


def main():
    args = parse_args()
    T = args.T
    set_seed(args.seed)
    device = cfg.DEVICE
    out_dir = args.out or os.path.join(str(cfg.RESULTS_DIR), EXPERIMENT, f"T{T:03d}_seed{args.seed}")
    ckpt = os.path.join(out_dir, "model.pth")
    print(f"{EXPERIMENT}  T={T}  semilla={args.seed}  dispositivo={device}  "
          f"hilos torch={torch.get_num_threads()}\n")

    # --- Igual que 03 ---
    X_raw, meta = load_seed_features(4, order="subject")
    y, subject = meta["y"], meta["subject"]
    X_subj = to_spike_rate(zscore_per_subject(X_raw, subject))
    input_dim = X_subj.shape[1]
    train_mask, val_mask, test_mask = cross_subject_masks(subject)
    X_train, y_train = X_subj[train_mask], y[train_mask]
    X_val,   y_val   = X_subj[val_mask],   y[val_mask]
    X_test,  y_test  = X_subj[test_mask],  y[test_mask]
    describe_split(subject, (train_mask, val_mask, test_mask))

    train_ds = SpikeDataset(X_train, y_train, T)
    val_ds   = SpikeDataset(X_val,   y_val,   T)
    test_ds  = SpikeDataset(X_test,  y_test,  T)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              collate_fn=spike_collate, num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False,
                              collate_fn=spike_collate, num_workers=0)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False,
                              collate_fn=spike_collate, num_workers=0)

    w_tensor = class_weights(y_train, device)
    model   = EmotionSNN(input_dim=input_dim, hidden=HIDDEN, num_classes=3,
                         dropout=DROPOUT).to(device)
    optim   = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched   = torch.optim.lr_scheduler.ReduceLROnPlateau(
                  optim, mode="max", factor=0.5, patience=7, min_lr=1e-5)
    loss_fn = nn.CrossEntropyLoss(weight=w_tensor)

    t_fit = time.perf_counter()
    best_val_acc, best_epoch, history, train_s, val_s = fit_timed(
        model, train_loader, val_loader, optim, sched, loss_fn, args.epochs, ckpt, device)
    fit_seconds = time.perf_counter() - t_fit

    t_inf = time.perf_counter()
    test_loss, test_acc, preds, true = evaluate(model, test_loader, device, spiking=True)
    inf_seconds = time.perf_counter() - t_inf
    print(f"\nTEST  T={T}  acc={test_acc:.4f}  ({inf_seconds:.1f} s de inferencia)")

    # --- Despues de las metricas: tasa de spikes (pasada aparte) ---
    rates = spike_rates(model, test_loader, device)
    print(f"Tasa de spikes por paso: lif1={rates['lif1']['tasa_media_por_paso']:.4f}  "
          f"lif2={rates['lif2']['tasa_media_por_paso']:.4f}")

    config = {
        "experiment": EXPERIMENT, "referencia": REFERENCE, "model": "EmotionSNN",
        "channels": 4, "seed": args.seed, "feature_key": cfg.FEATURE_KEY, "input_dim": input_dim,
        "normalization": "z-score por sujeto -> [0,1] (clip ±4σ)",
        "encoding": "rate coding Bernoulli", "T": T,
        "neuron": "LIF tau=2.0 v_threshold=0.5 surrogate=ATan",
        "train_subjects": sorted(np.unique(subject[train_mask]).tolist()),
        "val_subjects": cfg.VAL_SUBJECTS, "test_subjects": cfg.TEST_SUBJECTS,
        "hidden": HIDDEN, "epochs": args.epochs, "batch_size": BATCH_SIZE, "lr": LR,
        "weight_decay": WEIGHT_DECAY, "dropout": DROPOUT, "n_params": n_params(model),
        "device": device, "torch_threads": torch.get_num_threads(),
        "torch": torch.__version__,
    }
    metrics = {
        "seed": args.seed, "T": T, **compute_metrics(true, preds), "test_loss": test_loss,
        "best_val_acc": best_val_acc, "best_epoch": best_epoch,
        "tiempos": {
            "train_s_por_epoch_media": float(np.mean(train_s)),
            "val_s_por_epoch_media": float(np.mean(val_s)),
            "fit_s_total": fit_seconds,
            "test_inferencia_s": inf_seconds,
            "test_inferencia_ms_por_muestra": inf_seconds / len(true) * 1000,
            "train_s_por_epoch": train_s, "val_s_por_epoch": val_s,
            "nota": "CPU, batch 256, incluye generar los spikes; inferencia en modo eval",
        },
        "tasa_spikes_test": rates,
        "history": history,
    }
    save_run(out_dir, config, metrics)


if __name__ == "__main__":
    main()

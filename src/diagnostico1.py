# -*- coding: utf-8 -*-
"""diagnostico1.py — Tres diagnósticos de reinterpretación del factorial.

1. rho_damaged  : radio espectral exacto del reservorio dañado (sin reparar).
2. SR+reescalado: SR (re-fit de lectura) + reescalado espectral a 0.95 —
                  aísla el efecto del reescalado que C1 tiene mezclado.
3. Techo        : lectura reentrenada sobre los estados SANOS de los
                  supervivientes — margen máximo de cualquier reparación
                  (gap SR → techo = lo que una reparación perfecta puede recuperar).

Seeds de evaluación 1001-1010 × 3 niveles de daño × 3 tareas.
"""
import os
import csv
import numpy as np

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

from src.datasets import load_task
from src.esn_core import (build_reservoir, apply_damage, run_reservoir,
                          ridge_fit, rescale_spectral, compute_rho,
                          ALPHA, BETA_RIDGE, N)
from src.metrics import nrmse

TRAIN_START, TRAIN_END = 2000, 7000
TEST_START, TEST_END = 7000, 10000
TASKS = ["narma10", "mackeyglass", "lorenz"]
DAMAGES = [0.10, 0.20, 0.30]
SEEDS = list(range(1001, 1011))

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(BASE, "resultados_factorial", "analisis")
os.makedirs(OUT, exist_ok=True)


def main():
    filas = []
    total = len(TASKS) * len(DAMAGES) * len(SEEDS)
    n = 0
    for task in TASKS:
        ds = load_task(task)
        U, Y = ds["inputs"], ds["targets"]
        K_in = U.shape[1]
        Y_train = Y[TRAIN_START:TRAIN_END]
        Y_test = Y[TEST_START:TEST_END]
        for d in DAMAGES:
            for seed in SEEDS:
                n += 1
                W, W_in, _ = build_reservoir(seed, K_in)
                x0 = np.random.default_rng(seed).uniform(-0.5, 0.5, N)

                # Sano
                X_full = run_reservoir(W, W_in, U, ALPHA, x0=x0)
                Wout_h = ridge_fit(X_full[TRAIN_START:TRAIN_END], Y_train, BETA_RIDGE)
                nrmse_pre = nrmse(Y_test, X_full[TEST_START:TEST_END] @ Wout_h.T)

                # Daño (sin reparar)
                W_p, Win_p, alive, Np, Ep, K_rec = apply_damage(W, W_in, seed, damage_p=d)
                x0_dam = x0[alive]
                rho_dam = compute_rho(W_p)

                # SR: re-fit sobre estados dañados (control actual)
                X_dam = run_reservoir(W_p, Win_p, U, ALPHA, x0=x0_dam)
                Wout_sr = ridge_fit(X_dam[TRAIN_START:TRAIN_END], Y_train, BETA_RIDGE)
                nrmse_sr = nrmse(Y_test, X_dam[TEST_START:TEST_END] @ Wout_sr.T)

                # SR + reescalado: misma lectura-re-fit, pero rho restaurado a 0.95
                W_r, rho_after = rescale_spectral(W_p, 0.95)
                X_res = run_reservoir(W_r, Win_p, U, ALPHA, x0=x0_dam)
                Wout_r = ridge_fit(X_res[TRAIN_START:TRAIN_END], Y_train, BETA_RIDGE)
                nrmse_sr_rs = nrmse(Y_test, X_res[TEST_START:TEST_END] @ Wout_r.T)

                # Techo: lectura sobre estados SANOS de supervivientes
                Wout_c = ridge_fit(X_full[TRAIN_START:TRAIN_END][:, alive], Y_train, BETA_RIDGE)
                nrmse_techo = nrmse(Y_test, X_full[TEST_START:TEST_END][:, alive] @ Wout_c.T)

                filas.append({"tarea": task, "nivel_danio": f"{d:.2f}", "semilla": seed,
                              "NRMSE_pre": nrmse_pre, "rho_danado": rho_dam,
                              "rho_tras_reescala": rho_after,
                              "NRMSE_SR": nrmse_sr,
                              "NRMSE_SR_reescalado": nrmse_sr_rs,
                              "NRMSE_techo": nrmse_techo,
                              "gap_SR_techo": nrmse_sr - nrmse_techo})
                print(f"[{n:3d}/{total}] {task:12s} d={d:.2f} s={seed} | "
                      f"pre={nrmse_pre:.4f} | rho_dam={rho_dam:.4f} | "
                      f"SR={nrmse_sr:.4f} | SR+rs={nrmse_sr_rs:.4f} | "
                      f"techo={nrmse_techo:.4f} | gap={nrmse_sr - nrmse_techo:+.4f}",
                      flush=True)

    with open(os.path.join(OUT, "diagnostico1.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0].keys()))
        w.writeheader()
        w.writerows(filas)
    print(f"\n[OK] {OUT}/diagnostico1.csv")

    # ═══ Resumen agregado ═══
    print("\n" + "=" * 88)
    print("RESUMEN (media sobre 10 semillas de evaluación)")
    print("=" * 88)
    print(f"{'Tarea':<14s}{'d':>5s} {'rho_dan':>8s} {'pre':>7s} {'SR':>7s} "
          f"{'SR+rs':>7s} {'techo':>7s} {'gap':>8s} {'recup%':>7s}")
    print("-" * 88)
    for task in TASKS:
        for d in DAMAGES:
            sub = [r for r in filas if r["tarea"] == task
                   and abs(float(r["nivel_danio"]) - d) < 1e-9]
            m = {k: float(np.mean([r[k] for r in sub])) for k in
                 ("rho_danado", "NRMSE_pre", "NRMSE_SR", "NRMSE_SR_reescalado",
                  "NRMSE_techo", "gap_SR_techo")}
            # % del gap que el SOLO reescalado recupera
            recup = ((m["NRMSE_SR"] - m["NRMSE_SR_reescalado"])
                     / m["gap_SR_techo"] * 100) if m["gap_SR_techo"] > 1e-9 else float("nan")
            print(f"{task:<14s}{d:>5.2f} {m['rho_danado']:>8.4f} {m['NRMSE_pre']:>7.4f} "
                  f"{m['NRMSE_SR']:>7.4f} {m['NRMSE_SR_reescalado']:>7.4f} "
                  f"{m['NRMSE_techo']:>7.4f} {m['gap_SR_techo']:>+8.4f} {recup:>7.1f}")


if __name__ == "__main__":
    main()

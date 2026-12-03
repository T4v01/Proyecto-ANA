# -*- coding: utf-8 -*-
"""experimento_final_ronda.py — Ronda FINAL de calibración antes del congelamiento.

Parte A: ANA-anti (selección anti-redundante, presupuesto s25)
Parte B: ANA-ondas (reconexión progresiva en 4 oleadas con re-medición de estados)
Parte C: grilla λ del modo parcial con presupuesto s25 (λ ∈ {1.0, 2.0})
"""
import os
import time
import numpy as np

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

from src.datasets import load_task
from src.esn_core import build_reservoir, apply_damage, run_reservoir, ridge_fit, ALPHA, BETA_RIDGE, N
from src.metrics import nrmse
from src.mechanisms import MECHANISMS
from src.experimento_ronda2 import run_single, TASKS, CALIBRATION_SEEDS, LAMBDA_ANA, GAMMA

TRAIN_START, TRAIN_END = 2000, 7000
TEST_START, TEST_END = 7000, 10000
N_WAVES = 4


def run_ondas(task_name, dataset, seed, n_waves=N_WAVES,
              coa_mode="partial", lam=0.5, gam=0.25, budget_total=0.25):
    """Reconexión progresiva: n_waves oleadas, re-midiendo estados entre oleadas."""
    U = dataset['inputs']
    Y = dataset['targets']
    K_in = U.shape[1]
    Y_train_seg = Y[TRAIN_START:TRAIN_END]
    Y_test_seg = Y[TEST_START:TEST_END]

    W, W_in, _ = build_reservoir(seed, K_in)
    x0 = np.random.default_rng(seed).uniform(-0.5, 0.5, N)

    X_full = run_reservoir(W, W_in, U, ALPHA, x0=x0)
    Wout_h = ridge_fit(X_full[TRAIN_START:TRAIN_END], Y_train_seg, BETA_RIDGE)
    nrmse_pre = nrmse(Y_test_seg, X_full[TEST_START:TEST_END] @ Wout_h.T)

    W_prime, Win_prime, alive, N_prime, E_prime, K_rec = apply_damage(W, W_in, seed)
    x0_dam = x0[alive]

    W_cur = W_prime
    r = None
    for w in range(n_waves):
        # Re-medir estados actuales (W_cur ya vive en el espacio de supervivientes)
        X_cur = run_reservoir(W_cur, Win_prime, U[:TRAIN_END], ALPHA, x0=x0_dam)
        X_pre_cur = X_cur
        try:
            r = MECHANISMS["ANA"](
                W_prime=W_cur, Win_prime=Win_prime,
                X_train=None, Y_train=Y_train_seg, X_test=None, Y_test=Y_test_seg,
                alive=alive, N_prime=N_prime, E_prime=E_prime, K_rec=K_rec,
                nrmse_pre=nrmse_pre, seed=seed + 1000 * (w + 1),
                U_full=U, X_pre_full=X_pre_cur, W_full=W,
                lambda_ana=lam, gamma=gam, coa_mode=coa_mode,
                budget_scale=budget_total / n_waves)
        except Exception as e:
            print(f"    ERROR ondas: {task_name} seed {seed} oleada {w}: {e}")
            return {"NRMSE_post": np.nan, "tau_rec": 0, "t_rep_seg": 0.0, "failed": True}
        W_cur = r["W_rep"]
    return {"NRMSE_post": r["NRMSE_post"], "tau_rec": r["tau_rec"],
            "t_rep_seg": r["t_rep_seg"], "failed": False}


def main():
    t_global = time.perf_counter()
    print("=" * 70)
    print("RONDA FINAL DE CALIBRACIÓN (antes del congelamiento)")
    print("=" * 70)
    ds = {t: load_task(t) for t in TASKS}

    # ═══ Parte A: ANA-anti (ya medida en la corrida anterior — saltar con FINAL_SKIP_A=1) ═══
    if os.environ.get("FINAL_SKIP_A", "0") != "1":
        print("\n--- PARTE A: ANA-anti (anti-redundante, s25) ---")
        for task in TASKS:
            vals = []
            for s in CALIBRATION_SEEDS:
                r = run_single(task, ds[task], s,
                               dict(coa_mode="standard", budget_scale=0.25,
                                    select_mode="anti"))
                vals.append(r["NRMSE_post"])
            print(f"ANA-anti   {task:12s} mean={np.mean(vals):.6f} "
                  f"median={np.median(vals):.6f}", flush=True)

    # ═══ Parte B: ANA-ondas ═══
    print("\n--- PARTE B: ANA-ondas (4 oleadas, prec, presupuesto total s25) ---")
    for task in TASKS:
        vals = []
        for s in CALIBRATION_SEEDS:
            r = run_ondas(task, ds[task], s)
            vals.append(r["NRMSE_post"])
        print(f"ANA-ondas  {task:12s} mean={np.mean(vals):.6f} "
              f"median={np.median(vals):.6f}", flush=True)

    # ═══ Parte C: grilla λ del modo parcial (s25) ═══
    print("\n--- PARTE C: grilla λ del modo parcial (s25); λ=0.5 ya medido ---")
    for lam in (1.0, 2.0):
        for task in TASKS:
            vals = []
            for s in CALIBRATION_SEEDS:
                r = run_single(task, ds[task], s,
                               dict(coa_mode="partial", budget_scale=0.25,
                                    lambda_ana=lam))
                vals.append(r["NRMSE_post"])
            print(f"prec-s25 λ={lam:<4} {task:12s} mean={np.mean(vals):.6f} "
                  f"median={np.median(vals):.6f}", flush=True)

    t_total = time.perf_counter() - t_global
    print(f"\nTiempo total: {t_total:.1f}s ({t_total / 60:.1f} min)")
    print("Referencias (semillas 1-10): prec-s25 = 0.4890 / 0.0696 / 0.0778 | "
          "s25-std = 0.4898 / 0.0564 / 0.1041 | ALE = 0.4906 / 0.0712 / 0.0775 | "
          "SR = 0.5030 / 0.0848 / 0.0627")


if __name__ == "__main__":
    main()

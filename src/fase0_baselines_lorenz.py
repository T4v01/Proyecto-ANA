# -*- coding: utf-8 -*-
"""fase0_baselines_lorenz.py - Task B: Fix and re-run Lorenz baselines.

BUG FOUND in paso3_sensibilidad.py:
- X_ar_test used Y[TEST_START-max_lag:TEST_END-max_lag] = Y[6990:9990]
- Y_ar_test was Y[7000:10000]
- This predicted y(t) from y(t-10) instead of y(t-1), inflating NRMSE to 1.288

CORRECT IMPLEMENTATION:
- Persistence: yhat(t) = y(t-1) on TEST segment
- AR(1): ridge from y(t-1) to y(t), fit on TRAIN, evaluate on TEST
- AR(10): ridge from [y(t-1)...y(t-10)] to y(t), fit on TRAIN, evaluate on TEST
- All using the project NRMSE definition (per-channel NRMSE averaged)
"""

import os
import csv
import numpy as np

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

from datasets import load_task
from esn_core import build_reservoir, run_reservoir, ridge_fit, ALPHA, BETA_RIDGE, N
from metrics import nrmse

TRAIN_START, TRAIN_END, TEST_START, TEST_END = 2000, 7000, 7000, 10000


def lorenz_baselines_corrected():
    dataset = load_task("lorenz")
    Y = dataset["targets"]
    Y_train, Y_test = Y[TRAIN_START:TRAIN_END], Y[TEST_START:TEST_END]
    L = Y.shape[1]
    
    results = []
    
    # Persistence: yhat(t) = y(t-1)
    Y_persist = Y[TEST_START-1:TEST_END-1]
    nrmse_persist = nrmse(Y_test, Y_persist)
    results.append({"baseline": "persistence", "NRMSE": nrmse_persist, "description": "yhat(t) = y(t-1)"})
    
    # AR(1): ridge from y(t-1) to y(t)
    X_ar1_train = np.column_stack([Y_train[:-1, l] for l in range(L)])
    Y_ar1_train = Y_train[1:]
    X_ar1_test = np.column_stack([Y[TEST_START-1:TEST_END-1, l] for l in range(L)])
    Y_ar1_test = Y_test
    
    Wout_ar1 = ridge_fit(X_ar1_train, Y_ar1_train, BETA_RIDGE)
    Y_ar1_pred = X_ar1_test @ Wout_ar1.T
    nrmse_ar1 = nrmse(Y_ar1_test, Y_ar1_pred)
    results.append({"baseline": "AR(1)", "NRMSE": nrmse_ar1, "description": "ridge y(t-1) -> y(t)"})
    
    # AR(10): ridge from [y(t-1)...y(t-10)] to y(t)
    max_lag = 10
    X_ar10_train_list = []
    for lag in range(1, max_lag + 1):
        for l in range(L):
            X_ar10_train_list.append(Y_train[max_lag-lag:-lag, l])
    X_ar10_train = np.column_stack(X_ar10_train_list)
    Y_ar10_train = Y_train[max_lag:]
    
    X_ar10_test_list = []
    for lag in range(1, max_lag + 1):
        for l in range(L):
            X_ar10_test_list.append(Y[TEST_START-lag:TEST_END-lag, l])
    X_ar10_test = np.column_stack(X_ar10_test_list)
    Y_ar10_test = Y_test
    
    Wout_ar10 = ridge_fit(X_ar10_train, Y_ar10_train, BETA_RIDGE)
    Y_ar10_pred = X_ar10_test @ Wout_ar10.T
    nrmse_ar10 = nrmse(Y_ar10_test, Y_ar10_pred)
    results.append({"baseline": "AR(10)", "NRMSE": nrmse_ar10, "description": "ridge y(t-1..t-10) -> y(t)"})
    
    return results


def healthy_esn_reference(seed=2001):
    dataset = load_task("lorenz")
    U, Y = dataset["inputs"], dataset["targets"]
    K_in = U.shape[1]
    Y_test_seg = Y[TEST_START:TEST_END]
    
    W, W_in, _ = build_reservoir(seed, K_in)
    init_rng = np.random.default_rng(seed)
    x0_init = init_rng.uniform(-0.5, 0.5, N)
    
    X_full = run_reservoir(W, W_in, U, ALPHA, x0=x0_init)
    Wout = ridge_fit(X_full[TRAIN_START:TRAIN_END], Y[TRAIN_START:TRAIN_END], BETA_RIDGE)
    Y_pred = X_full[TEST_START:TEST_END] @ Wout.T
    nrmse_healthy = nrmse(Y_test_seg, Y_pred)
    
    return nrmse_healthy


def main():
    print("=" * 70)
    print("FASE 0 - TASK B: Corrected Lorenz baselines")
    print("=" * 70)
    
    os.makedirs("resultados/fase0", exist_ok=True)
    
    print("\nBUG FOUND:")
    print("  In paso3_sensibilidad.py, AR baseline used:")
    print("    X_ar_test = Y[TEST_START-max_lag:TEST_END-max_lag] = Y[6990:9990]")
    print("    Y_ar_test = Y[7000:10000]")
    print("  This predicts y(t) from y(t-10), not y(t-1).")
    print("  Result: artificially high NRMSE = 1.288 (>1.0 means worse than mean).")
    print("\nCORRECTED IMPLEMENTATION:")
    print("  Persistence: yhat(t) = y(t-1)")
    print("  AR(1): ridge from y(t-1) to y(t)")
    print("  AR(10): ridge from y(t-1..t-10) to y(t)")
    print("  All on EXACT test segment [7000:10000].\n")
    
    baselines = lorenz_baselines_corrected()
    
    print("CORRECTED BASELINES:")
    for r in baselines:
        print(f"  {r[ baseline]:12s}: NRMSE = {r[NRMSE]:.6f} ({r[description]})")
    
    # Reference ESN
    nrmse_esn = healthy_esn_reference(seed=2001)
    print(f"\n  {ESN healthy:12s}: NRMSE = {nrmse_esn:.6f} (seed=2001, reference)")
    
    # Save results
    out_csv = "resultados/fase0/baselines_lorenz_v2.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["baseline", "NRMSE", "description"])
        w.writeheader()
        for r in baselines:
            w.writerow({k: (f"{v:.6f}" if k == "NRMSE" else v) for k, v in r.items()})
    
    print(f"\n[OK] {out_csv}")
    
    # Verdict
    print("\nVERDICT:")
    if baselines[2]["NRMSE"] < 1.0:
        print("  ✓ AR(10) now < 1.0 (bug fixed)")
    else:
        print("  ✗ AR(10) still >= 1.0 (unexpected)")
    
    if nrmse_esn < baselines[2]["NRMSE"]:
        print("  ✓ Healthy ESN beats AR(10) baseline (expected)")
    else:
        print("  ✗ Healthy ESN does NOT beat AR(10) (unexpected)")


if __name__ == "__main__":
    main()

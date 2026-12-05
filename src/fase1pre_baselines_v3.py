# -*- coding: utf-8 -*-
"""Check 5 — AR(1) anomaly debug (H3).

EXPLORATORY - Fase 1 Pre-checks

Re-examines the AR(1) > persistence anomaly on Lorenz.

Previous fix in fase0_baselines_lorenz.py corrected the alignment bug.
This script verifies:
(a) Intercept included in ridge design
(b) Fit on TRAIN segment only, evaluate on TEST segment with correct alignment
(c) Same target channel and normalization as pipeline's NRMSE
(d) Annotates horizon (1 step) and dt of series

VERDICT: Does AR(1) ≤ persistence hold after corrections?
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


def lorenz_baselines_v3():
    """Corrected Lorenz baselines with intercept, proper alignment, annotations."""
    dataset = load_task("lorenz")
    Y = dataset["targets"]
    U = dataset["inputs"]
    Y_train, Y_test = Y[TRAIN_START:TRAIN_END], Y[TEST_START:TEST_END]
    L = Y.shape[1]  # 3 coordinates
    
    results = []
    
    # Metadata
    dt = 0.01  # Lorenz integration timestep (assumed from standard generation)
    horizon = 1  # 1-step prediction
    
    # ===== PERSISTENCE =====
    # yhat(t) = y(t-1) on TEST segment
    Y_persist = Y[TEST_START-1:TEST_END-1]  # y(6999:9999) predicts y(7000:10000)
    nrmse_persist = nrmse(Y_test, Y_persist)
    results.append({
        "baseline": "persistence",
        "NRMSE": nrmse_persist,
        "horizon_steps": horizon,
        "dt": dt,
        "intercept": False,
        "description": "yhat(t) = y(t-1)"
    })
    
    # ===== AR(1) with INTERCEPT =====
    # Ridge from [1, y(t-1)] to y(t), fit on TRAIN, evaluate on TEST
    # For multivariate: we predict all L coordinates from their own lag-1 values
    # Design matrix: [intercept, y_1(t-1), y_2(t-1), y_3(t-1)] -> [y_1(t), y_2(t), y_3(t)]
    
    # TRAIN: y(2001:7000) predicted from y(2000:6999)
    X_ar1_train = np.column_stack([
        np.ones(TRAIN_END - TRAIN_START - 1),  # intercept
        Y[TRAIN_START:TRAIN_END-1, 0],  # y_1(t-1)
        Y[TRAIN_START:TRAIN_END-1, 1],  # y_2(t-1)
        Y[TRAIN_START:TRAIN_END-1, 2],  # y_3(t-1)
    ])
    Y_ar1_train = Y[TRAIN_START+1:TRAIN_END]  # y(2001:7000)
    
    # TEST: y(7000:10000) predicted from y(6999:9999)
    X_ar1_test = np.column_stack([
        np.ones(TEST_END - TEST_START),
        Y[TEST_START-1:TEST_END-1, 0],
        Y[TEST_START-1:TEST_END-1, 1],
        Y[TEST_START-1:TEST_END-1, 2],
    ])
    Y_ar1_test = Y[TEST_START:TEST_END]
    
    Wout_ar1 = ridge_fit(X_ar1_train, Y_ar1_train, BETA_RIDGE)
    Y_ar1_pred = X_ar1_test @ Wout_ar1.T
    nrmse_ar1 = nrmse(Y_ar1_test, Y_ar1_pred)
    results.append({
        "baseline": "AR(1)",
        "NRMSE": nrmse_ar1,
        "horizon_steps": horizon,
        "dt": dt,
        "intercept": True,
        "description": "ridge [1, y(t-1)] -> y(t)"
    })
    
    # ===== AR(10) with INTERCEPT =====
    # Ridge from [1, y(t-1), ..., y(t-10)] to y(t)
    max_lag = 10
    
    # TRAIN: need y(1990:6999) to predict y(2000:7000)
    # X_ar10_train: for each t in [2000, 7000), collect [1, y(t-1), ..., y(t-10)]
    train_len = TRAIN_END - TRAIN_START - max_lag
    X_ar10_train_list = [np.ones(train_len)]  # intercept
    for lag in range(1, max_lag + 1):
        for l in range(L):
            X_ar10_train_list.append(Y[TRAIN_START + max_lag - lag:TRAIN_END - lag, l])
    X_ar10_train = np.column_stack(X_ar10_train_list)
    Y_ar10_train = Y[TRAIN_START + max_lag:TRAIN_END]
    
    # TEST: y(7000:10000) from y(6990:9999)
    test_len = TEST_END - TEST_START
    X_ar10_test_list = [np.ones(test_len)]  # intercept
    for lag in range(1, max_lag + 1):
        for l in range(L):
            X_ar10_test_list.append(Y[TEST_START - lag:TEST_END - lag, l])
    X_ar10_test = np.column_stack(X_ar10_test_list)
    Y_ar10_test = Y[TEST_START:TEST_END]
    
    Wout_ar10 = ridge_fit(X_ar10_train, Y_ar10_train, BETA_RIDGE)
    Y_ar10_pred = X_ar10_test @ Wout_ar10.T
    nrmse_ar10 = nrmse(Y_ar10_test, Y_ar10_pred)
    results.append({
        "baseline": "AR(10)",
        "NRMSE": nrmse_ar10,
        "horizon_steps": horizon,
        "dt": dt,
        "intercept": True,
        "description": "ridge [1, y(t-1..t-10)] -> y(t)"
    })
    
    # ===== ESN HEALTHY REFERENCE =====
    seed = 2001
    W, W_in, _ = build_reservoir(seed, U.shape[1])
    init_rng = np.random.default_rng(seed)
    x0_init = init_rng.uniform(-0.5, 0.5, N)
    X_full = run_reservoir(W, W_in, U, ALPHA, x0=x0_init)
    Wout = ridge_fit(X_full[TRAIN_START:TRAIN_END], Y[TRAIN_START:TRAIN_END], BETA_RIDGE)
    Y_pred = X_full[TEST_START:TEST_END] @ Wout.T
    nrmse_esn = nrmse(Y_test, Y_pred)
    results.append({
        "baseline": "ESN_healthy",
        "NRMSE": nrmse_esn,
        "horizon_steps": horizon,
        "dt": dt,
        "intercept": False,
        "description": f"ESN seed={seed}"
    })
    
    return results


def main():
    print("=" * 70)
    print("CHECK 5: AR(1) anomaly debug (EXPLORATORY)")
    print("=" * 70)
    print("Verifying corrections:")
    print("  (a) Intercept included in ridge design")
    print("  (b) Fit on TRAIN only, evaluate on TEST with correct alignment")
    print("  (c) Same target channel and normalization as pipeline NRMSE")
    print("  (d) Horizon and dt annotated")
    print()
    
    os.makedirs("resultados/fase1pre", exist_ok=True)
    
    baselines = lorenz_baselines_v3()
    
    # Print results
    print("CORRECTED BASELINES (Lorenz):")
    print(f"  {'Baseline':12s} | {'NRMSE':>10s} | {'Horizon':>8s} | {'Intercept':>9s} | Description")
    print("  " + "-" * 70)
    for r in baselines:
        print(f"  {r['baseline']:12s} | {r['NRMSE']:10.6f} | {r['horizon_steps']:8d} | {str(r['intercept']):>9s} | {r['description']}")
    
    # Save CSV
    out_csv = "resultados/fase1pre/baselines_lorenz_v3.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["baseline", "NRMSE", "horizon_steps", "dt", "intercept", "description"])
        w.writeheader()
        for r in baselines:
            w.writerow({k: (f"{v:.6f}" if k == "NRMSE" else v) for k, v in r.items()})
    
    print(f"\n[OK] {out_csv}")
    
    # Verdict
    print("\n" + "=" * 70)
    print("VERDICT (H3 - AR(1) anomaly):")
    print("=" * 70)
    
    persist_nrmse = [r for r in baselines if r["baseline"] == "persistence"][0]["NRMSE"]
    ar1_nrmse = [r for r in baselines if r["baseline"] == "AR(1)"][0]["NRMSE"]
    ar10_nrmse = [r for r in baselines if r["baseline"] == "AR(10)"][0]["NRMSE"]
    esn_nrmse = [r for r in baselines if r["baseline"] == "ESN_healthy"][0]["NRMSE"]
    
    print(f"\n  Persistence NRMSE: {persist_nrmse:.6f}")
    print(f"  AR(1) NRMSE:        {ar1_nrmse:.6f}")
    print(f"  AR(10) NRMSE:       {ar10_nrmse:.6f}")
    print(f"  ESN healthy NRMSE:  {esn_nrmse:.6f}")
    
    print("\n  Checks:")
    if ar1_nrmse <= persist_nrmse:
        print(f"    ✓ AR(1) ≤ persistence ({ar1_nrmse:.6f} ≤ {persist_nrmse:.6f})")
        print("    → Expected relation holds after corrections")
    else:
        print(f"    ✗ AR(1) > persistence ({ar1_nrmse:.6f} > {persist_nrmse:.6f})")
        print("    → ANOMALY PERSISTS despite corrections")
        print()
        print("  Possible explanations:")
        print("    - Segment statistics shift: TRAIN and TEST may have different")
        print("      mean/variance, making AR(1) coefficient estimated from TRAIN")
        print("      suboptimal for TEST")
        print("    - Intercept may not fully compensate for distribution shift")
        print("    - Persistence is genuinely better for this chaotic system")
        print("      at this prediction horizon")
    
    if esn_nrmse < ar10_nrmse:
        print(f"\n    ✓ ESN beats AR(10) ({esn_nrmse:.6f} < {ar10_nrmse:.6f})")
    else:
        print(f"\n    ✗ ESN does NOT beat AR(10) ({esn_nrmse:.6f} >= {ar10_nrmse:.6f})")


if __name__ == "__main__":
    main()

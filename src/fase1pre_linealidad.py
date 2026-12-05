# -*- coding: utf-8 -*-
"""Check 3 — Direct linearity test (tests H2 and the "quasi-linear" claim).

EXPLORATORY - Fase 1 Pre-checks

Compares tanh vs identity activation to test if the network operates
in a quasi-linear regime.

PRE-DECLARED VERDICT RULE:
  - If identity NRMSE within ±10% relative of tanh → "régimen lineal demostrado"
  - If identity much worse → "el régimen cuasi-lineal era una lectura de la métrica"
"""

import os
import csv
import time
import numpy as np
import scipy.sparse as sp

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

from datasets import load_task
from esn_core import build_reservoir, apply_damage, ridge_fit, ALPHA, BETA_RIDGE, N
from metrics import nrmse

TRAIN_START, TRAIN_END, TEST_START, TEST_END = 2000, 7000, 7000, 10000
TASKS = ["narma10", "mackeyglass", "lorenz"]
SEEDS = list(range(3001, 3011))
DAMAGE = 0.20


def run_reservoir_identity(W_dense, W_in, U, alpha, x0=None):
    """Run reservoir with IDENTITY activation (no tanh)."""
    T_len = U.shape[0]
    N_size = W_in.shape[0]
    X = np.empty((T_len, N_size), dtype=np.float64)
    x = np.zeros(N_size, dtype=np.float64) if x0 is None else x0.copy()
    
    Win_U = W_in @ U.T  # (N', T)
    
    is_sparse = sp.issparse(W_dense)
    for t in range(T_len):
        if is_sparse:
            pre = W_dense.dot(x) + Win_U[:, t]
        else:
            pre = W_dense @ x + Win_U[:, t]
        # IDENTITY: x = (1-α)·x + α·pre (NO tanh)
        x = (1.0 - alpha) * x + alpha * pre
        X[t] = x
    return X


def run_linearity_test(task_name, seed, use_identity=False, apply_dmg=False):
    """Run reservoir with specified activation and state."""
    dataset = load_task(task_name)
    U, Y = dataset["inputs"], dataset["targets"]
    K_in = U.shape[1]
    Y_train_seg, Y_test_seg = Y[TRAIN_START:TRAIN_END], Y[TEST_START:TEST_END]
    
    # Build reservoir
    W, W_in, _ = build_reservoir(seed, K_in)
    
    init_rng = np.random.default_rng(seed)
    x0_init = init_rng.uniform(-0.5, 0.5, N)
    
    if apply_dmg:
        # Apply damage, NO rescale
        W_prime, W_in_prime, alive, N_prime, _, _ = apply_damage(W, W_in, seed, damage_p=DAMAGE)
        W_dense = W_prime.toarray()
        W_in_use = W_in_prime
        x0_use = x0_init[alive]
    else:
        # Healthy state
        W_dense = W.toarray()
        W_in_use = W_in
        x0_use = x0_init
    
    # Run reservoir
    if use_identity:
        X_full = run_reservoir_identity(W_dense, W_in_use, U, ALPHA, x0=x0_use)
    else:
        from esn_core import run_reservoir
        X_full = run_reservoir(W_dense, W_in_use, U, ALPHA, x0=x0_use)
    
    # Fit and evaluate
    Wout = ridge_fit(X_full[TRAIN_START:TRAIN_END], Y_train_seg, BETA_RIDGE)
    nrmse_val = nrmse(Y_test_seg, X_full[TEST_START:TEST_END] @ Wout.T)
    
    return nrmse_val


def main():
    print("=" * 70)
    print("CHECK 3: Direct linearity test (EXPLORATORY)")
    print("=" * 70)
    print(f"Seeds: {SEEDS[0]}-{SEEDS[-1]} ({len(SEEDS)} seeds)")
    print(f"Tasks: {TASKS}")
    print(f"Activation: tanh vs identity")
    print(f"States: healthy vs damaged ({DAMAGE:.0%})")
    print()
    print("PRE-DECLARED VERDICT RULE:")
    print("  - If identity NRMSE within ±10% relative of tanh → \"régimen lineal demostrado\"")
    print("  - If identity much worse → \"el régimen cuasi-lineal era una lectura de la métrica\"")
    print()
    
    os.makedirs("resultados/fase1pre", exist_ok=True)
    
    results = []
    conditions = [
        ("tanh", "healthy", False, False),
        ("tanh", "damaged", False, True),
        ("identity", "healthy", True, False),
        ("identity", "damaged", True, True),
    ]
    
    total = len(TASKS) * len(SEEDS) * len(conditions)
    t_start = time.perf_counter()
    count = 0
    
    for task in TASKS:
        for seed in SEEDS:
            for activation, state, use_id, apply_dmg in conditions:
                count += 1
                if count % 10 == 0:
                    elapsed = time.perf_counter() - t_start
                    print(f"  [{count}/{total}] {task}/{activation}/{state}/seed={seed} ({elapsed:.1f}s)")
                
                nrmse_val = run_linearity_test(task, seed, use_identity=use_id, apply_dmg=apply_dmg)
                results.append({
                    "task": task,
                    "seed": seed,
                    "activation": activation,
                    "state": state,
                    "NRMSE": nrmse_val
                })
    
    # Save CSV
    out_csv = "resultados/fase1pre/linealidad.csv"
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["task", "seed", "activation", "state", "NRMSE"])
        w.writeheader()
        for r in results:
            w.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in r.items()})
    
    print(f"\n[OK] {out_csv} ({len(results)} rows, {time.perf_counter()-t_start:.1f}s)")
    
    # Compute mean table
    print("\n" + "=" * 70)
    print("MEAN NRMSE per (task, activation, state):")
    print("=" * 70)
    
    mean_results = {}
    for task in TASKS:
        mean_results[task] = {}
        for activation, state, _, _ in conditions:
            vals = [r["NRMSE"] for r in results 
                    if r["task"] == task and r["activation"] == activation and r["state"] == state]
            mean_results[task][(activation, state)] = np.mean(vals)
    
    # Print table
    print(f"{'Task':12s} | {'tanh_healthy':>12s} | {'tanh_damaged':>12s} | {'id_healthy':>12s} | {'id_damaged':>12s}")
    print("-" * 70)
    
    for task in TASKS:
        th = mean_results[task][("tanh", "healthy")]
        td = mean_results[task][("tanh", "damaged")]
        ih = mean_results[task][("identity", "healthy")]
        id_ = mean_results[task][("identity", "damaged")]
        print(f"{task:12s} | {th:12.4f} | {td:12.4f} | {ih:12.4f} | {id_:12.4f}")
    
    # Verdict per task
    print("\n" + "=" * 70)
    print("VERDICT (H2 - quasi-linear regime):")
    print("=" * 70)
    
    for task in TASKS:
        th = mean_results[task][("tanh", "healthy")]
        td = mean_results[task][("tanh", "damaged")]
        ih = mean_results[task][("identity", "healthy")]
        id_ = mean_results[task][("identity", "damaged")]
        
        # Check healthy state
        rel_diff_h = abs(ih - th) / th
        # Check damaged state
        rel_diff_d = abs(id_ - td) / td
        
        print(f"\n  {task}:")
        print(f"    Healthy: tanh={th:.4f}, identity={ih:.4f}, rel_diff={rel_diff_h:.1%}")
        print(f"    Damaged: tanh={td:.4f}, identity={id_:.4f}, rel_diff={rel_diff_d:.1%}")
        
        if rel_diff_h <= 0.10 and rel_diff_d <= 0.10:
            print(f"    → régimen lineal demostrado (identity within ±10% of tanh)")
        else:
            print(f"    → el régimen cuasi-lineal era una lectura de la métrica (identity much worse)")


if __name__ == "__main__":
    main()

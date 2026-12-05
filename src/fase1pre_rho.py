# -*- coding: utf-8 -*-
"""Check 1 — ρ optimum sweep on INTACT network (tests H1).

EXPLORATORY - Fase 1 Pre-checks

Sweeps spectral radius ρ_target on INTACT network to find optimal ρ per task.
This tests H1: if ρ* ≈ 0.95, the default setting is justified.
"""

import os
import csv
import time
import numpy as np

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

from datasets import load_task
from esn_core import build_reservoir, run_reservoir, ridge_fit, ALPHA, BETA_RIDGE, N
from metrics import nrmse

TRAIN_START, TRAIN_END, TEST_START, TEST_END = 2000, 7000, 7000, 10000
TASKS = ["narma10", "mackeyglass", "lorenz"]
SEEDS = list(range(3001, 3011))
RHO_VALUES = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.05, 1.15]


def run_rho_sweep(task_name, seed, rho_target):
    """Run intact network with specified ρ_target."""
    dataset = load_task(task_name)
    U, Y = dataset["inputs"], dataset["targets"]
    K_in = U.shape[1]
    Y_train_seg, Y_test_seg = Y[TRAIN_START:TRAIN_END], Y[TEST_START:TEST_END]
    
    # Build reservoir (arrives at RHO_TARGET=0.95 internally)
    W, W_in, _ = build_reservoir(seed, K_in)
    
    # Rescale to desired rho_target
    from esn_core import rescale_spectral
    W_rescaled, _ = rescale_spectral(W, rho_target)
    W_dense = W_rescaled.toarray()
    
    # Initial state from seed
    init_rng = np.random.default_rng(seed)
    x0_init = init_rng.uniform(-0.5, 0.5, N)
    
    # Run reservoir and fit
    X_full = run_reservoir(W_dense, W_in, U, ALPHA, x0=x0_init)
    Wout = ridge_fit(X_full[TRAIN_START:TRAIN_END], Y_train_seg, BETA_RIDGE)
    nrmse_val = nrmse(Y_test_seg, X_full[TEST_START:TEST_END] @ Wout.T)
    
    return nrmse_val


def main():
    print("=" * 70)
    print("CHECK 1: ρ optimum sweep on INTACT network (EXPLORATORY)")
    print("=" * 70)
    print(f"Seeds: {SEEDS[0]}-{SEEDS[-1]} ({len(SEEDS)} seeds)")
    print(f"ρ targets: {RHO_VALUES}")
    print(f"Tasks: {TASKS}")
    print()
    
    os.makedirs("resultados/fase1pre", exist_ok=True)
    
    results = []
    total = len(TASKS) * len(SEEDS) * len(RHO_VALUES)
    t_start = time.perf_counter()
    count = 0
    
    for task in TASKS:
        for seed in SEEDS:
            for rho in RHO_VALUES:
                count += 1
                if count % 10 == 0:
                    elapsed = time.perf_counter() - t_start
                    print(f"  [{count}/{total}] {task}/ρ={rho:.2f}/seed={seed} ({elapsed:.1f}s)")
                
                nrmse_val = run_rho_sweep(task, seed, rho)
                results.append({
                    "task": task,
                    "seed": seed,
                    "rho_target": rho,
                    "NRMSE": nrmse_val
                })
    
    # Save CSV
    out_csv = "resultados/fase1pre/rho_sweep.csv"
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["task", "seed", "rho_target", "NRMSE"])
        w.writeheader()
        for r in results:
            w.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in r.items()})
    
    print(f"\n[OK] {out_csv} ({len(results)} rows, {time.perf_counter()-t_start:.1f}s)")
    
    # Compute mean table per (task, rho)
    print("\n" + "=" * 70)
    print("MEAN NRMSE per (task, ρ):")
    print("=" * 70)
    
    mean_results = {}
    for task in TASKS:
        mean_results[task] = {}
        for rho in RHO_VALUES:
            vals = [r["NRMSE"] for r in results if r["task"] == task and r["rho_target"] == rho]
            mean_results[task][rho] = np.mean(vals)
    
    # Header
    header = f"{'Task':12s}"
    for rho in RHO_VALUES:
        header += f" | ρ={rho:.2f}"
    print(header)
    print("-" * len(header))
    
    for task in TASKS:
        row = f"{task:12s}"
        for rho in RHO_VALUES:
            row += f" | {mean_results[task][rho]:.4f}"
        print(row)
    
    # Find optimal ρ per task
    print("\n" + "=" * 70)
    print("OPTIMAL ρ per task (argmin NRMSE):")
    print("=" * 70)
    
    for task in TASKS:
        best_rho = min(RHO_VALUES, key=lambda r: mean_results[task][r])
        best_nrmse = mean_results[task][best_rho]
        nrmse_095 = mean_results[task][0.95]
        print(f"  {task:12s}: ρ* = {best_rho:.2f} (NRMSE = {best_nrmse:.4f}) | NRMSE@ρ=0.95 = {nrmse_095:.4f}")
    
    # Verdict
    print("\n" + "=" * 70)
    print("VERDICT (H1):")
    print("=" * 70)
    for task in TASKS:
        best_rho = min(RHO_VALUES, key=lambda r: mean_results[task][r])
        if abs(best_rho - 0.95) < 0.1:
            print(f"  {task}: ρ* ≈ 0.95 → default setting justified")
        else:
            print(f"  {task}: ρ* = {best_rho:.2f} ≠ 0.95 → may need adjustment")


if __name__ == "__main__":
    main()

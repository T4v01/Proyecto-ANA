# -*- coding: utf-8 -*-
"""fase0_regimen.py - Task D: Kernel rank + memory of improved reservoir.

Compute for BOTH input scales (0.1 base and 1.2 improved) and THREE states
(healthy / damaged / damaged+rescale):
- Kernel rank (participation ratio of state covariance eigenvalues)
- Memory capacity (MC = sum of rho_k^2 for k=1..100)
"""

import os
import csv
import numpy as np

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

from datasets import load_task
from esn_core import build_reservoir, apply_damage, run_reservoir, ridge_fit, rescale_spectral, ALPHA, BETA_RIDGE, N, RHO_TARGET

TRAIN_START, TRAIN_END, TEST_START, TEST_END = 2000, 7000, 7000, 10000


def compute_kernel_rank(X, threshold=1e-6):
    X_train = X[TRAIN_START:TRAIN_END]
    C = np.cov(X_train, rowvar=False)
    eigvals = np.linalg.eigvalsh(C)
    eigvals = eigvals[eigvals > threshold]
    if len(eigvals) == 0:
        return 0.0
    sum_eig = np.sum(eigvals)
    sum_eig_sq = np.sum(eigvals ** 2)
    if sum_eig_sq < 1e-10:
        return 0.0
    return (sum_eig ** 2) / sum_eig_sq


def compute_memory_capacity(X, U, max_delay=100, beta=1e-6):
    u = U[:, 0] if U.ndim > 1 else U
    X_train = X[TRAIN_START:TRAIN_END]
    u_train = u[TRAIN_START:TRAIN_END]
    
    mc = 0.0
    for k in range(1, min(max_delay + 1, len(u_train) - 1)):
        if k >= len(X_train) - 1:
            break
        X_k = X_train[k:]
        u_k = u_train[:-k]
        
        Wout_k = ridge_fit(X_k, u_k.reshape(-1, 1), beta)
        u_pred = X_k @ Wout_k.T
        
        if np.std(u_k) < 1e-10 or np.std(u_pred) < 1e-10:
            continue
        
        rho_k = np.corrcoef(u_k, u_pred.ravel())[0, 1]
        if not np.isnan(rho_k):
            mc += rho_k ** 2
    
    return mc


def compute_regimen_metrics(task_name, seed, damage, input_scale):
    dataset = load_task(task_name)
    U, Y = dataset["inputs"], dataset["targets"]
    K_in = U.shape[1]
    
    W, W_in_base, _ = build_reservoir(seed, K_in)
    W_in = W_in_base * input_scale
    
    init_rng = np.random.default_rng(seed)
    x0_init = init_rng.uniform(-0.5, 0.5, N)
    
    # Healthy
    X_healthy = run_reservoir(W, W_in, U, ALPHA, x0=x0_init)
    mc_healthy = compute_memory_capacity(X_healthy, U)
    kr_healthy = compute_kernel_rank(X_healthy)
    
    # Damaged
    W_prime, Win_prime, alive, N_prime, E_prime, K_rec = apply_damage(W, W_in, seed, damage_p=damage)
    x0_dam = x0_init[alive]
    X_damaged = run_reservoir(W_prime, Win_prime, U, ALPHA, x0=x0_dam)
    mc_damaged = compute_memory_capacity(X_damaged, U)
    kr_damaged = compute_kernel_rank(X_damaged)
    
    # Damaged + rescale (SR-RS)
    W_rescaled, rho_after = rescale_spectral(W_prime, RHO_TARGET)
    X_rescaled = run_reservoir(W_rescaled, Win_prime, U, ALPHA, x0=x0_dam)
    mc_rescaled = compute_memory_capacity(X_rescaled, U)
    kr_rescaled = compute_kernel_rank(X_rescaled)
    
    return {
        "tarea": task_name, "seed": seed, "damage": damage, "input_scale": input_scale,
        "MC_healthy": mc_healthy, "KR_healthy": kr_healthy,
        "MC_damaged": mc_damaged, "KR_damaged": kr_damaged,
        "MC_rescaled": mc_rescaled, "KR_rescaled": kr_rescaled,
    }


def main():
    print("=" * 70)
    print("FASE 0 - TASK D: Kernel rank + memory of improved reservoir")
    print("=" * 70)
    
    os.makedirs("resultados/fase0", exist_ok=True)
    
    TASKS = ["narma10", "mackeyglass", "lorenz"]
    SEED = 2001
    DAMAGE = 0.20
    INPUT_SCALES = [0.1, 1.2]
    
    results = []
    
    for task in TASKS:
        for scale in INPUT_SCALES:
            print(f"  {task}/scale={scale:.1f}...")
            res = compute_regimen_metrics(task, SEED, DAMAGE, scale)
            results.append(res)
    
    # Save results
    out_csv = "resultados/fase0/regimen_mejorado.csv"
    fieldnames = ["tarea", "seed", "damage", "input_scale", 
                  "MC_healthy", "KR_healthy", "MC_damaged", "KR_damaged",
                  "MC_rescaled", "KR_rescaled"]
    
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in results:
            w.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in r.items()})
    
    print(f"\n[OK] {out_csv}\n")
    
    # Print table
    print("RESULTS TABLE:")
    print(f"{ Tarea:<12} {Scale:>6} {KR_healthy:>10} {KR_damaged:>10} {KR_rescaled:>12} {MC_healthy:>10} {MC_damaged:>10} {MC_rescaled:>12}")
    print("-" * 90)
    for r in results:
        print(f"{r[tarea]:<12} {r[input_scale]:>6.1f} {r[KR_healthy]:>10.2f} {r[KR_damaged]:>10.2f} "
              f"{r[KR_rescaled]:>12.2f} {r[MC_healthy]:>10.2f} {r[MC_damaged]:>10.2f} {r[MC_rescaled]:>12.2f}")
    
    # Verdict
    print("\nVERDICT:")
    regime_changes = []
    for task in TASKS:
        kr_base = next(r["KR_rescaled"] for r in results if r["tarea"] == task and r["input_scale"] == 0.1)
        kr_improved = next(r["KR_rescaled"] for r in results if r["tarea"] == task and r["input_scale"] == 1.2)
        change_pct = abs(kr_improved - kr_base) / kr_base * 100 if kr_base > 0 else 0
        regime_changes.append((task, kr_base, kr_improved, change_pct))
    
    avg_change = np.mean([c[3] for c in regime_changes])
    if avg_change > 20:
        print(f"  ✓ input_scale=1.2 materially changes kernel rank (avg {avg_change:.1f}% change) → REGIME SHIFT")
    else:
        print(f"  ✗ input_scale=1.2 does NOT materially change kernel rank (avg {avg_change:.1f}% change) → NO REGIME SHIFT")


if __name__ == "__main__":
    main()

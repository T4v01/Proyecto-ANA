# -*- coding: utf-8 -*-
"""Check 4 — Full singular spectrum + second measure (completes H2).

EXPLORATORY - Fase 1 Pre-checks

Analyzes the state matrix spectrum over TRAIN window for:
- Healthy
- Damaged (no rescale)
- Damaged + rescale

Measures:
- Normalized singular value spectrum (σ_i²/Σσ², top 15)
- Participation ratio (kernel rank)
- Stable rank (Σσ_i²/σ_1²)

VERDICT: Does the spectrum show mass beyond the top 2-3 directions?
"""

import os
import csv
import numpy as np

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

from datasets import load_task
from esn_core import build_reservoir, apply_damage, run_reservoir, rescale_spectral, ALPHA, N
from metrics import nrmse

TRAIN_START, TRAIN_END = 2000, 7000
TASKS = ["narma10", "mackeyglass", "lorenz"]
SEED = 2001
DAMAGE = 0.20


def participation_ratio(singular_values):
    """Participation ratio = (Σσ_i²)² / Σσ_i⁴"""
    s2 = singular_values ** 2
    s2_sum = np.sum(s2)
    s4_sum = np.sum(singular_values ** 4)
    if s4_sum < 1e-30:
        return 0.0
    return (s2_sum ** 2) / s4_sum


def stable_rank(singular_values):
    """Stable rank = Σσ_i² / σ_1²"""
    s2 = singular_values ** 2
    s1_2 = singular_values[0] ** 2
    if s1_2 < 1e-30:
        return 0.0
    return np.sum(s2) / s1_2


def analyze_spectrum(task_name, state_name, X_train):
    """Analyze singular spectrum of state matrix."""
    # SVD
    U, s, Vt = np.linalg.svd(X_train, full_matrices=False)
    
    # Normalized spectrum (σ_i²/Σσ²)
    s2 = s ** 2
    total_var = np.sum(s2)
    normalized_spectrum = s2 / total_var
    
    # Metrics
    pr = participation_ratio(s)
    sr = stable_rank(s)
    
    return {
        "singular_values": s[:15],
        "normalized_spectrum": normalized_spectrum[:15],
        "participation_ratio": pr,
        "stable_rank": sr,
        "total_variance": total_var,
        "rank_effective": np.sum(s > 1e-6 * s[0])
    }


def main():
    print("=" * 70)
    print("CHECK 4: Full singular spectrum analysis (EXPLORATORY)")
    print("=" * 70)
    print(f"Seed: {SEED}")
    print(f"Tasks: {TASKS}")
    print(f"Damage: {DAMAGE:.0%}")
    print(f"States: healthy, damaged, damaged+rescale")
    print()
    
    os.makedirs("resultados/fase1pre", exist_ok=True)
    
    results = []
    
    for task in TASKS:
        print(f"\n{'='*70}")
        print(f"Task: {task}")
        print(f"{'='*70}")
        
        dataset = load_task(task)
        U, Y = dataset["inputs"], dataset["targets"]
        K_in = U.shape[1]
        
        # Build reservoir
        W, W_in, _ = build_reservoir(SEED, K_in)
        init_rng = np.random.default_rng(SEED)
        x0_init = init_rng.uniform(-0.5, 0.5, N)
        
        # State 1: Healthy
        print("\n  [1/3] Healthy state...")
        W_dense_h = W.toarray()
        X_full_h = run_reservoir(W_dense_h, W_in, U, ALPHA, x0=x0_init)
        X_train_h = X_full_h[TRAIN_START:TRAIN_END]
        spec_h = analyze_spectrum(task, "healthy", X_train_h)
        
        # State 2: Damaged (no rescale)
        print("  [2/3] Damaged state (no rescale)...")
        W_prime, W_in_prime, alive, N_prime, _, _ = apply_damage(W, W_in, SEED, damage_p=DAMAGE)
        W_dense_d = W_prime.toarray()
        X_full_d = run_reservoir(W_dense_d, W_in_prime, U, ALPHA, x0=x0_init[alive])
        X_train_d = X_full_d[TRAIN_START:TRAIN_END]
        spec_d = analyze_spectrum(task, "damaged", X_train_d)
        
        # State 3: Damaged + rescale
        print("  [3/3] Damaged + rescale state...")
        W_rescaled, rho_after = rescale_spectral(W_prime, 0.95)
        W_dense_dr = W_rescaled.toarray()
        X_full_dr = run_reservoir(W_dense_dr, W_in_prime, U, ALPHA, x0=x0_init[alive])
        X_train_dr = X_full_dr[TRAIN_START:TRAIN_END]
        spec_dr = analyze_spectrum(task, "damaged_rescale", X_train_dr)
        
        # Store results
        for state, spec in [("healthy", spec_h), ("damaged", spec_d), ("damaged_rescale", spec_dr)]:
            for i, (sv, ns) in enumerate(zip(spec["singular_values"], spec["normalized_spectrum"])):
                results.append({
                    "task": task,
                    "state": state,
                    "component": i + 1,
                    "singular_value": sv,
                    "normalized_variance": ns,
                    "participation_ratio": spec["participation_ratio"],
                    "stable_rank": spec["stable_rank"],
                    "rank_effective": spec["rank_effective"]
                })
        
        # Print per-task table
        print(f"\n  {'State':15s} | {'Part.Ratio':>10s} | {'StableRank':>10s} | {'Eff.Rank':>10s} | {'Top3 var%':>10s}")
        print("  " + "-" * 65)
        for state, spec in [("healthy", spec_h), ("damaged", spec_d), ("damaged_rescale", spec_dr)]:
            top3_var = np.sum(spec["normalized_spectrum"][:3]) * 100
            print(f"  {state:15s} | {spec['participation_ratio']:10.2f} | {spec['stable_rank']:10.2f} | {spec['rank_effective']:10d} | {top3_var:9.1f}%")
        
        # Print top 15 spectrum for each state
        print(f"\n  Normalized singular spectrum (top 15):")
        print(f"  {'Component':>8s} | {'Healthy':>12s} | {'Damaged':>12s} | {'Dam+Resc':>12s}")
        print("  " + "-" * 55)
        for i in range(15):
            print(f"  {i+1:8d} | {spec_h['normalized_spectrum'][i]:12.6f} | {spec_d['normalized_spectrum'][i]:12.6f} | {spec_dr['normalized_spectrum'][i]:12.6f}")
    
    # Save CSV
    out_csv = "resultados/fase1pre/espectro_singular.csv"
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["task", "state", "component", "singular_value", 
                                          "normalized_variance", "participation_ratio", 
                                          "stable_rank", "rank_effective"])
        w.writeheader()
        for r in results:
            w.writerow({k: (f"{v:.8f}" if isinstance(v, float) else v) for k, v in r.items()})
    
    print(f"\n[OK] {out_csv} ({len(results)} rows)")
    
    # Verdict
    print("\n" + "=" * 70)
    print("VERDICT (H2 - spectrum analysis):")
    print("=" * 70)
    print()
    for task in TASKS:
        task_results = [r for r in results if r["task"] == task and r["component"] == 1]
        h_pr = [r for r in task_results if r["state"] == "healthy"][0]["participation_ratio"]
        h_sr = [r for r in task_results if r["state"] == "healthy"][0]["stable_rank"]
        
        # Check if there's mass beyond top 2-3 directions
        # Low participation ratio or high stable rank indicates distributed spectrum
        if h_pr > 5 and h_sr > 3:
            print(f"  {task}: Spectrum distributed (PR={h_pr:.1f}, SR={h_sr:.1f}) → mass beyond top 2-3 dirs")
        elif h_pr > 3:
            print(f"  {task}: Moderately distributed (PR={h_pr:.1f}, SR={h_sr:.1f}) → some low-variance dirs")
        else:
            print(f"  {task}: Concentrated spectrum (PR={h_pr:.1f}, SR={h_sr:.1f}) → dominated by few dirs")


if __name__ == "__main__":
    main()

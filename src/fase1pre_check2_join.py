# -*- coding: utf-8 -*-
"""Check 2 — Intact vs SR (damaged, unscaled) comparison (cheap H1 corroboration).

EXPLORATORY - Fase 1 Pre-checks

Joins existing CSVs to compare intact NRMSE_pre with SR NRMSE_post (damaged, ρ unscaled).
NO new runs — just data analysis.

From:
- resultados/campania2001/confirmatoria.csv (intact NRMSE_pre)
- resultados/fase0/sr_confirmatorio.csv (SR NRMSE_post, damaged, ρ≈0.81-0.90)

VERDICT: Does SR ≤ intact hold? (Lorenz hypothesis supported)
"""

import os
import csv
import numpy as np

TASKS = ["narma10", "mackeyglass", "lorenz"]
DAMAGE_LEVELS = [0.10, 0.20, 0.30]
SEEDS = list(range(2001, 2031))


def load_csv(path):
    """Load CSV file into list of dicts."""
    with open(path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return list(reader)


def main():
    print("=" * 70)
    print("CHECK 2: Intact vs SR comparison (EXPLORATORY)")
    print("=" * 70)
    print("Source files:")
    print("  - resultados/campania2001/confirmatoria.csv (intact NRMSE_pre)")
    print("  - resultados/fase0/sr_confirmatorio.csv (SR NRMSE_post, damaged)")
    print()
    
    os.makedirs("resultados/fase1pre", exist_ok=True)
    
    # Load intact NRMSE_pre from confirmatoria.csv
    intact_path = "resultados/campania2001/confirmatoria.csv"
    sr_path = "resultados/fase0/sr_confirmatorio.csv"
    
    intact_data = load_csv(intact_path)
    sr_data = load_csv(sr_path)
    
    # Build lookup for intact NRMSE_pre by (task, seed, damage)
    # From confirmatoria.csv, take ANA (or any mechanism — they all have same NRMSE_pre)
    intact_lookup = {}
    for row in intact_data:
        key = (row["tarea"], int(row["semilla"]), float(row["nivel_danio"]))
        if row["mecanismo"] == "ANA":  # ANA has intact NRMSE_pre
            intact_lookup[key] = float(row["NRMSE_pre"])
    
    # Build lookup for SR NRMSE_post by (task, seed, damage)
    sr_lookup = {}
    for row in sr_data:
        key = (row["tarea"], int(row["semilla"]), float(row["nivel_danio"]))
        sr_lookup[key] = {
            "NRMSE_post": float(row["NRMSE_post"]),
            "rho_after": float(row["rho_after"])
        }
    
    # Compute means per (task, damage)
    results = []
    for task in TASKS:
        for damage in DAMAGE_LEVELS:
            intact_vals = []
            sr_vals = []
            rho_vals = []
            
            for seed in SEEDS:
                key = (task, seed, damage)
                if key in intact_lookup and key in sr_lookup:
                    intact_vals.append(intact_lookup[key])
                    sr_vals.append(sr_lookup[key]["NRMSE_post"])
                    rho_vals.append(sr_lookup[key]["rho_after"])
            
            if intact_vals and sr_vals:
                intact_mean = np.mean(intact_vals)
                sr_mean = np.mean(sr_vals)
                rho_mean = np.mean(rho_vals)
                
                # Flag: SR ≤ intact?
                sr_better = sr_mean <= intact_mean
                
                results.append({
                    "task": task,
                    "damage": damage,
                    "intact_NRMSE_pre": intact_mean,
                    "SR_NRMSE_post": sr_mean,
                    "rho_after_mean": rho_mean,
                    "SR_better_or_equal": sr_better
                })
    
    # Print table
    print("MEAN NRMSE comparison (seeds 2001-2030):")
    print(f"  {'Task':12s} | {'Damage':>6s} | {'Intact':>10s} | {'SR':>10s} | {'ρ_after':>8s} | {'SR≤Intact':>10s}")
    print("  " + "-" * 70)
    for r in results:
        flag = "✓ YES" if r["SR_better_or_equal"] else "✗ NO"
        print(f"  {r['task']:12s} | {r['damage']:6.2f} | {r['intact_NRMSE_pre']:10.4f} | {r['SR_NRMSE_post']:10.4f} | {r['rho_after_mean']:8.3f} | {flag:>10s}")
    
    # Save CSV
    out_csv = "resultados/fase1pre/intact_vs_sr.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["task", "damage", "intact_NRMSE_pre", "SR_NRMSE_post", 
                                          "rho_after_mean", "SR_better_or_equal"])
        w.writeheader()
        for r in results:
            w.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in r.items()})
    
    print(f"\n[OK] {out_csv}")
    
    # Check for MG recovery > 100%
    print("\n" + "=" * 70)
    print("MG Recovery Analysis (SR-RS < healthy?):")
    print("=" * 70)
    
    # Load SR-RS data
    sr_rs_data = [row for row in intact_data if row["mecanismo"] == "SR-RS"]
    
    for damage in DAMAGE_LEVELS:
        mg_sr_rs = [float(row["NRMSE_post"]) for row in sr_rs_data 
                    if row["tarea"] == "mackeyglass" and float(row["nivel_danio"]) == damage]
        mg_intact = [float(row["NRMSE_pre"]) for row in sr_rs_data 
                     if row["tarea"] == "mackeyglass" and float(row["nivel_danio"]) == damage]
        
        if mg_sr_rs and mg_intact:
            sr_rs_mean = np.mean(mg_sr_rs)
            intact_mean = np.mean(mg_intact)
            recovery_ratio = (intact_mean - sr_rs_mean) / intact_mean * 100
            
            print(f"  MG damage={damage:.2f}: SR-RS NRMSE = {sr_rs_mean:.4f}, Intact = {intact_mean:.4f}")
            if sr_rs_mean < intact_mean:
                print(f"    → SR-RS BEATS healthy by {(intact_mean - sr_rs_mean)/intact_mean*100:.1f}% (recovery > 100%)")
            else:
                print(f"    → SR-RS recovery = {recovery_ratio:.1f}%")
    
    # Verdict
    print("\n" + "=" * 70)
    print("VERDICT (H1 - cheap corroboration):")
    print("=" * 70)
    
    for task in TASKS:
        task_results = [r for r in results if r["task"] == task]
        all_better = all(r["SR_better_or_equal"] for r in task_results)
        any_better = any(r["SR_better_or_equal"] for r in task_results)
        
        if all_better:
            print(f"  {task}: SR ≤ intact at ALL damage levels → H1 SUPPORTED")
        elif any_better:
            better_at = [r["damage"] for r in task_results if r["SR_better_or_equal"]]
            print(f"  {task}: SR ≤ intact at damage={better_at} → partial support")
        else:
            print(f"  {task}: SR > intact at ALL damage levels → H1 NOT supported")


if __name__ == "__main__":
    main()

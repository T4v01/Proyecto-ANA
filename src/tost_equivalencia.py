# -*- coding: utf-8 -*-
"""tost_equivalencia.py — TOST equivalence testing para la campaña confirmatoria.

Protocolo pre-declarado:
- Margin Δ = 0.10 × mean(NRMSE_post of REFERENCE) in the same cell
- Unit = 30 paired differences (seed 2001-2030) per cell
- Contrasts: (i) ANA vs ALE-std, (ii) ANA vs SR-RS
- Family = Holm correction over 18 tests (2 contrasts × 9 cells)
- α = 0.05
- Equivalence holds iff BOTH one-sided tests reject after Holm
- Also report 90% two-sided CI of each paired mean difference
"""

import os
import csv
import numpy as np
from scipy import stats


def load_confirmatoria():
    """Carga el CSV de la campaña confirmatoria."""
    path = "resultados/campania2001/confirmatoria.csv"
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            r["semilla"] = int(r["semilla"])
            r["nivel_danio"] = float(r["nivel_danio"])
            r["NRMSE_post"] = float(r["NRMSE_post"])
            r["NRMSE_pre"] = float(r["NRMSE_pre"])
            rows.append(r)
    return rows


def compute_paired_differences(data, task, damage, mech_ana, mech_ref):
    """Computa las diferencias pareadas ANA - reference para una celda.
    
    Devuelve: array de diferencias (30,) o None si faltan datos
    """
    # Filtrar por tarea y daño
    ana_rows = [r for r in data 
                if r["tarea"] == task 
                and r["mecanismo"] == mech_ana 
                and r["nivel_danio"] == damage]
    ref_rows = [r for r in data 
                if r["tarea"] == task 
                and r["mecanismo"] == mech_ref 
                and r["nivel_danio"] == damage]
    
    if len(ana_rows) != 30 or len(ref_rows) != 30:
        return None
    
    # Ordenar por semilla para garantizar emparejamiento correcto
    ana_by_seed = {r["semilla"]: r for r in ana_rows}
    ref_by_seed = {r["semilla"]: r for r in ref_rows}
    
    diffs = []
    seeds = sorted(ana_by_seed.keys())
    
    for seed in seeds:
        if seed not in ref_by_seed:
            return None
        ana_val = ana_by_seed[seed]["NRMSE_post"]
        ref_val = ref_by_seed[seed]["NRMSE_post"]
        
        if np.isnan(ana_val) or np.isnan(ref_val):
            return None
        
        diffs.append(ana_val - ref_val)
    
    return np.array(diffs)


def tost_paired(diffs, delta):
    """Two One-Sided Tests (TOST) for equivalence.
    
    H0: |μ_diff| ≥ Δ  (non-equivalence)
    H1: |μ_diff| < Δ  (equivalence)
    
    Equivalence holds iff:
      t1 = test(d, +Δ, alternative='less')  rejects (mean < +Δ)
      t2 = test(d, -Δ, alternative='greater') rejects (mean > -Δ)
    
    Devuelve: (p_lower, p_upper, ci_low_90, ci_high_90, mean_diff)
    """
    n = len(diffs)
    mean_diff = np.mean(diffs)
    std_diff = np.std(diffs, ddof=1)
    
    # One-sided t-tests
    # t1: H0: μ = +Δ vs H1: μ < +Δ
    t1, p_lower = stats.ttest_1samp(diffs, delta, alternative='less')
    
    # t2: H0: μ = -Δ vs H1: μ > -Δ
    t2, p_upper = stats.ttest_1samp(diffs, -delta, alternative='greater')
    
    # 90% CI (two-sided)
    ci = stats.t.interval(0.90, df=n-1, loc=mean_diff, scale=std_diff/np.sqrt(n))
    ci_low_90, ci_high_90 = ci
    
    return p_lower, p_upper, ci_low_90, ci_high_90, mean_diff


def holm_correction(p_values):
    """Aplica corrección de Holm a una lista de p-values.
    
    Devuelve: lista de p-values ajustados (ordenados igual que input)
    """
    n = len(p_values)
    if n == 0:
        return []
    
    # Ordenar p-values con índices originales
    indexed = [(i, p) for i, p in enumerate(p_values)]
    indexed_sorted = sorted(indexed, key=lambda x: x[1])
    
    # Aplicar corrección de Holm
    p_adjusted = [0.0] * n
    cumulative_max = 0.0
    
    for rank, (orig_idx, p) in enumerate(indexed_sorted):
        adjusted = p * (n - rank)
        cumulative_max = max(cumulative_max, adjusted)
        p_adjusted[orig_idx] = min(cumulative_max, 1.0)
    
    return p_adjusted


def main():
    print("=" * 70)
    print("TOST EQUIVALENCE TESTING")
    print("=" * 70)
    print("Contrastes: (i) ANA vs ALE-std, (ii) ANA vs SR-RS")
    print("Margin: Δ = 0.10 × mean(NRMSE_post of REFERENCE)")
    print("Family: Holm correction over 18 tests (2 contrasts × 9 cells)")
    print("α = 0.05")
    print("=" * 70)
    
    data = load_confirmatoria()
    print(f"\nDatos cargados: {len(data)} filas")
    
    tasks = ["narma10", "mackeyglass", "lorenz"]
    damages = [0.10, 0.20, 0.30]
    
    # Recolectar todos los tests
    all_tests = []
    
    for contrast_name, ref_mech in [("ANA vs ALE-std", "ALE-std"), 
                                     ("ANA vs SR-RS", "SR-RS")]:
        for task in tasks:
            for damage in damages:
                # Compute paired differences
                diffs = compute_paired_differences(data, task, damage, "ANA", ref_mech)
                
                if diffs is None:
                    print(f"ERROR: Missing data for {contrast_name} / {task} / d={damage:.2f}")
                    continue
                
                # Compute delta (0.10 × mean of reference)
                ref_rows = [r for r in data 
                            if r["tarea"] == task 
                            and r["mecanismo"] == ref_mech 
                            and r["nivel_danio"] == damage]
                ref_mean = np.mean([r["NRMSE_post"] for r in ref_rows])
                delta = 0.10 * ref_mean
                
                # Run TOST
                p_lower, p_upper, ci_low, ci_high, mean_diff = tost_paired(diffs, delta)
                
                all_tests.append({
                    "contraste": contrast_name,
                    "tarea": task,
                    "daño": damage,
                    "n": len(diffs),
                    "mean_diff": mean_diff,
                    "delta": delta,
                    "IC90_low": ci_low,
                    "IC90_high": ci_high,
                    "p_lower": p_lower,
                    "p_upper": p_upper,
                })
    
    # Apply Holm correction to all p-values
    p_values_lower = [t["p_lower"] for t in all_tests]
    p_values_upper = [t["p_upper"] for t in all_tests]
    
    p_holm_lower = holm_correction(p_values_lower)
    p_holm_upper = holm_correction(p_values_upper)
    
    # Add corrected p-values to results
    for i, test in enumerate(all_tests):
        test["p_holm_lower"] = p_holm_lower[i]
        test["p_holm_upper"] = p_holm_upper[i]
        # Equivalence requires BOTH tests reject after Holm
        test["equivalente"] = (test["p_holm_lower"] < 0.05 and test["p_holm_upper"] < 0.05)
    
    # Write CSV
    out_path = "resultados/campania2001/tost_resultados.csv"
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        fieldnames = ["contraste", "tarea", "daño", "n", "mean_diff", "delta",
                      "IC90_low", "IC90_high", "p_lower", "p_upper",
                      "p_holm_lower", "p_holm_upper", "equivalente"]
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for test in all_tests:
            w.writerow({
                "contraste": test["contraste"],
                "tarea": test["tarea"],
                "daño": test["daño"],
                "n": test["n"],
                "mean_diff": f"{test['mean_diff']:.6f}",
                "delta": f"{test['delta']:.6f}",
                "IC90_low": f"{test['IC90_low']:.6f}",
                "IC90_high": f"{test['IC90_high']:.6f}",
                "p_lower": f"{test['p_lower']:.6f}",
                "p_upper": f"{test['p_upper']:.6f}",
                "p_holm_lower": f"{test['p_holm_lower']:.6f}",
                "p_holm_upper": f"{test['p_holm_upper']:.6f}",
                "equivalente": "SI" if test["equivalente"] else "NO",
            })
    print(f"[OK] {out_path}")
    
    # Print verdict table
    print("\n" + "=" * 70)
    print("VERDICT TABLE")
    print("=" * 70)
    print(f"{'Contraste':<20} {'Tarea':<12} {'Daño':>6} {'n':>3} "
          f"{'mean_diff':>10} {'Δ':>10} {'p_holm_lower':>12} {'p_holm_upper':>12} "
          f"{'Equiv':>6}")
    print("-" * 100)
    
    for test in all_tests:
        equiv_str = "YES" if test["equivalente"] else "NO"
        print(f"{test['contraste']:<20} {test['tarea']:<12} {test['daño']:>6.2f} "
              f"{test['n']:>3} {test['mean_diff']:>10.6f} {test['delta']:>10.6f} "
              f"{test['p_holm_lower']:>12.6f} {test['p_holm_upper']:>12.6f} "
              f"{equiv_str:>6}")
    
    # Summary
    n_equiv = sum(1 for t in all_tests if t["equivalente"])
    n_total = len(all_tests)
    print("\n" + "=" * 70)
    print(f"RESUMEN: {n_equiv}/{n_total} tests demuestran equivalencia (p < 0.05 after Holm)")
    print("=" * 70)
    
    # Detailed verdict
    print("\nVEREDICTO DETALLADO:")
    for contrast_name in ["ANA vs ALE-std", "ANA vs SR-RS"]:
        equiv_cells = [t for t in all_tests 
                       if t["contraste"] == contrast_name and t["equivalente"]]
        print(f"\n{contrast_name}:")
        print(f"  Celdas equivalentes: {len(equiv_cells)}/9")
        for t in equiv_cells:
            print(f"    - {t['tarea']} / d={t['daño']:.2f}: mean_diff={t['mean_diff']:.6f}")


if __name__ == "__main__":
    main()

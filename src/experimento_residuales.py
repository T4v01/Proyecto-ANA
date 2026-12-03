# -*- coding: utf-8 -*-
"""experimento_residuales.py — Experimento de variantes de coactividad residual."""

import os
import sys
import csv
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Thread caps ANTES de importar numpy
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

from src.datasets import load_task
from src.esn_core import build_reservoir, apply_damage, run_reservoir, ridge_fit, ALPHA, BETA_RIDGE, N
from src.metrics import nrmse, compute_tau_rls
from src.mechanisms import MECHANISMS

# Segmentos
WASHOUT = 2000
TRAIN_START = 2000
TRAIN_END = 7000
TEST_START = 7000
TEST_END = 10000

# Configuración del experimento
TASKS = ["narma10", "mackeyglass", "lorenz"]
CALIBRATION_SEEDS = list(range(1, 11))  # Seeds 1-10 (calibración)
LAMBDA_ANA = 0.5  # λ óptimo de calibración
GAMMA = 0.25      # γ óptimo de calibración


def run_single_ana(task_name, dataset, seed, lambda_ana, gamma, coa_mode):
    """Ejecuta una corrida ANA con un modo de coactividad específico."""
    U = dataset['inputs']
    Y = dataset['targets']
    K_in = U.shape[1]
    Y_train_seg = Y[TRAIN_START:TRAIN_END]
    Y_test_seg = Y[TEST_START:TEST_END]

    # Construir reservorio sano
    W, W_in, build_rng = build_reservoir(seed, K_in)
    init_rng = np.random.default_rng(seed)
    x0_init = init_rng.uniform(-0.5, 0.5, N)

    # Reservorio sano
    X_full = run_reservoir(W, W_in, U, ALPHA, x0=x0_init)
    X_train_healthy = X_full[TRAIN_START:TRAIN_END]
    X_test_healthy = X_full[TEST_START:TEST_END]

    # NRMSE pre
    Wout_healthy = ridge_fit(X_train_healthy, Y_train_seg, BETA_RIDGE)
    Y_pred_healthy = X_test_healthy @ Wout_healthy.T
    nrmse_pre = nrmse(Y_test_seg, Y_pred_healthy)

    # Daño
    W_prime, Win_prime, alive, N_prime, E_prime, K_rec = apply_damage(W, W_in, seed)

    # Reservorio dañado
    x0_dam = x0_init[alive]
    X_dam_full = run_reservoir(W_prime, Win_prime, U, ALPHA, x0=x0_dam)
    X_dam_train = X_dam_full[TRAIN_START:TRAIN_END]
    X_dam_test = X_dam_full[TEST_START:TEST_END]

    # Estados pre-daño
    X_pre_full = X_full[:TRAIN_END, :][:, alive]

    # Ejecutar ANA con parámetros
    try:
        result = MECHANISMS["ANA"](
            W_prime=W_prime,
            Win_prime=Win_prime,
            X_train=X_dam_train,
            Y_train=Y_train_seg,
            X_test=X_dam_test,
            Y_test=Y_test_seg,
            alive=alive,
            N_prime=N_prime,
            E_prime=E_prime,
            K_rec=K_rec,
            nrmse_pre=nrmse_pre,
            seed=seed,
            U_full=U,
            X_pre_full=X_pre_full,
            lambda_ana=lambda_ana,
            gamma=gamma,
            coa_mode=coa_mode,
        )
        
        # Calcular estadísticas de la matriz de coactividad para verificación
        X_coa = X_pre_full[-500:]  # últimos 500 estados
        
        if coa_mode == "standard":
            C = np.corrcoef(X_coa, rowvar=False)
        elif coa_mode == "referenced":
            X_ref = X_coa - np.mean(X_coa, axis=1, keepdims=True)
            C = np.corrcoef(X_ref, rowvar=False)
        elif coa_mode == "decorrelated":
            U_coa = U[TRAIN_END - 500:TRAIN_END]
            X_res = np.zeros_like(X_coa)
            for j in range(N_prime):
                x_j = X_coa[:, j]
                u_t = U_coa[:, 0]
                design = np.column_stack([np.ones(500), u_t])
                coeffs, _, _, _ = np.linalg.lstsq(design, x_j, rcond=None)
                x_j_pred = design @ coeffs
                X_res[:, j] = x_j - x_j_pred
            C = np.corrcoef(X_res, rowvar=False)
        
        C = np.nan_to_num(C, nan=0.0)
        
        # Extraer |c_ij| de pares candidatos (triángulo superior, sin diagonal)
        iu_i, iu_j = np.triu_indices(N_prime, k=1)
        abs_cij = np.abs(C[iu_i, iu_j])
        median_cij = np.median(abs_cij)
        p95_cij = np.percentile(abs_cij, 95)
        
        return {
            "NRMSE_post": result["NRMSE_post"],
            "tau_rec": result["tau_rec"],
            "t_rep_seg": result["t_rep_seg"],
            "median_cij": median_cij,
            "p95_cij": p95_cij,
            "failed": False,
        }
    except Exception as e:
        print(f"    ERROR: {task_name}, seed {seed}, coa_mode={coa_mode}: {e}")
        return {
            "NRMSE_post": np.nan,
            "tau_rec": 0,
            "t_rep_seg": 0.0,
            "median_cij": np.nan,
            "p95_cij": np.nan,
            "failed": True,
        }


def run_single_ale(task_name, dataset, seed):
    """Ejecuta una corrida ALE (control aleatorio)."""
    U = dataset['inputs']
    Y = dataset['targets']
    K_in = U.shape[1]
    Y_train_seg = Y[TRAIN_START:TRAIN_END]
    Y_test_seg = Y[TEST_START:TEST_END]

    # Construir reservorio sano
    W, W_in, build_rng = build_reservoir(seed, K_in)
    init_rng = np.random.default_rng(seed)
    x0_init = init_rng.uniform(-0.5, 0.5, N)

    # Reservorio sano
    X_full = run_reservoir(W, W_in, U, ALPHA, x0=x0_init)
    X_train_healthy = X_full[TRAIN_START:TRAIN_END]
    X_test_healthy = X_full[TEST_START:TEST_END]

    # NRMSE pre
    Wout_healthy = ridge_fit(X_train_healthy, Y_train_seg, BETA_RIDGE)
    Y_pred_healthy = X_test_healthy @ Wout_healthy.T
    nrmse_pre = nrmse(Y_test_seg, Y_pred_healthy)

    # Daño
    W_prime, Win_prime, alive, N_prime, E_prime, K_rec = apply_damage(W, W_in, seed)

    # Reservorio dañado
    x0_dam = x0_init[alive]
    X_dam_full = run_reservoir(W_prime, Win_prime, U, ALPHA, x0=x0_dam)
    X_dam_train = X_dam_full[TRAIN_START:TRAIN_END]
    X_dam_test = X_dam_full[TEST_START:TEST_END]

    # Ejecutar ALE
    result = MECHANISMS["ALE"](
        W_prime=W_prime,
        Win_prime=Win_prime,
        X_train=X_dam_train,
        Y_train=Y_train_seg,
        X_test=X_dam_test,
        Y_test=Y_test_seg,
        alive=alive,
        N_prime=N_prime,
        E_prime=E_prime,
        K_rec=K_rec,
        nrmse_pre=nrmse_pre,
        seed=seed,
        U_full=U,
    )
    return {
        "NRMSE_post": result["NRMSE_post"],
        "tau_rec": result["tau_rec"],
        "t_rep_seg": result["t_rep_seg"],
    }


def load_sr_baseline():
    """Carga el baseline SR desde el CSV de calibración."""
    sr_path = "resultados/calibracion_baseline_sr.csv"
    if not os.path.exists(sr_path):
        return None
    
    sr_results = []
    with open(sr_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            sr_results.append({
                "variante": "SR",
                "tarea": row["tarea"],
                "semilla": int(row["semilla"]),
                "NRMSE_post": float(row["NRMSE_post"]),
                "tau_rec": int(row["tau_rec"]),
                "t_rep_seg": float(row["t_rep_seg"]),
            })
    return sr_results


def main():
    t_global_start = time.perf_counter()
    
    # Crear directorios
    os.makedirs("resultados", exist_ok=True)
    os.makedirs("resultados/graficas", exist_ok=True)
    
    # Cargar datasets
    print("Cargando datasets...")
    datasets = {task: load_task(task) for task in TASKS}
    
    print("\n" + "="*70)
    print("EXPERIMENTO: VARIANTES DE COACTIVIDAD RESIDUAL")
    print("="*70)
    print(f"λ = {LAMBDA_ANA}, γ = {GAMMA} (mejores parámetros de calibración)")
    print(f"Seeds: {CALIBRATION_SEEDS[0]}-{CALIBRATION_SEEDS[-1]} (calibración)")
    print(f"Variantes: ANA-standard, ANA-referenced, ANA-decorrelated, ALE")
    
    # ═══ Paso 1: Variantes ANA ═════════════════════════════════
    all_results = []
    coa_modes = ["standard", "referenced", "decorrelated"]
    
    total_runs = len(coa_modes) * len(TASKS) * len(CALIBRATION_SEEDS)
    run_count = 0
    
    for coa_mode in coa_modes:
        print(f"\n{'='*70}")
        print(f"VARIANTE: ANA-{coa_mode}")
        print(f"{'='*70}")
        
        for task_name in TASKS:
            dataset = datasets[task_name]
            
            for seed in CALIBRATION_SEEDS:
                run_count += 1
                t_run = time.perf_counter()
                
                result = run_single_ana(task_name, dataset, seed, LAMBDA_ANA, GAMMA, coa_mode)
                
                elapsed_run = time.perf_counter() - t_run
                elapsed_total = time.perf_counter() - t_global_start
                
                all_results.append({
                    "variante": f"ANA-{coa_mode}",
                    "tarea": task_name,
                    "semilla": seed,
                    "NRMSE_post": result["NRMSE_post"],
                    "tau_rec": result["tau_rec"],
                    "t_rep_seg": result["t_rep_seg"],
                    "median_cij": result["median_cij"],
                    "p95_cij": result["p95_cij"],
                    "failed": result["failed"],
                })
                
                status = "FAIL" if result["failed"] else "OK"
                print(f"  [{run_count:3d}/{total_runs}] {task_name:12s} | "
                      f"seed {seed:2d} | NRMSE={result['NRMSE_post']:.4f} | "
                      f"τ={result['tau_rec']:2d} | med|c|={result['median_cij']:.3f} | "
                      f"{status} | {elapsed_run:.1f}s | total {elapsed_total:.0f}s", flush=True)
    
    # ═══ Paso 2: ALE (control aleatorio) ═══════════════════════
    print(f"\n{'='*70}")
    print("VARIANTE: ALE (control aleatorio)")
    print(f"{'='*70}")
    
    ale_total = len(TASKS) * len(CALIBRATION_SEEDS)
    ale_run_count = 0
    
    for task_name in TASKS:
        dataset = datasets[task_name]
        
        for seed in CALIBRATION_SEEDS:
            ale_run_count += 1
            t_run = time.perf_counter()
            
            result = run_single_ale(task_name, dataset, seed)
            
            elapsed_run = time.perf_counter() - t_run
            elapsed_total = time.perf_counter() - t_global_start
            
            all_results.append({
                "variante": "ALE",
                "tarea": task_name,
                "semilla": seed,
                "NRMSE_post": result["NRMSE_post"],
                "tau_rec": result["tau_rec"],
                "t_rep_seg": result["t_rep_seg"],
                "median_cij": np.nan,
                "p95_cij": np.nan,
                "failed": False,
            })
            
            print(f"  [{ale_run_count:2d}/{ale_total}] {task_name:12s} | "
                  f"seed {seed:2d} | NRMSE={result['NRMSE_post']:.4f} | "
                  f"τ={result['tau_rec']:2d} | "
                  f"{elapsed_run:.1f}s | total {elapsed_total:.0f}s", flush=True)
    
    # ═══ Paso 3: Cargar baseline SR ════════════════════════════
    print(f"\n{'='*70}")
    print("CARGANDO BASELINE SR")
    print(f"{'='*70}")
    
    sr_results = load_sr_baseline()
    if sr_results is None:
        print("WARNING: No se encontró resultados/calibracion_baseline_sr.csv")
        sr_results = []
    else:
        print(f"Cargado: {len(sr_results)} corridas SR")
        all_results.extend(sr_results)
    
    # ═══ Paso 4: Escribir CSVs ═════════════════════════════════
    print("\nEscribiendo resultados...")
    
    # variantes_residuales.csv
    with open("resultados/variantes_residuales.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "variante", "tarea", "semilla", "NRMSE_post", "tau_rec", "t_rep_seg",
            "median_cij", "p95_cij", "failed"])
        writer.writeheader()
        writer.writerows(all_results)
    print(f"[OK] resultados/variantes_residuales.csv ({len(all_results)} filas)")
    
    # ═══ Paso 5: Resumen por variante × tarea ═════════════════
    summary_rows = []
    
    variantes = ["SR", "ALE", "ANA-standard", "ANA-referenced", "ANA-decorrelated"]
    
    for variante in variantes:
        for task in TASKS:
            subset = [r for r in all_results 
                      if r["variante"] == variante and r["tarea"] == task 
                      and not r.get("failed", False)]
            
            if not subset:
                continue
            
            nrmse_values = [r["NRMSE_post"] for r in subset if not np.isnan(r["NRMSE_post"])]
            tau_values = [r["tau_rec"] for r in subset]
            
            summary_rows.append({
                "variante": variante,
                "tarea": task,
                "mean_NRMSE_post": np.mean(nrmse_values) if nrmse_values else np.nan,
                "median_NRMSE_post": np.median(nrmse_values) if nrmse_values else np.nan,
                "mean_tau_rec": np.mean(tau_values) if tau_values else 0,
            })
    
    with open("resultados/resumen_variantes.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "variante", "tarea", "mean_NRMSE_post", "median_NRMSE_post", "mean_tau_rec"])
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f"[OK] resultados/resumen_variantes.csv ({len(summary_rows)} filas)")
    
    # ═══ Paso 6: Estadísticas de |c_ij| ═══════════════════════
    coa_stats = []
    
    for variante in ["ANA-standard", "ANA-referenced", "ANA-decorrelated"]:
        for task in TASKS:
            subset = [r for r in all_results 
                      if r["variante"] == variante and r["tarea"] == task 
                      and not r.get("failed", False)]
            
            if not subset:
                continue
            
            median_vals = [r["median_cij"] for r in subset if not np.isnan(r.get("median_cij", np.nan))]
            p95_vals = [r["p95_cij"] for r in subset if not np.isnan(r.get("p95_cij", np.nan))]
            
            coa_stats.append({
                "variante": variante,
                "tarea": task,
                "mean_median_cij": np.mean(median_vals) if median_vals else np.nan,
                "mean_p95_cij": np.mean(p95_vals) if p95_vals else np.nan,
            })
    
    with open("resultados/variantes_coactividad_mediana.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "variante", "tarea", "mean_median_cij", "mean_p95_cij"])
        writer.writeheader()
        writer.writerows(coa_stats)
    print(f"[OK] resultados/variantes_coactividad_mediana.csv ({len(coa_stats)} filas)")
    
    # ═══ Paso 7: Comparación por tarea ════════════════════════
    print(f"\n{'='*70}")
    print("COMPARACIÓN POR TAREA")
    print(f"{'='*70}")
    
    comparison_data = {}
    for task in TASKS:
        comparison_data[task] = {}
        for variante in variantes:
            task_subset = [s for s in summary_rows 
                          if s["variante"] == variante and s["tarea"] == task]
            if task_subset:
                comparison_data[task][variante] = task_subset[0]["mean_NRMSE_post"]
            else:
                comparison_data[task][variante] = np.nan
    
    for task in TASKS:
        print(f"\n{task.upper()}")
        print("-" * 60)
        
        vals = comparison_data[task]
        for variante in variantes:
            val = vals.get(variante, np.nan)
            if not np.isnan(val):
                print(f"  {variante:20s}: {val:.6f}")
            else:
                print(f"  {variante:20s}: N/A")
        
        # Encontrar el ganador
        valid_vals = {v: vals[v] for v in variantes if not np.isnan(vals.get(v, np.nan))}
        if valid_vals:
            winner = min(valid_vals, key=valid_vals.get)
            print(f"  → GANADOR: {winner}")
    
    # ═══ Paso 8: Gráfica de comparación ═══════════════════════
    print("\nGenerando gráfica...")
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    for idx, task in enumerate(TASKS):
        ax = axes[idx]
        
        means = [comparison_data[task].get(v, np.nan) for v in variantes]
        x = np.arange(len(variantes))
        
        colors = ['coral', 'lightgray', 'steelblue', 'mediumseagreen', 'mediumpurple']
        bars = ax.bar(x, means, color=colors, edgecolor='black', linewidth=1.2)
        
        # Anotar valores
        for i, (bar, mean) in enumerate(zip(bars, means)):
            if not np.isnan(mean):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{mean:.3f}',
                       ha='center', va='bottom', fontsize=9, fontweight='bold')
        
        # Marcar el ganador con un borde más grueso
        valid_means = [(i, m) for i, m in enumerate(means) if not np.isnan(m)]
        if valid_means:
            winner_idx = min(valid_means, key=lambda x: x[1])[0]
            bars[winner_idx].set_edgecolor('red')
            bars[winner_idx].set_linewidth(3)
        
        ax.set_xlabel('Variante', fontsize=11)
        ax.set_ylabel('mean NRMSE_post', fontsize=11)
        ax.set_title(task.upper(), fontsize=12, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(variantes, rotation=45, ha='right', fontsize=9)
        ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('resultados/graficas/variantes_comparacion.png', dpi=200)
    plt.close()
    print("[OK] resultados/graficas/variantes_comparacion.png")
    
    # ═══ Paso 9: Reporte de |c_ij| ════════════════════════════
    print(f"\n{'='*70}")
    print("ESTADÍSTICAS DE |c_ij| (discriminación de coactividad)")
    print(f"{'='*70}")
    
    for task in TASKS:
        print(f"\n{task.upper()}")
        print("-" * 60)
        for stat in coa_stats:
            if stat["tarea"] == task:
                print(f"  {stat['variante']:20s}: median={stat['mean_median_cij']:.3f}, "
                      f"p95={stat['mean_p95_cij']:.3f}")
    
    # ═══ Resumen final ═════════════════════════════════════════
    t_total = time.perf_counter() - t_global_start
    
    print(f"\n{'='*70}")
    print("RESUMEN FINAL")
    print(f"{'='*70}")
    print(f"Total de corridas nuevas: {len(all_results) - len(sr_results)}")
    print(f"  - ANA variantes: {len(coa_modes) * len(TASKS) * len(CALIBRATION_SEEDS)} corridas")
    print(f"  - ALE: {len(TASKS) * len(CALIBRATION_SEEDS)} corridas")
    print(f"SR baseline: {len(sr_results)} corridas (reutilizado)")
    print(f"Tiempo total: {t_total:.1f}s ({t_total/60:.1f} min)")
    
    print(f"\n{'='*70}")
    print("VEREDICTO CIENTÍFICO")
    print(f"{'='*70}")
    
    for task in TASKS:
        print(f"\n{task.upper()}:")
        vals = comparison_data[task]
        
        sr_val = vals.get("SR", np.nan)
        ale_val = vals.get("ALE", np.nan)
        ana_std = vals.get("ANA-standard", np.nan)
        ana_ref = vals.get("ANA-referenced", np.nan)
        ana_dec = vals.get("ANA-decorrelated", np.nan)
        
        # Comparar ANA-standard con ALE
        if not np.isnan(ana_std) and not np.isnan(ale_val):
            if ana_std < ale_val:
                print(f"  ✓ ANA-standard ({ana_std:.4f}) < ALE ({ale_val:.4f})")
            else:
                print(f"  ✗ ANA-standard ({ana_std:.4f}) >= ALE ({ale_val:.4f})")
        
        # Comparar variantes residuales con ALE
        for name, val in [("ANA-referenced", ana_ref), ("ANA-decorrelated", ana_dec)]:
            if not np.isnan(val) and not np.isnan(ale_val):
                if val < ale_val:
                    mejora = ((ale_val - val) / ale_val) * 100
                    print(f"  ✓ {name} ({val:.4f}) < ALE ({ale_val:.4f}) — mejora {mejora:+.1f}%")
                else:
                    print(f"  ✗ {name} ({val:.4f}) >= ALE ({ale_val:.4f})")
        
        # Comparar con SR
        if not np.isnan(sr_val):
            best_ana = min([v for v in [ana_std, ana_ref, ana_dec] if not np.isnan(v)], default=np.nan)
            if not np.isnan(best_ana):
                if best_ana < sr_val:
                    mejora = ((sr_val - best_ana) / sr_val) * 100
                    print(f"  ✓ Mejor ANA ({best_ana:.4f}) < SR ({sr_val:.4f}) — mejora {mejora:+.1f}%")
                else:
                    print(f"  ✗ Mejor ANA ({best_ana:.4f}) >= SR ({sr_val:.4f})")
    
    print(f"\n{'='*70}")
    print("HIPÓTESIS: ¿Remover el común restaura el poder discriminativo de ANA?")
    print(f"{'='*70}")
    
    # Analizar si las variantes residuales mejoran sobre standard
    improvements = []
    for task in TASKS:
        vals = comparison_data[task]
        ana_std = vals.get("ANA-standard", np.nan)
        ana_ref = vals.get("ANA-referenced", np.nan)
        ana_dec = vals.get("ANA-decorrelated", np.nan)
        
        if not np.isnan(ana_std) and not np.isnan(ana_ref):
            improvements.append(("referenced", task, ana_ref < ana_std))
        if not np.isnan(ana_std) and not np.isnan(ana_dec):
            improvements.append(("decorrelated", task, ana_dec < ana_std))
    
    wins = sum(1 for _, _, improved in improvements if improved)
    total = len(improvements)
    
    if total > 0:
        win_rate = (wins / total) * 100
        print(f"\nVariantes residuales mejoran sobre standard: {wins}/{total} ({win_rate:.1f}%)")
        
        if win_rate > 50:
            print("→ HIPÓTESIS CONFIRMADA: Remover el común mejora ANA")
        else:
            print("→ HIPÓTESIS RECHAZADA: Remover el común NO mejora consistentemente")
    
    print(f"\nArchivos generados:")
    print(f"  - resultados/variantes_residuales.csv")
    print(f"  - resultados/resumen_variantes.csv")
    print(f"  - resultados/variantes_coactividad_mediana.csv")
    print(f"  - resultados/graficas/variantes_comparacion.png")


if __name__ == "__main__":
    main()

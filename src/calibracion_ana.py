# -*- coding: utf-8 -*-
"""calibracion_ana.py — Calibración de hiperparámetros ANA (λ × γ)."""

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

from .datasets import load_task
from .esn_core import build_reservoir, apply_damage, run_reservoir, ridge_fit, ALPHA, BETA_RIDGE, N
from .metrics import nrmse, compute_tau_rls
from .mechanisms import MECHANISMS

# Segmentos
WASHOUT = 2000
TRAIN_START = 2000
TRAIN_END = 7000
TEST_START = 7000
TEST_END = 10000

# Grid de calibración
LAMBDA_VALUES = [0.0, 0.5, 1.0, 2.0]
GAMMA_VALUES = [0.25, 0.5, 1.0]
TASKS = ["narma10", "mackeyglass", "lorenz"]
CALIBRATION_SEEDS = list(range(1, 11))  # Seeds 1-10


def run_single_ana(task_name, dataset, seed, lambda_ana, gamma):
    """Ejecuta una corrida ANA con parámetros específicos."""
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
        )
        return {
            "NRMSE_post": result["NRMSE_post"],
            "tau_rec": result["tau_rec"],
            "t_rep_seg": result["t_rep_seg"],
            "failed": False,
        }
    except Exception as e:
        print(f"    ERROR: {task_name}, seed {seed}, λ={lambda_ana}, γ={gamma}: {e}")
        return {
            "NRMSE_post": np.nan,
            "tau_rec": 0,
            "t_rep_seg": 0.0,
            "failed": True,
        }


def run_single_sr(task_name, dataset, seed):
    """Ejecuta una corrida SR (baseline)."""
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

    # Ejecutar SR
    result = MECHANISMS["SR"](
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


def main():
    t_global_start = time.perf_counter()
    
    # Crear directorios
    os.makedirs("resultados/calibracion", exist_ok=True)
    os.makedirs("resultados/graficas", exist_ok=True)
    
    # Cargar datasets
    print("Cargando datasets...")
    datasets = {task: load_task(task) for task in TASKS}
    
    # ═══ Paso 1: Grid ANA ═══════════════════════════════════════
    print("\n" + "="*70)
    print("CALIBRACIÓN ANA: Grid λ × γ")
    print("="*70)
    
    all_results = []
    config_id = 0
    total_configs = len(LAMBDA_VALUES) * len(GAMMA_VALUES)
    total_runs = total_configs * len(TASKS) * len(CALIBRATION_SEEDS)
    run_count = 0
    
    for lambda_ana in LAMBDA_VALUES:
        for gamma in GAMMA_VALUES:
            config_id += 1
            print(f"\n[Config {config_id}/{total_configs}] λ={lambda_ana}, γ={gamma}")
            
            for task_name in TASKS:
                dataset = datasets[task_name]
                
                for seed in CALIBRATION_SEEDS:
                    run_count += 1
                    t_run = time.perf_counter()
                    
                    result = run_single_ana(task_name, dataset, seed, lambda_ana, gamma)
                    
                    elapsed_run = time.perf_counter() - t_run
                    elapsed_total = time.perf_counter() - t_global_start
                    
                    all_results.append({
                        "config_id": config_id,
                        "lambda": lambda_ana,
                        "gamma": gamma,
                        "tarea": task_name,
                        "semilla": seed,
                        "NRMSE_post": result["NRMSE_post"],
                        "tau_rec": result["tau_rec"],
                        "t_rep_seg": result["t_rep_seg"],
                        "failed": result["failed"],
                    })
                    
                    status = "FAIL" if result["failed"] else "OK"
                    print(f"  [{run_count:3d}/{total_runs}] {task_name:12s} | "
                          f"seed {seed:2d} | NRMSE={result['NRMSE_post']:.4f} | "
                          f"τ={result['tau_rec']:2d} | {status} | "
                          f"{elapsed_run:.1f}s | total {elapsed_total:.0f}s", flush=True)
    
    # ═══ Paso 2: Baseline SR ════════════════════════════════════
    print("\n" + "="*70)
    print("BASELINE SR (seeds 1-10)")
    print("="*70)
    
    sr_results = []
    sr_run_count = 0
    sr_total = len(TASKS) * len(CALIBRATION_SEEDS)
    
    for task_name in TASKS:
        dataset = datasets[task_name]
        
        for seed in CALIBRATION_SEEDS:
            sr_run_count += 1
            t_run = time.perf_counter()
            
            result = run_single_sr(task_name, dataset, seed)
            
            elapsed_run = time.perf_counter() - t_run
            elapsed_total = time.perf_counter() - t_global_start
            
            sr_results.append({
                "tarea": task_name,
                "semilla": seed,
                "NRMSE_post": result["NRMSE_post"],
                "tau_rec": result["tau_rec"],
                "t_rep_seg": result["t_rep_seg"],
            })
            
            print(f"  [{sr_run_count:2d}/{sr_total}] {task_name:12s} | "
                  f"seed {seed:2d} | NRMSE={result['NRMSE_post']:.4f} | "
                  f"τ={result['tau_rec']:2d} | "
                  f"{elapsed_run:.1f}s | total {elapsed_total:.0f}s", flush=True)
    
    # ═══ Paso 3: Escribir CSVs ═════════════════════════════════
    print("\nEscribiendo resultados...")
    
    # calibracion_ana.csv
    with open("resultados/calibracion_ana.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "config_id", "lambda", "gamma", "tarea", "semilla",
            "NRMSE_post", "tau_rec", "t_rep_seg", "failed"])
        writer.writeheader()
        writer.writerows(all_results)
    print(f"[OK] resultados/calibracion_ana.csv ({len(all_results)} filas)")
    
    # calibracion_baseline_sr.csv
    with open("resultados/calibracion_baseline_sr.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "tarea", "semilla", "NRMSE_post", "tau_rec", "t_rep_seg"])
        writer.writeheader()
        writer.writerows(sr_results)
    print(f"[OK] resultados/calibracion_baseline_sr.csv ({len(sr_results)} filas)")
    
    # ═══ Paso 4: Resumen por configuración ═════════════════════
    summary_rows = []
    
    for lambda_ana in LAMBDA_VALUES:
        for gamma in GAMMA_VALUES:
            subset = [r for r in all_results 
                      if r["lambda"] == lambda_ana and r["gamma"] == gamma and not r["failed"]]
            if not subset:
                continue
            
            nrmse_values = [r["NRMSE_post"] for r in subset if not np.isnan(r["NRMSE_post"])]
            tau_values = [r["tau_rec"] for r in subset]
            
            # Mejor tarea para esta config
            task_means = {}
            for task in TASKS:
                task_subset = [r for r in subset if r["tarea"] == task]
                if task_subset:
                    task_means[task] = np.mean([r["NRMSE_post"] for r in task_subset])
            
            best_task = min(task_means, key=task_means.get) if task_means else "N/A"
            
            cfg_id = subset[0]["config_id"]
            summary_rows.append({
                "config_id": cfg_id,
                "lambda": lambda_ana,
                "gamma": gamma,
                "mean_NRMSE_post": np.mean(nrmse_values) if nrmse_values else np.nan,
                "mean_tau_rec": np.mean(tau_values) if tau_values else 0,
                "best_task": best_task,
            })
    
    with open("resultados/calibracion_resumen.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "config_id", "lambda", "gamma", "mean_NRMSE_post", "mean_tau_rec", "best_task"])
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f"[OK] resultados/calibracion_resumen.csv ({len(summary_rows)} filas)")
    
    # ═══ Paso 5: Encontrar la mejor config ════════════════════
    valid_summary = [s for s in summary_rows if not np.isnan(s["mean_NRMSE_post"])]
    if not valid_summary:
        print("\nERROR: No hay configuraciones válidas.")
        return
    
    best_config = min(valid_summary, key=lambda x: x["mean_NRMSE_post"])
    best_lambda = best_config["lambda"]
    best_gamma = best_config["gamma"]
    best_nrmse = best_config["mean_NRMSE_post"]
    
    print(f"\n{'='*70}")
    print("MEJOR CONFIGURACIÓN ANA")
    print(f"{'='*70}")
    print(f"λ* = {best_lambda}")
    print(f"γ* = {best_gamma}")
    print(f"mean NRMSE_post = {best_nrmse:.6f}")
    
    # ═══ Paso 6: Comparación por tarea ANA vs SR ══════════════
    print(f"\n{'='*70}")
    print("COMPARACIÓN ANA* vs SR BASELINE (por tarea)")
    print(f"{'='*70}")
    
    best_config_results = [r for r in all_results 
                           if r["lambda"] == best_lambda and r["gamma"] == best_gamma and not r["failed"]]
    
    comparison_data = []
    print(f"\n{'Tarea':<14s} {'ANA* NRMSE':>12s} {'SR NRMSE':>12s} {'Mejora':>8s} {'Veredicto':<12s}")
    print("-" * 70)
    
    for task in TASKS:
        ana_task = [r for r in best_config_results if r["tarea"] == task]
        sr_task = [r for r in sr_results if r["tarea"] == task]
        
        ana_mean = np.mean([r["NRMSE_post"] for r in ana_task]) if ana_task else np.nan
        sr_mean = np.mean([r["NRMSE_post"] for r in sr_task]) if sr_task else np.nan
        
        if not np.isnan(ana_mean) and not np.isnan(sr_mean):
            mejora = ((sr_mean - ana_mean) / sr_mean) * 100
            veredicto = "ANA gana" if ana_mean < sr_mean else "SR gana"
            mejora_str = f"{mejora:+.2f}%"
        else:
            mejora = 0
            veredicto = "N/A"
            mejora_str = "N/A"
        
        comparison_data.append({
            "tarea": task,
            "ana_mean": ana_mean,
            "sr_mean": sr_mean,
            "mejora": mejora,
        })
        
        print(f"{task:<14s} {ana_mean:>12.6f} {sr_mean:>12.6f} {mejora_str:>8s} {veredicto:<12s}")
    
    # ═══ Paso 7: Gráficas ══════════════════════════════════════
    print("\nGenerando gráficas...")
    
    # Heatmap λ × γ
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Crear matriz para el heatmap
    lambda_idx = {v: i for i, v in enumerate(LAMBDA_VALUES)}
    gamma_idx = {v: i for i, v in enumerate(GAMMA_VALUES)}
    
    heatmap_data = np.full((len(LAMBDA_VALUES), len(GAMMA_VALUES)), np.nan)
    
    for s in valid_summary:
        i = lambda_idx[s["lambda"]]
        j = gamma_idx[s["gamma"]]
        heatmap_data[i, j] = s["mean_NRMSE_post"]
    
    im = ax.imshow(heatmap_data, cmap='RdYlGn_r', aspect='auto')
    
    # Etiquetas
    ax.set_xticks(range(len(GAMMA_VALUES)))
    ax.set_yticks(range(len(LAMBDA_VALUES)))
    ax.set_xticklabels([f"{g}" for g in GAMMA_VALUES])
    ax.set_yticklabels([f"{l}" for l in LAMBDA_VALUES])
    ax.set_xlabel('γ (escala de peso)', fontsize=12)
    ax.set_ylabel('λ (costo topológico)', fontsize=12)
    ax.set_title('Calibración ANA: mean NRMSE_post (λ × γ)', fontsize=14, fontweight='bold')
    
    # Anotar valores
    for i in range(len(LAMBDA_VALUES)):
        for j in range(len(GAMMA_VALUES)):
            if not np.isnan(heatmap_data[i, j]):
                text_color = 'white' if heatmap_data[i, j] > np.nanmean(heatmap_data) else 'black'
                ax.text(j, i, f"{heatmap_data[i, j]:.2f}",
                       ha="center", va="center", color=text_color, fontsize=11, fontweight='bold')
    
    # Marcar la mejor config
    best_i = lambda_idx[best_lambda]
    best_j = gamma_idx[best_gamma]
    ax.add_patch(plt.Rectangle((best_j - 0.5, best_i - 0.5), 1, 1,
                               fill=False, edgecolor='blue', linewidth=4))
    
    plt.colorbar(im, ax=ax, label='mean NRMSE_post')
    plt.tight_layout()
    plt.savefig('resultados/graficas/calibracion_heatmap.png', dpi=200)
    plt.close()
    print("[OK] resultados/graficas/calibracion_heatmap.png")
    
    # Gráfica de comparación por tarea
    fig, ax = plt.subplots(figsize=(10, 6))
    
    x = np.arange(len(TASKS))
    width = 0.35
    
    ana_means = [d["ana_mean"] for d in comparison_data]
    sr_means = [d["sr_mean"] for d in comparison_data]
    
    bars1 = ax.bar(x - width/2, ana_means, width, label=f'ANA* (λ={best_lambda}, γ={best_gamma})', color='steelblue')
    bars2 = ax.bar(x + width/2, sr_means, width, label='SR Baseline', color='coral')
    
    ax.set_xlabel('Tarea', fontsize=12)
    ax.set_ylabel('mean NRMSE_post', fontsize=12)
    ax.set_title('Comparación: Mejor ANA vs SR Baseline', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(TASKS)
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('resultados/graficas/calibracion_comparacion.png', dpi=200)
    plt.close()
    print("[OK] resultados/graficas/calibracion_comparacion.png")
    
    # ═══ Resumen final ═════════════════════════════════════════
    t_total = time.perf_counter() - t_global_start
    
    print(f"\n{'='*70}")
    print("RESUMEN FINAL")
    print(f"{'='*70}")
    print(f"Total de corridas ANA: {len(all_results)} (12 configs × 3 tareas × 10 seeds)")
    print(f"Total de corridas SR: {len(sr_results)} (3 tareas × 10 seeds)")
    print(f"Tiempo total: {t_total:.1f}s ({t_total/60:.1f} min)")
    print(f"\nMejor configuración: λ={best_lambda}, γ={best_gamma}")
    print(f"mean NRMSE_post: {best_nrmse:.6f}")
    print(f"\nArchivos generados:")
    print(f"  - resultados/calibracion_ana.csv")
    print(f"  - resultados/calibracion_baseline_sr.csv")
    print(f"  - resultados/calibracion_resumen.csv")
    print(f"  - resultados/graficas/calibracion_heatmap.png")
    print(f"  - resultados/graficas/calibracion_comparacion.png")
    
    # ═══ Tabla resumen del grid ═══════════════════════════════
    print(f"\n{'='*70}")
    print("TABLA GRID λ × γ (mean NRMSE_post)")
    print(f"{'='*70}")
    print(f"\n{'λ \\ γ':<8s}", end="")
    for gamma in GAMMA_VALUES:
        print(f"{gamma:>10.2f}", end="")
    print()
    print("-" * (8 + 10 * len(GAMMA_VALUES)))
    
    for lambda_ana in LAMBDA_VALUES:
        print(f"{lambda_ana:<8.2f}", end="")
        for gamma in GAMMA_VALUES:
            value = heatmap_data[lambda_idx[lambda_ana], gamma_idx[gamma]]
            if not np.isnan(value):
                marker = " *" if lambda_ana == best_lambda and gamma == best_gamma else "  "
                print(f"{value:>8.4f}{marker}", end="")
            else:
                print(f"{'N/A':>10s}", end="")
        print()


if __name__ == "__main__":
    main()

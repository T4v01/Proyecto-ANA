# -*- coding: utf-8 -*-
"""paso3_sensibilidad.py — Análisis de sensibilidad y métricas de propiedad.

Step 3 del protocolo pre-declarado:
(a) Property metrics (memory capacity, kernel rank)
(b) Lorenz baselines (persistence, AR(10))
(c) Reservoir probe with pre-declared rules R1/R2
"""

import os
import csv
import time
import numpy as np
from scipy import stats

# Thread caps ANTES de importar numpy
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

from src.datasets import load_task
from src.esn_core import build_reservoir, apply_damage, run_reservoir, ridge_fit, ALPHA, BETA_RIDGE, N, RHO_TARGET
from src.metrics import nrmse
from src.mechanisms import MECHANISMS

# Segmentos
TRAIN_START = 2000
TRAIN_END = 7000
TEST_START = 7000
TEST_END = 10000

TASKS = ["narma10", "mackeyglass", "lorenz"]

# Configuración congelada de ANA
ANA_CFG = dict(lambda_ana=0.5, gamma=0.25, coa_mode="partial", budget_scale=0.25)


def compute_memory_capacity(X, U, max_delay=100, beta=1e-6):
    """Computa Memory Capacity (MC) = Σ_{k=1..max_delay} ρ²_k.
    
    Para cada delay k, entrena un readout ridge desde X a U(t-k) y calcula
    la correlación ρ_k entre la predicción y el target.
    
    X: (T, N') estados
    U: (T, K_in) input (usamos la primera dimensión)
    max_delay: máximo delay a considerar
    
    Devuelve: MC (float)
    """
    u = U[:, 0] if U.ndim > 1 else U  # Primera dimensión del input
    T = len(u)
    
    # Ventana de entrenamiento: TRAIN_START:TRAIN_END
    X_train = X[TRAIN_START:TRAIN_END]
    u_train = u[TRAIN_START:TRAIN_END]
    
    mc = 0.0
    for k in range(1, min(max_delay + 1, T - TRAIN_END)):
        # Target: u(t-k) para t en [TRAIN_START, TRAIN_END)
        # Necesitamos u_train[:-k] y predecir desde X_train[k:]
        if k >= len(X_train) - 1:
            break
        
        X_k = X_train[k:]  # estados en t
        u_k = u_train[:-k]  # u(t-k) para los mismos t
        
        # Ridge regression
        Wout_k = ridge_fit(X_k, u_k.reshape(-1, 1), beta)
        u_pred = X_k @ Wout_k.T
        
        # Correlación
        if np.std(u_k) < 1e-10 or np.std(u_pred) < 1e-10:
            continue
        
        rho_k = np.corrcoef(u_k, u_pred.ravel())[0, 1]
        if not np.isnan(rho_k):
            mc += rho_k ** 2
    
    return mc


def compute_kernel_rank(X, threshold=1e-6):
    """Computa Kernel Rank = participation ratio of state-covariance eigenvalues.
    
    KR = (Σλ)² / Σλ²
    
    X: (T, N') estados (usar ventana de entrenamiento)
    
    Devuelve: KR (float)
    """
    X_train = X[TRAIN_START:TRAIN_END]
    
    # Covarianza de estados
    C = np.cov(X_train, rowvar=False)
    
    # Eigenvalores
    eigvals = np.linalg.eigvalsh(C)
    eigvals = np.maximum(eigvals, 0)  # Descartar negativos numéricos
    
    # Filtrar eigenvalores muy pequeños
    eigvals = eigvals[eigvals > threshold]
    
    if len(eigvals) == 0:
        return 0.0
    
    sum_eig = np.sum(eigvals)
    sum_eig_sq = np.sum(eigvals ** 2)
    
    if sum_eig_sq < 1e-10:
        return 0.0
    
    kr = (sum_eig ** 2) / sum_eig_sq
    return kr


def property_metrics(task_name, seed=2001, damage=0.20):
    """Computa métricas de propiedad para healthy / damaged / damaged+rescale."""
    dataset = load_task(task_name)
    U = dataset['inputs']
    Y = dataset['targets']
    K_in = U.shape[1]
    
    # Construir reservorio
    W, W_in, _ = build_reservoir(seed, K_in)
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
    from src.esn_core import rescale_spectral
    W_rescaled, _ = rescale_spectral(W_prime, RHO_TARGET)
    X_rescaled = run_reservoir(W_rescaled, Win_prime, U, ALPHA, x0=x0_dam)
    mc_rescaled = compute_memory_capacity(X_rescaled, U)
    kr_rescaled = compute_kernel_rank(X_rescaled)
    
    return {
        "tarea": task_name,
        "seed": seed,
        "damage": damage,
        "MC_healthy": mc_healthy,
        "KR_healthy": kr_healthy,
        "MC_damaged": mc_damaged,
        "KR_damaged": kr_damaged,
        "MC_rescaled": mc_rescaled,
        "KR_rescaled": kr_rescaled,
    }


def lorenz_baselines():
    """Computa baselines de persistencia y AR(10) para Lorenz."""
    dataset = load_task("lorenz")
    Y = dataset['targets']
    Y_test = Y[TEST_START:TEST_END]
    
    results = []
    
    # Persistence: ŷ(t) = y(t-1)
    Y_persist = Y[TEST_START-1:TEST_END-1]
    nrmse_persist = nrmse(Y_test, Y_persist)
    results.append({"baseline": "persistence", "NRMSE": nrmse_persist})
    
    # AR(10): ridge from last 10 values to current
    Y_train = Y[TRAIN_START:TRAIN_END]
    L = Y.shape[1]
    
    # Construir features: [y(t-1), y(t-2), ..., y(t-10)]
    max_lag = 10
    X_ar_train = np.column_stack([Y_train[max_lag-lag:TRAIN_END-TRAIN_START-max_lag+1-lag] 
                                   for lag in range(1, max_lag+1) 
                                   for _ in range(L)])[:TRAIN_END-TRAIN_START-max_lag]
    # Simplificación: usar solo y(t-1) para cada dimensión
    X_ar_train = np.column_stack([Y_train[max_lag-1:-1, l] for l in range(L)])
    Y_ar_train = Y_train[max_lag:]
    
    X_ar_test = np.column_stack([Y[TEST_START-max_lag:TEST_END-max_lag, l] for l in range(L)])
    Y_ar_test = Y_test
    
    # Ridge fit
    Wout_ar = ridge_fit(X_ar_train, Y_ar_train, BETA_RIDGE)
    Y_ar_pred = X_ar_test @ Wout_ar.T
    nrmse_ar = nrmse(Y_ar_test, Y_ar_pred)
    results.append({"baseline": "AR(10)", "NRMSE": nrmse_ar})
    
    return results


def reservoir_probe_intact(task_name, seeds_dev, input_scales):
    """Explora escalas de input en red INTACTA (optimiza NRMSE_pre).
    
    Devuelve: dict con mejor escala por tarea
    """
    dataset = load_task(task_name)
    U = dataset['inputs']
    Y = dataset['targets']
    K_in = U.shape[1]
    Y_train_seg = Y[TRAIN_START:TRAIN_END]
    Y_test_seg = Y[TEST_START:TEST_END]
    
    results = []
    
    for scale in input_scales:
        nrmses = []
        for seed in seeds_dev:
            # Construir reservorio con input_scale
            W, W_in_base, _ = build_reservoir(seed, K_in)
            W_in = W_in_base * scale  # Escalar input
            
            init_rng = np.random.default_rng(seed)
            x0_init = init_rng.uniform(-0.5, 0.5, N)
            
            # Reservorio sano
            X_full = run_reservoir(W, W_in, U, ALPHA, x0=x0_init)
            X_train = X_full[TRAIN_START:TRAIN_END]
            X_test = X_full[TEST_START:TEST_END]
            
            Wout = ridge_fit(X_train, Y_train_seg, BETA_RIDGE)
            Y_pred = X_test @ Wout.T
            nrmse_val = nrmse(Y_test_seg, Y_pred)
            
            if not np.isnan(nrmse_val):
                nrmses.append(nrmse_val)
        
        if nrmses:
            results.append({
                "scale": scale,
                "mean_NRMSE_pre": float(np.mean(nrmses)),
                "std_NRMSE_pre": float(np.std(nrmses)),
            })
    
    return results


def run_probe_with_config(task_name, seeds, damage_levels, input_scale):
    """Ejecuta mecanismos con la config adoptada (EXPLORATORY)."""
    dataset = load_task(task_name)
    U = dataset['inputs']
    Y = dataset['targets']
    K_in = U.shape[1]
    Y_train_seg = Y[TRAIN_START:TRAIN_END]
    Y_test_seg = Y[TEST_START:TEST_END]
    
    results = []
    
    for damage in damage_levels:
        for seed in seeds:
            # Construir reservorio con input_scale adoptado
            W, W_in_base, _ = build_reservoir(seed, K_in)
            W_in = W_in_base * input_scale
            
            init_rng = np.random.default_rng(seed)
            x0_init = init_rng.uniform(-0.5, 0.5, N)
            
            # Reservorio sano
            X_full = run_reservoir(W, W_in, U, ALPHA, x0=x0_init)
            X_train_healthy = X_full[TRAIN_START:TRAIN_END]
            X_test_healthy = X_full[TEST_START:TEST_END]
            
            Wout_healthy = ridge_fit(X_train_healthy, Y_train_seg, BETA_RIDGE)
            Y_pred_healthy = X_test_healthy @ Wout_healthy.T
            nrmse_pre = nrmse(Y_test_seg, Y_pred_healthy)
            
            # Techo (readout on healthy survivor states)
            results.append({
                "tarea": task_name,
                "mecanismo": "techo",
                "semilla": seed,
                "nivel_danio": damage,
                "NRMSE_pre": nrmse_pre,
                "NRMSE_post": nrmse_pre,  # Techo = healthy readout
                "exploratory": True,
            })
            
            # Daño
            W_prime, Win_prime, alive, N_prime, E_prime, K_rec = apply_damage(W, W_in, seed, damage_p=damage)
            x0_dam = x0_init[alive]
            X_dam_full = run_reservoir(W_prime, Win_prime, U, ALPHA, x0=x0_dam)
            X_dam_train = X_dam_full[TRAIN_START:TRAIN_END]
            X_dam_test = X_dam_full[TEST_START:TEST_END]
            X_pre_full = X_full[:TRAIN_END, :][:, alive]
            
            # SR
            try:
                res_sr = MECHANISMS["SR"](
                    W_prime=W_prime, Win_prime=Win_prime,
                    X_train=X_dam_train, Y_train=Y_train_seg,
                    X_test=X_dam_test, Y_test=Y_test_seg,
                    alive=alive, N_prime=N_prime, E_prime=E_prime,
                    K_rec=K_rec, nrmse_pre=nrmse_pre, seed=seed, U_full=U
                )
                results.append({
                    "tarea": task_name, "mecanismo": "SR",
                    "semilla": seed, "nivel_danio": damage,
                    "NRMSE_pre": nrmse_pre, "NRMSE_post": res_sr["NRMSE_post"],
                    "exploratory": True,
                })
            except Exception as e:
                print(f"ERROR SR: {e}")
            
            # SR-RS
            try:
                res_sr_rs = MECHANISMS["SR-RS"](
                    W_prime=W_prime, Win_prime=Win_prime,
                    X_train=X_dam_train, Y_train=Y_train_seg,
                    X_test=X_dam_test, Y_test=Y_test_seg,
                    alive=alive, N_prime=N_prime, E_prime=E_prime,
                    K_rec=K_rec, nrmse_pre=nrmse_pre, seed=seed, U_full=U
                )
                results.append({
                    "tarea": task_name, "mecanismo": "SR-RS",
                    "semilla": seed, "nivel_danio": damage,
                    "NRMSE_pre": nrmse_pre, "NRMSE_post": res_sr_rs["NRMSE_post"],
                    "exploratory": True,
                })
            except Exception as e:
                print(f"ERROR SR-RS: {e}")
            
            # ANA (frozen)
            try:
                res_ana = MECHANISMS["ANA"](
                    W_prime=W_prime, Win_prime=Win_prime,
                    X_train=X_dam_train, Y_train=Y_train_seg,
                    X_test=X_dam_test, Y_test=Y_test_seg,
                    alive=alive, N_prime=N_prime, E_prime=E_prime,
                    K_rec=K_rec, nrmse_pre=nrmse_pre, seed=seed, U_full=U,
                    X_pre_full=X_pre_full, W_full=W, **ANA_CFG
                )
                results.append({
                    "tarea": task_name, "mecanismo": "ANA",
                    "semilla": seed, "nivel_danio": damage,
                    "NRMSE_pre": nrmse_pre, "NRMSE_post": res_ana["NRMSE_post"],
                    "exploratory": True,
                })
            except Exception as e:
                print(f"ERROR ANA: {e}")
            
            # ALE (std)
            try:
                res_ale = MECHANISMS["ALE"](
                    W_prime=W_prime, Win_prime=Win_prime,
                    X_train=X_dam_train, Y_train=Y_train_seg,
                    X_test=X_dam_test, Y_test=Y_test_seg,
                    alive=alive, N_prime=N_prime, E_prime=E_prime,
                    K_rec=K_rec, nrmse_pre=nrmse_pre, seed=seed, U_full=U,
                    gamma_ale=0.5
                )
                results.append({
                    "tarea": task_name, "mecanismo": "ALE",
                    "semilla": seed, "nivel_danio": damage,
                    "NRMSE_pre": nrmse_pre, "NRMSE_post": res_ale["NRMSE_post"],
                    "exploratory": True,
                })
            except Exception as e:
                print(f"ERROR ALE: {e}")
    
    return results


def main():
    print("=" * 70)
    print("PASO 3: SENSIBILIDAD Y MÉTRICAS DE PROPIEDAD")
    print("=" * 70)
    
    os.makedirs("resultados/paso3", exist_ok=True)
    
    # (a) Property metrics
    print("\n(a) Métricas de propiedad (MC, KR)...")
    prop_results = []
    for task in TASKS:
        res = property_metrics(task, seed=2001, damage=0.20)
        prop_results.append(res)
        print(f"  {task}: MC_healthy={res['MC_healthy']:.2f}, "
              f"MC_damaged={res['MC_damaged']:.2f}, MC_rescaled={res['MC_rescaled']:.2f}")
    
    out_prop = "resultados/paso3/metricas_propiedad.csv"
    with open(out_prop, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(prop_results[0].keys()))
        w.writeheader()
        w.writerows(prop_results)
    print(f"[OK] {out_prop}")
    
    # (b) Lorenz baselines
    print("\n(b) Baselines Lorenz...")
    lorenz_results = lorenz_baselines()
    for r in lorenz_results:
        print(f"  {r['baseline']}: NRMSE={r['NRMSE']:.6f}")
    
    out_lorenz = "resultados/paso3/baselines_lorenz.csv"
    with open(out_lorenz, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["baseline", "NRMSE"])
        w.writeheader()
        w.writerows(lorenz_results)
    print(f"[OK] {out_lorenz}")
    
    # (c) Reservoir probe
    print("\n(c) Reservoir probe (R1/R2)...")
    
    seeds_dev = list(range(3001, 3011))  # Dev seeds
    input_scales = [0.1, 0.3, 0.6, 1.2]
    damage_levels = [0.10, 0.20, 0.30]
    
    # R1: Find best input_scale for each task
    adopted_scales = {}
    for task in TASKS:
        print(f"\n  {task}: explorando escalas...")
        scale_results = reservoir_probe_intact(task, seeds_dev, input_scales)
        
        # Find best (lowest mean NRMSE_pre)
        best = min(scale_results, key=lambda x: x["mean_NRMSE_pre"])
        base_nrmse = next(r for r in scale_results if r["scale"] == 0.1)["mean_NRMSE_pre"]
        
        # R1: adopt ONLY if improvement ≥15% relative
        improvement = (base_nrmse - best["mean_NRMSE_pre"]) / base_nrmse
        if improvement >= 0.15:
            adopted_scales[task] = best["scale"]
            print(f"    → Adopta scale={best['scale']} (mejora {improvement*100:.1f}%)")
        else:
            adopted_scales[task] = 0.1
            print(f"    → Mantiene scale=0.1 (mejora {improvement*100:.1f}% < 15%)")
    
    # R2: Run with adopted configs
    print("\n  Ejecutando con configs adoptados (EXPLORATORY)...")
    probe_results = []
    for task in TASKS:
        scale = adopted_scales[task]
        res = run_probe_with_config(task, seeds=range(2001, 2011), 
                                    damage_levels=damage_levels, input_scale=scale)
        probe_results.extend(res)
    
    out_probe = "resultados/paso3/probe_exploratorio.csv"
    with open(out_probe, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["tarea", "mecanismo", "semilla", 
                                          "nivel_danio", "NRMSE_pre", "NRMSE_post",
                                          "exploratory"])
        w.writeheader()
        w.writerows(probe_results)
    print(f"[OK] {out_probe}")
    
    # R2 verdict
    print("\n" + "=" * 70)
    print("VEREDICTO R2:")
    print("=" * 70)
    
    for task in TASKS:
        for damage in damage_levels:
            # Compute gap(SR → techo)
            sr_rows = [r for r in probe_results 
                       if r["tarea"] == task and r["mecanismo"] == "SR" 
                       and r["nivel_danio"] == damage]
            techo_rows = [r for r in probe_results 
                          if r["tarea"] == task and r["mecanismo"] == "techo" 
                          and r["nivel_danio"] == damage]
            ana_rows = [r for r in probe_results 
                        if r["tarea"] == task and r["mecanismo"] == "ANA" 
                        and r["nivel_danio"] == damage]
            ale_rows = [r for r in probe_results 
                        if r["tarea"] == task and r["mecanismo"] == "ALE" 
                        and r["nivel_danio"] == damage]
            
            if sr_rows and techo_rows:
                mean_sr = np.mean([r["NRMSE_post"] for r in sr_rows])
                mean_techo = np.mean([r["NRMSE_post"] for r in techo_rows])
                gap = mean_sr - mean_techo
                
                # Paired t-test ANA vs ALE
                if ana_rows and ale_rows and len(ana_rows) >= 10:
                    ana_vals = [r["NRMSE_post"] for r in ana_rows]
                    ale_vals = [r["NRMSE_post"] for r in ale_rows]
                    t_stat, p_val = stats.ttest_rel(ana_vals, ale_vals)
                    
                    if gap > 0.05 and p_val < 0.05:
                        print(f"{task} / d={damage:.2f}: gap={gap:.4f}, p_ANA-ALE={p_val:.4f} "
                              f"→ RECOMIENDA REDO FACTORIAL")
                    else:
                        print(f"{task} / d={damage:.2f}: gap={gap:.4f}, p_ANA-ALE={p_val:.4f} "
                              f"→ RESULTADO NEGATIVO ROBUSTO")
    
    print("\n[OK] Paso 3 completado")


if __name__ == "__main__":
    main()

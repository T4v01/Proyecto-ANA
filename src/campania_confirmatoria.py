# -*- coding: utf-8 -*-
"""campania_confirmatoria.py — Campaña confirmatoria con semillas 2001-2030.

Protocolo pre-declarado:
- Semillas: 2001-2030 (30)
- TOST (equivalence testing): margin Δ = 0.10 × mean(NRMSE_post of REFERENCE)
- Contrastes: (i) ANA vs ALE-std, (ii) ANA vs SR-RS
- Familia: Holm correction over 18 tests (2 contrasts × 9 cells)
- α = 0.05
"""

import os
import sys
import csv
import time
import numpy as np

# Thread caps ANTES de importar numpy
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

from src.datasets import load_task
from src.esn_core import build_reservoir, apply_damage, run_reservoir, ridge_fit, ALPHA, BETA_RIDGE, N
from src.metrics import nrmse
from src.mechanisms import MECHANISMS

# Segmentos
TRAIN_START = 2000
TRAIN_END = 7000
TEST_START = 7000
TEST_END = 10000

TASKS = ["narma10", "mackeyglass", "lorenz"]
SEEDS = list(range(2001, 2031))
DAMAGE_LEVELS = [0.10, 0.20, 0.30]

# Configuración congelada de ANA (calibrada en semillas 1-10, ronda 2)
ANA_CFG = dict(lambda_ana=0.5, gamma=0.25, coa_mode="partial", budget_scale=0.25)


def compute_mean_edge_weight(W_rep, W_prime):
    """Computa el peso medio de las aristas añadidas (|w|).
    
    W_rep: matriz reparada (después de rescale)
    W_prime: matriz dañada original
    
    Devuelve: mean(|w|) de las aristas añadidas
    """
    W_rep_d = W_rep.toarray() if hasattr(W_rep, 'toarray') else np.asarray(W_rep)
    W_prime_d = W_prime.toarray() if hasattr(W_prime, 'toarray') else np.asarray(W_prime)
    
    # Diferencia = aristas añadidas
    diff = W_rep_d - W_prime_d
    added = diff[diff != 0]
    
    if len(added) == 0:
        return 0.0
    
    return float(np.mean(np.abs(added)))


def run_block(task_name, dataset, seed, damage):
    """Ejecuta un bloque: construye reservorio, aplica daño, corre 4 mecanismos."""
    U = dataset['inputs']
    Y = dataset['targets']
    K_in = U.shape[1]
    Y_train_seg = Y[TRAIN_START:TRAIN_END]
    Y_test_seg = Y[TEST_START:TEST_END]
    
    results = []
    
    # Construir reservorio sano
    W, W_in, build_rng = build_reservoir(seed, K_in)
    init_rng = np.random.default_rng(seed)
    x0_init = init_rng.uniform(-0.5, 0.5, N)
    
    # Reservorio sano: ejecutar y calcular NRMSE_pre
    X_full = run_reservoir(W, W_in, U, ALPHA, x0=x0_init)
    X_train_healthy = X_full[TRAIN_START:TRAIN_END]
    X_test_healthy = X_full[TEST_START:TEST_END]
    
    Wout_healthy = ridge_fit(X_train_healthy, Y_train_seg, BETA_RIDGE)
    Y_pred_healthy = X_test_healthy @ Wout_healthy.T
    nrmse_pre = nrmse(Y_test_seg, Y_pred_healthy)
    
    # Aplicar daño
    W_prime, Win_prime, alive, N_prime, E_prime, K_rec = apply_damage(W, W_in, seed, damage_p=damage)
    
    x0_dam = x0_init[alive]
    X_dam_full = run_reservoir(W_prime, Win_prime, U, ALPHA, x0=x0_dam)
    X_dam_train = X_dam_full[TRAIN_START:TRAIN_END]
    X_dam_test = X_dam_full[TEST_START:TEST_END]
    
    X_pre_full = X_full[:TRAIN_END, :][:, alive]
    
    # 1. ANA (frozen config)
    try:
        result_ana = MECHANISMS["ANA"](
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
            W_full=W,
            **ANA_CFG
        )
        
        # Compute mean edge weight for ALE-EQ
        mean_w_ana = compute_mean_edge_weight(result_ana["W_rep"], W_prime)
        
        results.append({
            "tarea": task_name,
            "mecanismo": "ANA",
            "semilla": seed,
            "nivel_danio": damage,
            "N_prima": N_prime,
            "E_prima": E_prime,
            "K_rec": K_rec,
            "NRMSE_pre": nrmse_pre,
            "NRMSE_post": result_ana["NRMSE_post"],
            "tau_rec": result_ana["tau_rec"],
            "t_rep_seg": result_ana["t_rep_seg"],
            "rho_after": result_ana["rho_after"],
            "gamma_ale_usado": 0.0,
        })
    except Exception as e:
        print(f"    ERROR ANA: {e}")
        results.append({
            "tarea": task_name,
            "mecanismo": "ANA",
            "semilla": seed,
            "nivel_danio": damage,
            "N_prima": N_prime,
            "E_prima": E_prime,
            "K_rec": K_rec,
            "NRMSE_pre": nrmse_pre,
            "NRMSE_post": np.nan,
            "tau_rec": 0,
            "t_rep_seg": 0.0,
            "rho_after": 0.0,
            "gamma_ale_usado": 0.0,
        })
        mean_w_ana = 0.0
    
    # 2. ALE standard (gamma_ale=0.5)
    try:
        result_ale_std = MECHANISMS["ALE"](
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
            gamma_ale=0.5
        )
        results.append({
            "tarea": task_name,
            "mecanismo": "ALE-std",
            "semilla": seed,
            "nivel_danio": damage,
            "N_prima": N_prime,
            "E_prima": E_prime,
            "K_rec": K_rec,
            "NRMSE_pre": nrmse_pre,
            "NRMSE_post": result_ale_std["NRMSE_post"],
            "tau_rec": result_ale_std["tau_rec"],
            "t_rep_seg": result_ale_std["t_rep_seg"],
            "rho_after": result_ale_std["rho_after"],
            "gamma_ale_usado": 0.5,
        })
    except Exception as e:
        print(f"    ERROR ALE-std: {e}")
        results.append({
            "tarea": task_name,
            "mecanismo": "ALE-std",
            "semilla": seed,
            "nivel_danio": damage,
            "N_prima": N_prime,
            "E_prima": E_prime,
            "K_rec": K_rec,
            "NRMSE_pre": nrmse_pre,
            "NRMSE_post": np.nan,
            "tau_rec": 0,
            "t_rep_seg": 0.0,
            "rho_after": 0.0,
            "gamma_ale_usado": 0.5,
        })
    
    # 3. ALE-EQ (magnitude-matched)
    # mean|w| for ALE = GAMMA * 0.5 (uniform(-1,1))
    # To match ANA's mean|w|: gamma_ale = 2 * mean_w_ana
    gamma_ale_eq = 2.0 * mean_w_ana if mean_w_ana > 0 else 0.5
    
    try:
        result_ale_eq = MECHANISMS["ALE"](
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
            gamma_ale=gamma_ale_eq
        )
        results.append({
            "tarea": task_name,
            "mecanismo": "ALE-EQ",
            "semilla": seed,
            "nivel_danio": damage,
            "N_prima": N_prime,
            "E_prima": E_prime,
            "K_rec": K_rec,
            "NRMSE_pre": nrmse_pre,
            "NRMSE_post": result_ale_eq["NRMSE_post"],
            "tau_rec": result_ale_eq["tau_rec"],
            "t_rep_seg": result_ale_eq["t_rep_seg"],
            "rho_after": result_ale_eq["rho_after"],
            "gamma_ale_usado": gamma_ale_eq,
        })
    except Exception as e:
        print(f"    ERROR ALE-EQ: {e}")
        results.append({
            "tarea": task_name,
            "mecanismo": "ALE-EQ",
            "semilla": seed,
            "nivel_danio": damage,
            "N_prima": N_prime,
            "E_prima": E_prime,
            "K_rec": K_rec,
            "NRMSE_pre": nrmse_pre,
            "NRMSE_post": np.nan,
            "tau_rec": 0,
            "t_rep_seg": 0.0,
            "rho_after": 0.0,
            "gamma_ale_usado": gamma_ale_eq,
        })
    
    # 4. SR-RS (rescale + re-fit)
    try:
        result_sr_rs = MECHANISMS["SR-RS"](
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
            U_full=U
        )
        results.append({
            "tarea": task_name,
            "mecanismo": "SR-RS",
            "semilla": seed,
            "nivel_danio": damage,
            "N_prima": N_prime,
            "E_prima": E_prime,
            "K_rec": K_rec,
            "NRMSE_pre": nrmse_pre,
            "NRMSE_post": result_sr_rs["NRMSE_post"],
            "tau_rec": result_sr_rs["tau_rec"],
            "t_rep_seg": result_sr_rs["t_rep_seg"],
            "rho_after": result_sr_rs["rho_after"],
            "gamma_ale_usado": 0.0,
        })
    except Exception as e:
        print(f"    ERROR SR-RS: {e}")
        results.append({
            "tarea": task_name,
            "mecanismo": "SR-RS",
            "semilla": seed,
            "nivel_danio": damage,
            "N_prima": N_prime,
            "E_prima": E_prime,
            "K_rec": K_rec,
            "NRMSE_pre": nrmse_pre,
            "NRMSE_post": np.nan,
            "tau_rec": 0,
            "t_rep_seg": 0.0,
            "rho_after": 0.0,
            "gamma_ale_usado": 0.0,
        })
    
    return results


def main():
    t_global = time.perf_counter()
    os.makedirs("resultados/campania2001", exist_ok=True)
    
    print("Cargando datasets...")
    datasets = {t: load_task(t) for t in TASKS}
    
    print("=" * 70)
    print("CAMPAÑA CONFIRMATORIA")
    print("=" * 70)
    print(f"Semillas: {SEEDS[0]}-{SEEDS[-1]} ({len(SEEDS)})")
    print(f"Tareas: {TASKS}")
    print(f"Niveles de daño: {DAMAGE_LEVELS}")
    print(f"Mecanismos: ANA (frozen), ALE-std, ALE-EQ, SR-RS")
    print("=" * 70)
    
    all_results = []
    total_blocks = len(TASKS) * len(SEEDS) * len(DAMAGE_LEVELS)
    n_block = 0
    
    for task_name in TASKS:
        dataset = datasets[task_name]
        for damage in DAMAGE_LEVELS:
            for seed in SEEDS:
                n_block += 1
                t0 = time.perf_counter()
                
                results = run_block(task_name, dataset, seed, damage)
                all_results.extend(results)
                
                dt = time.perf_counter() - t0
                t_elapsed = time.perf_counter() - t_global
                
                # Status line
                n_ok = sum(1 for r in results if not np.isnan(r["NRMSE_post"]))
                print(f"  [{n_block:3d}/{total_blocks}] {task_name:12s} | d={damage:.2f} | "
                      f"seed {seed:4d} | {n_ok}/4 OK | {dt:.1f}s | "
                      f"total {t_elapsed:.0f}s", flush=True)
    
    # Write detailed CSV
    out_csv = "resultados/campania2001/confirmatoria.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        fieldnames = ["tarea", "mecanismo", "semilla", "nivel_danio",
                      "N_prima", "E_prima", "K_rec", "NRMSE_pre", "NRMSE_post",
                      "tau_rec", "t_rep_seg", "rho_after", "gamma_ale_usado"]
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(all_results)
    print(f"[OK] {out_csv}")
    
    # Write summary CSV
    resumen = []
    for task_name in TASKS:
        for damage in DAMAGE_LEVELS:
            for mech in ["ANA", "ALE-std", "ALE-EQ", "SR-RS"]:
                subset = [r for r in all_results 
                          if r["tarea"] == task_name 
                          and r["mecanismo"] == mech 
                          and r["nivel_danio"] == damage
                          and not np.isnan(r["NRMSE_post"])]
                if subset:
                    resumen.append({
                        "tarea": task_name,
                        "mecanismo": mech,
                        "nivel_danio": damage,
                        "n": len(subset),
                        "mean_NRMSE_pre": float(np.mean([r["NRMSE_pre"] for r in subset])),
                        "mean_NRMSE_post": float(np.mean([r["NRMSE_post"] for r in subset])),
                        "std_NRMSE_post": float(np.std([r["NRMSE_post"] for r in subset])),
                        "mean_tau_rec": float(np.mean([r["tau_rec"] for r in subset])),
                        "mean_t_rep_seg": float(np.mean([r["t_rep_seg"] for r in subset])),
                    })
    
    out_resumen = "resultados/campania2001/confirmatoria_resumen.csv"
    with open(out_resumen, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["tarea", "mecanismo", "nivel_danio", "n",
                                          "mean_NRMSE_pre", "mean_NRMSE_post",
                                          "std_NRMSE_post", "mean_tau_rec",
                                          "mean_t_rep_seg"])
        w.writeheader()
        w.writerows(resumen)
    print(f"[OK] {out_resumen}")
    
    t_total = time.perf_counter() - t_global
    print(f"\nCorridas: {len(all_results)} | tiempo: {t_total:.1f}s ({t_total/60:.1f} min)")


if __name__ == "__main__":
    main()

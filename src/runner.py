# -*- coding: utf-8 -*-
"""runner.py — CLI para el experimento factorial ESN + mecanismos de reparación."""

import os
import sys
import csv
import time
import argparse

# Thread caps ANTES de importar numpy
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

import numpy as np
import scipy.sparse as sp

from .datasets import load_task
from .esn_core import build_reservoir, apply_damage, run_reservoir, ridge_fit, ALPHA, BETA_RIDGE, N
from .metrics import nrmse
from .mechanisms import MECHANISMS


# Segmentos (deben coincidir con la generación de datos)
WASHOUT = 2000
TRAIN_START = 2000
TRAIN_END = 7000
TEST_START = 7000
TEST_END = 10000

# Configuración congelada de ANA (calibrada en semillas 1-10, ronda 2:
# correlación parcial vía matriz de precisión + presupuesto reducido)
ANA_CFG = dict(lambda_ana=0.5, gamma=0.25, coa_mode="partial", budget_scale=0.25)


def run_experiment(tasks, mechanisms, seeds, out_dir="resultados",
                   damage_levels=(0.10, 0.20, 0.30)):
    """Ejecuta el experimento factorial y genera CSVs."""
    os.makedirs(out_dir, exist_ok=True)

    total_runs = len(tasks) * len(mechanisms) * len(seeds) * len(damage_levels)
    results = []
    run_count = 0
    t_global_start = time.perf_counter()

    # Modelo de ejemplo para guardar
    example_model = None

    for task_name in tasks:
        dataset = load_task(task_name)
        U = dataset['inputs']
        Y = dataset['targets']
        K_in = U.shape[1]
        L = Y.shape[1]
        Y_train_seg = Y[TRAIN_START:TRAIN_END]
        Y_test_seg = Y[TEST_START:TEST_END]

        for damage in damage_levels:
            for seed in seeds:
                # ── Construir reservorio sano (idéntico para los 6 mecanismos) ──
                W, W_in, build_rng = build_reservoir(seed, K_in)

                # Estado inicial seeded con el run seed
                init_rng = np.random.default_rng(seed)
                x0_init = init_rng.uniform(-0.5, 0.5, N)

                # ── Reservorio sano: ejecutar washout + train + test ──
                X_full = run_reservoir(W, W_in, U, ALPHA, x0=x0_init)
                X_train_healthy = X_full[TRAIN_START:TRAIN_END]
                X_test_healthy = X_full[TEST_START:TEST_END]

                # NRMSE pre (sano)
                Wout_healthy = ridge_fit(X_train_healthy, Y_train_seg, BETA_RIDGE)
                Y_pred_healthy = X_test_healthy @ Wout_healthy.T
                nrmse_pre = nrmse(Y_test_seg, Y_pred_healthy)

                # ── Daño (mismo para los 6 mecanismos; nivel dado) ──
                W_prime, Win_prime, alive, N_prime, E_prime, K_rec = \
                    apply_damage(W, W_in, seed, damage_p=damage)

                # ── Ejecutar reservorio DAÑADO para obtener estados base ──
                x0_dam = x0_init[alive]
                X_dam_full = run_reservoir(W_prime, Win_prime, U, ALPHA, x0=x0_dam)
                X_dam_train = X_dam_full[TRAIN_START:TRAIN_END]
                X_dam_test = X_dam_full[TEST_START:TEST_END]

                # Estados pre-daño de neuronas supervivientes (para ANA/RAFT)
                X_pre_train = X_train_healthy[:, alive]
                X_pre_full = X_full[:TRAIN_END, :][:, alive]

                for mech in mechanisms:
                    run_count += 1
                    t_run = time.perf_counter()

                    extra = ANA_CFG if mech == "ANA" else {}
                    result = MECHANISMS[mech](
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
                        Y_full=Y,
                        W_full=W,
                        X_pre_train=X_pre_train,
                        X_pre_full=X_pre_full,
                        Wout_healthy=Wout_healthy,
                        **extra,
                    )

                    elapsed_run = time.perf_counter() - t_run

                    row = {
                        "tarea": task_name,
                        "mecanismo": mech,
                        "semilla": seed,
                        "nivel_danio": f"{damage:.2f}",
                        "N_prima": N_prime,
                        "E_prima": E_prime,
                        "K_rec": K_rec,
                        "NRMSE_pre": f"{nrmse_pre:.6f}",
                        "NRMSE_post": f"{result['NRMSE_post']:.6f}",
                        "tau_rec": result["tau_rec"],
                        "t_rep_seg": f"{result['t_rep_seg']:.4f}",
                        "rho_after": f"{result['rho_after']:.6f}",
                        "neuronas_aisladas": result["neuronas_aisladas"],
                        "memoria_neuronas": result["memoria_neuronas"],
                    }
                    results.append(row)

                    # Guardar modelo de ejemplo (seed 1001, narma10, ANA, daño 20 %)
                    if (task_name == "narma10" and mech == "ANA"
                            and seed == 1001 and abs(damage - 0.20) < 1e-9):
                        example_model = {
                            "W_repaired": result["W_rep"].toarray()
                                if sp.issparse(result["W_rep"])
                                else result["W_rep"],
                            "Wout": result["Wout"],
                            "K_rec": K_rec,
                            "mask_alive": alive,
                        }

                    elapsed_total = time.perf_counter() - t_global_start
                    print(f"  [{run_count:4d}/{total_runs}] "
                          f"{task_name:12s} | d={damage:.2f} | {mech:4s} | "
                          f"seed {seed} | "
                          f"NRMSE_post={result['NRMSE_post']:.4f} | "
                          f"tau={result['tau_rec']:2d} | "
                          f"t_rep={result['t_rep_seg']:.3f}s | "
                          f"run {elapsed_run:.1f}s | "
                          f"total {elapsed_total:.0f}s", flush=True)

                # Liberar estados para ahorrar memoria
                del X_full, X_dam_full, X_train_healthy, X_test_healthy
                del X_dam_train, X_dam_test, X_pre_train, X_pre_full

    # ── Escribir resultados ──────────────────────────────────────
    csv_path = os.path.join(out_dir, "resultados_experimento.csv")
    fieldnames = ["tarea", "mecanismo", "semilla", "nivel_danio", "N_prima",
                  "E_prima", "K_rec", "NRMSE_pre", "NRMSE_post", "tau_rec",
                  "t_rep_seg", "rho_after", "neuronas_aisladas",
                  "memoria_neuronas"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
    print(f"\n[OK] {csv_path} ({len(results)} filas)")

    # ── Resumen agregado (por tarea × mecanismo × nivel de daño) ──
    summary_rows = []
    for task_name in tasks:
        for mech in mechanisms:
            for damage in damage_levels:
                subset = [r for r in results
                          if r["tarea"] == task_name and r["mecanismo"] == mech
                          and abs(float(r["nivel_danio"]) - damage) < 1e-9]
                if not subset:
                    continue
                nrmse_posts = [float(r["NRMSE_post"]) for r in subset]
                taus = [int(r["tau_rec"]) for r in subset]
                treps = [float(r["t_rep_seg"]) for r in subset]
                summary_rows.append({
                    "tarea": task_name,
                    "mecanismo": mech,
                    "nivel_danio": f"{damage:.2f}",
                    "mean_NRMSE_post": f"{np.mean(nrmse_posts):.6f}",
                    "median_NRMSE_post": f"{np.median(nrmse_posts):.6f}",
                    "mean_tau_rec": f"{np.mean(taus):.2f}",
                    "mean_t_rep_seg": f"{np.mean(treps):.4f}",
                })

    summary_path = os.path.join(out_dir, "resumen_por_mecanismo.csv")
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "tarea", "mecanismo", "nivel_danio", "mean_NRMSE_post",
            "median_NRMSE_post", "mean_tau_rec", "mean_t_rep_seg"])
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f"[OK] {summary_path} ({len(summary_rows)} filas)")

    # ── Modelo de ejemplo ────────────────────────────────────────
    if example_model is not None:
        model_path = os.path.join(out_dir, "modelo_esn.npz")
        np.savez_compressed(model_path,
                            W_repaired=example_model["W_repaired"],
                            Wout=example_model["Wout"],
                            K_rec=example_model["K_rec"],
                            mask_alive=example_model["mask_alive"])
        print(f"[OK] {model_path}")

    # ── Resumen en consola ───────────────────────────────────────
    t_total = time.perf_counter() - t_global_start
    print(f"\n{'='*70}")
    print(f"TOTAL: {total_runs} corridas en {t_total:.1f}s "
          f"({t_total/60:.1f} min)")
    print(f"{'='*70}")

    print(f"\n{'Tarea':<14s} {'Mech':<6s} {'Danio':<6s} "
          f"{'mean NRMSE_post':>16s} {'mean τ_rec':>10s} {'mean t_rep':>10s}")
    print("-" * 70)
    for sr in summary_rows:
        print(f"{sr['tarea']:<14s} {sr['mecanismo']:<6s} {sr['nivel_danio']:<6s} "
              f"{sr['mean_NRMSE_post']:>16s} "
              f"{sr['mean_tau_rec']:>10s} "
              f"{sr['mean_t_rep_seg']:>10s}")


def main():
    parser = argparse.ArgumentParser(
        description="Experimento factorial ESN + mecanismos de reparación")
    parser.add_argument("--tasks", type=str,
                        default="narma10,mackeyglass,lorenz",
                        help="Tareas separadas por comas")
    parser.add_argument("--mechanisms", type=str,
                        default="SR,RAFT,ENS,CAO,ALE,ANA",
                        help="Mecanismos separados por comas")
    parser.add_argument("--seeds", type=int, default=5,
                        help="Número de réplicas (semillas: 1001..1000+N)")
    parser.add_argument("--damage-levels", type=str, default="0.10,0.20,0.30",
                        help="Niveles de daño separados por comas")
    parser.add_argument("--out", type=str, default="resultados",
                        help="Directorio de salida")

    args = parser.parse_args()

    tasks = [t.strip() for t in args.tasks.split(",")]
    mechanisms = [m.strip() for m in args.mechanisms.split(",")]
    seeds = list(range(1001, 1001 + args.seeds))
    damage_levels = [float(d.strip()) for d in args.damage_levels.split(",")]

    print(f"Tareas: {tasks}")
    print(f"Mecanismos: {mechanisms}")
    print(f"Semillas: {seeds}")
    print(f"Niveles de daño: {damage_levels}")
    print(f"Config ANA (congelada): {ANA_CFG}")
    print(f"Total corridas: {len(tasks) * len(mechanisms) * len(seeds) * len(damage_levels)}")
    print("-" * 70)

    run_experiment(tasks, mechanisms, seeds, args.out, damage_levels)


if __name__ == "__main__":
    main()

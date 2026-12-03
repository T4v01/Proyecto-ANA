# -*- coding: utf-8 -*-
"""experimento_ronda2.py — Ronda 2: correlación parcial, pares mediados, presupuesto.

Hipótesis (tras el rechazo de la del impulso común):
  H-A ANA-prec : la correlación cruda aún contiene estructura compartida difusa
                 → correlación parcial vía matriz de precisión regularizada
  H-B ANA-med  : reconectar pares mediados por una neurona muerta
                 (restaurar caminos interrumpidos — el análogo más fiel a la anastomosis)
  H-C ANA-s25/s50: presupuesto de aristas reducido (K_rec*0.25 / K_rec*0.5)

Se reutilizan SR y ALE ya medidos en las mismas semillas (1-10).
"""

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
from src.metrics import nrmse
from src.mechanisms import MECHANISMS

# Segmentos
TRAIN_START = 2000
TRAIN_END = 7000
TEST_START = 7000
TEST_END = 10000

TASKS = ["narma10", "mackeyglass", "lorenz"]
CALIBRATION_SEEDS = list(range(1, 11))
LAMBDA_ANA = 0.5
GAMMA = 0.25

# (nombre, kwargs extra para mechanism_ana)
VARIANTS = [
    ("ANA-prec", dict(coa_mode="partial")),
    ("ANA-med",  dict(candidate_mode="mediated")),
    ("ANA-s50",  dict(budget_scale=0.5)),
    ("ANA-s25",  dict(budget_scale=0.25)),
]


def run_single(task_name, dataset, seed, extra_kwargs):
    """Ejecuta una corrida ANA con los kwargs extra dados."""
    extra = dict(extra_kwargs)
    U = dataset['inputs']
    Y = dataset['targets']
    K_in = U.shape[1]
    Y_train_seg = Y[TRAIN_START:TRAIN_END]
    Y_test_seg = Y[TEST_START:TEST_END]

    W, W_in, _ = build_reservoir(seed, K_in)
    init_rng = np.random.default_rng(seed)
    x0_init = init_rng.uniform(-0.5, 0.5, N)

    X_full = run_reservoir(W, W_in, U, ALPHA, x0=x0_init)
    X_train_healthy = X_full[TRAIN_START:TRAIN_END]
    X_test_healthy = X_full[TEST_START:TEST_END]

    Wout_healthy = ridge_fit(X_train_healthy, Y_train_seg, BETA_RIDGE)
    Y_pred_healthy = X_test_healthy @ Wout_healthy.T
    nrmse_pre = nrmse(Y_test_seg, Y_pred_healthy)

    W_prime, Win_prime, alive, N_prime, E_prime, K_rec = apply_damage(W, W_in, seed)

    x0_dam = x0_init[alive]
    X_dam_full = run_reservoir(W_prime, Win_prime, U, ALPHA, x0=x0_dam)
    X_dam_train = X_dam_full[TRAIN_START:TRAIN_END]
    X_dam_test = X_dam_full[TEST_START:TEST_END]

    X_pre_full = X_full[:TRAIN_END, :][:, alive]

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
            W_full=W,
            lambda_ana=extra.pop("lambda_ana", LAMBDA_ANA),
            gamma=extra.pop("gamma", GAMMA),
            **extra,
        )
        return {
            "NRMSE_post": result["NRMSE_post"],
            "tau_rec": result["tau_rec"],
            "t_rep_seg": result["t_rep_seg"],
            "k_rec_used": result.get("k_rec_used", K_rec),
            "n_cand_mediados": result.get("n_cand_mediados", -1),
            "n_relleno": result.get("n_relleno", -1),
            "failed": False,
        }
    except Exception as e:
        print(f"    ERROR: {task_name}, seed {seed}, kwargs={extra_kwargs}: {e}")
        return {
            "NRMSE_post": np.nan, "tau_rec": 0, "t_rep_seg": 0.0,
            "k_rec_used": -1, "n_cand_mediados": -1, "n_relleno": -1,
            "failed": True,
        }


def load_baselines():
    """Carga SR (calibración) y ALE + ANA-standard (variantes residuales)."""
    rows = []
    sr_path = "resultados/calibracion_baseline_sr.csv"
    if os.path.exists(sr_path):
        with open(sr_path, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                rows.append({"variante": "SR", "tarea": r["tarea"],
                             "semilla": int(r["semilla"]),
                             "NRMSE_post": float(r["NRMSE_post"]),
                             "tau_rec": int(r["tau_rec"]),
                             "t_rep_seg": float(r["t_rep_seg"])})
    vr_path = "resultados/variantes_residuales.csv"
    if os.path.exists(vr_path):
        with open(vr_path, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["variante"] in ("ALE", "ANA-standard"):
                    rows.append({"variante": r["variante"], "tarea": r["tarea"],
                                 "semilla": int(r["semilla"]),
                                 "NRMSE_post": float(r["NRMSE_post"]),
                                 "tau_rec": int(r["tau_rec"]),
                                 "t_rep_seg": float(r["t_rep_seg"])})
    return rows


def main():
    t_global = time.perf_counter()
    os.makedirs("resultados", exist_ok=True)
    os.makedirs("resultados/graficas", exist_ok=True)

    print("Cargando datasets...")
    datasets = {t: load_task(t) for t in TASKS}

    print("=" * 70)
    print("EXPERIMENTO RONDA 2: parcial | mediados | presupuesto")
    print("=" * 70)
    print(f"λ = {LAMBDA_ANA}, γ = {GAMMA} | seeds {CALIBRATION_SEEDS[0]}-"
          f"{CALIBRATION_SEEDS[-1]} (calibración)")
    print(f"Variantes: {[v[0] for v in VARIANTS]}")

    nuevas = []
    total = len(VARIANTS) * len(TASKS) * len(CALIBRATION_SEEDS)
    n = 0
    for name, extra in VARIANTS:
        print(f"\n{'=' * 70}\nVARIANTE: {name}  {extra}\n{'=' * 70}")
        for task in TASKS:
            ds = datasets[task]
            for seed in CALIBRATION_SEEDS:
                n += 1
                t0 = time.perf_counter()
                res = run_single(task, ds, seed, extra)
                dt = time.perf_counter() - t0
                nuevas.append({"variante": name, "tarea": task, "semilla": seed,
                               "NRMSE_post": res["NRMSE_post"],
                               "tau_rec": res["tau_rec"],
                               "t_rep_seg": res["t_rep_seg"],
                               "k_rec_used": res["k_rec_used"],
                               "n_cand_mediados": res["n_cand_mediados"],
                               "n_relleno": res["n_relleno"],
                               "failed": res["failed"]})
                status = "FAIL" if res["failed"] else "OK"
                print(f"  [{n:3d}/{total}] {task:12s} | seed {seed:2d} | "
                      f"NRMSE={res['NRMSE_post']:.4f} | τ={res['tau_rec']:2d} | "
                      f"K_used={res['k_rec_used']:4d} | med={res['n_cand_mediados']:5d} | "
                      f"fill={res['n_relleno']:4d} | {status} | {dt:.1f}s | "
                      f"total {time.perf_counter() - t_global:.0f}s", flush=True)

    # ═══ Baselines reutilizados ═══
    base = load_baselines()
    print(f"\nBaselines reutilizados: {len(base)} corridas "
          f"(SR/ALE/ANA-standard, semillas 1-10)")

    todos = base + [{k: r[k] for k in ("variante", "tarea", "semilla",
                                       "NRMSE_post", "tau_rec", "t_rep_seg")}
                    for r in nuevas]

    # ═══ CSVs ═══
    with open("resultados/ronda2_resultados.csv", "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["variante", "tarea", "semilla",
                                          "NRMSE_post", "tau_rec", "t_rep_seg",
                                          "k_rec_used", "n_cand_mediados",
                                          "n_relleno", "failed"])
        w.writeheader()
        w.writerows(nuevas)
    print("[OK] resultados/ronda2_resultados.csv")

    VARIANTES_ALL = ["SR", "ALE", "ANA-standard", "ANA-prec",
                     "ANA-med", "ANA-s50", "ANA-s25"]
    resumen = []
    for v in VARIANTES_ALL:
        for task in TASKS:
            sub = [r for r in todos if r["variante"] == v and r["tarea"] == task]
            vals = [r["NRMSE_post"] for r in sub
                    if not np.isnan(r["NRMSE_post"])]
            if not vals:
                continue
            resumen.append({"variante": v, "tarea": task,
                            "mean_NRMSE_post": float(np.mean(vals)),
                            "median_NRMSE_post": float(np.median(vals)),
                            "mean_tau_rec": float(np.mean([r["tau_rec"] for r in sub]))})
    with open("resultados/ronda2_resumen.csv", "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["variante", "tarea", "mean_NRMSE_post",
                                          "median_NRMSE_post", "mean_tau_rec"])
        w.writeheader()
        w.writerows(resumen)
    print("[OK] resultados/ronda2_resumen.csv")

    # ═══ Comparación y veredicto ═══
    print(f"\n{'=' * 70}\nCOMPARACIÓN POR TAREA (mean NRMSE_post)\n{'=' * 70}")
    comp = {(r["variante"], r["tarea"]): r["mean_NRMSE_post"] for r in resumen}
    for task in TASKS:
        print(f"\n{task.upper()}")
        print("-" * 60)
        for v in VARIANTES_ALL:
            val = comp.get((v, task), np.nan)
            print(f"  {v:14s}: {'N/A' if np.isnan(val) else f'{val:.6f}'}")
        valid = {v: comp[(v, task)] for v in VARIANTES_ALL
                 if (v, task) in comp}
        if valid:
            print(f"  → GANADOR: {min(valid, key=valid.get)}")

    print(f"\n{'=' * 70}\nVEREDICTO vs ALE y SR\n{'=' * 70}")
    for task in TASKS:
        ale = comp.get(("ALE", task), np.nan)
        sr = comp.get(("SR", task), np.nan)
        print(f"\n{task.upper()}:")
        for v in VARIANTES_ALL[3:]:
            val = comp.get((v, task), np.nan)
            if np.isnan(val):
                continue
            beats_ale = (not np.isnan(ale)) and val < ale
            beats_sr = (not np.isnan(sr)) and val < sr
            print(f"  {v:10s} {val:.4f} | vs ALE: "
                  f"{'✓ SUPERA' if beats_ale else '✗ no supera'} | vs SR: "
                  f"{'✓' if beats_sr else '✗'}")

    # Diagnóstico de mediados
    med_rows = [r for r in nuevas if r["variante"] == "ANA-med"
                and not r["failed"]]
    if med_rows:
        print(f"\nDiagnóstico ANA-med: pares mediados candidatos por corrida "
              f"(min={min(r['n_cand_mediados'] for r in med_rows)}, "
              f"mediana={int(np.median([r['n_cand_mediados'] for r in med_rows]))}), "
              f"relleno usado en "
              f"{sum(1 for r in med_rows if r['n_relleno'] > 0)}/{len(med_rows)} corridas")

    # ═══ Gráfica ═══
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    colors = ['coral', 'lightgray', 'steelblue', 'mediumseagreen',
              'mediumpurple', 'goldenrod', 'olive']
    for idx, task in enumerate(TASKS):
        ax = axes[idx]
        means = [comp.get((v, task), np.nan) for v in VARIANTES_ALL]
        x = np.arange(len(VARIANTES_ALL))
        bars = ax.bar(x, means, color=colors, edgecolor='black', linewidth=1.0)
        for bar, m in zip(bars, means):
            if not np.isnan(m):
                ax.text(bar.get_x() + bar.get_width() / 2., bar.get_height(),
                        f'{m:.3f}', ha='center', va='bottom', fontsize=8,
                        fontweight='bold')
        vm = [(i, m) for i, m in enumerate(means) if not np.isnan(m)]
        if vm:
            wi = min(vm, key=lambda t: t[1])[0]
            bars[wi].set_edgecolor('red')
            bars[wi].set_linewidth(3)
        ax.set_xticks(x)
        ax.set_xticklabels(VARIANTES_ALL, rotation=45, ha='right', fontsize=8)
        ax.set_ylabel('mean NRMSE_post')
        ax.set_title(task.upper(), fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig('resultados/graficas/ronda2_comparacion.png', dpi=200)
    plt.close()
    print("[OK] resultados/graficas/ronda2_comparacion.png")

    t_total = time.perf_counter() - t_global
    print(f"\nCorridas nuevas: {len(nuevas)} | reutilizadas: {len(base)} | "
          f"tiempo: {t_total:.1f}s ({t_total / 60:.1f} min)")


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
import os, csv, time, numpy as np
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "4")
from datasets import load_task
from esn_core import build_reservoir, apply_damage, run_reservoir, ridge_fit, ALPHA, BETA_RIDGE, N
from metrics import nrmse, compute_tau_rls
import scipy.sparse as sp

TRAIN_START, TRAIN_END, TEST_START, TEST_END = 2000, 7000, 7000, 10000
TASKS = ["narma10", "mackeyglass", "lorenz"]
SEEDS = list(range(2001, 2031))
DAMAGE_LEVELS = [0.10, 0.20, 0.30]

def run_sr_block(task_name, seed, damage):
    dataset = load_task(task_name)
    U, Y = dataset["inputs"], dataset["targets"]
    K_in = U.shape[1]
    Y_train_seg, Y_test_seg = Y[TRAIN_START:TRAIN_END], Y[TEST_START:TEST_END]
    W, W_in, _ = build_reservoir(seed, K_in)
    init_rng = np.random.default_rng(seed)
    x0_init = init_rng.uniform(-0.5, 0.5, N)
    X_full = run_reservoir(W, W_in, U, ALPHA, x0=x0_init)
    Wout_healthy = ridge_fit(X_full[TRAIN_START:TRAIN_END], Y_train_seg, BETA_RIDGE)
    nrmse_pre = nrmse(Y_test_seg, X_full[TEST_START:TEST_END] @ Wout_healthy.T)
    W_prime, Win_prime, alive, N_prime, E_prime, K_rec = apply_damage(W, W_in, seed, damage_p=damage)
    X_dam_full = run_reservoir(W_prime, Win_prime, U, ALPHA, x0=x0_init[alive])
    X_dam_train, X_dam_test = X_dam_full[TRAIN_START:TRAIN_END], X_dam_full[TEST_START:TEST_END]
    t0 = time.perf_counter()
    Wout = ridge_fit(X_dam_train, Y_train_seg, BETA_RIDGE)
    nrmse_post = nrmse(Y_test_seg, X_dam_test @ Wout.T)
    tau_rec = compute_tau_rls(X_dam_test, Y_test_seg, Wout, nrmse_pre)
    t_rep = time.perf_counter() - t0
    rho_after = np.max(np.abs(np.linalg.eigvals(W_prime.toarray() if sp.issparse(W_prime) else W_prime)))
    return {"tarea": task_name, "mecanismo": "SR", "semilla": seed, "nivel_danio": damage,
            "N_prima": N_prime, "E_prima": E_prime, "K_rec": K_rec, "NRMSE_pre": nrmse_pre,
            "NRMSE_post": nrmse_post, "tau_rec": tau_rec, "t_rep_seg": t_rep, "rho_after": rho_after}

def main():
    print("=" * 70 + "\nFASE 0 - TASK A: Plain SR on confirmatory seeds\n" + "=" * 70)
    os.makedirs("resultados/fase0", exist_ok=True)
    results, total = [], len(TASKS) * len(SEEDS) * len(DAMAGE_LEVELS)
    t_start, count = time.perf_counter(), 0
    for task in TASKS:
        for damage in DAMAGE_LEVELS:
            for seed in SEEDS:
                count += 1
                if count % 10 == 0:
                    print(f"  [{count}/{total}] {task}/d={damage:.2f}/seed={seed}")
                results.append(run_sr_block(task, seed, damage))
    with open("resultados/fase0/sr_confirmatorio.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["tarea", "mecanismo", "semilla", "nivel_danio", 
                          "N_prima", "E_prima", "K_rec", "NRMSE_pre", "NRMSE_post", 
                          "tau_rec", "t_rep_seg", "rho_after"])
        w.writeheader()
        for r in results:
            w.writerow({k: (f"{v:.6f}" if isinstance(v, float) and k != "nivel_danio" else v) for k, v in r.items()})
    print(f"\n[OK] resultados/fase0/sr_confirmatorio.csv ({len(results)} rows, {time.perf_counter()-t_start:.1f}s)")

if __name__ == "__main__":
    main()

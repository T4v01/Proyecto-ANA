import numpy as np
import os
import csv
import scipy.sparse as sp
from datasets import load_task
from esn_core import build_reservoir, apply_damage, ridge_fit, ALPHA, BETA_RIDGE, N
from metrics import nrmse

os.makedirs('resultados/fase1pre2', exist_ok=True)

TRAIN_START, TRAIN_END, TEST_START, TEST_END = 2000, 7000, 7000, 10000
TASKS = ["narma10", "mackeyglass", "lorenz"]
SEEDS = list(range(3001, 3011))
DAMAGE = 0.20

def run_reservoir_identity(W_dense, W_in, U, alpha, x0=None):
    T_len = U.shape[0]
    N_size = W_in.shape[0]
    X = np.empty((T_len, N_size), dtype=np.float64)
    x = np.zeros(N_size, dtype=np.float64) if x0 is None else x0.copy()
    Win_U = W_in @ U.T
    is_sparse = sp.issparse(W_dense)
    for t in range(T_len):
        if is_sparse:
            pre = W_dense.dot(x) + Win_U[:, t]
        else:
            pre = W_dense @ x + Win_U[:, t]
        x = (1.0 - alpha) * x + alpha * pre
        X[t] = x
    return X

print("Running Task 3: Linearity re-check at input_scale=1.2...")

results = []
conditions = [
    ("tanh", "healthy", False, False),
    ("tanh", "damaged", False, True),
    ("identity", "healthy", True, False),
    ("identity", "damaged", True, True),
]

for task_name in TASKS:
    dataset = load_task(task_name)
    U_base, Y = dataset["inputs"], dataset["targets"]
    K_in = U_base.shape[1]
    Y_train_seg = Y[TRAIN_START:TRAIN_END]
    Y_test_seg = Y[TEST_START:TEST_END]
    
    for seed in SEEDS:
        W, W_in_base, _ = build_reservoir(seed, K_in)
        W_in_scaled = W_in_base * 1.2
        
        init_rng = np.random.default_rng(seed)
        x0_init = init_rng.uniform(-0.5, 0.5, N)
        
        for activation, state, use_id, apply_dmg in conditions:
            if apply_dmg:
                W_prime, W_in_prime, alive, N_prime, _, _ = apply_damage(W, W_in_scaled, seed, damage_p=DAMAGE)
                W_dense = W_prime.toarray()
                W_in_use = W_in_prime
                x0_use = x0_init[alive]
            else:
                W_dense = W.toarray()
                W_in_use = W_in_scaled
                x0_use = x0_init
                
            if use_id:
                X_full = run_reservoir_identity(W_dense, W_in_use, U_base, ALPHA, x0=x0_use)
            else:
                from esn_core import run_reservoir
                X_full = run_reservoir(W_dense, W_in_use, U_base, ALPHA, x0=x0_use)
                
            Wout = ridge_fit(X_full[TRAIN_START:TRAIN_END], Y_train_seg, BETA_RIDGE)
            nrmse_val = nrmse(Y_test_seg, X_full[TEST_START:TEST_END] @ Wout.T)
            
            results.append({
                "task": task_name,
                "seed": seed,
                "input_scale": 1.2,
                "activation": activation,
                "state": state,
                "NRMSE": nrmse_val
            })
            
    print(f"Completed linearity test for task: {task_name}")

csv_path = 'resultados/fase1pre2/linealidad12.csv'
with open(csv_path, 'w', newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=["task", "seed", "input_scale", "activation", "state", "NRMSE"])
    writer.writeheader()
    for r in results:
        writer.writerow({
            "task": r["task"],
            "seed": r["seed"],
            "input_scale": f"{r['input_scale']:.1f}",
            "activation": r["activation"],
            "state": r["state"],
            "NRMSE": f"{r['NRMSE']:.6f}"
        })

print(f"Saved {csv_path}")

print("\n" + "="*70)
print("LINEALITY 1.2 SUMMARY (mean NRMSE):")
print("="*70)
mean_results = {}
for task in TASKS:
    mean_results[task] = {}
    for activation, state, _, _ in conditions:
        vals = [r["NRMSE"] for r in results if r["task"] == task and r["activation"] == activation and r["state"] == state]
        mean_results[task][(activation, state)] = np.mean(vals)

print(f"{'Task':12s} | {'tanh_healthy':>12s} | {'tanh_damaged':>12s} | {'id_healthy':>12s} | {'id_damaged':>12s}")
print("-" * 70)
for task in TASKS:
    th = mean_results[task][("tanh", "healthy")]
    td = mean_results[task][("tanh", "damaged")]
    ih = mean_results[task][("identity", "healthy")]
    id_ = mean_results[task][("identity", "damaged")]
    print(f"{task:12s} | {th:12.4f} | {td:12.4f} | {ih:12.4f} | {id_:12.4f}")

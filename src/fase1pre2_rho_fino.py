import numpy as np
import os
import csv
from datasets import load_task
from esn_core import build_reservoir, run_reservoir, ridge_fit, rescale_spectral, ALPHA, BETA_RIDGE, N
from metrics import nrmse

os.makedirs('resultados/fase1pre2', exist_ok=True)

TRAIN_START, TRAIN_END, TEST_START, TEST_END = 2000, 7000, 7000, 10000
TASKS = ["narma10", "mackeyglass", "lorenz"]
SEEDS = list(range(3001, 3011))
RHO_VALUES = [0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00, 1.05, 1.10]

print("Running Task 2: Refined ρ sweep WITH input_scale=1.2 and echo-state check...")

results = []

for task_name in TASKS:
    dataset = load_task(task_name)
    U, Y = dataset["inputs"], dataset["targets"]
    K_in = U.shape[1]
    Y_train_seg = Y[TRAIN_START:TRAIN_END]
    Y_test_seg = Y[TEST_START:TEST_END]
    
    for seed in SEEDS:
        W_sp, W_in_base, _ = build_reservoir(seed, K_in)
        W_in = W_in_base * 1.2
        
        init_rng = np.random.default_rng(seed)
        x0_init = init_rng.uniform(-0.5, 0.5, N)
        x0_2 = init_rng.uniform(-0.5, 0.5, N)
        
        for rho in RHO_VALUES:
            W_rescaled, _ = rescale_spectral(W_sp, rho)
            W_dense = W_rescaled.toarray()
            
            X_full = run_reservoir(W_dense, W_in, U, ALPHA, x0=x0_init)
            Wout = ridge_fit(X_full[TRAIN_START:TRAIN_END], Y_train_seg, BETA_RIDGE)
            nrmse_val = nrmse(Y_test_seg, X_full[TEST_START:TEST_END] @ Wout.T)
            
            X_run1 = run_reservoir(W_dense, W_in, U, ALPHA, x0=x0_init)
            X_run2 = run_reservoir(W_dense, W_in, U, ALPHA, x0=x0_2)
            dist_final = np.linalg.norm(X_run1[-1] - X_run2[-1])
            
            results.append({
                "task": task_name,
                "seed": seed,
                "rho_target": rho,
                "input_scale": 1.2,
                "NRMSE": nrmse_val,
                "echo_dist_final": dist_final
            })
            
    print(f"Completed task: {task_name}")

csv_path = 'resultados/fase1pre2/rho_fino.csv'
with open(csv_path, 'w', newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=["task", "seed", "rho_target", "input_scale", "NRMSE", "echo_dist_final"])
    writer.writeheader()
    for r in results:
        writer.writerow({
            "task": r["task"],
            "seed": r["seed"],
            "rho_target": f"{r['rho_target']:.2f}",
            "input_scale": f"{r['input_scale']:.1f}",
            "NRMSE": f"{r['NRMSE']:.6f}",
            "echo_dist_final": f"{r['echo_dist_final']:e}"
        })

print(f"Saved {csv_path}")

print("\n" + "="*70)
print("RHO FINO SUMMARY (input_scale=1.2, mean NRMSE):")
print("="*70)

mean_results = {}
for task in TASKS:
    mean_results[task] = {}
    for rho in RHO_VALUES:
        vals = [r["NRMSE"] for r in results if r["task"] == task and r["rho_target"] == rho]
        mean_results[task][rho] = np.mean(vals)

header = f"{'Task':12s}"
for rho in RHO_VALUES:
    header += f" | ρ={rho:.2f}"
print(header)
print("-" * len(header))

for task in TASKS:
    row = f"{task:12s}"
    for rho in RHO_VALUES:
        row += f" | {mean_results[task][rho]:.4f}"
    print(row)

print("\nOptimal ρ* per task:")
for task in TASKS:
    best_rho = min(RHO_VALUES, key=lambda r: mean_results[task][r])
    print(f"  {task}: ρ* = {best_rho:.2f} (NRMSE = {mean_results[task][best_rho]:.4f})")

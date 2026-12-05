import numpy as np
import os
import csv
from datasets import load_task
from esn_core import build_reservoir, apply_damage, run_reservoir, ridge_fit, ALPHA, BETA_RIDGE, N
from metrics import nrmse

os.makedirs('resultados/fase1pre2', exist_ok=True)

TRAIN_START, TRAIN_END, TEST_START, TEST_END = 2000, 7000, 7000, 10000
TASKS = ["narma10", "mackeyglass", "lorenz"]
SEED = 2001
DAMAGE = 0.20
K_VALUES = [1, 2, 3, 5, 10, 20, 50, 100, N] # N will be replaced by N_prime for damaged

def participation_ratio(states_zscored):
    """Participation ratio computed on STANDARDIZED states (each column z-scored with train stats).
    PR = (tr(Cov))² / tr(Cov²) where Cov is covariance matrix of z-scored states (or equivalently via SVD of standardized states).
    """
    # states_zscored: (T_train, N')
    # Covariance matrix: C = (1 / (T_train - 1)) * X.T @ X
    T_train = states_zscored.shape[0]
    C = (states_zscored.T @ states_zscored) / (T_train - 1)
    tr_C = np.trace(C)
    tr_C2 = np.trace(C @ C)
    if tr_C2 < 1e-30:
        return 0.0
    return (tr_C ** 2) / tr_C2

print("Running Task 4: PC-truncation readout test + standardized participation...")

truncado_rows = []
pr_rows = []

for task_name in TASKS:
    dataset = load_task(task_name)
    U, Y = dataset["inputs"], dataset["targets"]
    K_in = U.shape[1]
    Y_train_seg = Y[TRAIN_START:TRAIN_END]
    Y_test_seg = Y[TEST_START:TEST_END]
    
    W, W_in, _ = build_reservoir(SEED, K_in)
    init_rng = np.random.default_rng(SEED)
    x0_init = init_rng.uniform(-0.5, 0.5, N)
    
    states_dict = {}
    
    # Healthy state
    X_full_h = run_reservoir(W.toarray(), W_in, U, ALPHA, x0=x0_init)
    states_dict["healthy"] = (X_full_h, N)
    
    # Damaged state
    W_prime, W_in_prime, alive, N_prime, _, _ = apply_damage(W, W_in, SEED, damage_p=DAMAGE)
    X_full_d = run_reservoir(W_prime.toarray(), W_in_prime, U, ALPHA, x0=x0_init[alive])
    states_dict["damaged"] = (X_full_d, N_prime)
    
    for state_name, (X_full, N_curr) in states_dict.items():
        X_train = X_full[TRAIN_START:TRAIN_END]
        X_test = X_full[TEST_START:TEST_END]
        
        # Standardization (z-score on train)
        mean_train = np.mean(X_train, axis=0)
        std_train = np.std(X_train, axis=0)
        std_train[std_train < 1e-12] = 1.0 # avoid division by zero
        
        X_train_z = (X_train - mean_train) / std_train
        X_test_z = (X_test - mean_train) / std_train
        
        # PCA via SVD on X_train_z
        # X_train_z = U_pca @ S_pca @ Vt_pca
        # Principal components (scores): T_scores = X_train_z @ Vt_pca.T = U_pca @ S_pca
        # Let's use numpy.linalg.svd on X_train_z
        U_pca, s_pca, Vt_pca = np.linalg.svd(X_train_z, full_matrices=False)
        
        # Standardized participation ratio
        pr_std = participation_ratio(X_train_z)
        
        # Raw covariance PR for comparison
        mean_raw = np.mean(X_train, axis=0)
        X_train_centered = X_train - mean_raw
        C_raw = (X_train_centered.T @ X_train_centered) / (X_train.shape[0] - 1)
        tr_C_raw = np.trace(C_raw)
        tr_C2_raw = np.trace(C_raw @ C_raw)
        pr_raw = (tr_C_raw ** 2) / tr_C2_raw if tr_C2_raw > 1e-30 else 0.0
        
        pr_rows.append({
            "task": task_name,
            "state": state_name,
            "N_dim": N_curr,
            "PR_standardized": pr_std,
            "PR_raw": pr_raw
        })
        
        # PCA truncation test
        # Valid k values up to N_curr
        valid_k = [k for k in K_VALUES if k < N_curr] + [N_curr]
        valid_k = sorted(list(set(valid_k)))
        
        for k in valid_k:
            # Project train and test onto top k components
            # Vt_pca has shape (min(T, N'), N')
            # Rows of Vt_pca are eigenvectors of covariance.
            # Projection: X_proj = X_z @ Vt_pca[:k].T
            V_k = Vt_pca[:k].T # (N', k)
            X_train_proj = X_train_z @ V_k
            X_test_proj = X_test_z @ V_k
            
            Wout = ridge_fit(X_train_proj, Y_train_seg, BETA_RIDGE)
            nrmse_val = nrmse(Y_test_seg, X_test_proj @ Wout.T)
            
            truncado_rows.append({
                "task": task_name,
                "state": state_name,
                "k": k,
                "N_dim": N_curr,
                "NRMSE": nrmse_val
            })

print("Completed Task 4 calculations.")

truncado_csv = 'resultados/fase1pre2/truncado.csv'
with open(truncado_csv, 'w', newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=["task", "state", "k", "N_dim", "NRMSE"])
    writer.writeheader()
    for r in truncado_rows:
        writer.writerow({
            "task": r["task"],
            "state": r["state"],
            "k": r["k"],
            "N_dim": r["N_dim"],
            "NRMSE": f"{r['NRMSE']:.6f}"
        })

pr_csv = 'resultados/fase1pre2/pr_estandarizado.csv'
with open(pr_csv, 'w', newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=["task", "state", "N_dim", "PR_standardized", "PR_raw"])
    writer.writeheader()
    for r in pr_rows:
        writer.writerow({
            "task": r["task"],
            "state": r["state"],
            "N_dim": r["N_dim"],
            "PR_standardized": f"{r['PR_standardized']:.4f}",
            "PR_raw": f"{r['PR_raw']:.4f}"
        })

print(f"Saved {truncado_csv} and {pr_csv}")

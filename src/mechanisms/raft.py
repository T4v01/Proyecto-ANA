# -*- coding: utf-8 -*-
"""raft.py — Mecanismo RAFT-ESN (aislamiento adaptativo)."""

import time
import numpy as np
import scipy.sparse as sp

try:
    from ..esn_core import run_reservoir, ridge_fit, ALPHA, BETA_RIDGE
except ImportError:
    from esn_core import run_reservoir, ridge_fit, ALPHA, BETA_RIDGE
try:
    from ..metrics import compute_tau_rls, nrmse
except ImportError:
    from metrics import compute_tau_rls, nrmse


# Constantes RAFT
RAFT_DET_STEPS = 50
RAFT_SIGMA_K = 3.0
TRAIN_START = 2000
TRAIN_END = 7000
TEST_START = 7000
TEST_END = 10000


def mechanism_raft(W_prime, Win_prime, X_train, Y_train, X_test, Y_test,
                   alive, N_prime, E_prime, K_rec, nrmse_pre,
                   X_pre_train, U_full, **kw):
    """RAFT-ESN: aislamiento adaptativo de neuronas inestables."""
    # Calibrar media y σ de estados pre-daño
    means = np.mean(X_pre_train, axis=0)
    stds = np.std(X_pre_train, axis=0) + 1e-30

    t0 = time.perf_counter()
    monitor_states = X_train[:RAFT_DET_STEPS]

    deviations = np.abs(monitor_states - means[np.newaxis, :])
    max_dev = np.max(deviations, axis=0)
    isolated_mask = max_dev > (RAFT_SIGMA_K * stds)

    W_raft = W_prime.toarray().copy() if sp.issparse(W_prime) else W_prime.copy()
    iso_indices = np.where(isolated_mask)[0]
    for idx in iso_indices:
        W_raft[idx, :] = 0.0
        W_raft[:, idx] = 0.0
    W_raft_sp = sp.csr_matrix(W_raft)

    n_isolated = int(isolated_mask.sum())
    t_rep = time.perf_counter() - t0

    # Re-ejecutar reservorio con W reparado
    X_train_repaired = run_reservoir(W_raft_sp, Win_prime,
                                     U_full[TRAIN_START:TRAIN_END], ALPHA)
    X_test_repaired = run_reservoir(W_raft_sp, Win_prime,
                                    U_full[TEST_START:TEST_END], ALPHA,
                                    x0=X_train_repaired[-1])

    Wout = ridge_fit(X_train_repaired, Y_train, BETA_RIDGE)
    Y_pred_test = X_test_repaired @ Wout.T
    nrmse_post = nrmse(Y_test, Y_pred_test)

    tau_rec = compute_tau_rls(X_test_repaired, Y_test, Wout, nrmse_pre)

    rho_after = np.max(np.abs(np.linalg.eigvals(W_raft)))

    return {
        "W_rep": W_raft_sp,
        "Wout": Wout,
        "NRMSE_post": nrmse_post,
        "tau_rec": tau_rec,
        "t_rep_seg": t_rep,
        "rho_after": rho_after,
        "neuronas_aisladas": n_isolated,
        "memoria_neuronas": N_prime,
    }

# -*- coding: utf-8 -*-
"""cao.py — Mecanismo CAO (Recocido simulado, Cao et al. 2023)."""

import time
import numpy as np
import scipy.sparse as sp

try:
    from ..esn_core import run_reservoir, ridge_fit, rescale_spectral, ALPHA, BETA_RIDGE, RHO_TARGET
except ImportError:
    from esn_core import run_reservoir, ridge_fit, rescale_spectral, ALPHA, BETA_RIDGE, RHO_TARGET
try:
    from ..metrics import compute_tau_rls, nrmse
except ImportError:
    from metrics import compute_tau_rls, nrmse


# Constantes CAO
CAO_ITER = 500
CAO_WIN = 1000
TRAIN_START = 2000
TRAIN_END = 7000
TEST_START = 7000
TEST_END = 10000


def mechanism_cao(W_prime, Win_prime, X_train, Y_train, X_test, Y_test,
                  alive, N_prime, E_prime, K_rec, nrmse_pre,
                  seed, U_full, Y_full, **kw):
    """CAO — Recocido simulado (Cao et al. 2023)."""
    rng = np.random.default_rng(seed + 8000)

    W_d = W_prime.toarray() if sp.issparse(W_prime) else W_prime.copy()
    adj = (W_d != 0)

    cands = np.argwhere(~adj & ~np.eye(N_prime, dtype=bool))
    if len(cands) == 0 or K_rec == 0:
        t_rep = 0.0
        W_rep, rho_after = rescale_spectral(sp.csr_matrix(W_d))
        X_train_rep = run_reservoir(W_rep, Win_prime,
                                    U_full[TRAIN_START:TRAIN_END], ALPHA)
        X_test_rep = run_reservoir(W_rep, Win_prime,
                                   U_full[TEST_START:TEST_END], ALPHA,
                                   x0=X_train_rep[-1])
        Wout = ridge_fit(X_train_rep, Y_train, BETA_RIDGE)
        Y_pred = X_test_rep @ Wout.T
        nrmse_post = nrmse(Y_test, Y_pred)
        tau_rec = compute_tau_rls(X_test_rep, Y_test, Wout, nrmse_pre)
        return {
            "W_rep": W_rep, "Wout": Wout, "NRMSE_post": nrmse_post,
            "tau_rec": tau_rec, "t_rep_seg": t_rep, "rho_after": rho_after,
            "neuronas_aisladas": 0, "memoria_neuronas": N_prime,
        }

    t0 = time.perf_counter()

    # Seleccionar K_rec aristas iniciales
    init_idx = rng.choice(len(cands), size=min(K_rec, len(cands)), replace=False)
    edge_rows = cands[init_idx, 0].copy()
    edge_cols = cands[init_idx, 1].copy()
    edge_weights = rng.uniform(-0.5, 0.5, size=len(init_idx))

    W_work = W_d.copy()
    for i in range(len(edge_rows)):
        W_work[edge_rows[i], edge_cols[i]] += edge_weights[i]

    U_cao = U_full[TRAIN_START:TRAIN_START + CAO_WIN]
    Y_cao = Y_full[TRAIN_START:TRAIN_START + CAO_WIN]

    Win_U_cao = Win_prime @ U_cao.T  # (N', CAO_WIN)

    def _eval_cao(W_mat):
        """NRMSE sobre la ventana CAO_WIN con Ridge sobre esa misma ventana."""
        x = np.zeros(N_prime, dtype=np.float64)
        X_cao = np.empty((CAO_WIN, N_prime), dtype=np.float64)
        for t in range(CAO_WIN):
            pre = W_mat @ x + Win_U_cao[:, t]
            x = (1.0 - ALPHA) * x + ALPHA * np.tanh(pre)
            X_cao[t] = x
        Wout_tmp = ridge_fit(X_cao, Y_cao, BETA_RIDGE)
        Y_pred = X_cao @ Wout_tmp.T
        return nrmse(Y_cao, Y_pred)

    best_err = _eval_cao(W_work)
    curr_err = best_err
    best_W = W_work.copy()

    T0_sa = 1.0
    T_min_sa = 1e-4
    alpha_cool = (T_min_sa / T0_sa) ** (1.0 / max(CAO_ITER, 1))
    temp = T0_sa

    all_cands_set = set(map(tuple, cands.tolist()))

    for it in range(CAO_ITER):
        e_idx = rng.integers(0, len(edge_rows))
        old_r, old_c, old_w = edge_rows[e_idx], edge_cols[e_idx], edge_weights[e_idx]

        if rng.random() < 0.5:
            # Perturbar peso
            new_w = old_w + rng.normal(0, 0.05)
            W_work[old_r, old_c] += (new_w - old_w)
            cand_err = _eval_cao(W_work)
            dE = cand_err - curr_err
            if dE < 0 or rng.random() < np.exp(-dE / (temp + 1e-30)):
                curr_err = cand_err
                edge_weights[e_idx] = new_w
                if curr_err < best_err:
                    best_err = curr_err
                    best_W = W_work.copy()
            else:
                W_work[old_r, old_c] += (old_w - new_w)
        else:
            # Mover arista
            new_ci = rng.integers(0, len(cands))
            nr, nc = cands[new_ci]
            new_w = rng.uniform(-0.5, 0.5)
            W_work[old_r, old_c] -= old_w
            W_work[nr, nc] += new_w
            cand_err = _eval_cao(W_work)
            dE = cand_err - curr_err
            if dE < 0 or rng.random() < np.exp(-dE / (temp + 1e-30)):
                curr_err = cand_err
                edge_rows[e_idx] = nr
                edge_cols[e_idx] = nc
                edge_weights[e_idx] = new_w
                if curr_err < best_err:
                    best_err = curr_err
                    best_W = W_work.copy()
            else:
                W_work[nr, nc] -= new_w
                W_work[old_r, old_c] += old_w
        temp *= alpha_cool

    W_rep_sp = sp.csr_matrix(best_W)
    W_rep_sp, rho_after = rescale_spectral(W_rep_sp, RHO_TARGET)
    t_rep = time.perf_counter() - t0

    # Re-ejecutar con W reparado final
    X_train_rep = run_reservoir(W_rep_sp, Win_prime,
                                U_full[TRAIN_START:TRAIN_END], ALPHA)
    X_test_rep = run_reservoir(W_rep_sp, Win_prime,
                               U_full[TEST_START:TEST_END], ALPHA,
                               x0=X_train_rep[-1])

    Wout = ridge_fit(X_train_rep, Y_train, BETA_RIDGE)
    Y_pred = X_test_rep @ Wout.T
    nrmse_post = nrmse(Y_test, Y_pred)

    tau_rec = compute_tau_rls(X_test_rep, Y_test, Wout, nrmse_pre)

    return {
        "W_rep": W_rep_sp,
        "Wout": Wout,
        "NRMSE_post": nrmse_post,
        "tau_rec": tau_rec,
        "t_rep_seg": t_rep,
        "rho_after": rho_after,
        "neuronas_aisladas": 0,
        "memoria_neuronas": N_prime,
    }

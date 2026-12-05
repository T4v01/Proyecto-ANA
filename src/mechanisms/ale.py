# -*- coding: utf-8 -*-
"""ale.py — Mecanismo ALE (Reconexión aleatoria, control nulo)."""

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


# Constantes
TRAIN_START = 2000
TRAIN_END = 7000
TEST_START = 7000
TEST_END = 10000


def _add_random_edges(W_prime, N_prime, K_rec, rng, gamma_ale=0.5):
    """Añade K_rec aristas dirigidas aleatorias entre pares no existentes."""
    W_d = W_prime.toarray() if sp.issparse(W_prime) else W_prime.copy()
    adj = (W_d != 0)

    candidates = np.argwhere(~adj & ~np.eye(N_prime, dtype=bool))
    if len(candidates) == 0:
        return sp.csr_matrix(W_d)
    sel_idx = rng.choice(len(candidates), size=min(K_rec, len(candidates)),
                         replace=False)
    sel = candidates[sel_idx]
    weights = gamma_ale * rng.uniform(-1, 1, size=len(sel))
    for idx, (i, j) in enumerate(sel):
        W_d[i, j] += weights[idx]

    return sp.csr_matrix(W_d)


def mechanism_ale(W_prime, Win_prime, X_train, Y_train, X_test, Y_test,
                  alive, N_prime, E_prime, K_rec, nrmse_pre,
                  seed, U_full, gamma_ale=0.5, **kw):
    """ALE — Reconexión aleatoria (control nulo).
    
    Args:
        gamma_ale: Escala de los pesos de aristas nuevas (default: 0.5)
    """
    rng = np.random.default_rng(seed + 9000)

    t0 = time.perf_counter()
    W_rep = _add_random_edges(W_prime, N_prime, K_rec, rng, gamma_ale=gamma_ale)
    W_rep, rho_after = rescale_spectral(W_rep, RHO_TARGET)
    t_rep = time.perf_counter() - t0

    # Re-ejecutar reservorio reparado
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
        "W_rep": W_rep,
        "Wout": Wout,
        "NRMSE_post": nrmse_post,
        "tau_rec": tau_rec,
        "t_rep_seg": t_rep,
        "rho_after": rho_after,
        "neuronas_aisladas": 0,
        "memoria_neuronas": N_prime,
    }

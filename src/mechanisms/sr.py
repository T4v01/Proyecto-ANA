# -*- coding: utf-8 -*-
"""sr.py — Mecanismo SR (Sin Reparación, control)."""

import time
import numpy as np
import scipy.sparse as sp

try:
    from ..esn_core import ridge_fit, BETA_RIDGE
except ImportError:
    from esn_core import ridge_fit, BETA_RIDGE
try:
    from ..metrics import compute_tau_rls, nrmse
except ImportError:
    from metrics import compute_tau_rls, nrmse


def mechanism_sr(W_prime, Win_prime, X_train, Y_train, X_test, Y_test,
                 alive, N_prime, E_prime, K_rec, nrmse_pre, **kw):
    """SR — Sin reparación (control): re-entrenar lectura por Ridge."""
    t0 = time.perf_counter()
    # Nada que reparar
    t_rep = time.perf_counter() - t0

    Wout = ridge_fit(X_train, Y_train, BETA_RIDGE)
    Y_pred_test = X_test @ Wout.T
    nrmse_post = nrmse(Y_test, Y_pred_test)

    tau_rec = compute_tau_rls(X_test, Y_test, Wout, nrmse_pre)
    rho_after = np.max(np.abs(np.linalg.eigvals(
        W_prime.toarray() if sp.issparse(W_prime) else W_prime)))

    return {
        "W_rep": W_prime,
        "Wout": Wout,
        "NRMSE_post": nrmse_post,
        "tau_rec": tau_rec,
        "t_rep_seg": t_rep,
        "rho_after": rho_after,
        "neuronas_aisladas": 0,
        "memoria_neuronas": N_prime,
    }

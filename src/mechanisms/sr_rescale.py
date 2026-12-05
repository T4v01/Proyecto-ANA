# -*- coding: utf-8 -*-
"""sr_rescale.py — Mecanismo SR-RS (rescale + re-fit, análogo a homeostasis)."""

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


TRAIN_START = 2000
TRAIN_END = 7000
TEST_START = 7000
TEST_END = 10000


def mechanism_sr_rescale(W_prime, Win_prime, X_train, Y_train, X_test, Y_test,
                         alive, N_prime, E_prime, K_rec, nrmse_pre,
                         seed, U_full, **kw):
    """SR-RS — Rescale + re-fit: restaura el radio espectral, análoga a la homeostasis.
    
    1. Reescala W_prime a RHO_TARGET=0.95
    2. Re-ejecuta el reservorio con W reescalado
    3. Re-entrena el readout por Ridge
    """
    t0 = time.perf_counter()
    
    # Reescalar W_prime al radio espectral objetivo
    W_rep, rho_after = rescale_spectral(W_prime, RHO_TARGET)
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

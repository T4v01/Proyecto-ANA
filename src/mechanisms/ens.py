# -*- coding: utf-8 -*-
"""ens.py — Mecanismo ENS (Ensamble redundante)."""

import time
import numpy as np
import scipy.sparse as sp

try:
    from ..esn_core import build_reservoir, apply_damage, run_reservoir, ridge_fit, ALPHA, BETA_RIDGE, N
except ImportError:
    from esn_core import build_reservoir, apply_damage, run_reservoir, ridge_fit, ALPHA, BETA_RIDGE, N
try:
    from ..metrics import compute_tau_rls_ens, nrmse
except ImportError:
    from metrics import compute_tau_rls_ens, nrmse


# Constantes
M_ENS = 5
TRAIN_START = 2000
TRAIN_END = 7000
TEST_START = 7000
TEST_END = 10000


def mechanism_ens(W_prime, Win_prime, X_train, Y_train, X_test, Y_test,
                  alive, N_prime, E_prime, K_rec, nrmse_pre,
                  seed, U_full, Y_full, W_full, **kw):
    """ENS — Ensamble redundante de M_ENS reservorios."""
    t0 = time.perf_counter()
    t_rep = 0.0  # ENS no tiene fase de reparación estructural
    t_rep = time.perf_counter() - t0

    member_Wouts = []
    X_tests = []
    Y_pred_sum = np.zeros_like(Y_test)

    K_in = U_full.shape[1] if U_full.ndim > 1 else 1

    for m in range(M_ENS):
        m_seed = seed + 1 + m
        W_m, Win_m, _ = build_reservoir(m_seed, K_in)

        # Aplicar el MISMO daño
        W_m_d, Win_m_d, _, _, _, _ = apply_damage(W_m, Win_m, seed)

        # Ejecutar reservorio dañado
        X_train_m = run_reservoir(W_m_d, Win_m_d,
                                  U_full[TRAIN_START:TRAIN_END], ALPHA)
        X_test_m = run_reservoir(W_m_d, Win_m_d,
                                 U_full[TEST_START:TEST_END], ALPHA,
                                 x0=X_train_m[-1])

        # Ridge por miembro
        Wout_m = ridge_fit(X_train_m, Y_train, BETA_RIDGE)
        Y_pred_m = X_test_m @ Wout_m.T
        Y_pred_sum += Y_pred_m

        member_Wouts.append(Wout_m)
        X_tests.append(X_test_m)

    Y_pred_avg = Y_pred_sum / M_ENS
    nrmse_post = nrmse(Y_test, Y_pred_avg)

    tau_rec = compute_tau_rls_ens(X_tests, Y_test, member_Wouts, nrmse_pre)

    rho_after = np.max(np.abs(np.linalg.eigvals(
        W_prime.toarray() if sp.issparse(W_prime) else W_prime)))

    return {
        "W_rep": W_prime,
        "Wout": member_Wouts[0],
        "NRMSE_post": nrmse_post,
        "tau_rec": tau_rec,
        "t_rep_seg": t_rep,
        "rho_after": rho_after,
        "neuronas_aisladas": 0,
        "memoria_neuronas": M_ENS * N_prime,
    }

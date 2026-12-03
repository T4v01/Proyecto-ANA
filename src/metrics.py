# -*- coding: utf-8 -*-
"""metrics.py — Métricas de evaluación: NRMSE, tau_rec (RLS)."""

import numpy as np
import scipy.linalg.blas as blas


# Constantes RLS
W_WIN = 200
EPS = 0.10
K_MAX = 15
LAMBDA_RLS = 0.999


def nrmse(y_true, y_pred):
    """NRMSE = sqrt(mean((y-ŷ)²)) / std(y).
    
    Para Lorenz (L>1): promedio de NRMSEs por coordenada.
    """
    L = y_true.shape[1] if y_true.ndim > 1 else 1
    if L == 1:
        y_t = y_true.ravel()
        y_p = y_pred.ravel()
        return np.sqrt(np.mean((y_t - y_p) ** 2)) / (np.std(y_t) + 1e-30)
    else:
        vals = []
        for c in range(L):
            s = np.std(y_true[:, c]) + 1e-30
            vals.append(np.sqrt(np.mean((y_true[:, c] - y_pred[:, c]) ** 2)) / s)
        return float(np.mean(vals))


def compute_tau_rls(X_test, Y_test, Wout_init, nrmse_pre_val):
    """Adaptación en línea (RLS) sobre el segmento test.
    
    X_test: (T_test, N') estados post-reparación.
    Y_test: (T_test, L).
    Wout_init: (L, N').
    nrmse_pre_val: umbral (NRMSE sano).
    
    Devuelve tau_rec ∈ [1..K_MAX] o K_MAX+1 (censura derecha = 16).
    """
    target_nrmse = (1.0 + EPS) * nrmse_pre_val
    L = Y_test.shape[1]
    N_prime = X_test.shape[1]

    Wout = Wout_init.copy()
    P = 1e4 * np.eye(N_prime, dtype=np.float64)
    inv_lambda = 1.0 / LAMBDA_RLS

    tau_rec = K_MAX + 1

    for k in range(K_MAX):
        start = k * W_WIN
        end = min(start + W_WIN, X_test.shape[0])
        if start >= X_test.shape[0]:
            break

        y_preds = np.empty((end - start, L), dtype=np.float64)

        for t_idx in range(start, end):
            xt = X_test[t_idx]
            y_hat = Wout @ xt
            y_preds[t_idx - start] = y_hat
            err = Y_test[t_idx] - y_hat
            Pxt = blas.dgemv(1.0, P, xt)
            denom = LAMBDA_RLS + np.dot(xt, Pxt)
            gain = Pxt / denom
            Wout += np.outer(err, gain)
            P = blas.dger(-1.0, gain, Pxt, a=P, overwrite_a=1)
            P *= inv_lambda

        nrmse_win = nrmse(Y_test[start:end], y_preds)
        if nrmse_win <= target_nrmse:
            tau_rec = k + 1
            break

    return tau_rec


def compute_tau_rls_ens(X_tests, Y_test, Wouts_init, nrmse_pre_val):
    """RLS para ensamble: cada miembro se adapta; NRMSE sobre salida promediada.
    
    X_tests: lista de M arrays (T_test, N').
    Y_test: (T_test, L).
    Wouts_init: lista de M arrays (L, N').
    """
    target_nrmse = (1.0 + EPS) * nrmse_pre_val
    L = Y_test.shape[1]
    M = len(X_tests)
    N_prime = X_tests[0].shape[1]

    Wouts = [w.copy() for w in Wouts_init]
    Ps = [1e4 * np.eye(N_prime, dtype=np.float64) for _ in range(M)]
    inv_lambda = 1.0 / LAMBDA_RLS

    tau_rec = K_MAX + 1

    for k in range(K_MAX):
        start = k * W_WIN
        end = min(start + W_WIN, Y_test.shape[0])
        if start >= Y_test.shape[0]:
            break

        y_preds_avg = np.zeros((end - start, L), dtype=np.float64)

        for m in range(M):
            y_preds_m = np.empty((end - start, L), dtype=np.float64)
            for t_idx in range(start, end):
                xt = X_tests[m][t_idx]
                y_hat = Wouts[m] @ xt
                y_preds_m[t_idx - start] = y_hat
            y_preds_avg += y_preds_m

        y_preds_avg /= M

        for m in range(M):
            for t_idx in range(start, end):
                xt = X_tests[m][t_idx]
                y_hat_m = Wouts[m] @ xt
                err = Y_test[t_idx] - y_preds_avg[t_idx - start]

                Pxt = blas.dgemv(1.0, Ps[m], xt)
                denom = LAMBDA_RLS + np.dot(xt, Pxt)
                gain = Pxt / denom
                Wouts[m] += np.outer(err, gain)
                Ps[m] = blas.dger(-1.0, gain, Pxt, a=Ps[m], overwrite_a=1)
                Ps[m] *= inv_lambda

        nrmse_win = nrmse(Y_test[start:end], y_preds_avg)
        if nrmse_win <= target_nrmse:
            tau_rec = k + 1
            break

    return tau_rec

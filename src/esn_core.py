# -*- coding: utf-8 -*-
"""esn_core.py — Núcleo ESN: construcción, ejecución, Ridge, daño, métricas."""

import numpy as np
import scipy.sparse as sp


# Constantes
N = 500
DENSITY = 0.02
RHO_TARGET = 0.95
ALPHA = 0.3
BETA_RIDGE = 1e-6
DAMAGE_P = 0.20


def build_reservoir(seed, K_in):
    """Construye W (CSR N×N) y W_in (N×K_in), escalados a RHO_TARGET.

    Devuelve (W, W_in, rng).
    """
    rng = np.random.default_rng(seed)
    n_edges = int(round(DENSITY * N * (N - 1)))
    all_pairs = N * (N - 1)
    chosen = rng.choice(all_pairs, size=n_edges, replace=False)
    rows = chosen // (N - 1)
    cols = chosen % (N - 1)
    cols[cols >= rows] += 1

    weights = rng.uniform(-0.5, 0.5, size=n_edges)
    W = sp.csr_matrix((weights, (rows, cols)), shape=(N, N), dtype=np.float64)

    W_dense = W.toarray()
    eigs = np.linalg.eigvals(W_dense)
    rho = np.max(np.abs(eigs))
    if rho > 1e-12:
        scale = RHO_TARGET / rho
        W = W * scale
        W_dense *= scale

    W_in = rng.uniform(-0.1, 0.1, size=(N, K_in))
    return W, W_in, rng


def run_reservoir(W_dense, W_in, U, alpha, x0=None):
    """Ejecuta el reservorio leaky integrator.

    W_dense: (N', N') array denso o sparse.
    W_in:    (N', K_in).
    U:       (T, K_in).
    x0:      estado inicial (N',) o None (ceros).

    Devuelve X: (T, N') estados.
    """
    T_len = U.shape[0]
    N_size = W_in.shape[0]
    X = np.empty((T_len, N_size), dtype=np.float64)
    x = np.zeros(N_size, dtype=np.float64) if x0 is None else x0.copy()

    Win_U = W_in @ U.T  # (N', T)

    is_sparse = sp.issparse(W_dense)
    for t in range(T_len):
        if is_sparse:
            pre = W_dense.dot(x) + Win_U[:, t]
        else:
            pre = W_dense @ x + Win_U[:, t]
        x = (1.0 - alpha) * x + alpha * np.tanh(pre)
        X[t] = x
    return X


def ridge_fit(X_train, Y_train, beta):
    """Ridge regresión: Wout = Y^T X (X X^T + β I)^{-1}.

    X_train: (T_train, N').
    Y_train: (T_train, L).

    Devuelve Wout: (L, N').
    """
    Xt = X_train.T
    A = Xt @ X_train + beta * np.eye(Xt.shape[0], dtype=np.float64)
    B = Xt @ Y_train
    Wout = np.linalg.solve(A, B).T
    return Wout


def apply_damage(W, W_in, seed, damage_p=None):
    """Elimina floor(p·N) nodos (p = damage_p si se da; si no, DAMAGE_P).

    Devuelve (W', Win', mask_alive, N', E', K_rec).
    """
    from math import floor
    rng = np.random.default_rng(seed)
    n_remove = floor((DAMAGE_P if damage_p is None else damage_p) * N)
    dead = rng.choice(N, size=n_remove, replace=False)
    alive = np.ones(N, dtype=bool)
    alive[dead] = False

    W_dense = W.toarray() if sp.issparse(W) else W.copy()
    W_prime = W_dense[np.ix_(alive, alive)]
    W_in_prime = W_in[alive]

    N_prime = int(alive.sum())
    E_prime = int(np.count_nonzero(W_prime))

    E_total = int(np.count_nonzero(W_dense))
    k_bar_0 = E_total / N
    K_rec = max(0, floor(k_bar_0 * N_prime) - E_prime)

    W_prime_sp = sp.csr_matrix(W_prime)
    return W_prime_sp, W_in_prime, alive, N_prime, E_prime, K_rec


def rescale_spectral(W_sp, rho_target=RHO_TARGET):
    """Rescala W para que su radio espectral = rho_target.

    Devuelve (W_rescaled_sparse, rho_after).
    """
    W_d = W_sp.toarray() if sp.issparse(W_sp) else W_sp
    eigs = np.linalg.eigvals(W_d)
    rho = np.max(np.abs(eigs))
    if rho > 1e-12:
        scale = rho_target / rho
        W_out = sp.csr_matrix(W_d * scale)
        return W_out, rho_target
    return sp.csr_matrix(W_d), rho


def compute_rho(W):
    """Calcula el radio espectral de W."""
    W_d = W.toarray() if sp.issparse(W) else W
    eigs = np.linalg.eigvals(W_d)
    return np.max(np.abs(eigs))


def k_rec_formula(W, N_prime):
    """Calcula K_rec según la fórmula del paper."""
    from math import floor
    W_d = W.toarray() if sp.issparse(W) else W
    E_total = int(np.count_nonzero(W_d))
    k_bar_0 = E_total / N
    E_prime_actual = int(np.count_nonzero(W_d[:N_prime, :N_prime]))
    return max(0, floor(k_bar_0 * N_prime) - E_prime_actual)

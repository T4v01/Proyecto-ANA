# -*- coding: utf-8 -*-
"""2_train.py — Experimento principal de tolerancia a fallos en ESN.

Ejecuta 3 tareas × 6 mecanismos × N_SEEDS réplicas.  Genera:
  ./outputs/resultados_experimento.csv   (una fila por corrida)
  ./outputs/resumen_por_mecanismo.csv    (agregados por tarea×mecanismo)
  ./outputs/modelo_esn.npz              (ejemplo: seed 1001, NARMA, ANA)

Requisitos: numpy, scipy.  CPU-only, sin matplotlib.
Uso:
  python 2_train.py                 # N_SEEDS=5 (por defecto)
  set N_SEEDS=1 && python 2_train.py  # prueba rápida (18 corridas)
"""

# ── Límites de hilos (ANTES de importar numpy) ─────────────────────
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

import csv
import sys
import time
from math import floor

import numpy as np
import scipy.linalg.blas as blas
import scipy.sparse as sp
import scipy.sparse.csgraph as csg

# ═══════════════════════════════════════════════════════════════════
# CONFIGURACIÓN — constantes editables del experimento
# ═══════════════════════════════════════════════════════════════════
N = 500               # Neuronas del reservorio sano
DENSITY = 0.02         # Densidad de la matriz recurrente (Erdős–Rényi)
RHO_TARGET = 0.95      # Radio espectral objetivo tras (re)escalado
ALPHA = 0.3            # Coeficiente de fuga (leaking rate)
BETA_RIDGE = 1e-6      # Regularización Ridge para la lectura

DAMAGE_P = 0.20        # Fracción de nodos eliminados (daño)

# Tareas y mecanismos
TASKS = ["narma10", "mackeyglass", "lorenz"]
MECHANISMS = ["SR", "RAFT", "ENS", "CAO", "ALE", "ANA"]

# Réplicas: 5 por defecto, configurable con la variable de entorno N_SEEDS
N_SEEDS = int(os.environ.get("N_SEEDS", "5"))  # semillas: 1001..1000+N_SEEDS

# ANA (propuesto)
T_COA = 500            # Ventana de coactividad pre-daño (pasos)
LAMBDA_ANA = 0.5       # Peso del costo topológico en la puntuación s_ij
GAMMA = 0.5            # Escala de los pesos de aristas nuevas (ANA/ALE)

# Recuperación en línea (RLS)
W_WIN = 200            # Ancho de ventana para τ_rec
EPS = 0.10             # Tolerancia: NRMSE_win ≤ (1+EPS)·NRMSE_pre
K_MAX = 15             # Máximo de ventanas (censura derecha → τ=16)
LAMBDA_RLS = 0.999     # Factor de olvido RLS

# Ensamble
M_ENS = 5             # Miembros del ensamble (mecanismo ENS)

# CAO (recocido simulado)
CAO_ITER = 500         # Evaluaciones de SA
CAO_WIN = 1000         # Ventana de evaluación post-daño (pasos)

# RAFT-ESN
RAFT_DET_STEPS = 50    # Pasos de monitoreo post-daño
RAFT_SIGMA_K = 3.0     # Umbral de aislamiento (k·σ)

# Segmentos (deben coincidir con 1_setup_data.py)
WASHOUT = 2000
TRAIN_START = 2000
TRAIN_END = 7000
TEST_START = 7000
TEST_END = 10000

# Rutas relativas
DATA_DIR = "./data"
OUT_DIR = "./outputs"


# ═══════════════════════════════════════════════════════════════════
# FUNCIONES AUXILIARES
# ═══════════════════════════════════════════════════════════════════

def load_task(task):
    """Carga un dataset de ./data/.  Devuelve inputs (T,K_in), targets (T,L)."""
    path = os.path.join(DATA_DIR, f"{task}_seed2026.npz")
    if not os.path.exists(path):
        print(f"ERROR: No se encontró {path}. Ejecuta primero 1_setup_data.py",
              file=sys.stderr)
        sys.exit(1)
    d = np.load(path)
    return d["inputs"].astype(np.float64), d["targets"].astype(np.float64)


# ── ESN core ──────────────────────────────────────────────────────

def build_reservoir(seed, K_in):
    """Construye W (CSR N×N) y W_in (N×K_in), escalados a RHO_TARGET."""
    rng = np.random.default_rng(seed)
    # Número de aristas dirigidas: DENSITY * N * (N-1)
    n_edges = int(round(DENSITY * N * (N - 1)))
    # Elegir aristas únicas
    all_pairs = N * (N - 1)
    chosen = rng.choice(all_pairs, size=n_edges, replace=False)
    rows = chosen // (N - 1)
    cols = chosen % (N - 1)
    cols[cols >= rows] += 1  # evitar autoconexiones

    weights = rng.uniform(-0.5, 0.5, size=n_edges)
    W = sp.csr_matrix((weights, (rows, cols)), shape=(N, N), dtype=np.float64)

    # Rescalar radio espectral a RHO_TARGET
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

    W_dense: (N', N') array denso o sparse (se usa dot).
    W_in:    (N', K_in).
    U:       (T, K_in).
    x0:      estado inicial (N',) o None (ceros).
    Devuelve X: (T, N') estados.
    """
    T_len = U.shape[0]
    N_size = W_in.shape[0]
    X = np.empty((T_len, N_size), dtype=np.float64)
    x = np.zeros(N_size, dtype=np.float64) if x0 is None else x0.copy()

    # Precomputar Win @ U^T para evitar repetir; shape (N', T)
    Win_U = W_in @ U.T  # (N', T)

    is_sparse = sp.issparse(W_dense)
    for t in range(T_len):
        # x(t) = (1-α)x(t-1) + α·tanh(W·x(t-1) + Win·u(t))
        if is_sparse:
            pre = W_dense.dot(x) + Win_U[:, t]
        else:
            pre = W_dense @ x + Win_U[:, t]
        x = (1.0 - alpha) * x + alpha * np.tanh(pre)
        X[t] = x
    return X


def ridge_fit(X_train, Y_train, beta):
    """Ridge regresión: Wout = Y^T X (X X^T + β I)^{-1}.

    X_train: (T_train, N') — estados (filas = tiempo).
    Y_train: (T_train, L)  — targets.
    Devuelve Wout: (L, N').
    """
    Xt = X_train.T  # (N', T)
    A = Xt @ X_train + beta * np.eye(Xt.shape[0], dtype=np.float64)  # (N', N')
    B = Xt @ Y_train  # (N', L)
    Wout = np.linalg.solve(A, B).T  # (L, N')
    return Wout


# ── Métricas ──────────────────────────────────────────────────────

def nrmse(y_true, y_pred):
    """NRMSE = sqrt(mean((y-ŷ)²)) / std(y).  Para Lorenz: promedio de 3 coords."""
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


# ── Daño ──────────────────────────────────────────────────────────

def apply_damage(W, W_in, seed):
    """Elimina floor(DAMAGE_P·N) nodos.

    Devuelve W' (CSR N'×N'), Win' (N'×K_in), mask_alive (bool array N),
    N', E', K_rec.
    """
    rng = np.random.default_rng(seed)
    n_remove = floor(DAMAGE_P * N)
    dead = rng.choice(N, size=n_remove, replace=False)
    alive = np.ones(N, dtype=bool)
    alive[dead] = False

    # Submatriz
    W_dense = W.toarray() if sp.issparse(W) else W.copy()
    W_prime = W_dense[np.ix_(alive, alive)]
    W_in_prime = W_in[alive]

    N_prime = int(alive.sum())
    E_prime = int(np.count_nonzero(W_prime))

    # K_rec
    E_total = int(np.count_nonzero(W_dense))
    k_bar_0 = E_total / N
    K_rec = max(0, floor(k_bar_0 * N_prime) - E_prime)

    W_prime_sp = sp.csr_matrix(W_prime)
    return W_prime_sp, W_in_prime, alive, N_prime, E_prime, K_rec


# ── Rescalado espectral ──────────────────────────────────────────

def rescale_spectral(W_sp, rho_target=RHO_TARGET):
    """Rescala W (sparse o denso) para que su radio espectral = rho_target.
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


# ── RLS en línea (tau_rec) ─────────────────────────────────────

def compute_tau_rls(X_test, Y_test, Wout_init, nrmse_pre_val):
    """Adaptación en línea (RLS) sobre la secuencia de test.

    X_test: (T_test, N') estados post-reparación en el segmento test.
    Y_test: (T_test, L) targets del test.
    Wout_init: (L, N') readout inicial (post-reparación, Ridge).
    nrmse_pre_val: NRMSE del reservorio sano (umbral).

    Devuelve tau_rec ∈ [1..K_MAX] o K_MAX+1 (=16, censura derecha).
    """
    target_nrmse = (1.0 + EPS) * nrmse_pre_val
    L = Y_test.shape[1]
    N_prime = X_test.shape[1]

    Wout = Wout_init.copy()
    P = 1e4 * np.eye(N_prime, dtype=np.float64)
    inv_lambda = 1.0 / LAMBDA_RLS

    tau_rec = K_MAX + 1  # censura derecha

    for k in range(K_MAX):
        start = k * W_WIN
        end = min(start + W_WIN, X_test.shape[0])
        if start >= X_test.shape[0]:
            break

        y_preds = np.empty((end - start, L), dtype=np.float64)

        for t_idx in range(start, end):
            xt = X_test[t_idx]

            # Predicción
            y_hat = Wout @ xt
            y_preds[t_idx - start] = y_hat

            # Error
            err = Y_test[t_idx] - y_hat

            # Ganancia
            Pxt = blas.dgemv(1.0, P, xt)
            denom = LAMBDA_RLS + np.dot(xt, Pxt)
            gain = Pxt / denom

            # Actualizaciones Wout y P
            Wout += np.outer(err, gain)
            P = blas.dger(-1.0, gain, Pxt, a=P, overwrite_a=1)
            P *= inv_lambda

        # NRMSE de esta ventana
        nrmse_win = nrmse(Y_test[start:end], y_preds)
        if nrmse_win <= target_nrmse:
            tau_rec = k + 1
            break

    return tau_rec


def compute_tau_rls_ens(X_tests, Y_test, Wouts_init, nrmse_pre_val):
    """RLS para ensamble: cada miembro se adapta; NRMSE sobre salida promediada.

    X_tests: lista de M arrays (T_test, N') — estados de cada miembro.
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

            # Error basado en el promedio (necesitamos la media parcial)
            # Se calcula después del forward pass de todos los miembros.
        y_preds_avg /= M

        # Ahora RLS update con error = Y − promedio
        for m in range(M):
            for t_idx in range(start, end):
                xt = X_tests[m][t_idx]
                y_hat_m = Wouts[m] @ xt
                # Error sobre el promedio reconstruido en ese paso
                # (aproximación: usamos el error del promedio pre-actualización)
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


# ═══════════════════════════════════════════════════════════════════
# MECANISMOS DE REPARACIÓN
# ═══════════════════════════════════════════════════════════════════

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


def mechanism_raft(W_prime, Win_prime, X_train, Y_train, X_test, Y_test,
                   alive, N_prime, E_prime, K_rec, nrmse_pre,
                   X_pre_train, U_full, **kw):
    """RAFT-ESN: aislamiento adaptativo de neuronas inestables."""
    # Calibrar media y σ de estados pre-daño sobre el entrenamiento (neuronas supervivientes)
    means = np.mean(X_pre_train, axis=0)  # (N_prime,)
    stds = np.std(X_pre_train, axis=0) + 1e-30  # (N_prime,)

    t0 = time.perf_counter()
    # Monitorear primeros 50 estados post-daño (en X_train, que ya son post-daño)
    monitor_states = X_train[:RAFT_DET_STEPS]  # (50, N')

    # ¿Alguna neurona se desvía más de RAFT_SIGMA_K * σ de su media?
    deviations = np.abs(monitor_states - means[np.newaxis, :])  # (50, N')
    max_dev = np.max(deviations, axis=0)  # (N',) max a lo largo del tiempo
    isolated_mask = max_dev > (RAFT_SIGMA_K * stds)  # (N',) bool

    # Aislar (poner a cero filas y columnas en W_prime)
    W_raft = W_prime.toarray().copy() if sp.issparse(W_prime) else W_prime.copy()
    iso_indices = np.where(isolated_mask)[0]
    for idx in iso_indices:
        W_raft[idx, :] = 0.0
        W_raft[:, idx] = 0.0
    W_raft_sp = sp.csr_matrix(W_raft)

    n_isolated = int(isolated_mask.sum())
    t_rep = time.perf_counter() - t0

    # Re-ejecutar reservorio con W reparado para obtener estados limpios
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

    for m in range(M_ENS):
        m_seed = seed + 1 + m
        _, _, K_in = U_full.shape[1] if U_full.ndim > 1 else 1, None, \
            U_full.shape[1] if U_full.ndim > 1 else 1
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


def _add_random_edges(W_prime, N_prime, K_rec, rng):
    """Añade K_rec aristas dirigidas aleatorias entre pares no existentes."""
    W_d = W_prime.toarray() if sp.issparse(W_prime) else W_prime.copy()
    adj = (W_d != 0)

    # Candidatos: todos los pares (i,j ≠ i) donde adj[i,j]==False
    candidates = np.argwhere(~adj & ~np.eye(N_prime, dtype=bool))
    if len(candidates) == 0:
        return sp.csr_matrix(W_d)
    sel_idx = rng.choice(len(candidates), size=min(K_rec, len(candidates)),
                         replace=False)
    sel = candidates[sel_idx]
    weights = GAMMA * rng.uniform(-1, 1, size=len(sel))
    # Asignar random sign (ya incluido en U(-1,1))
    for idx, (i, j) in enumerate(sel):
        W_d[i, j] += weights[idx]

    return sp.csr_matrix(W_d)


def mechanism_ale(W_prime, Win_prime, X_train, Y_train, X_test, Y_test,
                  alive, N_prime, E_prime, K_rec, nrmse_pre,
                  seed, U_full, **kw):
    """ALE — Reconexión aleatoria (control nulo)."""
    rng = np.random.default_rng(seed + 9000)

    t0 = time.perf_counter()
    W_rep = _add_random_edges(W_prime, N_prime, K_rec, rng)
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


def mechanism_cao(W_prime, Win_prime, X_train, Y_train, X_test, Y_test,
                  alive, N_prime, E_prime, K_rec, nrmse_pre,
                  seed, U_full, Y_full, **kw):
    """CAO — Recocido simulado (Cao et al. 2023)."""
    rng = np.random.default_rng(seed + 8000)

    W_d = W_prime.toarray() if sp.issparse(W_prime) else W_prime.copy()
    adj = (W_d != 0)

    # Candidatos: pares no conectados (i≠j)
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

    # Construir W con aristas añadidas
    W_work = W_d.copy()
    for i in range(len(edge_rows)):
        W_work[edge_rows[i], edge_cols[i]] += edge_weights[i]

    # Ventana de evaluación post-daño: primeros CAO_WIN pasos del train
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


def mechanism_ana(W_prime, Win_prime, X_train, Y_train, X_test, Y_test,
                  alive, N_prime, E_prime, K_rec, nrmse_pre,
                  seed, U_full, X_pre_full, **kw):
    """ANA — Anastomosis fúngica (propuesto)."""
    rng = np.random.default_rng(seed + 7000)

    t0 = time.perf_counter()

    # ── Fase 1: Coactividad ──────────────────────────────────────
    # Últimos T_COA estados pre-daño de las neuronas SUPERVIVIENTES
    X_coa = X_pre_full[-T_COA:]  # (T_COA, N')
    C = np.corrcoef(X_coa, rowvar=False)  # (N', N')
    C = np.nan_to_num(C, nan=0.0)

    # ── Fase 2: Costo topológico ─────────────────────────────────
    W_d = W_prime.toarray() if sp.issparse(W_prime) else W_prime
    adj = (W_d != 0)
    adj_undir = adj | adj.T
    dist = csg.shortest_path(adj_undir.astype(np.float64),
                             directed=False, unweighted=True)
    dist[np.isinf(dist)] = N_prime  # pares desconectados

    # ── Fase 3: Puntuación y selección ───────────────────────────
    # Solo pares no existentes (ni dirigidos ni su reverso)
    # Usamos triu para evitar duplicados de pares no dirigidos
    iu_i, iu_j = np.triu_indices(N_prime, k=1)
    mask_cand = ~adj_undir[iu_i, iu_j]
    cand_i = iu_i[mask_cand]
    cand_j = iu_j[mask_cand]

    scores = np.abs(C[cand_i, cand_j]) * np.exp(
        -LAMBDA_ANA * dist[cand_i, cand_j])

    if len(scores) > K_rec and K_rec > 0:
        top_idx = np.argpartition(-scores, K_rec)[:K_rec]
        top_idx = top_idx[np.argsort(-scores[top_idx])]
    elif K_rec > 0:
        top_idx = np.argsort(-scores)
    else:
        top_idx = np.array([], dtype=int)

    sel_i = cand_i[top_idx]
    sel_j = cand_j[top_idx]

    # ── Fase 4a: Orientación ─────────────────────────────────────
    X_t = X_coa[:-1]   # (T_COA-1, N')
    X_t1 = X_coa[1:]   # (T_COA-1, N')
    X_t_c = X_t - np.mean(X_t, axis=0, keepdims=True)
    X_t1_c = X_t1 - np.mean(X_t1, axis=0, keepdims=True)
    std_t = np.std(X_t, axis=0) + 1e-30
    std_t1 = np.std(X_t1, axis=0) + 1e-30

    cov_ij = np.mean(X_t_c[:, sel_i] * X_t1_c[:, sel_j], axis=0)
    cov_ji = np.mean(X_t_c[:, sel_j] * X_t1_c[:, sel_i], axis=0)
    rho_ij = cov_ij / (std_t[sel_i] * std_t1[sel_j])
    rho_ji = cov_ji / (std_t[sel_j] * std_t1[sel_i])

    orient_fwd = rho_ij > rho_ji
    rows = np.where(orient_fwd, sel_i, sel_j)
    cols = np.where(orient_fwd, sel_j, sel_i)

    # ── Fase 4b: Pesos ──────────────────────────────────────────
    xis = rng.uniform(0.5, 1.0, size=len(sel_i))
    weights = GAMMA * C[sel_i, sel_j] * xis

    # Construir W reparado
    W_add = np.zeros((N_prime, N_prime), dtype=np.float64)
    if len(rows) > 0:
        for idx in range(len(rows)):
            W_add[rows[idx], cols[idx]] = weights[idx]

    W_rep_d = W_d + W_add
    W_rep_sp = sp.csr_matrix(W_rep_d)

    # ── Reescalado espectral ─────────────────────────────────────
    W_rep_sp, rho_after = rescale_spectral(W_rep_sp, RHO_TARGET)
    t_rep = time.perf_counter() - t0

    # Re-ejecutar con W reparado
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


# ═══════════════════════════════════════════════════════════════════
# BUCLE EXPERIMENTAL
# ═══════════════════════════════════════════════════════════════════

MECH_FUNCS = {
    "SR": mechanism_sr,
    "RAFT": mechanism_raft,
    "ENS": mechanism_ens,
    "CAO": mechanism_cao,
    "ALE": mechanism_ale,
    "ANA": mechanism_ana,
}


def run_experiment():
    """Ejecuta el experimento completo y genera CSVs."""
    os.makedirs(OUT_DIR, exist_ok=True)

    seeds = list(range(1001, 1001 + N_SEEDS))
    total_runs = len(TASKS) * len(MECHANISMS) * len(seeds)

    results = []
    run_count = 0
    t_global_start = time.perf_counter()

    # Modelo de ejemplo para guardar
    example_model = None

    for task in TASKS:
        U, Y = load_task(task)
        K_in = U.shape[1]
        L = Y.shape[1]
        Y_train_seg = Y[TRAIN_START:TRAIN_END]
        Y_test_seg = Y[TEST_START:TEST_END]

        for seed in seeds:
            # ── Construir reservorio sano (idéntico para los 6 mecanismos) ──
            W, W_in, build_rng = build_reservoir(seed, K_in)

            # Estado inicial seeded con el run seed
            init_rng = np.random.default_rng(seed)
            x0_init = init_rng.uniform(-0.5, 0.5, N)

            # ── Reservorio sano: ejecutar washout + train + test ──
            X_full = run_reservoir(W, W_in, U, ALPHA, x0=x0_init)
            X_train_healthy = X_full[TRAIN_START:TRAIN_END]
            X_test_healthy = X_full[TEST_START:TEST_END]

            # NRMSE pre (sano)
            Wout_healthy = ridge_fit(X_train_healthy, Y_train_seg, BETA_RIDGE)
            Y_pred_healthy = X_test_healthy @ Wout_healthy.T
            nrmse_pre = nrmse(Y_test_seg, Y_pred_healthy)

            # ── Daño (mismo para los 6 mecanismos) ──
            W_prime, Win_prime, alive, N_prime, E_prime, K_rec = \
                apply_damage(W, W_in, seed)

            # ── Ejecutar reservorio DAÑADO para obtener estados base ──
            # Estado inicial de las neuronas supervivientes
            x0_dam = x0_init[alive]
            X_dam_full = run_reservoir(W_prime, Win_prime, U, ALPHA, x0=x0_dam)
            X_dam_train = X_dam_full[TRAIN_START:TRAIN_END]
            X_dam_test = X_dam_full[TEST_START:TEST_END]

            # Estados pre-daño de neuronas supervivientes (para ANA/RAFT)
            # Son los estados del reservorio SANO restringidos a neuronas vivas
            X_pre_train = X_train_healthy[:, alive]
            X_pre_full = X_full[:TRAIN_END, :][:, alive]

            for mech in MECHANISMS:
                run_count += 1
                t_run = time.perf_counter()

                result = MECH_FUNCS[mech](
                    W_prime=W_prime,
                    Win_prime=Win_prime,
                    X_train=X_dam_train,
                    Y_train=Y_train_seg,
                    X_test=X_dam_test,
                    Y_test=Y_test_seg,
                    alive=alive,
                    N_prime=N_prime,
                    E_prime=E_prime,
                    K_rec=K_rec,
                    nrmse_pre=nrmse_pre,
                    seed=seed,
                    U_full=U,
                    Y_full=Y,
                    W_full=W,
                    X_pre_train=X_pre_train,
                    X_pre_full=X_pre_full,
                    Wout_healthy=Wout_healthy,
                )

                elapsed_run = time.perf_counter() - t_run

                row = {
                    "tarea": task,
                    "mecanismo": mech,
                    "semilla": seed,
                    "N_prima": N_prime,
                    "E_prima": E_prime,
                    "K_rec": K_rec,
                    "NRMSE_pre": f"{nrmse_pre:.6f}",
                    "NRMSE_post": f"{result['NRMSE_post']:.6f}",
                    "tau_rec": result["tau_rec"],
                    "t_rep_seg": f"{result['t_rep_seg']:.4f}",
                    "rho_after": f"{result['rho_after']:.6f}",
                    "neuronas_aisladas": result["neuronas_aisladas"],
                    "memoria_neuronas": result["memoria_neuronas"],
                }
                results.append(row)

                # Guardar modelo de ejemplo (seed 1001, narma10, ANA)
                if task == "narma10" and mech == "ANA" and seed == 1001:
                    example_model = {
                        "W_repaired": result["W_rep"].toarray()
                            if sp.issparse(result["W_rep"])
                            else result["W_rep"],
                        "Wout": result["Wout"],
                        "K_rec": K_rec,
                        "mask_alive": alive,
                    }

                elapsed_total = time.perf_counter() - t_global_start
                print(f"  [{run_count:3d}/{total_runs}] "
                      f"{task:12s} | {mech:4s} | seed {seed} | "
                      f"NRMSE_post={result['NRMSE_post']:.4f} | "
                      f"tau={result['tau_rec']:2d} | "
                      f"t_rep={result['t_rep_seg']:.3f}s | "
                      f"run {elapsed_run:.1f}s | "
                      f"total {elapsed_total:.0f}s", flush=True)

            # Liberar estados para ahorrar memoria
            del X_full, X_dam_full, X_train_healthy, X_test_healthy
            del X_dam_train, X_dam_test, X_pre_train, X_pre_full

    # ── Escribir resultados ──────────────────────────────────────
    csv_path = os.path.join(OUT_DIR, "resultados_experimento.csv")
    fieldnames = ["tarea", "mecanismo", "semilla", "N_prima", "E_prima",
                  "K_rec", "NRMSE_pre", "NRMSE_post", "tau_rec", "t_rep_seg",
                  "rho_after", "neuronas_aisladas", "memoria_neuronas"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
    print(f"\n[OK] {csv_path} ({len(results)} filas)")

    # ── Resumen agregado ─────────────────────────────────────────
    summary_rows = []
    for task in TASKS:
        for mech in MECHANISMS:
            subset = [r for r in results
                      if r["tarea"] == task and r["mecanismo"] == mech]
            if not subset:
                continue
            nrmse_posts = [float(r["NRMSE_post"]) for r in subset]
            taus = [int(r["tau_rec"]) for r in subset]
            treps = [float(r["t_rep_seg"]) for r in subset]
            summary_rows.append({
                "tarea": task,
                "mecanismo": mech,
                "mean_NRMSE_post": f"{np.mean(nrmse_posts):.6f}",
                "median_NRMSE_post": f"{np.median(nrmse_posts):.6f}",
                "mean_tau_rec": f"{np.mean(taus):.2f}",
                "mean_t_rep_seg": f"{np.mean(treps):.4f}",
            })

    summary_path = os.path.join(OUT_DIR, "resumen_por_mecanismo.csv")
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "tarea", "mecanismo", "mean_NRMSE_post", "median_NRMSE_post",
            "mean_tau_rec", "mean_t_rep_seg"])
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f"[OK] {summary_path} ({len(summary_rows)} filas)")

    # ── Modelo de ejemplo ────────────────────────────────────────
    if example_model is not None:
        model_path = os.path.join(OUT_DIR, "modelo_esn.npz")
        np.savez_compressed(model_path,
                            W_repaired=example_model["W_repaired"],
                            Wout=example_model["Wout"],
                            K_rec=example_model["K_rec"],
                            mask_alive=example_model["mask_alive"])
        print(f"[OK] {model_path}")

    # ── Resumen en consola ───────────────────────────────────────
    t_total = time.perf_counter() - t_global_start
    print(f"\n{'='*70}")
    print(f"TOTAL: {total_runs} corridas en {t_total:.1f}s "
          f"({t_total/60:.1f} min)")
    print(f"{'='*70}")

    print(f"\n{'Tarea':<14s} {'Mech':<6s} {'mean NRMSE_post':>16s} "
          f"{'mean τ_rec':>10s} {'mean t_rep':>10s}")
    print("-" * 60)
    for sr in summary_rows:
        print(f"{sr['tarea']:<14s} {sr['mecanismo']:<6s} "
              f"{sr['mean_NRMSE_post']:>16s} "
              f"{sr['mean_tau_rec']:>10s} "
              f"{sr['mean_t_rep_seg']:>10s}")


if __name__ == "__main__":
    run_experiment()

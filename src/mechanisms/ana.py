# -*- coding: utf-8 -*-
"""ana.py — Mecanismo ANA (Anastomosis fúngica, propuesto)."""

import time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.csgraph as csg

try:
    from ..esn_core import run_reservoir, ridge_fit, rescale_spectral, ALPHA, BETA_RIDGE, RHO_TARGET
except ImportError:
    from esn_core import run_reservoir, ridge_fit, rescale_spectral, ALPHA, BETA_RIDGE, RHO_TARGET
try:
    from ..metrics import compute_tau_rls, nrmse
except ImportError:
    from metrics import compute_tau_rls, nrmse


# Constantes ANA (valores por defecto)
T_COA = 500
TRAIN_START = 2000
TRAIN_END = 7000
TEST_START = 7000
TEST_END = 10000


def mechanism_ana(W_prime, Win_prime, X_train, Y_train, X_test, Y_test,
                  alive, N_prime, E_prime, K_rec, nrmse_pre,
                  seed, U_full, X_pre_full,
                  lambda_ana=0.5, gamma=0.5, coa_mode="standard",
                  candidate_mode="all", budget_scale=1.0,
                  select_mode="informed", **kw):
    """ANA — Anastomosis fúngica (propuesto).

    Args:
        lambda_ana: Peso del costo topológico (default: 0.5)
        gamma: Escala de los pesos de aristas nuevas (default: 0.5)
        coa_mode: Modo de cálculo de coactividad (default: "standard")
            - "standard": C = corrcoef(X_coa) — comportamiento original
            - "referenced": Sustrae promedio instantáneo (common-average referencing)
            - "decorrelated": Sustrae regresión lineal contra input u(t)
            - "partial": Correlación parcial vía matriz de precisión regularizada
        candidate_mode: Criterio de candidatos (default: "all")
            - "all": Todos los pares de supervivientes — comportamiento original
            - "mediated": Solo pares mediados por una neurona muerta
              (existían aristas i-k y k-j en el grafo original, k eliminado);
              si hay menos candidatos que el presupuesto, se rellena con los
              mejores pares estándar restantes (se reporta el relleno)
        budget_scale: Escala del presupuesto de aristas (default: 1.0)
            k_rec_used = max(1, round(K_rec * budget_scale))
    """
    rng = np.random.default_rng(seed + 7000)

    t0 = time.perf_counter()

    # ── Fase 1: Coactividad ──────────────────────────────────────
    # Últimos T_COA estados pre-daño de las neuronas SUPERVIVIENTES
    X_coa = X_pre_full[-T_COA:]  # (T_COA, N')

    # Aplicar el modo de coactividad seleccionado
    if coa_mode == "standard":
        # Comportamiento original — debe ser bit-idéntico
        C = np.corrcoef(X_coa, rowvar=False)  # (N', N')

    elif coa_mode == "referenced":
        # Common-average referencing: sustrae el promedio instantáneo
        X_ref = X_coa - np.mean(X_coa, axis=1, keepdims=True)
        C = np.corrcoef(X_ref, rowvar=False)

    elif coa_mode == "decorrelated":
        # Input decorrelation: sustrae regresión lineal contra u(t)
        # Extraer el input correspondiente al mismo segmento de tiempo
        U_coa = U_full[TRAIN_END - T_COA:TRAIN_END]  # (T_COA, K_in)

        # Para cada neurona superviviente, ajustar x(t) ~ a + b*u(t) y usar residuos
        X_res = np.zeros_like(X_coa)
        for j in range(N_prime):
            x_j = X_coa[:, j]
            # Diseño: [1, u(t)] — usamos la primera dimensión del input
            # (asumiendo que el driver principal es u[:,0])
            u_t = U_coa[:, 0]
            design = np.column_stack([np.ones(T_COA), u_t])
            # Regresión lineal: x_j = a + b*u_t + residuo
            coeffs, _, _, _ = np.linalg.lstsq(design, x_j, rcond=None)
            x_j_pred = design @ coeffs
            X_res[:, j] = x_j - x_j_pred

        C = np.corrcoef(X_res, rowvar=False)

    elif coa_mode == "partial":
        # Correlación parcial vía matriz de precisión regularizada.
        # Elimina TODA la estructura lineal compartida (no solo la media):
        # condiciona cada par sobre todas las demás neuronas.
        Sigma = np.cov(X_coa, rowvar=False)  # (N', N')
        eps = 1e-2 * float(np.mean(np.diag(Sigma)))
        Sigma_reg = Sigma + eps * np.eye(N_prime)
        try:
            P = np.linalg.inv(Sigma_reg)
        except np.linalg.LinAlgError:
            P = np.linalg.pinv(Sigma_reg)
        d = np.sqrt(np.maximum(np.diag(P), 1e-300))
        C = -P / np.outer(d, d)          # correlación parcial con signo
        np.fill_diagonal(C, 1.0)

    else:
        raise ValueError(f"coa_mode desconocido: {coa_mode}")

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

    k_rec_used = max(1, int(round(K_rec * budget_scale))) if K_rec > 0 else 0

    if select_mode == "anti":
        # Hipótesis anti-redundante: maximizar coactividad = maximizar
        # redundancia; preferir pares de BAJA coactividad y cercanos
        scores = (1.0 - np.abs(C[cand_i, cand_j])) * np.exp(
            -lambda_ana * dist[cand_i, cand_j])
    else:
        scores = np.abs(C[cand_i, cand_j]) * np.exp(
            -lambda_ana * dist[cand_i, cand_j])

    k_rec_used = max(1, int(round(K_rec * budget_scale))) if K_rec > 0 else 0

    n_cand_mediados = -1  # solo informativo en candidate_mode="mediated"
    n_relleno = -1

    if candidate_mode == "mediated":
        W_full = kw.get("W_full")
        if W_full is None:
            raise ValueError(
                "candidate_mode='mediated' requiere W_full en kw")
        W_full_d = W_full.toarray() if sp.issparse(W_full) else np.asarray(W_full)
        A0_undir = (W_full_d != 0) | (W_full_d.T != 0)  # grafo original no dirigido
        alive_mask = np.asarray(alive, dtype=bool)
        pos_of = np.cumsum(alive_mask) - 1  # índice superviviente de cada vivo
        dead_idx = np.where(~alive_mask)[0]

        # M[a, b] = True si el par (a, b) de supervivientes compartía
        # una neurona muerta k con aristas a-k y b-k en el grafo original
        M = np.zeros((N_prime, N_prime), dtype=bool)
        for k in dead_idx:
            nb_full = np.where(A0_undir[:, k] & alive_mask)[0]
            if len(nb_full) >= 2:
                nb_surv = pos_of[nb_full]
                M[np.ix_(nb_surv, nb_surv)] = True
        M &= ~np.eye(N_prime, dtype=bool)

        med_mask = M[cand_i, cand_j]
        order = np.argsort(-scores)
        med_order = order[med_mask[order]]
        chosen = med_order[:k_rec_used]
        n_cand_mediados = int(med_mask.sum())
        n_relleno = 0
        if len(chosen) < k_rec_used:
            rest = order[~med_mask[order]]
            extra = rest[:k_rec_used - len(chosen)]
            n_relleno = len(extra)
            chosen = np.concatenate([chosen, extra])
        top_idx = chosen

    elif len(scores) > k_rec_used and k_rec_used > 0:
        top_idx = np.argpartition(-scores, k_rec_used)[:k_rec_used]
        top_idx = top_idx[np.argsort(-scores[top_idx])]
    elif k_rec_used > 0:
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
    weights = gamma * C[sel_i, sel_j] * xis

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

    result = {
        "W_rep": W_rep_sp,
        "Wout": Wout,
        "NRMSE_post": nrmse_post,
        "tau_rec": tau_rec,
        "t_rep_seg": t_rep,
        "rho_after": rho_after,
        "neuronas_aisladas": 0,
        "memoria_neuronas": N_prime,
        "k_rec_used": k_rec_used,
    }
    if candidate_mode == "mediated":
        result["n_cand_mediados"] = n_cand_mediados
        result["n_relleno"] = n_relleno
    return result

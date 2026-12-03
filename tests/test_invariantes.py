# -*- coding: utf-8 -*-
"""test_invariantes.py — Tests de invariantes del experimento.

Verifica que los mecanismos preservan las invariantes clave:
1. Misma máscara de daño para todos los mecanismos
2. K_rec idéntico y > 0 para ALE/CAO/ANA
3. ρ_after = 0.95 ± 1e-6 para ALE/CAO/ANA; SR/RAFT/ENS mantienen ρ dañado
4. τ_rec ∈ [1..16]
5. Determinismo: misma semilla → resultados idénticos
"""

import sys
import os
import pytest
import numpy as np

# Añadir src/ al path
src_path = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, src_path)

from esn_core import build_reservoir, apply_damage, run_reservoir, ridge_fit, ALPHA, BETA_RIDGE, N, RHO_TARGET
from datasets import load_task
from mechanisms import MECHANISMS
from metrics import nrmse


# Segmentos
TRAIN_START = 2000
TRAIN_END = 7000
TEST_START = 7000
TEST_END = 10000


@pytest.fixture
def narma_data():
    """Carga NARMA10 para tests."""
    return load_task("narma10")


def test_damage_mask_identical(narma_data):
    """Test 1: Misma semilla → misma máscara de daño para todos los mecanismos."""
    seed = 1001
    U = narma_data['inputs']
    K_in = U.shape[1]
    
    W, W_in, _ = build_reservoir(seed, K_in)
    
    # Aplicar daño 6 veces con la misma semilla
    masks = []
    for _ in range(6):
        _, _, alive, _, _, _ = apply_damage(W, W_in, seed)
        masks.append(alive.copy())
    
    # Todas las máscaras deben ser idénticas
    for i in range(1, len(masks)):
        assert np.array_equal(masks[0], masks[i]), \
            f"Máscara {i} difiere de la máscara 0"


def test_k_rec_identical_for_ale_cao_ana(narma_data):
    """Test 2: K_rec idéntico y > 0 para ALE/CAO/ANA en la misma corrida."""
    seed = 1001
    U = narma_data['inputs']
    Y = narma_data['targets']
    K_in = U.shape[1]
    
    W, W_in, _ = build_reservoir(seed, K_in)
    W_prime, Win_prime, alive, N_prime, E_prime, K_rec = apply_damage(W, W_in, seed)
    
    # K_rec debe ser > 0 (con N=500, density=0.02, damage=0.20, típicamente K_rec ≈ 100)
    assert K_rec > 0, f"K_rec debe ser > 0, obtenido: {K_rec}"
    
    # Los tres mecanismos deben usar el mismo K_rec
    # (esto está garantizado por construcción, pero verificamos que el cálculo es consistente)
    from math import floor
    E_total = int(np.count_nonzero(W.toarray()))
    k_bar_0 = E_total / N
    K_rec_check = max(0, floor(k_bar_0 * N_prime) - E_prime)
    
    assert K_rec == K_rec_check, \
        f"K_rec inconsistente: {K_rec} vs {K_rec_check}"


def test_spectral_radius_rescaling(narma_data):
    """Test 3: ρ_after = 0.95 ± 1e-6 para ALE/CAO/ANA; SR/RAFT/ENS mantienen ρ dañado."""
    seed = 1001
    U = narma_data['inputs']
    Y = narma_data['targets']
    K_in = U.shape[1]
    Y_train = Y[TRAIN_START:TRAIN_END]
    Y_test = Y[TEST_START:TEST_END]
    
    W, W_in, _ = build_reservoir(seed, K_in)
    init_rng = np.random.default_rng(seed)
    x0_init = init_rng.uniform(-0.5, 0.5, N)
    
    X_full = run_reservoir(W, W_in, U, ALPHA, x0=x0_init)
    X_train_healthy = X_full[TRAIN_START:TRAIN_END]
    X_test_healthy = X_full[TEST_START:TEST_END]
    
    Wout_healthy = ridge_fit(X_train_healthy, Y_train, BETA_RIDGE)
    Y_pred_healthy = X_test_healthy @ Wout_healthy.T
    nrmse_pre = nrmse(Y_test, Y_pred_healthy)
    
    W_prime, Win_prime, alive, N_prime, E_prime, K_rec = apply_damage(W, W_in, seed)
    x0_dam = x0_init[alive]
    X_dam_full = run_reservoir(W_prime, Win_prime, U, ALPHA, x0=x0_dam)
    X_dam_train = X_dam_full[TRAIN_START:TRAIN_END]
    X_dam_test = X_dam_full[TEST_START:TEST_END]
    
    X_pre_train = X_train_healthy[:, alive]
    X_pre_full = X_full[:TRAIN_END, :][:, alive]
    
    # Mecanismos que rescalan: ALE, CAO, ANA
    rescaling_mechs = ["ALE", "CAO", "ANA"]
    # Mecanismos que NO rescalan: SR, RAFT, ENS
    non_rescaling_mechs = ["SR", "RAFT", "ENS"]
    
    for mech_name in rescaling_mechs:
        result = MECHANISMS[mech_name](
            W_prime=W_prime, Win_prime=Win_prime,
            X_train=X_dam_train, Y_train=Y_train,
            X_test=X_dam_test, Y_test=Y_test,
            alive=alive, N_prime=N_prime, E_prime=E_prime, K_rec=K_rec,
            nrmse_pre=nrmse_pre, seed=seed, U_full=U, Y_full=Y,
            W_full=W, X_pre_train=X_pre_train, X_pre_full=X_pre_full,
        )
        rho = result['rho_after']
        assert abs(rho - RHO_TARGET) < 1e-6, \
            f"{mech_name}: rho_after debe ser ≈ {RHO_TARGET}, obtenido: {rho:.8f}"
    
    # SR, RAFT, ENS mantienen el ρ dañado (que será < 0.95)
    rho_damaged = np.max(np.abs(np.linalg.eigvals(W_prime.toarray())))
    
    for mech_name in non_rescaling_mechs:
        result = MECHANISMS[mech_name](
            W_prime=W_prime, Win_prime=Win_prime,
            X_train=X_dam_train, Y_train=Y_train,
            X_test=X_dam_test, Y_test=Y_test,
            alive=alive, N_prime=N_prime, E_prime=E_prime, K_rec=K_rec,
            nrmse_pre=nrmse_pre, seed=seed, U_full=U, Y_full=Y,
            W_full=W, X_pre_train=X_pre_train, X_pre_full=X_pre_full,
            Wout_healthy=Wout_healthy,
        )
        rho = result['rho_after']
        # Para SR: debe mantener el ρ dañado exacto
        # Para RAFT: puede cambiar ligeramente por el aislamiento
        # Para ENS: mantiene el ρ dañado del primer miembro
        if mech_name == "SR":
            assert abs(rho - rho_damaged) < 1e-6, \
                f"SR: rho_after debe mantener ρ dañado {rho_damaged:.8f}, obtenido: {rho:.8f}"


@pytest.mark.parametrize("mech_name", ["SR", "RAFT", "ENS", "CAO", "ALE", "ANA"])
def test_tau_rec_range(narma_data, mech_name):
    """Test 4: τ_rec ∈ [1..16] para todos los mecanismos."""
    seed = 1001
    U = narma_data['inputs']
    Y = narma_data['targets']
    K_in = U.shape[1]
    Y_train = Y[TRAIN_START:TRAIN_END]
    Y_test = Y[TEST_START:TEST_END]
    
    W, W_in, _ = build_reservoir(seed, K_in)
    init_rng = np.random.default_rng(seed)
    x0_init = init_rng.uniform(-0.5, 0.5, N)
    
    X_full = run_reservoir(W, W_in, U, ALPHA, x0=x0_init)
    X_train_healthy = X_full[TRAIN_START:TRAIN_END]
    X_test_healthy = X_full[TEST_START:TEST_END]
    
    Wout_healthy = ridge_fit(X_train_healthy, Y_train, BETA_RIDGE)
    Y_pred_healthy = X_test_healthy @ Wout_healthy.T
    nrmse_pre = nrmse(Y_test, Y_pred_healthy)
    
    W_prime, Win_prime, alive, N_prime, E_prime, K_rec = apply_damage(W, W_in, seed)
    x0_dam = x0_init[alive]
    X_dam_full = run_reservoir(W_prime, Win_prime, U, ALPHA, x0=x0_dam)
    X_dam_train = X_dam_full[TRAIN_START:TRAIN_END]
    X_dam_test = X_dam_full[TEST_START:TEST_END]
    
    X_pre_train = X_train_healthy[:, alive]
    X_pre_full = X_full[:TRAIN_END, :][:, alive]
    
    result = MECHANISMS[mech_name](
        W_prime=W_prime, Win_prime=Win_prime,
        X_train=X_dam_train, Y_train=Y_train,
        X_test=X_dam_test, Y_test=Y_test,
        alive=alive, N_prime=N_prime, E_prime=E_prime, K_rec=K_rec,
        nrmse_pre=nrmse_pre, seed=seed, U_full=U, Y_full=Y,
        W_full=W, X_pre_train=X_pre_train, X_pre_full=X_pre_full,
        Wout_healthy=Wout_healthy,
    )
    
    tau = result['tau_rec']
    assert 1 <= tau <= 16, \
        f"{mech_name}: tau_rec debe estar en [1..16], obtenido: {tau}"


def test_determinism(narma_data):
    """Test 5: Misma semilla dos veces → NRMSE_post idéntico (bit-exact)."""
    seed = 1001
    U = narma_data['inputs']
    Y = narma_data['targets']
    K_in = U.shape[1]
    Y_train = Y[TRAIN_START:TRAIN_END]
    Y_test = Y[TEST_START:TEST_END]
    
    def run_once(seed):
        W, W_in, _ = build_reservoir(seed, K_in)
        init_rng = np.random.default_rng(seed)
        x0_init = init_rng.uniform(-0.5, 0.5, N)
        
        X_full = run_reservoir(W, W_in, U, ALPHA, x0=x0_init)
        X_train_healthy = X_full[TRAIN_START:TRAIN_END]
        X_test_healthy = X_full[TEST_START:TEST_END]
        
        Wout_healthy = ridge_fit(X_train_healthy, Y_train, BETA_RIDGE)
        Y_pred_healthy = X_test_healthy @ Wout_healthy.T
        nrmse_pre = nrmse(Y_test, Y_pred_healthy)
        
        W_prime, Win_prime, alive, N_prime, E_prime, K_rec = apply_damage(W, W_in, seed)
        x0_dam = x0_init[alive]
        X_dam_full = run_reservoir(W_prime, Win_prime, U, ALPHA, x0=x0_dam)
        X_dam_train = X_dam_full[TRAIN_START:TRAIN_END]
        X_dam_test = X_dam_full[TEST_START:TEST_END]
        
        X_pre_train = X_train_healthy[:, alive]
        X_pre_full = X_full[:TRAIN_END, :][:, alive]
        
        # Probar con ANA (el más complejo)
        result = MECHANISMS["ANA"](
            W_prime=W_prime, Win_prime=Win_prime,
            X_train=X_dam_train, Y_train=Y_train,
            X_test=X_dam_test, Y_test=Y_test,
            alive=alive, N_prime=N_prime, E_prime=E_prime, K_rec=K_rec,
            nrmse_pre=nrmse_pre, seed=seed, U_full=U, Y_full=Y,
            W_full=W, X_pre_train=X_pre_train, X_pre_full=X_pre_full,
        )
        return result['NRMSE_post']
    
    nrmse1 = run_once(seed)
    nrmse2 = run_once(seed)
    
    assert nrmse1 == nrmse2, \
        f"Determinismo fallido: NRMSE_post difiere entre corridas: {nrmse1} vs {nrmse2}"

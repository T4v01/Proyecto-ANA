# -*- coding: utf-8 -*-
"""simulacion_clase.py — Simulación interactiva del pipeline ESN para presentación en clase.

Ejecutar desde experimentacion/ con:
    PYTHONPATH=src venv/bin/python -m src.simulacion_clase [--tarea mackeyglass] [--danio 0.20] [--semilla 1001] [--sin-gif]

Genera 6 figuras PNG (una por etapa) y un GIF animado que muestra cómo funciona el sistema:
  1. DATOS — carga y segmentación del dataset
  2. MODELO — arquitectura del reservorio (topología, distribución de grados)
  3. SEÑAL — dinámica de los estados y predicción sana
  4. DAÑO — impacto de la eliminación de neuronas
  5. REPARACIÓN (ANA) — coactividad y reconstrucción topológica
  6. RESULTADO — comparación completa de las predicciones
"""

import os
import sys
import time
import argparse
import hashlib

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import scipy.sparse as sp

try:
    from PIL import Image
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from esn_core import (N, ALPHA, BETA_RIDGE, RHO_TARGET,
                      build_reservoir, run_reservoir, ridge_fit, apply_damage,
                      compute_rho, rescale_spectral)
from datasets import load_task
from metrics import nrmse
from mechanisms import MECHANISMS

# Constantes del pipeline
TRAIN_START, TRAIN_END = 2000, 7000
TEST_START, TEST_END = 7000, 10000
T_COA = 500

# Colores consistentes
COLOR_OBJETIVO = "#212121"
COLOR_SANO = "#1565C0"
COLOR_DANADO = "#9E9E9E"
COLOR_REPARADO = "#2E7D32"


def print_banner(stage, total, title):
    """Imprime un banner visual para cada etapa."""
    sep = "═" * 60
    print(f"\n{sep}")
    print(f" ETAPA {stage}/{total} · {title}")
    print(f"{sep}")


def compute_participation_ratio(X):
    """Calcula el rango efectivo (participation ratio) de la matriz de estados.
    
    PR = (Σλ)² / Σλ²  donde λ son los valores singulares de X.
    """
    if X.shape[0] < X.shape[1]:
        # Más neuronas que pasos: usar SVD truncada
        s = np.linalg.svd(X, compute_uv=False)
    else:
        # Calcular vía matriz de covarianza
        C = X.T @ X / X.shape[0]
        eigvals = np.linalg.eigvalsh(C)
        eigvals = eigvals[eigvals > 1e-12]
        s = np.sqrt(eigvals * X.shape[0])
    
    if len(s) == 0:
        return 0.0
    return float((s.sum() ** 2) / (s ** 2).sum())


def etapa1_datos(task_name, seed, out_dir):
    """ETAPA 1: Cargar datos y visualizar segmentación."""
    print_banner(1, 6, "CARGA Y SEGMENTACIÓN DE DATOS")
    
    dataset = load_task(task_name)
    U, Y = dataset["inputs"], dataset["targets"]
    T_total = len(U)
    
    # Hash SHA-256 del dataset completo
    data_bytes = np.concatenate([U.ravel(), Y.ravel()]).tobytes()
    sha = hashlib.sha256(data_bytes).hexdigest()[:16]
    
    print(f"  → Dataset: {task_name}")
    print(f"  → SHA-256: {sha}...")
    print(f"  → Dimensiones: T={T_total}, K_in={U.shape[1]}, L={Y.shape[1]}")
    print(f"  → Washout: 0–{TRAIN_START}, Train: {TRAIN_START}–{TRAIN_END}, Test: {TEST_START}–{TEST_END}")
    
    # Visualización
    fig = plt.figure(figsize=(14, 6))
    gs = GridSpec(2, 1, height_ratios=[1, 1], hspace=0.3)
    
    t = np.arange(T_total)
    
    # Input u(t)
    ax1 = fig.add_subplot(gs[0])
    ax1.plot(t, U[:, 0], lw=0.6, color=COLOR_SANO, alpha=0.8)
    ax1.axvspan(0, TRAIN_START, alpha=0.15, color="gray", label="washout")
    ax1.axvspan(TRAIN_START, TRAIN_END, alpha=0.15, color="#FFC107", label="entrenamiento")
    ax1.axvspan(TRAIN_END, TEST_END, alpha=0.15, color="#8BC34A", label="prueba")
    ax1.set_title(f"Señal de entrada u(t) — {task_name} (semilla {seed})", fontsize=10, fontweight="bold")
    ax1.set_ylabel("u(t)", fontsize=9)
    ax1.legend(fontsize=7, loc="upper right")
    ax1.grid(alpha=0.25)
    
    # Target y(t)
    ax2 = fig.add_subplot(gs[1])
    ax2.plot(t, Y[:, -1], lw=0.6, color=COLOR_OBJETIVO, alpha=0.8)
    ax2.axvspan(0, TRAIN_START, alpha=0.15, color="gray")
    ax2.axvspan(TRAIN_START, TRAIN_END, alpha=0.15, color="#FFC107")
    ax2.axvspan(TRAIN_END, TEST_END, alpha=0.15, color="#8BC34A")
    ax2.set_title("Señal objetivo y(t) — lo que el ESN debe aprender a predecir", fontsize=10, fontweight="bold")
    ax2.set_xlabel("paso temporal t", fontsize=9)
    ax2.set_ylabel("y(t)", fontsize=9)
    ax2.grid(alpha=0.25)
    
    path = os.path.join(out_dir, "etapa1_datos.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    
    print(f"  ✓ Figura guardada: {path}")
    return dataset


def etapa2_modelo(seed, K_in, out_dir):
    """ETAPA 2: Construcción del reservorio."""
    print_banner(2, 6, "CONSTRUCCIÓN DEL RESERVORIO")
    
    W, W_in, _ = build_reservoir(seed, K_in)
    rho = compute_rho(W)
    E = W.nnz
    
    print(f"  → {N} neuronas recurrentes")
    print(f"  → {E} aristas (densidad 2 %)")
    print(f"  → Radio espectral ρ = {rho:.4f} (objetivo: {RHO_TARGET})")
    print(f"  → Pesos W ~ U(−0.5, 0.5) escalados")
    print(f"  → Pesos de entrada W_in ~ U(−0.1, 0.1)")
    print(f"  → Estos pesos son FIJOS — no se entrenan, solo la capa de salida")
    
    # Visualización
    fig = plt.figure(figsize=(14, 6))
    gs = GridSpec(1, 2, wspace=0.3)
    
    # Spy plot de la matriz W
    ax1 = fig.add_subplot(gs[0])
    W_dense = W.toarray()
    ax1.spy(W, markersize=0.3, color=COLOR_SANO, alpha=0.6)
    ax1.set_title(f"Topología del reservorio W ({N}×{N}, {E} aristas)\n" +
                  f"Radio espectral ρ={rho:.3f}, fuga α={ALPHA}",
                  fontsize=9, fontweight="bold")
    ax1.set_xlabel("neurona j", fontsize=8)
    ax1.set_ylabel("neurona i", fontsize=8)
    
    # Histograma de grados
    ax2 = fig.add_subplot(gs[1])
    degrees_out = np.diff(W.indptr)  # grado de salida
    degrees_in = np.bincount(W.indices, minlength=N)  # grado de entrada
    degrees_total = degrees_out + degrees_in
    
    ax2.hist(degrees_total, bins=30, color=COLOR_SANO, alpha=0.7, edgecolor="black")
    ax2.axvline(degrees_total.mean(), color="red", linestyle="--", linewidth=1.5,
                label=f"media = {degrees_total.mean():.1f}")
    ax2.set_title("Distribución de grados (entrada + salida)", fontsize=9, fontweight="bold")
    ax2.set_xlabel("grado total", fontsize=8)
    ax2.set_ylabel("frecuencia", fontsize=8)
    ax2.legend(fontsize=7)
    ax2.grid(alpha=0.25)
    
    path = os.path.join(out_dir, "etapa2_modelo.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    
    print(f"  ✓ Figura guardada: {path}")
    return W, W_in


def etapa3_senal(W, W_in, U, Y, seed, out_dir):
    """ETAPA 3: Ejecución del reservorio sano."""
    print_banner(3, 6, "LA SEÑAL ATRAVIESA EL RESERVORIO")
    
    print(f"  → {len(U)} pasos temporales...")
    print(f"  → estado x(t) evoluciona: x(t+1) = (1−α)·x(t) + α·tanh(W·x(t) + W_in·u(t))")
    print(f"  → el reservorio 'procesa' sin entrenarse: sus pesos son FIJOS")
    
    # Estado inicial
    init_rng = np.random.default_rng(seed)
    x0 = init_rng.uniform(-0.5, 0.5, N)
    
    # Ejecutar
    t0 = time.perf_counter()
    X_full = run_reservoir(W, W_in, U, ALPHA, x0=x0)
    t_run = time.perf_counter() - t0
    
    # Rango efectivo
    pr = compute_participation_ratio(X_full[:800])
    print(f"  → rango efectivo de los estados: {pr:.1f} de {N}   (participación espectral)")
    print(f"  → tiempo de ejecución: {t_run:.3f} s")
    
    # Entrenar capa de salida
    X_train = X_full[TRAIN_START:TRAIN_END]
    X_test = X_full[TEST_START:TEST_END]
    Y_train = Y[TRAIN_START:TRAIN_END]
    Y_test = Y[TEST_START:TEST_END]
    
    Wout = ridge_fit(X_train, Y_train, BETA_RIDGE)
    Y_pred = X_test @ Wout.T
    nrmse_sano = nrmse(Y_test, Y_pred)
    
    print(f"  → Entrenamiento: regresión Ridge sobre {len(X_train)} pasos")
    print(f"  → NRMSE en prueba (sano): {nrmse_sano:.4f}")
    
    # Visualización
    fig = plt.figure(figsize=(14, 8))
    gs = GridSpec(2, 1, height_ratios=[1.2, 1], hspace=0.35)
    
    # Heatmap de actividad
    ax1 = fig.add_subplot(gs[0])
    X_vis = X_full[:800].T  # (N, 800)
    im = ax1.imshow(X_vis, aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest")
    ax1.set_title(f"Mapa de actividad de estados x(t) — primeros 800 pasos\n" +
                  f"Rango efectivo (participación): {pr:.1f} / {N} neuronas",
                  fontsize=9, fontweight="bold")
    ax1.set_xlabel("paso temporal t", fontsize=8)
    ax1.set_ylabel("neurona i", fontsize=8)
    cbar = fig.colorbar(im, ax=ax1, fraction=0.02, pad=0.02)
    cbar.set_label("tanh(·)", fontsize=7)
    
    # Predicción vs objetivo en test
    ax2 = fig.add_subplot(gs[1])
    t_test = np.arange(TEST_START, TEST_END)
    zoom_start, zoom_end = 400, 1000
    ax2.plot(t_test[zoom_start:zoom_end], Y_test[zoom_start:zoom_end, -1],
             lw=1.2, color=COLOR_OBJETIVO, label="objetivo y(t)", alpha=0.9)
    ax2.plot(t_test[zoom_start:zoom_end], Y_pred[zoom_start:zoom_end, -1],
             lw=0.9, color=COLOR_SANO, label=f"predicción sana (NRMSE={nrmse_sano:.4f})", alpha=0.8)
    ax2.set_title("Predicción del ESN sano en el segmento de prueba", fontsize=9, fontweight="bold")
    ax2.set_xlabel("paso temporal t", fontsize=8)
    ax2.set_ylabel("amplitud", fontsize=8)
    ax2.legend(fontsize=7, loc="upper right")
    ax2.grid(alpha=0.25)
    
    path = os.path.join(out_dir, "etapa3_senal.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    
    print(f"  ✓ Figura guardada: {path}")
    return X_full, Wout, nrmse_sano


def etapa4_danio(W, W_in, U, Y, X_full_sano, Wout_sano, nrmse_sano, seed, damage_p, out_dir):
    """ETAPA 4: Aplicar daño y medir impacto."""
    print_banner(4, 6, "DAÑO ESTRUCTURAL")
    
    print(f"  → Eliminando {int(damage_p * 100)} % de las neuronas al azar...")
    
    W_prime, Win_prime, alive, N_prime, E_prime, K_rec = apply_damage(W, W_in, seed, damage_p)
    rho_danado = compute_rho(W_prime)
    
    n_dead = N - N_prime
    print(f"  → {n_dead} neuronas eliminadas → {N_prime} supervivientes")
    print(f"  → Aristas: {W.nnz} → {E_prime} (pérdida: {W.nnz - E_prime})")
    print(f"  → Radio espectral: ρ = {compute_rho(W):.3f} → {rho_danado:.3f}")
    print(f"  → Presupuesto de reparación K_rec = {K_rec} aristas")
    
    # Ejecutar con reservorio dañado
    x0_dam = np.random.default_rng(seed).uniform(-0.5, 0.5, N)[alive]
    X_dam_full = run_reservoir(W_prime, Win_prime, U, ALPHA, x0=x0_dam)
    X_dam_train = X_dam_full[TRAIN_START:TRAIN_END]
    X_dam_test = X_dam_full[TEST_START:TEST_END]
    
    # Re-entrenar con neuronas supervivientes
    Wout_dam = ridge_fit(X_dam_train, Y[TRAIN_START:TRAIN_END], BETA_RIDGE)
    Y_pred_dam = X_dam_test @ Wout_dam.T
    nrmse_dam = nrmse(Y[TEST_START:TEST_END], Y_pred_dam)
    
    print(f"  → NRMSE después del daño: {nrmse_dam:.4f} (antes: {nrmse_sano:.4f})")
    print(f"  → Degradación: +{(nrmse_dam - nrmse_sano):.4f}")
    
    # Visualización
    fig = plt.figure(figsize=(14, 8))
    gs = GridSpec(2, 2, hspace=0.35, wspace=0.3)
    
    # Spy antes
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.spy(W, markersize=0.3, color=COLOR_SANO, alpha=0.6)
    ax1.set_title(f"ANTES — {N}×{N}, ρ={compute_rho(W):.3f}", fontsize=9, fontweight="bold")
    ax1.set_xlabel("neurona j", fontsize=7)
    ax1.set_ylabel("neurona i", fontsize=7)
    
    # Spy después
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.spy(W_prime, markersize=0.4, color=COLOR_DANADO, alpha=0.7)
    ax2.set_title(f"DESPUÉS — {N_prime}×{N_prime}, ρ={rho_danado:.3f}", fontsize=9, fontweight="bold")
    ax2.set_xlabel("neurona j", fontsize=7)
    ax2.set_ylabel("neurona i", fontsize=7)
    
    # Predicciones comparadas
    ax3 = fig.add_subplot(gs[1, :])
    t_test = np.arange(TEST_START, TEST_END)
    zoom_start, zoom_end = 400, 1000
    Y_test = Y[TEST_START:TEST_END]
    
    ax3.plot(t_test[zoom_start:zoom_end], Y_test[zoom_start:zoom_end, -1],
             lw=1.2, color=COLOR_OBJETIVO, label="objetivo", alpha=0.9)
    ax3.plot(t_test[zoom_start:zoom_end],
             (X_full_sano[TEST_START:TEST_END] @ Wout_sano.T)[zoom_start:zoom_end, -1],
             lw=0.9, color=COLOR_SANO, label=f"sano (NRMSE={nrmse_sano:.4f})", alpha=0.7)
    ax3.plot(t_test[zoom_start:zoom_end], Y_pred_dam[zoom_start:zoom_end, -1],
             lw=0.9, color=COLOR_DANADO, linestyle=":",
             label=f"dañado (NRMSE={nrmse_dam:.4f})", alpha=0.9)
    ax3.set_title(f"Impacto del daño en la predicción — {n_dead} neuronas eliminadas",
                  fontsize=9, fontweight="bold")
    ax3.set_xlabel("paso temporal t", fontsize=8)
    ax3.set_ylabel("amplitud", fontsize=8)
    ax3.legend(fontsize=7, loc="upper right")
    ax3.grid(alpha=0.25)
    
    path = os.path.join(out_dir, "etapa4_danio.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    
    print(f"  ✓ Figura guardada: {path}")
    return W_prime, Win_prime, alive, N_prime, E_prime, K_rec, rho_danado, X_dam_full, nrmse_dam


def etapa5_reparacion(W, W_prime, Win_prime, U, Y, X_full_sano, alive, N_prime, E_prime, K_rec, seed, out_dir):
    """ETAPA 5: Reparación con ANA."""
    print_banner(5, 6, "REPARACIÓN (MECANISMO ANA)")
    
    print(f"  → Anastomosis fúngica (Adaptive Network Anastomosis)")
    print(f"  → Usando coactividad de los últimos {T_COA} pasos pre-daño...")
    
    # Preparar inputs para ANA
    X_pre_full = X_full_sano[:TRAIN_END, :][:, alive]
    X_dam_train = run_reservoir(W_prime, Win_prime, U[TRAIN_START:TRAIN_END], ALPHA)
    X_dam_test = run_reservoir(W_prime, Win_prime, U[TEST_START:TEST_END], ALPHA,
                               x0=X_dam_train[-1])
    
    # Configuración frozen de ANA
    config = {
        "lambda_ana": 0.5,
        "gamma": 0.25,
        "coa_mode": "partial",
        "budget_scale": 0.25,
    }
    
    print(f"  → Config: λ={config['lambda_ana']}, γ={config['gamma']}, " +
          f"modo={config['coa_mode']}, presupuesto={int(K_rec * config['budget_scale'])} aristas")
    
    t0 = time.perf_counter()
    result = MECHANISMS["ANA"](
        W_prime=W_prime, Win_prime=Win_prime,
        X_train=X_dam_train,
        Y_train=Y[TRAIN_START:TRAIN_END],
        X_test=X_dam_test,
        Y_test=Y[TEST_START:TEST_END],
        alive=alive, N_prime=N_prime, E_prime=E_prime, K_rec=K_rec,
        nrmse_pre=0.0,  # no usado
        seed=seed, U_full=U, Y_full=Y, W_full=W,
        X_pre_train=None,  # no usado
        X_pre_full=X_pre_full,
        Wout_healthy=None,  # no usado
        **config
    )
    t_rep = time.perf_counter() - t0
    
    W_rep = result["W_rep"]
    rho_rep = result["rho_after"]
    k_used = result["k_rec_used"]
    
    print(f"  → {k_used} aristas añadidas")
    print(f"  → Radio espectral restaurado: ρ = {rho_rep:.3f}")
    print(f"  → Tiempo de reparación: {t_rep:.3f} s")
    
    # Calcular matriz de coactividad (modo partial)
    X_coa = X_pre_full[-T_COA:]
    Sigma = np.cov(X_coa, rowvar=False)
    eps = 1e-2 * float(np.mean(np.diag(Sigma)))
    Sigma_reg = Sigma + eps * np.eye(N_prime)
    try:
        P = np.linalg.inv(Sigma_reg)
    except np.linalg.LinAlgError:
        P = np.linalg.pinv(Sigma_reg)
    d = np.sqrt(np.diag(P))
    C_partial = -P / np.outer(d, d)
    np.fill_diagonal(C_partial, 1.0)
    
    # Detectar aristas añadidas
    W_d_antes = W_prime.toarray() if sp.issparse(W_prime) else W_prime
    W_d_rep = W_rep.toarray() if sp.issparse(W_rep) else W_rep
    W_added = np.abs(W_d_rep - W_d_antes) > 1e-9
    
    # Visualización
    fig = plt.figure(figsize=(14, 8))
    gs = GridSpec(2, 2, hspace=0.35, wspace=0.3)
    
    # Matriz de coactividad
    ax1 = fig.add_subplot(gs[0, 0])
    im1 = ax1.imshow(np.abs(C_partial), cmap="hot", vmin=0, vmax=1, aspect="auto")
    ax1.set_title(f"Matriz de coactividad |c_ij| (modo: partial)\nCorrelación parcial — " +
                  f"elimina estructura compartida", fontsize=8, fontweight="bold")
    ax1.set_xlabel("neurona j", fontsize=7)
    ax1.set_ylabel("neurona i", fontsize=7)
    cbar1 = fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)
    cbar1.ax.tick_params(labelsize=6)
    
    # Topología reparada con overlay
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.spy(W_rep, markersize=0.3, color=COLOR_SANO, alpha=0.5, label="existentes")
    # Overlay de aristas nuevas
    rows, cols = np.where(W_added)
    if len(rows) > 0:
        ax2.scatter(cols, rows, s=2, color=COLOR_REPARADO, alpha=0.9, marker="s",
                   label=f"añadidas ({len(rows)})")
    ax2.set_title(f"Topología reparada — {N_prime}×{N_prime}, ρ={rho_rep:.3f}\n" +
                  f"{k_used} aristas añadidas (verde)", fontsize=8, fontweight="bold")
    ax2.set_xlabel("neurona j", fontsize=7)
    ax2.set_ylabel("neurona i", fontsize=7)
    ax2.legend(fontsize=6, loc="upper right", markerscale=3)
    
    # Métricas de reparación
    ax3 = fig.add_subplot(gs[1, :])
    ax3.axis("off")
    metrics_text = f"""
    MÉTRICAS DE REPARACIÓN (ANA)
    
    • Presupuesto disponible: {K_rec} aristas
    • Presupuesto usado: {k_used} aristas ({k_used/K_rec*100:.1f} %)
    • Radio espectral restaurado: {rho_rep:.4f} (objetivo: {RHO_TARGET})
    • Tiempo de reparación: {t_rep:.3f} segundos
    • Modo de coactividad: {config['coa_mode']} (correlación parcial)
    • Parámetros: λ_ana={config['lambda_ana']}, γ={config['gamma']}
    
    ➜ La coactividad mide qué tan sincronizadas están las neuronas
    ➜ ANA prioriza reconectar pares altamente coactivos con bajo costo topológico
    ➜ El modo 'partial' elimina la estructura lineal compartida entre TODAS las neuronas
    """
    ax3.text(0.5, 0.5, metrics_text, fontsize=9, ha="center", va="center",
             family="monospace", bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.3))
    
    path = os.path.join(out_dir, "etapa5_reparacion.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    
    print(f"  ✓ Figura guardada: {path}")
    return W_rep, result, t_rep


def etapa6_resultado(U, Y, W_sano, W_in_sano, W_prime, Win_prime, W_rep,
                     nrmse_sano, nrmse_dam, result_ana, tau_rec_sano, t_rep, seed, out_dir):
    """ETAPA 6: Comparación final de predicciones."""
    print_banner(6, 6, "RESULTADO FINAL")
    
    print(f"  → Comparando: sano / dañado / reparado...")
    
    # Re-ejecutar todos
    x0 = np.random.default_rng(seed).uniform(-0.5, 0.5, N)
    X_sano = run_reservoir(W_sano, W_in_sano, U, ALPHA, x0=x0)
    Wout_sano = ridge_fit(X_sano[TRAIN_START:TRAIN_END], Y[TRAIN_START:TRAIN_END], BETA_RIDGE)
    Y_pred_sano = X_sano[TEST_START:TEST_END] @ Wout_sano.T
    
    x0_dam = x0[np.ones(N, dtype=bool)]  # alive mask
    alive_mask = np.ones(N, dtype=bool)
    n_remove = N - W_prime.shape[0]
    dead = np.random.default_rng(seed).choice(N, size=n_remove, replace=False)
    alive_mask[dead] = False
    x0_dam = x0[alive_mask]
    
    X_dam = run_reservoir(W_prime, Win_prime, U, ALPHA, x0=x0_dam)
    Wout_dam = ridge_fit(X_dam[TRAIN_START:TRAIN_END], Y[TRAIN_START:TRAIN_END], BETA_RIDGE)
    Y_pred_dam = X_dam[TEST_START:TEST_END] @ Wout_dam.T
    
    X_rep = run_reservoir(W_rep, Win_prime, U, ALPHA, x0=x0_dam)
    Wout_rep = result_ana["Wout"]
    Y_pred_rep = X_rep[TEST_START:TEST_END] @ Wout_rep.T
    
    nrmse_rep = result_ana["NRMSE_post"]
    tau_rec = result_ana["tau_rec"]
    
    print(f"  → NRMSE sano:     {nrmse_sano:.4f}")
    print(f"  → NRMSE dañado:   {nrmse_dam:.4f}")
    print(f"  → NRMSE reparado: {nrmse_rep:.4f}")
    print(f"  → τ_rec:          {tau_rec:.2f} pasos")
    print(f"  → t_rep:          {t_rep:.3f} s")
    
    # Visualización
    fig = plt.figure(figsize=(14, 9))
    gs = GridSpec(2, 1, height_ratios=[2, 1], hspace=0.3)
    
    # Predicciones
    ax1 = fig.add_subplot(gs[0])
    t_test = np.arange(TEST_START, TEST_END)
    zoom_start, zoom_end = 400, 1000
    Y_test = Y[TEST_START:TEST_END]
    
    ax1.plot(t_test[zoom_start:zoom_end], Y_test[zoom_start:zoom_end, -1],
             lw=1.5, color=COLOR_OBJETIVO, label="objetivo", alpha=0.95, zorder=10)
    ax1.plot(t_test[zoom_start:zoom_end], Y_pred_sano[zoom_start:zoom_end, -1],
             lw=1.0, color=COLOR_SANO, label=f"sano (NRMSE={nrmse_sano:.4f})", alpha=0.7)
    ax1.plot(t_test[zoom_start:zoom_end], Y_pred_dam[zoom_start:zoom_end, -1],
             lw=1.0, color=COLOR_DANADO, linestyle=":",
             label=f"dañado (NRMSE={nrmse_dam:.4f})", alpha=0.8)
    ax1.plot(t_test[zoom_start:zoom_end], Y_pred_rep[zoom_start:zoom_end, -1],
             lw=1.0, color=COLOR_REPARADO, linestyle="--",
             label=f"reparado (NRMSE={nrmse_rep:.4f})", alpha=0.85)
    
    ax1.set_title("Comparación completa: sano vs dañado vs reparado (ANA)\n" +
                  "Segmento de prueba — zoom 600 pasos",
                  fontsize=10, fontweight="bold")
    ax1.set_xlabel("paso temporal t", fontsize=9)
    ax1.set_ylabel("amplitud", fontsize=9)
    ax1.legend(fontsize=8, loc="upper right", framealpha=0.9)
    ax1.grid(alpha=0.25)
    
    # Tabla de métricas
    ax2 = fig.add_subplot(gs[1])
    ax2.axis("off")
    
    table_data = [
        ["Métrica", "Sano", "Dañado", "Reparado"],
        ["NRMSE", f"{nrmse_sano:.4f}", f"{nrmse_dam:.4f}", f"{nrmse_rep:.4f}"],
        ["τ_rec (pasos)", "—", "—", f"{tau_rec:.1f}"],
        ["t_rep (s)", "—", "—", f"{t_rep:.3f}"],
        ["ρ (radio esp.)", f"{RHO_TARGET:.3f}", f"{compute_rho(W_prime):.3f}", f"{result_ana['rho_after']:.3f}"],
    ]
    
    table = ax2.table(cellText=table_data, cellLoc="center", loc="center",
                     colWidths=[0.25, 0.2, 0.2, 0.2])
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 2.5)
    
    # Estilo de la tabla
    for i in range(len(table_data)):
        for j in range(len(table_data[0])):
            cell = table[(i, j)]
            if i == 0:  # Header
                cell.set_facecolor("#E0E0E0")
                cell.set_text_props(weight="bold")
            else:
                if j == 1:
                    cell.set_facecolor("#BBDEFB")
                elif j == 2:
                    cell.set_facecolor("#EEEEEE")
                elif j == 3:
                    cell.set_facecolor("#C8E6C9")
    
    path = os.path.join(out_dir, "etapa6_resultado.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    
    print(f"  ✓ Figura guardada: {path}")
    
    return {
        "nrmse_sano": nrmse_sano,
        "nrmse_dam": nrmse_dam,
        "nrmse_rep": nrmse_rep,
        "tau_rec": tau_rec,
        "t_rep": t_rep,
        "rho_rep": result_ana["rho_after"]
    }


def crear_gif(out_dir):
    """Crea el GIF animado a partir de las 6 figuras."""
    if not PIL_AVAILABLE:
        print("  ⚠ PIL no disponible — GIF no creado")
        return None
    
    print("\n" + "═" * 60)
    print(" CREANDO GIF ANIMADO")
    print("═" * 60)
    
    etapas = [f"etapa{i}_{name}.png" for i, name in enumerate(
        ["datos", "modelo", "senal", "danio", "reparacion", "resultado"], start=1)]
    
    frames = []
    for etapa in etapas:
        path = os.path.join(out_dir, etapa)
        if os.path.exists(path):
            frames.append(Image.open(path))
        else:
            print(f"  ⚠ Falta {etapa}")
    
    if len(frames) != 6:
        print(f"  ⚠ Solo {len(frames)}/6 figuras encontradas — GIF no creado")
        return None
    
    gif_path = os.path.join(out_dir, "simulacion_pipeline.gif")
    frames[0].save(
        gif_path,
        save_all=True,
        append_images=frames[1:],
        duration=2500,  # 2.5 segundos por frame
        loop=0
    )
    
    size_kb = os.path.getsize(gif_path) // 1024
    print(f"  ✓ GIF creado: {gif_path}  ({size_kb} KB, {len(frames)} frames)")
    return gif_path


def main():
    parser = argparse.ArgumentParser(description="Simulación del pipeline ESN para clase")
    parser.add_argument("--tarea", default="mackeyglass", help="Tarea (default: mackeyglass)")
    parser.add_argument("--danio", type=float, default=0.20, help="Fracción de daño (default: 0.20)")
    parser.add_argument("--semilla", type=int, default=1001, help="Semilla (default: 1001)")
    parser.add_argument("--sin-gif", action="store_true", help="No crear GIF")
    args = parser.parse_args()
    
    # Setup
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_dir = os.path.join(base_dir, "resultados", "simulacion")
    os.makedirs(out_dir, exist_ok=True)
    
    print("\n" + "═" * 60)
    print(f" SIMULACIÓN DEL PIPELINE ESN")
    print(f" Tarea: {args.tarea}, Daño: {int(args.danio*100)}%, Semilla: {args.semilla}")
    print("═" * 60)
    
    t_total_start = time.perf_counter()
    
    # Pipeline
    dataset = etapa1_datos(args.tarea, args.semilla, out_dir)
    U, Y = dataset["inputs"], dataset["targets"]
    K_in = U.shape[1]
    
    W, W_in = etapa2_modelo(args.semilla, K_in, out_dir)
    
    X_full_sano, Wout_sano, nrmse_sano = etapa3_senal(W, W_in, U, Y, args.semilla, out_dir)
    
    W_prime, Win_prime, alive, N_prime, E_prime, K_rec, rho_dam, X_dam_full, nrmse_dam = \
        etapa4_danio(W, W_in, U, Y, X_full_sano, Wout_sano, nrmse_sano, args.semilla, args.danio, out_dir)
    
    W_rep, result_ana, t_rep = etapa5_reparacion(
        W, W_prime, Win_prime, U, Y, X_full_sano, alive, N_prime, E_prime, K_rec,
        args.semilla, out_dir)
    
    metrics = etapa6_resultado(
        U, Y, W, W_in, W_prime, Win_prime, W_rep,
        nrmse_sano, nrmse_dam, result_ana, 0.0, t_rep, args.semilla, out_dir)
    
    # GIF
    if not args.sin_gif:
        crear_gif(out_dir)
    
    t_total = time.perf_counter() - t_total_start
    
    # Resumen
    print("\n" + "═" * 60)
    print(" SIMULACIÓN COMPLETA")
    print("═" * 60)
    print(f"  ✓ 6 figuras generadas en {out_dir}")
    if not args.sin_gif:
        print(f"  ✓ GIF: simulacion_pipeline.gif")
    print(f"\n  Métricas finales:")
    print(f"    • NRMSE sano:     {metrics['nrmse_sano']:.4f}")
    print(f"    • NRMSE dañado:   {metrics['nrmse_dam']:.4f}")
    print(f"    • NRMSE reparado: {metrics['nrmse_rep']:.4f}")
    print(f"    • τ_rec:          {metrics['tau_rec']:.1f} pasos")
    print(f"    • t_rep:          {metrics['t_rep']:.3f} s")
    print(f"    • ρ reparado:     {metrics['rho_rep']:.4f}")
    print(f"\n  Tiempo total: {t_total:.2f} s")
    print("\n" + "═" * 60)


if __name__ == "__main__":
    main()

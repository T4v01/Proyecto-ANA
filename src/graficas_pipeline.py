# -*- coding: utf-8 -*-
"""graficas_pipeline.py — Gráficas del pipeline completo, generadas EN la instancia Linux.

Ejecutar desde experimentacion/ con:
    PYTHONPATH=src venv/bin/python src/graficas_pipeline.py

Figuras en resultados/graficas/:
  1. predicciones_{tarea}.png  — objetivo vs predicción sana / dañada / reparada (ANA)
  2. nrmse_mecanismos.png      — NRMSE_post por mecanismo (las 18 corridas verificadas)
  3. tau_rec_mecanismos.png    — τ_rec por mecanismo
  4. coactividad_{tarea}.png   — matriz de coactividad c_ij (el insumo de ANA)
"""
import os
import sys
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import csv

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from esn_core import (N, ALPHA, BETA_RIDGE, RHO_TARGET,
                      build_reservoir, run_reservoir, ridge_fit, apply_damage,
                      compute_rho)
from datasets import load_task
from metrics import nrmse
from mechanisms import MECHANISMS

TRAIN_START, TRAIN_END = 2000, 7000
TEST_START, TEST_END = 7000, 10000
T_COA = 500
SEED = 1001
TAREAS = ["mackeyglass", "narma10"]

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(BASE, "resultados", "graficas")
os.makedirs(OUT, exist_ok=True)


def pipeline_tarea(task, mech_reparacion="ANA"):
    """Reproduce el pipeline del runner y devuelve las curvas para graficar."""
    dataset = load_task(task)
    U, Y = dataset["inputs"], dataset["targets"]
    K_in = U.shape[1]
    L = Y.shape[1]
    col = "z(t)" if L == 3 else "y(t)" if task == "narma10" else "x(t)"

    W, W_in, _ = build_reservoir(SEED, K_in)
    init_rng = np.random.default_rng(SEED)
    x0_init = init_rng.uniform(-0.5, 0.5, N)

    X_full = run_reservoir(W, W_in, U, ALPHA, x0=x0_init)
    X_train = X_full[TRAIN_START:TRAIN_END]
    X_test = X_full[TEST_START:TEST_END]
    Y_train = Y[TRAIN_START:TRAIN_END]
    Y_test = Y[TEST_START:TEST_END]

    Wout_h = ridge_fit(X_train, Y_train, BETA_RIDGE)
    Yp_h = X_test @ Wout_h.T
    nrmse_h = nrmse(Y_test, Yp_h)

    W_prime, Win_prime, alive, N_prime, E_prime, K_rec = apply_damage(W, W_in, SEED)
    x0_dam = x0_init[alive]
    X_dam_full = run_reservoir(W_prime, Win_prime, U, ALPHA, x0=x0_dam)
    X_dam_train = X_dam_full[TRAIN_START:TRAIN_END]
    X_dam_test = X_dam_full[TEST_START:TEST_END]
    X_pre_train = X_train[:, alive]
    X_pre_full = X_full[:TRAIN_END, :][:, alive]

    resultados = {}
    curvas = {}
    for mech in ("SR", "ALE", mech_reparacion):
        res = MECHANISMS[mech](
            W_prime=W_prime, Win_prime=Win_prime,
            X_train=X_dam_train, Y_train=Y_train,
            X_test=X_dam_test, Y_test=Y_test,
            alive=alive, N_prime=N_prime, E_prime=E_prime, K_rec=K_rec,
            nrmse_pre=nrmse_h, seed=SEED, U_full=U, Y_full=Y, W_full=W,
            X_pre_train=X_pre_train, X_pre_full=X_pre_full,
            Wout_healthy=Wout_h,
        )
        resultados[mech] = res
        # Reproducir la predicción post-reparación del mecanismo (como lo hace el mecanismo)
        W_rep = res["W_rep"]
        Xtr_rep = run_reservoir(W_rep, Win_prime, U[TRAIN_START:TRAIN_END], ALPHA)
        Xte_rep = run_reservoir(W_rep, Win_prime, U[TEST_START:TEST_END], ALPHA,
                                x0=Xtr_rep[-1])
        Yp_rep = Xte_rep @ res["Wout"].T
        if L == 1:
            curvas[mech] = Yp_rep[:, 0]
        else:
            curvas[mech] = Yp_rep[:, 2]  # z(t) para Lorenz

    return {
        "Y_test": Y_test[:, -1],
        "Yp_sana": Yp_h[:, -1],
        "Yp_danada": X_dam_test @ (ridge_fit(X_dam_train, Y_train, BETA_RIDGE)).T[:, -1],
        "curvas_rep": curvas,
        "nrmse_h": nrmse_h,
        "resultados": resultados,
        "col": col,
        "K_rec": K_rec,
        "N_prime": N_prime,
        "X_coa": X_pre_full[-T_COA:],
    }


def grafica_predicciones(task, datos):
    y = datos["Y_test"]
    n = len(y)
    t = np.arange(TEST_START + 1, TEST_START + 1 + n)
    a, b = 400, min(1000, n)  # zoom del segmento de prueba
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(t[a:b], y[a:b], lw=1.4, color="#212121", label=f"objetivo {datos['col']}")
    ax.plot(t[a:b], datos["Yp_sana"][a:b], lw=0.9, color="#1565C0",
            label=f"ESN sana (NRMSE = {datos['nrmse_h']:.3f})")
    ax.plot(t[a:b], datos["Yp_danada"][a:b], lw=0.9, color="#9E9E9E", ls=":",
            label="ESN dañada (20 %, sin reparar)")
    for mech, color in (("SR", "#757575"), ("ANA", "#2E7D32")):
        ax.plot(t[a:b], datos["curvas_rep"][mech][a:b], lw=0.9, color=color, ls="--",
                label=f"reparada {mech} (NRMSE = {datos['resultados'][mech]['NRMSE_post']:.3f})")
    ax.set_title(f"Aplicación del dataset limpio al modelo — {task} "
                 f"(segmento de prueba, semilla 1001)", fontsize=10, fontweight="bold")
    ax.set_xlabel("paso t")
    ax.set_ylabel("amplitud normalizada")
    ax.legend(fontsize=7, loc="upper right")
    ax.grid(alpha=0.25)
    ruta = os.path.join(OUT, f"predicciones_{task}.png")
    fig.savefig(ruta, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] {ruta}  ({os.path.getsize(ruta)//1024} KB)")


def grafica_barras(resumen_path):
    with open(resumen_path, encoding="utf-8") as f:
        filas = list(csv.DictReader(f))
    mecs = ["SR", "RAFT", "ENS", "CAO", "ALE", "ANA"]
    tareas = sorted({r["tarea"] for r in filas})
    fig, axes = plt.subplots(1, len(tareas), figsize=(5 * len(tareas), 4.5))
    if len(tareas) == 1:
        axes = [axes]
    for ax, tarea in zip(axes, tareas):
        vals = []
        for m in mecs:
            r = next((x for x in filas if x["tarea"] == tarea and x["mecanismo"] == m), None)
            vals.append(float(r["mean_NRMSE_post"]) if r else np.nan)
        bars = ax.bar(mecs, vals, color=["#757575", "#9E9E9E", "#5C6BC0",
                                         "#EF6C00", "#43A047", "#2E7D32"])
        ax.set_title(f"NRMSE_post por mecanismo — {tarea}", fontsize=9,
                     fontweight="bold")
        ax.set_ylabel("NRMSE_post (media)", fontsize=8)
        ax.grid(axis="y", alpha=0.3)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.3f}",
                    ha="center", va="bottom", fontsize=7)
    ruta = os.path.join(OUT, "nrmse_mecanismos.png")
    fig.savefig(ruta, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] {ruta}  ({os.path.getsize(ruta)//1024} KB)")


def grafica_coactividad(task, X_coa, col):
    C = np.corrcoef(X_coa, rowvar=False)
    C = np.nan_to_num(C, nan=0.0)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(np.abs(C), cmap="hot", vmin=0, vmax=1)
    ax.set_title(f"Matriz de coactividad |c_ij| — {task} (T_coa = 500)\n"
                 "el insumo del puntaje s_ij = |c_ij|·exp(−λ·κ_ij) del mecanismo ANA",
                 fontsize=9)
    ax.set_xlabel("neurona j (supervivientes)")
    ax.set_ylabel("neurona i (supervivientes)")
    fig.colorbar(im, ax=ax, label="|c_ij|")
    ruta = os.path.join(OUT, f"coactividad_{task}.png")
    fig.savefig(ruta, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] {ruta}  ({os.path.getsize(ruta)//1024} KB)")


if __name__ == "__main__":
    resumen = os.path.join(BASE, "resultados", "resumen_por_mecanismo.csv")
    for tarea in TAREAS:
        d = pipeline_tarea(tarea)
        grafica_predicciones(tarea, d)
        grafica_coactividad(tarea, d["X_coa"], d["col"])
    if os.path.exists(resumen):
        grafica_barras(resumen)
    print("✅ Gráficas del pipeline generadas en resultados/graficas/")

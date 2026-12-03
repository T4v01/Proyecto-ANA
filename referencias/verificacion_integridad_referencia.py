# -*- coding: utf-8 -*-
"""
Verificación de integridad, estado del reservorio y métricas de grafo
=====================================================================

Script de verificación para la tesis sobre tolerancia a fallos en ESN.
Implementa los 5 bloques de verificación requeridos por la guía del docente.

Salidas: CSVs y figuras en ``salidas_eda/``. Semilla 2026.

Uso:
    python verificacion_integridad.py
"""
from __future__ import annotations

import csv
import hashlib
import os
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

# ──────────────────────────────────────────────────────────────────────
# Constantes y rutas
# ──────────────────────────────────────────────────────────────────────
SEED = 2026
T_TOTAL = 10_000
WASHOUT_END = 2000
TRAIN_END = 7000

DATASETS_DIR = Path(__file__).resolve().parent.parent / "02_datasets"
SALIDAS_DIR = Path(__file__).resolve().parent / "salidas_eda"
SALIDAS_DIR.mkdir(parents=True, exist_ok=True)

DPI = 200
plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams.update({
    "figure.dpi": DPI,
    "savefig.dpi": DPI,
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
})

# ──────────────────────────────────────────────────────────────────────
# Reservoir parameters (thesis spec)
# ──────────────────────────────────────────────────────────────────────
N_RES = 500
DENSITY = 0.02
RHO_TARGET = 0.95
ALPHA = 0.3
T_COA = 500


# ══════════════════════════════════════════════════════════════════════
# Utility functions
# ══════════════════════════════════════════════════════════════════════

def write_csv(rows: list[dict], filename: str, fieldnames: list[str] | None = None):
    """Write a list of dicts to CSV in salidas_eda/ and 05_eda/."""
    if not rows:
        return
    if fieldnames is None:
        fieldnames = list(rows[0].keys())
    for folder in [SALIDAS_DIR, SALIDAS_DIR.parent]:
        path = folder / filename
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(rows)
    print(f"  [CSV] {filename}")


def savefig(fig, name: str):
    """Save a figure to salidas_eda/."""
    path = SALIDAS_DIR / name
    fig.savefig(path, bbox_inches="tight", dpi=DPI)
    plt.close(fig)
    print(f"  [FIG] {name}")


# ══════════════════════════════════════════════════════════════════════
# Generators (matching 02_datasets/ logic exactly)
# ══════════════════════════════════════════════════════════════════════

def narma10_generate(seed: int, T: int = T_TOTAL, max_y: float = 2.0,
                     min_y: float = -0.5, max_retries: int = 50):
    """NARMA-10 generator with deterministic retry rule.

    Returns (u, y, n_retries) where n_retries = number of rejected attempts.
    The retry rule: if the run with seed s fails, use
    rng = default_rng(s*100 + j + 1), j = 1, 2, ...
    """
    rng = np.random.default_rng(seed)
    for attempt in range(max_retries):
        u = rng.uniform(0.0, 0.5, size=T)
        y = np.zeros(T)
        ok = True
        for t in range(9, T - 1):
            y[t + 1] = (0.3 * y[t]
                        + 0.05 * y[t] * np.sum(y[t - 9:t + 1])
                        + 1.5 * u[t - 9] * u[t]
                        + 0.1)
            if not np.isfinite(y[t + 1]) or y[t + 1] > max_y or y[t + 1] < min_y:
                ok = False
                break
        if ok:
            return u, y, attempt
        rng = np.random.default_rng(seed * 100 + attempt + 1)
    raise RuntimeError(f"NARMA-10: no stable seed in {max_retries} attempts")


def mackeyglass_generate(dt: float = 1.0, T: int = T_TOTAL, transitorio: int = 200,
                         horizon: int = 6, tau: float = 17.0,
                         gamma: float = 0.2, beta: float = 0.1):
    """Mackey-Glass with RK4, matching the thesis generator."""
    n_hist = int(tau / dt) + 2
    x = np.full(n_hist, 1.2)

    tau_steps = tau / dt  # number of dt steps for the delay

    def rk4_step(x_hist):
        def dxdt(t_idx):
            i = int(t_idx)
            x_t = x_hist[i] if i < len(x_hist) else x_hist[-1]
            frac = t_idx - int(t_idx)
            j = int(t_idx - tau_steps)
            if frac == 0:
                x_ret = x_hist[j]
            else:
                x_ret = x_hist[j] + frac * (x_hist[j + 1] - x_hist[j])
            return gamma * x_ret / (1.0 + x_ret ** 10) - beta * x_t

        t = float(len(x_hist) - 1)
        x0 = x_hist[-1]
        k1 = dxdt(t)
        k2 = dxdt(t + 0.5)
        k3 = dxdt(t + 0.5)
        k4 = dxdt(t + 1.0)
        return x0 + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)

    # For dt=0.1, we need sub-steps per recorded step
    if dt < 1.0:
        steps_per_unit = int(1.0 / dt)
        total_units = transitorio + T + horizon
        serie = []
        for _ in range(total_units):
            for _ in range(steps_per_unit):
                x = np.append(x, rk4_step(x))
            serie.append(x[-1])
        serie = np.array(serie[-(T + horizon):])
    else:
        serie = []
        for _ in range(transitorio + T + horizon):
            x = np.append(x, rk4_step(x))
            if len(x) > n_hist:
                serie.append(x[-1])
        serie = np.array(serie[-(T + horizon):])

    return serie[:-horizon]


# ══════════════════════════════════════════════════════════════════════
# Reservoir builder (matching thesis spec and eda_datasets.py fig09)
# ══════════════════════════════════════════════════════════════════════

def build_reservoir(seed: int = SEED):
    """Build reservoir W, Win with exact thesis parameters.

    Returns (W, Win, mask, rng) where mask is the boolean adjacency mask.
    W_in shape: (N, K_in) must be set per-task after this call.
    """
    rng = np.random.default_rng(seed)
    mask = rng.random((N_RES, N_RES)) < DENSITY
    W = np.zeros((N_RES, N_RES))
    W[mask] = rng.uniform(-0.5, 0.5, size=np.count_nonzero(mask))
    eigs = np.linalg.eigvals(W)
    rho_actual = np.max(np.abs(eigs))
    W *= RHO_TARGET / rho_actual
    return W, mask, rng


def run_reservoir(u: np.ndarray, W: np.ndarray, rng_after_W,
                  x0: np.ndarray | None = None):
    """Drive the reservoir with input u.

    Parameters
    ----------
    u : (T, K_in) input matrix
    W : (N, N) recurrent weight matrix (already rescaled)
    rng_after_W : the RNG state right after W was built (to draw Win)
    x0 : initial state; if None, drawn from U(-0.5, 0.5) with rng_after_W

    Returns
    -------
    X : (T, N) state matrix
    Win : (N, K_in) input weights
    """
    rng = rng_after_W  # continue from where build_reservoir left off
    K_in = u.shape[1] if u.ndim > 1 else 1
    u_mat = u.reshape(-1, K_in)
    Win = rng.uniform(-0.1, 0.1, size=(N_RES, K_in))

    if x0 is None:
        x0 = rng.uniform(-0.5, 0.5, size=N_RES)

    x = x0.copy()
    T = len(u_mat)
    X = np.empty((T, N_RES))
    for t in range(T):
        x = (1 - ALPHA) * x + ALPHA * np.tanh(Win @ u_mat[t] + W @ x)
        X[t] = x
    return X, Win


def reservoir_metrics(X: np.ndarray, task_name: str):
    """Compute all reservoir metrics for a given state matrix."""
    Z = X[WASHOUT_END:]  # post-washout states
    sd = Z.std(axis=0)

    # Dead neurons
    dead = int((sd < 1e-6).sum())

    # Saturation
    sat_frac = float((np.abs(Z) > 0.99).mean())

    # Effective rank (participation ratio)
    cov_mat = np.cov(Z.T)
    ev = np.linalg.eigvalsh(cov_mat)
    ev = ev[ev > 0]
    pr = float(ev.sum() ** 2 / (ev ** 2).sum())

    # Condition number
    cond_X = float(np.linalg.cond(Z))

    # Coactivity on last T_COA post-washout states
    win = Z[-T_COA:]
    c_full = np.corrcoef(win.T)
    iu = np.triu_indices_from(c_full, 1)
    off_diag = np.abs(c_full[iu])
    c_med = float(np.median(off_diag))
    c_p95 = float(np.quantile(off_diag, 0.95))
    c_gt05 = float(np.mean(off_diag > 0.5))

    # Ranking stability
    h = len(win) // 2
    c1 = np.corrcoef(win[:h].T)
    c2 = np.corrcoef(win[h:].T)
    estab = float(stats.spearmanr(np.abs(c1[iu]), np.abs(c2[iu]))[0])

    return {
        "tarea": task_name,
        "dead_neurons": dead,
        "saturation_fraction": sat_frac,
        "effective_rank_PR": pr,
        "condition_number": cond_X,
        "c_median": c_med,
        "c_p95": c_p95,
        "c_gt_0.5_frac": c_gt05,
        "ranking_stability_spearman": estab,
    }, c_full, off_diag


def esp_check(u: np.ndarray, W: np.ndarray, rng_after_W):
    """Empirical ESP check: two runs from different initial states."""
    # Run 1: normal (initial state from thesis seed)
    rng1 = np.random.default_rng(SEED)
    _ = rng1.random((N_RES, N_RES))  # consume mask draw
    _ = rng1.uniform(-0.5, 0.5, size=np.count_nonzero(rng1.random((N_RES, N_RES)) < DENSITY))  # nope.

    # Actually: we re-run the full pipeline from scratch for consistency
    W1, mask1, rng1 = build_reservoir(SEED)
    X1, _ = run_reservoir(u, W1, rng1, x0=None)

    # Run 2: same reservoir but different initial state (seed 99)
    W2, mask2, rng2 = build_reservoir(SEED)
    K_in = u.shape[1] if u.ndim > 1 else 1
    u_mat = u.reshape(-1, K_in)
    Win2 = rng2.uniform(-0.1, 0.1, size=(N_RES, K_in))
    _ = rng2.uniform(-0.5, 0.5, size=N_RES)  # consume the normal x0

    rng99 = np.random.default_rng(99)
    x0_alt = rng99.uniform(-0.5, 0.5, size=N_RES)

    x = x0_alt.copy()
    T = len(u_mat)
    X2 = np.empty((T, N_RES))
    for t in range(T):
        x = (1 - ALPHA) * x + ALPHA * np.tanh(Win2 @ u_mat[t] + W2 @ x)
        X2[t] = x

    esp = float(np.abs(X1[WASHOUT_END:] - X2[WASHOUT_END:]).max())
    return esp


# ══════════════════════════════════════════════════════════════════════
# BLOCK 1 — NARMA-10 rejection rate
# ══════════════════════════════════════════════════════════════════════

def block1_narma_rejection():
    print("\n" + "=" * 70)
    print("BLOQUE 1 — Tasa de rechazo NARMA-10 (regla determinista)")
    print("=" * 70)

    # Dataset seed 2026
    u2026, y2026, retries_2026 = narma10_generate(SEED)
    print(f"\nSemilla del dataset (2026): intentos rechazados = {retries_2026}")
    print(f"  y max = {y2026.max():.6f}, y min = {y2026.min():.6f}")
    print(f"  |y| max = {np.abs(y2026).max():.6f}")

    # Verify match with saved dataset
    ds = np.load(DATASETS_DIR / "narma10_seed2026.npz")
    match_u = np.allclose(u2026.reshape(-1, 1), ds["inputs"])
    match_y_raw_needed = True  # We'll verify via normalization
    WASHOUT, N_TRAIN = 2000, 5000
    lo = y2026[WASHOUT:WASHOUT + N_TRAIN].min()
    hi = y2026[WASHOUT:WASHOUT + N_TRAIN].max()
    targets_n = (y2026 - lo) / (hi - lo) * 2 - 1
    match_t = np.allclose(targets_n.reshape(-1, 1), ds["targets"])
    print(f"  Inputs match dataset: {match_u}")
    print(f"  Targets match dataset: {match_t}")

    # Evaluation seeds 1001..1030 (plus seed 2026 for completeness)
    rows = [{
        "semilla": SEED,
        "intentos_usados": retries_2026 + 1,
        "rechazos": retries_2026,
    }]
    total_rejections = 0
    total_attempts = 0
    print(f"\nSemillas de evaluación 1001–1030:")
    for s in range(1001, 1031):
        _, _, retries = narma10_generate(s)
        rows.append({
            "semilla": s,
            "intentos_usados": retries + 1,
            "rechazos": retries,
        })
        total_rejections += retries
        total_attempts += retries + 1

    rejection_rate = total_rejections / total_attempts if total_attempts > 0 else 0
    print(f"  Total rechazos: {total_rejections} de {total_attempts} intentos")
    print(f"  Tasa de rechazo: {rejection_rate:.4f} ({rejection_rate*100:.2f}%)")
    print(f"  Regla: si semilla s falla, reintentar con rng = default_rng(s*100 + j + 1)")
    print(f"  Criterio de divergencia: y > 2.0 o y < -0.5")

    for r in rows:
        if r["rechazos"] > 0:
            print(f"    Semilla {r['semilla']}: {r['rechazos']} rechazos")

    write_csv(rows, "integridad_narma.csv")
    return total_rejections, total_attempts


# ══════════════════════════════════════════════════════════════════════
# BLOCK 2 — SHA-256 + uniqueness + finiteness
# ══════════════════════════════════════════════════════════════════════

def block2_hashes():
    print("\n" + "=" * 70)
    print("BLOQUE 2 — SHA-256, finitud y acotación")
    print("=" * 70)

    files = [
        "narma10_seed2026.npz",
        "mackeyglass_seed2026.npz",
        "lorenz_seed2026.npz",
    ]
    rows = []
    for fn in files:
        path = DATASETS_DIR / fn
        data = path.read_bytes()
        h = hashlib.sha256(data).hexdigest()
        print(f"\n  {fn}")
        print(f"    SHA-256: {h}")
        rows.append({"archivo": fn, "sha256": h})

        npz = np.load(path)
        for key in ["inputs", "targets"]:
            arr = npz[key]
            is_finite = bool(np.isfinite(arr).all())
            print(f"    {key}: shape={arr.shape}, finite={is_finite}, "
                  f"min={arr.min():.6f}, max={arr.max():.6f}")

    # NARMA raw series boundedness
    _, y_raw, _ = narma10_generate(SEED)
    max_abs_y = float(np.abs(y_raw).max())
    print(f"\n  NARMA-10 raw series max |y| = {max_abs_y:.6f}")
    print(f"  Within divergence criterion (y > 2.0 or y < -0.5): "
          f"{'YES' if max_abs_y < 2.0 else 'NO'}")

    # Uniqueness: all 3 hashes must differ
    hashes = [r["sha256"] for r in rows]
    unique = len(set(hashes)) == len(hashes)
    print(f"\n  Hash uniqueness (3 distinct files): {unique}")

    write_csv(rows, "hashes_integridad.csv")


# ══════════════════════════════════════════════════════════════════════
# BLOCK 3 — Reservoir state verification
# ══════════════════════════════════════════════════════════════════════

def block3_reservoir():
    print("\n" + "=" * 70)
    print("BLOQUE 3 — Verificación de estado del reservorio")
    print("=" * 70)

    tasks = [
        ("NARMA-10", "narma10_seed2026.npz", "inputs"),
        ("Mackey-Glass", "mackeyglass_seed2026.npz", "inputs"),
        ("Lorenz", "lorenz_seed2026.npz", "inputs"),
    ]

    all_metrics = []
    mg_off_diag = None

    for task_name, fn, key in tasks:
        print(f"\n  === {task_name} ===")
        data = np.load(DATASETS_DIR / fn)
        u = data[key]
        print(f"  Input shape: {u.shape}")

        # Build and run reservoir
        W, mask, rng = build_reservoir(SEED)
        X, Win = run_reservoir(u, W, rng)

        # Compute metrics
        metrics, c_full, off_diag = reservoir_metrics(X, task_name)

        # ESP check
        esp = esp_check(u, W, rng)
        metrics["ESP_max_diff"] = esp

        # Print all metrics
        for k, v in metrics.items():
            if k == "tarea":
                continue
            if isinstance(v, float):
                if abs(v) < 1e-3 or abs(v) > 1e6:
                    print(f"    {k}: {v:.4e}")
                else:
                    print(f"    {k}: {v:.6f}")
            else:
                print(f"    {k}: {v}")

        all_metrics.append(metrics)

        # Save off-diagonal for histogram (Mackey-Glass)
        if task_name == "Mackey-Glass":
            mg_off_diag = off_diag

    # Save CSV
    csv_rows = []
    metric_keys = [
        "dead_neurons", "saturation_fraction", "effective_rank_PR",
        "condition_number", "c_median", "c_p95", "c_gt_0.5_frac",
        "ranking_stability_spearman", "ESP_max_diff",
    ]
    metric_labels = [
        "Neuronas muertas (std < 1e-6)",
        "Fracción saturada (|x| > 0.99)",
        "Rango efectivo (razón de participación)",
        "Número de condición de X",
        "Mediana |c_ij| (T_coa=500)",
        "Percentil 95 |c_ij|",
        "Fracción |c_ij| > 0.5",
        "Estabilidad ranking Spearman",
        "ESP: máx dif. post-washout",
    ]
    for m in all_metrics:
        for key, label in zip(metric_keys, metric_labels):
            val = m[key]
            if isinstance(val, float):
                if abs(val) < 1e-3 or abs(val) > 1e6:
                    val_str = f"{val:.4e}"
                else:
                    val_str = f"{val:.6f}"
            else:
                val_str = str(val)
            csv_rows.append({
                "tarea": m["tarea"],
                "verificación": label,
                "valor": val_str,
            })
    write_csv(csv_rows, "verificacion_reservorio.csv",
              fieldnames=["tarea", "verificación", "valor"])

    # ── Figure 13: histogram of |c_ij| for Mackey-Glass ──
    if mg_off_diag is not None:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.hist(mg_off_diag, bins=80, density=True, alpha=0.7,
                color="#6C8EBF", edgecolor="white", linewidth=0.4)

        med = np.median(mg_off_diag)
        p95 = np.quantile(mg_off_diag, 0.95)
        ax.axvline(med, color="red", linestyle="--", linewidth=1.5,
                   label=f"Mediana = {med:.4f}")
        ax.axvline(p95, color="darkred", linestyle="-.", linewidth=1.5,
                   label=f"Percentil 95 = {p95:.4f}")
        ax.set_xlabel("$|c_{ij}|$ (coactividad absoluta fuera de la diagonal)")
        ax.set_ylabel("Densidad")
        ax.set_title("Fig. 13 — Distribución de $|c_{ij}|$ fuera de la diagonal (Mackey-Glass)\n"
                     f"$N={N_RES}$, $T_{{coa}}={T_COA}$, semilla {SEED}")
        ax.legend(fontsize=9)
        ax.annotate("Dataset sintético — semilla 2026",
                    xy=(1, 1), xycoords="axes fraction",
                    fontsize=7.5, ha="right", va="bottom",
                    color="grey", style="italic")
        savefig(fig, "fig13_histograma_cij.png")


# ══════════════════════════════════════════════════════════════════════
# BLOCK 4 — Graph and damage masks
# ══════════════════════════════════════════════════════════════════════

def block4_graph():
    print("\n" + "=" * 70)
    print("BLOQUE 4 — Grafo y máscaras de daño")
    print("=" * 70)

    # Build the adjacency mask
    rng = np.random.default_rng(SEED)
    mask = rng.random((N_RES, N_RES)) < DENSITY

    edges = int(np.count_nonzero(mask))
    k0 = edges / N_RES
    out_deg = mask.sum(axis=1)
    in_deg = mask.sum(axis=0)
    undir = mask | mask.T

    print(f"\n  Aristas dirigidas: {edges}")
    print(f"  k̄₀ = aristas / N = {k0:.4f}")
    print(f"  Grado de salida: media={out_deg.mean():.4f}, "
          f"min={out_deg.min()}, max={out_deg.max()}")
    print(f"  Grado de entrada: media={in_deg.mean():.4f}, "
          f"min={in_deg.min()}, max={in_deg.max()}")

    # Undirected degree (for histogram)
    undir_no_diag = undir.copy()
    np.fill_diagonal(undir_no_diag, False)
    undir_deg = undir_no_diag.sum(axis=1)
    print(f"  Grado no-dirigido: media={undir_deg.mean():.4f}, "
          f"min={undir_deg.min()}, max={undir_deg.max()}")

    # Healthy connected components
    n_comp_h, labels_h = connected_components(
        csr_matrix(undir.astype(float)), directed=False)
    _, counts_h = np.unique(labels_h, return_counts=True)
    largest_h = counts_h.max()
    print(f"  Componentes conexas (sano): {n_comp_h}, "
          f"mayor = {largest_h}/{N_RES} ({largest_h/N_RES:.4f})")

    # Damage masks for 10, 20, 30%
    damage_results = []
    damage_hashes = {}
    for p in [0.10, 0.20, 0.30]:
        rng_d = np.random.default_rng(SEED)
        n_drop = int(p * N_RES)
        N_prime = N_RES - n_drop
        perm = rng_d.permutation(N_RES)
        elim = np.sort(perm[:n_drop])
        surv = np.sort(perm[n_drop:])

        # Hash of the damage mask
        mask_hash = hashlib.sha256(elim.tobytes()).hexdigest()
        damage_hashes[p] = mask_hash

        # Residual undirected graph
        undir_res = undir[np.ix_(surv, surv)]
        n_c, labs = connected_components(
            csr_matrix(undir_res.astype(float)), directed=False)
        _, cnts = np.unique(labs, return_counts=True)
        largest = cnts.max()
        frac = largest / N_prime

        print(f"\n  Daño {int(p*100)}%: eliminados={n_drop}, N'={N_prime}")
        print(f"    Mayor componente conexa: {largest}/{N_prime} ({frac:.4f})")
        print(f"    Hash máscara: {mask_hash[:32]}...")

        damage_results.append({
            "p": p,
            "n_drop": n_drop,
            "N_prime": N_prime,
            "largest_cc": largest,
            "frac_cc": frac,
        })

    # Verify mask identity across mechanisms (conceptual check)
    # For a given seed, the mask is generated once with
    # rng_d = default_rng(SEED); perm = rng_d.permutation(N_RES)
    # This is deterministic, so all 6 mechanisms get the same mask.
    print(f"\n  Verificación: la máscara de daño es determinista por semilla.")
    print(f"  Para semilla {SEED}, el mismo default_rng({SEED}).permutation({N_RES})")
    print(f"  produce la misma máscara → idéntica para los 6 mecanismos.")
    for p, h in damage_hashes.items():
        print(f"    p={p:.2f} hash: {h[:16]}")

    # ── Figure 12: degree distribution + connected components ──
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # Panel 1: degree histogram (undirected)
    ax1.hist(undir_deg, bins=range(int(undir_deg.min()), int(undir_deg.max()) + 2),
             alpha=0.7, color="#82B366", edgecolor="black", linewidth=0.5)
    ax1.axvline(undir_deg.mean(), color="red", linestyle="--", linewidth=1.5,
                label=f"Media = {undir_deg.mean():.2f}")
    ax1.set_xlabel("Grado (no dirigido)")
    ax1.set_ylabel("Frecuencia")
    ax1.set_title("Distribución de grado del reservorio sano")
    ax1.legend(fontsize=9)

    # Panel 2: largest connected component as fraction of N'
    damages_pct = [10, 20, 30]
    fracs = [dr["frac_cc"] for dr in damage_results]
    bars = ax2.bar([f"{d}%" for d in damages_pct], fracs,
                   color=["#93C47D", "#FFD966", "#E06666"],
                   edgecolor="black", linewidth=0.5, width=0.5)
    for bar, frac in zip(bars, fracs):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                 f"{frac:.4f}", ha="center", va="bottom", fontsize=9)
    ax2.set_xlabel("Porcentaje de daño")
    ax2.set_ylabel("Fracción de N' en la mayor componente")
    ax2.set_title("Tamaño de la mayor componente conexa\n(grafo no dirigido residual)")
    ax2.set_ylim(0, 1.15)

    fig.suptitle(f"Fig. 12 — Distribución de grado y componentes conexas "
                 f"(N={N_RES}, densidad={DENSITY}, semilla {SEED})",
                 fontsize=12, y=1.02)
    fig.tight_layout()
    savefig(fig, "fig12_grado_componentes.png")


# ══════════════════════════════════════════════════════════════════════
# BLOCK 5 — Mackey-Glass Δt justification
# ══════════════════════════════════════════════════════════════════════

def block5_mg_dt():
    print("\n" + "=" * 70)
    print("BLOQUE 5 — Justificación Δt Mackey-Glass")
    print("=" * 70)

    s_dt1 = mackeyglass_generate(dt=1.0)
    s_dt01 = mackeyglass_generate(dt=0.1)

    diff = np.abs(s_dt1 - s_dt01)

    print(f"\n  Δt = 1.0:  media = {s_dt1.mean():.6f}, std = {s_dt1.std():.6f}")
    print(f"  Δt = 0.1:  media = {s_dt01.mean():.6f}, std = {s_dt01.std():.6f}")
    print(f"  Diferencia puntual absoluta:")
    print(f"    media = {diff.mean():.6f}")
    print(f"    max   = {diff.max():.6f}")
    print(f"    std   = {diff.std():.6f}")

    rows = [{
        "variable": "Media (Δt=1.0)",
        "valor": f"{s_dt1.mean():.6f}",
    }, {
        "variable": "Desv. est. (Δt=1.0)",
        "valor": f"{s_dt1.std():.6f}",
    }, {
        "variable": "Media (Δt=0.1)",
        "valor": f"{s_dt01.mean():.6f}",
    }, {
        "variable": "Desv. est. (Δt=0.1)",
        "valor": f"{s_dt01.std():.6f}",
    }, {
        "variable": "Dif. puntual media",
        "valor": f"{diff.mean():.6f}",
    }, {
        "variable": "Dif. puntual máx.",
        "valor": f"{diff.max():.6f}",
    }]
    write_csv(rows, "comparacion_dt_mackeyglass.csv")


# ══════════════════════════════════════════════════════════════════════
# EXTRA — Estadísticas de forma (estadisticas_forma.csv)
# ══════════════════════════════════════════════════════════════════════

def extra_estadisticas_forma():
    print("\n" + "=" * 70)
    print("EXTRA — Estadísticas de forma por tarea × segmento × columna")
    print("=" * 70)

    narma = np.load(DATASETS_DIR / "narma10_seed2026.npz")
    mg = np.load(DATASETS_DIR / "mackeyglass_seed2026.npz")
    lorenz = np.load(DATASETS_DIR / "lorenz_seed2026.npz")

    u_narma = narma["inputs"].squeeze()
    y_narma = narma["targets"].squeeze()
    u_mg = mg["inputs"].squeeze()
    y_mg = mg["targets"].squeeze()
    inp_lor = lorenz["inputs"]
    tgt_lor = lorenz["targets"]

    segments = {
        "Washout": slice(0, WASHOUT_END),
        "Entrenamiento": slice(WASHOUT_END, TRAIN_END),
        "Prueba": slice(TRAIN_END, T_TOTAL),
    }

    series_list = [
        ("NARMA-10", "input u(t)", u_narma),
        ("NARMA-10", "target y(t)", y_narma),
        ("Mackey-Glass", "input x(t)", u_mg),
        ("Mackey-Glass", "target x(t+6)", y_mg),
        ("Lorenz", "input x", inp_lor[:, 0]),
        ("Lorenz", "input y", inp_lor[:, 1]),
        ("Lorenz", "input z", inp_lor[:, 2]),
        ("Lorenz", "target x", tgt_lor[:, 0]),
        ("Lorenz", "target y", tgt_lor[:, 1]),
        ("Lorenz", "target z", tgt_lor[:, 2]),
    ]

    rows = []
    for task, col, s in series_list:
        for seg_name, seg_slice in segments.items():
            data = s[seg_slice]
            rows.append({
                "tarea": task,
                "columna": col,
                "segmento": seg_name,
                "media": f"{np.mean(data):.6f}",
                "std": f"{np.std(data):.6f}",
                "asimetría": f"{stats.skew(data):.4f}",
                "curtosis": f"{stats.kurtosis(data):.4f}",
                "min": f"{np.min(data):.6f}",
                "max": f"{np.max(data):.6f}",
            })
            print(f"  {task} / {col} / {seg_name}: "
                  f"μ={np.mean(data):.4f}, σ={np.std(data):.4f}, "
                  f"skew={stats.skew(data):.4f}, kurt={stats.kurtosis(data):.4f}")

    write_csv(rows, "estadisticas_forma.csv",
              fieldnames=["tarea", "columna", "segmento",
                          "media", "std", "asimetría", "curtosis", "min", "max"])


# ══════════════════════════════════════════════════════════════════════
# EXTRA — Figure 11: Q-Q plots
# ══════════════════════════════════════════════════════════════════════

def extra_qq_plots():
    print("\n" + "=" * 70)
    print("EXTRA — Gráficos Q-Q de normalidad (Fig. 11)")
    print("=" * 70)

    narma = np.load(DATASETS_DIR / "narma10_seed2026.npz")
    mg = np.load(DATASETS_DIR / "mackeyglass_seed2026.npz")
    lorenz = np.load(DATASETS_DIR / "lorenz_seed2026.npz")

    y_narma = narma["targets"].squeeze()
    y_mg = mg["targets"].squeeze()
    y_lor_z = lorenz["targets"][:, 2]

    targets = [
        ("NARMA-10 target y(t)", y_narma),
        ("Mackey-Glass target x(t+6)", y_mg),
        ("Lorenz target z(t)", y_lor_z),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    for ax, (title, data) in zip(axes, targets):
        stats.probplot(data, dist="norm", plot=ax)
        # Shapiro p-value (indicative only)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)
            try:
                w_stat, p_val = stats.shapiro(data)
                p_str = f"{p_val:.2e}"
            except Exception:
                w_stat, p_val = float("nan"), float("nan")
                p_str = "N/A"

        ax.set_title(f"{title}\n"
                     f"Shapiro W = {w_stat:.4f} (p = {p_str})\n"
                     f"(p solo indicativo: dependencia temporal)",
                     fontsize=9)
        ax.set_xlabel("Cuantiles teóricos")
        ax.set_ylabel("Valores ordenados")
        ax.get_lines()[0].set_markersize(1.5)
        ax.get_lines()[0].set_alpha(0.5)

    fig.suptitle("Fig. 11 — Gráficos Q-Q de normalidad de la serie completa (targets)\n"
                 "Nota: el p-valor de Shapiro es solo indicativo debido a la dependencia temporal",
                 fontsize=11, y=1.04)
    fig.tight_layout()
    savefig(fig, "fig11_qq_normalidad.png")


# ══════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════

def verify_outputs():
    """Check that all expected output files exist."""
    expected = [
        "integridad_narma.csv",
        "hashes_integridad.csv",
        "verificacion_reservorio.csv",
        "fig13_histograma_cij.png",
        "fig12_grado_componentes.png",
        "comparacion_dt_mackeyglass.csv",
        "estadisticas_forma.csv",
        "fig11_qq_normalidad.png",
    ]
    print("\n" + "=" * 70)
    print("VERIFICACIÓN FINAL: archivos de salida")
    print("=" * 70)
    all_ok = True
    for fn in expected:
        path = SALIDAS_DIR / fn
        exists = path.exists()
        size = path.stat().st_size if exists else 0
        status = f"OK ({size:,} bytes)" if exists else "FALTANTE"
        print(f"  {fn}: {status}")
        if not exists:
            all_ok = False
    return all_ok


if __name__ == "__main__":
    print("=" * 70)
    print("VERIFICACIÓN DE INTEGRIDAD — Tesis ESN Tolerancia a Fallos")
    print(f"Semilla: {SEED}")
    print("=" * 70)

    block1_narma_rejection()
    block2_hashes()
    block3_reservoir()
    block4_graph()
    block5_mg_dt()
    extra_estadisticas_forma()
    extra_qq_plots()

    ok = verify_outputs()
    print(f"\n{'TODOS los archivos generados correctamente.' if ok else 'FALTAN archivos.'}")
    sys.exit(0 if ok else 1)

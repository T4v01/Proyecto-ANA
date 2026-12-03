# -*- coding: utf-8 -*-
"""analisis_factorial.py — ANOVA por tarea + contrastes C1-C5 con Holm (protocolo Cap. 3).

Protocolo exacto (cap3_metodologia.tex):
- ANOVA de una vía por tarea (6 grupos, n=90 por mecanismo: 3 daños × 30 semillas).
- Diseño de bloques pareados por semilla (misma máscara de daño entre mecanismos).
- Contrastes planificados C1-C5 con corrección de Holm (FWER α=0.05):
    C1: ANA vs SR   (superioridad,      H1: μ_ANA < μ_SR)
    C2: ANA vs ALE  (superioridad,      H1: μ_ANA < μ_ALE)
    C3: ANA vs RAFT (superioridad,      H1: μ_ANA < μ_RAFT)
    C4: ANA vs ENS  (no inferioridad,   H1: μ_ANA − μ_ENS < Δ)
    C5: ANA vs CAO  (no inferioridad,   H1: μ_ANA − μ_CAO < Δ)
  Δ = 0.10 × μ_ref (media NRMSE_post del mecanismo de referencia en la misma tarea).
- τ_rec (discreto, censurado en 16): Kruskal-Wallis por tarea (exploratorio).
- Supuestos: Shapiro-Wilk por grupo y Levene (reportados; ANOVA es robusta con n=90).
"""

import os
import csv
import numpy as np
from scipy import stats

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # raíz experimentacion/
CSV_PATH = os.path.join(BASE, "resultados_factorial", "resultados_experimento.csv")
OUT = os.path.join(BASE, "resultados_factorial", "analisis")
os.makedirs(OUT, exist_ok=True)

TASKS = ["narma10", "mackeyglass", "lorenz"]
MECHS = ["SR", "RAFT", "ENS", "CAO", "ALE", "ANA"]
CONTRASTES = [
    ("C1", "SR", "superioridad"),
    ("C2", "ALE", "superioridad"),
    ("C3", "RAFT", "superioridad"),
    ("C4", "ENS", "no_inferioridad"),
    ("C5", "CAO", "no_inferioridad"),
]
ALPHA_FAMILIA = 0.05


def load_data():
    """{tarea: {mech: array NRMSE_post (90,)}} y pares pareados por (semilla, daño)."""
    filas = []
    with open(CSV_PATH, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            filas.append(r)
    data = {t: {m: [] for m in MECHS} for t in TASKS}
    pareado = {t: {} for t in TASKS}  # (tarea, (semilla, daño)) -> {mech: valor}
    for r in filas:
        t, m = r["tarea"], r["mecanismo"]
        v = float(r["NRMSE_post"])
        data[t][m].append(v)
        key = (int(r["semilla"]), r["nivel_danio"])
        pareado[t].setdefault(key, {})[m] = v
    for t in TASKS:
        for m in MECHS:
            data[t][m] = np.array(data[t][m])
    return data, pareado


def holm(pvals):
    """Corrección de Holm: devuelve p-ajustados en el orden original."""
    m = len(pvals)
    orden = np.argsort(pvals)
    p = np.asarray(pvals, dtype=float)[orden]
    ajustados = np.maximum.accumulate(p * (m - np.arange(m)))
    ajustados = np.minimum(ajustados, 1.0)
    out = np.empty(m)
    out[orden] = ajustados
    return out


def main():
    data, pareado = load_data()

    # ═══ 1. ANOVA por tarea ═══
    print("=" * 78)
    print("ANOVA DE UNA VÍA POR TAREA (NRMSE_post, 6 mecanismos, n=90 c/u)")
    print("=" * 78)
    anova_rows = []
    for t in TASKS:
        grupos = [data[t][m] for m in MECHS]
        F, p = stats.f_oneway(*grupos)
        todos = np.concatenate(grupos)
        ss_b = sum(len(g) * (g.mean() - todos.mean()) ** 2 for g in grupos)
        ss_t = ((todos - todos.mean()) ** 2).sum()
        eta2 = ss_b / ss_t
        shapiros = [stats.shapiro(g).pvalue for g in grupos]
        lev_p = stats.levene(*grupos).pvalue
        anova_rows.append({
            "tarea": t, "F": F, "p": p, "eta2": eta2,
            "shapiro_min_p": min(shapiros), "levene_p": lev_p,
            "significativo": p < 0.05,
        })
        print(f"\n{t.upper()}: F(5,534) = {F:.2f}, p = {p:.3e}, η² = {eta2:.3f}")
        print(f"  Supuestos: Shapiro p mín = {min(shapiros):.2e} | "
              f"Levene p = {lev_p:.3f}")
        print(f"  Medias: " + " | ".join(
            f"{m}={data[t][m].mean():.4f}" for m in MECHS))

    with open(os.path.join(OUT, "anova_por_tarea.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(anova_rows[0].keys()))
        w.writeheader()
        w.writerows(anova_rows)
    print(f"\n[OK] {OUT}/anova_por_tarea.csv")

    # ═══ 2. Friedman (bloques pareados por semilla) — complementario ═══
    print("\n" + "=" * 78)
    print("FRIEDMAN (pareado por (semilla, daño)) — complementario")
    print("=" * 78)
    for t in TASKS:
        claves = sorted(pareado[t].keys())
        col = {m: np.array([pareado[t][k][m] for k in claves]) for m in MECHS}
        stat, p = stats.friedmanchisquare(*[col[m] for m in MECHS])
        print(f"  {t:12s}: χ²_F = {stat:.2f}, p = {p:.3e}")

    # ═══ 3. Contrastes C1-C5 con Holm ═══
    print("\n" + "=" * 78)
    print("CONTRASTES PLANIFICADOS C1-C5 (pareados por (semilla, daño)), Holm α=0.05")
    print("=" * 78)
    filas_c = []
    for t in TASKS:
        claves = sorted(pareado[t].keys())
        col = {m: np.array([pareado[t][k].get(m, np.nan) for k in claves])
               for m in MECHS}
        pvals, info = [], []
        for cid, ref, tipo in CONTRASTES:
            d = col["ANA"] - col[ref]  # pareado
            d = d[~np.isnan(d)]
            delta = 0.10 * col[ref].mean()
            if tipo == "superioridad":
                # H1: μ_ANA < μ_ref  →  H1: diff < 0
                tt, p = stats.ttest_1samp(d, 0.0, alternative="less")
                verdict_stat = f"diff_medio={d.mean():+.5f} (Δn/a)"
                cumple = d.mean() < 0
            else:
                # H1: diff < Δ (no inferioridad)
                tt, p = stats.ttest_1samp(d, delta, alternative="less")
                verdict_stat = f"diff_medio={d.mean():+.5f} < Δ={delta:.5f}"
                cumple = d.mean() < delta
            w_stat, w_p = stats.wilcoxon(d - (0.0 if tipo == "superioridad" else delta),
                                         alternative="less")
            info.append({"tarea": t, "contraste": cid, "referencia": ref,
                         "tipo": tipo, "n_pares": len(d),
                         "diff_medio": d.mean(), "delta": delta,
                         "t": tt, "p_unilateral": p, "p_wilcoxon": w_p,
                         "cumple_punto": cumple,
                         "desc": verdict_stat})
            pvals.append(p)
        ajustados = holm(pvals)
        for row, padj in zip(info, ajustados):
            row["p_holm"] = padj
            row["significativo_holm"] = padj < ALPHA_FAMILIA
            filas_c.append(row)
        print(f"\n{t.upper()}")
        for row, padj in zip(info, ajustados):
            marca = "✓" if padj < ALPHA_FAMILIA else "✗"
            print(f"  {row['contraste']} ANA vs {row['referencia']:4s} "
                  f"({row['tipo']:15s}): {row['desc']:38s} | "
                  f"p={row['p_unilateral']:.2e} → Holm p={padj:.2e} {marca}")

    with open(os.path.join(OUT, "contrastes_holm.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(filas_c[0].keys()))
        w.writeheader()
        w.writerows(filas_c)
    print(f"\n[OK] {OUT}/contrastes_holm.csv")

    # ═══ 4. τ_rec: Kruskal-Wallis por tarea (exploratorio) ═══
    print("\n" + "=" * 78)
    print("τ_rec: KRUSKAL-WALLIS POR TAREA (exploratorio, censura en 16)")
    print("=" * 78)
    filas_tau = []
    with open(CSV_PATH, encoding="utf-8") as f:
        tau_raw = {t: {m: [] for m in MECHS} for t in TASKS}
        for r in csv.DictReader(f):
            tau_raw[r["tarea"]][r["mecanismo"]].append(int(r["tau_rec"]))
    for t in TASKS:
        grupos = [np.array(tau_raw[t][m]) for m in MECHS]
        H, p = stats.kruskal(*grupos)
        filas_tau.append({"tarea": t, "H": H, "p": p,
                          "mean_tau_rec": {m: float(np.mean(tau_raw[t][m]))
                                           for m in MECHS}})
        print(f"  {t:12s}: H = {H:.2f}, p = {p:.3e} | medias τ: " +
              " | ".join(f"{m}={np.mean(tau_raw[t][m]):.1f}" for m in MECHS))
    with open(os.path.join(OUT, "tau_kruskal.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["tarea", "H", "p"])
        w.writeheader()
        w.writerows([{k: v for k, v in r.items() if k != "mean_tau_rec"}
                     for r in filas_tau])
    print(f"\n[OK] {OUT}/tau_kruskal.csv")

    # ═══ 5. Figura: boxplots por tarea ═══
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    colores = ["#9E9E9E", "#EF5350", "#5C6BC0", "#EF6C00", "#43A047", "#2E7D32"]
    for ax, t in zip(axes, TASKS):
        bp = ax.boxplot([data[t][m] for m in MECHS], tick_labels=MECHS,
                        patch_artist=True)
        for patch, c in zip(bp["boxes"], colores):
            patch.set_facecolor(c)
            patch.set_alpha(0.7)
        ax.set_title(t.upper(), fontweight="bold")
        ax.set_ylabel("NRMSE_post" if t == TASKS[0] else "")
        ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fig_path = os.path.join(OUT, "boxplot_factorial.png")
    plt.savefig(fig_path, dpi=200)
    plt.close()
    print(f"[OK] {fig_path}")

    # ═══ 6. Veredicto resumido ═══
    print("\n" + "=" * 78)
    print("VEREDICTO (C2 es el contraste decisivo: el criterio de coactividad aporta)")
    print("=" * 78)
    for row in filas_c:
        if row["contraste"] in ("C1", "C2"):
            print(f"  {row['contraste']} ANA vs {row['referencia']:4s} "
                  f"[{row['tarea']:12s}]: Holm p={row['p_holm']:.2e} → "
                  f"{'SIGNIFICATIVO ✓' if row['significativo_holm'] else 'no significativo ✗'}")


if __name__ == "__main__":
    main()

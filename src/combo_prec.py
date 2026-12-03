# -*- coding: utf-8 -*-
"""combo_prec.py — Prueba de combinación: correlación parcial × presupuesto reducido."""
import numpy as np
from src.experimento_ronda2 import run_single, TASKS, CALIBRATION_SEEDS
from src.datasets import load_task

ds = {t: load_task(t) for t in TASKS}
for name, kw in [("prec-s50", dict(coa_mode="partial", budget_scale=0.5)),
                 ("prec-s25", dict(coa_mode="partial", budget_scale=0.25))]:
    for task in TASKS:
        vals = [run_single(task, ds[task], s, kw)["NRMSE_post"]
                for s in CALIBRATION_SEEDS]
        print(f"{name:9s} {task:12s} mean={np.mean(vals):.6f} "
              f"median={np.median(vals):.6f}", flush=True)

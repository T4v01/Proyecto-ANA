# -*- coding: utf-8 -*-
"""datasets.py — Carga de datasets verificados desde ../datos/."""

import os
import numpy as np


def load_task(task_name):
    """Carga un dataset desde ../datos/.
    
    Devuelve dict con:
        'inputs': (T, K_in) array
        'targets': (T, L) array
        'name': str
    """
    # Ruta relativa desde src/ hacia datos/
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(base_dir, "datos")
    path = os.path.join(data_dir, f"{task_name}_seed2026.npz")
    
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset no encontrado: {path}")
    
    d = np.load(path)
    return {
        'inputs': d["inputs"].astype(np.float64),
        'targets': d["targets"].astype(np.float64),
        'name': task_name,
    }

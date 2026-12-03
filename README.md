# Proyecto ANA: Mecanismo de reconexión inspirado en anastomosis fúngica para ESN con daño por eliminación de nodos

## Descripción

Este repositorio implementa una Echo State Network (ESN) con daño por eliminación de nodos y seis mecanismos de reparación por reconexión, incluyendo ANA (Anastomosis Network Adaptation), inspirado en la anastomosis fúngica. El proyecto evalúa la tolerancia a fallos de cada mecanismo mediante un diseño factorial sobre tres tareas de series temporales.

## Estructura del repositorio

```
.
├── src/
│   ├── esn_core.py                      # Núcleo ESN: build_reservoir, run_reservoir, ridge_fit, apply_damage, rescale_spectral
│   ├── datasets.py                      # Carga de .npz desde datos/
│   ├── metrics.py                       # nrmse, tau_rec con RLS en línea
│   ├── runner.py                        # CLI del factorial: --tasks --mechanisms --seeds --damage-levels --out
│   ├── mechanisms/                      # Mecanismos de reparación (registry MECHANISMS)
│   │   ├── sr.py                        # Simple Rewiring
│   │   ├── raft.py                      # Random Attachment From Target
│   │   ├── ens.py                       # Ensemble
│   │   ├── cao.py                       # Coactivation
│   │   ├── ale.py                       # Adaptive Link Enhancement
│   │   └── ana.py                       # Anastomosis Network Adaptation
│   ├── calibracion_ana.py               # Calibración de hiperparámetros ANA
│   ├── experimento_residuales.py        # Análisis de residuales
│   ├── experimento_ronda2.py            # Segunda ronda de experimentos
│   ├── experimento_final_ronda.py       # Ronda final de evaluación
│   ├── combo_prec.py                    # Combinaciones de precisión
│   ├── analisis_factorial.py            # Análisis estadístico factorial
│   ├── diagnostico1.py                  # Diagnóstico y validación
│   └── graficas_pipeline.py             # Visualizaciones
├── tests/
│   └── test_invariantes.py              # 10 tests de invariantes del sistema
├── datos/                               # Datasets con seed 2026
│   ├── narma10_seed2026.npz
│   ├── mackeyglass_seed2026.npz
│   └── lorenz_seed2026.npz
├── resultados/                          # Resultados experimentales
├── resultados_factorial/                # Resultados del diseño factorial
├── referencias/                         # Hashes de referencia y verificación
├── logs/
│   └── bitacora.md                      # Bitácora del proyecto
├── compare_parity.py                    # Script de comparación de paridad
├── requirements.txt                     # Dependencias Python
└── README.md
```

## Configuración ANA calibrada (congelada)

```python
lambda_ana = 0.5          # Equilibrio exploración-explotación
gamma = 0.25              # Tasa de consolidación
coa_mode = "partial"      # Modo de coalescencia parcial
budget_scale = 0.25       # Escala de presupuesto de reconexión
```

Esta configuración fue determinada mediante calibración sistemática y permanece constante en todos los experimentos de evaluación.

## Protocolo de seeds

- **Seed de datos**: 2026 (fija para generación de los tres datasets .npz)
- **Seeds de desarrollo**: 1-10 (calibración y exploración)
- **Seeds de evaluación**: 1001-1030 (30 réplicas independientes)

## Requisitos

- Python 3.8+
- NumPy ≥ 2.0
- SciPy ≥ 1.10
- Matplotlib ≥ 3.8
- pytest ≥ 8.0

## Instalación

```bash
git clone https://github.com/T4v01/Proyecto-ANA.git
cd Proyecto-ANA
python -m venv venv && source venv/bin/activate   # Linux/macOS
# python -m venv venv ; .\venv\Scripts\Activate.ps1  # Windows PowerShell
pip install -r requirements.txt
```

## Verificación de la instalación

```bash
# Ejecutar suite de pruebas (10 tests de invariantes)
PYTHONPATH=src python -m pytest tests/ -q

# Ejecutar experimento de demostración (2 seeds × 1 nivel de daño × 6 mecanismos × 3 tareas = 36 runs)
PYTHONPATH=src python -m src.runner --seeds 2 --damage-levels 0.20 --out resultados_demo
```

## Uso del runner

El script `src/runner.py` orquesta el diseño factorial completo:

```bash
# Ayuda completa
PYTHONPATH=src python -m src.runner --help

# Ejemplo: evaluar todos los mecanismos en las tres tareas con 5 seeds y dos niveles de daño
PYTHONPATH=src python -m src.runner --tasks narma10 mackeyglass lorenz \
                                     --mechanisms sr raft ens cao ale ana \
                                     --seeds 5 \
                                     --damage-levels 0.15 0.20 \
                                     --out resultados_custom

# El runner genera automáticamente:
# - modelo_esn.npz (reservorio congelado)
# - resultados_experimento.csv (todas las corridas)
# - resumen_por_mecanismo.csv (estadísticas agregadas)
```

## Decisión sobre GPU

**Decisión cerrada**: el proyecto utiliza **CPU únicamente**. El entrenamiento de ESN con Ridge Regression es un problema analítico (solución cerrada mediante SVD/Cholesky) que no se beneficia de paralelización GPU. NumPy con BLAS optimizado es suficiente para matrices de ~1000×1000.

## Licencia

No declarada. Este proyecto es parte de una investigación académica.

## Autor

Gustavo (T4v01)

---

**Nota**: Los resultados del diseño factorial completo (1620 corridas) se encuentran en `resultados_factorial/`. Los datasets en `datos/` están incluidos para garantizar reproducibilidad exacta.

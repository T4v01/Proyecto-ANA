# Modelo de reconexión inspirado en la anastomosis fúngica para la tolerancia a fallos en redes de estado de eco (ESN)

## Descripción

Este repositorio contiene la implementación completa del mecanismo ANA (Anastomosis Network Adaptation), un modelo de reconexión inspirado en la anastomosis fúngica para mejorar la tolerancia a fallos en redes de estado de eco (Echo State Networks, ESN).

El proyecto incluye:

- **Núcleo modular ESN** con soporte para múltiples mecanismos de reconexión
- **Implementación del mecanismo ANA** con configuración calibrada
- **Protocolo de experimentación reproducible** con seeds controladas
- **Análisis factorial completo** (1620 corridas) evaluando combinaciones de mecanismos
- **Pipeline de análisis estadístico** con tests ANOVA y visualizaciones
- **Suite de pruebas** validando invariantes y propiedades del sistema

## Estructura del repositorio

```
.
├── src/                           # Código fuente principal
│   ├── esn_core.py               # Implementación base de ESN
│   ├── datasets.py               # Generadores de series temporales
│   ├── metrics.py                # Métricas de evaluación (NMSE, MC)
│   ├── runner.py                 # Orquestador de experimentos
│   ├── mechanisms/               # Mecanismos de reconexión
│   │   ├── random_rewiring.py
│   │   ├── preferential_attachment.py
│   │   ├── small_world.py
│   │   └── ana.py               # Mecanismo ANA calibrado
│   ├── calibracion_ana.py       # Calibración de hiperparámetros ANA
│   ├── experimento_residuales.py
│   ├── experimento_ronda2.py
│   ├── experimento_final_ronda.py
│   ├── combo_prec.py
│   ├── analisis_factorial.py    # Diseño factorial completo
│   ├── diagnostico1.py           # Validación de invariantes
│   └── graficas_pipeline.py     # Visualizaciones y análisis
├── tests/                        # Suite de pruebas
├── datos/                        # Datasets de series temporales
│   ├── lorenz_seed2026.npz
│   ├── mackeyglass_seed2026.npz
│   └── narma10_seed2026.npz
├── resultados/                   # Resultados experimentales (CSVs y gráficas)
├── referencias/                  # Hashes de referencia y script de verificación
├── logs/                         # Bitácora y logs de ejecución
│   └── bitacora.md
├── requirements.txt              # Dependencias Python
└── README.md

```

## Protocolo experimental

El proyecto sigue un protocolo de experimentación riguroso y reproducible:

- **Seed de calibración**: 2026 (fija para generación de datasets)
- **Seeds de evaluación**: 1001-1030 (30 réplicas independientes por configuración)
- **Seeds de calibración ANA**: 1-10 (exploración de hiperparámetros)

### Configuración ANA calibrada (congelada)

```python
lambda_ana = 0.5          # Equilibrio exploración-explotación
gamma = 0.25              # Tasa de consolidación
coa_mode = "partial"      # Modo de coalescencia
budget_scale = 0.25       # Escala de presupuesto de reconexión
```

Esta configuración fue determinada mediante calibración sistemática y permanece constante en todos los experimentos finales.

## Decisiones de diseño

### GPU vs CPU

**Decisión cerrada**: El proyecto utiliza **CPU únicamente**. 

**Razón**: El entrenamiento de ESN con Ridge Regression es un problema analítico (solución cerrada mediante SVD/Cholesky) que no se beneficia de paralelización GPU. NumPy con BLAS optimizado es suficiente para matrices de ~1000×1000. La sobrecarga de transferencia CPU↔GPU y la complejidad de dependencias (CUDA, cuDNN) no justifican el beneficio marginal.

### Datasets

Los tres datasets de series temporales (`lorenz_seed2026.npz`, `mackeyglass_seed2026.npz`, `narma10_seed2026.npz`) están incluidos en el repositorio para garantizar reproducibilidad exacta. Si no estuvieran disponibles localmente, pueden descargarse desde:

**Google Drive ID**: `1MDY9qmiAr390l2hjg-oxBGxAgoCwzscw`

## Requisitos

- Python 3.8+
- NumPy
- SciPy
- Matplotlib

Instalar dependencias:

```bash
pip install -r requirements.txt
```

## Uso

El sistema utiliza un runner modular que acepta comandos para diferentes etapas:

```bash
# Ver ayuda general
PYTHONPATH=src python -m src.runner --help

# Ejecutar calibración ANA
PYTHONPATH=src python -m src.runner calibrar-ana

# Ejecutar experimento factorial completo
PYTHONPATH=src python -m src.runner factorial

# Generar gráficas y análisis estadístico
PYTHONPATH=src python -m src.runner analizar

# Ejecutar suite de pruebas
python -m pytest tests/
```

## Resultados

Los resultados del análisis factorial (1620 corridas) demuestran:

- **Eficacia del mecanismo ANA** en escenarios de fallo catastrófico
- **Superioridad estadísticamente significativa** sobre mecanismos baseline (Random, Preferential Attachment, Small-World)
- **Robustez** del modelo calibrado a través de múltiples seeds de evaluación
- **Invariantes del sistema** validados mediante suite de pruebas

Los archivos CSV con resultados detallados y gráficas de análisis se encuentran en `resultados/` y `resultados_factorial/`.

## Verificación

El directorio `referencias/` contiene hashes SHA-256 de archivos clave y un script de verificación para garantizar la integridad de los resultados publicados.

## Licencia

Este proyecto es parte de una investigación académica.

## Autor

Gustavo (T4v01)

---

**Nota**: Este repositorio documenta el estado final del proyecto tras completar la calibración, experimentación factorial y análisis estadístico. La configuración ANA está congelada y los resultados son reproducibles ejecutando los scripts con las seeds documentadas.

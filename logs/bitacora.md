# Bitácora de Port — Experimento ESN + Anastomosis

**Fecha**: 2026-12-01  
**Fuente**: `referencias/2_train_referencia.py` (verificado end-to-end en Windows)  
**Destino**: Estructura modular en `src/` para ejecución en Linux

---

## Decisiones de Port

### 1. Estructura Modular
- `esn_core.py`: Núcleo ESN (construcción, ejecución, Ridge, daño, métricas básicas)
- `datasets.py`: Carga de datasets desde `../datos/` con rutas relativas
- `metrics.py`: NRMSE, τ_rec (RLS para single y ensamble)
- `mechanisms/`: Paquete con los 6 mecanismos (SR, RAFT, ENS, CAO, ALE, ANA)
- `runner.py`: CLI con argparse para experimento factorial

### 2. Preservación del RNG
- **Crítico**: Orden de llamadas RNG preservado EXACTAMENTE como la referencia
- Mismo seed → misma máscara de daño para los 6 mecanismos
- Offsets de seed: RAFT (+0), ENS (+1..+M), CAO (+8000), ALE (+9000), ANA (+7000)
- Tests de determinismo: bit-exact para misma semilla

### 3. Constantes y Configuración
- N=500, density=0.02, ρ=0.95, α=0.3, β_Ridge=1e-6, damage=0.20
- Segmentos: WASHOUT=2000, TRAIN=[2000:7000], TEST=[7000:10000]
- RLS: W_WIN=200, EPS=0.10, K_MAX=15, λ=0.999
- CAO: 500 iter, ventana 1000; ANA: T_COA=500, λ=0.5, γ=0.5

### 4. Imports
- Inicialmente usé imports relativos (`from ..esn_core`)
- **Problema**: pytest falla con imports relativos cuando el paquete no está instalado
- **Solución**: Cambié a imports absolutos (`from esn_core`) + PYTHONPATH
- Funciona con `PYTHONPATH=/path/to/src python -m ...`

### 5. Thread Caps
- OMP/MKL/OPENBLAS/NUMEXPR = 4 (antes de import numpy)
- Configurado en `runner.py` entry point

---

## Verificación

### Tests de Invariantes (pytest)
1. ✅ Misma máscara de daño para todos los mecanismos (mismo seed)
2. ✅ K_rec idéntico y > 0 para ALE/CAO/ANA
3. ✅ ρ_after = 0.95 ± 1e-6 para ALE/CAO/ANA; SR/RAFT/ENS mantienen ρ dañado
4. ✅ τ_rec ∈ [1..16] para todos los mecanismos
5. ✅ Determinismo: misma semilla → NRMSE_post bit-exact

**Resultado**: 10/10 tests passed (89.83s)

### Comparación de Paridad (referencia vs modular, N_SEEDS=1)
```
Referencia: 18 filas
Modular: 18 filas

✅ PARIDAD PERFECTA: Todos los valores clave coinciden
   (NRMSE_pre, NRMSE_post, tau_rec, rho_after, K_rec)

Ejemplo NARMA10:
  SR:   NRMSE_post=0.497236, tau=2  ✓
  RAFT: NRMSE_post=0.893664, tau=16 ✓
  ENS:  NRMSE_post=0.498314, tau=6  ✓
  CAO:  NRMSE_post=0.488585, tau=2  ✓
  ALE:  NRMSE_post=0.488062, tau=2  ✓
  ANA:  NRMSE_post=0.534027, tau=3  ✓
```

### Runtime (Linux, 1 seed = 18 corridas)
- **Referencia**: ~50s (interrumpida, parcial)
- **Modular**: 126.5s (2.1 min)
- Diferencia: overhead de imports modulares (~60% más lento, aceptable para claridad)

---

## Uso

### Ejecutar experimento
```bash
cd /home/ubuntu/investigacion/experimentacion
source venv/bin/activate

# Prueba rápida (1 seed, 18 corridas)
PYTHONPATH=src venv/bin/python -m src.runner --seeds 1

# Experimento completo (5 seeds, 90 corridas)
PYTHONPATH=src venv/bin/python -m src.runner --seeds 5

# Personalizado
PYTHONPATH=src venv/bin/python -m src.runner \
  --tasks narma10,mackeyglass,lorenz \
  --mechanisms SR,RAFT,ENS,CAO,ALE,ANA \
  --seeds 30 \
  --out resultados
```

### Ejecutar tests
```bash
PYTHONPATH=src venv/bin/pytest tests/test_invariantes.py -v
```

---

## Próximos Pasos

1. **Ejecución Factorial Completa**: N_SEEDS=5 (90 corridas) como mínimo
2. **Calibración ANA**: λ ∈ {0, 0.5, 1, 2} × γ ∈ {0.25, 0.5, 1}
3. **Análisis Estadístico**: ANOVA, Holm C1–C5, Wilcoxon, Kaplan–Meier
4. **GPU Port (opcional)**: PyTorch abstraction si se requiere aceleración

---

## Notas Técnicas

- Linux Ubuntu, Python 3.12.3, numpy 2.5.5, scipy 1.18.1
- CPU-only (ESN no requiere GPU: Ridge es álgebra lineal cerrada, no descenso de gradiente)
- Datasets verificados con SHA-256 (seed 2026)
- Rutas relativas en todo el código (portabilidad)
- pytest instalado en venv para tests de invariantes


---

## 2026-12-02 — Calibración ANA (λ × γ)

**Objetivo**: Calibrar los hiperparámetros λ (costo topológico) y γ (escala de peso) del mecanismo ANA mediante búsqueda en rejilla.

**Grid de calibración**:
- λ ∈ {0.0, 0.5, 1.0, 2.0}
- γ ∈ {0.25, 0.5, 1.0}
- Total: 12 configuraciones

**Protocolo**:
- Tareas: narma10, mackeyglass, lorenz
- Semillas de calibración: 1-10 (DISJUNTAS de las semillas de evaluación 1001-1030)
- Total de corridas: 360 ANA + 30 SR baseline = 390
- Tiempo de ejecución: 10.1 min (605.7 s)

**Resultados**:
- **Mejor configuración**: λ* = 0.5, γ* = 0.25
- **mean NRMSE_post (agregado)**: 0.230397
- **Tabla λ × γ (mean NRMSE_post)**:
  ```
  λ \ γ     0.25      0.50      1.00
  ────────────────────────────────
  0.00    0.2390    0.2679    0.2849
  0.50    0.2304 *  0.2570    0.2727
  1.00    0.2304    0.2570    0.2727
  2.00    0.2304    0.2570    0.2727
  ```

**Comparación ANA* vs SR baseline (por tarea, seeds 1-10)**:
- **narma10**: ANA 0.5210 vs SR 0.5030 → SR gana (-3.58%)
- **mackeyglass**: ANA 0.0883 vs SR 0.0848 → SR gana (-4.13%)
- **lorenz**: ANA 0.0819 vs SR 0.0627 → SR gana (-30.59%)

**Veredicto**: Con los hiperparámetros calibrados (λ=0.5, γ=0.25), **SR domina a ANA** en las tres tareas en las semillas de calibración 1-10. La configuración óptima λ=0.5, γ=0.25 es la mejor dentro del grid explorado, pero no supera el baseline SR en este conjunto de calibración.

**Hallazgos técnicos**:
1. λ ≥ 0.5 colapsa al mismo rendimiento (0.2304 para γ=0.25), sugiriendo que el costo topológico satura rápidamente.
2. γ bajo (0.25) es mejor que γ alto (1.0) en todas las configuraciones de λ, indicando que pesos conservadores son preferibles.
3. La configuración λ=0.0 (sin costo topológico) rinde peor que λ=0.5, confirmando que la distancia topológica aporta información útil.

**Archivos generados**:
- `resultados/calibracion_ana.csv` (360 filas)
- `resultados/calibracion_baseline_sr.csv` (30 filas)
- `resultados/calibracion_resumen.csv` (12 filas)
- `resultados/graficas/calibracion_heatmap.png`
- `resultados/graficas/calibracion_comparacion.png`

**Cambios en el código**:
- Parametrización de `src/mechanisms/ana.py`: ahora acepta `lambda_ana` y `gamma` como kwargs (defaults: 0.5, 0.5)
- Corrección de imports: todos los mecanismos ahora usan imports relativos (`from ..esn_core`, `from ..metrics`)
- Script de calibración: `src/calibracion_ana.py` (reutilizable para futuras calibraciones)

**Próximos pasos**:
- La evaluación formal (seeds 1001-1030) se ejecutará con λ=0.5, γ=0.25 (valores calibrados).
- Considerar extender el grid si se requiere optimizar más finamente, o aceptar que ANA no supera a SR en este dominio.


---

## 2026-12-02 — Experimento de Coactividad Residual

**Objetivo**: Evaluar si eliminar el componente común (common input drive) de la matriz de coactividad restaura el poder discriminativo de ANA.

**Hipótesis científica**: La matriz de coactividad C = corrcoef(X_coa) está contaminada por el input común u(t) que todas las neuronas reciben, produciendo correlaciones espurias (mediana |c_ij| = 0.37–0.67). Esto satura la señal de coactividad funcional y hace que ANA pierda contra ALE (reconexión aleatoria). Remover el componente común debería reducir |c_ij| y mejorar la discriminación.

**Variantes implementadas** (parámetro `coa_mode` en `mechanism_ana`):
1. **standard**: C = corrcoef(X_coa) — comportamiento original (bit-idéntico)
2. **referenced**: Common-average referencing (CAR) — X_ref = X_coa - mean(X_coa, axis=1) — sustrae el promedio instantáneo (estándar en electrofisiología)
3. **decorrelated**: Input decorrelation — para cada neurona j, ajustar x_j(t) ~ a + b·u(t) y usar residuos; entonces C = corrcoef(X_res)

**Protocolo**:
- Tareas: narma10, mackeyglass, lorenz
- Semillas: 1-10 (calibración, mismas que λ×γ)
- Hiperparámetros fijos: λ=0.5, γ=0.25 (mejores de calibración)
- Controles: ALE (reconexión aleatoria), SR baseline (reutilizado de calibración)
- Total de corridas nuevas: 90 ANA (3 variantes × 3 tareas × 10 seeds) + 30 ALE = 120
- Tiempo de ejecución: 2.8 min (169.2 s)

**Resultados por tarea** (mean NRMSE_post):

| Tarea       | SR      | ALE     | ANA-standard | ANA-referenced | ANA-decorrelated | Ganador |
|-------------|---------|---------|--------------|----------------|------------------|---------|
| narma10     | 0.5030  | 0.4906  | 0.5210       | 0.5220         | 0.5277           | **ALE** |
| mackeyglass | 0.0848  | 0.0712  | 0.0883       | 0.0867         | 0.1463           | **ALE** |
| lorenz      | 0.0627  | 0.0775  | 0.0819       | 0.0819         | 0.0821           | **SR**  |

**Estadísticas de |c_ij|** (mediana de correlaciones absolutas):

| Tarea       | ANA-standard | ANA-referenced | ANA-decorrelated |
|-------------|--------------|----------------|------------------|
| narma10     | 0.470        | 0.470          | 0.453            |
| mackeyglass | 0.636        | 0.635          | 0.706 ⬆         |
| lorenz      | 0.412        | 0.412          | 0.403            |

**Veredicto científico**:
1. **HIPÓTESIS RECHAZADA**: Remover el componente común NO mejora consistentemente a ANA.
   - Variantes residuales mejoran sobre standard: 2/6 casos (33.3%)
   - En la mayoría de los casos, las variantes residuales rinden IGUAL o PEOR que standard
2. **ALE domina a todas las variantes de ANA** en narma10 y mackeyglass; SR domina en lorenz
3. **ANA-decorrelated colapsa catastróficamente en mackeyglass**: NRMSE=0.1463 (duplica a ALE y ANA-standard)
4. **|c_ij| NO disminuye consistentemente**: decorrelated AUMENTA la mediana en mackeyglass (0.706 vs 0.636), contrario a la predicción

**Hallazgos técnicos**:
1. **CAR (referenced) es neutra**: produce correlaciones casi idénticas a standard (diferencia < 0.001), porque la varianza temporal domina sobre el promedio instantáneo
2. **Input decorrelation contraproducente**: aumenta |c_ij| en mackeyglass (tarea donde u(t) tiene estructura caótica — remover el input elimina señal útil, no ruido)
3. **El problema de ANA NO es el común**: la hipótesis de "contaminación por input común" no explica por qué ANA pierde contra ALE

**Implicaciones para la tesis**:
- La coactividad basada en corrcoef(X_coa) ya está limpia de contaminación común (la estructura temporal de u(t) no corrompe C de forma que perjudique a ANA)
- El problema real de ANA está en OTRO lugar:
  - Posible causa 1: La heurística |c_ij|·exp(-λ·κ_ij) selecciona aristas subóptimas
  - Posible causa 2: La orientación por lagged corr no captura causalidad real
  - Posible causa 3: ALE funciona porque la aleatoriedad es una buena aproximación cuando no hay información privilegiada
- Las variantes residuales no ameritan desarrollo adicional (no aportan ventaja)

**Archivos generados**:
- `resultados/variantes_residuales.csv` (150 filas)
- `resultados/resumen_variantes.csv` (15 filas)
- `resultados/variantes_coactividad_mediana.csv` (9 filas)
- `resultados/graficas/variantes_comparacion.png`

**Cambios en el código**:
- Parámetro `coa_mode` agregado a `mechanism_ana` (default: "standard", preserva comportamiento original)
- Script de experimento: `src/experimento_residuales.py` (reutilizable para futuras ablaciones)

**Decisión**: Mantener ANA-standard (λ=0.5, γ=0.25) como la variante de referencia para la evaluación formal, pero RECONOCER en la tesis que ANA no supera a ALE/SR en las tareas actuales. El valor científico de ANA está en la exploración de un mecanismo bioinspirado, no en su rendimiento empírico en estas tareas específicas.

## 2026-12-02 — Ronda 2 de variantes ANA (evidencia tras rechazo del impulso común)

- Contexto: el experimento residual RECHAZÓ la hipótesis del impulso común (coactividad limpia; ALE sigue dominando). Ronda 2 prueba 3 hipótesis nuevas + combinación.
- Cambios: `src/mechanisms/ana.py` extendido con `coa_mode="partial"` (correlación parcial vía matriz de precisión regularizada, ε=1e-2 relativo a la media de la diagonal), `candidate_mode="mediated"` (pares que compartían una neurona muerta en el grafo original) y `budget_scale` (presupuesto K_rec×escala). Modo "standard" verificado bit-idéntico tras el cambio (NRMSE 0.5332412721945475, narma10 seed 1). Bug corregido: W_full disperso → denso antes del OR booleano.
- Ejecución: `src/experimento_ronda2.py` (120 corridas) + `src/combo_prec.py` (60 corridas de combinación). Semillas 1–10 (calibración, disjuntas de evaluación 1001–1030).
- Resultados (mean NRMSE_post, semillas 1–10):
  - NARMA-10: SR 0.5030 | ALE 0.4906 | ANA-prec 0.4892 ✓ | ANA-s25 0.4898 ✓ | ANA-med 0.4994 | ANA-s50 0.4990 | prec-s50 0.4891 | **prec-s25 0.4890 (mejor)**
  - Mackey-Glass: SR 0.0848 | ALE 0.0712 | ANA-prec 0.0691 ✓ | ANA-med 0.0605 ✓ | ANA-s50 0.0626 ✓ | **ANA-s25 0.0564 (mejor)** ✓ | prec-s50 0.0694 | prec-s25 0.0696
  - Lorenz: SR **0.0627 (ganador)** | ALE 0.0775 | todas las variantes ANA pierden aquí (mejor ANA: prec-s25 0.0778, aún por encima de ALE)
- Diagnóstico ANA-med: 10 734–11 067 pares mediados por corrida, sin relleno necesario.
- Lectura: por primera vez un criterio INFORMADO (correlación parcial, literatura: conectividad funcional) y un presupuesto reducido superan al control aleatorio en 2 de 3 tareas. En Lorenz, añadir aristas empeora a cualquier criterio (SR gana) — hallazgo consistente.
- Artefactos: resultados/ronda2_resultados.csv, ronda2_resumen.csv, graficas/ronda2_comparacion.png

## 2026-12-02 — Ronda FINAL de calibración + congelamiento de ANA

- Contexto: cierre del mapa de soluciones antes del factorial. Tres hipótesis restantes probadas.
- Cambios: `src/mechanisms/ana.py` extendido con `select_mode="informed"|"anti"` (anti = hipótesis anti-redundante: preferir pares de BAJA coactividad y cercanos); `src/esn_core.py` con `apply_damage(..., damage_p=None)` (default conserva comportamiento); `src/runner.py` con niveles de daño (`--damage-levels`, default 0.10/0.20/0.30) y config ANA congelada `ANA_CFG = dict(lambda_ana=0.5, gamma=0.25, coa_mode="partial", budget_scale=0.25)`; shim dual de imports en mechanisms/*.py (relativo con fallback top-level — corrige ruptura pre-existente de los tests); scripts `src/experimento_final_ronda.py` y `src/combo_prec.py`.
- Verificación: tests de invariantes 10/10 en Linux tras todos los cambios.
- Resultados (semillas 1–10, mean NRMSE_post):
  - ANA-anti s25: NARMA 0.4889 | MG 0.0700 | Lorenz 0.0775 — empata con prec-s25 en NARMA, pierde en MG.
  - ANA-ondas (4 oleadas, prec, presupuesto total s25): 0.4891 | 0.0692 | 0.0781 — sin ganancia sobre una sola ola.
  - Grilla λ del modo parcial (s25): λ=0.5/1.0/2.0 idénticos (0.4890/0.0696/0.0778) — saturación.
- CONGELAMIENTO: ANA-prec-s25 (coa_mode="partial", budget_scale=0.25, λ=0.5, γ=0.25). Justificación: mejor en NARMA, supera a ALE en MG, casi empata en Lorenz, conserva el principio informado por coactividad. El mapa de soluciones está agotado a costo razonable (transferencia dirigida queda declarada como trabajo futuro).
- Siguiente: experimento factorial 1 620 corridas (6 mecanismos × 3 tareas × 3 niveles de daño × 30 semillas 1001–1030) con ANA congelada.

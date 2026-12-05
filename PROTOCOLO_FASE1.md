# PROTOCOLO FASE 1 — Mapa de margen de reparación

**Fecha de congelamiento:** 2026-12-05
**Estado:** protocolo comprometido ANTES de ejecutar cualquier corrida de la campaña.
**Regla rectora:** nada de lo que sigue se modifica durante la campaña; los resultados se
reportan todos, incluidos los negativos.

## 1. Valores congelados (elección documentada, anterior a este protocolo)

| Valor | Elección | Evidencia |
|---|---|---|
| `input_scale` | 1.2 | Regla R1 pre-declarada; red intacta; semillas de desarrollo 3001–3010; solo NRMSE_pre |
| ρ de diseño por tarea (ρ*) | **NARMA 1.00 · Mackey-Glass 1.05 · Lorenz 0.75** | Barrido fino (malla 0.05, semillas 3001–3010, input 1.2); regla pre-declarada: argmin con IC; centroide del meseta plana si hay solapamiento (Lorenz: meseta 0.70–0.80). **Chequeo de eco exigido y verificado**: NARMA ρ=1.00 eco 10/10 (ρ=1.05 falla en 3 semillas → excluido); MG ρ=1.05 eco 10/10; Lorenz ρ*<1 (sin riesgo). MG ρ=1.10 excluido (falla eco en semillas) |
| β (regla, a seleccionar mecánicamente en el paso 0) | grilla log β ∈ {1e-8 … 1e-2}; por tarea, red intacta ρ=ρ*, semillas 3001–3010; **NRMSE en validación = últimos 1 000 pasos del segmento de entrenamiento (6000–7000)** — jamás el segmento de prueba; argmin de la media; un único β por tarea para TODOS los mecanismos | Regla fijada aquí; la selección es mecánica |
| Semillas confirmatorias de la campaña | **4001–4030** (disjuntas de 1–10 calibración, 1001–1030 y 2001–2030 confirmatorias previas, 3001+ desarrollo) | — |

## 2. Resultado primario (declarado)

Por escenario s y nivel de daño d, sobre las 30 semillas 4001–4030:

```
G = (NRMSE_SR-RS(ρ*) − NRMSE_techo(s,d)) / NRMSE_SR-RS(ρ*)
```

- IC bootstrap 95 % (10 000 remuestreos de semillas).
- **Hay margen** si IC_low > 0.10 · **Sin margen** si IC_high < 0.10 · **Inconcluso** en otro caso.
- Los mecanismos (ANA, ALE-equalizado, ANA-F en Fase 2) SOLO se comparan donde haya margen.

### Definiciones de techo por escenario
- Lectura re-entrenada: techo = NRMSE de la red **intacta** (ρ=ρ*) con readout re-entrenado.
- Lectura congelada: techo = NRMSE de la red intacta **con su readout original** (entrenado
  en la red intacta, sin columnas muertas, aplicado tal cual).

## 3. Escenarios (familia cerrada — corrección de Holm sobre TODA la familia primaria)

- **E1 — Curva de daño × tamaño**: daño ∈ {0.30, 0.40, 0.50, 0.60, 0.70} × N ∈ {100, 200, 500}
  × 3 tareas (45 celdas). Por celda: healthy@ρ*, SR (sin reescalar), SR-RS@ρ*, techo.
  *Covariable: fragmentación de la red dañada (componentes conexas, csgraph).*
- **E2 — Lectura congelada y pocos datos**: readout entrenado en la red intacta, aplicado sin
  re-entrenar a los estados dañados/reparados; y re-entrenamiento con tamaños fijos
  n ∈ {100, 500, 2000} muestras. Daño ∈ {0.20, 0.40}, N = 500, 3 tareas. Mecanismos en
  escenarios con margen: SR-RS@ρ*, ANA@ρ*, ALE-eq@ρ*.
- **E3 — Métricas de cola (secundarias)**: p95 del NRMSE_post y tasa de fallo
  (fallo = NRMSE_post > 1.10 × NRMSE_pre — el umbral de recuperación de la tesis) en todas
  las celdas de E1/E2. Secundarias: no reciben corrección de la familia primaria; se
  reportan con su IC y la etiqueta de exploratorias.

## 4. Contrastes secundarios (solo en celdas con margen)

Superioridad pareada (30 pares) con Holm sobre los contrastes ejecutados; TOST con
Δ = 10 % relativo a la referencia de la celda. ANA-F queda para Fase 2, condicionado a
que E2 (lectura congelada) muestre margen.

## 5. Reglas de parada y de honestidad

1. Si tras E1 **ninguna celda** tiene margen → el mapa concluye "sin margen de reparación
   en el espacio explorado" y la Fase 2 no se justifica; se reporta el mapa completo.
2. Ningún parámetro se ajusta contra resultados; cualquier desviación del protocolo se
   registra en la bitácora con su motivo y fecha.
3. El factorial original (ρ=0.95) se conserva como resultado confirmatorio; se declara que
   ρ=0.95 era subóptimo para MG (ρ*≈1.05) y Lorenz (ρ*≈0.75), medido con la red intacta.
   La réplica reducida de TOST a ρ* (si E1/E2 lo habilitan) prueba que la equivalencia no
   dependía de una calibración pobre.
4. Anotaciones metodológicas heredadas: el análisis de truncado por componentes requiere
   versión **sin centrar** con sanidad k=N′ (la versión z-scoreada pierde la componente DC
   del readout sin intercepto); el ESN de Lorenz supera al AR(10) corregido (0.284) por ~4×;
   la no-linealidad del reservorio es robusta a input_scale (identidad 3–4× peor en MG y
   Lorenz, moderada en NARMA — tarea casi lineal).

## 6. Entregables previstos

- `resultados/fase1/e1_curva_danio.csv`, `e2_lectura_congelada.csv`, `e3_cola.csv`
- `resultados/fase1/mapa_margen.csv` (G, IC, veredicto por celda)
- `resultados/fase1/beta_por_tarea.csv` (paso 0 mecánico)
- Bitácora con fecha; commit de resultados posterior a este commit.

---
*Protocolo redactado y comprometido el 2026-12-05. Ninguna corrida de la campaña se ha
ejecutado a la fecha de este commit.*

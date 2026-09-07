---
tags: [estadistica-avanzada, bayesiana, MCMC, variational-inference, modelos-graficos, HMM, causalidad, series-tiempo, ARIMA, AB-testing, fundamentos, matematicas]
area: fundamentos-matematicos
fase: 1
bloque: "B06"
nivel: intermedio
prerequisitos: [[B03-probabilidad], [B05-estadistica]]
siguiente: [[B07-teoria-grafos]]
temas-cubiertos: [inferencia-bayesiana, MCMC, variational-inference, bayesian-networks, HMM, causalidad-DAGs, series-tiempo, ARIMA, prophet, AB-testing, CUPED, ratio-metrics]
created: 2026-05-03
---

# B06 — Estadística Avanzada para ML

> Este bloque cubre técnicas estadísticas que aparecen en modelos probabilísticos profundos, sistemas de recomendación, experimentación y forecasting. Si en [[B05-estadistica]] viste los cimientos, aquí construyes los pisos superiores.

---

## Mapa del bloque

```text title:"Temas del B06 — Estadística Avanzada"
50. Inferencia bayesiana — fundamentos
51. MCMC — Markov Chain Monte Carlo
52. Variational Inference (VI)
53. Modelos gráficos probabilísticos — Bayesian Networks
54. HMM — Hidden Markov Models
55. Estadística causal — DAGs y do-calculus
56. Series de tiempo — fundamentos (estacionariedad, ACF, PACF)
57. ARIMA y SARIMA
58. Prophet y modelos modernos de forecasting
59. A/B Testing — diseño experimental
60. CUPED y CUPAC — reducción de varianza
61. Ratio Metrics y Delta Method
```

---

## 50. Inferencia Bayesiana — Fundamentos

### El problema central

> En estadística frecuentista, los parámetros son fijos y desconocidos. En estadística bayesiana, los parámetros son **variables aleatorias** con una distribución de probabilidad que actualizamos con datos.

```text title:"Frecuentista vs Bayesiana"
  FRECUENTISTA:
  θ es un número fijo (desconocido)
  "¿Qué tan probable son los datos si θ = θ₀?"
  → IC 95%: "Si repetiríamos el experimento, 95% de los ICs contendrían θ"
  
  BAYESIANA:
  θ es una variable aleatoria con distribución
  "¿Cuál es mi creencia sobre θ dado los datos?"
  → "Hay 95% de probabilidad de que θ esté en [a, b]"  (más intuitivo)
```

> [!theorem|1] Regla de actualización bayesiana
> $$\underbrace{P(\theta \mid X)}_{\text{posterior}} \propto \underbrace{P(X \mid \theta)}_{\text{likelihood}} \cdot \underbrace{P(\theta)}_{\text{prior}}$$
> El **posterior** combina lo que creíamos antes (prior) con la evidencia de los datos (likelihood).

### Conjugate Priors — Actualización analítica

Cuando prior y posterior tienen la misma familia distribucional:

| Likelihood | Prior conjugado | Posterior |
|:-----------|:----------------|:----------|
| Bernoulli/Binomial | Beta($\alpha$, $\beta$) | Beta($\alpha + k$, $\beta + n - k$) |
| Normal (μ desconocida) | Normal($\mu_0$, $\tau^2$) | Normal(actualizada) |
| Poisson | Gamma($\alpha$, $\beta$) | Gamma($\alpha + \sum k$, $\beta + n$) |

### Ejemplo completo — Estimación de tasa de conversión

```python title:"Inferencia Bayesiana — tasa de conversión" hl:5,22
import numpy as np
from scipy.stats import beta
import matplotlib
matplotlib.use('Agg')

# Contexto: ¿qué porcentaje de usuarios compra?
# Prior: creemos que la tasa es alrededor del 10%
alpha_prior = 2    # "equivale a" haber visto 2 compras
beta_prior  = 18   # y 18 no-compras en el pasado

print(f"Prior Beta({alpha_prior},{beta_prior}):")
print(f"  Media prior: {alpha_prior/(alpha_prior+beta_prior):.3f}")
print(f"  Std prior:   {beta(alpha_prior,beta_prior).std():.3f}")

# Nuevos datos: 150 visitantes, 23 compras
n_visitas = 150
n_compras = 23

# Actualización: posterior = Beta(α + k, β + n - k)
alpha_post = alpha_prior + n_compras
beta_post  = beta_prior  + (n_visitas - n_compras)
posterior  = beta(alpha_post, beta_post)

print(f"\nPosterior Beta({alpha_post},{beta_post}):")
print(f"  Media posterior: {posterior.mean():.4f} ({posterior.mean()*100:.2f}%)")
print(f"  Std posterior:   {posterior.std():.4f}")

# Intervalo de credibilidad 95% (más intuitivo que IC frecuentista)
ci_low, ci_high = posterior.interval(0.95)
print(f"  IC Bayesiano 95%: ({ci_low:.4f}, {ci_high:.4f})")
print(f"  → 'Hay 95% de prob de que la tasa esté entre {ci_low*100:.1f}% y {ci_high*100:.1f}%'")

# ¿Supera el 15%? P(θ > 0.15 | datos)
P_supera_15 = 1 - posterior.cdf(0.15)
print(f"\n  P(tasa > 15% | datos) = {P_supera_15:.4f} ({P_supera_15*100:.1f}%)")
```

---

## 51. MCMC — Markov Chain Monte Carlo

### El problema que resuelve

En modelos complejos, el posterior $P(\theta|X)$ no tiene forma analítica. MCMC **muestrea** del posterior aunque no podamos calcularlo directamente.

```text title:"MCMC — idea central"
  Queremos P(θ|X) pero no podemos calcularla directamente.
  
  Idea: construir una cadena de Markov θ₁, θ₂, θ₃, ... que
  converja a P(θ|X) como distribución estacionaria.
  
  Después de "burn-in" (descartar los primeros pasos), {θₜ}
  son muestras representativas de P(θ|X).
  
  PASO 1: Proponer θ* desde una distribución propuesta q(θ*|θₜ)
  PASO 2: Aceptar θ* con probabilidad α = min(1, P(θ*|X)/P(θₜ|X))
  PASO 3: Si aceptamos → θₜ₊₁ = θ*; si no → θₜ₊₁ = θₜ
  Repetir miles de veces.
```

### Metropolis-Hastings — el algoritmo base

```python title:"Metropolis-Hastings desde cero" hl:8,24
import numpy as np
from scipy.stats import norm

# Queremos muestrear de una posterior difícil: P(θ|X) ∝ log-normal
# Aquí usamos una Normal como target de demostración
def log_posterior(theta):
    """Log-posterior no normalizado. Aquí: N(3, 1)."""
    return norm(loc=3, scale=1).logpdf(theta)

def metropolis_hastings(log_posterior, n_muestras=10000, sigma_propuesta=0.5):
    """Algoritmo Metropolis-Hastings."""
    theta_actual = 0.0   # punto de inicio
    muestras = []
    n_aceptados = 0

    for i in range(n_muestras):
        # Proponer nuevo estado (caminata aleatoria)
        theta_propuesto = theta_actual + np.random.normal(0, sigma_propuesta)

        # Calcular ratio de aceptación (en log para estabilidad)
        log_ratio = log_posterior(theta_propuesto) - log_posterior(theta_actual)
        # Aceptar con probabilidad min(1, ratio)
        if np.log(np.random.uniform()) < log_ratio:
            theta_actual = theta_propuesto
            n_aceptados += 1

        muestras.append(theta_actual)

    muestras = np.array(muestras[1000:])   # descartar burn-in
    print(f"Tasa de aceptación: {n_aceptados/n_muestras:.3f} (ideal: 0.20-0.50)")
    print(f"Media muestral: {muestras.mean():.4f} (teórico: 3.0)")
    print(f"Std muestral:   {muestras.std():.4f} (teórico: 1.0)")
    return muestras

muestras_mcmc = metropolis_hastings(log_posterior)
```

### PyMC — MCMC moderno

```python title:"PyMC — inferencia bayesiana moderna (API)"
try:
    import pymc as pm
    import numpy as np

    # Ejemplo: regresión bayesiana
    np.random.seed(42)
    X = np.random.randn(100)
    y = 2.0 * X + 1.0 + np.random.randn(100) * 0.5

    with pm.Model() as modelo:
        # Priors
        alpha = pm.Normal("alpha", mu=0, sigma=10)   # intercepto
        beta  = pm.Normal("beta",  mu=0, sigma=10)   # pendiente
        sigma = pm.HalfNormal("sigma", sigma=1)      # ruido

        # Likelihood
        mu = alpha + beta * X
        y_obs = pm.Normal("y_obs", mu=mu, sigma=sigma, observed=y)

        # Muestreo MCMC
        traza = pm.sample(2000, tune=1000, return_inferencedata=True, progressbar=False)

    print(pm.summary(traza, var_names=["alpha", "beta", "sigma"]))
except ImportError:
    print("PyMC no instalado: pip install pymc")
```

> [!tip] MCMC en práctica
> - **Burn-in**: descartar las primeras N muestras (la cadena aún no convergió)
> - **Thinning**: tomar 1 de cada K muestras para reducir autocorrelación
> - **Convergencia**: verificar con $\hat{R}$ (Gelman-Rubin) ≈ 1.0 y trazas mixing bien

---

## 52. Variational Inference (VI)

### ¿Cuándo usar VI en lugar de MCMC?

```text title:"MCMC vs Variational Inference"
  MCMC:
  + Exacto (converge al posterior real con suficientes muestras)
  + No requiere suposiciones sobre la forma del posterior
  - LENTO — no escala a millones de datos o millones de parámetros
  
  VARIATIONAL INFERENCE:
  + RÁPIDO — formulado como optimización, no muestreo
  + Escala a grandes datasets (minibatch VI, SGVB)
  - Aproximado — la distribución q aproxima P, no es exacta
  - Sesgado a underestimar varianza (mode-seeking reverse KL)
  
  Regla: MCMC para inferencia exacta (ciencia), VI para escala (ML)
```

> [!definition|1] Variational Inference
> Aproximar el posterior $P(\theta|X)$ con una distribución simple $q_\phi(\theta)$, minimizando:
> $$D_{KL}(q_\phi(\theta) \| P(\theta|X))$$
> Equivalentemente, **maximizar el ELBO**:
> $$\text{ELBO}(\phi) = \mathbb{E}_{q}[\log P(X,\theta)] - \mathbb{E}_{q}[\log q_\phi(\theta)]$$

### ELBO — Evidence Lower BOund

$$\log P(X) \geq \underbrace{\mathbb{E}_q[\log P(X|\theta)]}_{\text{reconstrucción}} - \underbrace{D_{KL}(q(\theta) \| p(\theta))}_{\text{regularización}}$$

**En VAEs**: el ELBO es exactamente la función de pérdida — reconstrucción + KL del espacio latente.

```python title:"VI simple — ajustar una Gaussiana al posterior" hl:6,22
import numpy as np
from scipy.special import expit   # sigmoid

# Posterior objetivo: bimodal (no Gaussiana)
def log_posterior_bimodal(theta):
    """Log-posterior de una mezcla de dos Gaussianas."""
    return np.log(0.5 * np.exp(-0.5*(theta-2)**2) +
                  0.5 * np.exp(-0.5*(theta+2)**2) + 1e-10)

# VI: aproximar con q(θ) = N(μ, σ²), optimizar μ y σ
def elbo_aproximado(mu, log_sigma, n_samples=1000):
    """Estimación de ELBO con muestras (reparametrización trick)."""
    sigma = np.exp(log_sigma)
    # Muestras de q (reparametrización: θ = μ + σε, ε ~ N(0,1))
    epsilon = np.random.randn(n_samples)
    thetas = mu + sigma * epsilon
    # E_q[log P(θ|X)]
    E_log_p = np.mean([log_posterior_bimodal(t) for t in thetas])
    # Entropía de q: H(q) = 0.5*log(2πeσ²)
    H_q = 0.5 * np.log(2 * np.pi * np.e) + log_sigma
    return E_log_p + H_q   # ELBO = E[log P] + H[q]

# Optimización por gradient ascent en ELBO
mu, log_sigma = 0.0, 0.0
lr = 0.05
for step in range(300):
    # Gradiente numérico (en práctica usarías autograd)
    h = 1e-4
    grad_mu       = (elbo_aproximado(mu+h, log_sigma) - elbo_aproximado(mu-h, log_sigma)) / (2*h)
    grad_log_sigma = (elbo_aproximado(mu, log_sigma+h) - elbo_aproximado(mu, log_sigma-h)) / (2*h)
    mu        += lr * grad_mu
    log_sigma += lr * grad_log_sigma

print(f"VI converge a: μ={mu:.4f}, σ={np.exp(log_sigma):.4f}")
print(f"(El posterior bimodal tiene dos modos en ±2, VI colapsa al promedio ≈ 0)")
```

---

## 53. Redes Bayesianas (Modelos Gráficos Probabilísticos)

> [!definition|2] Red Bayesiana
> Un **Grafo Acíclico Dirigido (DAG)** donde:
> - Los **nodos** son variables aleatorias
> - Las **aristas** $A \to B$ indican que $A$ causa o influye probabilísticamente en $B$
> - Cada nodo tiene una distribución condicional $P(X_i | \text{padres}(X_i))$

### Factorización del joint

$$P(X_1, X_2, \ldots, X_n) = \prod_{i=1}^n P(X_i \mid \text{padres}(X_i))$$

```text title:"Red Bayesiana — diagnóstico médico"
  Lluvia ──→ Mojado ──→ Resbalón
    └──────→ Paraguas

  P(Lluvia, Mojado, Resbalón, Paraguas) =
    P(Lluvia) ×
    P(Mojado | Lluvia) ×
    P(Paraguas | Lluvia) ×
    P(Resbalón | Mojado)
  
  4 variables, 4 tablas CPT (Conditional Probability Tables)
  Mucho más eficiente que 2⁴ - 1 = 15 parámetros libres del joint completo
```

```python title:"Red Bayesiana simple con pgmpy" hl:5
try:
    from pgmpy.models import BayesianNetwork
    from pgmpy.factors.discrete import TabularCPD
    from pgmpy.inference import VariableElimination

    # Definir estructura del grafo
    modelo = BayesianNetwork([('Lluvia', 'Mojado'), ('Lluvide', 'Paraguas')])

    # CPDs (Conditional Probability Distributions)
    cpd_lluvia   = TabularCPD('Lluvia',   2, [[0.7], [0.3]])  # P(no lluvia)=0.7
    cpd_mojado   = TabularCPD('Mojado',   2,
                              [[0.9, 0.1], [0.1, 0.9]],        # P(Mojado|Lluvia)
                              evidence=['Lluvia'], evidence_card=[2])

    modelo.add_cpds(cpd_lluvia, cpd_mojado)
    print(f"Modelo válido: {modelo.check_model()}")

    # Inferencia: P(Lluvia | Mojado=True)
    infer = VariableElimination(modelo)
    resultado = infer.query(['Lluvia'], evidence={'Mojado': 1})
    print(resultado)
except ImportError:
    print("pgmpy no instalado: pip install pgmpy")
    # Equivalente manual con Bayes:
    P_lluvia = 0.3
    P_mojado_dado_lluvia   = 0.9
    P_mojado_dado_no_lluvia = 0.1
    P_mojado = P_mojado_dado_lluvia * P_lluvia + P_mojado_dado_no_lluvia * (1 - P_lluvia)
    P_lluvia_dado_mojado = P_mojado_dado_lluvia * P_lluvia / P_mojado
    print(f"P(lluvia | mojado) = {P_lluvia_dado_mojado:.4f}")
```

---

## 54. HMM — Hidden Markov Models

> [!definition|3] HMM
> Un **Modelo Oculto de Markov** modela secuencias donde hay estados **ocultos** $Z_t$ que no observamos directamente, pero generan observaciones $X_t$ que sí observamos.

```text title:"HMM — estructura"
  Estados ocultos:   Z₁ ──→ Z₂ ──→ Z₃ ──→ Z₄
                     ↓      ↓      ↓      ↓
  Observaciones:     X₁     X₂     X₃     X₄
  
  Ejemplo NLP: la secuencia de palabras es X, las POS tags son Z
  "el" → DET, "perro" → NOUN, "corre" → VERB, "rápido" → ADV
  
  Parámetros del HMM:
  - π: distribución inicial de estados
  - A: matriz de transición P(Zₜ|Zₜ₋₁)
  - B: matriz de emisión P(Xₜ|Zₜ)
```

```python title:"HMM — Algoritmo de Viterbi (decodificación)" hl:6,28
import numpy as np

# HMM para detectar regímenes de mercado (bull/bear)
# Estados ocultos: 0=Bear (mercado bajista), 1=Bull (mercado alcista)
# Observaciones: 0=caída, 1=neutro, 2=subida

# Parámetros
pi = np.array([0.6, 0.4])     # P(estado inicial)
A  = np.array([[0.7, 0.3],    # P(Bear→Bear)=0.7, P(Bear→Bull)=0.3
               [0.4, 0.6]])   # P(Bull→Bear)=0.4, P(Bull→Bull)=0.6
B  = np.array([[0.6, 0.3, 0.1],  # Bear: más probable caída
               [0.1, 0.3, 0.6]]) # Bull: más probable subida

def viterbi(obs, pi, A, B):
    """
    Algoritmo de Viterbi: encuentra la secuencia de estados más probable.
    obs: secuencia de observaciones
    """
    n_estados = A.shape[0]
    T = len(obs)
    
    # dp[t, s] = log-probabilidad del camino más probable hasta t en estado s
    dp   = np.full((T, n_estados), -np.inf)
    path = np.zeros((T, n_estados), dtype=int)
    
    # Inicialización
    dp[0] = np.log(pi) + np.log(B[:, obs[0]])
    
    # Recursión
    for t in range(1, T):
        for s in range(n_estados):
            trans_prob = dp[t-1] + np.log(A[:, s])
            path[t, s] = np.argmax(trans_prob)
            dp[t, s] = trans_prob[path[t, s]] + np.log(B[s, obs[t]])
    
    # Backtracking
    estados = np.zeros(T, dtype=int)
    estados[T-1] = np.argmax(dp[T-1])
    for t in range(T-2, -1, -1):
        estados[t] = path[t+1, estados[t+1]]
    
    return estados, np.max(dp[T-1])

# Secuencia de observaciones del mercado
observaciones = [0, 0, 1, 2, 2, 1, 0, 2, 2, 2]  # caída,caída,neutro,subida...
estados_pred, log_prob = viterbi(observaciones, pi, A, B)

nombres_estados = ["Bear", "Bull"]
nombres_obs     = ["caída", "neutro", "subida"]
print("Observación → Estado predicho:")
for obs, est in zip(observaciones, estados_pred):
    print(f"  {nombres_obs[obs]:8s} → {nombres_estados[est]}")
print(f"Log-probabilidad: {log_prob:.4f}")
```

---

## 55. Estadística Causal — DAGs y Do-Calculus

> [!important] Correlación ≠ Causalidad (formalizado)
> La estadística estándar nos da $P(Y|X)$ — la distribución de $Y$ cuando **observamos** $X=x$.
> La causalidad nos da $P(Y|\text{do}(X=x))$ — la distribución de $Y$ cuando **intervenimos** y forzamos $X=x$.
> Son muy distintas cuando hay variables de confusión.

### DAGs Causales — el lenguaje de Judea Pearl

```text title:"DAG Causal — confusión vs causa"
  CONFUSIÓN:                         CAUSA DIRECTA:
  
  C (confusor)                           X ──→ Y
  ↙         ↘
  X           Y                    (intervenir en X cambia Y)
  
  Ejemplo: C = Temperatura
  X = ventas de helado
  Y = muertes por ahogamiento
  
  P(ahogamiento | helado=alto) = alto     ← correlación observacional
  P(ahogamiento | do(helado=alto)) = igual ← la intervención no cambia la muerte
  (el confusor Temperatura es la causa real de ambos)
```

### Backdoor Criterion — bloquear confusores

```python title:"Ajuste por confusión — regresión" hl:5,18
import numpy as np
from sklearn.linear_model import LinearRegression

np.random.seed(42)
n = 1000

# DAG: Temperatura → Helados, Temperatura → Ahogamientos
# (No hay relación causal Helados → Ahogamientos)
temperatura = np.random.normal(25, 5, n)
helados     = temperatura * 10 + np.random.normal(0, 20, n)
ahogamientos = temperatura * 2  + np.random.normal(0, 5, n)

# Análisis INCORRECTO: correlación sin ajustar
X_simple = helados.reshape(-1, 1)
lr_simple = LinearRegression().fit(X_simple, ahogamientos)
print(f"Sin ajustar: β(helados→ahog) = {lr_simple.coef_[0]:.4f}")
# ¡Parece que más helados = más ahogamientos! Falso.

# Análisis CORRECTO: ajustar por el confusor (temperatura)
X_ajustado = np.column_stack([helados, temperatura])
lr_ajustado = LinearRegression().fit(X_ajustado, ahogamientos)
print(f"Con ajuste:  β(helados→ahog) = {lr_ajustado.coef_[0]:.6f}")
# El efecto causal de helados ≈ 0 (correcto)
print(f"Con ajuste:  β(temp→ahog)   = {lr_ajustado.coef_[1]:.4f}")
# El efecto real de la temperatura ≈ 2.0
```

> [!tip] Tres reglas del do-calculus (Pearl)
> Las tres reglas de Pearl permiten, en cualquier DAG, determinar si y cómo se puede identificar $P(Y|\text{do}(X))$ a partir de datos observacionales. En ML moderno se usa para diseñar modelos robustos (Domain Adaptation, Invariant Risk Minimization).

---

## 56 & 57. Series de Tiempo — Fundamentos y ARIMA

### Conceptos base

> [!definition|4] Serie de tiempo estacionaria
> Una serie $\{X_t\}$ es **estacionaria en covarianza** si:
> - $\mathbb{E}[X_t] = \mu$ (media constante)
> - $\text{Cov}(X_t, X_{t+k}) = \gamma(k)$ (covarianza solo depende del lag $k$, no de $t$)

```text title:"Estacionaria vs No estacionaria"
  Estacionaria:               No estacionaria (tendencia):
  
    ┤╲ ╱╲ ╱╲ ╱                  ┤          ╱
    ┤ ╲╱  ╲╱  ╲╱                 ┤       ╱
  ──┼──────────── t            ──┼──── ╱──────── t
    ┤                            ┤  ╱
    
  ARIMA puede transformar datos no estacionarios mediante diferenciación.
  Pretest: Augmented Dickey-Fuller (ADF) test.
```

### ACF y PACF — identificar el orden del modelo

```python title:"ACF, PACF y test de estacionariedad" hl:4,18
import numpy as np
from statsmodels.tsa.stattools import adfuller, acf, pacf
from statsmodels.tsa.arima.model import ARIMA

# Datos de ejemplo: ventas mensuales simuladas
np.random.seed(42)
n = 200
# AR(1) proceso: Xₜ = 0.8·Xₜ₋₁ + εₜ
serie = np.zeros(n)
for t in range(1, n):
    serie[t] = 0.8 * serie[t-1] + np.random.randn()

# ── Test ADF de estacionariedad ──────────────────────────
resultado_adf = adfuller(serie)
print(f"Test ADF — p-valor: {resultado_adf[1]:.6f}")
print(f"  {'Serie estacionaria ✓' if resultado_adf[1] < 0.05 else 'No estacionaria ✗'}")

# ── ACF y PACF ────────────────────────────────────────────
acf_vals  = acf(serie, nlags=10)
pacf_vals = pacf(serie, nlags=10)
print("\nACF (lags 1-5):", acf_vals[1:6].round(3))
print("PACF (lags 1-5):", pacf_vals[1:6].round(3))
# PACF corta en lag 1 → es un AR(1)

# ── ARIMA(1,0,0) — AR(1) ──────────────────────────────────
modelo = ARIMA(serie, order=(1, 0, 0))   # (p=1, d=0, q=0)
resultado = modelo.fit()
print(f"\nARIMA(1,0,0): AR coef = {resultado.params['ar.L1']:.4f} (teórico: 0.8)")
print(f"AIC: {resultado.aic:.2f}")

# Predicción
pred = resultado.forecast(steps=10)
print(f"Próximos 10 valores predichos: {pred.round(3)}")
```

### ARIMA — para recordar

$$\underbrace{(1-\phi L)}_{\text{AR(p)}} \underbrace{(1-L)^d}_{\text{diferenciación}} X_t = \underbrace{(1+\theta L)}_{\text{MA(q)}} \varepsilon_t$$

- **AR(p)**: autorregresivo — el valor actual depende de los $p$ anteriores
- **I(d)**: integrado — se diferencia $d$ veces para hacer estacionaria
- **MA(q)**: media móvil — el valor actual depende de los $q$ errores anteriores

---

## 58. Prophet — Forecasting Moderno

> Prophet (Meta, 2017) descompone la serie en: tendencia + estacionalidad + efectos de días festivos + error.

$$y(t) = g(t) + s(t) + h(t) + \varepsilon_t$$

```python title:"Prophet — forecasting automático" hl:4
try:
    from prophet import Prophet
    import pandas as pd
    import numpy as np

    # Datos de ventas diarias
    fechas = pd.date_range(start='2023-01-01', periods=365, freq='D')
    ventas = (100 + 20 * np.sin(2 * np.pi * np.arange(365) / 365) +
              0.1 * np.arange(365) + np.random.randn(365) * 10)

    df = pd.DataFrame({'ds': fechas, 'y': ventas})

    # Entrenar Prophet
    modelo = Prophet(yearly_seasonality=True, weekly_seasonality=True)
    modelo.fit(df)

    # Predecir próximos 90 días
    futuro = modelo.make_future_dataframe(periods=90)
    forecast = modelo.predict(futuro)

    print(f"Predicción para +90 días:")
    print(forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].tail(5))
except ImportError:
    print("Prophet no instalado: pip install prophet")
```

---

## 59. A/B Testing — Diseño Experimental

### El problema: ¿es la diferencia real o por azar?

```text title:"A/B Testing — flujo completo"
  DISEÑO:
  1. Hipótesis: H₀: μA = μB vs H₁: μA ≠ μB
  2. Tamaño de muestra: función de α, β (poder), efecto mínimo detectable
  3. Asignación aleatoria: 50% → versión A, 50% → versión B
  4. Duración: suficiente para el tamaño de muestra requerido
  
  ANÁLISIS:
  5. Test estadístico: t-test (continua), z-test proporción (binaria)
  6. p-valor < α=0.05 → rechazar H₀
  7. Reportar: efecto estimado + IC 95% + potencia
  
  TRAMPA COMÚN: "Peekig" — ver resultados antes de tiempo → inflation α
```

```python title:"A/B Test completo — conversión de landing page" hl:5,27
import numpy as np
from scipy import stats

np.random.seed(42)
# Grupo A (control): conversión real 10%
# Grupo B (tratamiento): conversión real 13% (+3 puntos)
n_A, n_B = 1000, 1000
conversiones_A = np.random.binomial(1, 0.10, n_A)
conversiones_B = np.random.binomial(1, 0.13, n_B)

p_A = conversiones_A.mean()
p_B = conversiones_B.mean()
print(f"Tasa A: {p_A:.4f} ({p_A*100:.1f}%)")
print(f"Tasa B: {p_B:.4f} ({p_B*100:.1f}%)")
print(f"Uplift: {(p_B-p_A)*100:.2f}%")

# Test de proporciones (z-test)
count = np.array([conversiones_B.sum(), conversiones_A.sum()])
nobs  = np.array([n_B, n_A])
z, p_valor = stats.proportions_ztest(count, nobs)
print(f"\nz-estadístico: {z:.4f}")
print(f"p-valor: {p_valor:.6f}")
print(f"{'✅ B es significativamente mejor' if p_valor < 0.05 else '❌ Sin diferencia significativa'}")

# IC 95% para la diferencia
diff = p_B - p_A
se_diff = np.sqrt(p_A*(1-p_A)/n_A + p_B*(1-p_B)/n_B)
ic = (diff - 1.96*se_diff, diff + 1.96*se_diff)
print(f"IC 95% para la diferencia: ({ic[0]*100:.2f}%, {ic[1]*100:.2f}%)")

# Cálculo de tamaño de muestra necesario
from statsmodels.stats.power import zt_ind_solve_power
n_requerido = zt_ind_solve_power(
    effect_size=(0.13-0.10)/np.sqrt(0.115*(1-0.115)),  # Cohen's h
    alpha=0.05, power=0.80, alternative='two-sided'
)
print(f"\nTamaño de muestra necesario por grupo: {n_requerido:.0f}")
```

---

## 60. CUPED y CUPAC — Reducción de Varianza

### El problema que resuelve

En A/B tests, la varianza alta requiere más usuarios para detectar diferencias. CUPED usa una **covariable de control** (comportamiento PRE-experimento) para reducir la varianza.

$$Y_{\text{CUPED}} = Y - \theta \cdot X = Y - \frac{\text{Cov}(Y,X)}{\text{Var}(X)} \cdot X$$

```python title:"CUPED — reducción de varianza con pre-experimento" hl:6,22
import numpy as np
from scipy import stats

np.random.seed(42)
n = 500

# Simular: comportamiento PRE y POST experimento
# Usuarios con más actividad PRE tienden a tener más actividad POST
X_pre = np.random.exponential(5, n)   # métrica pre-experimento
# Tratamiento aumenta la métrica en 0.5 unidades
treatment = np.random.binomial(1, 0.5, n)
Y_post = 2 * X_pre + treatment * 0.5 + np.random.randn(n) * 3

A_mask = treatment == 0
B_mask = treatment == 1

# Test naïve (sin CUPED)
t_naive, p_naive = stats.ttest_ind(Y_post[B_mask], Y_post[A_mask])
print(f"Test naïve: t={t_naive:.3f}, p={p_naive:.4f}")

# CUPED: remover correlación con X_pre
theta = np.cov(Y_post, X_pre)[0,1] / np.var(X_pre)
Y_cuped = Y_post - theta * (X_pre - X_pre.mean())

t_cuped, p_cuped = stats.ttest_ind(Y_cuped[B_mask], Y_cuped[A_mask])
print(f"Test CUPED: t={t_cuped:.3f}, p={p_cuped:.6f}")

# Reducción de varianza
var_naive = np.var(Y_post)
var_cuped = np.var(Y_cuped)
print(f"\nVarianza naïve:  {var_naive:.4f}")
print(f"Varianza CUPED:  {var_cuped:.4f}")
print(f"Reducción:       {(1 - var_cuped/var_naive)*100:.1f}%")
```

---

## 61. Ratio Metrics y Delta Method

### El problema

Muchas métricas de negocio son **ratios**: CTR = clics/impresiones, conversion = ventas/visitas. La varianza de un ratio no es trivial — no puedes simplemente usar `var(clics)/var(impresiones)`.

### Delta Method

Si $R = X/Y$ y $X, Y$ son variables aleatorias:

$$\text{Var}(R) \approx \frac{\mu_X^2}{\mu_Y^2}\left(\frac{\text{Var}(X)}{\mu_X^2} + \frac{\text{Var}(Y)}{\mu_Y^2} - 2\frac{\text{Cov}(X,Y)}{\mu_X \mu_Y}\right)$$

```python title:"Delta Method — varianza de un ratio" hl:5,22
import numpy as np
from scipy import stats

np.random.seed(42)
n = 1000

# Simular CTR: clics / impresiones por usuario
impresiones_A = np.random.poisson(10, n)
clics_A       = np.array([np.random.binomial(imp, 0.05) for imp in impresiones_A])
impresiones_B = np.random.poisson(10, n)
clics_B       = np.array([np.random.binomial(imp, 0.06) for imp in impresiones_B])

# CTR agregado
ctr_A = clics_A.sum() / impresiones_A.sum()
ctr_B = clics_B.sum() / impresiones_B.sum()
print(f"CTR A: {ctr_A:.4f}, CTR B: {ctr_B:.4f}")

# Varianza via Delta Method
def delta_method_ratio_var(x, y):
    """Var(X/Y) vía delta method."""
    mu_x, mu_y = x.mean(), y.mean()
    var_x, var_y = x.var(), y.var()
    cov_xy = np.cov(x, y)[0, 1]
    return (mu_x/mu_y)**2 * (var_x/mu_x**2 + var_y/mu_y**2 - 2*cov_xy/(mu_x*mu_y)) / len(x)

var_ctr_A = delta_method_ratio_var(clics_A, impresiones_A)
var_ctr_B = delta_method_ratio_var(clics_B, impresiones_B)

# Z-test para ratio metrics
diff = ctr_B - ctr_A
se_diff = np.sqrt(var_ctr_A + var_ctr_B)
z = diff / se_diff
p = 2 * (1 - stats.norm.cdf(abs(z)))
print(f"Z-test CTR: z={z:.3f}, p={p:.4f}")
print(f"{'✅ Diferencia significativa' if p < 0.05 else '❌ No significativa'}")
```

---

## 📌 Resumen — Estadística Avanzada

| Técnica | Qué hace | Cuándo usarla |
|:--------|:---------|:-------------|
| **Bayesiana** | Actualiza creencias con datos | Poca data, incertidumbre explícita |
| **MCMC** | Muestrea el posterior | Modelos complejos, inferencia exacta |
| **VI** | Aproxima el posterior con opt. | Escala a big data, VAEs |
| **Redes Bayesianas** | Modela dependencias causales | Sistemas diagnóstico, razonamiento |
| **HMMs** | Secuencias con estados ocultos | POS tagging, regímenes de mercado |
| **Causalidad** | $P(Y\|do(X))$ vs $P(Y\|X)$ | Diseñar intervenciones válidas |
| **ARIMA** | Forecasting univariado | Series con tendencia/estacionalidad |
| **Prophet** | Forecasting con componentes | Datos de negocio con festividades |
| **A/B Test** | Comparar dos variantes | Evaluar modelos en producción |
| **CUPED** | Reducir varianza en A/B | Tests más eficientes (menos usuarios) |
| **Delta Method** | Varianza de ratios | CTR, conversion rate en A/B tests |

---

## 🔗 Relacionado

- [[B03-probabilidad]] — la base: Bayes, distribuciones, esperanza
- [[B05-estadistica]] — MLE, MAP, tests básicos, IC
- [[B07-teoria-grafos]] — DAGs causales viven sobre teoría de grafos
- [[B09-fundamentos-ml]] — A/B testing se usa para evaluar modelos en producción
- [[B33-alignment-rlhf]] — RLHF usa pares de preferencias humanas como un experimento

---

## 📝 Problemas propuestos

**P1.** Tienes datos de 50 lanzamientos de una moneda: 32 caras. Usa inferencia bayesiana con prior Beta(1,1) (uniforme). ¿Cuál es el posterior? ¿El IC credible 95% incluye p=0.5?

**P2.** Implementa Metropolis-Hastings para muestrear de una distribución gamma con $\alpha=2, \beta=1$. Verifica que la media de las muestras converge a $\alpha/\beta = 2$.

**P3.** Diseña un A/B test para una nueva UI. El CTR actual es 5%, quieres detectar un aumento a 6.5% con potencia 80% y α=0.05. ¿Cuántos usuarios necesitas por grupo?

**P4.** Ajusta un modelo ARIMA a datos reales de ventas: `from statsmodels.datasets import co2; data = co2.load_pandas().data`. Determina el orden (p,d,q) con ACF/PACF y compara el AIC de varios modelos.

**P5.** Tienes un dataset de publicidad donde `presupuesto` y `ventas` están correlacionados positivamente, pero la variable oculta `temporada` afecta a ambas. Simula el DAG y muestra que el efecto causal del presupuesto es diferente al observacional.

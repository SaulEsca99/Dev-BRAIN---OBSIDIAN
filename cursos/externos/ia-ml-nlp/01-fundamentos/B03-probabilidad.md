---
tags: [probabilidad, estadistica, bayes, distribuciones, esperanza, varianza, covarianza, fundamentos, matematicas]
area: fundamentos-matematicos
fase: 1
bloque: "B03"
nivel: fundamentos
prerequisitos: [[B01-algebra-lineal], [B02-calculo-optimizacion]]
temas-cubiertos: [axiomas-probabilidad, probabilidad-condicional, bayes, variables-aleatorias, esperanza, varianza, covarianza, distribuciones, ley-grandes-numeros]
created: 2026-05-03
---

# B03 — Probabilidad para ML

> El ML no predice con certeza, predice con **probabilidad**. Toda función de pérdida tiene una interpretación probabilística. Los modelos bayesianos, la regresión logística, las redes generativas — todo esto es probabilidad aplicada.

---

## Mapa del bloque

```text title:"Temas del B03 — Probabilidad"
24. Probabilidad clásica — axiomas y propiedades
25. Probabilidad condicional
26. Teorema de Bayes
27. Variables aleatorias discretas y continuas
28. Esperanza, varianza y covarianza
29. Distribución Normal (Gaussiana)
30. Distribución Bernoulli y Binomial
31. Distribución Poisson
32. Distribución Gamma y Beta
33. Distribuciones conjuntas, marginales y condicionales
34. Ley de los grandes números
```

---

## 24. Probabilidad Clásica

> [!definition|1] Axiomas de Kolmogorov
> Para un espacio de probabilidad $(\Omega, \mathcal{F}, P)$:
> 1. $P(A) \geq 0$ para todo evento $A$
> 2. $P(\Omega) = 1$ (certeza total)
> 3. Si $A \cap B = \emptyset$: $P(A \cup B) = P(A) + P(B)$

### Propiedades derivadas

$$P(\emptyset) = 0$$
$$P(A^c) = 1 - P(A)$$
$$P(A \cup B) = P(A) + P(B) - P(A \cap B)$$

### Regla de la suma y producto

$$\underbrace{P(A \cup B)}_{\text{A o B}} = P(A) + P(B) - P(A \cap B)$$
$$\underbrace{P(A \cap B)}_{\text{A y B}} = P(A) \cdot P(B|A)$$

```python title:"Probabilidades básicas con numpy" hl:5,12
import numpy as np
from scipy import stats

# Simulación de lanzamiento de moneda
np.random.seed(42)
lanzamientos = np.random.choice(['cara', 'cruz'], size=10000, p=[0.5, 0.5])
print(f"P(cara) ≈ {(lanzamientos == 'cara').mean():.4f}")   # ≈ 0.5

# Dado justo — probabilidad de cada cara
dado = np.random.randint(1, 7, size=100000)
for i in range(1, 7):
    print(f"P(dado={i}) ≈ {(dado == i).mean():.4f}")   # ≈ 1/6 ≈ 0.1667

# Regla de suma
P_A = 0.3      # evento A
P_B = 0.4      # evento B
P_AB = 0.1     # intersección
P_AuB = P_A + P_B - P_AB
print(f"P(A∪B) = {P_AuB}")   # 0.6
```

---

## 25. Probabilidad Condicional

> [!definition|2] Probabilidad Condicional
> La probabilidad de $A$ dado que $B$ ocurrió:
> $$P(A|B) = \frac{P(A \cap B)}{P(B)}, \quad P(B) > 0$$

### Independencia

$A$ y $B$ son **independientes** si:
$$P(A \cap B) = P(A) \cdot P(B) \iff P(A|B) = P(A)$$

**En ML**: los features raramente son independientes (Naive Bayes asume esto, pero funciona de todas formas).

### Regla de Bayes (forma elemental)

$$P(A|B) = \frac{P(B|A) \cdot P(A)}{P(B)}$$

### Ley de la probabilidad total

Si $\{A_1, \ldots, A_n\}$ es una partición de $\Omega$:
$$P(B) = \sum_{i=1}^n P(B|A_i) P(A_i)$$

### 🔹 Ejercicio resuelto — Diagnóstico médico

**Problema**: Una enfermedad afecta al 1% de la población. La prueba tiene 99% de sensibilidad (detecta enfermos) y 95% de especificidad (identificaría sanos). Si el test es positivo, ¿cuál es la probabilidad de tener la enfermedad?

**Solución**:
- $P(E) = 0.01$, $P(E^c) = 0.99$
- $P(+|E) = 0.99$, $P(+|E^c) = 0.05$

$$P(+) = P(+|E)P(E) + P(+|E^c)P(E^c) = 0.99(0.01) + 0.05(0.99) = 0.0099 + 0.0495 = 0.0594$$

$$P(E|+) = \frac{P(+|E) \cdot P(E)}{P(+)} = \frac{0.99 \times 0.01}{0.0594} \approx 0.167$$

> ¡Solo 16.7%! Aunque el test parece excelente, la baja prevalencia domina. Esto es el **Paradox de la base rate** — crucial en ML para datasets desbalanceados.

```python title:"Diagnóstico — Bayes elemental"
def bayes_diagnostico(P_enfermo, P_pos_dado_enfermo, P_pos_dado_sano):
    """
    Calcula P(enfermo | positivo) usando Bayes.
    """
    P_sano = 1 - P_enfermo
    P_positivo = P_pos_dado_enfermo * P_enfermo + P_pos_dado_sano * P_sano
    P_enfermo_dado_positivo = (P_pos_dado_enfermo * P_enfermo) / P_positivo
    return P_enfermo_dado_positivo

resultado = bayes_diagnostico(
    P_enfermo=0.01,
    P_pos_dado_enfermo=0.99,
    P_pos_dado_sano=0.05
)
print(f"P(enfermedad | test+) = {resultado:.4f} ({resultado*100:.1f}%)")
```

---

## 26. Teorema de Bayes — Inferencia

> [!theorem|1] Teorema de Bayes
> $$P(\theta | X) = \frac{P(X|\theta) \cdot P(\theta)}{P(X)}$$
> - $P(\theta)$: **Prior** — creencia antes de ver los datos
> - $P(X|\theta)$: **Likelihood** — qué tan probable son los datos dado $\theta$
> - $P(X)$: **Evidencia** — normalización (constante dado X)
> - $P(\theta|X)$: **Posterior** — creencia actualizada tras ver los datos

### Bayes en acción — clasificación

Un clasificador de Naive Bayes predice:
$$\hat{y} = \arg\max_c P(y=c|X) = \arg\max_c P(X|y=c) P(y=c)$$

```text title:"Inferencia Bayesiana — actualización de creencias"
  Prior         Datos          Posterior
  P(θ)    +   P(X|θ)    =    P(θ|X)

  Antes          ↑               ↑
  de ver    Los datos       Actualización
  datos     informan        de la creencia

  Ejemplo: clasificar spam
  Prior: P(spam) = 0.2  (20% de emails son spam)
  Likelihood: P("GANA" | spam) = 0.8
  Posterior: P(spam | email tiene "GANA") → actualizado con Bayes
```

```python title:"Naive Bayes desde cero y con sklearn" hl:7,27
from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import CountVectorizer

# --- Naive Bayes desde cero para texto binario ---
class NaiveBayesBinario:
    def __init__(self, alpha=1.0):   # alpha = suavizado de Laplace
        self.alpha = alpha

    def fit(self, X, y):
        self.clases = np.unique(y)
        self.log_prior = {}
        self.log_likelihood = {}
        n = len(y)
        for c in self.clases:
            X_c = X[y == c]
            self.log_prior[c] = np.log(len(X_c) / n)
            # P(palabra | clase) con suavizado
            conteos = X_c.sum(axis=0) + self.alpha
            self.log_likelihood[c] = np.log(conteos / conteos.sum())

    def predict(self, X):
        preds = []
        for x in X:
            scores = {c: self.log_prior[c] + x @ self.log_likelihood[c]
                     for c in self.clases}
            preds.append(max(scores, key=scores.get))
        return np.array(preds)

# --- Usando sklearn ---
textos = ["spam gratis gana ahora", "reunión trabajo mañana",
          "gana dinero fácil spam", "reporte trimestral adjunto"]
etiquetas = [1, 0, 1, 0]   # 1=spam, 0=ham

vec = CountVectorizer()
X = vec.fit_transform(textos).toarray()
clf = MultinomialNB()
clf.fit(X, etiquetas)
print(f"Clases: {clf.classes_}")
print(f"Log-priors: {clf.class_log_prior_}")
```

---

## 27. Variables Aleatorias

> [!definition|3] Variable Aleatoria
> Una **variable aleatoria** $X: \Omega \to \mathbb{R}$ es una función que asigna un número real a cada resultado del experimento.

### Discreta vs Continua

| Tipo | Descripción | Función | Ejemplo en ML |
|:-----|:-----------|:--------|:-------------|
| **Discreta** | Valores contables | PMF: $P(X=k)$ | Clases de clasificación |
| **Continua** | Valores en intervalo | PDF: $f_X(x)$, con $\int f_X dx = 1$ | Predicción de regresión |

### CDF — Función de Distribución Acumulada

$$F_X(x) = P(X \leq x) = \begin{cases} \sum_{k \leq x} P(X=k) & \text{discreta} \\ \int_{-\infty}^x f_X(t) dt & \text{continua} \end{cases}$$

```python title:"PMF y PDF — visualización"
from scipy.stats import binom, norm

# PMF binomial — P(X=k) para n=10, p=0.3
n, p = 10, 0.3
k_vals = np.arange(0, n+1)
pmf_vals = binom.pmf(k_vals, n, p)

print("PMF Binomial (n=10, p=0.3):")
for k, prob in zip(k_vals, pmf_vals):
    barra = "█" * int(prob * 50)
    print(f"  P(X={k:2d}) = {prob:.4f} {barra}")

# PDF normal — densidad en puntos continuos
x_vals = np.linspace(-4, 4, 100)
pdf_vals = norm.pdf(x_vals, loc=0, scale=1)
print(f"\nPDF Normal N(0,1) en x=0: {norm.pdf(0):.4f}")
print(f"P(-1 < X < 1) = {norm.cdf(1) - norm.cdf(-1):.4f}")  # ≈ 0.6827 (regla 68%)
```

---

## 28. Esperanza, Varianza y Covarianza

> [!definition|4] Esperanza (Valor Esperado)
> $$\mathbb{E}[X] = \begin{cases} \sum_k k \cdot P(X=k) & \text{discreta} \\ \int_{-\infty}^{\infty} x \cdot f_X(x) dx & \text{continua} \end{cases}$$
> Es el "promedio ponderado por probabilidad" — el centro de masa de la distribución.

> [!definition|5] Varianza
> $$\text{Var}(X) = \mathbb{E}[(X - \mathbb{E}[X])^2] = \mathbb{E}[X^2] - (\mathbb{E}[X])^2$$
> Mide cuánto se dispersan los valores alrededor de la media.

> [!definition|6] Covarianza
> $$\text{Cov}(X, Y) = \mathbb{E}[(X - \mathbb{E}[X])(Y - \mathbb{E}[Y])] = \mathbb{E}[XY] - \mathbb{E}[X]\mathbb{E}[Y]$$
> Mide si $X$ e $Y$ varían juntas (+ correladas) o inversamente (- correladas).

### Correlación de Pearson

$$\rho(X,Y) = \frac{\text{Cov}(X,Y)}{\sqrt{\text{Var}(X)\text{Var}(Y)}} \in [-1, 1]$$

### Propiedades de la esperanza (lineales)

$$\mathbb{E}[aX + b] = a\mathbb{E}[X] + b$$
$$\mathbb{E}[X + Y] = \mathbb{E}[X] + \mathbb{E}[Y]$$
$$\text{Var}(aX + b) = a^2 \text{Var}(X)$$
$$\text{Var}(X + Y) = \text{Var}(X) + \text{Var}(Y) + 2\text{Cov}(X,Y)$$

```python title:"Esperanza, varianza y covarianza — numpy vs scipy"
from scipy import stats

np.random.seed(42)
X = np.random.randn(10000)
Y = 2 * X + np.random.randn(10000)   # correlacionados

# Esperanza
E_X = np.mean(X)
E_Y = np.mean(Y)

# Varianza
Var_X = np.var(X, ddof=1)   # ddof=1 → insesgado
Var_Y = np.var(Y, ddof=1)

# Covarianza
Cov_XY = np.cov(X, Y)[0, 1]

# Correlación
rho = Cov_XY / (np.std(X, ddof=1) * np.std(Y, ddof=1))

print(f"E[X] = {E_X:.4f}  (teórico: 0)")
print(f"Var(X) = {Var_X:.4f}  (teórico: 1)")
print(f"Cov(X,Y) = {Cov_XY:.4f}  (teórico: 2)")
print(f"ρ(X,Y) = {rho:.4f}")

# Alternativa scipy
r, p_valor = stats.pearsonr(X, Y)
print(f"Correlación Pearson (scipy): {r:.4f}, p-valor: {p_valor:.2e}")
```

---

## 29. Distribución Normal (Gaussiana)

> [!theorem|2] Distribución Normal
> $X \sim \mathcal{N}(\mu, \sigma^2)$ tiene PDF:
> $$f_X(x) = \frac{1}{\sqrt{2\pi\sigma^2}} \exp\left(-\frac{(x-\mu)^2}{2\sigma^2}\right)$$
> - $\mu$: media (centro)
> - $\sigma^2$: varianza (anchura)

### La más importante en ML

```text title:"Regla 68-95-99.7 de la Normal"
       68.27%
    ━━━━━━━━━━━━
        95.45%
    ━━━━━━━━━━━━━━━━
           99.73%
    ━━━━━━━━━━━━━━━━━━━━

  ──────┬─────┬─────┬──────
      μ-3σ μ-2σ μ-σ μ μ+σ μ+2σ μ+3σ
```

### ¿Por qué aparece en todas partes?

**Teorema del Límite Central**: la suma de muchas variables aleatorias independientes (con cualquier distribución) converge a una Normal. Por eso:
- El ruido en mediciones es Normal
- Los errores de predicción son Normales
- Las inicializaciones de pesos en NN son Normales

### Normal multivariada (clave en ML)

$$\mathbf{X} \sim \mathcal{N}(\boldsymbol{\mu}, \Sigma), \quad f(\mathbf{x}) = \frac{1}{(2\pi)^{n/2}|\Sigma|^{1/2}} \exp\left(-\frac{1}{2}(\mathbf{x}-\boldsymbol{\mu})^T\Sigma^{-1}(\mathbf{x}-\boldsymbol{\mu})\right)$$

```python title:"Normal: estándar, muestras y multivariada" hl:4,12,20
from scipy.stats import norm, multivariate_normal

# Normal estándar N(0,1)
X = norm(loc=0, scale=1)
print(f"P(X < 1.96) = {X.cdf(1.96):.4f}")   # ≈ 0.975
print(f"P(-2 < X < 2) = {X.cdf(2) - X.cdf(-2):.4f}")  # ≈ 0.9545

# Muestreo y estadísticas
muestras = X.rvs(size=10000)
print(f"Media muestral: {muestras.mean():.4f}")
print(f"Std muestral:   {muestras.std():.4f}")

# Normal multivariada 2D
media = np.array([0, 0])
cov = np.array([[1.0, 0.8], [0.8, 1.0]])   # altamente correladas
datos_mv = multivariate_normal.rvs(mean=media, cov=cov, size=1000)
print(f"\nCorrelación estimada: {np.corrcoef(datos_mv.T)[0,1]:.4f}")  # ≈ 0.8
```

---

## 30. Distribución Bernoulli y Binomial

> [!definition|7] Bernoulli($p$)
> Experimento con dos resultados: éxito (1) con probabilidad $p$, fracaso (0) con $1-p$.
> $$P(X=k) = p^k(1-p)^{1-k}, \quad k \in \{0,1\}$$
> $$\mathbb{E}[X] = p, \quad \text{Var}(X) = p(1-p)$$

> [!definition|8] Binomial($n$, $p$)
> Número de éxitos en $n$ ensayos Bernoulli independientes:
> $$P(X=k) = \binom{n}{k} p^k (1-p)^{n-k}$$
> $$\mathbb{E}[X] = np, \quad \text{Var}(X) = np(1-p)$$

**En ML**: la función de pérdida Binary Cross-Entropy es el negativo del log-likelihood de Bernoulli.

```python title:"Bernoulli y Binomial — simulación"
from scipy.stats import bernoulli, binom

p = 0.7
n = 20

# Bernoulli
B = bernoulli(p)
muestras_B = B.rvs(size=1000)
print(f"Bernoulli(p=0.7): E[X]≈{muestras_B.mean():.3f}, teórico={p}")

# Binomial
N = binom(n, p)
k_vals = np.arange(0, n+1)
pmf_b = N.pmf(k_vals)

# ¿Cuánto hay de probabilidad de obtener exactamente 15 éxitos en 20?
print(f"P(X=15 | n=20, p=0.7) = {N.pmf(15):.4f}")
print(f"P(X≥15 | n=20, p=0.7) = {N.sf(14):.4f}")   # sf = 1 - cdf

# Conexión con cross-entropy
# Si y ∈ {0,1} y ŷ = σ(z), la BCE es -log P(y|ŷ) bajo Bernoulli(ŷ)
y, y_pred = 1, 0.8
bce = -(y * np.log(y_pred) + (1-y) * np.log(1-y_pred))
log_lik = bernoulli.logpmf(y, y_pred)
print(f"\nBCE = {bce:.4f}, -log_lik = {-log_lik:.4f}")  # iguales
```

---

## 31. Distribución Poisson

> [!definition|9] Poisson($\lambda$)
> Modela el número de eventos en un intervalo fijo cuando ocurren a tasa constante $\lambda$.
> $$P(X=k) = \frac{\lambda^k e^{-\lambda}}{k!}, \quad k = 0, 1, 2, \ldots$$
> $$\mathbb{E}[X] = \text{Var}(X) = \lambda$$

**En ML**: modelado de frecuencias (número de clics, palabras en un documento, errores por tiempo).

```python title:"Distribución Poisson"
from scipy.stats import poisson

lambda_param = 3   # promedio de eventos por intervalo

P = poisson(lambda_param)
k_vals = np.arange(0, 15)

print("PMF Poisson(λ=3):")
for k in k_vals:
    prob = P.pmf(k)
    barra = "█" * int(prob * 80)
    print(f"  P(X={k:2d}) = {prob:.4f} {barra}")

print(f"\nE[X] = {P.mean():.1f}, Var(X) = {P.var():.1f}")
```

---

## 32. Distribuciones Gamma y Beta

> [!definition|10] Distribución Beta($\alpha$, $\beta$)
> Variable continua en $[0,1]$ — modela probabilidades:
> $$f(x) = \frac{x^{\alpha-1}(1-x)^{\beta-1}}{B(\alpha,\beta)}, \quad x \in [0,1]$$
> $$\mathbb{E}[X] = \frac{\alpha}{\alpha+\beta}$$

**En ML**: prior para probabilidades en modelos bayesianos. La distribución conjugada de la Bernoulli.

> [!definition|11] Distribución Gamma($\alpha$, $\beta$)
> Generaliza la exponencial. Modela tiempos de espera y varianzas:
> $$f(x) = \frac{\beta^\alpha}{\Gamma(\alpha)} x^{\alpha-1} e^{-\beta x}, \quad x > 0$$

```python title:"Beta y Gamma — distribuciones de ML"
from scipy.stats import beta, gamma

# Beta — prior para probabilidad
alpha_prior, beta_prior = 2, 5   # creencia inicial: probabilidad ~0.3

B = beta(alpha_prior, beta_prior)
x = np.linspace(0, 1, 100)
pdf_beta = B.pdf(x)
print(f"Prior Beta(2,5): E[p] = {B.mean():.3f}, Var = {B.var():.4f}")

# Después de n=10 éxitos con k=7:
# Posterior: Beta(α+k, β+n-k) = Beta(9, 8)
n_obs, k_obs = 10, 7
posterior = beta(alpha_prior + k_obs, beta_prior + n_obs - k_obs)
print(f"Posterior Beta posterior: E[p] = {posterior.mean():.3f}")

# Gamma — prior para tasas
G = gamma(a=2, scale=1/0.5)   # a=shape, scale=1/rate
print(f"\nGamma(2, rate=0.5): E[X] = {G.mean():.1f}")
```

---

## 33. Distribuciones Conjuntas, Marginales y Condicionales

> [!definition|12] Distribución conjunta
> Para $(X, Y)$: $f_{X,Y}(x, y)$ — describe la probabilidad de ambas a la vez.

> [!definition|13] Distribución marginal
> La distribución de una sola variable "marginalizando" la otra:
> $$f_X(x) = \int_{-\infty}^{\infty} f_{X,Y}(x, y) \, dy$$

> [!definition|14] Distribución condicional
> $$f_{X|Y}(x|y) = \frac{f_{X,Y}(x,y)}{f_Y(y)}$$

### Conexión con ML

```text title:"Descomposición de probabilidades en clasificación"
P(X, Y) = P(Y|X) · P(X)         ← Discriminativo: aprende P(Y|X)
         = P(X|Y) · P(Y)         ← Generativo: aprende P(X|Y) y P(Y)

Clasificador discriminativo (regresión logística, SVM): aprende P(Y|X) directamente
Clasificador generativo (Naive Bayes, LDA): modela P(X|Y) y usa Bayes
```

```python title:"Marginales y condicionales con muestras"
# Simular distribución conjunta Normal bivariada
mu = np.array([1.0, 2.0])
Sigma = np.array([[1.0, 0.6], [0.6, 1.5]])

datos = np.random.multivariate_normal(mu, Sigma, size=10000)
X_data, Y_data = datos[:, 0], datos[:, 1]

# Distribuciones marginales (ignorar la otra variable)
print(f"Marginal X: E[X]={X_data.mean():.3f}, Var(X)={X_data.var():.3f}")
print(f"Marginal Y: E[Y]={Y_data.mean():.3f}, Var(Y)={Y_data.var():.3f}")

# Distribución condicional X | Y ≈ 3 (en intervalo [2.9, 3.1])
mask = (Y_data > 2.9) & (Y_data < 3.1)
X_cond = X_data[mask]
print(f"\nCondicional X|Y≈3:")
print(f"  E[X|Y≈3] = {X_cond.mean():.3f}")
# Media condicional teórica: μ_X + ρ·(σ_X/σ_Y)·(y-μ_Y)
rho = Sigma[0,1] / np.sqrt(Sigma[0,0] * Sigma[1,1])
mu_cond = mu[0] + rho * np.sqrt(Sigma[0,0]/Sigma[1,1]) * (3 - mu[1])
print(f"  E[X|Y=3] teórico = {mu_cond:.3f}")
```

---

## 34. Ley de los Grandes Números

> [!theorem|3] Ley (Débil) de los Grandes Números
> Sea $X_1, X_2, \ldots$ variables aleatorias i.i.d. con $\mathbb{E}[X_i] = \mu$. Entonces:
> $$\bar{X}_n = \frac{1}{n}\sum_{i=1}^n X_i \xrightarrow{P} \mu \quad \text{cuando } n \to \infty$$
> El promedio de muestras converge a la esperanza teórica.

> [!theorem|4] Teorema del Límite Central (CLT)
> $$\sqrt{n}\left(\bar{X}_n - \mu\right) \xrightarrow{d} \mathcal{N}(0, \sigma^2)$$
> La distribución del promedio muestral converge a una Normal.

```text title:"LGN y CLT — convergencia del promedio"
  Media muestral con n = 10:       n = 100:         n = 1000:
  
  ─╮     ╭─                 ─╮╭─               ─╮│╭─
   ╰─╮╭─╯                   ╰╯                  ╰╯
   
  Distribución ancha         Más concentrado     Casi puntual
  
  CLT: todos convergen a N(μ, σ²/n) sin importar la distribución original
```

```python title:"LGN y CLT — demostración empírica" hl:4,14
from scipy.stats import expon

# ── Ley de los Grandes Números ───────────────
# X ~ Exponencial(λ=1), E[X] = 1
tamanos = [10, 100, 1000, 10000, 100000]
print("LGN — Convergencia de la media:")
for n in tamanos:
    muestras = expon.rvs(size=n)
    print(f"  n={n:>7}: media={muestras.mean():.6f} (teórico=1.0)")

# ── Teorema del Límite Central ────────────────
# Promediar n=30 muestras de una distribución no normal muchas veces
print("\nCLT — Distribución de la media muestral (n=30):")
medias = [expon.rvs(size=30).mean() for _ in range(5000)]
medias = np.array(medias)
print(f"  E[X̄]  = {medias.mean():.4f} (teórico E[X]=1.0)")
print(f"  Var(X̄)= {medias.var():.4f} (teórico σ²/n = {expon.var()/30:.4f})")

# Test de normalidad de las medias
_, p_valor = stats.shapiro(medias[:500])   # Shapiro-Wilk
print(f"  Test Shapiro-Wilk p={p_valor:.4f} (>0.05 → es Normal ✓)")
```

### Consecuencias en ML

1. **Estimación**: con suficientes datos, la media muestral estima la teórica
2. **Mini-batch gradientes**: el promedio de los gradientes del mini-batch converge al gradiente real
3. **Evaluación de modelos**: necesitamos suficientes ejemplos de test para que la accuracy sea representativa

---

## 📌 Resumen — Probabilidad

| Concepto | Fórmula clave | Uso en ML |
|:---------|:-------------|:----------|
| **Bayes** | $P(\theta|X) = \frac{P(X|\theta)P(\theta)}{P(X)}$ | Clasificadores bayesianos, inferencia |
| **Esperanza** | $\mathbb{E}[X] = \sum_k k \cdot P(k)$ | Media teórica, pérdida esperada |
| **Varianza** | $\text{Var}(X) = \mathbb{E}[X^2] - \mu^2$ | Regularización, incertidumbre |
| **Normal** | $\mathcal{N}(\mu, \sigma^2)$ | Inicialización, errores, CLT |
| **Bernoulli** | $p^k(1-p)^{1-k}$ | Binary Cross-Entropy |
| **CLT** | $\bar{X}_n \to \mathcal{N}(\mu, \sigma^2/n)$ | Fundamento del mini-batch |

---

## 🔗 Relacionado

- [[B04-teoria-informacion]] — entropía usa logaritmos de probabilidades
- [[B05-estadistica]] — MLE y MAP son estimación de parámetros probabilísticos
- [[B09-fundamentos-ml]] — bias-variance es un concepto de esperanza y varianza
- [[B11-modelos-supervisados]] — regresión logística modela $P(y|X)$ con Bernoulli

---

## 📝 Problemas propuestos

**P1.** Un modelo de clasificación predice spam con $P(\text{spam}) = 0.6$. El email contiene la palabra "gratis": $P(\text{"gratis"}|\text{spam}) = 0.8$, $P(\text{"gratis"}|\text{ham}) = 0.1$. Actualiza la probabilidad con Bayes.

**P2.** Demuestra que $\text{Var}(X) = \mathbb{E}[X^2] - (\mathbb{E}[X])^2$.

**P3.** Si $X \sim \mathcal{N}(5, 4)$ (media 5, varianza 4), calcula $P(3 < X < 7)$ usando `scipy.stats.norm`.

**P4.** Simula el CLT: toma muestras de distribución Uniforme$[0,1]$ y promedia grupos de `n=5, 30, 100`. Grafica los histogramas de las medias. ¿Cómo cambia la forma?

**P5.** Implementa Naive Bayes para clasificación de texto usando la clase `NaiveBayesBinario` del bloque, y pruébalo con un dataset de opiniones de películas (`sklearn.datasets.load_files`).

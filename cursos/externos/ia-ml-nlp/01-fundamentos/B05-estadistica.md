---
tags: [estadistica, MLE, MAP, intervalos-confianza, hypothesis-testing, bootstrap, correlacion-causalidad, regresion, fundamentos, matematicas]
area: fundamentos-matematicos
fase: 1
bloque: "B05"
nivel: fundamentos
prerequisitos: [[B03-probabilidad], [B04-teoria-informacion]]
temas-cubiertos: [estadistica-descriptiva, CLT, MLE, MAP, intervalos-confianza, hypothesis-testing, bootstrap, correlacion, regresion-lineal, regresion-logistica]
created: 2026-05-03
---

# B05 — Estadística para ML

> La estadística es el puente entre los datos observados y el mundo real que los generó. Antes de hacer ML, necesitas saber si tus datos son representativos, si tu modelo realmente aprendió algo, y cuánta incertidumbre tiene tu estimación.

---

## Mapa del bloque

```text title:"Temas del B05 — Estadística"
40. Estadística descriptiva vs inferencial
41. Teorema del Límite Central (CLT)
42. Estimadores — MLE y MAP
43. Intervalos de confianza
44. Hypothesis Testing — t-test, chi-cuadrado, ANOVA
45. P-values, errores tipo I y tipo II, poder estadístico
46. Bootstrap y técnicas de remuestreo
47. Correlación vs causalidad
48. Regresión lineal — perspectiva estadística pura
49. Regresión logística — perspectiva estadística pura
```

---

## 40. Estadística Descriptiva vs Inferencial

```text title:"Descriptiva vs Inferencial"
  ESTADÍSTICA DESCRIPTIVA              ESTADÍSTICA INFERENCIAL
  ─────────────────────────────────────────────────────────────
  "¿Cómo son mis datos?"               "¿Qué dicen mis datos del mundo?"
  
  • Media, mediana, moda               • Estimación puntual
  • Varianza, std, rango               • Intervalos de confianza
  • Cuantiles, percentiles             • Tests de hipótesis
  • Asimetría (skewness), curtosis     • Predicción con incertidumbre
  
  Muestra → Describir                  Muestra → Inferir sobre Población
```

### Medidas descriptivas clave

```python title:"Estadística descriptiva completa" hl:5,21
import numpy as np
from scipy import stats

np.random.seed(42)
datos = np.concatenate([
    np.random.normal(5, 1, 800),   # mayoría
    np.random.normal(10, 0.5, 200) # cola
])

# Medidas de tendencia central
media   = np.mean(datos)
mediana = np.median(datos)
moda    = stats.mode(datos.round(1), keepdims=True).mode[0]

# Medidas de dispersión
std     = np.std(datos, ddof=1)   # ddof=1: insesgado
var     = np.var(datos, ddof=1)
rango   = datos.max() - datos.min()
iqr     = np.percentile(datos, 75) - np.percentile(datos, 25)

# Forma de la distribución
skewness = stats.skew(datos)       # asimetría
curtosis = stats.kurtosis(datos)   # colas pesadas

print(f"Media:    {media:.3f}")
print(f"Mediana:  {mediana:.3f}  ← más robusta a outliers")
print(f"Std:      {std:.3f}")
print(f"IQR:      {iqr:.3f}  ← más robusto que std con outliers")
print(f"Skewness: {skewness:.3f}  (>0: cola derecha, <0: cola izquierda)")
print(f"Curtosis: {curtosis:.3f}  (>0: colas pesadas, Normal=0)")

# Percentiles (importantes para BoxPlot y outliers)
q25, q50, q75 = np.percentile(datos, [25, 50, 75])
limites_outlier = [q25 - 1.5*iqr, q75 + 1.5*iqr]
n_outliers = np.sum((datos < limites_outlier[0]) | (datos > limites_outlier[1]))
print(f"\nOutliers (regla 1.5×IQR): {n_outliers}")

# pandas describe() — el equivalente rápido
try:
    import pandas as pd
    s = pd.Series(datos)
    print(f"\nResumen pandas:\n{s.describe()}")
except ImportError:
    pass
```

---

## 41. Teorema del Límite Central (revisión aplicada)

El CLT fue presentado en [[B03-probabilidad]]. Aquí vemos sus consecuencias prácticas:

$$\bar{X}_n \sim \mathcal{N}\left(\mu, \frac{\sigma^2}{n}\right) \quad \text{para } n \text{ grande}$$

### Error Estándar de la Media

$$\text{SE} = \frac{\sigma}{\sqrt{n}}$$

El SE mide la **precisión del estimador**: cuánto varía la media muestral entre distintas muestras.

```math
# Con n=100 y sigma=5:
n = 100
sigma = 5
SE = sigma / sqrt(n)
# Con n=400 (4 veces más):
n2 = 400
SE2 = sigma / sqrt(n2)
reduction_pct = (1 - SE2/SE) * 100 %
```

> [!tip] Ley de la raíz cuadrada
> Para reducir el error a la mitad, necesitas **4 veces** más datos ($\sqrt{4} = 2$). Para reducirlo al 10%, necesitas 100 veces más datos. Esto explica por qué los grandes datasets son tan valiosos.

---

## 42. Estimadores — MLE y MAP

### Estimación Máxima Verosimilitud (MLE)

> [!definition|1] MLE
> El **estimador de máxima verosimilitud** es:
> $$\hat{\theta}_{MLE} = \arg\max_\theta \mathcal{L}(\theta; X) = \arg\max_\theta \prod_{i=1}^n p(x_i|\theta)$$
> En la práctica se maximiza el **log-likelihood** (más estable numéricamente):
> $$\hat{\theta}_{MLE} = \arg\max_\theta \sum_{i=1}^n \log p(x_i|\theta)$$

**Intuición**: encuentra los parámetros que hacen los datos observados **más probables**.

### Ejemplo: MLE de la Normal

Dado $x_1, \ldots, x_n \sim \mathcal{N}(\mu, \sigma^2)$, los estimadores MLE son:

$$\hat{\mu}_{MLE} = \bar{x} = \frac{1}{n}\sum_i x_i$$
$$\hat{\sigma}^2_{MLE} = \frac{1}{n}\sum_i (x_i - \bar{x})^2 \quad \text{(con } n \text{ no } n-1 \text{ — ¡sesgado!)}$$

### Estimación MAP (Maximum a Posteriori)

> [!definition|2] MAP
> El **estimador MAP** incorpora un prior $P(\theta)$:
> $$\hat{\theta}_{MAP} = \arg\max_\theta \underbrace{P(X|\theta)}_{\text{likelihood}} \cdot \underbrace{P(\theta)}_{\text{prior}}$$
> Es MLE con regularización. Prior Gaussiano → Ridge regression. Prior Laplaciano → Lasso.

| | MLE | MAP |
|:--|:---|:----|
| Prior | Ninguno (uniforme) | $P(\theta)$ explícito |
| Regularización | Ninguna | Implícita vía prior |
| Equivalente a | Loss sin regularizar | Loss con regularización |
| Con prior Gaussiano $\mathcal{N}(0,\tau^2)$ | — | Ridge (L2) |
| Con prior Laplaciano $\text{Lap}(0, b)$ | — | Lasso (L1) |

```python title:"MLE vs MAP — regresión lineal" hl:7,22
from sklearn.linear_model import LinearRegression, Ridge, Lasso

np.random.seed(42)
n = 50
X = np.random.randn(n, 1)
theta_real = 2.5
y = theta_real * X.ravel() + np.random.randn(n) * 0.5

# MLE = OLS (sin regularización)
lr_mle = LinearRegression()
lr_mle.fit(X, y)
print(f"MLE (OLS):  θ = {lr_mle.coef_[0]:.4f}")

# MAP con prior Gaussiano = Ridge (regularización L2)
lr_map_gauss = Ridge(alpha=1.0)   # alpha controla la fuerza del prior
lr_map_gauss.fit(X, y)
print(f"MAP (Ridge): θ = {lr_map_gauss.coef_[0]:.4f}")

# MAP con prior Laplaciano = Lasso (regularización L1, esparsidad)
lr_map_lap = Lasso(alpha=0.1)
lr_map_lap.fit(X, y)
print(f"MAP (Lasso): θ = {lr_map_lap.coef_[0]:.4f}")
print(f"Valor real:  θ = {theta_real}")

# MLE manual (log-likelihood de la Normal)
def log_likelihood_normal(theta, X, y, sigma=0.5):
    """Log-likelihood asumiendo errores N(0, sigma²)."""
    residuos = y - X.ravel() * theta
    n = len(y)
    return -n/2 * np.log(2*np.pi*sigma**2) - (1/(2*sigma**2)) * np.sum(residuos**2)

thetas = np.linspace(0, 5, 1000)
ll_vals = [log_likelihood_normal(t, X, y) for t in thetas]
theta_mle_manual = thetas[np.argmax(ll_vals)]
print(f"\nMLE manual (optimización grid): θ = {theta_mle_manual:.4f}")
```

---

## 43. Intervalos de Confianza

> [!definition|3] Intervalo de Confianza (IC)
> Un **intervalo de confianza del 95%** para $\mu$ es un intervalo que, si repitiéramos el experimento muchas veces, **contendría el verdadero parámetro el 95% de las veces**.

### IC para la media (CLT)

$$\bar{x} \pm z_{\alpha/2} \cdot \frac{s}{\sqrt{n}}$$

donde $z_{0.025} = 1.96$ para 95%.

> [!warning] Interpretación incorrecta común
> ❌ "Hay 95% de probabilidad de que μ esté en el intervalo."
> ✅ "Si repitiéramos el experimento muchas veces, el 95% de los intervalos calculados contendrían μ."
> El parámetro μ es fijo, el intervalo es aleatorio.

```python title:"Intervalos de Confianza — 3 métodos" hl:5,17,24
from scipy import stats

np.random.seed(42)
mu_real = 10.0
datos = np.random.normal(mu_real, 2, size=50)

# Método 1: IC usando CLT (n grande)
n = len(datos)
media = datos.mean()
se = datos.std(ddof=1) / np.sqrt(n)
z = 1.96   # z para 95%
ic_clt = (media - z*se, media + z*se)
print(f"IC 95% (CLT):    ({ic_clt[0]:.3f}, {ic_clt[1]:.3f})")

# Método 2: IC usando t-Student (n pequeño / std desconocida)
ic_t = stats.t.interval(0.95, df=n-1, loc=media, scale=se)
print(f"IC 95% (t-dist): ({ic_t[0]:.3f}, {ic_t[1]:.3f})")

# Método 3: IC con bootstrap (no paramétrico)
n_boot = 10000
medias_boot = [np.random.choice(datos, size=n, replace=True).mean()
               for _ in range(n_boot)]
ic_boot = np.percentile(medias_boot, [2.5, 97.5])
print(f"IC 95% (bootstrap): ({ic_boot[0]:.3f}, {ic_boot[1]:.3f})")
print(f"Valor real: μ = {mu_real} {'✓' if ic_clt[0] <= mu_real <= ic_clt[1] else '✗'}")

# Simulación: cobertura del IC
n_sim = 1000
dentro = 0
for _ in range(n_sim):
    muestra = np.random.normal(mu_real, 2, n)
    med = muestra.mean()
    se_sim = muestra.std(ddof=1) / np.sqrt(n)
    ic = (med - 1.96*se_sim, med + 1.96*se_sim)
    if ic[0] <= mu_real <= ic[1]:
        dentro += 1
print(f"\nCobertura empírica IC 95%: {dentro/n_sim:.3f}  (esperado: 0.95)")
```

---

## 44 & 45. Tests de Hipótesis, P-values y Errores

> [!definition|4] Test de Hipótesis
> Marco para decidir si los datos apoyan o refutan una hipótesis:
> - $H_0$ (nula): "no hay efecto" — lo que queremos descartar
> - $H_1$ (alternativa): "hay efecto" — lo que queremos demostrar

### P-value

$$p\text{-value} = P(\text{estadístico} \geq t_{\text{observado}} | H_0 \text{ es verdadera})$$

Si $p < \alpha$ (ej: 0.05) → **rechazamos $H_0$**.

### Tipos de errores

```text title:"Matriz de decisión — Errores Tipo I y II"
                    Realidad
                  H₀ verdadera    H₁ verdadera
                 ┌─────────────┬─────────────┐
  No rechazar H₀│  Correcto   │  Error II   │
                 │    (1-α)    │    (β)      │
  Decisión       ├─────────────┼─────────────┤
  Rechazar H₀   │  Error I    │  Correcto   │
                 │    (α)      │   (1-β)     │
                 └─────────────┴─────────────┘
  
  Error Tipo I  (α): falso positivo — rechazar H₀ siendo verdadera
  Error Tipo II (β): falso negativo — no rechazar H₀ siendo falsa
  Poder = 1-β: probabilidad de detectar el efecto cuando existe
```

### Tests fundamentales

```python title:"t-test, chi-cuadrado, ANOVA — ejemplos completos" hl:5,19,33
from scipy.stats import ttest_ind, ttest_1samp, chi2_contingency, f_oneway

# ── t-test de una muestra: H₀: μ = 5 ─────────────────────
np.random.seed(42)
muestra = np.random.normal(5.3, 1, 30)   # media real 5.3, no 5
estadistico, p_valor = ttest_1samp(muestra, popmean=5)
print(f"t-test una muestra (H₀: μ=5):")
print(f"  t={estadistico:.4f}, p={p_valor:.4f}")
print(f"  {'Rechazo H₀ (p<0.05)' if p_valor < 0.05 else 'No rechazo H₀'}\n")

# ── t-test dos muestras: H₀: μ₁ = μ₂ ───────────────────────
grupo_A = np.random.normal(5, 1, 50)    # modelo A
grupo_B = np.random.normal(5.5, 1, 50)  # modelo B — ligeramente mejor
t, p = ttest_ind(grupo_A, grupo_B, equal_var=False)  # Welch
print(f"t-test dos muestras (H₀: μA = μB):")
print(f"  t={t:.4f}, p={p:.4f}")
print(f"  {'Diferencia significativa ✓' if p < 0.05 else 'Sin diferencia'}\n")

# ── Chi-cuadrado: H₀: independencia ─────────────────────────
# ¿El rating de una película depende del género?
tabla = np.array([
    [200, 150, 50],    # Acción: positivo, neutro, negativo
    [100, 80,  120],   # Romance: positivo, neutro, negativo
])
chi2, p_chi, dof, esperado = chi2_contingency(tabla)
print(f"Chi-cuadrado (independencia género-rating):")
print(f"  χ²={chi2:.4f}, p={p_chi:.6f}, dof={dof}")
print(f"  {'Género SÍ afecta rating ✓' if p_chi < 0.05 else 'No hay relación'}\n")

# ── ANOVA: H₀: todas las medias iguales ─────────────────────
modelo1 = np.random.normal(0.82, 0.02, 20)   # accuracy modelo 1
modelo2 = np.random.normal(0.85, 0.02, 20)   # accuracy modelo 2
modelo3 = np.random.normal(0.84, 0.02, 20)   # accuracy modelo 3
F, p_anova = f_oneway(modelo1, modelo2, modelo3)
print(f"ANOVA (diferencias entre 3 modelos):")
print(f"  F={F:.4f}, p={p_anova:.6f}")
print(f"  {'Los modelos difieren significativamente' if p_anova < 0.05 else 'Sin diferencia'}")
```

### Corrección por comparaciones múltiples

> [!warning] Problema del p-hacking
> Si haces 20 tests con $\alpha=0.05$, esperarías 1 falso positivo por azar.
> Corrección de Bonferroni: $\alpha_{\text{corregido}} = \alpha / m$ donde $m$ es el número de tests.

```python title:"Bonferroni y Benjamini-Hochberg"
from statsmodels.stats.multitest import multipletests

# 10 tests de hipótesis — algunos son ruido puro
p_valores = np.array([0.001, 0.04, 0.12, 0.035, 0.45, 0.02,
                       0.88, 0.031, 0.75, 0.15])

# Bonferroni (conservador)
rechazar_bon, p_bon, _, _ = multipletests(p_valores, alpha=0.05, method='bonferroni')
print(f"Bonferroni — tests rechazados: {rechazar_bon.sum()} de {len(p_valores)}")

# Benjamini-Hochberg (FDR — más potente que Bonferroni)
rechazar_bh, p_bh, _, _ = multipletests(p_valores, alpha=0.05, method='fdr_bh')
print(f"B-H (FDR)  — tests rechazados: {rechazar_bh.sum()} de {len(p_valores)}")
```

---

## 46. Bootstrap y Remuestreo

> [!definition|5] Bootstrap
> Técnica no paramétrica para estimar la distribución de un estadístico **remuestreando con reemplazo** del dataset.

```text title:"Bootstrap — idea central"
  Muestra original (n=100): [x₁, x₂, ..., x₁₀₀]
                                    ↓ muestrear con reemplazo
  Bootstrap sample 1: [x₃, x₁, x₁, x₇, x₃, ...]   → estadístico θ̂₁
  Bootstrap sample 2: [x₁₀, x₄, x₉, x₁, x₂, ...]  → estadístico θ̂₂
  ...
  Bootstrap sample B: [...]                           → estadístico θ̂_B
  
  Distribución de {θ̂₁, ..., θ̂_B} ≈ distribución muestral de θ̂
```

```python title:"Bootstrap — IC para cualquier estadístico" hl:4,19
def bootstrap(datos, estadistico_fn, n_boot=10000, alpha=0.05):
    """
    IC bootstrap para cualquier estadístico.
    estadistico_fn: función que toma array y devuelve escalar.
    """
    n = len(datos)
    stats_boot = np.array([
        estadistico_fn(np.random.choice(datos, size=n, replace=True))
        for _ in range(n_boot)
    ])
    ic_low  = np.percentile(stats_boot, 100 * alpha/2)
    ic_high = np.percentile(stats_boot, 100 * (1 - alpha/2))
    return stats_boot, (ic_low, ic_high)

# Ejemplo: IC para la mediana (difícil analíticamente)
np.random.seed(42)
datos = np.random.exponential(scale=2, size=100)

_, ic_media   = bootstrap(datos, np.mean)
_, ic_mediana = bootstrap(datos, np.median)
_, ic_std     = bootstrap(datos, np.std)

print(f"IC 95% para la media:   ({ic_media[0]:.4f}, {ic_media[1]:.4f})")
print(f"IC 95% para la mediana: ({ic_mediana[0]:.4f}, {ic_mediana[1]:.4f})")
print(f"IC 95% para el std:     ({ic_std[0]:.4f}, {ic_std[1]:.4f})")

# En ML: bootstrap para IC del accuracy de un modelo
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split

iris = load_iris()
X_tr, X_te, y_tr, y_te = train_test_split(iris.data, iris.target, test_size=0.3)
clf = DecisionTreeClassifier().fit(X_tr, y_tr)
y_pred = clf.predict(X_te)

# Bootstrap del accuracy
correct = (y_pred == y_te).astype(float)
_, ic_acc = bootstrap(correct, np.mean, n_boot=5000)
print(f"\nAccuracy: {correct.mean():.4f}, IC 95%: ({ic_acc[0]:.4f}, {ic_acc[1]:.4f})")
```

---

## 47. Correlación vs Causalidad

> [!warning] "Correlación no implica causalidad"
> Este es uno de los errores más peligrosos en ciencia de datos. Correlación alta ≠ causa.

### Tipos de relaciones

```text title:"Correlación ≠ Causalidad — ejemplos"
  1. Correlación directa (A → B):
     Ejercicio → Mejor salud cardiovascular ✓

  2. Correlación inversa (A ← B):
     Más doctores → Más enfermos (los enfermos atraen doctores, no al revés)
     
  3. Variable de confusión (C → A y C → B):
     Helados vendidos ↔ Ahogamientos
     Variable oculta: calor → más helados Y más gente en piscinas
     
  4. Causalidad inversa con retroalimentación:
     Éxito → Esfuerzo → Éxito
```

### Correlación de Pearson y Spearman

```python title:"Correlaciones — Pearson, Spearman y peligros" hl:5,15,25
from scipy.stats import pearsonr, spearmanr

np.random.seed(42)
n = 100

# Relación lineal — Pearson captura bien
X = np.random.randn(n)
Y_lineal = 2 * X + np.random.randn(n) * 0.5
r_pearson, p = pearsonr(X, Y_lineal)
r_spearman, _ = spearmanr(X, Y_lineal)
print(f"Lineal: Pearson r={r_pearson:.3f}, Spearman ρ={r_spearman:.3f}")

# Relación no lineal — Pearson falla
Y_cuad = X**2 + np.random.randn(n) * 0.1   # U-shape
r_pearson2, _ = pearsonr(X, Y_cuad)
r_spearman2, _ = spearmanr(X, Y_cuad)
print(f"No lineal (X²): Pearson r={r_pearson2:.3f}, Spearman ρ={r_spearman2:.3f}")
# Pearson ≈ 0 (no detecta), Spearman también bajo (relación simétrica)

# Spearman captura relaciones monotónicas no lineales
Y_mono = np.exp(X) + np.random.randn(n) * 0.5   # exponencial
r_pear3, _ = pearsonr(X, Y_mono)
r_spear3, _ = spearmanr(X, Y_mono)
print(f"Monotónica (exp): Pearson r={r_pear3:.3f}, Spearman ρ={r_spear3:.3f}")
# Spearman captura, Pearson es inferior

# Matriz de correlación — para datasets
import pandas as pd
df = pd.DataFrame({'X': X, 'Y_lineal': Y_lineal,
                   'Y_cuad': Y_cuad, 'Y_mono': Y_mono})
print(f"\nMatriz de correlación:\n{df.corr().round(3)}")
```

---

## 48. Regresión Lineal — Perspectiva Estadística

La regresión lineal desde estadística nos da mucho más que la ecuación de la recta:

$$\mathbf{y} = X\boldsymbol{\beta} + \boldsymbol{\varepsilon}, \quad \boldsymbol{\varepsilon} \sim \mathcal{N}(\mathbf{0}, \sigma^2 I)$$

### Supuestos del modelo lineal (OLS)

1. **Linealidad**: $\mathbb{E}[y|X] = X\boldsymbol{\beta}$
2. **Homoscedasticidad**: $\text{Var}(\varepsilon_i) = \sigma^2$ (varianza constante)
3. **Independencia**: $\varepsilon_i \perp \varepsilon_j$
4. **Normalidad**: $\varepsilon \sim \mathcal{N}(0, \sigma^2)$ (para inferencia)

### Solución OLS y propiedades

$$\hat{\boldsymbol{\beta}} = (X^TX)^{-1}X^T\mathbf{y}$$

Bajo los supuestos anteriores:
$$\hat{\boldsymbol{\beta}} \sim \mathcal{N}\left(\boldsymbol{\beta}, \sigma^2(X^TX)^{-1}\right)$$

```python title:"Regresión lineal — inferencia estadística completa" hl:5,25
import statsmodels.api as sm
from sklearn.datasets import make_regression

np.random.seed(42)
X_data, y_data, coef_real = make_regression(
    n_samples=100, n_features=3, noise=10, coef=True, random_state=42
)

# OLS con statsmodels (da intervalos de confianza, p-values, etc.)
X_sm = sm.add_constant(X_data)   # agregar intercepto
modelo = sm.OLS(y_data, X_sm).fit()

print(modelo.summary())

# Diagnóstico de residuales
residuos = modelo.resid
residuos_std = (residuos - residuos.mean()) / residuos.std()

# Test de normalidad de residuales (supuesto 4)
_, p_shapiro = stats.shapiro(residuos[:50])   # max 50 para Shapiro
print(f"\nTest Shapiro-Wilk (normalidad residuos): p={p_shapiro:.4f}")
print(f"{'Los residuos son normales ✓' if p_shapiro > 0.05 else 'Residuos no normales ✗'}")

# R² y R² ajustado
print(f"\nR²       = {modelo.rsquared:.4f}")
print(f"R² ajust = {modelo.rsquared_adj:.4f}")
```

### R² y sus limitaciones

$$R^2 = 1 - \frac{\text{SS}_{res}}{\text{SS}_{tot}} = 1 - \frac{\sum(y_i - \hat{y}_i)^2}{\sum(y_i - \bar{y})^2}$$

> [!warning] R² siempre aumenta con más features
> Agregar features irrelevantes aumenta el R². Usa **R² ajustado** que penaliza la complejidad.

---

## 49. Regresión Logística — Perspectiva Estadística

No es regresión — es clasificación. Modela la probabilidad de clase:

$$P(y=1|X) = \sigma(X\boldsymbol{\beta}) = \frac{1}{1+e^{-X\boldsymbol{\beta}}}$$

### Función de log-odds (logit)

$$\text{logit}(p) = \log\frac{p}{1-p} = X\boldsymbol{\beta}$$

El **odds ratio** $e^{\beta_j}$ indica cómo cambia el odds cuando $x_j$ aumenta en 1 unidad.

```python title:"Regresión logística — inferencia estadística" hl:5,20
import statsmodels.api as sm
from sklearn.datasets import load_breast_cancer

datos = load_breast_cancer()
X_bc = datos.data[:, :5]   # primeras 5 features
y_bc = datos.target

# Logística con statsmodels (para inferencia: IC, p-values)
X_sm = sm.add_constant(X_bc)
modelo_logit = sm.Logit(y_bc, X_sm).fit(disp=0)
print(modelo_logit.summary())

# Odds ratios con IC
odds_ratios = np.exp(modelo_logit.params)
ic_or = np.exp(modelo_logit.conf_int())
print("\nOdds Ratios:")
for i, (nombre, or_, ic) in enumerate(zip(
    ['const'] + [f'feat_{j}' for j in range(5)],
    odds_ratios, ic_or.values
)):
    print(f"  {nombre:10s}: OR={or_:.4f}, IC=({ic[0]:.4f}, {ic[1]:.4f})")

# Comparar: sklearn vs statsmodels
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_sc = scaler.fit_transform(X_bc)
lr_sk = LogisticRegression(C=1e10).fit(X_sc, y_bc)  # sin regularización
print(f"\nAccuracy (sklearn): {lr_sk.score(X_sc, y_bc):.4f}")
```

---

## 📌 Resumen — Estadística para ML

| Concepto | Fórmula / Herramienta | Uso en ML |
|:---------|:---------------------|:----------|
| **MLE** | $\arg\max \sum \log p(x_i|\theta)$ | Entrenar cualquier modelo probabilístico |
| **MAP** | MLE + prior → Ridge o Lasso | Regularización |
| **IC 95%** | $\bar{x} \pm 1.96 \cdot \text{SE}$ | Incertidumbre de métricas |
| **t-test** | $t = (\bar{x}-\mu_0)/(\text{SE})$ | Comparar modelos A vs B |
| **Chi-cuadrado** | Test de independencia | Selección de features categóricos |
| **Bootstrap** | Remuestreo con reemplazo | IC no paramétrico para cualquier métrica |
| **R²** | $1 - SS_{res}/SS_{tot}$ | Calidad de regresión |

---

## 🔗 Relacionado

- [[B03-probabilidad]] — MLE y MAP vienen del Teorema de Bayes
- [[B04-teoria-informacion]] — MLE es equivalente a minimizar cross-entropy
- [[B09-fundamentos-ml]] — cross-validation es una forma de remuestreo
- [[B11-modelos-supervisados]] — regresión logística es el clasificador más interpretable

---

## 📝 Problemas propuestos

**P1.** Demuestra que el estimador MLE de la media Normal $\hat{\mu}_{MLE} = \bar{x}$ igualando la derivada del log-likelihood a cero.

**P2.** Implementa un test t para comparar el accuracy de dos modelos entrenados en el mismo dataset (con diferentes splits). ¿Cuándo el test dice que realmente son diferentes?

**P3.** Genera datos $y = 3x^2 - x + 2 + \varepsilon$ y ajusta una regresión lineal. Analiza los residuos: ¿se viola algún supuesto? ¿Qué puedes hacer?

**P4.** Usa bootstrap para estimar el IC del coeficiente de correlación de Spearman entre dos variables de tu elección del dataset `iris`.

**P5.** En regresión logística, el coeficiente $\beta_j$ tiene interpretación en términos de odds ratios. Para el dataset `breast_cancer`, identifica las features más importantes por el valor de $e^{\beta_j}$.

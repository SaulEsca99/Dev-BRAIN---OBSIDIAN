---
tags: [teoria-informacion, entropia, cross-entropy, KL-divergencia, informacion-mutua, fundamentos, matematicas]
area: fundamentos-matematicos
fase: 1
bloque: "B04"
nivel: fundamentos
prerequisitos: [[B03-probabilidad]]
temas-cubiertos: [entropia-shannon, cross-entropy, KL-divergence, JS-divergence, informacion-mutua]
created: 2026-05-03
---

# B04 — Teoría de la Información para ML

> La Teoría de la Información responde: ¿cuánta información hay en un mensaje? ¿Qué tan sorprendente es un evento? Estas respuestas dan lugar a las funciones de pérdida más usadas en ML: **Cross-Entropy** y **KL Divergence**.

---

## Mapa del bloque

```text title:"Temas del B04 — Teoría de la Información"
35. Entropía de Shannon
36. Entropía cruzada (cross-entropy) y su conexión con loss functions
37. KL Divergence
38. Divergencia de Jensen-Shannon
39. Información mutua
```

---

## 35. Entropía de Shannon

### ¿Qué es la información?

Antes de definir entropía, entendemos qué es la **información** de un evento:

$$I(x) = -\log_2 P(x) \quad \text{(en bits)}$$

```text title:"Información vs Probabilidad — intuición"
  Evento                        P(x)     I(x) = -log₂P(x)
  ──────────────────────────────────────────────────────────
  "El sol saldrá mañana"        ≈ 1.0    ≈ 0 bits  ← 0 sorpresa, 0 info
  "Sacar cara en moneda"        0.5      1 bit
  "Sacar 6 en un dado"          1/6      2.58 bits
  "Ganar la lotería"            1/14M    23.7 bits ← máxima sorpresa
  
  Regla: eventos improbables = mucha información
         eventos seguros     = poca información
```

> [!definition|1] Entropía de Shannon
> La **entropía** $H(X)$ es el promedio de la información de todos los eventos:
> $$H(X) = -\sum_{x \in \mathcal{X}} P(x) \log P(x) = \mathbb{E}[-\log P(X)]$$
> Mide la **incertidumbre promedio** de la distribución. Se puede usar $\log_2$ (bits) o $\ln$ (nats).

### Propiedades fundamentales

$$H(X) \geq 0 \quad \text{(siempre no negativa)}$$
$$H(X) \leq \log |\mathcal{X}| \quad \text{(máximo con distribución uniforme)}$$
$$H(X) = 0 \iff X \text{ es determinista (sin incertidumbre)}$$

```text title:"Entropía de una moneda con sesgo p"
  H(p) = -p·log(p) - (1-p)·log(1-p)
  
  H(p)
   1 ┤           ╭──╮
     │         ╭╯    ╰╮
  0.5┤       ╭╯        ╰╮
     │     ╭╯            ╰╮
   0 ┤────╯                ╰────
     0   0.25  0.5  0.75   1    p
              ↑
       Máxima incertidumbre
       (moneda justa, H=1 bit)
```

```python title:"Entropía de Shannon — implementación" hl:4,16
import numpy as np
from scipy.stats import entropy as scipy_entropy

def entropia(p, base=2):
    """
    Entropía de Shannon de una distribución discreta.
    p: array de probabilidades (deben sumar 1)
    """
    p = np.asarray(p, dtype=float)
    p = p[p > 0]   # ignorar probabilidades 0 (0·log(0) = 0)
    return -np.sum(p * np.log(p)) / np.log(base)

# Distribución uniforme — máxima entropía
p_uniforme = np.array([0.25, 0.25, 0.25, 0.25])   # 4 clases iguales
p_sesgada  = np.array([0.97, 0.01, 0.01, 0.01])   # casi determinista
p_binaria  = np.array([0.5, 0.5])                  # moneda justa

print(f"H(uniforme 4 clases) = {entropia(p_uniforme):.4f} bits")  # 2.0
print(f"H(sesgada)           = {entropia(p_sesgada):.4f} bits")   # ≈ 0.2
print(f"H(moneda justa)      = {entropia(p_binaria):.4f} bits")   # 1.0

# Curva de entropía binaria
p_vals = np.linspace(1e-10, 1-1e-10, 1000)
H_vals = -(p_vals * np.log2(p_vals) + (1-p_vals) * np.log2(1-p_vals))
p_max  = p_vals[np.argmax(H_vals)]
print(f"Máxima entropía binaria en p={p_max:.3f}, H={H_vals.max():.4f} bits")  # 0.5, 1.0
```

---

## 36. Entropía Cruzada (Cross-Entropy)

> [!definition|2] Cross-Entropy
> La **entropía cruzada** entre distribuciones $P$ (verdadera) y $Q$ (aproximación):
> $$H(P, Q) = -\sum_x P(x) \log Q(x) = \mathbb{E}_P[-\log Q(X)]$$
> Mide el "costo promedio" de codificar eventos de $P$ usando el código óptimo para $Q$.

### Relación con la entropía

$$H(P, Q) = H(P) + D_{KL}(P \| Q) \geq H(P)$$

La cross-entropy es siempre mayor o igual a la entropía (igualdad cuando $P = Q$).

### Por qué es la función de pérdida de clasificación

En clasificación multiclase:
- $P$ = etiquetas reales (distribución one-hot)
- $Q$ = predicciones del modelo (softmax)

$$\mathcal{L}_{CE} = H(P, Q) = -\sum_c y_c \log \hat{y}_c = -\log \hat{y}_{y_{\text{real}}}$$

Porque $P$ es one-hot, solo sobrevive el término de la clase correcta.

```python title:"Cross-Entropy — clasificación multiclase" hl:4,16,26
def cross_entropy(y_real, y_pred, epsilon=1e-15):
    """
    Cross-entropy para clasificación.
    y_real: one-hot o clase entera  
    y_pred: probabilidades softmax
    """
    y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
    if y_real.ndim == 1:   # etiqueta entera → one-hot
        return -np.log(y_pred[y_real])
    else:                   # one-hot
        return -np.sum(y_real * np.log(y_pred))

# Ejemplo: 3 clases, predicción vs realidad
y_real_onehot = np.array([0, 1, 0])   # clase 1 es la correcta
y_pred_buena  = np.array([0.05, 0.90, 0.05])   # modelo seguro y correcto
y_pred_mala   = np.array([0.05, 0.10, 0.85])   # modelo seguro pero incorrecto
y_pred_incierta = np.array([0.33, 0.34, 0.33]) # modelo indeciso

print(f"CE (predicción buena):    {cross_entropy(y_real_onehot, y_pred_buena):.4f}")
print(f"CE (predicción mala):     {cross_entropy(y_real_onehot, y_pred_mala):.4f}")
print(f"CE (predicción incierta): {cross_entropy(y_real_onehot, y_pred_incierta):.4f}")

# Con PyTorch
import sys
try:
    import torch
    import torch.nn as nn
    ce_loss = nn.CrossEntropyLoss()
    logits = torch.tensor([[2.0, 5.0, 1.0]])   # antes de softmax
    target = torch.tensor([1])                  # clase correcta = 1
    print(f"\nCE (PyTorch): {ce_loss(logits, target).item():.4f}")
except ImportError:
    print("(PyTorch no disponible)")
```

### Conexión MLE — probabilidad máxima

Maximizar el log-likelihood de un clasificador es **equivalente** a minimizar la cross-entropy:

$$\hat{\theta} = \arg\max_\theta \sum_i \log P_\theta(y_i|x_i) = \arg\min_\theta -\sum_i \log P_\theta(y_i|x_i) = \arg\min_\theta H(P, Q_\theta)$$

---

## 37. KL Divergence (Divergencia de Kullback-Leibler)

> [!definition|3] KL Divergence
> $$D_{KL}(P \| Q) = \sum_x P(x) \log \frac{P(x)}{Q(x)} = \mathbb{E}_P\left[\log \frac{P}{Q}\right]$$
> Mide cuánta información se pierde al aproximar $P$ con $Q$.

### Propiedades críticas

$$D_{KL}(P \| Q) \geq 0 \quad \text{(Desigualdad de Gibbs)}$$
$$D_{KL}(P \| Q) = 0 \iff P = Q$$
$$D_{KL}(P \| Q) \neq D_{KL}(Q \| P) \quad \text{(¡no es simétrica!)}$$

> [!warning] KL no es una distancia
> No es simétrica, no cumple la desigualdad triangular. Es una **divergencia**, no una distancia. $D_{KL}(P\|Q)$ = "forward KL" (cubre todos los modos de P). $D_{KL}(Q\|P)$ = "reverse KL" (se concentra en un modo).

### Conexión con Cross-Entropy

$$D_{KL}(P \| Q) = H(P, Q) - H(P)$$

Minimizar la cross-entropy es equivalente a minimizar la KL divergencia cuando $H(P)$ es constante (como en clasificación).

### En VAEs (Variational Autoencoders)

La función de pérdida del VAE usa KL directamente:
$$\mathcal{L}_{\text{VAE}} = \underbrace{H(P,Q)}_{\text{reconstrucción}} + \underbrace{D_{KL}(q(z|x) \| p(z))}_{\text{regularización}}$$

```python title:"KL Divergence — cálculo e interpretación" hl:4,18
from scipy.stats import entropy as kl_scipy

def kl_divergence(P, Q, epsilon=1e-15):
    """D_KL(P || Q) — forward KL."""
    P = np.asarray(P, dtype=float) + epsilon
    Q = np.asarray(Q, dtype=float) + epsilon
    P = P / P.sum()   # normalizar
    Q = Q / Q.sum()
    return np.sum(P * np.log(P / Q))

# Ejemplo: P = distribución real, Q = aproximación
P = np.array([0.1, 0.4, 0.5])
Q1 = np.array([0.1, 0.4, 0.5])   # Q = P exacto
Q2 = np.array([0.33, 0.33, 0.34]) # Q uniforme
Q3 = np.array([0.0, 0.0, 1.0])   # Q concentrada en clase 3

print(f"D_KL(P || P)  = {kl_divergence(P, P):.6f}")   # ≈ 0
print(f"D_KL(P || uniforme) = {kl_divergence(P, Q2):.4f}")
print(f"D_KL(P || delta_3) = {kl_divergence(P, Q3):.4f}")

# Asimetría: forward vs reverse KL
print(f"\nD_KL(P||Q2) = {kl_divergence(P, Q2):.4f}")
print(f"D_KL(Q2||P) = {kl_divergence(Q2, P):.4f}")   # diferente!

# Verificar con scipy
print(f"\nVerificación scipy: {kl_scipy(P + 1e-15, Q2 + 1e-15):.4f}")
```

---

## 38. Divergencia de Jensen-Shannon

> [!definition|4] Divergencia de Jensen-Shannon
> $$D_{JS}(P \| Q) = \frac{1}{2} D_{KL}\left(P \| M\right) + \frac{1}{2} D_{KL}\left(Q \| M\right)$$
> donde $M = \frac{1}{2}(P + Q)$ es la distribución promedio.

### Ventajas sobre KL

| KL | JS |
|:---|:---|
| Asimétrica | **Simétrica**: $D_{JS}(P\|Q) = D_{JS}(Q\|P)$ |
| Puede ser $\infty$ | **Acotada**: $D_{JS} \in [0, \log 2]$ |
| No es distancia | $\sqrt{D_{JS}}$ **sí es distancia** |

**En ML**: las GANs originales minimizan la JS divergence entre la distribución real y la generada.

```python title:"JS Divergence — simétrica y acotada"
def js_divergence(P, Q):
    """Divergencia Jensen-Shannon — simétrica."""
    P = np.asarray(P, dtype=float)
    Q = np.asarray(Q, dtype=float)
    P = P / P.sum()
    Q = Q / Q.sum()
    M = 0.5 * (P + Q)
    return 0.5 * kl_divergence(P, M) + 0.5 * kl_divergence(Q, M)

P = np.array([0.1, 0.4, 0.5])
Q = np.array([0.3, 0.4, 0.3])

print(f"D_JS(P, Q) = {js_divergence(P, Q):.4f}")
print(f"D_JS(Q, P) = {js_divergence(Q, P):.4f}")   # iguales ✓
print(f"JS está acotada: {js_divergence(P, Q) <= np.log(2):.0f} (≤ log2 = {np.log(2):.4f})")

# Distancia JSD (raíz cuadrada de JS)
jsd_dist = np.sqrt(js_divergence(P, Q))
print(f"Distancia JSD = {jsd_dist:.4f}")
```

---

## 39. Información Mutua

> [!definition|5] Información Mutua
> $$I(X; Y) = \sum_{x,y} P(x,y) \log \frac{P(x,y)}{P(x)P(y)} = D_{KL}(P(X,Y) \| P(X)P(Y))$$
> Cuánta información comparten $X$ e $Y$. Cuánto reduce la incertidumbre de $Y$ conocer $X$.

### Propiedades

$$I(X;Y) = H(X) - H(X|Y) = H(Y) - H(Y|X)$$
$$I(X;Y) \geq 0, \quad I(X;Y) = 0 \iff X \perp Y$$

```text title:"Diagrama de Venn de entropías"
  ┌─────────────────────────────────┐
  │         H(X,Y) — conjunta       │
  │  ┌────────────┐ ┌─────────────┐ │
  │  │  H(X|Y)    │ │   H(Y|X)   │ │
  │  │   (solo X) │▓│   (solo Y) │ │
  │  └────────────┘▓└─────────────┘ │
  │               ▓▓                │
  │           I(X;Y)                │
  │         (compartida)            │
  └─────────────────────────────────┘
  
  I(X;Y) = región de solapamiento
```

### En ML: selección de features e ICA

```python title:"Información mutua — feature selection" hl:3,14
from sklearn.feature_selection import mutual_info_classif

# ── Información Mutua desde cero (variables discretas) ─────
def informacion_mutua(X, Y):
    """I(X;Y) para variables discretas."""
    n = len(X)
    valores_X = np.unique(X)
    valores_Y = np.unique(Y)
    MI = 0
    for x in valores_X:
        for y in valores_Y:
            p_xy = np.mean((X == x) & (Y == y))
            p_x  = np.mean(X == x)
            p_y  = np.mean(Y == y)
            if p_xy > 0:
                MI += p_xy * np.log(p_xy / (p_x * p_y))
    return MI

# Ejemplo: X e Y correlacionados
np.random.seed(42)
X = np.random.randint(0, 4, 1000)
Y = X + np.random.randint(0, 2, 1000)  # Y depende de X (con ruido)
Z = np.random.randint(0, 4, 1000)      # Z independiente de X

print(f"I(X; Y) = {informacion_mutua(X, Y):.4f}  ← Y depende de X")
print(f"I(X; Z) = {informacion_mutua(X, Z):.4f}  ← Z independiente")

# ── Feature selection con sklearn ─────────────────────────
from sklearn.datasets import load_iris
iris = load_iris()
mi_scores = mutual_info_classif(iris.data, iris.target, random_state=42)
print("\nImportancia de features (Iris) por Información Mutua:")
for fname, score in zip(iris.feature_names, mi_scores):
    barra = "█" * int(score * 20)
    print(f"  {fname:30s}: {score:.4f} {barra}")
```

### Normalized Mutual Information (NMI)

$$\text{NMI}(X,Y) = \frac{I(X;Y)}{\sqrt{H(X)H(Y)}} \in [0, 1]$$

Útil para comparar clusters (evaluación de K-Means):

```python title:"NMI para evaluación de clustering"
from sklearn.metrics import normalized_mutual_info_score

# Simular etiquetas reales vs etiquetas del clustering
y_real     = np.array([0, 0, 1, 1, 2, 2, 0, 1, 2])
y_cluster1 = np.array([0, 0, 1, 1, 2, 2, 0, 1, 2])  # perfecto
y_cluster2 = np.array([1, 0, 0, 2, 1, 2, 1, 0, 2])  # malo

print(f"NMI (clustering perfecto): {normalized_mutual_info_score(y_real, y_cluster1):.4f}")
print(f"NMI (clustering malo):     {normalized_mutual_info_score(y_real, y_cluster2):.4f}")
```

---

## 📌 Resumen — Teoría de la Información

| Concepto | Fórmula | Uso en ML |
|:---------|:--------|:----------|
| **Información** | $I(x) = -\log P(x)$ | Sorpresa de un evento |
| **Entropía** | $H(X) = -\mathbb{E}[\log P]$ | Incertidumbre de una distribución |
| **Cross-Entropy** | $H(P,Q) = -\sum P \log Q$ | **Función de pérdida** en clasificación |
| **KL Divergence** | $D_{KL} = \sum P \log(P/Q)$ | VAEs, medir diferencia entre distribuciones |
| **JS Divergence** | $D_{JS} = \frac{1}{2}KL(P\|M) + \frac{1}{2}KL(Q\|M)$ | GANs |
| **Info. Mutua** | $I(X;Y) = H(X) - H(X\|Y)$ | Feature selection, ICA |

### Relación entre conceptos

$$H(P, Q) = \underbrace{H(P)}_{\text{entropía}} + \underbrace{D_{KL}(P\|Q)}_{\text{costo extra por usar Q}}$$

---

## 🔗 Relacionado

- [[B03-probabilidad]] — entropía es esperanza del negativo del log-probabilidad
- [[B05-estadistica]] — MLE minimiza la cross-entropy
- [[B09-fundamentos-ml]] — cross-entropy es la pérdida de clasificación
- [[B20-modelos-generativos]] — VAEs usan KL, GANs usan JS divergence
- [[B26-transformer]] — temperatura de softmax controla la entropía de las predicciones

---

## 📝 Problemas propuestos

**P1.** ¿Cuál distribución de 3 clases maximiza la entropía? ¿Y la minimiza? Verifica con código.

**P2.** Demuestra que $D_{KL}(P\|Q) \geq 0$ usando la desigualdad de Jensen: $f(\mathbb{E}[X]) \leq \mathbb{E}[f(X)]$ para $f$ convexa, aplicada a $f(x) = -\log(x)$.

**P3.** Si un clasificador softmax predice $[0.7, 0.2, 0.1]$ y la clase real es 0, calcula la cross-entropy a mano. ¿Qué pasaría si predijera $[0.33, 0.33, 0.34]$?

**P4.** Implementa la entropía condicional $H(Y|X) = \sum_x P(x) H(Y|X=x)$ y verifica que $I(X;Y) = H(Y) - H(Y|X)$.

**P5.** Investiga por qué las GANs originales tienen problemas cuando las distribuciones $P$ y $Q$ no se solapan (cuando la JS divergence satura). ¿Cómo lo resuelve Wasserstein GAN?

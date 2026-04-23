---
tags: [ml, clustering, kmeans, dbscan, no-supervisado, agrupamiento]
area: machine-learning
modulo: "03 - Machine Learning"
created: 2026-04-22
repos: [algoritmos-distancias-ml]
---

# 🫧 Clustering — Aprendizaje No Supervisado

> ¿Y si no tienes etiquetas? ¿Cómo encuentra el modelo estructura en los datos sin que nadie le diga qué buscar? Eso es el Clustering.

---

## ¿Qué es el Clustering?

El **Clustering** (o agrupamiento) es una técnica de **aprendizaje no supervisado**: el modelo descubre grupos naturales en los datos **sin etiquetas previas**.

```
SUPERVISADO:   Datos + etiquetas → aprende a predecir etiquetas
NO SUPERVISADO: Datos solo → descubre estructura oculta
```

**Casos de uso en el mundo real:**
- Segmentar clientes por comportamiento de compra
- Detectar anomalías (fraude bancario)
- Agrupar documentos por temática
- Comprimir imágenes (color quantization)
- Descubrir tipos de usuarios en una app

---

## 1. K-Means — El Más Conocido

### La idea

Divide los datos en **K grupos** (clusters), donde cada punto pertenece al grupo cuyo **centroide** (centro del grupo) está más cerca.

### El algoritmo (Lloyd's Algorithm)

```
1. Inicializar K centroides aleatorios
2. REPETIR hasta convergencia:
   a. ASIGNAR: cada punto → al centroide más cercano
   b. ACTUALIZAR: mover cada centroide al promedio de sus puntos asignados
3. PARAR cuando los centroides no se mueven (o se mueven muy poco)
```

**Visualización del proceso:**

```
Iteración 0:           Iteración 1:           Iteración 2 (fin):
 ●  ●   ■  ■           ●  ●  |■  ■            [●  ●] |[■  ■]
    ●         ■         ★  ●  |    ■  ◆          ★    |    ◆
 ●    ★  ◆  ■  ■       ●   |  ■  ■            [●   ]|[  ■  ■]
   ●         ■                                  ★    |   ◆
(★◆ = centroides)   (centroides se mueven)  (convergencia)
```

### Función de costo (Inercia)

K-Means minimiza la **inercia total**: la suma de distancias al cuadrado de cada punto a su centroide:

$$\text{Inercia} = \sum_{k=1}^{K} \sum_{x \in C_k} \| x - \mu_k \|^2$$

Donde $\mu_k$ es el centroide del cluster $k$.

### Implementación

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import make_blobs

# Generar datos de ejemplo (3 grupos reales)
X, y_real = make_blobs(n_samples=300, centers=3, cluster_std=0.8, random_state=42)

# IMPORTANTE: normalizar antes de K-Means (usa distancias)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Entrenar K-Means
kmeans = KMeans(
    n_clusters=3,      # número de grupos (K) — debes especificarlo
    n_init=10,         # veces que reinicia con centroides diferentes
    max_iter=300,      # iteraciones máximas
    random_state=42
)

kmeans.fit(X_scaled)

# Resultados
labels = kmeans.labels_          # etiqueta de cluster para cada punto
centroides = kmeans.cluster_centers_  # posición de los centroides
inercia = kmeans.inertia_         # costo total (menor = más compacto)

print(f"Inercia: {inercia:.2f}")
print(f"Distribución de clusters: {np.bincount(labels)}")

# Visualizar
plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.scatter(X[:, 0], X[:, 1], c='gray', alpha=0.5)
plt.title("Datos originales (sin etiquetas)")

plt.subplot(1, 2, 2)
colores = ['#e74c3c', '#3498db', '#2ecc71']
for k in range(3):
    mask = labels == k
    plt.scatter(X[mask, 0], X[mask, 1], c=colores[k], alpha=0.6, label=f'Cluster {k}')
plt.scatter(
    scaler.inverse_transform(centroides)[:, 0],
    scaler.inverse_transform(centroides)[:, 1],
    c='black', marker='X', s=200, zorder=5, label='Centroides'
)
plt.legend()
plt.title("K-Means: 3 clusters descubiertos")

plt.tight_layout()
plt.show()
```

---

## 2. ¿Cómo elegir K? — El Método del Codo

El problema de K-Means: **tienes que especificar K antes de tiempo**. Si no sabes cuántos grupos hay, usa el método del codo.

```python
inercias = []
K_values = range(1, 11)

for k in K_values:
    km = KMeans(n_clusters=k, n_init=10, random_state=42)
    km.fit(X_scaled)
    inercias.append(km.inertia_)

plt.figure(figsize=(8, 5))
plt.plot(K_values, inercias, 'bo-', markersize=8)
plt.xlabel('Número de Clusters K')
plt.ylabel('Inercia (suma de distancias²)')
plt.title('Método del Codo — ¿Cuál es el K óptimo?')
plt.axvline(x=3, color='red', linestyle='--', label='K óptimo (codo)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()
```

> [!tip] Cómo leer el gráfico del codo
> El K óptimo es donde la curva hace un "codo" — la inercia sigue bajando pero cada vez menos. Añadir más clusters después del codo no aporta mucho valor.

### Silhouette Score — Métrica más objetiva

```python
from sklearn.metrics import silhouette_score

silhouette_scores = []
for k in range(2, 11):
    km = KMeans(n_clusters=k, n_init=10, random_state=42)
    labels = km.fit_predict(X_scaled)
    score = silhouette_score(X_scaled, labels)
    silhouette_scores.append(score)
    print(f"K={k}: silhouette={score:.4f}")

# Silhouette va de -1 a 1
# 1.0 = clusters perfectamente separados y compactos
# 0.0 = clusters solapados
# -1.0 = puntos asignados al cluster equivocado
```

---

## 3. Problemas de K-Means

K-Means asume que los clusters son **esféricos** y de **tamaño similar**. Falla con formas arbitrarias:

```python
from sklearn.datasets import make_moons, make_circles

# Datos en forma de lunas (K-Means falla)
X_lunas, _ = make_moons(n_samples=200, noise=0.05, random_state=42)

km = KMeans(n_clusters=2, random_state=42)
labels_km = km.fit_predict(X_lunas)

# Visualizar cómo K-Means parte mal las lunas
plt.scatter(X_lunas[:, 0], X_lunas[:, 1], c=labels_km, cmap='bwr')
plt.title("K-Means falla con formas no esféricas")
plt.show()
```

---

## 4. DBSCAN — Clustering por Densidad

DBSCAN (Density-Based Spatial Clustering of Applications with Noise) agrupa puntos que están **densamente conectados**, sin necesitar especificar K y manejando outliers.

### Conceptos clave

- **ε (epsilon)**: radio de vecindario — qué tan cerca deben estar los puntos
- **min_samples**: mínimo de puntos en el radio ε para ser un "core point"
- **Core point**: tiene ≥ min_samples vecinos dentro de ε
- **Border point**: dentro del ε de un core point, pero tiene menos vecinos
- **Noise / Outlier**: no pertenece a ningún cluster (etiqueta = -1)

```
         •  •
        • ● •        ← cluster denso (● = core point)
           •  •
    
    ×          ×     ← outliers (×, etiqueta -1)
    
     •  •
      ● •            ← segundo cluster
```

### Implementación

```python
from sklearn.cluster import DBSCAN
from sklearn.datasets import make_moons

X_lunas, _ = make_moons(n_samples=200, noise=0.05, random_state=42)

dbscan = DBSCAN(
    eps=0.2,          # radio del vecindario
    min_samples=5     # mínimo de puntos para ser core
)

labels_db = dbscan.fit_predict(X_lunas)

n_clusters = len(set(labels_db)) - (1 if -1 in labels_db else 0)
n_outliers = np.sum(labels_db == -1)

print(f"Clusters encontrados: {n_clusters}")
print(f"Outliers detectados:  {n_outliers}")

# Visualizar
colores = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12']
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.scatter(X_lunas[:, 0], X_lunas[:, 1], c=labels_km, cmap='bwr')
plt.title("K-Means — Falla")

plt.subplot(1, 2, 2)
for k in set(labels_db):
    mask = labels_db == k
    color = '#aaaaaa' if k == -1 else colores[k % len(colores)]
    label = 'Outliers' if k == -1 else f'Cluster {k}'
    plt.scatter(X_lunas[mask, 0], X_lunas[mask, 1], c=color, label=label, alpha=0.7)
plt.legend()
plt.title("DBSCAN — Funciona con formas arbitrarias")

plt.tight_layout()
plt.show()
```

---

## 5. Comparativa K-Means vs DBSCAN

| Característica | K-Means | DBSCAN |
|---------------|---------|--------|
| ¿Cuántos clusters? | Debes especificar K | Los descubre solo |
| Forma de clusters | Solo esférica | Cualquier forma |
| Outliers | No detecta (asigna al más cercano) | Detecta y etiqueta como -1 |
| Escalabilidad | ⚡ Muy rápido | 🔄 Lento con muchos datos |
| Hiperparámetros | K | ε, min_samples |
| Mejor para | Clusters compactos y separados | Datos con ruido y formas complejas |

---

## 6. Reducción de Dimensión para Visualizar Clusters

Cuando tienes muchas dimensiones (features), es imposible visualizar los clusters directamente. Usa PCA o t-SNE para reducir a 2D:

```python
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

# Con datos de alta dimensión (ej: vectores TF-IDF de documentos)
# X tiene shape (n_docs, n_features) → demasiado para visualizar

# PCA: rápido, lineal, bueno para entender la varianza
pca = PCA(n_components=2)
X_2d_pca = pca.fit_transform(X_scaled)

plt.scatter(X_2d_pca[:, 0], X_2d_pca[:, 1], c=labels, cmap='tab10', alpha=0.6)
plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% varianza)")
plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% varianza)")
plt.title("Clusters visualizados con PCA")
plt.colorbar(label='Cluster')
plt.show()

# t-SNE: lento, no lineal, mejor para visualización de clusters complejos
tsne = TSNE(n_components=2, random_state=42, perplexity=30)
X_2d_tsne = tsne.fit_transform(X_scaled)

plt.scatter(X_2d_tsne[:, 0], X_2d_tsne[:, 1], c=labels, cmap='tab10', alpha=0.6)
plt.title("Clusters visualizados con t-SNE")
plt.show()
```

---

## 🔗 Relacionado

- [[01-que-es-ia-ml-nlp]] — el aprendizaje no supervisado explicado en el mapa general
- [[02-matematicas-esenciales]] — distancias Euclidiana usadas en K-Means
- [[07-algoritmos-distancia]] — métricas de distancia que usa K-Means
- [[04-limpieza-de-datos]] — siempre normalizar antes de aplicar K-Means
- [[algoritmos-distancias-ml]] — repo con ejemplos de distancias

---

## 📌 Resumen rápido

- **Clustering** = agrupamiento sin etiquetas. El modelo descubre estructura por sí solo
- **K-Means**: rápido, requiere especificar K, solo funciona con clusters esféricos
  - Minimiza la **inercia**: $\sum \|x - \mu_k\|^2$
  - Usa **método del codo** o **silhouette score** para elegir K
- **DBSCAN**: descubre K solo, formas arbitrarias, detecta outliers. Requiere ε y min_samples
- **SIEMPRE normalizar** antes de K-Means (es sensible a escala)
- **PCA / t-SNE**: para visualizar clusters en alta dimensión → reducir a 2D

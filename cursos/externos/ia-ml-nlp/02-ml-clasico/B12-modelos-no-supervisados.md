---
tags: [clustering, no-supervisado, k-means, dbscan, hdbscan, pca, tsne, umap, gaussian-processes]
area: ml-clasico
tema: "Modelos de Aprendizaje No Supervisado"
subtemas: [k-means, dbscan, hdbscan, clustering-jerarquico, pca-aplicado, tsne, umap, gaussian-processes]
related: [[fundamentos-ml], [modelos-supervisados], [metricas], [preprocesamiento]]
created: 2026-05-27
---

# Modelos de Aprendizaje No Supervisado

> El aprendizaje no supervisado encuentra estructura en datos sin etiquetas. No hay una "respuesta correcta" — el algoritmo descubre agrupaciones, dimensiones latentes y relaciones ocultas por sí solo. Es el paradigma que más se acerca a cómo los seres humanos aprenden del mundo: observando patrones sin que nadie los etiquete explícitamente.

---

## 1. K-Means

### Intuición

K-Means divide los datos en $k$ grupos donde cada observación pertenece al cluster cuyo **centroide** (media) está más cercano. El algoritmo itera:

1. Inicializar $k$ centroides (K-Means++ mejora esta inicialización)
2. Asignar cada punto al centroide más cercano
3. Recalcular cada centroide como la media de sus puntos
4. Repetir hasta convergencia

Minimiza la **inercia** (suma de distancias cuadradas al centroide asignado):

$$J = \sum_{i=1}^n \min_k \|\mathbf{x}_i - \boldsymbol{\mu}_k\|^2$$

### Elegir k

**Método del codo**: graficar inercia vs. $k$. Buscar el punto donde la reducción se vuelve marginal.

**Coeficiente de Silhouette**: para cada punto, mide qué tan bien pertenece a su cluster vs. el vecino más cercano:

$$s(i) = \frac{b(i) - a(i)}{\max(a(i), b(i))} \in [-1, 1]$$

donde $a(i)$ = distancia media a su propio cluster, $b(i)$ = distancia media al cluster más cercano. Silhouette cercano a 1 = buena asignación; negativo = mal asignado.

### Limitaciones

- Asume clusters esféricos y de tamaño similar
- Muy sensible a outliers (el centroide se arrastra hacia valores extremos)
- Requiere especificar $k$ de antemano
- Puede converger a mínimos locales

**K-Medoids**: usa puntos reales del dataset como centros (medoids), no medias. Más robusto ante outliers.

```python
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import numpy as np

silhouettes = []
for k in range(2, 11):
    km = KMeans(n_clusters=k, init='k-means++', n_init=10, random_state=42)
    labels = km.fit_predict(X_scaled)
    silhouettes.append(silhouette_score(X_scaled, labels))

k_opt = range(2, 11)[np.argmax(silhouettes)]
km_final = KMeans(n_clusters=k_opt, init='k-means++', random_state=42)
labels = km_final.fit_predict(X_scaled)
print(f"k óptimo: {k_opt}, Silhouette: {max(silhouettes):.4f}")
```

---

## 2. DBSCAN y HDBSCAN

### Intuición — Densidad

DBSCAN no requiere especificar $k$ y detecta clusters de **forma arbitraria**. Define clusters como regiones de alta densidad separadas por zonas de baja densidad.

Cada punto es:
- **Core point**: tiene ≥ `min_samples` vecinos dentro de radio `eps`
- **Border point**: en el vecindario de un core point, pero sin suficientes vecinos propios
- **Noise** (outlier): etiqueta -1, no pertenece a ningún cluster

Parámetros clave:
- `eps`: radio de vecindario. Encontrar con la gráfica de la distancia al $k$-ésimo vecino — el "codo" sugiere un buen valor.
- `min_samples`: puntos mínimos para ser core point.

**HDBSCAN** varía `eps` implícitamente construyendo una jerarquía de clusters y seleccionando los más persistentes. Solo requiere `min_cluster_size` y es más robusto que DBSCAN.

```python
from sklearn.cluster import DBSCAN
import hdbscan

# DBSCAN
db = DBSCAN(eps=0.5, min_samples=5)
labels_db = db.fit_predict(X_scaled)
n_clusters = len(set(labels_db)) - (1 if -1 in labels_db else 0)
print(f"Clusters: {n_clusters}, Outliers: {(labels_db == -1).sum()}")

# HDBSCAN — más robusto
hdb = hdbscan.HDBSCAN(min_cluster_size=15)
labels_hdb = hdb.fit_predict(X_scaled)
```

---

## 3. Clustering Jerárquico

Construye un árbol (dendrograma) fusionando clusters de abajo hacia arriba (aglomerativo). No requiere especificar $k$ de antemano — se decide cortando el dendrograma a la altura deseada.

**Criterios de enlace** (cómo medir distancia entre clusters):
- **Ward**: minimiza la varianza total al fusionar. El más popular — produce clusters equilibrados.
- **Complete**: distancia entre los puntos más lejanos. Clusters compactos.
- **Single**: distancia entre los puntos más cercanos. Tiende a crear cadenas.

```python
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster
from sklearn.cluster import AgglomerativeClustering

# Dendrograma — el salto más largo sugiere dónde cortar
Z = linkage(X_scaled, method='ward')
dendrogram(Z, truncate_mode='lastp', p=20)

# Extraer k clusters del dendrograma
labels_hier = fcluster(Z, t=4, criterion='maxclust')

# Alternativa sklearn (más eficiente)
agg = AgglomerativeClustering(n_clusters=4, linkage='ward')
labels_agg = agg.fit_predict(X_scaled)
```

---

## 4. PCA Aplicado

*(Fundamentos matemáticos en [[B01-algebra-lineal]])*

PCA proyecta los datos sobre las $k$ **direcciones de máxima varianza** (componentes principales). Es lineal y determinista.

Usos prácticos:
- Reducir dimensionalidad antes de un modelo (menos features = menos overfitting)
- Visualizar datasets de alta dimensión en 2D-3D
- Eliminar multicolinealidad en regresión lineal

```python
from sklearn.decomposition import PCA
import numpy as np

# Determinar cuántas componentes necesitas
pca_full = PCA().fit(X_scaled)
varianza_acum = np.cumsum(pca_full.explained_variance_ratio_)
n_comp = np.argmax(varianza_acum >= 0.95) + 1
print(f"Componentes para 95% varianza: {n_comp}")

# Reducir
pca = PCA(n_components=n_comp)
X_reducido = pca.fit_transform(X_scaled)
print(f"{X_scaled.shape[1]} → {X_reducido.shape[1]} dimensiones")

# Para visualización 2D
X_2d = PCA(n_components=2).fit_transform(X_scaled)
```

---

## 5. t-SNE

t-SNE es una técnica de reducción **no lineal** diseñada para **visualización**. Preserva la estructura local — puntos similares quedan juntos en 2D.

Funciona en dos pasos:
1. Calcula probabilidades de similitud entre pares de puntos en el espacio original (distribución Gaussiana)
2. Las mapea a 2D usando una distribución $t$ de Student (colas pesadas evitan que puntos alejados "empujen" demasiado)

**Limitaciones críticas**:
- No preserva distancias globales entre clusters — la distancia entre clusters en el plot **no es interpretable**
- No determinista (seed importa)
- Lento: $O(n^2)$ — no escala bien más allá de ~100k puntos
- El hiperparámetro `perplexity` (típicamente 5-50) afecta mucho el resultado

```python
from sklearn.manifold import TSNE

tsne = TSNE(n_components=2, perplexity=30, n_iter=1000,
            random_state=42, learning_rate='auto', init='pca')
X_tsne = tsne.fit_transform(X_scaled)

import matplotlib.pyplot as plt
plt.scatter(X_tsne[:, 0], X_tsne[:, 1], c=y, cmap='tab10', s=5, alpha=0.7)
plt.title("t-SNE — solo interpretar proximidad local, no distancias globales")
```

---

## 6. UMAP

UMAP es una alternativa más rápida y matemáticamente fundamentada a t-SNE. Basado en geometría Riemanniana y topología algebraica.

**Ventajas sobre t-SNE**:
- Mucho más rápido: $O(n \log n)$
- Preserva mejor la estructura **global** (no solo local)
- Determinista con `random_state`
- Puede reducir a más de 2 dimensiones (útil como preprocesamiento)
- Tiene `transform()` — puede proyectar nuevos puntos sin reentrenar

```python
import umap

# Para visualización
reducer_2d = umap.UMAP(n_components=2, n_neighbors=15,
                        min_dist=0.1, random_state=42)
X_umap = reducer_2d.fit_transform(X_scaled)

# Para preprocesamiento (reducción que se usará en otro modelo)
reducer = umap.UMAP(n_components=20, random_state=42)
X_reducido = reducer.fit_transform(X_train)
X_test_red = reducer.transform(X_test)   # proyecta sin re-entrenar ✅
```

---

## 7. Gaussian Processes

Un **Proceso Gaussiano** (GP) es un modelo probabilístico que produce una **distribución** sobre predicciones, no solo un valor puntual. Cualquier conjunto finito de evaluaciones sigue una distribución Gaussiana multivariada.

$$f(\mathbf{x}) \sim \mathcal{GP}(m(\mathbf{x}),\; k(\mathbf{x}, \mathbf{x}'))$$

El **kernel** $k$ codifica suposiciones sobre la función (suavidad, periodicidad). Los más usados: RBF (suave), Matérn (menos suave), periódico.

**Cuándo usar GP**:
- Datasets pequeños donde necesitas incertidumbre en la predicción
- **Optimización Bayesiana** (búsqueda de hiperparámetros) — el GP modela el "paisaje" de rendimiento
- Series de tiempo con intervalos de confianza

**Limitación**: $O(n^3)$ en entrenamiento — no escala más allá de ~10,000 puntos.

```python
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel

kernel = ConstantKernel(1.0) * RBF(length_scale=1.0)
gp = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=9,
                               alpha=1e-6, random_state=42)
gp.fit(X_train, y_train)

# Predicción con incertidumbre
y_pred, y_std = gp.predict(X_test, return_std=True)
print("Predicción ± 2σ (95% CI):")
for i in range(3):
    print(f"  ŷ = {y_pred[i]:.3f} ± {2*y_std[i]:.3f}")
```

---

## Resumen

| Algoritmo | Forma clusters | Necesita k | Detecta outliers | Escala |
|:----------|:-------------:|:----------:|:----------------:|:-------|
| K-Means | Esférica | ✅ | ❌ | Grande |
| K-Medoids | Esférica | ✅ | ✅ | Mediana |
| DBSCAN | Arbitraria | ❌ | ✅ | Grande |
| HDBSCAN | Arbitraria | ❌ | ✅ | Grande |
| Jerárquico | Flexible | ❌ | ⚠️ | Pequeña |
| PCA | — | k comp. | ❌ | Muy grande |
| t-SNE | — (visual) | — | ⚠️ | Mediana |
| UMAP | — (vis/reduc) | — | ⚠️ | Grande |
| GP | — (regresión) | — | ✅ | Pequeña |

---

## Ejercicios

**C1.** K-Means siempre reduce la inercia al aumentar $k$. ¿Por qué esto hace que la inercia sola no sea suficiente para elegir $k$? ¿Qué añade el coeficiente de Silhouette?

**C2.** DBSCAN etiqueta puntos como ruido (-1). ¿En qué tipos de problemas ese "ruido" es la información más valiosa?

**C3.** t-SNE no tiene `transform()` — no puede proyectar nuevos puntos. ¿Por qué esto es un problema en producción? ¿Cómo lo resuelve UMAP?

**P1.** Con `make_moons` de sklearn: compara K-Means, DBSCAN y clustering jerárquico. ¿Cuál captura las dos lunas? ¿Por qué K-Means falla con formas no esféricas?

**P2.** Con dígitos MNIST: aplica PCA a 50 componentes, luego t-SNE y UMAP a 2D. Visualiza coloreando por dígito. ¿Qué dígitos son más confusos entre sí?

---

## Ver también

- [[fundamentos-ml]] — maldición de la dimensionalidad y su relación con reducción
- [[B01-algebra-lineal]] — SVD y eigenvalores que fundamentan PCA
- [[metricas]] — cómo evaluar calidad de clustering sin etiquetas
- [[modelos-supervisados]] — cuando sí se tienen etiquetas disponibles

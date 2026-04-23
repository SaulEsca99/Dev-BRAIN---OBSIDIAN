---
tags: [ml, knn, distancias, clasificacion, python, proyecto-github]
lenguajes: [python]
github: "https://github.com/SaulEsca99/Algoritmos-basados-en-distancias-en-Python-ML"
estado: completado
tipo: proyecto-academico
---

# Algoritmos Basados en Distancias en Python — ML 📏

> Implementación y comparativa de algoritmos de Machine Learning que usan **métricas de distancia** como base de decisión.

---

## 🎯 Algoritmos implementados

### KNN — K-Nearest Neighbors

```python
from sklearn.neighbors import KNeighborsClassifier

knn = KNeighborsClassifier(n_neighbors=5, metric='euclidean')
knn.fit(X_train, y_train)
y_pred = knn.predict(X_test)
```

**Idea**: un punto pertenece a la clase de sus K vecinos más cercanos.
**Sin entrenamiento real** — lazy learner (todo el trabajo en predicción).

---

## 📐 Métricas de distancia comparadas

| Métrica | Fórmula | Cuándo usarla |
|---|---|---|
| Euclidiana | $\sqrt{\sum (x_i - y_i)^2}$ | Datos continuos, misma escala |
| Manhattan | $\sum \|x_i - y_i\|$ | Datos con ruido, alta dimensión |
| Coseno | $1 - \frac{x \cdot y}{\|x\| \|y\|}$ | Texto, vectores TF-IDF |
| Minkowski | Generalización de Euclidiana y Manhattan | Paramétrica |

---

## 📊 Flujo de trabajo

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report

# 1. Cargar datos
df = pd.read_csv('dataset.csv')
X, y = df.drop('target', axis=1), df['target']

# 2. Normalizar (IMPORTANTE para distancias)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 3. Split
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2)

# 4. Entrenar y evaluar
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)
print(classification_report(y_test, knn.predict(X_test)))
```

> [!warning] Normalización obligatoria
> Las métricas de distancia son sensibles a la escala. SIEMPRE normaliza antes de aplicar KNN.

---

## 🔗 Relacionado

- [[aprendizaje-de-maquina]] — Sem. 5
- [[algebra-lineal]] — distancias en espacios vectoriales (Sem. 2)
- [[carga-datos-python-ml]] — preprocesamiento de datos
- [[python]] — librería scikit-learn

## 📍 Repositorio
[github.com/SaulEsca99/Algoritmos-basados-en-distancias-en-Python-ML](https://github.com/SaulEsca99/Algoritmos-basados-en-distancias-en-Python-ML)

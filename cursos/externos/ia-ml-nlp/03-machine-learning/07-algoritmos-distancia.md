---
tags: [knn, distancias, algoritmo, ml, clasificacion, normalización]
area: machine-learning
modulo: "03 - Machine Learning"
created: 2026-04-22
repos: [algoritmos-distancias-ml]
---

# 📏 Algoritmos Basados en Distancia — KNN en Profundidad

> La idea más intuitiva del ML: si quieres saber de qué tipo es algo, mira con qué se parece más. Los K vecinos más cercanos deciden.

---

## La Intuición detrás de KNN

Imagina que tienes un mapa con puntos de dos colores (clases). Llega un punto nuevo del que no sabes el color. KNN dice: "mira los **K puntos más cercanos** de los que ya conoces. Vota por mayoría."

```
● = Clase A (azul)
■ = Clase B (rojo)
? = Nuevo punto a clasificar

    ●  ●
  ●   ?  ■
    ●    ■  ■

K=3 → vecinos más cercanos: ●, ●, ■ → voto: 2A, 1B → Clase A
K=5 → vecinos más cercanos: ●, ●, ■, ■, ■ → voto: 2A, 3B → Clase B
```

> [!important] No hay entrenamiento real
> KNN es un **lazy learner** (aprendiz perezoso). No aprende ningún modelo. Guarda todo el dataset y hace los cálculos en el momento de predecir. Esto lo hace lento en predicción pero "instantáneo" en entrenamiento.

---

## Algoritmo KNN — Paso a Paso

1. Guarda todos los puntos de entrenamiento `(X_train, y_train)`
2. Para predecir un punto nuevo `x`:
   a. Calcular la distancia de `x` a **todos** los puntos de entrenamiento
   b. Ordenar por distancia (menor a mayor)
   c. Tomar los **K puntos más cercanos**
   d. **Clasificación**: votar por mayoría → clase más frecuente
   e. **Regresión**: promediar los K valores

```python
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import numpy as np

# Preparar datos
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# IMPORTANTE: normalizar SIEMPRE antes de KNN
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# Clasificador KNN
knn = KNeighborsClassifier(
    n_neighbors=5,        # K = 5 vecinos
    metric='euclidean',   # tipo de distancia
    weights='uniform'     # todos los vecinos valen igual
)

knn.fit(X_train_scaled, y_train)
y_pred = knn.predict(X_test_scaled)

print(classification_report(y_test, y_pred))
```

---

## Las Métricas de Distancia — El Corazón del Algoritmo

### 1. Distancia Euclidiana (la "normal")

$$d_{euclid}(a, b) = \sqrt{\sum_{i=1}^{n} (a_i - b_i)^2}$$

- La distancia "en línea recta" en el espacio n-dimensional
- Lo que el ojo humano percibe como distancia en 2D o 3D
- **Sensible a outliers** (un valor extremo en una dimensión domina)

```python
a = np.array([1, 2, 3])
b = np.array([4, 6, 3])

d_eucl = np.sqrt(np.sum((a - b)**2))  # √(9 + 16 + 0) = √25 = 5
# o:
d_eucl = np.linalg.norm(a - b)
```

### 2. Distancia Manhattan (Taxicab)

$$d_{manh}(a, b) = \sum_{i=1}^{n} |a_i - b_i|$$

- Camino en una cuadrícula de ciudad (no en línea recta)
- **Más robusta** ante outliers que la Euclidiana
- Mejor en espacios de alta dimensionalidad

```python
d_manh = np.sum(np.abs(a - b))  # |1-4| + |2-6| + |3-3| = 3 + 4 + 0 = 7
```

### 3. Distancia Minkowski (generalización)

$$d_{mink}(a, b) = \left(\sum_{i=1}^{n} |a_i - b_i|^p\right)^{1/p}$$

- **p=1** → Manhattan
- **p=2** → Euclidiana
- **p=∞** → Chebyshev (máximo de differencias)

```python
from scipy.spatial import distance

d_mink = distance.minkowski(a, b, p=2)  # p=2 → Euclidiana
```

### 4. Distancia Coseno (para texto)

$$d_{cos}(a, b) = 1 - \frac{a \cdot b}{\|a\| \cdot \|b\|}$$

- No mide distancia sino **ángulo** entre vectores
- **Ignora la magnitud**: dos documentos son similares si hablan de los mismos temas aunque uno sea más largo
- Ideal para vectores TF-IDF, Word2Vec

```python
from numpy.linalg import norm

def cosine_distance(a, b):
    return 1 - (np.dot(a, b) / (norm(a) * norm(b)))

# Similitud = 1 - distancia
similitud = np.dot(a, b) / (norm(a) * norm(b))
```

### Tabla comparativa

| Métrica | Fórmula clave | Sensible a magnitud | Mejor para |
|---------|--------------|---------------------|-----------|
| Euclidiana | $\sqrt{\sum(a-b)^2}$ | Sí | Datos continuos, misma escala |
| Manhattan | $\sum\|a-b\|$ | Sí (menos) | Alta dimensión, datos discretos |
| Coseno | $1 - \frac{a \cdot b}{\|a\|\|b\|}$ | **No** | Texto, vectores dispersos |
| Minkowski | Generalización | Depende de p | Paramétrica |

---

## ¿Cómo elegir el valor de K?

K es el hiperparámetro más importante de KNN.

```python
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score

# Probar K del 1 al 30 y ver qué accuracy da
k_values = range(1, 31)
scores_train = []
scores_test = []

for k in k_values:
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train_scaled, y_train)
    scores_train.append(knn.score(X_train_scaled, y_train))
    scores_test.append(knn.score(X_test_scaled, y_test))

plt.figure(figsize=(10, 5))
plt.plot(k_values, scores_train, label='Train', color='steelblue')
plt.plot(k_values, scores_test, label='Test', color='coral')
plt.xlabel('K (número de vecinos)')
plt.ylabel('Accuracy')
plt.title('Accuracy vs K en KNN')
plt.legend()
plt.show()
```

> [!tip] Reglas prácticas para K
> - **K pequeño (K=1)**: muy sensible al ruido → overfitting
> - **K grande**: suaviza la frontera de decisión → puede underfitting
> - **Regla rápida**: empieza con $K = \sqrt{n}$ donde n = número de muestras
> - **Siempre usa K impar** con 2 clases para evitar empates

---

## Por qué normalizar es OBLIGATORIO

Sin normalización, features con magnitudes grandes dominarán la distancia:

```
Feature 1: salario → [20000, 80000, 150000]  ← rango de 130,000
Feature 2: edad    → [18, 35, 65]             ← rango de 47

Distancia(A, B) = √((80000-20000)² + (35-18)²)
               = √(3,600,000,000 + 289)
               ≈ 60,000  ← el salario domina completamente
```

```python
# Con StandardScaler, ambas quedan con media=0, std=1
# Ahora contribuyen igual a la distancia
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```

---

## Implementación manual de KNN (para entender)

```python
def knn_predict_manual(X_train, y_train, x_nuevo, k=5):
    """KNN desde cero sin sklearn"""
    # 1. Calcular distancia a todos los puntos de training
    distancias = [
        (np.linalg.norm(x_nuevo - x_train), y)
        for x_train, y in zip(X_train, y_train)
    ]
    
    # 2. Ordenar por distancia (menor primero)
    distancias.sort(key=lambda t: t[0])
    
    # 3. Tomar los K más cercanos
    k_vecinos = distancias[:k]
    
    # 4. Votar por mayoría (clasificación)
    from collections import Counter
    votos = Counter(y for _, y in k_vecinos)
    return votos.most_common(1)[0][0]

# Probar
pred = knn_predict_manual(X_train_scaled, y_train, X_test_scaled[0], k=5)
print(f"Predicción manual: {pred}")
print(f"Predicción sklearn: {knn.predict([X_test_scaled[0]])[0]}")
```

---

## 🔗 Relacionado

- [[algoritmos-distancias-ml]] — tu repo con implementación de KNN y métricas
- [[02-matematicas-esenciales]] — las fórmulas de distancia explicadas desde álgebra
- [[06-flujo-de-trabajo-ml]] — pipeline completo donde KNN encaja
- [[09-evaluacion-modelos]] — cómo medir qué tan bueno quedó el KNN

---

## 📌 Resumen rápido

- **KNN**: clasificar por los K vecinos más cercanos (votación por mayoría)
- **Lazy learner**: no entrena modelo, hace cálculos en predicción
- **Distancias**: Euclidiana (general), Manhattan (robusto), Coseno (texto)
- **K**: empieza con √n. K pequeño = overfit. K grande = underfit
- **Normalizar SIEMPRE** antes de KNN — sin esto el resultado es incorrecto
- **Única desventaja**: lento en predicción cuando hay muchos datos (O(n))

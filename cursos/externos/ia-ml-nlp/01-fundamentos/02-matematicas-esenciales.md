---
tags: [matematicas, algebra-lineal, probabilidad, estadistica, ml, ia, fundamentos]
area: inteligencia-artificial
modulo: "01 - Fundamentos"
created: 2026-04-22
repos: [algoritmos-distancias-ml]
---

# 📐 Matemáticas Esenciales para IA y ML

> No necesitas ser matemático. Pero sí necesitas entender qué representan los números. Esta guía es práctica: cada concepto viene con su versión en Python.

---

## 1. Álgebra Lineal — El lenguaje de los datos

### Escalares, Vectores y Matrices

```
Escalar:  5             → un solo número
Vector:   [3, 7, 2]     → lista de números (una dimensión)
Matriz:   [[1, 2, 3],   → tabla de números (dos dimensiones)
           [4, 5, 6]]
Tensor:   [[[...]]]     → estructura n-dimensional (imágenes, video)
```

**En ML**: cada muestra de datos ES un vector. Un dataset completo ES una matriz.

```python
import numpy as np

# Un paciente con 3 características: [edad, peso, altura]
paciente = np.array([25, 70, 1.75])

# 4 pacientes (matriz 4x3)
dataset = np.array([
    [25, 70, 1.75],
    [40, 85, 1.80],
    [30, 60, 1.65],
    [55, 90, 1.78]
])

print(dataset.shape)  # → (4, 3) = 4 filas (muestras), 3 columnas (features)
```

---

### Producto Punto (Dot Product)

**Definición**: multiplicar vectores elemento a elemento y sumar.

$$\vec{a} \cdot \vec{b} = \sum_{i=1}^{n} a_i \cdot b_i = a_1 b_1 + a_2 b_2 + ... + a_n b_n$$

```python
a = np.array([1, 2, 3])
b = np.array([4, 5, 6])

dot = np.dot(a, b)  # = 1*4 + 2*5 + 3*6 = 4 + 10 + 18 = 32
```

> [!important] Dónde aparece en ML
> El producto punto está en **todas partes**: en las neuronas artificiales, en el cómputo de similitud coseno, en la regresión lineal. Es la operación fundamental de la IA.

---

### Norma de un Vector (Magnitud)

**Definición**: el "largo" o "módulo" de un vector.

$$\|\vec{v}\| = \sqrt{v_1^2 + v_2^2 + ... + v_n^2} = \sqrt{\sum_{i=1}^{n} v_i^2}$$

```python
v = np.array([3, 4])
norma = np.linalg.norm(v)  # √(9 + 16) = √25 = 5
```

---

### Distancias — ¿Qué tan lejos están dos puntos?

| Distancia | Fórmula | Python |
|-----------|---------|--------|
| **Euclidiana** | $d = \sqrt{\sum (a_i - b_i)^2}$ | `np.linalg.norm(a - b)` |
| **Manhattan** | $d = \sum \|a_i - b_i\|$ | `np.sum(np.abs(a - b))` |
| **Coseno** (similitud) | $s = \frac{a \cdot b}{\|a\| \cdot \|b\|}$ | `from sklearn.metrics.pairwise import cosine_similarity` |

```python
a = np.array([1, 2, 3])
b = np.array([4, 5, 6])

# Euclidiana
euclidiana = np.linalg.norm(a - b)  # √(9+9+9) ≈ 5.19

# Manhattan
manhattan = np.sum(np.abs(a - b))   # 3+3+3 = 9

# Coseno
from numpy.linalg import norm
coseno = np.dot(a, b) / (norm(a) * norm(b))  # ≈ 0.974
```

> [!tip] ¿Cuándo usar cada distancia?
> - **Euclidiana**: datos en el mismo espacio físico (coordenadas, imágenes)
> - **Manhattan**: datos con outliers, muchas dimensiones
> - **Coseno**: texto y documentos (ignora la magnitud, solo la dirección importa)

Relacionado con: [[07-algoritmos-distancia]]

---

## 2. Estadística Descriptiva — Entender los datos

### Medidas de Tendencia Central

$$\mu = \frac{1}{n}\sum_{i=1}^{n} x_i \quad \text{(media)}$$

```python
import pandas as pd
import numpy as np

datos = pd.Series([10, 20, 30, 40, 50, 1000])  # outlier: 1000

print(datos.mean())    # media → 191.67 (muy afectada por 1000)
print(datos.median())  # mediana → 35.0 (resistente a outliers)
print(datos.mode())    # moda → el valor más frecuente
```

### Medidas de Dispersión

$$\sigma^2 = \frac{1}{n}\sum_{i=1}^{n}(x_i - \mu)^2 \quad \text{(varianza)}$$

$$\sigma = \sqrt{\sigma^2} \quad \text{(desviación estándar)}$$

```python
print(datos.std())   # desviación estándar
print(datos.var())   # varianza
print(datos.describe())  # resumen completo: media, std, min, max, quartiles
```

### Distribución Normal (Gaussiana)

La forma de campana que aparece en datos naturales. Propiedades:
- 68% de los datos está dentro de 1 desviación estándar (μ ± σ)
- 95% dentro de 2σ
- 99.7% dentro de 3σ

```python
import matplotlib.pyplot as plt
import scipy.stats as stats

# Generar datos normales
datos_normales = np.random.normal(loc=0, scale=1, size=1000)

plt.hist(datos_normales, bins=50, density=True)
plt.title("Distribución Normal")
plt.show()
```

---

## 3. Probabilidad — La incertidumbre como herramienta

### Probabilidad Básica

$$P(A) = \frac{\text{casos favorables}}{\text{casos totales}} \quad 0 \leq P(A) \leq 1$$

### Probabilidad Condicional

$$P(A|B) = \frac{P(A \cap B)}{P(B)}$$

"La probabilidad de A dado que B ocurrió"

### Teorema de Bayes — El fundamento del ML probabilístico

$$P(A|B) = \frac{P(B|A) \cdot P(A)}{P(B)}$$

**En NLP (clasificador Naive Bayes):**

$$P(\text{spam}|\text{"oferta"}) = \frac{P(\text{"oferta"}|\text{spam}) \cdot P(\text{spam})}{P(\text{"oferta"})}$$

```python
# Naive Bayes en sklearn maneja todo esto internamente
from sklearn.naive_bayes import MultinomialNB

clf = MultinomialNB()
clf.fit(X_train, y_train)
# El modelo calcula P(clase|features) usando Bayes internamente
```

---

## 4. Cálculo — Cómo aprende una red neuronal

### Derivada — La tasa de cambio

$$f'(x) = \lim_{h \to 0} \frac{f(x+h) - f(x)}{h}$$

**En ML**: usamos la derivada para saber "si aumento este peso ¿el error sube o baja?".

### Gradiente Descendente

El algoritmo más importante de ML. Actualiza los parámetros para minimizar el error:

$$w_{nuevo} = w_{viejo} - \alpha \cdot \frac{\partial L}{\partial w}$$

Donde:
- $w$ = peso (parámetro del modelo)
- $\alpha$ = tasa de aprendizaje (learning rate)
- $\frac{\partial L}{\partial w}$ = gradiente (pendiente del error)

```python
# Gradiente descendente manual (simplificado)
w = 0.5   # peso inicial
alpha = 0.01  # learning rate

for epoch in range(100):
    prediccion = w * X
    error = prediccion - y
    gradiente = 2 * X.T @ error / len(y)
    w = w - alpha * gradiente  # actualizar peso
```

> [!warning] ¿Por qué importa el learning rate?
> - Muy pequeño (0.0001): aprende lento, puede tardar siglos
> - Muy grande (10): salta sobre el mínimo, nunca converge
> - Típico: 0.001 a 0.01 para redes neuronales profundas

---

## 5. Normalización — Poner los datos en la misma escala

### ¿Por qué normalizar?

Sin normalización, una feature con valores [0, 1000] domina sobre una con valores [0, 1], aunque ambas sean igual de importantes.

### Min-Max Scaling (Normalización)

$$x_{norm} = \frac{x - x_{min}}{x_{max} - x_{min}} \quad \rightarrow \quad [0, 1]$$

```python
from sklearn.preprocessing import MinMaxScaler

scaler = MinMaxScaler()
X_normalizado = scaler.fit_transform(X)  # todos los valores quedan en [0, 1]
```

### Standardización (Z-score)

$$z = \frac{x - \mu}{\sigma} \quad \rightarrow \quad \text{media=0, std=1}$$

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_estandarizado = scaler.fit_transform(X)  # media 0, desviación estándar 1
```

> [!important] ¿Cuál usar?
> - **MinMax**: cuando sabes que los datos están acotados y no hay muchos outliers
> - **StandardScaler**: en general es más robusto, especialmente con outliers

---

## 🔗 Relacionado

- [[07-algoritmos-distancia]] — aplica todas las distancias de este apunte
- [[algoritmos-distancias-ml]] — repo con implementación de KNN y métricas
- [[06-flujo-de-trabajo-ml]] — la normalización es paso obligatorio del pipeline

---

## 📌 Resumen rápido

- **Vector** = una muestra. **Matriz** = el dataset completo
- **Producto punto** → mide similitud, base de las neuronas artificiales
- **Distancia Euclidiana** → raíz de suma de cuadrados (la "normal")
- **Media vs Mediana** → usa mediana cuando hay outliers (valores extremos)
- **Bayes** → `P(clase|datos)` = probabilidad bayesiana, base de Naive Bayes
- **Gradiente descendente** → cómo aprenden los pesos en una red neuronal
- **Normalización** → SIEMPRE antes de KNN, SVM o redes neuronales

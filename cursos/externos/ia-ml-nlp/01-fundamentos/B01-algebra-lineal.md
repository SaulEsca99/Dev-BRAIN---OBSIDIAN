---
tags: [algebra-lineal, vectores, matrices, operaciones, normas, eigenvalores, SVD, PCA, producto-punto, determinante, espacio-vectorial]
area: fundamentos-matematicos
tema: "Álgebra Lineal para Machine Learning"
subtemas: [escalares, vectores, matrices, tensores, operaciones-matriciales, normas, espacios-vectoriales, eigenvalores, SVD, PCA]
related: [[calculo-optimizacion], [probabilidad], [redes-neuronales]]
created: 2026-05-03
---

# Álgebra Lineal para Machine Learning

> El álgebra lineal es el lenguaje matemático en el que está escrito el Machine Learning. Los datos son vectores, los datasets son matrices, las transformaciones que aprenden los modelos son operaciones lineales. Sin este lenguaje, leer cualquier paper o entender qué hace una red neuronal es imposible.

---

## ¿Por qué es fundamental?

Antes del Machine Learning moderno, los datos se procesaban con fórmulas ad hoc, caso por caso. El álgebra lineal nos da un **sistema unificado** para:

- Representar datos de cualquier tipo (imágenes, texto, audio) como estructuras numéricas
- Aplicar operaciones sobre millones de datos de forma simultánea y eficiente
- Describir matemáticamente lo que hace cada capa de una red neuronal
- Comprender técnicas de reducción de dimensionalidad (PCA, SVD) que simplifican datos complejos

---

## Conceptos y Terminología Base

Antes de entrar en detalles, es importante tener claros los objetos con los que trabajamos:

**Escalar**: un único número real. En ML, aparece como hiperparámetro (tasa de aprendizaje $\alpha = 0.001$), como resultado de una función de pérdida, o como un valor de predicción.

**Vector**: una lista ordenada de números. Matemáticamente, un punto o una dirección en un espacio de $n$ dimensiones. En ML, un vector representa una muestra de datos — por ejemplo, los valores de temperatura, presión y humedad medidos en un instante forman un vector de 3 elementos.

**Matriz**: una tabla rectangular de números organizada en filas y columnas. En ML, un dataset completo es una matriz donde cada fila es una muestra y cada columna es una característica (feature).

**Tensor**: generalización: un escalar es un tensor de 0 dimensiones, un vector es de 1, una matriz de 2. Una imagen en color es un tensor de 3 dimensiones (alto × ancho × canales). Un lote de imágenes es un tensor de 4 dimensiones.

---

## 1. Escalares, Vectores y Matrices

### Escalares

Un escalar es simplemente un número: $a \in \mathbb{R}$. No tiene dirección ni estructura interna.

Ejemplos en ML: la función de pérdida de un modelo $\mathcal{L} = 0.347$, la tasa de aprendizaje $\alpha = 0.001$, la precisión de un clasificador $\text{acc} = 0.94$.

### Vectores

Un vector $\mathbf{v} \in \mathbb{R}^n$ es una lista ordenada de $n$ números reales:

$$\mathbf{v} = \begin{bmatrix} v_1 \\ v_2 \\ \vdots \\ v_n \end{bmatrix}$$

El índice $n$ se llama **dimensión** del vector. Geométricamente, un vector representa tanto un punto en el espacio $n$-dimensional como una dirección con magnitud (una flecha partiendo del origen).

**Dos interpretaciones importantes**:

- Como *punto*: $\mathbf{v} = [3, 4]^T$ es el punto en el plano con coordenadas $x=3$, $y=4$.
- Como *dirección*: $\mathbf{v} = [3, 4]^T$ es la flecha que va del origen al punto $(3, 4)$, con longitud $\sqrt{3^2 + 4^2} = 5$.

En Machine Learning casi siempre usamos la interpretación como punto, donde cada dimensión es una característica medida.

**Ejemplo concreto**: supongamos que registramos las características de un paciente hospitalario:

| Característica | Valor |
|:--------------|------:|
| Edad (años) | 45 |
| Presión sistólica (mmHg) | 130 |
| Glucosa (mg/dL) | 95 |
| Temperatura (°C) | 37.2 |

Este paciente es el vector $\mathbf{x} = [45, 130, 95, 37.2]^T \in \mathbb{R}^4$. Un modelo de ML recibe este vector y predice, por ejemplo, si hay riesgo de complicación.

### Matrices

Una matriz $A \in \mathbb{R}^{m \times n}$ tiene $m$ filas y $n$ columnas:

$$A = \begin{bmatrix} a_{11} & a_{12} & \cdots & a_{1n} \\ a_{21} & a_{22} & \cdots & a_{2n} \\ \vdots  & \vdots  & \ddots & \vdots  \\ a_{m1} & a_{m2} & \cdots & a_{mn} \end{bmatrix}$$

El elemento $a_{ij}$ está en la fila $i$ y columna $j$. La notación $\mathbb{R}^{m \times n}$ nos dice que hay $m \times n$ números reales organizados en esa forma rectangular.

**En ML**, la convención más común es:
- $m$ = número de muestras (ejemplos)
- $n$ = número de características (features)

Así, si tenemos 1000 pacientes cada uno con 4 características, el dataset es una matriz $X \in \mathbb{R}^{1000 \times 4}$.

```python
import numpy as np

# Un paciente: vector de 4 características
paciente = np.array([45, 130, 95, 37.2])
print(f"Shape del vector: {paciente.shape}")  # (4,) — 4 elementos

# Dataset: 4 pacientes, 4 características cada uno
# Cada fila = un paciente, cada columna = una característica
X = np.array([
    [45,  130, 95,  37.2],   # paciente 1
    [62,  145, 110, 36.8],   # paciente 2
    [28,  115, 88,  37.5],   # paciente 3
    [75,  160, 140, 38.1],   # paciente 4
])
print(f"Shape del dataset: {X.shape}")  # (4, 4) — 4 pacientes, 4 features

# Acceder a elementos específicos
print(f"Paciente 2: {X[1]}")          # fila 1 (índice 0-based)
print(f"Glucosa de todos: {X[:, 2]}") # columna 2 = glucosa
```

### Tensores

Un tensor generaliza matrices a cualquier número de dimensiones. La idea clave es que se puede pensar en ellos como "cajas" anidadas:

- 0D (escalar): `5.3`
- 1D (vector): `[1, 2, 3]`
- 2D (matriz): `[[1, 2], [3, 4]]`
- 3D: una "pila" de matrices — por ejemplo, una imagen en color es una pila de 3 matrices (canales R, G, B), cada una de tamaño alto × ancho
- 4D: un lote de imágenes — dimensiones (lote, canales, alto, ancho)

```python
# Imagen en escala de grises: alto × ancho
imagen_gris = np.zeros((28, 28))            # imagen MNIST
print(f"Imagen gris: {imagen_gris.shape}")  # (28, 28)

# Imagen a color: alto × ancho × canales (RGB)
imagen_color = np.zeros((224, 224, 3))
print(f"Imagen color: {imagen_color.shape}")  # (224, 224, 3)

# Lote de imágenes para entrenamiento: lote × canales × alto × ancho
lote_imagenes = np.zeros((32, 3, 224, 224))
print(f"Lote: {lote_imagenes.shape}")  # (32, 3, 224, 224)
```

> [!tip] Por qué importa conocer el shape
> En Deep Learning, el 80% de los errores en una red neuronal son errores de dimensiones — intentar multiplicar tensores que no son compatibles. Saber leer y manipular shapes es una habilidad crítica.

---

## 2. Operaciones Básicas

### Suma y resta de vectores/matrices

La suma requiere que los objetos tengan **exactamente el mismo shape**. Se calcula elemento a elemento:

$$\mathbf{a} + \mathbf{b} = \begin{bmatrix} a_1 + b_1 \\ a_2 + b_2 \\ \vdots \\ a_n + b_n \end{bmatrix}$$

**Interpretación geométrica**: sumar dos vectores es seguir el primero y luego el segundo — la suma da el resultado combinado (paralelogramo de fuerzas en física).

### Producto por escalar

Multiplicar un vector o matriz por un escalar escala todos sus elementos:

$$c \cdot \mathbf{v} = \begin{bmatrix} c \cdot v_1 \\ c \cdot v_2 \\ \vdots \end{bmatrix}$$

Geométricamente: estira o comprime el vector sin cambiar su dirección (si $c > 0$) o lo invierte (si $c < 0$).

### Broadcasting — operaciones entre distintos shapes

NumPy tiene una regla llamada *broadcasting* que permite operar objetos de shapes distintos bajo ciertas condiciones. Es extremadamente útil en ML:

```python
# Normalización de un dataset: restar la media de cada columna
X = np.array([[1., 2., 3.],
              [4., 5., 6.],
              [7., 8., 9.]])

media_por_columna = X.mean(axis=0)   # [4., 5., 6.] — vector de shape (3,)
print(f"Media por columna: {media_por_columna}")

# Broadcasting: X (3×3) - media (3,) → NumPy "estira" la media a (3×3) automáticamente
X_centrado = X - media_por_columna
print(f"Dataset centrado:\n{X_centrado}")
# Cada columna ahora tiene media 0
```

---

## 3. Producto Punto y Multiplicación Matricial

### Producto punto (dot product)

El **producto punto** entre dos vectores $\mathbf{a}, \mathbf{b} \in \mathbb{R}^n$ es:

$$\mathbf{a} \cdot \mathbf{b} = \sum_{i=1}^{n} a_i b_i = a_1 b_1 + a_2 b_2 + \cdots + a_n b_n$$

Este número escalar tiene una interpretación geométrica fundamental:

$$\mathbf{a} \cdot \mathbf{b} = \|\mathbf{a}\| \cdot \|\mathbf{b}\| \cdot \cos\theta$$

donde $\theta$ es el ángulo entre los dos vectores. Esto significa:

- Si $\mathbf{a} \cdot \mathbf{b} > 0$: los vectores apuntan en direcciones similares (ángulo agudo)
- Si $\mathbf{a} \cdot \mathbf{b} = 0$: los vectores son **perpendiculares** (ortogonales), no tienen componente en común
- Si $\mathbf{a} \cdot \mathbf{b} < 0$: los vectores apuntan en direcciones opuestas (ángulo obtuso)

**Por qué es la operación más importante en ML**: una neurona artificial calcula un producto punto entre sus pesos y la entrada, más un sesgo: $z = \mathbf{w} \cdot \mathbf{x} + b$. Toda la capacidad de representación de las redes neuronales surge de encadenar esta operación con funciones de activación no lineales.

Otras aplicaciones:
- **Similitud coseno**: mide qué tan parecidos son dos vectores (usado en búsqueda semántica)
- **Proyecciones**: proyectar un vector sobre otro
- **Regresión lineal**: la predicción $\hat{y} = \boldsymbol{\theta}^T \mathbf{x}$ es un producto punto

```python
a = np.array([1., 2., 3.])
b = np.array([4., 5., 6.])

# Tres formas equivalentes de calcular el producto punto
dot_manual = sum(ai * bi for ai, bi in zip(a, b))  # 4 + 10 + 18 = 32
dot_numpy   = np.dot(a, b)
dot_at      = a @ b   # operador @ en Python 3.5+

print(f"Producto punto: {dot_numpy}")  # 32.0

# Verificar la interpretación angular
cos_theta = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
angulo_grados = np.degrees(np.arccos(cos_theta))
print(f"Similitud (cos θ): {cos_theta:.4f}")
print(f"Ángulo entre a y b: {angulo_grados:.2f}°")
```

### Multiplicación matricial

La multiplicación de matrices $C = AB$ donde $A \in \mathbb{R}^{m \times k}$ y $B \in \mathbb{R}^{k \times n}$ produce $C \in \mathbb{R}^{m \times n}$.

La regla: el número de **columnas de A** debe ser igual al número de **filas de B**. El elemento $c_{ij}$ es el producto punto de la fila $i$ de $A$ con la columna $j$ de $B$:

$$c_{ij} = \sum_{l=1}^k a_{il} b_{lj}$$

> [!important] La regla de las dimensiones
> $(m \times k) \cdot (k \times n) = (m \times n)$
>
> Las dimensiones "internas" ($k$) deben coincidir y desaparecen. Las "externas" ($m$ y $n$) dan el shape del resultado.

**Interpretación**: la multiplicación matricial transforma vectores. Si $A$ representa una transformación lineal (rotación, estiramiento, proyección), entonces $A\mathbf{x}$ aplica esa transformación al vector $\mathbf{x}$. Una capa de red neuronal hace exactamente esto.

```python
# Forward pass de una capa neuronal:
# Z = X @ W + b
# X: lote de entrada, W: pesos, b: sesgo, Z: activaciones pre-ReLU

n_muestras = 32   # tamaño del lote
n_entrada  = 784  # features de entrada (ej: píxeles 28×28)
n_neuronas = 128  # neuronas en la capa oculta

X = np.random.randn(n_muestras, n_entrada)          # (32, 784)
W = np.random.randn(n_entrada, n_neuronas) * 0.01   # (784, 128) — pesos pequeños
b = np.zeros(n_neuronas)                            # (128,) — sesgo inicialmente 0

Z = X @ W + b    # (32, 784) @ (784, 128) = (32, 128) + (128,) → (32, 128)
print(f"Activaciones pre-activación: {Z.shape}")  # (32, 128)
```

> [!warning] La multiplicación matricial NO es conmutativa
> En general, $AB \neq BA$. A diferencia de la multiplicación de escalares, el orden importa. Cambiar el orden puede producir un resultado diferente, o directamente ser imposible (si las dimensiones no son compatibles).

---

## 4. Transpuesta

La **transpuesta** de una matriz $A \in \mathbb{R}^{m \times n}$ es la matriz $A^T \in \mathbb{R}^{n \times m}$ obtenida convirtiendo filas en columnas:

$$(A^T)_{ij} = A_{ji}$$

**¿Por qué es útil?**

La transpuesta aparece constantemente en ML por una razón algebraica: permite "dar la vuelta" a una multiplicación. Si el gradiente de la pérdida respecto a la salida $Z$ de una capa tiene shape $(m \times k)$, el gradiente respecto a los pesos $W$ de shape $(n \times k)$ se calcula como $X^T \cdot \frac{\partial L}{\partial Z}$. Sin la transpuesta, las dimensiones no cuadrarían.

Propiedades fundamentales:
- $(A^T)^T = A$
- $(A + B)^T = A^T + B^T$
- $(AB)^T = B^T A^T$ (el orden se invierte)
- $(c \cdot A)^T = c \cdot A^T$

Para matrices simétricas: $A^T = A$. Las matrices de covarianza siempre son simétricas.

```python
A = np.array([[1, 2, 3],
              [4, 5, 6]])   # shape (2, 3)

print(f"A shape: {A.shape}")       # (2, 3)
print(f"A.T shape: {A.T.shape}")   # (3, 2)
print(f"Transpuesta:\n{A.T}")

# Verificar (AB)ᵀ = BᵀAᵀ
B = np.random.randn(3, 4)
AB_T   = (A @ B).T
BT_AT  = B.T @ A.T
print(f"\n(AB)ᵀ = BᵀAᵀ: {np.allclose(AB_T, BT_AT)}")  # True
```

---

## 5. Inversa de una Matriz y Sistemas Lineales

### Sistemas de ecuaciones lineales

Un sistema de ecuaciones lineales tiene la forma $A\mathbf{x} = \mathbf{b}$, donde:
- $A \in \mathbb{R}^{n \times n}$: matriz de coeficientes
- $\mathbf{x} \in \mathbb{R}^n$: vector de incógnitas (lo que queremos encontrar)
- $\mathbf{b} \in \mathbb{R}^n$: vector de términos independientes

Por ejemplo, el sistema:
$$2x_1 + x_2 = 5$$
$$x_1 + 3x_2 = 10$$

se escribe como:
$$\begin{bmatrix} 2 & 1 \\ 1 & 3 \end{bmatrix} \begin{bmatrix} x_1 \\ x_2 \end{bmatrix} = \begin{bmatrix} 5 \\ 10 \end{bmatrix}$$

### Matriz inversa

Si $A$ es una matriz cuadrada ($n \times n$) **no singular** (con determinante $\neq 0$), existe su **inversa** $A^{-1}$ tal que:

$$A^{-1} A = A A^{-1} = I$$

donde $I$ es la **matriz identidad** (unos en la diagonal, ceros en el resto). La matriz identidad es el equivalente matricial del número 1.

La solución al sistema $A\mathbf{x} = \mathbf{b}$ es:
$$\mathbf{x} = A^{-1}\mathbf{b}$$

**Conexión con ML**: la solución exacta de regresión lineal por mínimos cuadrados es $\hat{\boldsymbol{\theta}} = (X^T X)^{-1} X^T \mathbf{y}$. Esta fórmula contiene una inversa matricial. Para grandes datasets, calcular la inversa es demasiado costoso, por lo que se usa gradient descent en vez de esta solución analítica.

> [!warning] No siempre existe la inversa
> Una matriz es **singular** (no tiene inversa) cuando sus filas o columnas son linealmente dependientes — es decir, alguna fila se puede expresar como combinación de las otras. En ML, esto ocurre cuando dos features son perfectamente correlacionadas (multicolinealidad).

```python
A = np.array([[2., 1.],
              [1., 3.]])
b = np.array([5., 10.])

# Solución mediante inversa (no recomendado numéricamente)
A_inv = np.linalg.inv(A)
x_inv = A_inv @ b

# Solución recomendada: np.linalg.solve (más estable numéricamente)
x_sol = np.linalg.solve(A, b)

print(f"Solución: x1 = {x_sol[0]:.4f}, x2 = {x_sol[1]:.4f}")
print(f"Verificación: A @ x = {A @ x_sol}")  # debe dar [5, 10]
```

---

## 6. Determinante

El **determinante** es un escalar que resume cierta información de una matriz cuadrada. Para una matriz $2 \times 2$:

$$\det\begin{bmatrix} a & b \\ c & d \end{bmatrix} = ad - bc$$

**Interpretación geométrica**: el determinante mide el **factor de escala del volumen**. Si transformamos un cubo unitario con la matriz $A$, el volumen resultante es $|\det(A)|$ veces el volumen original. El signo indica si la transformación invierte la orientación.

Propiedades importantes:
- $\det(A) = 0$: la matriz es **singular** (no invertible). La transformación aplana el espacio a dimensión menor.
- $\det(AB) = \det(A) \cdot \det(B)$
- $\det(A^T) = \det(A)$
- $\det(A^{-1}) = 1/\det(A)$

En la práctica del ML, el determinante aparece en la distribución normal multivariada (como factor de normalización) y en métodos de selección de modelos.

```python
A = np.array([[3., 1.],
              [2., 4.]])

det_A = np.linalg.det(A)
print(f"det(A) = {det_A:.4f}")  # 3×4 - 1×2 = 10.0

# Verificar: det = 0 cuando las filas son proporcionales
A_singular = np.array([[1., 2.],
                        [2., 4.]])  # fila 2 = 2 × fila 1
print(f"det(singular) = {np.linalg.det(A_singular):.4f}")  # 0 (no invertible)
```

---

## 7. Normas de Vectores y Matrices

Una **norma** es una función que asigna a cada vector un número no negativo que representa su "tamaño" o "longitud". Formalmente, una norma $\|\cdot\|$ debe satisfacer:

- $\|\mathbf{x}\| \geq 0$, con igualdad si y solo si $\mathbf{x} = \mathbf{0}$
- $\|c\mathbf{x}\| = |c| \|\mathbf{x}\|$ para cualquier escalar $c$
- $\|\mathbf{x} + \mathbf{y}\| \leq \|\mathbf{x}\| + \|\mathbf{y}\|$ (desigualdad triangular)

### Norma L2 (Euclidiana)

$$\|\mathbf{x}\|_2 = \sqrt{\sum_{i=1}^n x_i^2} = \sqrt{x_1^2 + x_2^2 + \cdots + x_n^2}$$

Es la longitud geométrica "natural" del vector — la distancia del origen al punto representado por el vector. Es la más usada por defecto.

**En ML**: la regularización L2 (Ridge) agrega $\lambda \|\boldsymbol{\theta}\|_2^2$ a la función de pérdida para penalizar pesos grandes y prevenir overfitting.

### Norma L1 (Manhattan)

$$\|\mathbf{x}\|_1 = \sum_{i=1}^n |x_i|$$

Suma los valores absolutos. Geométricamente, es la distancia recorrida en una ciudad con calles en cuadrícula (de ahí el nombre Manhattan).

**En ML**: la regularización L1 (Lasso) tiene la propiedad de producir soluciones **esparsas** — muchos parámetros exactamente iguales a cero — haciendo selección automática de features. Es preferible cuando se sospecha que pocas características son relevantes.

### Norma L-infinito

$$\|\mathbf{x}\|_\infty = \max_i |x_i|$$

El elemento de mayor valor absoluto. Aparece en análisis de errores numéricos.

### Comparación de normas

| Norma | Fórmula | Regularización | Efecto en pesos |
|:------|:--------|:--------------|:----------------|
| L1 | $\sum\|x_i\|$ | Lasso | Esparsidad (muchos = 0) |
| L2 | $\sqrt{\sum x_i^2}$ | Ridge | Pesos pequeños pero no cero |
| Elástica | L1 + L2 | Elastic Net | Combinación de ambos |

```python
v = np.array([3., -4., 1., -2.])

norma_L1 = np.linalg.norm(v, ord=1)   # |3| + |-4| + |1| + |-2| = 10
norma_L2 = np.linalg.norm(v, ord=2)   # √(9 + 16 + 1 + 4) = √30 ≈ 5.477
norma_inf = np.linalg.norm(v, ord=np.inf)  # max(3, 4, 1, 2) = 4

print(f"L1 = {norma_L1}")
print(f"L2 = {norma_L2:.4f}")
print(f"L∞ = {norma_inf}")

# Distancia entre dos puntos: norma de la diferencia
a = np.array([1., 2., 3.])
b = np.array([4., 6., 3.])
distancia_euclidiana = np.linalg.norm(a - b)   # √(9 + 16 + 0) = 5
print(f"\nDistancia euclidiana entre a y b: {distancia_euclidiana}")
```

---

## 8. Espacios Vectoriales y Proyecciones

### Espacio vectorial

Un **espacio vectorial** es un conjunto de vectores $V$ cerrado bajo suma y multiplicación escalar: la suma de dos vectores en $V$ siempre da otro vector en $V$, y el producto de un vector en $V$ por cualquier escalar también está en $V$.

El espacio $\mathbb{R}^n$ (todos los vectores de $n$ componentes reales) es el espacio vectorial que más usamos en ML.

### Dependencia e independencia lineal

Un conjunto de vectores $\{\mathbf{v}_1, \mathbf{v}_2, \ldots, \mathbf{v}_k\}$ es **linealmente independiente** si ninguno de ellos puede expresarse como combinación lineal de los demás. Es decir, la única forma de que:

$$c_1 \mathbf{v}_1 + c_2 \mathbf{v}_2 + \cdots + c_k \mathbf{v}_k = \mathbf{0}$$

sea con $c_1 = c_2 = \cdots = c_k = 0$.

**Importancia en ML**: tener features linealmente dependientes en un dataset (por ejemplo, una columna que es exactamente el doble de otra) no aporta información nueva pero sí causa problemas numéricos en modelos como la regresión lineal.

### Base y dimensión

Una **base** de un espacio vectorial es un conjunto de vectores linealmente independientes que generan todo el espacio. La **dimensión** es el número de vectores en cualquier base.

Por ejemplo, el espacio $\mathbb{R}^3$ tiene dimensión 3. La base estándar es $\{[1,0,0]^T, [0,1,0]^T, [0,0,1]^T\}$.

### Proyecciones

La **proyección** de $\mathbf{a}$ sobre $\mathbf{b}$ es el vector en la dirección de $\mathbf{b}$ más cercano a $\mathbf{a}$:

$$\text{proy}_{\mathbf{b}} \mathbf{a} = \frac{\mathbf{a} \cdot \mathbf{b}}{\|\mathbf{b}\|^2} \mathbf{b}$$

El escalar $\frac{\mathbf{a} \cdot \mathbf{b}}{\|\mathbf{b}\|}$ es la **longitud de la proyección**.

**Aplicaciones**: regresión lineal proyecta el vector $\mathbf{y}$ de etiquetas sobre el subespacio generado por las columnas de $X$. PCA proyecta datos sobre los componentes principales.

```python
a = np.array([3., 4.])
b = np.array([1., 0.])           # eje x — proyectar a sobre el eje x

# Proyección: prox_b(a) = (a·b / ||b||²) b
coef = np.dot(a, b) / np.dot(b, b)    # escalar: cuánto de b
proy = coef * b                         # vector proyecciones

print(f"Proyección de a sobre b: {proy}")   # [3, 0] — solo la componente x
print(f"Componente perpendicular: {a - proy}")  # [0, 4] — componente y
```

---

## 9. Eigenvalores y Eigenvectores

### Definición e intuición

Una transformación lineal (matriz) en general **rota y estira** los vectores. Pero hay direcciones especiales — los **eigenvectores** — que solo son **estirados**, no rotados. La magnitud del estiramiento es el **eigenvalor**.

Formalmente, $\mathbf{v}$ es eigenvector de $A$ y $\lambda$ su eigenvalor si:

$$A\mathbf{v} = \lambda\mathbf{v}$$

Esto dice: cuando $A$ actúa sobre $\mathbf{v}$, el resultado es el mismo vector escalado por $\lambda$.

**Casos del eigenvalor $\lambda$**:
- $\lambda > 1$: el eigenvector se estira
- $0 < \lambda < 1$: el eigenvector se comprime
- $\lambda < 0$: el eigenvector se invierte de dirección
- $\lambda = 0$: el eigenvector es aplastado al cero (la matriz es singular)

### ¿Cómo se calculan?

Se buscan los $\lambda$ que satisfacen la **ecuación característica**:

$$\det(A - \lambda I) = 0$$

Este es un polinomio de grado $n$ en $\lambda$ — sus raíces son los $n$ eigenvalores.

Para matrices $2 \times 2$:

$$A = \begin{bmatrix} a & b \\ c & d \end{bmatrix} \Rightarrow \det(A - \lambda I) = (a-\lambda)(d-\lambda) - bc = 0$$

### Propiedades importantes

- Una matriz $n \times n$ (real) tiene exactamente $n$ eigenvalores (contando multiplicidad, posiblemente complejos)
- $\sum_i \lambda_i = \text{tr}(A)$ (traza = suma de la diagonal)
- $\prod_i \lambda_i = \det(A)$
- Las matrices simétricas ($A = A^T$) siempre tienen eigenvalores **reales** y eigenvectores **ortogonales** entre sí

### Descomposición espectral

Si $A$ tiene $n$ eigenvectores linealmente independientes, se puede descomponer como:

$$A = Q \Lambda Q^{-1}$$

donde $Q$ tiene los eigenvectores como columnas y $\Lambda$ es diagonal con los eigenvalores.

Para matrices simétricas: $A = Q \Lambda Q^T$ (los eigenvectores forman una base ortonormal).

**Aplicaciones en ML**:
- **PCA**: usa los eigenvectores de la matriz de covarianza
- **Espectral clustering**: usa los eigenvectores del Laplaciano del grafo
- **Análisis de estabilidad de GD**: los eigenvalores de la Hessiana determinan la convergencia

```python
A = np.array([[4., 2.],
              [1., 3.]])

# Calcular eigenvalores y eigenvectores
eigenvalores, eigenvectores = np.linalg.eig(A)

print(f"Eigenvalores: {eigenvalores}")         # [5., 2.]
print(f"Eigenvectores (columnas):\n{eigenvectores}")

# Verificar: A @ v = λ @ v para cada par
for i in range(len(eigenvalores)):
    lam = eigenvalores[i]
    v   = eigenvectores[:, i]   # columna i
    print(f"\nA @ v{i} = {A @ v}")
    print(f"λ{i} @ v{i}  = {lam * v}")
    print(f"¿Iguales? {np.allclose(A @ v, lam * v)}")
```

---

## 10. Descomposición en Valores Singulares (SVD)

### Motivación

La descomposición espectral solo funciona para matrices **cuadradas**. Los datasets en ML raramente son cuadrados — tienen forma $m \times n$ con $m \neq n$. La SVD generaliza la descomposición espectral a **cualquier** matriz rectangular.

### Definición

Toda matriz $A \in \mathbb{R}^{m \times n}$ puede factorizarse como:

$$A = U \Sigma V^T$$

- $U \in \mathbb{R}^{m \times m}$: matriz de **vectores singulares izquierdos** — columnas son ortonormales
- $\Sigma \in \mathbb{R}^{m \times n}$: matriz **diagonal** con los **valores singulares** $\sigma_1 \geq \sigma_2 \geq \cdots \geq \sigma_r \geq 0$
- $V \in \mathbb{R}^{n \times n}$: matriz de **vectores singulares derechos** — columnas son ortonormales

Los valores singulares $\sigma_i$ son siempre no negativos y están ordenados de mayor a menor. Miden la "importancia" de cada componente en la descomposición.

### Interpretación geométrica

La SVD dice que cualquier transformación lineal (incluyendo el aprendizaje en ML) es equivalente a:
1. **Rotar** el espacio de entrada (matriz $V^T$)
2. **Estirar** o **comprimir** en direcciones alineadas con los ejes (matriz $\Sigma$)
3. **Rotar** al espacio de salida (matriz $U$)

### Aproximación de bajo rango

La aplicación más importante: podemos aproximar $A$ con una versión de **rango reducido** $k$:

$$A \approx A_k = \sum_{i=1}^k \sigma_i \mathbf{u}_i \mathbf{v}_i^T$$

Esta aproximación es **óptima** en el sentido de mínimos cuadrados: ninguna otra matrix de rango $k$ está más cerca de $A$. Usamos esto en:

- **Compresión de imágenes**: guardar solo los $k$ componentes más importantes
- **Sistemas de recomendación**: descomponer la matriz usuario-ítem para predecir ratings
- **Reducción de ruido**: los valores singulares pequeños suelen corresponder a ruido

```python
# SVD de una matriz de datos
np.random.seed(42)
A = np.random.randn(5, 3)    # 5 muestras, 3 features

U, S, Vt = np.linalg.svd(A, full_matrices=False)

print(f"U shape: {U.shape}")     # (5, 3)
print(f"S (valores singulares): {S.round(3)}")  # 3 valores, mayor a menor
print(f"Vt shape: {Vt.shape}")   # (3, 3)

# Verificar reconstrucción: A = U @ diag(S) @ Vt
A_reconstruida = U @ np.diag(S) @ Vt
print(f"\nReconstrucción perfecta: {np.allclose(A, A_reconstruida)}")

# Aproximación de rango 1 (solo el componente más importante)
k = 1
A_rango1 = S[0] * np.outer(U[:, 0], Vt[0, :])
error = np.linalg.norm(A - A_rango1) / np.linalg.norm(A)
print(f"Error de aprox. rango-1: {error:.4f} ({(1-error)*100:.1f}% información)")

# La energía capturada por cada componente
energia_total = (S**2).sum()
for i, s in enumerate(S):
    print(f"  Componente {i+1}: {s**2/energia_total*100:.1f}% de la varianza")
```

---

## 11. Análisis de Componentes Principales (PCA)

### El problema que resuelve

En Machine Learning frecuentemente trabajamos con datos de dimensión muy alta — miles o millones de features. Sin embargo, la mayoría de la variabilidad de los datos está concentrada en pocas dimensiones. PCA encuentra esas dimensiones.

Formalmente, PCA responde: **¿cuáles son las $k$ direcciones en el espacio original que capturan la mayor varianza de los datos?**

### Cómo funciona, paso a paso

**Paso 1**: Centrar los datos (restar la media de cada columna).
Si no centramos, el primer componente principal simplemente apuntará hacia la media de los datos.

**Paso 2**: Calcular la matriz de covarianza.
$$C = \frac{1}{n-1} X^T X \in \mathbb{R}^{d \times d}$$
donde $X$ ya está centrada. La entrada $c_{ij}$ mide cuánto varían conjuntamente las features $i$ y $j$.

**Paso 3**: Calcular eigenvalores y eigenvectores de $C$.
Los eigenvectores son las **componentes principales** — las nuevas direcciones. Los eigenvalores indican cuánta varianza captura cada dirección.

**Paso 4**: Seleccionar las $k$ componentes con eigenvalores más grandes.

**Paso 5**: Proyectar los datos originales sobre esas $k$ componentes.

### Equivalencia con SVD

PCA y SVD están íntimamente relacionados: los vectores singulares derechos de $X$ son exactamente los vectores propios de $X^TX = (n-1)C$. Por esto, en la práctica PCA se implementa via SVD, que es numéricamente más estable.

```python
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import load_iris

# Dataset Iris: 150 flores, 4 medidas (sépalos y pétalos)
iris = load_iris()
X, y = iris.data, iris.target
nombres_features = iris.feature_names
nombres_clases   = iris.target_names

print(f"Shape original: {X.shape}")   # (150, 4)

# Paso 1: Estandarizar los datos
# PCA es sensible a la escala — estandarizar asegura que todas
# las features contribuyan equitativamente
scaler = StandardScaler()
X_esc = scaler.fit_transform(X)

# Paso 2: Aplicar PCA
pca = PCA()
X_pca = pca.fit_transform(X_esc)

# Paso 3: analizar cuánta varianza captura cada componente
for i, var in enumerate(pca.explained_variance_ratio_):
    acum = pca.explained_variance_ratio_[:i+1].sum()
    print(f"  CP{i+1}: {var*100:.1f}% varianza (acumulado: {acum*100:.1f}%)")

# Con solo 2 componentes capturamos ~95% de la información
pca_2d = PCA(n_components=2)
X_2d = pca_2d.fit_transform(X_esc)
print(f"\nDatos reducidos a 2D: {X_2d.shape}")   # (150, 2)
print(f"Varianza capturada: {pca_2d.explained_variance_ratio_.sum()*100:.1f}%")

# Verificar: las componentes principales son ortogonales
cp = pca_2d.components_   # (2, 4) — 2 componentes, cada una en R^4
print(f"\nCP1 · CP2 = {cp[0] @ cp[1]:.2e}")  # ≈ 0 (ortogonales)
```

> [!tip] ¿Cuántas componentes usar?
> Una regla común es usar el **"codo"** en la curva de varianza acumulada: el punto donde agregar más componentes deja de aportar mejora significativa. Otra convención: usar las componentes necesarias para capturar el 95% (o 99%) de la varianza.

---

## Resumen — Conceptos Clave

| Concepto | Qué es | Aplicación en ML |
|:---------|:-------|:----------------|
| **Vector** | Lista ordenada de números | Una muestra de datos |
| **Matriz** | Tabla de números (filas × columnas) | Dataset completo, pesos de una capa |
| **Producto punto** | Suma de productos elemento a elemento | Neurona artificial, similitud entre vectores |
| **Transpuesta** | Filas ↔ columnas | Backpropagation, cálculo de gradientes |
| **Inversa** | $A^{-1}$ tal que $A A^{-1} = I$ | Solución analítica de regresión lineal |
| **Norma L2** | Longitud euclidiana del vector | Regularización Ridge, distancias |
| **Norma L1** | Suma de valores absolutos | Regularización Lasso, esparsidad |
| **Eigenvalores/Eigenvectores** | Direcciones que solo se escalan bajo $A$ | PCA, análisis espectral |
| **SVD** | $A = U\Sigma V^T$ para cualquier matriz | Compresión, sistemas de recomendación |
| **PCA** | Proyección a las $k$ direcciones de máxima varianza | Reducción de dimensionalidad, visualización |

---

## Ejercicios

### Comprensión conceptual

**C1.** Explica con tus palabras por qué el producto punto $\mathbf{a} \cdot \mathbf{b} = 0$ significa que los vectores son ortogonales. ¿Qué implica esto sobre la relación entre las magnitudes medidas?

**C2.** Una matriz de coeficientes en regresión lineal tiene determinante 0. ¿Qué implica esto sobre las features del dataset? ¿Puedes usar la fórmula $\hat{\boldsymbol{\theta}} = (X^TX)^{-1} X^T \mathbf{y}$?

**C3.** PCA ordena los componentes por cantidad de varianza capturada. ¿Por qué eso es útil? Da un ejemplo donde los últimos componentes podrían representar ruido.

### Ejercicios prácticos

**P1.** Dados $\mathbf{a} = [1, 2, 3]^T$ y $\mathbf{b} = [4, 0, -1]^T$: calcula el producto punto, la norma L2 de cada uno, la similitud coseno y el ángulo entre ellos en grados.

**P2.** Resuelve el sistema $A\mathbf{x} = \mathbf{b}$ con:
$$A = \begin{bmatrix} 3 & 1 \\ 1 & 2 \end{bmatrix}, \quad \mathbf{b} = \begin{bmatrix} 9 \\ 8 \end{bmatrix}$$
Verifica tu resultado multiplicando $A\mathbf{x}$.

**P3.** Aplica PCA al dataset `wine` de scikit-learn (13 features químicas de vinos). Determina cuántos componentes necesitas para capturar el 90% de la varianza. Proyecta a 2D y observa si los 3 tipos de vino se separan visualmente.

**P4.** Comprensión de imágenes con SVD: carga una imagen en escala de grises (puedes usar `skimage.data.camera()`). Aplica SVD y reconstrúyela usando solo $k = 5, 20, 50$ valores singulares. ¿Cómo cambia la calidad visual? ¿Cuánto porcentaje de la "energía" de la imagen captura cada $k$?

---

## Ver también

- [[calculo-optimizacion]] — el álgebra lineal y el cálculo trabajan juntos en backpropagation
- [[probabilidad]] — las distribuciones multivariadas se describen con matrices de covarianza
- [[redes-neuronales]] — cada capa es una transformación lineal seguida de una no linealidad
- [[PCA-reduccion-dimensionalidad]] — profundización en técnicas de reducción no lineal (t-SNE, UMAP)

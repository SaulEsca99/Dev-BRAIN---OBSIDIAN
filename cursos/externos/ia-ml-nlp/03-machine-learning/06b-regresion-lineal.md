---
tags: [ml, regresion-lineal, regresion, minimos-cuadrados, gradiente, supervizado, fundamentos]
area: machine-learning
modulo: "03 - Machine Learning"
created: 2026-04-22
repos: [carga-datos-python-ml, algoritmos-distancias-ml]
---

# 📈 Regresión Lineal — Predecir Números

> La regresión lineal es el "Hola Mundo" del Machine Learning. Es el punto de partida para entender cómo los modelos aprenden de los datos.

---

## ¿Qué es la Regresión?

En **clasificación** predices una **categoría** (spam / no spam).  
En **regresión** predices un **número continuo**: precio, temperatura, ventas.

```
CLASIFICACIÓN: foto de animal → "perro"  (categoría)
REGRESIÓN:     características de casa → $350,000  (número)
```

---

## La Intuición — Una Línea que se Ajusta a los Datos

Con un solo dato de entrada (p.ej. metros cuadrados → precio):

```
Precio
 │                              ●
 │                         ●  ╱
 │                     ●  ╱
 │                 ● ╱
 │             ╱ ●
 │          ╱ ●
 │       ╱●
 │─────╱──────────────────────  Metros²
```

La regresión lineal encuentra la **línea que mejor se ajusta** a esos puntos.

---

## 1. Regresión Lineal Simple (1 variable)

### El modelo

$$\hat{y} = w \cdot x + b$$

Donde:
- $\hat{y}$ = predicción (precio estimado)
- $x$ = feature de entrada (metros cuadrados)
- $w$ = **peso** (pendiente de la línea) — cuánto sube el precio por cada m²
- $b$ = **bias** (intercepto) — precio base cuando x = 0

**Ejemplo concreto:**
```
precio = 3500 × metros² + 50_000

Casa de 80m²: precio = 3500 × 80 + 50_000 = $330,000
Casa de 120m²: precio = 3500 × 120 + 50_000 = $470,000
```

---

## 2. Regresión Lineal Múltiple (varias variables)

La mayoría de los problemas reales tienen **múltiples features**:

$$\hat{y} = w_1 x_1 + w_2 x_2 + ... + w_n x_n + b = \vec{w} \cdot \vec{x} + b$$

**Ejemplo:**
```
precio = 2000·(m²) + 5000·(num_cuartos) - 100·(edad_años) + 50_000
```

En forma matricial (para todo el dataset de una vez):

$$\hat{Y} = X \cdot W + b$$

Donde:
- $X$ es la matriz de features (n_muestras × n_features)
- $W$ es el vector de pesos (n_features × 1)
- $\hat{Y}$ es el vector de predicciones (n_muestras × 1)

---

## 3. La Función de Costo — ¿Qué tan equivocado está el modelo?

### Error Cuadrático Medio (MSE)

El modelo comete errores: la diferencia entre su predicción $\hat{y}_i$ y el valor real $y_i$.

$$\text{MSE} = \frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2 = \frac{1}{n} \sum_{i=1}^{n} (y_i - (wx_i + b))^2$$

**¿Por qué elevar al cuadrado?**
1. Convierte errores negativos en positivos (no se cancelan)
2. Penaliza más los errores grandes (un error de 10 pesa 100 veces más que uno de 1)

```python
import numpy as np

def mse(y_real, y_pred):
    return np.mean((y_real - y_pred) ** 2)

y_real = np.array([300, 450, 200, 500])
y_pred = np.array([280, 470, 220, 490])

error = mse(y_real, y_pred)
print(f"MSE: {error:.2f}")
print(f"RMSE: {np.sqrt(error):.2f}")  # en las mismas unidades que y
```

> [!important] El objetivo del entrenamiento
> Encontrar los valores de $w$ y $b$ que **minimizan** el MSE. Es decir: la línea que pasa más cerca de todos los puntos a la vez.

---

## 4. ¿Cómo aprende el modelo? — Dos formas

### Forma 1: Ecuación Normal (solución exacta)

Para regresión lineal existe una fórmula cerrada:

$$W = (X^T X)^{-1} X^T Y$$

Esto calcula los pesos óptimos directamente, sin iterar.

```python
import numpy as np

# Datos de ejemplo: metros² → precio
X = np.array([[50], [80], [100], [120], [150]])  # metros²
y = np.array([150000, 250000, 300000, 380000, 450000])  # precios

# Agregar columna de unos para el bias
X_b = np.c_[np.ones((len(X), 1)), X]  # → [[1, 50], [1, 80], ...]

# Ecuación normal
W = np.linalg.inv(X_b.T @ X_b) @ X_b.T @ y
print(f"Bias (b):  {W[0]:,.0f}")
print(f"Peso (w):  {W[1]:,.0f} pesos por m²")

# Predecir una casa de 90m²
precio_90m2 = W[0] + W[1] * 90
print(f"Precio estimado 90m²: ${precio_90m2:,.0f}")
```

> [!warning] Limitación de la Ecuación Normal
> Calcula $(X^T X)^{-1}$, lo que es muy lento cuando hay muchas features. Si tienes más de ~10,000 features, usa Gradiente Descendente.

### Forma 2: Gradiente Descendente (la más usada en DL)

En vez de una fórmula directa, actualiza los pesos iterativamente.

**Derivadas parciales del MSE:**
$$\frac{\partial \text{MSE}}{\partial w} = \frac{2}{n} \sum_{i=1}^n x_i(\hat{y}_i - y_i) = \frac{2}{n} X^T(\hat{Y} - Y)$$

$$\frac{\partial \text{MSE}}{\partial b} = \frac{2}{n} \sum_{i=1}^n (\hat{y}_i - y_i)$$

```python
def regresion_lineal_gd(X, y, learning_rate=0.01, epochs=1000):
    """Regresión lineal con gradiente descendente desde cero."""
    n = len(y)
    w = 0.0   # peso inicial
    b = 0.0   # bias inicial
    historial_loss = []
    
    for epoch in range(epochs):
        # Forward pass: calcular predicción
        y_pred = w * X + b
        
        # Calcular el error (MSE)
        loss = np.mean((y_pred - y) ** 2)
        historial_loss.append(loss)
        
        # Backward pass: calcular gradientes
        dw = (2/n) * np.sum(X * (y_pred - y))
        db = (2/n) * np.sum(y_pred - y)
        
        # Actualizar pesos (descender por el gradiente)
        w = w - learning_rate * dw
        b = b - learning_rate * db
        
        if epoch % 100 == 0:
            print(f"Epoch {epoch:4d} | Loss: {loss:.2f} | w={w:.2f}, b={b:.2f}")
    
    return w, b, historial_loss

# Normalizar primero (gradiente descendente es sensible a la escala)
X_norm = (X.flatten() - X.mean()) / X.std()
y_norm = (y - y.mean()) / y.std()

w, b, losses = regresion_lineal_gd(X_norm, y_norm, learning_rate=0.1, epochs=500)
```

---

## 5. Con scikit-learn (la forma práctica)

```python
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np

# Datos de ejemplo (múltiples features)
# X: [metros², num_cuartos, distancia_centro_km]
X = np.array([
    [50,  2, 10],
    [80,  3,  5],
    [100, 3,  8],
    [120, 4,  3],
    [150, 5,  2],
    [60,  2, 15],
    [90,  3,  6],
    [110, 4,  4],
])
y = np.array([150000, 250000, 280000, 380000, 450000, 160000, 260000, 350000])

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

# Escalar features (buena práctica aunque no estrictamente necesario en regresión lineal)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

# Regresión Lineal simple
modelo = LinearRegression()
modelo.fit(X_train_s, y_train)

# Ver los pesos aprendidos
print("Pesos (coeficientes):")
feature_names = ['metros²', 'num_cuartos', 'dist_centro']
for name, coef in zip(feature_names, modelo.coef_):
    print(f"  {name:15}: {coef:+.0f}")
print(f"  {'bias':15}: {modelo.intercept_:+.0f}")

# Evaluar
y_pred = modelo.predict(X_test_s)
rmse = mean_squared_error(y_test, y_pred, squared=False)
r2   = r2_score(y_test, y_pred)

print(f"\nRMSE: ${rmse:,.0f}")
print(f"R²:   {r2:.4f}")
```

---

## 6. Regularización — Evitar el Overfitting

Cuando hay muchas features, la regresión lineal puede sobreajustarse. La regularización penaliza pesos grandes.

### Ridge (L2) — penaliza el cuadrado de los pesos

$$\text{Costo}_{Ridge} = MSE + \lambda \sum_{j=1}^{n} w_j^2$$

```python
from sklearn.linear_model import Ridge

# alpha = λ (fuerza de regularización)
ridge = Ridge(alpha=1.0)
ridge.fit(X_train_s, y_train)
```

### Lasso (L1) — lleva pesos a exactamente 0 (selección de features)

$$\text{Costo}_{Lasso} = MSE + \lambda \sum_{j=1}^{n} |w_j|$$

```python
from sklearn.linear_model import Lasso

lasso = Lasso(alpha=0.1)
lasso.fit(X_train_s, y_train)

# Lasso puede poner pesos exactamente en 0 → automáticamente selecciona features
print("Features eliminadas por Lasso:", [f for f, w in zip(feature_names, lasso.coef_) if w == 0])
```

| Método | Penalización | Efecto | Cuándo usar |
|--------|-------------|--------|-------------|
| **Linear** | Sin regularización | Sin control de overfitting | Pocos features |
| **Ridge (L2)** | $\sum w_j^2$ | Reduce pesos sin eliminar | Muchos features correlacionados |
| **Lasso (L1)** | $\sum \|w_j\|$ | Pone algunos pesos en 0 | Feature selection automática |
| **ElasticNet** | L1 + L2 | Combinación de ambos | Lo mejor de ambos mundos |

---

## 7. Supuestos de la Regresión Lineal

Para que los resultados sean válidos estadísticamente:

1. **Linealidad**: la relación entre X e y es lineal (verificar con scatter plots)
2. **Independencia**: las observaciones son independientes entre sí
3. **Homocedasticidad**: la varianza del error es constante (no aumenta con x)
4. **Normalidad de residuos**: los errores siguen una distribución normal

```python
import matplotlib.pyplot as plt

y_pred = modelo.predict(X_test_s)
residuos = y_test - y_pred

# Gráfico de residuos (deben estar dispersos aleatoriamente)
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.scatter(y_pred, residuos, alpha=0.7)
plt.axhline(0, color='red', linestyle='--')
plt.xlabel("Valores predichos")
plt.ylabel("Residuos")
plt.title("Residuos vs Predichos (debe ser aleatorio)")

plt.subplot(1, 2, 2)
plt.hist(residuos, bins=20, edgecolor='black')
plt.xlabel("Residuo")
plt.title("Distribución de residuos (debe ser normal)")

plt.tight_layout()
plt.show()
```

---

## 🔗 Relacionado

- [[02-matematicas-esenciales]] — gradiente descendente explicado en detalle
- [[06-flujo-de-trabajo-ml]] — el pipeline donde va la regresión
- [[09-evaluacion-modelos]] — métricas de regresión: MAE, RMSE, R²
- [[08-clasificacion-regresion]] — comparar con algoritmos de clasificación
- [[carga-datos-python-ml]] — preparar los datos antes de regresionar

---

## 📌 Resumen rápido

- **Regresión lineal**: encuentra la línea $\hat{y} = wx + b$ que minimiza el MSE
- **MSE**: promedio de errores al cuadrado. El objetivo es minimizarlo
- **Pesos ($w$)**: cuánto influye cada feature en el resultado
- **Bias ($b$)**: valor base cuando todas las features son 0
- **Ecuación Normal**: cálculo directo $(X^TW)^{-1}X^Ty$ — rápido para pocos features
- **Gradiente Descendente**: iterativo — usado en redes neuronales
- **Ridge**: regularización L2, reduce pesos grandes. **Lasso**: regularización L1, elimina features
- R² cercano a 1 = modelo explica bien la varianza. R² negativo = peor que la media

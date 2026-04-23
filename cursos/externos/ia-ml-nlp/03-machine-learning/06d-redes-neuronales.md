---
tags: [deep-learning, redes-neuronales, neurona, backpropagation, activacion, perceptron, pytorch, tensorflow]
area: machine-learning
modulo: "03 - Machine Learning"
created: 2026-04-22
repos: []
---

# 🧠 Redes Neuronales — Cómo Aprende una Máquina

> Una red neuronal artificial es la abstracción matemática de cómo funciona el cerebro. No exactamente igual, pero inspirada en él. Es el corazón del Deep Learning moderno.

---

## La Inspiración Biológica

```
Neurona biológica:                 Neurona artificial:

Dendritas → reciben señales        Entradas (x₁, x₂, ...) → reciben datos
    ↓                                         ↓
Soma → procesa la señal            Suma ponderada (Σ xᵢwᵢ + b)
    ↓                                         ↓
Axón → transmite si supera umbral  Función de activación f(z)
    ↓                                         ↓
Sinapsis → siguiente neurona       Salida → siguiente capa
```

---

## 1. La Neurona Artificial — El Bloque Básico

Una sola neurona hace 2 cosas:
1. **Suma ponderada**: multiplica cada entrada por su peso y suma todo
2. **Función de activación**: decide si "se activa" o no

### Matematicamente

$$z = w_1 x_1 + w_2 x_2 + ... + w_n x_n + b = \vec{w} \cdot \vec{x} + b$$

$$\text{salida} = f(z)$$

Donde:
- $\vec{x}$ = vector de entradas (los datos)
- $\vec{w}$ = vector de pesos (lo que el modelo aprende)
- $b$ = bias (desplazamiento)
- $f$ = función de activación (introduce no-linealidad)

### Neurona en Python desde cero

```python
import numpy as np

def neurona(x, w, b, activacion='relu'):
    """Una sola neurona artificial."""
    
    # Paso 1: suma ponderada
    z = np.dot(w, x) + b
    
    # Paso 2: función de activación
    if activacion == 'sigmoid':
        return 1 / (1 + np.exp(-z))
    elif activacion == 'relu':
        return max(0, z)
    elif activacion == 'tanh':
        return np.tanh(z)
    elif activacion == 'lineal':
        return z
    
# Ejemplo: neurona que detecta si un email es spam
# x = [num_palabras_spam, tiene_link, longitud_asunto]
x = np.array([5, 1, 50])      # 5 palabras spam, tiene link, asunto de 50 chars
w = np.array([0.8, 1.2, 0.1]) # pesos aprendidos
b = -0.5                       # bias

salida = neurona(x, w, b, activacion='sigmoid')
print(f"Probabilidad de spam: {salida:.4f}")  # → 0.88 → ¡Es spam!
```

---

## 2. Funciones de Activación — El "Interruptor" de la Neurona

Sin funciones de activación, una red neuronal sería solo álgebra lineal (multiplicaciones de matrices), y no podría aprender patrones complejos.

### Sigmoid — Para clasificación binaria (última capa)

$$\sigma(z) = \frac{1}{1 + e^{-z}} \quad \rightarrow \quad [0, 1]$$

```
     1.0 |              ─────────
         |           ╱
     0.5 |──────────╱────────────  umbral 0.5
         |        ╱
     0.0 |────────
         +────────────────────────  z
```

- Convierte cualquier número a probabilidad [0, 1]
- Problema: **Vanishing gradient** en capas profundas (el gradiente se vuelve casi 0)

### ReLU (Rectified Linear Unit) — La más usada en capas ocultas

$$\text{ReLU}(z) = \max(0, z) = \begin{cases} z & \text{si } z > 0 \\ 0 & \text{si } z \leq 0 \end{cases}$$

```
     ␣   |         ╱
     ␣   |       ╱
     ␣   |     ╱
     ␣   |   ╱
     0   |╱ ─────────  z
```

- Rápida de calcular (solo un `max()`)
- Resuelve el vanishing gradient en capas positivas
- Problema: "neuronas muertas" — si z siempre < 0, nunca aprende

### Softmax — Para clasificación multiclase (última capa)

$$\text{Softmax}(z_i) = \frac{e^{z_i}}{\sum_{j=1}^{K} e^{z_j}}$$

- Convierte K salidas en K probabilidades que suman 1
- Ejemplo: red clasifica entre gato/perro/pájaro → [0.1, 0.7, 0.2]

```python
import numpy as np

def softmax(z):
    exp_z = np.exp(z - np.max(z))  # restar max para estabilidad numérica
    return exp_z / exp_z.sum()

z = np.array([2.0, 4.0, 1.5])  # puntuaciones brutas del modelo
probs = softmax(z)
print(f"Probabilidades: {probs}")  # → [0.10, 0.80, 0.07]
# La clase 1 (perro) tiene 80% de probabilidad
```

### Tabla de funciones de activación

| Función | Rango | Uso principal | Problema |
|---------|-------|---------------|----------|
| **Sigmoid** | (0, 1) | Última capa binaria | Vanishing gradient |
| **Tanh** | (-1, 1) | Capas ocultas RNN | Vanishing gradient |
| **ReLU** | [0, ∞) | Capas ocultas (estándar) | Neuronas muertas |
| **Leaky ReLU** | (-∞, ∞) | Capas ocultas | Mejora ReLU |
| **Softmax** | (0, 1), suma=1 | Última capa multiclase | Solo última capa |
| **Lineal** | (-∞, ∞) | Regresión (última capa) | Sin no-linealidad |

---

## 3. La Red Neuronal — Capas de Neuronas

Una red neuronal completa es varias capas de neuronas conectadas:

```
Capa de entrada    Capas ocultas       Capa de salida
(features)         (aprenden patrones)  (predicción)

 x₁ ──┐           ○ ─── ○ ─┐
       ├──→ ○ ─┐           ├──→  ŷ (0 a 1)
 x₂ ──┤        ├──→ ○ ─┘  │
       ├──→ ○ ─┘           │
 x₃ ──┤        ├──→ ○ ────┘
       └──→ ○ ─┘
```

- **Capa de entrada**: 1 neurona por feature (sin pesos, solo transmite)
- **Capas ocultas**: donde ocurre el aprendizaje real. Más capas = más profunda = deep
- **Capa de salida**: 1 neurona (regresión/binaria) o K neuronas (multiclase)

---

## 4. Forward Pass — Cómo se hace una predicción

El **forward pass** es el cálculo de izquierda a derecha: los datos entran y producen una predicción.

Para una red de 2 capas:

**Capa 1:**
$$Z^{[1]} = W^{[1]} X + b^{[1]}$$
$$A^{[1]} = \text{ReLU}(Z^{[1]})$$

**Capa 2 (salida):**
$$Z^{[2]} = W^{[2]} A^{[1]} + b^{[2]}$$
$$A^{[2]} = \sigma(Z^{[2]}) \quad \text{(sigmoid para clasificación binaria)}$$

```python
def forward_pass(X, W1, b1, W2, b2):
    """Forward pass de una red de 2 capas."""
    
    # Capa oculta 1
    Z1 = np.dot(W1, X) + b1          # suma ponderada
    A1 = np.maximum(0, Z1)            # ReLU
    
    # Capa de salida
    Z2 = np.dot(W2, A1) + b2         # suma ponderada
    A2 = 1 / (1 + np.exp(-Z2))       # Sigmoid
    
    return A2, {'Z1': Z1, 'A1': A1, 'Z2': Z2, 'A2': A2}

# Ejemplo: red 2→4→1 (2 features, 4 neuronas ocultas, 1 salida)
np.random.seed(42)
W1 = np.random.randn(4, 2) * 0.01   # (neuronas_ocultas, features)
b1 = np.zeros((4, 1))
W2 = np.random.randn(1, 4) * 0.01   # (salida, neuronas_ocultas)
b2 = np.zeros((1, 1))

X = np.array([[0.5], [0.3]])  # un ejemplo con 2 features
prediccion, cache = forward_pass(X, W1, b1, W2, b2)
print(f"Predicción: {prediccion[0][0]:.4f}")
```

---

## 5. La Función de Pérdida — ¿Qué tan malo es el modelo?

### Binary Cross-Entropy (para clasificación binaria)

$$L = -\frac{1}{n} \sum_{i=1}^{n} \left[ y_i \log(\hat{y}_i) + (1 - y_i) \log(1 - \hat{y}_i) \right]$$

**Intuición**:
- Si $y = 1$ (es spam) y $\hat{y} = 0.9$ → pérdida baja ✅ (acertaste)
- Si $y = 1$ y $\hat{y} = 0.1$ → pérdida alta ❌ (fallaste, y log(0.1) es muy negativo)

```python
def binary_crossentropy(y_real, y_pred):
    """Función de pérdida para clasificación binaria."""
    eps = 1e-15  # evitar log(0)
    y_pred = np.clip(y_pred, eps, 1 - eps)
    return -np.mean(y_real * np.log(y_pred) + (1 - y_real) * np.log(1 - y_pred))

# MSE para regresión
def mse(y_real, y_pred):
    return np.mean((y_real - y_pred) ** 2)
```

---

## 6. Backpropagation — Cómo Aprenden los Pesos

**Backpropagation** es el algoritmo que calcula cuánto contribuyó cada peso al error total, usando la **regla de la cadena** del cálculo.

```
Forward:  X → [W1] → Z1 → A1 → [W2] → Z2 → A2 → Pérdida
               ↑                  ↑
Backward: ∂L/∂W1 ←←←←←←←← ∂L/∂W2 ←←←← ∂L/∂A2
```

**Gradiente en la capa de salida:**
$$\frac{\partial L}{\partial W^{[2]}} = \frac{1}{n} (A^{[2]} - Y) \cdot A^{[1]T}$$

**Regla de actualización (Gradient Descent):**
$$W^{[l]} \leftarrow W^{[l]} - \alpha \cdot \frac{\partial L}{\partial W^{[l]}}$$

> [!important] No necesitas implementar backprop manual
> PyTorch y TensorFlow lo hacen automáticamente con **autograd** (diferenciación automática). Pero entender el concepto es esencial para depurar problemas.

---

## 7. Red Neuronal completa con PyTorch

```python
import torch
import torch.nn as nn
import torch.optim as optim

# Definir la arquitectura
class RedNeuronal(nn.Module):
    def __init__(self, n_features, n_ocultas, n_salida):
        super().__init__()
        self.red = nn.Sequential(
            nn.Linear(n_features, n_ocultas),  # capa oculta 1: features → ocultas
            nn.ReLU(),                           # activación
            nn.Dropout(0.2),                     # regularización (apaga 20% neuronas)
            nn.Linear(n_ocultas, n_ocultas // 2),# capa oculta 2
            nn.ReLU(),
            nn.Linear(n_ocultas // 2, n_salida), # capa de salida
            nn.Sigmoid()                          # → probabilidad [0,1]
        )
    
    def forward(self, x):
        return self.red(x)

# Crear el modelo
modelo = RedNeuronal(n_features=10, n_ocultas=64, n_salida=1)
print(modelo)

# Función de pérdida y optimizador
criterio = nn.BCELoss()               # Binary Cross-Entropy
optimizador = optim.Adam(modelo.parameters(), lr=0.001)

# Loop de entrenamiento
def entrenar(modelo, X_train, y_train, epochs=100):
    X_t = torch.FloatTensor(X_train)
    y_t = torch.FloatTensor(y_train).unsqueeze(1)
    
    for epoch in range(epochs):
        # Forward pass
        prediccion = modelo(X_t)
        perdida = criterio(prediccion, y_t)
        
        # Backward pass (backpropagation)
        optimizador.zero_grad()  # limpiar gradientes anteriores
        perdida.backward()       # calcular gradientes
        optimizador.step()       # actualizar pesos
        
        if (epoch + 1) % 10 == 0:
            print(f"Epoch [{epoch+1}/{epochs}] Pérdida: {perdida.item():.4f}")

# Versión sklearn (más simple para casos estándar)
from sklearn.neural_network import MLPClassifier

mlp = MLPClassifier(
    hidden_layer_sizes=(64, 32),  # 2 capas ocultas: 64 y 32 neuronas
    activation='relu',
    solver='adam',
    learning_rate_init=0.001,
    max_iter=500,
    random_state=42
)
mlp.fit(X_train, y_train)
```

---

## 8. Hiperparámetros Clave

| Hiperparámetro | Descripción | Valores típicos |
|---------------|-------------|-----------------|
| **Learning rate (α)** | Tamaño del paso en gradient descent | 0.001, 0.0001 |
| **Capas ocultas** | Número de capas de neuronas | 1-5 para tabular, 10+ para DL |
| **Neuronas por capa** | Ancho de cada capa | 32, 64, 128, 256, 512 |
| **Batch size** | Muestras por actualización | 16, 32, 64, 128 |
| **Epochs** | Veces que ve todo el dataset | 10-1000 |
| **Dropout** | % de neuronas desactivadas (regularización) | 0.2-0.5 |

> [!tip] Reglas prácticas
> - **Empieza simple**: 1-2 capas ocultas, 64-128 neuronas
> - **Learning rate 0.001** con Adam es un buen punto de partida
> - **Batch size 32** funciona bien en casi todos los casos
> - **Dropout 0.2-0.3** para evitar overfitting

---

## 9. ¿Por qué "deep" learning?

```
Red superficial (1 capa oculta):
Aprende: líneas, bordes simples

Red profunda (5+ capas):
Capa 1: bordes y texturas
Capa 2: formas geométricas
Capa 3: partes de objetos (ojo, rueda)
Capa 4: objetos completos (cara, coche)
Capa 5: conceptos (persona, vehículo)
```

Cada capa aprende representaciones más **abstractas** de los datos.

---

## 🔗 Relacionado

- [[02-matematicas-esenciales]] — gradiente descendente, la matemática detrás del aprendizaje
- [[01-que-es-ia-ml-nlp]] — Deep Learning en el mapa general de la IA
- [[06-flujo-de-trabajo-ml]] — el pipeline donde van las redes neuronales
- [[09-evaluacion-modelos]] — cómo evaluar si la red aprendió bien
- [[12-vectorizacion]] — embeddings de BERT (redes neuronales para texto)

---

## 📌 Resumen rápido

- **Neurona**: $\hat{y} = f(\vec{w} \cdot \vec{x} + b)$ — suma ponderada + activación
- **ReLU**: la función de activación estándar para capas ocultas. $\max(0, z)$
- **Sigmoid**: para clasificación binaria en la capa de salida. $\frac{1}{1+e^{-z}}$
- **Softmax**: para clasificación multiclase. Convierte en probabilidades que suman 1
- **Forward pass**: datos → predicción (izquierda a derecha)
- **Backpropagation**: calcula gradientes de cada peso usando regla de la cadena
- **Gradient Descent**: actualiza pesos: $w \leftarrow w - \alpha \nabla L$
- **Deep**: más capas = aprende representaciones más abstractas
- Usa **PyTorch** o **sklearn.MLPClassifier** para no implementar todo desde cero

---
tags: [deep-learning, redes-neuronales, MLP, perceptron, backpropagation, activaciones, inicializacion, vanishing-gradient]
area: deep-learning
tema: "Redes Neuronales Densas — MLP y Backpropagation"
subtemas: [perceptron, MLP, funciones-activacion, forward-pass, backpropagation, vanishing-gradient, inicializacion-Xavier-He]
related: [[fundamentos-ml], [[optimizacion-dl]], [[regularizacion-dl]], [[B02-calculo-optimizacion]]]
created: 2026-05-27
---

# Redes Neuronales Densas: MLP y Backpropagation

> Las redes neuronales artificiales son aproximadores universales de funciones. Apilando capas de transformaciones lineales y no lineales, pueden representar cualquier función continua con suficiente capacidad. Entender cómo aprenden — el mecanismo del gradiente que fluye hacia atrás — es la base de todo Deep Learning moderno.

---

## 1. El Perceptrón — La Unidad Básica

El **perceptrón** es la unidad computacional más simple de una red neuronal. Recibe $n$ entradas, las combina linealmente con pesos y aplica una función de activación:

$$\hat{y} = \sigma\!\left(\sum_{j=1}^n w_j x_j + b\right) = \sigma(\mathbf{w}^T \mathbf{x} + b)$$

- $\mathbf{w} \in \mathbb{R}^n$: pesos (qué tan importante es cada entrada)
- $b \in \mathbb{R}$: bias (umbral de activación, independiente de la entrada)
- $\sigma$: función de activación (introduce no-linealidad)

**La limitación del perceptrón**: sin función de activación no lineal, es simplemente una transformación lineal. No importa cuántas capas apiles — la composición de funciones lineales es lineal. Una red sin activaciones no lineales nunca podría aprender XOR, ni ninguna función no lineal.

---

## 2. Perceptrón Multicapa (MLP)

Un **MLP** (Multilayer Perceptron) apila múltiples capas de perceptrones. La salida de cada capa es la entrada de la siguiente:

```
Entrada → [Capa oculta 1] → [Capa oculta 2] → ... → [Capa de salida]
```

Matemáticamente, para la capa $l$:

$$\mathbf{z}^{[l]} = \mathbf{W}^{[l]} \mathbf{a}^{[l-1]} + \mathbf{b}^{[l]}$$
$$\mathbf{a}^{[l]} = \sigma^{[l]}(\mathbf{z}^{[l]})$$

donde $\mathbf{z}^{[l]}$ es la **pre-activación** y $\mathbf{a}^{[l]}$ es la **activación** (salida de la capa).

**Teorema de aproximación universal**: un MLP con al menos una capa oculta y suficientes neuronas puede aproximar cualquier función continua con precisión arbitraria. La profundidad (muchas capas) permite representar funciones complejas con menos parámetros totales que una sola capa ancha.

---

## 3. Funciones de Activación

La función de activación introduce **no-linealidad** — sin ella, toda la red colapsaría a una transformación lineal. La elección de la activación afecta velocidad de entrenamiento y qué puede aprender la red.

### Sigmoid

$$\sigma(z) = \frac{1}{1 + e^{-z}} \in (0, 1)$$

**Úsala en**: la capa de salida de clasificación binaria (produce probabilidad).

**Problema**: gradiente vanishing — para $|z|$ grande, $\sigma'(z) \approx 0$. En redes profundas, el gradiente se multiplica por $\sigma'$ en cada capa hacia atrás y se vuelve exponencialmente pequeño. Las capas iniciales casi no aprenden.

### Tanh

$$\tanh(z) = \frac{e^z - e^{-z}}{e^z + e^{-z}} \in (-1, 1)$$

Centrada en cero — mejor que sigmoid para capas ocultas. Mismos problemas de vanishing gradient.

### ReLU — Rectified Linear Unit

$$\text{ReLU}(z) = \max(0, z)$$

La activación dominante en Deep Learning moderno. Ventajas:
- Gradiente constante de 1 para $z > 0$ — mitiga el vanishing gradient
- Computacionalmente trivial (solo un max)
- Induce **sparsidad** — neuronas con $z < 0$ tienen activación exactamente 0

**Problema — Dying ReLU**: si una neurona recibe siempre entradas negativas, su activación es siempre 0, su gradiente es 0, y nunca se actualiza. Queda "muerta" permanentemente.

### Leaky ReLU y ELU

$$\text{Leaky ReLU}(z) = \begin{cases} z & z > 0 \\ \alpha z & z \leq 0 \end{cases} \quad (\alpha \approx 0.01)$$

Soluciona dying ReLU permitiendo gradiente pequeño para $z < 0$.

**ELU** (Exponential Linear Unit): como Leaky ReLU pero suave para $z < 0$, con media de activación más cercana a 0.

### GELU — Gaussian Error Linear Unit

$$\text{GELU}(z) = z \cdot \Phi(z)$$

donde $\Phi$ es la CDF de la Normal estándar. Suave, con gradiente no exactamente 0 en ningún punto. Usada en Transformers (BERT, GPT).

### Softmax — Para Multiclase

Para la capa de salida en clasificación multiclase, convierte un vector de scores en probabilidades que suman 1:

$$\text{softmax}(z_k) = \frac{e^{z_k}}{\sum_j e^{z_j}}$$

```python
import torch
import torch.nn as nn

# Comparar activaciones
activaciones = {
    'ReLU':       nn.ReLU(),
    'Leaky ReLU': nn.LeakyReLU(0.01),
    'ELU':        nn.ELU(),
    'GELU':       nn.GELU(),
    'Sigmoid':    nn.Sigmoid(),
    'Tanh':       nn.Tanh(),
}

z = torch.linspace(-3, 3, 100)
for nombre, act in activaciones.items():
    out = act(z)
    print(f"{nombre}: rango [{out.min():.2f}, {out.max():.2f}]")
```

---

## 4. Forward Pass

El **forward pass** es el cálculo hacia adelante — pasar los datos de entrada por todas las capas hasta obtener la predicción. Es determinista dado el estado de los pesos.

**Ejemplo numérico**: red con 2 entradas, 1 capa oculta de 2 neuronas, 1 salida.

Datos: $\mathbf{x} = [1, 2]^T$

Pesos capa oculta:
$$\mathbf{W}^{[1]} = \begin{bmatrix} 0.5 & 0.3 \\ -0.2 & 0.8 \end{bmatrix}, \quad \mathbf{b}^{[1]} = \begin{bmatrix} 0.1 \\ -0.1 \end{bmatrix}$$

Pre-activación:
$$\mathbf{z}^{[1]} = \mathbf{W}^{[1]}\mathbf{x} + \mathbf{b}^{[1]} = \begin{bmatrix} 0.5(1) + 0.3(2) + 0.1 \\ -0.2(1) + 0.8(2) - 0.1 \end{bmatrix} = \begin{bmatrix} 1.2 \\ 1.3 \end{bmatrix}$$

Activación ReLU: $\mathbf{a}^{[1]} = \text{ReLU}([1.2, 1.3]) = [1.2, 1.3]$ (ambas positivas)

Capa de salida con pesos $\mathbf{W}^{[2]} = [0.4, -0.6]$, $b^{[2]} = 0.2$:

$$z^{[2]} = 0.4(1.2) + (-0.6)(1.3) + 0.2 = 0.48 - 0.78 + 0.2 = -0.1$$

Con sigmoid: $\hat{y} = \sigma(-0.1) = 0.475$

---

## 5. Función de Pérdida

La **función de pérdida** (loss) mide qué tan lejos está la predicción de la realidad. El entrenamiento minimiza esta pérdida.

**Binary Cross-Entropy** (clasificación binaria):
$$\mathcal{L} = -\frac{1}{n}\sum_i \left[y_i \log \hat{y}_i + (1-y_i)\log(1-\hat{y}_i)\right]$$

**Categorical Cross-Entropy** (multiclase):
$$\mathcal{L} = -\frac{1}{n}\sum_i \sum_k y_{ik} \log \hat{y}_{ik}$$

**MSE** (regresión):
$$\mathcal{L} = \frac{1}{n}\sum_i (y_i - \hat{y}_i)^2$$

---

## 6. Backpropagation

El **backpropagation** es el algoritmo que calcula los gradientes de la pérdida respecto a cada parámetro de la red. Aplica la **regla de la cadena** del cálculo diferencial de forma eficiente, de la capa de salida hacia la de entrada.

La regla de la cadena: si $\mathcal{L}$ depende de $z$ a través de $a = \sigma(z)$:

$$\frac{\partial \mathcal{L}}{\partial z} = \frac{\partial \mathcal{L}}{\partial a} \cdot \frac{\partial a}{\partial z} = \frac{\partial \mathcal{L}}{\partial a} \cdot \sigma'(z)$$

Para los pesos de la capa $l$:

$$\frac{\partial \mathcal{L}}{\partial \mathbf{W}^{[l]}} = \frac{\partial \mathcal{L}}{\partial \mathbf{z}^{[l]}} \cdot (\mathbf{a}^{[l-1]})^T$$

El gradiente fluye hacia atrás, y en cada capa se multiplica por la derivada de la activación. Si esa derivada es consistentemente menor a 1 (como en sigmoid), el gradiente se encoge exponencialmente — **vanishing gradient**.

```python
import torch
import torch.nn as nn

# PyTorch calcula backprop automáticamente con autograd
x = torch.tensor([[1.0, 2.0]])   # batch de 1 ejemplo
y = torch.tensor([[1.0]])         # etiqueta

# Red simple
red = nn.Sequential(
    nn.Linear(2, 4),    # capa oculta: 2 entradas → 4 neuronas
    nn.ReLU(),
    nn.Linear(4, 1),    # capa salida: 4 → 1
    nn.Sigmoid()
)

criterio  = nn.BCELoss()
optimizer = torch.optim.Adam(red.parameters(), lr=0.01)

# Forward pass
y_pred = red(x)
loss   = criterio(y_pred, y)
print(f"Loss: {loss.item():.4f}")

# Backward pass — computa todos los gradientes
optimizer.zero_grad()   # limpiar gradientes anteriores
loss.backward()          # backprop

# Inspeccionar gradientes
for nombre, param in red.named_parameters():
    if param.grad is not None:
        print(f"{nombre}: grad norm = {param.grad.norm():.4f}")

optimizer.step()   # actualizar pesos: w ← w - lr * grad
```

---

## 7. Vanishing y Exploding Gradient

### Vanishing Gradient

En redes profundas con activaciones como sigmoid o tanh, el gradiente se multiplica por $\sigma'(z)$ en cada capa. Como $|\sigma'(z)| \leq 0.25$ para sigmoid, en una red de 10 capas el gradiente de las primeras capas puede ser $0.25^{10} \approx 10^{-6}$ veces el gradiente de la última — las primeras capas casi no aprenden.

**Soluciones**: ReLU (gradiente 1 para $z>0$), arquitecturas residuales (ResNet), normalización por capas (BatchNorm, LayerNorm).

### Exploding Gradient

El problema opuesto: los gradientes crecen exponencialmente, causando actualizaciones masivas que desestabilizan el entrenamiento (NaN en la pérdida). Más común en RNNs.

**Solución**: **gradient clipping** — limitar la norma del gradiente a un máximo:

$$\text{si } \|\mathbf{g}\| > \text{max\_norm}: \quad \mathbf{g} \leftarrow \mathbf{g} \cdot \frac{\text{max\_norm}}{\|\mathbf{g}\|}$$

```python
# Gradient clipping en PyTorch
optimizer.zero_grad()
loss.backward()
nn.utils.clip_grad_norm_(red.parameters(), max_norm=1.0)   # clipping
optimizer.step()
```

---

## 8. Inicialización de Pesos

Si todos los pesos son 0, todos los gradientes son iguales y todas las neuronas aprenden exactamente lo mismo (**problema de simetría**). Siempre inicializar con valores aleatorios.

### Inicialización Xavier (Glorot)

Diseñada para activaciones simétricas (tanh, sigmoid). Inicializa desde una distribución uniforme o normal con varianza:

$$\text{Var}(w) = \frac{2}{n_{\text{in}} + n_{\text{out}}}$$

Mantiene la varianza de las activaciones aproximadamente constante a lo largo de las capas.

### Inicialización He (Kaiming)

Diseñada para **ReLU**. Como ReLU pone a 0 la mitad de las activaciones, usa el doble de varianza:

$$\text{Var}(w) = \frac{2}{n_{\text{in}}}$$

```python
import torch.nn as nn

capa = nn.Linear(256, 128)

# Xavier — para tanh/sigmoid
nn.init.xavier_uniform_(capa.weight)

# He (Kaiming) — para ReLU
nn.init.kaiming_uniform_(capa.weight, nonlinearity='relu')

# Bias siempre a 0
nn.init.zeros_(capa.bias)
```

---

## Resumen

| Concepto | Función | Problema que resuelve |
|:---------|:--------|:----------------------|
| Activación no lineal | Introduce capacidad de aprender funciones complejas | Redes sin ella son solo transformaciones lineales |
| ReLU | $\max(0, z)$ | Mitiga vanishing gradient |
| Backpropagation | Regla de la cadena hacia atrás | Calcular gradientes en redes profundas eficientemente |
| Vanishing gradient | Gradientes → 0 en capas iniciales | Impide aprender representaciones tempranas |
| Gradient clipping | Limitar norma del gradiente | Evita exploding gradient |
| Inicialización Xavier/He | Varianza calibrada por tamaño de capa | Evita vanishing/exploding en la inicialización |

---

## Ejercicios

**C1.** ¿Por qué la composición de funciones lineales es siempre lineal? Demuestra que una red sin activaciones no puede aprender XOR.

**C2.** ¿Por qué el dying ReLU es un problema permanente (no se corrige solo con más entrenamiento)? ¿Qué alternativas existen?

**C3.** La inicialización Xavier usa $2/(n_{in} + n_{out})$ y He usa $2/n_{in}$. ¿Por qué He usa el doble para ReLU?

**P1.** Implementa un MLP desde cero en NumPy para clasificar el dataset XOR: forward pass con ReLU, backward pass manual, actualización de pesos. Verifica que converge con Adam.

**P2.** Entrena el mismo MLP en PyTorch con sigmoid y con ReLU. Grafica la norma del gradiente de cada capa vs. el número de iteraciones. ¿Observas vanishing gradient con sigmoid?

---

## Ver también

- [[B02-calculo-optimizacion]] — derivadas y regla de la cadena que fundamentan backprop
- [[optimizacion-dl]] — SGD, Adam y variantes para actualizar los pesos
- [[regularizacion-dl]] — Dropout, BatchNorm para evitar overfitting
- [[cnn]] — arquitecturas que resuelven vanishing gradient con conexiones residuales

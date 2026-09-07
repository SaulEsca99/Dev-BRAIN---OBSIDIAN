---
tags: [calculo, optimizacion, derivadas, gradiente, gradient-descent, backpropagation, hessiano, jacobiano, convexidad, KKT, fundamentos, matematicas]
area: fundamentos-matematicos
tema: "Cálculo y Optimización para Machine Learning"
subtemas: [derivadas, regla-cadena, derivadas-parciales, gradiente, jacobiano, hessiano, gradient-descent, adam, convexidad, lagrange, taylor]
related: [[algebra-lineal], [probabilidad], [redes-neuronales], [optimizadores-dl]]
created: 2026-05-03
---

# Cálculo y Optimización para Machine Learning

> Todo modelo de Machine Learning entrena ajustando sus parámetros para minimizar un error. Ese proceso — encontrar los valores de parámetros que producen las mejores predicciones — es un problema de optimización matemática. El cálculo diferencial provee las herramientas para resolverlo. Sin cálculo, backpropagation no tiene sentido; sin optimización, el entrenamiento no existe.

---

## ¿Por qué el cálculo es central en ML?

Cuando entrenamos un modelo de ML, tenemos:
- Los **parámetros** del modelo $\boldsymbol{\theta}$ (pesos, sesgos) — lo que queremos encontrar
- Una **función de pérdida** $\mathcal{L}(\boldsymbol{\theta})$ — mide qué tan mal se equivoca el modelo dado un conjunto de parámetros
- El **objetivo**: encontrar los $\boldsymbol{\theta}^*$ que minimizan $\mathcal{L}$

El cálculo nos dice en qué dirección mover los parámetros para reducir el error — y hacerlo eficientemente, incluso cuando hay millones de parámetros.

---

## 1. Límites y Continuidad

### El concepto de límite

El **límite** es la noción matemática de "¿hacia qué valor tiende una función cuando su argumento se acerca a cierto punto?". No se trata del valor en el punto exacto, sino del valor al que se aproxima:

$$\lim_{x \to a} f(x) = L$$

Esto significa: a medida que $x$ se acerca a $a$ (sin necesariamente llegar a igual $a$), $f(x)$ se acerca a $L$.

Los límites son importantes porque muchas funciones en ML tienen puntos problemáticos — divisiones por cero, logaritmos de cero, funciones definidas por partes — y los límites nos permiten razonar sobre el comportamiento del sistema en esos puntos.

### Continuidad

Una función $f$ es **continua** en el punto $a$ si el límite existe, la función está definida en $a$, y ambos coinciden:

$$\lim_{x \to a} f(x) = f(a)$$

En ML, la continuidad es prácticamente universal en las funciones que usamos (funciones de activación, de pérdida), excepto en puntos aislados como $x = 0$ en ReLU. Pero ReLU es admisible porque esas discontinuidades en la derivada no impiden el entrenamiento en la práctica.

---

## 2. La Derivada

### Definición e intuición

La **derivada** de una función $f$ en el punto $x$ mide la **tasa de cambio instantánea** de $f$ en ese punto — qué tan rápido cambia $f(x)$ cuando $x$ varía infinitesimalmente.

Formalmente:
$$f'(x) = \lim_{h \to 0} \frac{f(x + h) - f(x)}{h}$$

El cociente $\frac{f(x+h) - f(x)}{h}$ es la **pendiente de la secante** entre los puntos $(x, f(x))$ y $(x+h, f(x+h))$. Cuando $h \to 0$, esa secante se convierte en la **tangente** a la curva en $x$. Por eso la derivada se llama también la "pendiente de la tangente".

**Interpretaciones**:
- Si $f'(x) > 0$: la función sube en $x$ (pendiente positiva)
- Si $f'(x) < 0$: la función baja en $x$ (pendiente negativa)
- Si $f'(x) = 0$: la función tiene un máximo, un mínimo, o un punto de silla en $x$

En ML, la pregunta central es: "si aumento este parámetro en un pequeño cantidad, ¿el error sube o baja, y cuánto?" La derivada responde exactamente eso.

### Reglas de derivación

Las reglas de derivación permiten calcular derivadas sin aplicar la definición cada vez:

| Regla | Expresión | Derivada |
|:------|:----------|:---------|
| Constante | $f(x) = c$ | $f'(x) = 0$ |
| Potencia | $f(x) = x^n$ | $f'(x) = nx^{n-1}$ |
| Exponencial | $f(x) = e^x$ | $f'(x) = e^x$ |
| Logaritmo natural | $f(x) = \ln(x)$ | $f'(x) = 1/x$ |
| Suma/Resta | $(f \pm g)' $ | $f' \pm g'$ |
| Producto | $(fg)'$ | $f'g + fg'$ |
| Cociente | $(f/g)'$ | $(f'g - fg') / g^2$ |

### Derivadas de funciones de activación

En redes neuronales, las funciones de activación introducen no-linealidad. Sus derivadas son necesarias para backpropagation:

**Sigmoid** $\sigma(x) = \frac{1}{1 + e^{-x}}$

Su derivada tiene una propiedad elegante: puede expresarse en términos de la función misma.

$$\sigma'(x) = \sigma(x)\left(1 - \sigma(x)\right)$$

Si $\sigma(x) = 0.7$, entonces $\sigma'(x) = 0.7 \times 0.3 = 0.21$. Obsérvese que la derivada es máxima cuando $\sigma(x) = 0.5$ y tiende a cero cuando $\sigma(x) \to 0$ o $\sigma(x) \to 1$. Esta característica — que la derivada se vuelve muy pequeña en los extremos — causa el **problema del gradiente que se desvanece** en redes profundas con sigmoid.

**ReLU** $f(x) = \max(0, x)$

$$f'(x) = \begin{cases} 1 & \text{si } x > 0 \\ 0 & \text{si } x < 0 \end{cases}$$

La derivada de ReLU es simplemente 1 cuando la entrada es positiva, y 0 cuando es negativa. Esto resuelve el problema del gradiente que se desvanece, razón por la cual ReLU reemplazó a sigmoid en capas ocultas. El único problema es la "neurona muerta": si una neurona siempre recibe entradas negativas, su gradiente siempre es 0 y nunca aprende.

**Tanh** $f(x) = \tanh(x)$

$$f'(x) = 1 - \tanh^2(x)$$

Similar a sigmoid pero con rango $(-1, 1)$ en lugar de $(0, 1)$. Está centrada en cero, lo que facilita el aprendizaje en ciertas arquitecturas.

---

## 3. La Regla de la Cadena

### Por qué es el fundamento de backpropagation

La **regla de la cadena** permite calcular la derivada de una función compuesta. Si $y = f(g(x))$, entonces:

$$\frac{dy}{dx} = \frac{df}{dg} \cdot \frac{dg}{dx}$$

En palabras: la derivada de la función compuesta es el producto de las derivadas de cada función individual, evaluadas en el punto correspondiente.

En una red neuronal, la pérdida $\mathcal{L}$ es el resultado de componer decenas o cientos de funciones en secuencia:

$$\mathcal{L} = f_k(f_{k-1}(\cdots f_2(f_1(\mathbf{x}))\cdots))$$

Para calcular cómo la pérdida cambia respecto a los parámetros de la primera capa, hay que aplicar la regla de la cadena a través de todas las capas. Eso es exactamente lo que hace el **backpropagation** — propaga los gradientes desde la capa de salida hacia la de entrada, multiplicando derivadas en cada paso.

**Ejemplo concreto**: supón que tienes dos capas:
- Capa 1: $h = \text{ReLU}(wx + b)$
- Capa 2: $\hat{y} = \sigma(vh + c)$
- Pérdida: $\mathcal{L} = (\hat{y} - y)^2$

Para actualizar el peso $w$ de la capa 1, necesitas $\frac{\partial \mathcal{L}}{\partial w}$. Por la regla de la cadena:

$$\frac{\partial \mathcal{L}}{\partial w} = \frac{\partial \mathcal{L}}{\partial \hat{y}} \cdot \frac{\partial \hat{y}}{\partial h} \cdot \frac{\partial h}{\partial w}$$

Cada factor es una derivada de una función simple. Backpropagation calcula estas derivadas de atrás hacia adelante de manera eficiente.

```python
import numpy as np

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def d_sigmoid(x):
    s = sigmoid(x)
    return s * (1 - s)    # σ(x)(1 - σ(x))

def relu(x):
    return np.maximum(0, x)

def d_relu(x):
    return (x > 0).astype(float)    # 1 si x > 0, de lo contrario 0

# Verificación numérica de la derivada (diferencia finita central)
# Comparar la derivada analítica con la aproximación numérica
def verificar_derivada(f, df, x, h=1e-5):
    """
    Verifica que la derivada analítica df coincide con la numérica.
    Diferencia finita central: f'(x) ≈ (f(x+h) - f(x-h)) / (2h)
    """
    df_numerico  = (f(x + h) - f(x - h)) / (2 * h)
    df_analitico = df(x)
    error = abs(df_numerico - df_analitico)
    return df_analitico, df_numerico, error

x_prueba = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
print(f"{'x':>5} | {'d_sigmoid analítica':>20} | {'d_sigmoid numérica':>20} | {'error':>12}")
print("-" * 65)
for x in x_prueba:
    analitica, numerica, err = verificar_derivada(sigmoid, d_sigmoid, x)
    print(f"{x:>5.1f} | {analitica:>20.8f} | {numerica:>20.8f} | {err:>12.2e}")
```

---

## 4. Derivadas Parciales y el Gradiente

### Derivadas parciales

Cuando una función depende de múltiples variables, la **derivada parcial** respecto a una variable específica mide cómo cambia la función cuando solo esa variable varía, manteniendo todas las demás constantes.

La notación $\frac{\partial f}{\partial x_i}$ (con $\partial$ en lugar de $d$) indica derivada parcial respecto a $x_i$.

**Ejemplo**: para $f(x_1, x_2) = x_1^2 + 3x_1 x_2 + x_2^2$:

$$\frac{\partial f}{\partial x_1} = 2x_1 + 3x_2 \qquad \text{(tratar } x_2 \text{ como constante)}$$
$$\frac{\partial f}{\partial x_2} = 3x_1 + 2x_2 \qquad \text{(tratar } x_1 \text{ como constante)}$$

### El gradiente

El **gradiente** $\nabla f(\mathbf{x})$ de una función escalar $f: \mathbb{R}^n \to \mathbb{R}$ es el vector que agrupa todas sus derivadas parciales:

$$\nabla f(\mathbf{x}) = \begin{bmatrix} \frac{\partial f}{\partial x_1} \\ \frac{\partial f}{\partial x_2} \\ \vdots \\ \frac{\partial f}{\partial x_n} \end{bmatrix}$$

El gradiente tiene dos propiedades geométricas fundamentales:

1. **Apunta en la dirección de máximo ascenso** de $f$ desde el punto $\mathbf{x}$
2. **Su módulo** $\|\nabla f(\mathbf{x})\|$ indica la magnitud de ese ascenso — qué tan empinada es la pendiente

Para minimizar $f$, hay que moverse en la dirección opuesta al gradiente: $-\nabla f(\mathbf{x})$.

En el contexto de ML, $f$ es la función de pérdida $\mathcal{L}$ y $\mathbf{x}$ son los parámetros del modelo $\boldsymbol{\theta} = [w_1, w_2, \ldots, w_n, b_1, \ldots]$. El gradiente $\nabla_{\boldsymbol{\theta}} \mathcal{L}$ indica cómo ajustar cada parámetro para bajar el error.

---

## 5. El Jacobiano

### Cuando la salida también es un vector

La derivada y el gradiente se aplican a funciones escalares (salida = un número). Pero en ML muchas funciones tienen salidas vectoriales — por ejemplo, la capa softmax convierte un vector en otro vector de probabilidades.

El **Jacobiano** generaliza el gradiente a funciones $\mathbf{f}: \mathbb{R}^n \to \mathbb{R}^m$ (entrada vectorial, salida vectorial):

$$J = \begin{bmatrix} \frac{\partial f_1}{\partial x_1} & \cdots & \frac{\partial f_1}{\partial x_n} \\ \vdots & \ddots & \vdots \\ \frac{\partial f_m}{\partial x_1} & \cdots & \frac{\partial f_m}{\partial x_n} \end{bmatrix} \in \mathbb{R}^{m \times n}$$

El elemento $J_{ij} = \frac{\partial f_i}{\partial x_j}$ mide cómo cambia la $i$-ésima salida cuando varía la $j$-ésima entrada.

En redes neuronales, el Jacobiano aparece en la propagación de gradientes entre capas donde la salida de una capa es la entrada de la siguiente. La regla de la cadena en forma matricial es:

$$\frac{d\mathcal{L}}{d\mathbf{x}} = J^T \cdot \frac{d\mathcal{L}}{d\mathbf{f}}$$

---

## 6. El Hessiano

### La segunda derivada y la curvatura

La **segunda derivada** de una función mide la curvatura — qué tan rápido cambia la pendiente. Para una función de una variable:

- $f''(x) > 0$: la función es convexa (curvatura hacia arriba) — un mínimo local
- $f''(x) < 0$: la función es cóncava (curvatura hacia abajo) — un máximo local
- $f''(x) = 0$: punto de inflexión

Para funciones de múltiples variables, la **Hessiana** $H$ es la matriz de segundas derivadas parciales:

$$H_{ij} = \frac{\partial^2 f}{\partial x_i \partial x_j}$$

La Hessiana es siempre **simétrica** cuando las derivadas segundas son continuas. Sus eigenvalores revelan la geometría de la función cerca de un punto:

- Todos los eigenvalores positivos: mínimo local (función convexa localmente)
- Todos los eigenvalores negativos: máximo local
- Mezcla de positivos y negativos: **punto de silla** — el punto es mínimo en algunas direcciones y máximo en otras

Los puntos de silla son frecuentes en la optimización de redes neuronales profundas. Son tan problemáticos como los mínimos locales en alta dimensión porque el gradiente puede ser cercano a cero en ninguna dirección que sea un mínimo real.

**Aplicación práctica**: la Hessiana aparece en métodos de segundo orden como Newton's method, que usa curvatura junto con el gradiente para dar pasos más precisos. Sin embargo, en redes neuronales con millones de parámetros, almacenar y calcular la Hessiana es computacionalmente imposible.

---

## 7. Descenso por Gradiente y sus Variantes

### El algoritmo base

El **descenso por gradiente** (Gradient Descent, GD) es el algoritmo de optimización central en ML. La idea es moverse iterativamente en la dirección del gradiente negativo para reducir la pérdida:

$$\boldsymbol{\theta}_{t+1} = \boldsymbol{\theta}_t - \alpha \nabla_{\boldsymbol{\theta}} \mathcal{L}(\boldsymbol{\theta}_t)$$

- $\boldsymbol{\theta}_t$: parámetros en la iteración $t$
- $\alpha$: **tasa de aprendizaje** (learning rate) — un hiperparámetro que controla el tamaño del paso
- $\nabla_{\boldsymbol{\theta}} \mathcal{L}$: gradiente de la pérdida — la dirección a evitar

### La importancia de la tasa de aprendizaje

La tasa de aprendizaje $\alpha$ es quizás el hiperparámetro más importante en el entrenamiento de modelos:

**Demasiado grande**: los pasos son tan grandes que el algoritmo salta sobre el mínimo, oscila o diverge. La pérdida no converge — sube y baja caóticamente o simplemente aumenta.

**Demasiado pequeña**: los pasos son tan pequeños que el entrenamiento tarda infinitamente. La pérdida converge, pero hacerlo requeriría ejecutar el algoritmo por días o semanas.

**Correcta**: la pérdida decrece suavemente de iteración en iteración, eventualmente llegando a un mínimo.

No hay una fórmula universal para elegir $\alpha$. En la práctica se usa ensayo y error, graficando la curva de pérdida durante el entrenamiento. Los **schedulers** de learning rate reducen $\alpha$ a lo largo del entrenamiento — al principio pasos grandes, al final pasos finos.

### Variantes según el tamaño del lote

**Batch Gradient Descent**: calcula el gradiente usando todos los ejemplos del dataset. El gradiente es exacto, pero para datasets grandes calcular un solo paso requiere procesar millones de ejemplos — extremadamente lento.

**Stochastic Gradient Descent (SGD)**: usa un solo ejemplo por paso. Muy rápido por iteración, pero el gradiente es muy ruidoso — puede alejarse del mínimo antes de acercarse. El ruido tiene un efecto regularizador que a veces ayuda a escapar de mínimos locales malos.

**Mini-batch Gradient Descent**: el estándar en la práctica. Usa lotes de 32 a 512 ejemplos. Balance óptimo entre exactitud del gradiente y velocidad. Puede paralelizarse eficientemente en GPUs.

```python
import numpy as np

# Implementación completa de mini-batch gradient descent
# para regresión lineal: y = wx + b

np.random.seed(42)
n = 500       # número de ejemplos
X = np.random.randn(n)
y = 3.5 * X + 1.2 + np.random.randn(n) * 0.5   # relación lineal real: w=3.5, b=1.2

# Inicializar parámetros
w, b = 0.0, 0.0
alpha = 0.05       # tasa de aprendizaje
batch_size = 32    # tamaño del mini-lote
n_epochs = 50      # número de pasadas por el dataset

for epoch in range(n_epochs):
    # Mezclar el dataset en cada epoch para evitar sesgos
    indices = np.random.permutation(n)
    X_shuffled = X[indices]
    y_shuffled = y[indices]

    perdida_epoch = 0.0
    # Iterar sobre mini-lotes
    for i in range(0, n, batch_size):
        X_batch = X_shuffled[i:i + batch_size]
        y_batch = y_shuffled[i:i + batch_size]
        m = len(X_batch)

        # Forward pass: predicción
        y_pred = w * X_batch + b

        # Calcular pérdida (MSE = Mean Squared Error)
        residuos = y_pred - y_batch
        perdida = (residuos ** 2).mean()
        perdida_epoch += perdida

        # Backpropagation: gradientes analíticos de MSE respecto a w y b
        grad_w = (2 / m) * np.dot(residuos, X_batch)   # ∂MSE/∂w
        grad_b = (2 / m) * residuos.sum()               # ∂MSE/∂b

        # Actualizar parámetros
        w -= alpha * grad_w
        b -= alpha * grad_b

    if epoch % 10 == 0:
        n_batches = n // batch_size
        print(f"Epoch {epoch:3d} | Pérdida: {perdida_epoch/n_batches:.6f} | w={w:.4f}, b={b:.4f}")

print(f"\nResultado: w={w:.4f} (real=3.5), b={b:.4f} (real=1.2)")
```

### Optimizadores avanzados

El SGD básico tiene problemas: converge lentamente, es sensible a la escala de los gradientes y puede oscilarse. Los **optimizadores adaptativos** mejoran esto:

**Momentum**: acumula la dirección de pasos anteriores, como una bola que gana inercia cuesta abajo. Suaviza oscilaciones y acelera la convergencia en mesetas:

$$\mathbf{v}_{t+1} = \beta \mathbf{v}_t + (1-\beta)\nabla\mathcal{L}$$
$$\boldsymbol{\theta}_{t+1} = \boldsymbol{\theta}_t - \alpha \mathbf{v}_{t+1}$$

El parámetro $\beta$ (típicamente 0.9) controla cuánta "memoria" del pasado se conserva.

**AdaGrad**: adapta la tasa de aprendizaje de cada parámetro según cuánto ese parámetro ha cambiado históricamente. Parámetros que reciben gradientes grandes tienen $\alpha$ efectiva pequeña; los que reciben gradientes pequeños tienen $\alpha$ efectiva grande. Útil con features esparsas.

**RMSProp**: corrige un problema de AdaGrad — la tasa de aprendizaje nunca deja de decrecer. Usa una media móvil exponencial de los gradientes al cuadrado:

$$v_{t+1} = \beta v_t + (1-\beta)(\nabla\mathcal{L})^2$$
$$\boldsymbol{\theta}_{t+1} = \boldsymbol{\theta}_t - \frac{\alpha}{\sqrt{v_{t+1}} + \epsilon}\nabla\mathcal{L}$$

**Adam (Adaptive Moment Estimation)**: combina Momentum y RMSProp. Es el optimizador por defecto en la mayoría de los proyectos modernos de Deep Learning. Mantiene una media móvil del gradiente (momento de primer orden) y del cuadrado del gradiente (momento de segundo orden), y los usa para adaptar la tasa de aprendizaje de cada parámetro:

$$m_{t+1} = \beta_1 m_t + (1-\beta_1)\nabla\mathcal{L} \qquad \text{(primer momento)}$$
$$v_{t+1} = \beta_2 v_t + (1-\beta_2)(\nabla\mathcal{L})^2 \qquad \text{(segundo momento)}$$
$$\hat{m} = \frac{m_{t+1}}{1 - \beta_1^t}, \quad \hat{v} = \frac{v_{t+1}}{1 - \beta_2^t} \qquad \text{(corrección de sesgo)}$$
$$\boldsymbol{\theta}_{t+1} = \boldsymbol{\theta}_t - \frac{\alpha}{\sqrt{\hat{v}} + \epsilon}\hat{m}$$

Los valores por defecto ($\beta_1 = 0.9$, $\beta_2 = 0.999$, $\epsilon = 10^{-8}$) funcionan bien en la mayoría de los casos.

---

## 8. Convexidad

### Funciones convexas y por qué importan

Una función $f$ es **convexa** si para cualquier dos puntos $\mathbf{x}$ y $\mathbf{y}$, el segmento entre $f(\mathbf{x})$ y $f(\mathbf{y})$ está por encima de la curva de $f$:

$$f(\lambda\mathbf{x} + (1-\lambda)\mathbf{y}) \leq \lambda f(\mathbf{x}) + (1-\lambda) f(\mathbf{y}), \quad \lambda \in [0,1]$$

La propiedad clave de una función convexa: **cualquier mínimo local es también mínimo global**. En función convexa, el descenso por gradiente siempre encontrará la solución óptima.

Las funciones de pérdida de muchos modelos clásicos son convexas: regresión lineal (MSE), regresión logística (log-loss), SVM lineal. Esto garantiza que el entrenamiento converge a la solución óptima.

Las redes neuronales profundas, sin embargo, tienen funciones de pérdida **no convexas** con múltiples mínimos locales y puntos de silla. En la práctica esto no es tan problemático como parece: la investigación ha mostrado que en alta dimensión, la mayoría de los mínimos locales tienen pérdidas similares al mínimo global, y el SGD con regularización tiende a encontrar soluciones generalizables.

---

## 9. Condiciones de Optimalidad

### ¿Cuándo encontramos un mínimo?

Para una función de una variable, los candidatos a mínimo son los puntos donde $f'(x) = 0$ (puntos críticos). Sin embargo, $f'(x) = 0$ también ocurre en máximos y puntos de silla.

Para distinguirlos se usa la segunda derivada:
- $f''(x) > 0$: mínimo local
- $f''(x) < 0$: máximo local
- $f''(x) = 0$: información insuficiente (test inconcluso)

Para funciones de múltiples variables:
- $\nabla f(\mathbf{x}) = \mathbf{0}$: punto crítico (condición necesaria de primer orden)
- Si además $H$ (la Hessiana) es definida positiva: mínimo local
- Si $H$ es definida negativa: máximo local
- Si $H$ tiene eigenvalores de ambos signos: punto de silla

### Optimización con restricciones — Multiplicadores de Lagrange

Hasta ahora hemos minimizado funciones sin restricciones. Pero muchos problemas en ML requieren minimizar bajo condiciones: "minimiza el error sujeto a que el vector de pesos tenga norma ≤ 1".

El método de **multiplicadores de Lagrange** convierte un problema restringido en uno sin restricciones. Para minimizar $f(\mathbf{x})$ sujeto a $g(\mathbf{x}) = 0$, se define el Lagrangiano:

$$\mathcal{L}(\mathbf{x}, \lambda) = f(\mathbf{x}) + \lambda g(\mathbf{x})$$

La solución óptima satisface $\nabla_\mathbf{x} \mathcal{L} = 0$ y $g(\mathbf{x}) = 0$.

Las **condiciones KKT (Karush-Kuhn-Tucker)** generalizan los multiplicadores de Lagrange a restricciones de desigualdad ($g(\mathbf{x}) \leq 0$). Son fundamentales en la derivación de las SVMs (Support Vector Machines).

---

## 10. Aproximación de Taylor

### Aproximar funciones complejas con polinomios

La **serie de Taylor** permite aproximar cualquier función lisa alrededor de un punto $a$ usando polinomios:

$$f(x) = f(a) + f'(a)(x-a) + \frac{f''(a)}{2!}(x-a)^2 + \frac{f'''(a)}{3!}(x-a)^3 + \cdots$$

En ML, la aproximación de primer orden (lineal) y segundo orden (cuadrática) son las más relevantes:

**Aproximación lineal** (primer orden):
$$f(x) \approx f(a) + f'(a)(x - a)$$

Esta es exactamente la base del descenso por gradiente: se asume que la función de pérdida es aproximadamente lineal en la vecindad del punto actual, y se da un paso en la dirección del gradiente negativo.

**Aproximación cuadrática** (segundo orden):
$$f(x) \approx f(a) + f'(a)(x-a) + \frac{f''(a)}{2}(x-a)^2$$

Los métodos de optimización de segundo orden (como Newton) usan esta aproximación cuadrática para dar pasos más precisos. El problema es que require calcular la Hessiana.

---

## Resumen — Cálculo y Optimización en ML

| Concepto | Definición | Dónde aparece en ML |
|:---------|:-----------|:-------------------|
| **Derivada** | Tasa de cambio instantánea de una función | Calcular cuánto afecta cada parámetro a la pérdida |
| **Regla de la cadena** | Derivada de función compuesta = producto de derivadas | Backpropagation en redes neuronales |
| **Derivada parcial** | Derivada respecto a una variable, fijando las demás | Ajustar un parámetro a la vez en un modelo multivariable |
| **Gradiente** | Vector de derivadas parciales — apunta al ascenso máximo | Dirección en que moverse para reducir la pérdida |
| **Jacobiano** | Matriz de gradientes para funciones vectoriales | Propagación de gradientes entre capas |
| **Hessiano** | Matriz de segundas derivadas — describe la curvatura | Métodos de segundo orden, análisis de mínimos locales |
| **Gradient Descent** | Moverse iterativamente en $-\nabla\mathcal{L}$ | Entrenamiento de cualquier modelo de ML |
| **Adam** | GD con momentos adaptativos | Optimizador por defecto en Deep Learning |
| **Convexidad** | Los mínimos locales son globales | Garantía de convergencia en modelos clásicos |
| **KKT** | Condiciones de optimalidad con restricciones | Derivación de SVM |

---

## Ejercicios

### Comprensión conceptual

**C1.** ¿Por qué la función de activación sigmoid causa problemas de "gradiente que se desvanece" en redes profundas? Usa la fórmula de su derivada para explicarlo.

**C2.** Explica con el concepto de función convexa por qué la regresión lineal siempre encuentra una solución óptima con gradient descent, pero una red neuronal profunda no garantiza eso.

**C3.** En descenso por gradiente con mini-batches, el gradiente calculado con 32 ejemplos es una estimación ruidosa del gradiente verdadero. ¿Por qué usar un gradiente ruidoso puede ser beneficioso en redes neuronales (pista: piensa en mínimos locales)?

### Ejercicios prácticos

**P1.** Calcula analíticamente el gradiente de $f(w_1, w_2, w_3) = 2w_1^2 + 3w_1w_2 - w_3^2 + 5$ respecto a cada variable. Evalúa en el punto $(1, -1, 2)$.

**P2.** Implementa gradient descent para minimizar la función de Rosenbrock: $f(x,y) = (1-x)^2 + 100(y-x^2)^2$. Es notoriamente difícil de optimizar. Compara el rendimiento con $\alpha = 0.001$, $0.0001$ y $0.00001$. ¿Qué observas?

**P3.** Implementa el optimizador Adam desde cero sobre el mismo problema de regresión lineal del texto. Compara:
- Número de epochs para converger
- Valor final de la pérdida
- Sensibilidad a $\alpha = 0.1$ vs $\alpha = 0.001$
con respecto al SGD básico.

**P4.** Supón una red con dos capas: $z_1 = w_1 x$, $a_1 = \text{ReLU}(z_1)$, $z_2 = w_2 a_1$, $\mathcal{L} = (z_2 - y)^2$. Calcula $\frac{\partial \mathcal{L}}{\partial w_1}$ y $\frac{\partial \mathcal{L}}{\partial w_2}$ usando la regla de la cadena. Con $x=2$, $w_1=1.5$, $w_2=0.8$, $y=3$, calcula numéricamente estas derivadas.

---

## Ver también

- [[algebra-lineal]] — los gradientes son vectores; backpropagation opera sobre matrices
- [[probabilidad]] — las funciones de pérdida (cross-entropy, log-loss) derivan de la probabilidad
- [[redes-neuronales]] — backpropagation aplica la regla de la cadena a través de todas las capas
- [[optimizadores-dl]] — Adam, AdaGrad, RMSProp, Lion — optimizadores en profundidad

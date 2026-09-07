---
tags: [matematicas, algebra-lineal, calculo, probabilidad, estadistica, normas, gradiente, bayes, normalizacion, fundamentos, vectores, matrices]
area: fundamentos-matematicos
tema: "Matemáticas Esenciales para Machine Learning"
subtemas: [vectores, producto-punto, normas, distancias, derivadas, gradiente, descenso-gradiente, probabilidad, bayes, estadistica-descriptiva, normalizacion]
related: [[algebra-lineal], [calculo-optimizacion], [probabilidad], [estadistica]]
created: 2026-05-03
---

# Matemáticas Esenciales para Machine Learning

> El Machine Learning no es magia. Detrás de cada modelo, cada predicción y cada algoritmo hay un conjunto de operaciones matemáticas precisas. Este documento introduce los conceptos matemáticos fundamentales que reaparecen constantemente en ML —con énfasis en la intuición antes que en la formalidad. Para cada área existe un documento más profundo; este es el mapa de partida.

---

## ¿Por qué necesitas matemáticas para ML?

Existe la tentación de usar librerías como scikit-learn o PyTorch "de caja negra" — introducir datos, obtener predicciones, sin entender qué ocurre internamente. Esto es posible hasta cierto punto, pero tiene límites severos:

- Cuando el modelo falla, no sabes por qué ni cómo corregirlo
- No puedes leer papers de investigación ni implementar técnicas nuevas
- No puedes diseñar soluciones a problemas que ninguna librería cubre directamente
- No puedes diagnosticar problemas de entrenamiento (gradientes que desaparecen, divergencia, sobreajuste)

Las matemáticas te dan el **modelo mental** que convierte el ML de una caja negra en un sistema comprensible.

Las cuatro áreas matemática fundamentales en ML son:

| Área | ¿Qué te da en ML? |
|:-----|:-----------------|
| **Álgebra Lineal** | El lenguaje para representar datos y transformaciones |
| **Cálculo** | Cómo aprenden los modelos (gradiente descendente) |
| **Probabilidad** | Cómo razona el modelo bajo incertidumbre |
| **Estadística** | Cómo evaluar si el modelo realmente aprendió algo |

---

## 1. Álgebra Lineal — El Lenguaje de los Datos

### Vectores: la unidad de datos en ML

En Machine Learning, cada ejemplo o muestra de datos se representa como un **vector** — una lista ordenada de números, donde cada número corresponde a una característica (feature) medida.

Por ejemplo, para describir a un vehículo podrías medir:
- Velocidad máxima (km/h)
- Consumo de combustible (L/100km)
- Potencia del motor (HP)
- Peso (kg)

Ese vehículo quedaría representado como el vector $\mathbf{x} = [180, 8.5, 120, 1350]^T$. Este vector vive en un espacio de 4 dimensiones — $\mathbb{R}^4$. Todos los vehículos en tu dataset son puntos en ese mismo espacio.

La notación $\mathbf{x} \in \mathbb{R}^n$ significa "un vector $\mathbf{x}$ con $n$ componentes reales". La $T$ en el superíndice ($^T$) indica que está escrito como columna (transpuesta de una fila).

### Matrices: el dataset completo

Un **dataset** de $m$ ejemplos con $n$ features cada uno es una **matriz** $X \in \mathbb{R}^{m \times n}$ — una tabla rectangular con $m$ filas y $n$ columnas:

- Cada **fila** es un ejemplo (un vector de datos)
- Cada **columna** es un feature (todas las mediciones de esa característica)

Esta representación no es solo una convención de notación — permite aplicar operaciones sobre todos los ejemplos simultáneamente usando álgebra de matrices, lo cual es crucial para la eficiencia computacional.

### El producto punto — la operación central

El **producto punto** entre dos vectores $\mathbf{a}$ y $\mathbf{b}$ de la misma dimensión multiplica componente a componente y suma los resultados:

$$\mathbf{a} \cdot \mathbf{b} = \sum_{i=1}^{n} a_i b_i = a_1 b_1 + a_2 b_2 + \cdots + a_n b_n$$

El resultado es un único número (escalar).

¿Por qué importa tanto? Porque **una neurona artificial es, en esencia, un producto punto seguido de una función de activación**. Dados los pesos $\mathbf{w}$ de la neurona y la entrada $\mathbf{x}$, la activación es:

$$z = \mathbf{w} \cdot \mathbf{x} + b = \sum_{i=1}^{n} w_i x_i + b$$

Cada peso $w_i$ controla cuánta influencia tiene la feature $x_i$ sobre la salida. El sesgo $b$ desplaza el umbral de activación. Todo el poder computacional de las redes neuronales profundas surge de encadenar millones de estas operaciones simples.

**Interpretación geométrica**: el producto punto también es igual a $\|\mathbf{a}\| \cdot \|\mathbf{b}\| \cdot \cos\theta$, donde $\theta$ es el ángulo entre los vectores y $\|\cdot\|$ denota la longitud. Cuando los vectores apuntan en la misma dirección ($\theta = 0°$), el producto punto es máximo. Cuando son perpendiculares ($\theta = 90°$), el producto punto es cero. Esto conecta con la **similitud coseno**, que mide qué tan parecidos son dos vectores independientemente de su longitud — fundamental en búsqueda semántica y sistemas de recomendación.

```python
import numpy as np

# Producto punto: multiplicar elemento a elemento y sumar
a = np.array([1.0, 2.0, 3.0])
b = np.array([4.0, 5.0, 6.0])

producto = a @ b    # equivalente a np.dot(a, b)
print(f"a · b = {producto}")   # 1×4 + 2×5 + 3×6 = 4 + 10 + 18 = 32

# Similitud coseno: producto punto normalizado por las longitudes
cos_similitud = (a @ b) / (np.linalg.norm(a) * np.linalg.norm(b))
print(f"Similitud coseno = {cos_similitud:.4f}")   # si ≈ 1, vectores muy similares
```

### Normas — medir el "tamaño" de un vector

Una **norma** es una forma de medir la magnitud o longitud de un vector. Existen varias, cada una con su propio significado y uso en ML:

**Norma L2 (Euclidiana)**: la longitud geométrica "natural" — la que Pitágoras nos enseñó.

$$\|\mathbf{x}\|_2 = \sqrt{x_1^2 + x_2^2 + \cdots + x_n^2}$$

Aparece en regularización Ridge (penaliza pesos grandes pero raramente los lleva exactamente a cero), en cálculo de distancias euclidianas entre puntos, y en normalización de vectores.

**Norma L1 (Manhattan)**: suma de los valores absolutos de cada componente.

$$\|\mathbf{x}\|_1 = |x_1| + |x_2| + \cdots + |x_n|$$

Aparece en regularización Lasso, que tiene la propiedad de producir soluciones **esparsas** — lleva algunos pesos exactamente a cero, haciendo selección automática de features. Es preferible cuando se sospecha que pocas características son verdaderamente relevantes.

La elección entre L1 y L2 en regularización es una decisión de diseño que depende de cuánta esparsidad se desea en el modelo.

### Distancias — medir la proximidad entre puntos

La **distancia** entre dos puntos en el espacio de features mide su similitud: puntos cercanos son similares, puntos lejanos son distintos. Esto es la base de algoritmos como K-Nearest Neighbors y K-Means.

La **distancia euclidiana** entre $\mathbf{a}$ y $\mathbf{b}$ es la norma L2 de su diferencia:
$$d(\mathbf{a}, \mathbf{b}) = \|\mathbf{a} - \mathbf{b}\|_2 = \sqrt{\sum_i (a_i - b_i)^2}$$

La **distancia de Manhattan** usa la norma L1:
$$d(\mathbf{a}, \mathbf{b}) = \|\mathbf{a} - \mathbf{b}\|_1 = \sum_i |a_i - b_i|$$

La **distancia coseno** mide el ángulo entre vectores, no su longitud. Es ideal para embeddings de texto donde la dirección importa más que la magnitud:
$$d_{\cos}(\mathbf{a}, \mathbf{b}) = 1 - \frac{\mathbf{a} \cdot \mathbf{b}}{\|\mathbf{a}\|_2 \cdot \|\mathbf{b}\|_2}$$

Un valor de 0 indica vectores idénticos en dirección; cercano a 1 indica muy distintos.

> [!important] Cuándo usar cada distancia
> Para **datos tabulares numéricos** (precios, edades, cantidades): distancia euclidiana, siempre tras normalizar los features.
> Para **embeddings de texto o imágenes**: distancia coseno, porque solo importa la dirección semántica, no la magnitud del vector.
> Para **features con outliers o escalas muy distintas**: distancia Manhattan, más robusta a valores extremos.

---

## 2. Cálculo — Cómo Aprenden los Modelos

### La derivada: medir cómo cambia algo

La **derivada** de una función $f$ en un punto $x$ mide cómo cambia el valor de la función cuando $x$ cambia infinitesimalmente. Formalmente:

$$f'(x) = \lim_{h \to 0} \frac{f(x+h) - f(x)}{h}$$

Intuitivamente: si aumentas $x$ en una pequeña cantidad $\Delta x$, ¿cuánto aumenta $f(x)$? La derivada responde esa pregunta.

Geométricamente, $f'(x)$ es la **pendiente de la tangente** a la curva de $f$ en el punto $x$. Una pendiente positiva significa que la función crece en ese punto; negativa, que decrece; cero, que hay un mínimo o máximo local.

**Derivadas importantes en ML**:

| Función | Derivada | Dónde aparece |
|:--------|:---------|:-------------|
| $f(x) = x^n$ | $f'(x) = nx^{n-1}$ | Polinomios |
| $f(x) = e^x$ | $f'(x) = e^x$ | Función exponencial |
| $f(x) = \ln(x)$ | $f'(x) = 1/x$ | Funciones de pérdida (log-loss) |
| $\sigma(x) = \frac{1}{1+e^{-x}}$ | $\sigma'(x) = \sigma(x)(1-\sigma(x))$ | Activación sigmoid |
| $\text{ReLU}(x) = \max(0,x)$ | $1$ si $x>0$, $0$ si $x<0$ | Activación en capas ocultas |

### La regla de la cadena — el fundamento de backpropagation

Cuando una función es composición de otras funciones, su derivada se calcula con la **regla de la cadena**:

$$\frac{d}{dx}[f(g(x))] = f'(g(x)) \cdot g'(x)$$

En palabras: la derivada de una función compuesta es el producto de las derivadas de cada función individual.

Esto es exactamente lo que hace el **backpropagation** en redes neuronales — propagar los gradientes hacia atrás a través de todas las capas aplicando la regla de la cadena repetidamente. Si la red tiene capas $L_1, L_2, \ldots, L_k$ en secuencia, el gradiente de la pérdida respecto a los parámetros de $L_1$ se calcula multiplicando los gradientes de todas las capas subsecuentes.

### El gradiente — generalizar la derivada a múltiples dimensiones

Cuando una función depende de múltiples variables — como la función de pérdida de un modelo con millones de parámetros — necesitamos el concepto de **gradiente**.

El **gradiente** $\nabla f(\mathbf{x})$ de una función $f: \mathbb{R}^n \to \mathbb{R}$ es un vector que contiene las **derivadas parciales** respecto a cada variable:

$$\nabla f(\mathbf{x}) = \begin{bmatrix} \frac{\partial f}{\partial x_1} \\ \frac{\partial f}{\partial x_2} \\ \vdots \\ \frac{\partial f}{\partial x_n} \end{bmatrix}$$

La derivada parcial $\frac{\partial f}{\partial x_i}$ mide cómo cambia $f$ cuando solo varía $x_i$, manteniendo todas las demás variables constantes.

**Propiedad fundamental del gradiente**: apunta en la dirección de **máximo ascenso** de la función. Si quieres minimizar $f$, debes moverte en la dirección opuesta: $-\nabla f(\mathbf{x})$.

### Descenso por gradiente — el motor del aprendizaje

El **descenso por gradiente** (gradient descent) es el algoritmo que actualiza los parámetros de un modelo iterativamente para minimizar la función de pérdida $\mathcal{L}$:

$$\boldsymbol{\theta}_{t+1} = \boldsymbol{\theta}_t - \alpha \nabla_{\boldsymbol{\theta}} \mathcal{L}(\boldsymbol{\theta}_t)$$

Donde:
- $\boldsymbol{\theta}$: vector de todos los parámetros del modelo (pesos y sesgos)
- $t$: número de la iteración actual
- $\alpha$ (alpha): **tasa de aprendizaje** (learning rate) — controla el tamaño de cada paso
- $\nabla_{\boldsymbol{\theta}} \mathcal{L}$: gradiente de la pérdida respecto a los parámetros

La intuición es simple: imagina estar en una montaña con niebla densa (no puedes ver la cima ni el valle). Para descender, en cada paso miras la pendiente bajo tus pies y das un paso en la dirección que desciende más rápido. Eventualmente llegas a un valle — un mínimo local de la función.

**La tasa de aprendizaje $\alpha$ es crítica**: demasiado grande y los pasos saltan sobre el mínimo (divergencia); demasiado pequeño y el entrenamiento tarda eternamente. Elegir $\alpha$ apropiado es uno de los aspectos más delicados del entrenamiento en ML.

```python
import numpy as np

# Descenso por gradiente para minimizar f(w) = (w - 3)²
# El mínimo está en w = 3, con f(3) = 0
# La derivada es f'(w) = 2(w - 3)

def f(w):
    return (w - 3) ** 2

def gradiente_f(w):
    return 2 * (w - 3)

w = 10.0       # punto de inicio (lejos del mínimo)
alpha = 0.1    # tasa de aprendizaje

print(f"{'Iteración':>10} | {'w':>8} | {'f(w)':>10}")
print("-" * 35)
for i in range(20):
    grad = gradiente_f(w)         # pendiente en el punto actual
    w = w - alpha * grad          # dar un paso cuesta abajo
    if i % 4 == 0:
        print(f"{i+1:>10} | {w:>8.4f} | {f(w):>10.6f}")

print(f"\nResultado final: w = {w:.6f}  (esperado: 3.0)")
```

**Variantes del descenso por gradiente**:

*Batch Gradient Descent*: usa todos los ejemplos del dataset para calcular el gradiente en cada paso. Exacto pero lento para datasets grandes.

*Stochastic Gradient Descent (SGD)*: usa un solo ejemplo por paso. Ruidoso pero mucho más rápido.

*Mini-batch Gradient Descent*: usa un lote pequeño (32-512 ejemplos). El estándar en práctica — balance entre velocidad y estabilidad.

---

## 3. Probabilidad — Razonar bajo Incertidumbre

### ¿Por qué ML es probabilístico?

Un modelo de ML no da respuestas absolutas — da **probabilidades**. Un clasificador de imágenes médicas no dice "este tumor es maligno". Dice "hay un 87% de probabilidad de que sea maligno". Esta distinción es crucial en la práctica: permite cuantificar la incertidumbre y tomar mejores decisiones.

La razón de esta incertidumbre es fundamental: los datos reales son ruidosos e incompletos. Dos pacientes con características casi idénticas pueden tener diagnósticos distintos. El modelo captura esa variabilidad en forma de distribuciones de probabilidad.

### Probabilidad básica

Una **probabilidad** $P(A)$ es un número entre 0 y 1 que mide cuán probable es que ocurra el evento $A$:
- $P(A) = 0$: el evento nunca ocurre
- $P(A) = 1$: el evento siempre ocurre
- $P(A) = 0.7$: el evento ocurre el 70% de las veces

La **probabilidad condicional** $P(A|B)$ mide la probabilidad de $A$ dado que ya sabemos que $B$ ocurrió:

$$P(A|B) = \frac{P(A \cap B)}{P(B)}$$

Esto es fundamental: en ML, lo que queremos calcular es casi siempre una probabilidad condicional. Por ejemplo, la probabilidad de que un email sea spam *dado que* contiene la palabra "gratis" y tiene 5 signos de exclamación.

### El Teorema de Bayes

El **Teorema de Bayes** es uno de los resultados más poderosos y frecuentes en ML. Permite invertir una probabilidad condicional — calcular $P(\text{causa}|\text{efecto})$ cuando conocemos $P(\text{efecto}|\text{causa})$:

$$P(A|B) = \frac{P(B|A) \cdot P(A)}{P(B)}$$

En el contexto de ML, los términos tienen nombres con significado conceptual:

$$\underbrace{P(\theta|X)}_{\text{posterior}} = \frac{\underbrace{P(X|\theta)}_{\text{likelihood}} \cdot \underbrace{P(\theta)}_{\text{prior}}}{\underbrace{P(X)}_{\text{evidencia}}}$$

- **Prior** $P(\theta)$: lo que creemos sobre los parámetros antes de ver los datos
- **Likelihood** $P(X|\theta)$: qué tan bien explican los datos si los parámetros son $\theta$
- **Posterior** $P(\theta|X)$: nuestra creencia actualizada sobre los parámetros después de ver los datos

Este marco permite actualizar creencias a medida que llegan nuevos datos — el fundamento del aprendizaje bayesiano.

**Ejemplo concreto**: clasificador de spam

Supongamos que el 20% de los correos en general son spam. Cuando un correo contiene la palabra "gratis", queremos saber qué probabilidad hay de que sea spam:

- $P(\text{spam}) = 0.20$ — el 20% de los correos son spam (prior)
- $P(\text{"gratis"}|\text{spam}) = 0.85$ — el 85% del spam contiene "gratis"
- $P(\text{"gratis"}|\text{no spam}) = 0.05$ — solo el 5% del correo legítimo tiene "gratis"

Calculamos $P(\text{"gratis"})$ por la regla de probabilidad total:
$$P(\text{"gratis"}) = 0.85 \times 0.20 + 0.05 \times 0.80 = 0.17 + 0.04 = 0.21$$

Aplicando Bayes:
$$P(\text{spam}|\text{"gratis"}) = \frac{0.85 \times 0.20}{0.21} = \frac{0.17}{0.21} \approx 0.81$$

Con una sola palabra, la probabilidad de spam subió del 20% al 81%. Aplicar Bayes para cada palabra nueva permite construir clasificadores de spam eficaces.

```python
import numpy as np

def actualizar_bayes(p_spam_prior, p_palabra_dado_spam, p_palabra_dado_no_spam):
    """
    Aplica Bayes: dado que vimos una palabra, actualiza la probabilidad de spam.
    """
    p_no_spam = 1 - p_spam_prior
    # Probabilidad total de ver la palabra
    p_palabra = p_palabra_dado_spam * p_spam_prior + p_palabra_dado_no_spam * p_no_spam
    # Teorema de Bayes
    p_spam_dado_palabra = (p_palabra_dado_spam * p_spam_prior) / p_palabra
    return p_spam_dado_palabra

# Palabras y sus probabilidades en spam vs correo legítimo
palabras = [
    ("gratis",   0.85, 0.05),
    ("dinero",   0.70, 0.10),
    ("urgente",  0.60, 0.15),
]

p_spam = 0.20   # probabilidad a priori
print(f"Probabilidad inicial de spam: {p_spam:.2f}")

for palabra, p_spam_w, p_ham_w in palabras:
    p_spam = actualizar_bayes(p_spam, p_spam_w, p_ham_w)
    print(f"Después de ver '{palabra}': P(spam) = {p_spam:.4f}")
```

### Distribuciones de probabilidad

Una **distribución de probabilidad** describe el comportamiento aleatorio de una variable — qué valores puede tomar y con qué probabilidad.

**Distribución Normal (Gaussiana)**: la distribución más importante en estadística y ML. Tiene forma de campana, simétrica alrededor de la media $\mu$, con dispersión controlada por la desviación estándar $\sigma$:

$$f(x) = \frac{1}{\sigma\sqrt{2\pi}} e^{-\frac{1}{2}\left(\frac{x-\mu}{\sigma}\right)^2}$$

Aparece en ML en: la distribución del error en regresión lineal, los pesos inicializados de redes neuronales, el ruido en el espacio latente de las VAEs, y como aproximación a muchas distribuciones reales por el Teorema Central del Límite.

**Distribución de Bernoulli**: para variables con solo dos resultados (0 o 1), con probabilidad $p$ de éxito. El fundamento de la clasificación binaria.

**Distribución Categórica**: generalización de Bernoulli a más de dos categorías. La función softmax convierte las salidas de una red neuronal en una distribución categórica válida.

**Distribución de Poisson**: modela conteos — número de eventos en un intervalo de tiempo. Aparece en recomendación y modelado de actividad de usuarios.

---

## 4. Estadística Descriptiva — Entender los Datos

### La exploración previa es obligatoria

Antes de entrenar cualquier modelo de ML, es imprescindible entender los datos. Esto no es opcional — modelos entrenados sobre datos mal entendidos producen predicciones erróneas, sesgadas o directamente inútiles. La estadística descriptiva es el conjunto de herramientas para ese entendimiento.

### Medidas de tendencia central

**Media aritmética**: el promedio — la suma de todos los valores dividida entre cuántos hay.

$$\bar{x} = \frac{1}{n} \sum_{i=1}^{n} x_i$$

Es sensible a valores extremos (**outliers**). Si los ingresos de 9 personas son de $30,000 y una décima persona gana $1,000,000, la media es de $127,000 — un valor que no representa a nadie.

**Mediana**: el valor que divide el conjunto en dos mitades iguales. No se ve afectada por outliers. En el ejemplo anterior, la mediana es $30,000 — mucho más representativa.

**Moda**: el valor que aparece con mayor frecuencia. Útil para variables categóricas.

La elección entre media y mediana como representación central del dato depende de si hay outliers. En ML, para imputar valores faltantes, la mediana es generalmente más robusta.

### Medidas de dispersión

**Varianza**: mide qué tan dispersos están los datos alrededor de la media.

$$\text{Var}(X) = \frac{1}{n} \sum_{i=1}^{n} (x_i - \bar{x})^2$$

Está en unidades al cuadrado respecto a los datos originales.

**Desviación estándar**: raíz cuadrada de la varianza — mismo significado pero en las mismas unidades que los datos.

$$\sigma = \sqrt{\text{Var}(X)}$$

Un valor de $\sigma = 15$ en notas de un examen dice que la mayoría de estudiantes está dentro de $\pm 15$ puntos de la media.

**Rango intercuartil (IQR)**: diferencia entre el percentil 75 (Q3) y el percentil 25 (Q1). Es una medida robusta de dispersión que no se ve afectada por outliers.

$$\text{IQR} = Q3 - Q1$$

Se usa para detectar outliers: un valor está fuera del rango normal si es menor a $Q1 - 1.5 \times \text{IQR}$ o mayor a $Q3 + 1.5 \times \text{IQR}$.

### Asimetría y forma de la distribución

La **asimetría** (skewness) mide si la distribución tiene una cola más larga hacia un lado:

- Asimetría positiva (cola derecha): la mediana < media. Típico en ingresos, precios de propiedades, conteos.
- Asimetría negativa (cola izquierda): la mediana > media. Menos común.
- Asimetría ≈ 0: distribución aproximadamente simétrica.

En ML, conocer la asimetría de los datos es importante porque muchos algoritmos asumen distribuciones aproximadamente normales. Datos muy sesgados pueden requerir transformaciones (logarítmica, raíz cuadrada) antes del modelado.

```python
import numpy as np
from scipy import stats

# Conjunto de datos con outlier
datos = np.array([58, 62, 65, 67, 70, 72, 75, 78, 81, 150])  # 150 es atípico

media    = datos.mean()
mediana  = np.median(datos)
varianza = datos.var()
std      = datos.std()
q1, q3   = np.percentile(datos, [25, 75])
iqr      = q3 - q1
asimetria = stats.skew(datos)

print(f"Media    : {media:.2f}")
print(f"Mediana  : {mediana:.2f}")
print(f"Varianza : {varianza:.2f}")
print(f"Std      : {std:.2f}")
print(f"IQR      : {iqr:.2f}")
print(f"Asimetría: {asimetria:.4f}")

# Detectar outliers con IQR
limite_inferior = q1 - 1.5 * iqr
limite_superior = q3 + 1.5 * iqr
outliers = datos[(datos < limite_inferior) | (datos > limite_superior)]
print(f"\nOutliers detectados: {outliers}")  # [150]
```

---

## 5. Normalización — Poner Todo en la Misma Escala

### ¿Por qué es necesaria?

Los features en un dataset raramente están en la misma escala. Considera un dataset de propiedades inmobiliarias con features como:
- Superficie: 50 a 500 m²
- Número de habitaciones: 1 a 6
- Distancia al centro: 0 a 50 km
- Precio del metro cuadrado: 1,000 a 20,000 pesos

Sin normalización, algoritmos basados en distancias (como K-Nearest Neighbors) estarán completamente dominados por el precio, que tiene valores miles de veces mayores que los otros features. El número de habitaciones prácticamente no influirá aunque sea relevante.

El descenso por gradiente también se ve afectado: cuando los features tienen escalas muy distintas, la superficie de pérdida tiene una forma alargada y el gradiente oscila, ralentizando enormemente la convergencia.

### Estandarización (Z-score normalization)

Transforma cada feature para que tenga **media 0 y desviación estándar 1**:

$$z_i = \frac{x_i - \mu}{\sigma}$$

Donde $\mu$ es la media de ese feature y $\sigma$ su desviación estándar. El resultado se interpreta como "cuántas desviaciones estándar está este valor por encima o debajo de la media".

Es la normalización más común y funciona bien cuando los datos siguen una distribución aproximadamente normal. No garantiza que los valores estén en ningún rango específico.

### Normalización Min-Max

Transforma cada feature al rango $[0, 1]$ (o cualquier otro rango fijo):

$$x'_i = \frac{x_i - x_{\min}}{x_{\max} - x_{\min}}$$

Es útil cuando se conocen los límites teóricos del feature (como los valores de pixeles en imágenes, que van de 0 a 255 → se dividen entre 255). Muy sensible a outliers: un único valor extremo puede comprimir todos los demás valores hacia un extremo del rango.

### Normalización robusta

Usa la mediana y el IQR en lugar de media y desviación estándar:

$$x'_i = \frac{x_i - \text{mediana}}{\text{IQR}}$$

Al estar basada en estadísticos robustos, no se ve afectada por outliers. Adecuada cuando los datos tienen muchos valores extremos.

> [!warning] Error crítico: contaminar el test con el train
> Los parámetros de normalización (media, std, mínimo, máximo) deben calcularse **solo con los datos de entrenamiento** y luego aplicarse a los datos de validación y prueba. Si se calculan sobre todo el dataset, los datos de prueba "filtran" información al entrenamiento, produciendo evaluaciones optimistas que no se sostendrán en producción.

```python
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
import numpy as np

# Dataset con features en escalas muy distintas
X_train = np.array([
    [90,   2, 15000],    # superficie, habitaciones, precio/m²
    [120,  3, 18000],
    [50,   1, 12000],
    [200,  5, 25000],
])
X_test = np.array([
    [75,   2, 14000],
])

# Estandarización
scaler = StandardScaler()
# fit_transform: aprende media/std de train Y transforma train
X_train_std = scaler.fit_transform(X_train)
# transform: aplica los mismos parámetros al test (NO refitear)
X_test_std  = scaler.transform(X_test)

print("Train estandarizado:")
print(X_train_std.round(3))
print(f"\nMedia de cada columna después: {X_train_std.mean(axis=0).round(6)}")  # ≈ 0
print(f"Std de cada columna después:   {X_train_std.std(axis=0).round(6)}")    # ≈ 1
```

---

## Resumen — El mapa matemático del ML

Cada etapa de un proyecto de ML usa una rama matemática diferente:

| Etapa del proyecto | Matemática usada |
|:-------------------|:----------------|
| Representar los datos | Álgebra lineal (vectores y matrices) |
| Explorar y entender los datos | Estadística descriptiva |
| Preparar los datos (normalizar, limpiar) | Estadística + álgebra lineal |
| Diseñar la función de pérdida | Probabilidad (MLE, cross-entropy) |
| Entrenar el modelo | Cálculo (gradiente, backpropagation) |
| Evaluar el modelo | Estadística (t-tests, intervalos de confianza) |
| Hacer predicciones | Álgebra lineal (multiplicación matricial) |

Ninguna de estas áreas puede saltarse — cada una resuelve un problema específico que las otras no resuelven.

---

## Ejercicios

### Comprensión conceptual

**C1.** El producto punto entre dos vectores es cero. ¿Qué significa esto geométricamente? Da un ejemplo de dos vectores ortogonales en $\mathbb{R}^2$ y verifica que su producto punto es cero.

**C2.** ¿Por qué la normalización es necesaria antes de usar K-Nearest Neighbors pero no antes de usar árboles de decisión? Piensa en cómo opera cada algoritmo.

**C3.** Explica con tus palabras por qué la mediana es más robusta que la media ante outliers. ¿En qué tipo de variable del mundo real elegiría siempre usar la mediana?

**C4.** Si la tasa de aprendizaje en gradient descent es demasiado grande, ¿qué ocurre? ¿Y si es demasiado pequeña? ¿Cómo lo detectarías en práctica?

### Ejercicios prácticos

**P1.** Calcula a mano (sin computadora) los siguientes productos punto:
- $[1, 0, 1] \cdot [0, 1, 1]$
- $[2, -1, 3] \cdot [1, 4, 0]$
- ¿Cuál de los dos pares de vectores tiene mayor similitud coseno?

**P2.** Dado el dataset `[3, 7, 7, 19, 2, 8, 4, 21, 6, 9, 200]`:
- Calcula la media, mediana, desviación estándar e IQR
- Detecta los outliers usando la regla IQR
- ¿Cuál de las dos medidas de tendencia central reportarías? ¿Por qué?

**P3.** Implementa gradient descent para minimizar $f(w_1, w_2) = (w_1 - 2)^2 + (w_2 + 3)^2$. Los gradientes son $\frac{\partial f}{\partial w_1} = 2(w_1 - 2)$ y $\frac{\partial f}{\partial w_2} = 2(w_2 + 3)$. Parte de $(w_1, w_2) = (10, 10)$ con $\alpha = 0.1$.

**P4.** Usando el Teorema de Bayes y los siguientes datos: una prueba médica tiene sensibilidad del 95% (detecta la enfermedad cuando existe) y especificidad del 90% (da negativo cuando no hay enfermedad). La prevalencia de la enfermedad en la población es del 1%. Una persona da positivo en la prueba — ¿cuál es la probabilidad real de que tenga la enfermedad?

---

## Ver también

- [[algebra-lineal]] — matrices, SVD, eigenvalores, PCA — álgebra lineal completa
- [[calculo-optimizacion]] — derivadas de funciones matriciales, Jacobiano, Hessiano, métodos de optimización avanzados
- [[probabilidad]] — distribuciones, cadenas de Markov, procesos estocásticos
- [[estadistica]] — estimación, intervalos de confianza, pruebas de hipótesis

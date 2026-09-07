---
tags: [machine-learning, fundamentos-ml, bias-varianza, overfitting, regularizacion, cross-validation, maldicion-dimensionalidad, NFL, fundamentos]
area: machine-learning-clasico
tema: "Fundamentos de Machine Learning"
subtemas: [paradigmas-ml, bias-varianza, overfitting, underfitting, regularizacion-L1-L2, elasticnet, cross-validation, train-test-split, maldicion-dimensionalidad, no-free-lunch]
related: [[que-es-ia-ml-nlp], [probabilidad], [estadistica], [modelos-supervisados], [metricas-evaluacion]]
created: 2026-05-03
---

# Fundamentos de Machine Learning

> Antes de construir cualquier modelo, existen conceptos conceptuales que determinan si ese modelo funcionará, generalizará y será útil en producción. Este documento cubre los principios que rigen el comportamiento de todo algoritmo de ML — independientemente de si usas regresión lineal o una red neuronal con miles de millones de parámetros.

---

## 1. ¿Qué Aprende un Modelo de Machine Learning?

### La tarea de aprendizaje

Dado un conjunto de ejemplos $\{(\mathbf{x}_1, y_1), (\mathbf{x}_2, y_2), \ldots, (\mathbf{x}_n, y_n)\}$ donde $\mathbf{x}_i$ son los features y $y_i$ las etiquetas, un modelo de ML busca aprender una función:

$$f: \mathbf{x} \mapsto \hat{y}$$

que aproxime la relación real entre features y etiquetas. Esta función nunca es perfecta — los datos tienen ruido, hay información que no captamos, y el mundo es inherentemente no determinista.

El objetivo real no es memorizar los datos de entrenamiento. Es **generalizar**: que la función aprendida funcione bien sobre ejemplos nuevos que el modelo nunca ha visto. Este es el problema central de todo ML.

### Los tres tipos de error

El error total de un modelo puede descomponerse conceptualmente en tres partes:

**Error de sesgo (bias)**: el error que viene de las suposiciones incorrectas del modelo sobre la estructura de los datos. Un modelo demasiado simple que intenta aprender una relación compleja tendrá alto sesgo — sus predicciones serán sistemáticamente incorrectas.

**Error de varianza**: el error que viene de la sensibilidad excesiva a las fluctuaciones en los datos de entrenamiento. Un modelo demasiado complejo "memoriza" el ruido del conjunto de entrenamiento — sus predicciones varían mucho si cambias los datos.

**Error irreducible**: el ruido intrínseco de los datos — variabilidad que no puede capturarse con ningún modelo, sin importar cuán bueno sea. Es el límite inferior del error.

---

## 2. El Dilema Sesgo-Varianza

### La tensión fundamental

El **dilema sesgo-varianza** (bias-variance tradeoff) es la tensión fundamental en ML: reducir el sesgo tiende a aumentar la varianza y viceversa. No es posible minimizar ambos simultáneamente.

Matemáticamente, para un punto de prueba $\mathbf{x}$:

$$\mathbb{E}[(y - \hat{f}(\mathbf{x}))^2] = \underbrace{(\text{Sesgo}[\hat{f}(\mathbf{x})])^2}_{\text{sesgo al cuadrado}} + \underbrace{\text{Var}[\hat{f}(\mathbf{x})]}_{\text{varianza}} + \underbrace{\sigma^2}_{\text{irreducible}}$$

El error esperado de predicción es la suma de estos tres términos.

### Underfitting: demasiado sesgo

Un modelo que **subajusta** (underfitting) es demasiado simple para capturar la estructura de los datos. Sus síntomas son:

- Error alto tanto en entrenamiento como en validación
- Las predicciones son sistemáticamente incorrectas, no aleatorias
- Agregar más datos de entrenamiento no ayuda significativamente

Ejemplo: intentar ajustar una relación cuadrática con un modelo lineal. Sin importar cuántos datos tengas, una línea recta nunca capturará una parábola.

### Overfitting: demasiada varianza

Un modelo que **sobreajusta** (overfitting) es demasiado complejo — aprende los patrones del conjunto de entrenamiento incluyendo el ruido. Sus síntomas son:

- Error muy bajo en entrenamiento, error alto en validación/prueba
- Pequeños cambios en los datos de entrenamiento cambian mucho el modelo
- El rendimiento empeora en producción respecto a lo que predijeron los experimentos

Ejemplo: un árbol de decisión sin profundidad máxima que crea una regla para cada ejemplo de entrenamiento — perfectamente preciso en entrenamiento, completamente inútil en datos nuevos.

### Encontrando el equilibrio

El equilibrio óptimo depende del problema y de los datos disponibles. En la práctica, se busca ese equilibrio mediante:

- **Complejidad del modelo**: más parámetros → más varianza, menos sesgo
- **Cantidad de datos**: más datos reducen la varianza sin aumentar el sesgo
- **Regularización**: penaliza la complejidad, reduciendo varianza a costa de algo de sesgo
- **Validación cruzada**: mide directamente cuánto generaliza el modelo

```python
import numpy as np
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

np.random.seed(42)
# Datos reales: relación cuadrática con ruido
X = np.linspace(-3, 3, 50).reshape(-1, 1)
y = 2 * X.ravel()**2 - X.ravel() + 1 + np.random.randn(50) * 2

# Separar en train (70%) y test (30%)
n_train = 35
X_train, X_test = X[:n_train], X[n_train:]
y_train, y_test = y[:n_train], y[n_train:]

print(f"{'Grado':>6} | {'Error train':>12} | {'Error test':>12} | {'Diagnóstico'}")
print("-" * 60)
for grado in [1, 2, 5, 10, 15]:
    poly = PolynomialFeatures(degree=grado)
    X_p_train = poly.fit_transform(X_train)
    X_p_test  = poly.transform(X_test)

    modelo = LinearRegression().fit(X_p_train, y_train)

    err_train = mean_squared_error(y_train, modelo.predict(X_p_train))
    err_test  = mean_squared_error(y_test,  modelo.predict(X_p_test))

    if err_train > 10 and err_test > 10:
        diag = "Underfitting (sesgo alto)"
    elif err_train < 1 and err_test > 15:
        diag = "Overfitting (varianza alta)"
    else:
        diag = "Buen balance"

    print(f"{grado:>6} | {err_train:>12.3f} | {err_test:>12.3f} | {diag}")
```

---

## 3. Regularización

### ¿Qué es regularización?

La **regularización** es cualquier técnica que modifica el proceso de aprendizaje para reducir el overfitting, típicamente añadiendo una penalización por complejidad a la función de pérdida:

$$\mathcal{L}_{\text{regularizada}} = \mathcal{L}_{\text{original}} + \lambda \cdot \Omega(\boldsymbol{\theta})$$

Donde $\Omega(\boldsymbol{\theta})$ es el término de regularización que penaliza ciertos tipos de parámetros, y $\lambda > 0$ (llamado **lambda** o **alpha** según el contexto) controla la fuerza de la penalización.

La idea central: al obligar al modelo a mantener sus parámetros pequeños o esparcidos, limitamos cuán compleja puede ser la función que aprende, reduciendo su tendencia a memorizar ruido.

### Regularización L2 — Ridge

La regularización L2 añade la suma de los cuadrados de los parámetros:

$$\mathcal{L}_{\text{Ridge}} = \mathcal{L} + \lambda \sum_{j} \theta_j^2 = \mathcal{L} + \lambda \|\boldsymbol{\theta}\|_2^2$$

**Efecto**: penaliza parámetros grandes pero raramente los lleva exactamente a cero. Reduce la magnitud de todos los pesos de manera proporcional. Es apropiada cuando se cree que todos los features son relevantes pero sus efectos son pequeños.

**Interpretación bayesiana**: usar L2 es equivalente a asumir un prior Gaussiano centrado en cero sobre los parámetros — es decir, esperamos que los pesos sean pequeños.

### Regularización L1 — Lasso

La regularización L1 añade la suma de los valores absolutos:

$$\mathcal{L}_{\text{Lasso}} = \mathcal{L} + \lambda \sum_{j} |\theta_j|= \mathcal{L} + \lambda \|\boldsymbol{\theta}\|_1$$

**Efecto**: produce soluciones **esparsas** — lleva muchos parámetros exactamente a cero. Esto equivale a selección automática de features: el modelo descarta las variables menos relevantes.

La razón geométrica de la esparsidad: la norma L1 tiene esquinas en los ejes de coordenadas. La solución óptima tiende a coincidir con esas esquinas, donde algunos parámetros son exactamente cero.

**Interpretación bayesiana**: L1 corresponde a un prior Laplaciano (de doble exponencial) sobre los parámetros.

### ElasticNet — combinación de ambas

ElasticNet combina L1 y L2 linealmente:

$$\mathcal{L}_{\text{ElasticNet}} = \mathcal{L} + \lambda_1 \|\boldsymbol{\theta}\|_1 + \lambda_2 \|\boldsymbol{\theta}\|_2^2$$

Retiene la selección de features de Lasso pero es más estable numéricamente cuando los features están correlacionados entre sí. Es la regularización por defecto en muchas situaciones prácticas.

| Regularización | Penalización | Efecto en pesos | Cuándo usarla |
|:--------------|:------------|:----------------|:-------------|
| **Ridge (L2)** | $\sum \theta_j^2$ | Pequeños, raramente cero | Todos los features son relevantes |
| **Lasso (L1)** | $\sum\|\theta_j\|$ | Muchos exactamente cero | Selección automática de features |
| **ElasticNet** | L1 + L2 | Mezcla de ambos | Features correlacionados |

```python
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.datasets import make_regression
import numpy as np

# Dataset con 20 features pero solo 5 son relevantes
X, y, coef_real = make_regression(
    n_samples=100, n_features=20, n_informative=5,
    noise=10, random_state=42, coef=True
)

# Comparar los coeficientes aprendidos por cada regularización
modelos = {
    'Ridge':      Ridge(alpha=1.0),
    'Lasso':      Lasso(alpha=1.0),
    'ElasticNet': ElasticNet(alpha=1.0, l1_ratio=0.5),
}

print(f"{'Modelo':>12} | {'No. coef=0':>10} | {'MSE train':>10}")
print("-" * 40)
for nombre, modelo in modelos.items():
    modelo.fit(X, y)
    n_cero = (np.abs(modelo.coef_) < 1e-4).sum()
    from sklearn.metrics import mean_squared_error
    mse = mean_squared_error(y, modelo.predict(X))
    print(f"{nombre:>12} | {n_cero:>10} | {mse:>10.3f}")

# Lasso debería poner a cero los 15 features irrelevantes
```

---

## 4. Validación Cruzada

### El problema de la evaluación honesta

Para evaluar si un modelo generaliza bien, necesitamos medirlo en datos que no usó durante el entrenamiento. Si evaluamos en los mismos datos de entrenamiento, obtendremos una estimación demasiado optimista — el modelo ya "vio" esos datos.

La solución directa es separar un conjunto de **prueba** (test set) y no tocarlo hasta la evaluación final. Pero esto desperdicia datos que podrían usarse para entrenamiento, y es especialmente problemático con datasets pequeños.

La **validación cruzada** (cross-validation) resuelve este dilema usando los datos de manera más eficiente.

### K-Fold Cross-Validation

En la validación cruzada de $k$ particiones (**k-fold**):

1. Se divide el dataset en $k$ partes iguales llamadas **folds**
2. Se realizan $k$ experimentos: en cada uno, se usa un fold diferente como validación y los $k-1$ restantes como entrenamiento
3. Se promedian los $k$ scores de validación para obtener una estimación del rendimiento real

Esta técnica garantiza que cada ejemplo sea usado exactamente una vez para validación y $k-1$ veces para entrenamiento. Con $k = 5$ o $k = 10$ es el estándar en ML.

**K-fold estratificado**: en clasificación, garantiza que cada fold tenga la misma proporción de clases que el dataset completo. Crucial cuando hay clases desbalanceadas — si hay solo el 5% de ejemplos positivos y uno de los folds no tiene ninguno, la evaluación sería distorsionada.

**Leave-One-Out (LOO)**: caso extremo con $k = n$ (un fold por cada ejemplo). Mínimo sesgo en la estimación pero costo computacional elevado. Útil solo con datasets muy pequeños (< 50 ejemplos).

```python
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.datasets import load_breast_cancer
import numpy as np

X, y = load_breast_cancer(return_X_y=True)
modelo = LogisticRegression(max_iter=10000, random_state=42)

# K-Fold estándar
kf = KFold(n_splits=5, shuffle=True, random_state=42)
scores_kf = cross_val_score(modelo, X, y, cv=kf, scoring='accuracy')

# K-Fold estratificado (mantiene proporción de clases en cada fold)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores_skf = cross_val_score(modelo, X, y, cv=skf, scoring='accuracy')

print("K-Fold estándar:")
print(f"  Scores por fold: {scores_kf.round(4)}")
print(f"  Media ± Std:     {scores_kf.mean():.4f} ± {scores_kf.std():.4f}")

print("\nK-Fold estratificado:")
print(f"  Scores por fold: {scores_skf.round(4)}")
print(f"  Media ± Std:     {scores_skf.mean():.4f} ± {scores_skf.std():.4f}")
```

### Train / Validation / Test — Los tres conjuntos

Un proyecto de ML bien estructurado usa tres conjuntos separados con funciones distintas:

**Conjunto de entrenamiento (train)**: los datos sobre los que el modelo aprende sus parámetros. Típicamente el 60-80% del total.

**Conjunto de validación (validation/dev)**: se usa para tomar decisiones de diseño del modelo — elegir hiperparámetros, comparar arquitecturas, decidir cuándo dejar de entrenar. El modelo no aprende directamente de estos datos, pero las decisiones tomadas basadas en ellos introducen un sesgo optimista. Típicamente el 10-20%.

**Conjunto de prueba (test)**: evaluación final honesta del modelo seleccionado. No debe usarse durante ninguna fase de desarrollo — solo al final, una vez. Si usas el test para tomar decisiones, contaminas tu estimación. Típicamente el 10-20%.

> [!warning] El error más común en ML
> Usar el conjunto de test para seleccionar el mejor modelo entre varias opciones equivale a hacer cross-validation sobre el test — la estimación final estará sesgada hacia arriba. El test debe usarse **una sola vez**, al final, para reportar el rendimiento real.

---

## 5. La Maldición de la Dimensionalidad

### El problema de las altas dimensiones

La **maldición de la dimensionalidad** (curse of dimensionality) describe una familia de problemas que surgen cuando los datos tienen muchas dimensiones (muchos features). A medida que aumenta la dimensión, el comportamiento del espacio se vuelve contra-intuitivo y problemático para ML.

**Escasez exponencial de datos**: el volumen de un espacio crece exponencialmente con la dimensión. Si en 1D necesitas 10 puntos para cubrir razonablemente el intervalo $[0,1]$, en 2D necesitas $10^2 = 100$, en 3D $10^3 = 1000$, y en dimensión $d$ necesitas $10^d$ puntos para la misma cobertura. En la práctica, los datos se vuelven extremadamente escasos en alta dimensión.

**Las distancias pierden significado**: en alta dimensión, la distancia entre el punto más cercano y el más lejano de un conjunto de puntos tiende a ser casi la misma. Esto destruye la utilidad de algoritmos basados en distancias como K-Nearest Neighbors.

Para ilustrarlo: si $n$ puntos están distribuidos uniformemente en un hipercubo $d$-dimensional de lado 1, la distancia al vecino más cercano converge a $\frac{1}{n^{1/d}}$. Para $n = 1000$ y $d = 100$: $1000^{1/100} \approx 1.07$ — casi la distancia máxima posible.

**La frontera ocupa casi todo el espacio**: en un hipercubo $d$-dimensional, la fracción del volumen en la capa exterior de grosor $\epsilon$ es $1 - (1-2\epsilon)^d$. Para $d = 100$ y $\epsilon = 0.01$: $1 - 0.98^{100} \approx 87\%$. Casi todo el "volumen" está en la frontera — los modelos que asumen que los datos están en el interior son inadecuados.

### Consecuencias prácticas y soluciones

**Consecuencias**:
- Los modelos necesitan exponencialmente más datos para aprender bien en alta dimensión
- La regularización se vuelve más crítica (más parámetros → mayor riesgo de sobreajuste)
- Algoritmos basados en distancias (KNN, K-Means) funcionan mal en alta dimensión
- La visualización y comprensión de los datos se vuelve imposible directamente

**Soluciones**:
- **Reducción de dimensionalidad**: PCA, t-SNE, UMAP reducen la dimensión preservando estructura
- **Selección de features**: eliminar features irrelevantes o redundantes antes de modelar
- **Regularización fuerte**: especialmente Lasso para esparsidad
- **Modelos con inductive biases**: CNNs para imágenes, Transformers para secuencias — explotan estructura del dominio para ser eficientes en alta dimensión

---

## 6. El Teorema No Free Lunch

### La lección más importante de la teoría ML

El **Teorema No Free Lunch** (NFL), formulado por David Wolpert y William Macready en 1997, establece que:

> *Promediado sobre todos los posibles problemas de aprendizaje, ningún algoritmo es mejor que cualquier otro. Cualquier ventaja que un algoritmo tiene sobre otro en ciertos problemas es exactamente compensada por su peor desempeño en otros problemas.*

Formalmente: si se promedian los errores de generalización de dos algoritmos cualesquiera sobre todos los posibles distribuciones de datos, los errores son idénticos.

### ¿Qué implica en la práctica?

No existe el "mejor modelo de ML" en términos absolutos. Un modelo que funciona brillantemente para imágenes médicas puede ser inútil para series de tiempo financieras. Un algoritmo que domina en datasets tabulares puede fallar en texto.

Esto tiene consecuencias directas:

**No hay solución universal**: siempre debes probar múltiples algoritmos y comparar con validación cruzada. La elección del modelo debe estar informada por las características del problema.

**Las suposiciones importan**: cada algoritmo tiene **inductive biases** — suposiciones implícitas sobre la estructura de los datos. Las redes convolucionales asumen invarianza traslacional en imágenes. Los modelos lineales asumen que la relación entre features y etiqueta es lineal. Cuando esas suposiciones son correctas para tu problema, el algoritmo funciona bien; cuando no, falla.

**La experimentación es obligatoria**: en un problema nuevo, no puedes saber de antemano cuál algoritmo será mejor. El NFL justifica por qué en competencias de ML los mejores resultados vienen de ensayar sistemáticamente múltiples modelos.

### La solución práctica: domain knowledge

El NFL no dice que todos los modelos son igualmente útiles en tu problema específico — dice que el rendimiento promediado sobre todos los problemas es el mismo. En tu problema concreto, las características del dominio eliminan la mayoría de los posibles problemas, y ahí sí existen algoritmos mejores que otros.

Por eso el **conocimiento del dominio** es invaluable: entender si los datos tienen estructura espacial (imágenes), temporal (series de tiempo), relacional (grafos) o tabulares permite elegir la familia correcta de modelos desde el inicio.

---

## Resumen

| Concepto | Qué es | Por qué importa |
|:---------|:-------|:----------------|
| **Sesgo (Bias)** | Error de suposiciones incorrectas del modelo | Modelos muy simples tienen alto sesgo → underfitting |
| **Varianza** | Sensibilidad a fluctuaciones en los datos de entrenamiento | Modelos muy complejos tienen alta varianza → overfitting |
| **Overfitting** | Memorizar el ruido del training set | El modelo falla en datos nuevos |
| **Underfitting** | Modelo muy simple para capturar el patrón | Error alto en training y test |
| **Regularización L1** | Penalizar $\sum\|\theta_j\|$ | Esparsidad — selección automática de features |
| **Regularización L2** | Penalizar $\sum\theta_j^2$ | Pesos pequeños — estabilidad numérica |
| **K-Fold CV** | Evaluar $k$ veces rotando el fold de validación | Estimación robusta del rendimiento de generalización |
| **Train/Val/Test** | Tres conjuntos con funciones distintas | Evitar data leakage en la evaluación |
| **Maldición de dim.** | El espacio crece exponencialmente con la dimensión | Los datos se vuelven escasos; las distancias pierden significado |
| **No Free Lunch** | Ningún modelo es mejor en todos los problemas | Siempre comparar múltiples algoritmos experimentalmente |

---

## Ejercicios

### Comprensión conceptual

**C1.** Un modelo de regresión lineal entrenado sobre datos de cáncer tiene 90% de precisión en entrenamiento y 89% en test. Otro modelo de árbol de decisión sin restricciones tiene 100% en entrenamiento y 72% en test. Diagnostica el problema de cada modelo y propón una solución.

**C2.** Tienes un dataset de 200 ejemplos y 500 features (más features que ejemplos). ¿Qué problemas anticipas? ¿Qué estrategias usarías antes de entrenar cualquier modelo?

**C3.** Explica por qué usar el conjunto de test para seleccionar entre varios modelos entrenados viola el propósito del test set. ¿Qué deberías usar en su lugar?

### Ejercicios prácticos

**P1.** Con el dataset `California Housing` de sklearn, entrena modelos de regresión con regularización Ridge usando diferentes valores de $\lambda$ (0.001, 0.1, 1, 10, 100). Reporta el error de entrenamiento y validación para cada $\lambda$. ¿Qué valor parece óptimo?

**P2.** Implementa K-Fold cross-validation desde cero (sin usar `cross_val_score`) sobre cualquier dataset de clasificación. Compara tu resultado con el de sklearn.

**P3.** Demuestra la maldición de la dimensionalidad numéricamente: genera 1000 puntos uniformes en un hipercubo $d$-dimensional para $d \in \{2, 10, 50, 100, 500\}$. Para cada dimensión, calcula la distancia mínima y máxima entre puntos y reporta su ratio. ¿Qué observas?

---

## Ver también

- [[preprocesamiento-features]] — normalización, imputación, encoding y selección de features
- [[modelos-supervisados]] — los algoritmos de ML que aprenden con etiquetas
- [[metricas-evaluacion]] — cómo medir si un modelo realmente funciona
- [[probabilidad]] — el sesgo y la varianza tienen definiciones probabilísticas formales
- [[calculo-optimizacion]] — el proceso de minimización que subyace al entrenamiento

---
tags: [modelos-supervisados, regresion-lineal, regresion-logistica, SVM, KNN, arboles-decision, random-forest, gradient-boosting, XGBoost, naive-bayes]
area: ml-clasico
tema: "Modelos de Aprendizaje Supervisado"
subtemas: [regresion-lineal, regresion-logistica, KNN, SVM, kernel-trick, CART, random-forest, gradient-boosting, XGBoost, LightGBM, CatBoost, naive-bayes]
related: [[fundamentos-ml], [preprocesamiento], [metricas], [modelos-no-supervisados]]
created: 2026-05-27
---

# Modelos de Aprendizaje Supervisado

> El aprendizaje supervisado aprende una función $f: \mathbf{x} \mapsto y$ a partir de pares (features, etiqueta). Es el paradigma más usado en aplicaciones reales: clasificación de correo spam, predicción de precios, detección de fraude, diagnóstico médico. Esta nota cubre los algoritmos clásicos, su intuición, cuándo usarlos y sus limitaciones.

---

## 1. Regresión Lineal

### Intuición

La regresión lineal asume que la relación entre features y target es **lineal**: el target es una combinación ponderada de los features más un término de sesgo.

$$\hat{y} = \mathbf{w}^T \mathbf{x} + b = w_1 x_1 + w_2 x_2 + \cdots + w_n x_n + b$$

Los **coeficientes** $\mathbf{w}$ indican cuánto cambia el target por cada unidad de cambio en cada feature. Son directamente interpretables: $w_1 = 3.5$ significa "por cada unidad que aumenta $x_1$, el target aumenta 3.5 unidades en promedio".

### Entrenamiento — Mínimos Cuadrados Ordinarios (OLS)

El objetivo es minimizar el **Error Cuadrático Medio** (MSE):

$$\mathcal{L}(\mathbf{w}, b) = \frac{1}{n} \sum_{i=1}^n (y_i - \hat{y}_i)^2$$

Para regresión lineal, existe solución analítica exacta llamada OLS:

$$\mathbf{w}^* = (\mathbf{X}^T \mathbf{X})^{-1} \mathbf{X}^T \mathbf{y}$$

Esta fórmula existe solo cuando $\mathbf{X}^T \mathbf{X}$ es invertible — lo cual falla cuando hay más features que observaciones o cuando los features están perfectamente correlacionados (multicolinealidad).

### Con regularización

**Ridge (L2)**: añade $\lambda \|\mathbf{w}\|_2^2$ a la pérdida. Previene sobreajuste reduciendo la magnitud de todos los coeficientes. Especialmente útil con multicolinealidad.

**Lasso (L1)**: añade $\lambda \|\mathbf{w}\|_1$. Produce coeficientes exactamente cero — selección automática de features.

**ElasticNet**: combina L1 y L2. Mejor que Lasso cuando hay features correlacionados.

### Cuándo usar regresión lineal

✅ Cuando la relación es realmente aproximadamente lineal  
✅ Cuando la interpretabilidad es crítica  
✅ Como baseline rápido antes de modelos más complejos  
❌ Cuando hay relaciones no lineales importantes  
❌ Con features categóricas sin encoding apropiado

```python
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.model_selection import cross_val_score

# Regresión lineal básica
lr = LinearRegression()
lr.fit(X_train, y_train)
print(f"Coeficientes: {dict(zip(feature_names, lr.coef_.round(3)))}")
print(f"R²: {lr.score(X_test, y_test):.4f}")

# Comparar regularización
for nombre, modelo in [('Ridge', Ridge(alpha=1.0)),
                       ('Lasso', Lasso(alpha=0.1)),
                       ('ElasticNet', ElasticNet(alpha=0.1, l1_ratio=0.5))]:
    cv = cross_val_score(modelo, X_train, y_train, cv=5, scoring='r2')
    print(f"{nombre}: R² = {cv.mean():.4f} ± {cv.std():.4f}")
```

---

## 2. Regresión Polinomial

La regresión polinomial extiende la lineal agregando potencias e interacciones de los features como nuevas columnas:

$$\hat{y} = w_0 + w_1 x + w_2 x^2 + w_3 x^3 + \cdots$$

En realidad no es un modelo diferente — es regresión lineal sobre features polinomiales. La transformación se hace en preprocesamiento con `PolynomialFeatures`.

**Cuidado**: grado alto = overfitting severo. Siempre combinar con regularización.

---

## 3. Regresión Logística

A pesar del nombre, la **regresión logística** es un modelo de **clasificación binaria**, no de regresión. Predice la probabilidad de pertenecer a la clase positiva.

La función sigmoide transforma cualquier valor real en una probabilidad $\in (0, 1)$:

$$P(y=1|\mathbf{x}) = \sigma(\mathbf{w}^T \mathbf{x} + b) = \frac{1}{1 + e^{-(\mathbf{w}^T \mathbf{x} + b)}}$$

La predicción es: clase 1 si $P > 0.5$, clase 0 si $P \leq 0.5$ (el umbral 0.5 se puede ajustar).

La función de pérdida es la **cross-entropy binaria** (también llamada log-loss):

$$\mathcal{L} = -\frac{1}{n}\sum_i \left[y_i \log(\hat{p}_i) + (1-y_i)\log(1-\hat{p}_i)\right]$$

Para multiclase: se usa softmax en lugar de sigmoide — produce un vector de probabilidades que suman 1.

**Ventajas**: rápida, interpretable, produce probabilidades calibradas, funciona bien con muchos features.

---

## 4. K-Nearest Neighbors (KNN)

### Intuición

KNN es el algoritmo más intuitivo: para clasificar un nuevo punto, busca sus $k$ vecinos más cercanos en el espacio de features y asigna la clase más frecuente entre ellos. Para regresión, promedia sus valores.

No tiene "entrenamiento" — solo almacena todos los datos y hace búsqueda en tiempo de predicción. Es un algoritmo **lazy** (perezoso).

### La distancia

Por defecto usa la **distancia Euclídea**:

$$d(\mathbf{x}, \mathbf{x}') = \sqrt{\sum_j (x_j - x'_j)^2}$$

Pero también puede usar distancia Manhattan, Minkowski, o coseno (para texto).

### El hiperparámetro $k$

- $k$ pequeño (1-3): sobreajuste — muy sensible al ruido
- $k$ grande: subajuste — promedia demasiado
- Buscar con cross-validation; típicamente $k \in [5, 20]$

### Limitaciones

- **Maldición de la dimensionalidad**: en alta dimensión, todos los puntos están igualmente lejos entre sí — KNN pierde efectividad
- **Lento en predicción**: buscar los $k$ vecinos requiere calcular distancias a todos los datos de entrenamiento
- **Sensible a escala**: las features deben estar normalizadas antes de usar KNN

```python
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import GridSearchCV

knn = KNeighborsClassifier()
param_grid = {'n_neighbors': [3, 5, 7, 11, 15]}
gs = GridSearchCV(knn, param_grid, cv=5, scoring='accuracy')
gs.fit(X_train_scaled, y_train)   # ¡escalado obligatorio!
print(f"Mejor k: {gs.best_params_['n_neighbors']}")
print(f"Accuracy: {gs.best_score_:.4f}")
```

---

## 5. Support Vector Machines (SVM)

### Intuición — El Hiperplano de Máximo Margen

En clasificación binaria, SVM busca el **hiperplano** (línea en 2D, plano en 3D, hiperplano en nD) que separa las dos clases con el **máximo margen** posible. El margen es la distancia entre el hiperplano y los puntos más cercanos de cada clase (los **vectores de soporte**).

Maximizar el margen no es solo estética — matemáticamente, un mayor margen implica mejor generalización. El clasificador tiene más "espacio" para tolerar nuevos puntos cerca de la frontera.

El problema de optimización es:

$$\min_{\mathbf{w}, b} \frac{1}{2}\|\mathbf{w}\|^2 \quad \text{sujeto a } y_i(\mathbf{w}^T \mathbf{x}_i + b) \geq 1 \;\forall i$$

El parámetro $C$ controla el balance entre maximizar el margen y minimizar los errores de clasificación:
- $C$ grande: margen pequeño, pocos errores en train (riesgo de overfitting)
- $C$ pequeño: margen grande, más errores tolerados en train (mayor generalización)

### El Kernel Trick

SVM lineal solo puede separar clases que son linealmente separables. El **kernel trick** proyecta los datos a un espacio de mayor dimensión donde sí son separables, **sin calcular explícitamente esa transformación**.

Un kernel $K(\mathbf{x}, \mathbf{x}')$ calcula el producto interno en el espacio transformado directamente:

**Kernel RBF (Radial Basis Function)** — el más usado:

$$K(\mathbf{x}, \mathbf{x}') = \exp\left(-\gamma \|\mathbf{x} - \mathbf{x}'\|^2\right)$$

El parámetro $\gamma$ controla la "suavidad" de la frontera:
- $\gamma$ grande: frontera muy compleja, overfitting
- $\gamma$ pequeño: frontera suave, posible underfitting

```python
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV

# SVM con kernel RBF — hiperparámetros C y gamma
param_grid = {'C': [0.1, 1, 10, 100], 'gamma': [0.001, 0.01, 0.1, 1]}
svm = SVC(kernel='rbf', probability=True)   # probability=True para obtener prob.
gs = GridSearchCV(svm, param_grid, cv=5, scoring='f1')
gs.fit(X_train_scaled, y_train)             # SVM requiere datos escalados
print(f"Mejor C={gs.best_params_['C']}, gamma={gs.best_params_['gamma']}")
print(f"F1: {gs.best_score_:.4f}")
```

---

## 6. Árboles de Decisión (CART)

### Intuición

Un árbol de decisión divide el espacio de features en regiones rectangulares anidadas haciendo preguntas binarias en cada nodo: "¿es $x_1 > 3.5$?", "¿es $x_2 = \text{norte}$?". Cada hoja del árbol contiene una predicción.

El algoritmo CART (Classification and Regression Trees) construye el árbol eligiendo en cada nodo la división que maximiza la ganancia de información — es decir, la que mejor separa las clases o reduce la varianza del target.

**Para clasificación** — impureza Gini:

$$\text{Gini} = 1 - \sum_k p_k^2$$

donde $p_k$ es la proporción de la clase $k$ en ese nodo. Gini = 0 significa nodo puro (todas las observaciones de la misma clase).

**Para regresión** — varianza del target en el nodo.

### Ventajas y limitaciones

✅ Muy interpretable — se puede visualizar y explicar  
✅ No requiere normalización de features  
✅ Maneja features numéricas y categóricas  
✅ Captura relaciones no lineales e interacciones  
❌ Muy propenso a sobreajuste si no se poda  
❌ Inestable — pequeños cambios en los datos pueden cambiar mucho el árbol  
❌ No extrapola bien fuera del rango de entrenamiento

```python
from sklearn.tree import DecisionTreeClassifier, export_text

dt = DecisionTreeClassifier(max_depth=5, min_samples_leaf=10, random_state=42)
dt.fit(X_train, y_train)

# Visualización textual del árbol
print(export_text(dt, feature_names=feature_names, max_depth=3))
print(f"Accuracy: {dt.score(X_test, y_test):.4f}")
```

---

## 7. Random Forest

### Intuición — Ensemble por Bagging

Un **Random Forest** es un **ensemble** (conjunto) de múltiples árboles de decisión, donde cada árbol se entrena sobre una muestra aleatoria con reemplazo del dataset (**bagging**), y en cada división considera solo un subconjunto aleatorio de features.

La predicción final es el voto mayoritario (clasificación) o el promedio (regresión) de todos los árboles.

¿Por qué funciona? Dos razones:
1. **Varianza reducida**: cada árbol sobreajusta de manera diferente; el promedio de muchos árboles ruidosos es más estable
2. **Decorrelación**: usar subconjuntos aleatorios de features asegura que los árboles sean diversos — no todos eligen los mismos splits

### Importancia de features

Random Forest calcula automáticamente la **importancia de cada feature**: cuánto reduce la impureza en promedio a lo largo de todos los árboles. Es una forma eficiente de selección de features.

```python
from sklearn.ensemble import RandomForestClassifier
import pandas as pd

rf = RandomForestClassifier(n_estimators=200, max_depth=None,
                             min_samples_leaf=5, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)

# Importancia de features
imp = pd.Series(rf.feature_importances_, index=feature_names)
print(imp.sort_values(ascending=False).head(10))
print(f"OOB score: {rf.oob_score_:.4f}")   # estimación gratuita del error
```

> **Out-of-Bag (OOB)**: cada árbol se entrena con ~63% de los datos (el resto son los "out-of-bag"). Se puede evaluar el modelo con esos datos sin necesitar un set de validación separado.

---

## 8. Gradient Boosting

### Intuición — Ensemble por Boosting

A diferencia de Random Forest (que entrena árboles en paralelo independientemente), el **Gradient Boosting** los construye **secuencialmente**: cada nuevo árbol corrige los errores del árbol anterior.

En cada iteración, se ajusta un árbol nuevo sobre los **residuos** (errores) del modelo actual. El modelo final es la suma de todos los árboles:

$$F_m(\mathbf{x}) = F_{m-1}(\mathbf{x}) + \eta \cdot h_m(\mathbf{x})$$

donde $h_m$ es el nuevo árbol y $\eta$ (learning rate) controla cuánto contribuye cada árbol.

**Learning rate vs. número de árboles**: learning rate pequeño requiere más árboles para converger, pero generalmente da mejor generalización. Es un balance que se ajusta con cross-validation.

### XGBoost

XGBoost es la implementación de Gradient Boosting más popular en competencias de ML (ganó Kaggle repetidamente). Mejoras clave sobre GB clásico:

- Regularización L1 y L2 incorporada sobre pesos de hojas
- Manejo nativo de valores faltantes
- Soporte para cálculo paralelo y en GPU
- Poda del árbol con XGBoost (score negativo → podar)

### LightGBM

Más rápido que XGBoost para datasets grandes mediante:
- **GOSS** (Gradient-based One-Side Sampling): usa más los ejemplos con gradientes grandes
- **EFB** (Exclusive Feature Bundling): agrupa features mutuamente exclusivas reduciendo dimensionalidad
- Crecimiento del árbol por hoja (leaf-wise) en lugar de por nivel — más profundo, más preciso

### CatBoost

Especializado en variables categóricas — las maneja nativas sin encoding previo. Usa "ordered boosting" para reducir el data leakage durante el entrenamiento.

```python
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

# XGBoost
xgb = XGBClassifier(n_estimators=500, learning_rate=0.05, max_depth=6,
                     subsample=0.8, colsample_bytree=0.8,
                     eval_metric='logloss', random_state=42)
xgb.fit(X_train, y_train,
        eval_set=[(X_test, y_test)],
        early_stopping_rounds=50,      # parar si no mejora en 50 iteraciones
        verbose=100)

# LightGBM — más rápido con datasets grandes
lgbm = LGBMClassifier(n_estimators=1000, learning_rate=0.05, num_leaves=31,
                       random_state=42, n_jobs=-1)
lgbm.fit(X_train, y_train,
         eval_set=[(X_test, y_test)],
         callbacks=[lgbm.early_stopping(50)])
```

---

## 9. Naive Bayes

### Intuición

Naive Bayes aplica el **Teorema de Bayes** asumiendo que todos los features son **independientes** dado la clase:

$$P(y|\mathbf{x}) \propto P(y) \prod_j P(x_j | y)$$

La suposición de independencia raramente se cumple en la realidad (de ahí "naive" = ingenuo), pero el clasificador funciona sorprendentemente bien en la práctica, especialmente para clasificación de texto.

**Variantes**:
- **Gaussian NB**: asume que los features numéricos siguen una distribución Normal
- **Multinomial NB**: para datos de conteo (frecuencias de palabras en texto)
- **Bernoulli NB**: para features binarios (presencia/ausencia de palabras)

```python
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline

# Para clasificación de texto — pipeline TF-IDF + Naive Bayes
pipeline_texto = Pipeline([
    ('tfidf', TfidfVectorizer(max_features=10000, ngram_range=(1,2))),
    ('nb',    MultinomialNB(alpha=0.1)),    # alpha: suavizado de Laplace
])
pipeline_texto.fit(X_train_texto, y_train)
print(f"Accuracy: {pipeline_texto.score(X_test_texto, y_test):.4f}")
```

---

## Resumen — Cuándo Usar Cada Modelo

| Modelo | Velocidad train | Interpretable | Requiere scaling | Mejor para |
|:-------|:--------------:|:-------------:|:----------------:|:----------|
| Regresión lineal | ⚡⚡⚡ | ✅ Sí | Sí | Relaciones lineales, baseline |
| Regresión logística | ⚡⚡⚡ | ✅ Sí | Sí | Clasificación binaria, probabilidades |
| KNN | ⚡⚡⚡ (train) | ✅ Sí | Sí | Pocos datos, baja dimensión |
| SVM | ⚡⚡ | ❌ No (kernel) | Sí | Baja-media dimensión, datos bien escalados |
| Árbol de decisión | ⚡⚡⚡ | ✅ Sí | No | Reglas interpretables, datos mixtos |
| Random Forest | ⚡⚡ | ⚠️ Parcial | No | Tabular general, baseline sólido |
| XGBoost / LightGBM | ⚡⚡ | ⚠️ Parcial | No | Datos tabulares, competencias |
| Naive Bayes | ⚡⚡⚡ | ✅ Sí | Sí | Clasificación de texto |

---

## Ejercicios

**C1.** ¿Por qué el kernel trick en SVM permite clasificar datos no linealmente separables sin calcular explícitamente la transformación al espacio de alta dimensión?

**C2.** Random Forest reduce la varianza pero no el sesgo. Explica por qué. ¿Qué tipo de modelo usarías si el problema principal es el sesgo alto?

**C3.** XGBoost construye árboles secuencialmente. ¿Qué ventaja tiene sobre Random Forest? ¿Qué riesgo introduce esa secuencialidad?

**P1.** Entrena los 5 modelos principales (LR, KNN, SVM, RF, XGBoost) sobre el dataset `breast_cancer` de sklearn. Compara su F1, tiempo de entrenamiento y tiempo de predicción. ¿Cuál usarías en producción?

**P2.** Implementa una búsqueda de hiperparámetros con `RandomizedSearchCV` para XGBoost sobre cualquier dataset de clasificación. Incluye: n_estimators, learning_rate, max_depth, subsample, colsample_bytree.

---

## Ver también

- [[fundamentos-ml]] — bias-varianza, regularización, cross-validation
- [[preprocesamiento]] — normalización y encoding necesarios para algunos modelos
- [[modelos-no-supervisados]] — aprendizaje sin etiquetas
- [[metricas]] — cómo evaluar correctamente el rendimiento de estos modelos

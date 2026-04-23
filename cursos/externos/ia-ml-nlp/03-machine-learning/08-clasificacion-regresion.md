---
tags: [ml, clasificacion, regresion, svm, decision-tree, random-forest, naive-bayes, logistica]
area: machine-learning
modulo: "03 - Machine Learning"
created: 2026-04-22
repos: [sentiment-analysis-app, algoritmos-distancias-ml]
---

# 🤖 Algoritmos de Clasificación y Regresión

> Existen decenas de algoritmos de ML. Aquí están los que más vas a usar en la práctica, entendidos desde cero hasta su implementación.

---

## Clasificación vs Regresión

| Tipo | Target | Ejemplo | Algoritmos |
|------|--------|---------|-----------|
| **Clasificación** | Categoría discreta | spam/no spam, animal (gato/perro/pájaro) | Logística, SVM, Árboles, RF, NB |
| **Regresión** | Número continuo | precio de casa, temperatura mañana | Linear, Ridge, Lasso, SVR, RF |

---

## 1. Regresión Logística (para CLASIFICACIÓN)

> A pesar del nombre, es un algoritmo de **clasificación**, no de regresión.

### ¿Cómo funciona?

Calcula la **probabilidad** de que una muestra pertenezca a una clase usando la función sigmoide:

$$P(y=1|x) = \sigma(w \cdot x + b) = \frac{1}{1 + e^{-(w \cdot x + b)}}$$

La sigmoide convierte cualquier valor en un número entre 0 y 1 (probabilidad).

```
     P(y=1)
       1.0 |              ████████████
           |         ████
       0.5 |───────██──────────────────── umbral
           |    ████
       0.0 |████
           +────────────────────────────  w·x+b
```

```python
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

modelo = LogisticRegression(
    C=1.0,              # inverso de regularización: C grande = menos regularización
    max_iter=1000,      # iteraciones máximas para converger
    random_state=42
)

modelo.fit(X_train, y_train)
y_pred = modelo.predict(X_test)
y_proba = modelo.predict_proba(X_test)  # probabilidades, no solo la clase

print(classification_report(y_test, y_pred))
```

> [!tip] Cuándo usar Regresión Logística
> - **Dataset grande**: escala bien a millones de muestras
> - **Features interpretables**: los coeficientes explican qué features importan más
> - **Baseline**: siempre empieza con logística como punto de referencia
> - No tan buena cuando los datos no son linealmente separables

---

## 2. Support Vector Machine (SVM)

### ¿Cómo funciona?

SVM busca el **hiperplano** (línea en 2D) que **maximiza el margen** entre las dos clases.

```
  Clase A           Clase B
  ●  ●              ■  ■
    ●   ←margen→   ■
      ●  |  HIPERPLANO |  ■
         |  ──────────────
         ●              ■  ■
```

Los puntos sobre el margen se llaman **Support Vectors** — los más difíciles de clasificar.

### El kernel trick

SVM puede clasificar datos **no linealmente separables** transformando los datos a una dimensión más alta:

```python
from sklearn.svm import SVC

# Kernel lineal: datos linealmente separables
svm = SVC(kernel='linear', C=1.0)

# Kernel RBF (Radial Basis Function): el más potente y usado
svm = SVC(kernel='rbf', C=1.0, gamma='scale')

# Kernel polinomial
svm = SVC(kernel='poly', degree=3)

svm.fit(X_train, y_train)
y_pred = svm.predict(X_test)
```

| Hiperparámetro | Efecto |
|---------------|--------|
| **C grande** | Margen pequeño, pocos errores en train → puede overfit |
| **C pequeño** | Margen grande, acepta más errores → más generalización |
| **gamma grande** | Función de influencia pequeña → overfitting |
| **gamma pequeño** | Función de influencia grande → underfitting |

> [!warning] SVM no escala bien
> Con millones de muestras, SVM es muy lento. Úsalo con datasets de hasta ~100,000 samples. Para más datos, usa regresión logística o redes neuronales.

---

## 3. Árboles de Decisión

### ¿Cómo funciona?

Un árbol aprende **reglas de decisión** anidadas que dividen el espacio de features:

```
                 ¿Edad > 30?
                /           \
              Sí             No
        ¿Salario > 50k?    [Clase: Junior]
        /          \
      Sí            No
  [Clase: Senior]  [Clase: Mid]
```

Cada nodo hace una pregunta sobre una feature. Las hojas son las predicciones.

```python
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree
import matplotlib.pyplot as plt

arbol = DecisionTreeClassifier(
    max_depth=5,          # profundidad máxima (evita overfit)
    min_samples_split=10, # mínimo de muestras para dividir un nodo
    min_samples_leaf=5,   # mínimo de muestras en una hoja
    random_state=42
)

arbol.fit(X_train, y_train)

# Visualizar el árbol
plt.figure(figsize=(20, 10))
plot_tree(arbol, feature_names=X.columns, class_names=['No', 'Sí'], filled=True)
plt.show()

# Ver reglas en texto
print(export_text(arbol, feature_names=list(X.columns)))
```

> [!tip] Ventajas de los árboles
> - **Interpretables**: puedes leer las reglas que aprendió
> - **No requieren normalización**: no usan distancias
> - **Manejan valores mixtos**: numéricas y categóricas juntas

> [!warning] Desventaja: overfitting
> Sin `max_depth`, el árbol crece hasta tener una hoja por muestra → memoriza en vez de aprender. Siempre limita la profundidad.

---

## 4. Random Forest — Ensamble de Árboles

### ¿Cómo funciona?

"La sabiduría de la multitud": entrena **muchos árboles** diferentes con subsets aleatorios del dataset y combina sus predicciones.

```
Dataset original  →  Bootstrap sampling (con reemplazo)
                  →  Árbol 1: [Clase A]
                  →  Árbol 2: [Clase A]
                  →  Árbol 3: [Clase B]
                                ↓
                  Votación mayoritaria → [Clase A]
```

```python
from sklearn.ensemble import RandomForestClassifier

rf = RandomForestClassifier(
    n_estimators=100,       # número de árboles (más = mejor pero más lento)
    max_depth=10,           # profundidad máxima por árbol
    max_features='sqrt',    # features por árbol: sqrt(total) es el default
    bootstrap=True,         # usar bootstrap sampling
    n_jobs=-1,              # usar todos los CPUs
    random_state=42
)

rf.fit(X_train, y_train)
y_pred = rf.predict(X_test)

# Feature importance — qué features usó el modelo más
importancias = pd.Series(
    rf.feature_importances_,
    index=X.columns
).sort_values(ascending=False)

print("Top 10 features más importantes:")
print(importancias.head(10))

# Graficarlo
importancias.head(10).plot(kind='barh')
plt.title("Feature Importance — Random Forest")
plt.show()
```

> [!important] Random Forest es tu punto de partida en clasificación
> Es robusto, no require normalización, da feature importance y raramente sobreajusta con suficientes árboles. Si no sabes qué modelo usar → empieza con Random Forest.

---

## 5. Naive Bayes — El Campeón del NLP

### ¿Cómo funciona?

Aplica el Teorema de Bayes asumiendo **independencia condicional** entre features:

$$P(\text{spam}|w_1, w_2, ..., w_n) \propto P(\text{spam}) \cdot \prod_{i=1}^{n} P(w_i|\text{spam})$$

"Naive" = ingenuo, porque asume que las palabras son independientes (no es cierto, pero funciona bien en práctica).

```python
from sklearn.naive_bayes import MultinomialNB, GaussianNB, BernoulliNB

# Multinomial NB → frecuencias de palabras (TF-IDF, Bag of Words)
mnb = MultinomialNB(alpha=1.0)  # alpha = suavizado de Laplace

# Gaussian NB → features continuas con distribución normal
gnb = GaussianNB()

# Bernoulli NB → features binarias (presencia/ausencia de palabra)
bnb = BernoulliNB()

mnb.fit(X_train_tfidf, y_train)
y_pred = mnb.predict(X_test_tfidf)
```

> [!tip] Naive Bayes en NLP
> Es el clasificador más rápido y funciona sorprendentemente bien para clasificación de texto (spam, sentimiento, categorías). Para datos de texto, siempre pruébalo primero.

---

## 6. Gradient Boosting — El Más Poderoso

XGBoost, LightGBM, CatBoost. Se construyen árboles secuencialmente donde cada árbol **corrige los errores** del anterior.

```python
# XGBoost
from xgboost import XGBClassifier

xgb = XGBClassifier(
    n_estimators=300,
    learning_rate=0.1,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    eval_metric='logloss'
)

xgb.fit(
    X_train, y_train,
    eval_set=[(X_test, y_test)],
    early_stopping_rounds=20,
    verbose=False
)

# LightGBM (más rápido que XGBoost en datos grandes)
import lightgbm as lgb
lgbm = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05)
lgbm.fit(X_train, y_train)
```

---

## 7. ¿Qué algoritmo elegir?

| Situación | Algoritmo recomendado |
|-----------|----------------------|
| Primer intento / baseline | Regresión Logística |
| Dataset pequeño, robusto | Random Forest |
| Clasificación de texto | Naive Bayes Multinomial |
| Máxima accuracy (tabular) | XGBoost / LightGBM |
| Datos con margen claro | SVM (kernel RBF) |
| Necesitas interpretabilidad | Árbol de Decisión |

---

## 🔗 Relacionado

- [[09-evaluacion-modelos]] — cómo medir el rendimiento de estos modelos
- [[06-flujo-de-trabajo-ml]] — pipeline donde van todos estos algoritmos
- [[sentiment-analysis-app]] — usa clasificación para sentimientos (NB, Logística)
- [[07-algoritmos-distancia]] — KNN como alternativa basada en distancias

---

## 📌 Resumen rápido

- **Logística**: rápida, interpretable, buen baseline para clasificación binaria
- **SVM**: potente con kernel RBF, lento en datasets grandes
- **Árbol de Decisión**: interpretable, pero overfittea fácil → controla `max_depth`
- **Random Forest**: robusto, da feature importance, tu primer modelo "serio"
- **Naive Bayes**: el rey del NLP y clasificación de texto
- **XGBoost/LightGBM**: máxima performance en datos tabulares competitivos

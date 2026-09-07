---
tags: [preprocesamiento, normalizacion, estandarizacion, imputacion, encoding, feature-engineering, feature-selection, imbalanced, SMOTE, data-augmentation]
area: ml-clasico
tema: "Preprocesamiento y Features"
subtemas: [normalizacion, imputacion, encoding-categorico, feature-engineering, feature-selection, imbalanced, SMOTE, augmentation, synthetic-data]
related: [[eda], [limpieza-de-datos], [modelos-supervisados], [metricas]]
created: 2026-05-27
---

# Preprocesamiento y Features

> Los algoritmos de ML no consumen datos crudos — requieren representaciones numéricas, escaladas y consistentes. El preprocesamiento transforma datos del mundo real (con escalas heterogéneas, tipos mixtos y desequilibrios) en la forma que los modelos pueden explotar.

---

## 1. Normalización y Estandarización

Los algoritmos que calculan distancias (KNN, SVM) o usan gradientes (redes neuronales) son muy sensibles a la escala de las features. Si la edad va de 0-100 y los ingresos de 0-500,000, el modelo tratará los ingresos como exponencialmente más importantes — solo por la escala, no por la relevancia real.

### Min-Max Scaling

Comprime los valores al rango $[0, 1]$:

$$x' = \frac{x - x_{\min}}{x_{\max} - x_{\min}}$$

**Úsalo cuando**: el algoritmo necesita un rango acotado (redes neuronales con sigmoide/tanh, procesamiento de imágenes).

**Limitación**: muy sensible a outliers. Un solo valor extremo comprime todo lo demás a un rango estrecho cerca de 0.

### Z-Score (Estandarización)

Transforma a media 0 y desviación estándar 1:

$$x' = \frac{x - \mu}{\sigma}$$

**Úsalo cuando**: la distribución es aproximadamente normal, o con algoritmos lineales, SVM, PCA. La opción más robusta en general.

### Robust Scaling

Usa la mediana y el IQR en lugar de media y std:

$$x' = \frac{x - \text{mediana}}{\text{IQR}}$$

**Úsalo cuando**: hay outliers que no quieres eliminar pero tampoco dejar que dominen.

> [!caution] Regla crítica — Data Leakage
> El scaler siempre se ajusta (`.fit()`) **solo con los datos de training**. Si incluyes el test set al calcular media/std, estás filtrando información del test al train. El modelo verá un test "que ya conocía" y el error reportado será optimista.

```python
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.model_selection import train_test_split

X_train, X_test = train_test_split(X, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)   # aprende μ y σ del TRAIN
X_test_sc  = scaler.transform(X_test)         # aplica sin re-aprender ✅
```

---

## 2. Manejo de Valores Faltantes

*(Ver también [[limpieza-de-datos]] para el diagnóstico del tipo de faltante)*

### Estrategias de imputación

| Estrategia | Cuándo | Limitación |
|:-----------|:-------|:-----------|
| Eliminar filas | MCAR, < 5% faltantes | Desperdicia datos |
| Eliminar columna | > 60% faltantes | Se pierde la variable |
| Media | MCAR, distribución normal | Sensible a outliers |
| Mediana | MCAR, distribución sesgada | Ignora relaciones entre variables |
| Moda | Variables categóricas | Puede sobrerrepresentar la categoría más común |
| KNN | MAR, dataset mediano | Costoso en datasets grandes |
| MICE | MAR complejo | Costoso computacionalmente |
| Indicador + imputación | MNAR | Añadir columna binaria que indica si era nulo |

```python
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer

# Mediana — robusta a outliers
imp = SimpleImputer(strategy='median')
X_imp = imp.fit_transform(X_train)

# KNN — preserva relaciones locales
imp_knn = KNNImputer(n_neighbors=5)
X_imp_knn = imp_knn.fit_transform(X_train)

# MICE — el más preciso para datos MAR
imp_mice = IterativeImputer(max_iter=10, random_state=42)
X_imp_mice = imp_mice.fit_transform(X_train)

# Indicador de faltante (para MNAR)
import pandas as pd
for col in df.columns:
    if df[col].isnull().any():
        df[f'{col}_era_nulo'] = df[col].isnull().astype(int)
```

---

## 3. Encoding Categórico

Los modelos ML requieren entradas numéricas. Las variables categóricas deben convertirse sin imponer relaciones falsas entre categorías.

### One-Hot Encoding (OHE)

Crea una columna binaria por cada categoría. "Color" con valores {rojo, verde, azul} se convierte en 3 columnas: `color_rojo`, `color_verde`, `color_azul`.

**Cuándo**: variables nominales (sin orden) con baja cardinalidad (< 20 categorías).

**Limitación**: con alta cardinalidad (500 ciudades → 500 columnas), aumenta la dimensionalidad y empeora el rendimiento.

### Label Encoding

Asigna un entero a cada categoría: {rojo:0, verde:1, azul:2}.

**Cuándo**: variables **ordinales** (el orden importa) o para árboles de decisión (que no asumen relación lineal entre los números).

**Nunca usar** en modelos lineales o KNN con variables nominales — el modelo asumirá que azul (2) es "el doble" que verde (1).

### Target Encoding

Reemplaza cada categoría por la media del target para esa categoría. En predicción de precios, "zona norte" → precio medio de casas en zona norte.

**Cuándo**: alta cardinalidad con relación al target.

**Riesgo**: data leakage si se calcula sobre todo el dataset. Siempre calcular con cross-validation o solo sobre training.

```python
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

# OHE para nominal
ohe = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
X_ohe = ohe.fit_transform(X_train[['color']])

# Ordinal para variable con orden conocido
oe = OrdinalEncoder(categories=[['S', 'M', 'L', 'XL']])
X_ord = oe.fit_transform(X_train[['talla']])

# Target encoding con cross-validation (evita leakage)
from sklearn.model_selection import KFold
import numpy as np

def target_encoding_cv(df, col, target, n_splits=5):
    """Target encoding seguro usando cross-validation."""
    encoded = np.zeros(len(df))
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    for train_idx, val_idx in kf.split(df):
        media = df.iloc[train_idx].groupby(col)[target].mean()
        encoded[val_idx] = df.iloc[val_idx][col].map(media)
    return encoded
```

---

## 4. Feature Engineering

El **feature engineering** es crear nuevas variables que faciliten al modelo aprender patrones que los datos crudos no revelan directamente. Es una de las habilidades más valiosas en ML — buenos features frecuentemente valen más que un mejor algoritmo.

**Transformaciones matemáticas**: `log(precio)` tiene distribución más normal que `precio`. `sqrt(distancia)` reduce el efecto de distancias muy grandes. Útil cuando la relación con el target es no lineal.

**Interacciones**: el producto o cociente de dos variables puede capturar efectos conjuntos. `precio_por_m2 = precio / superficie` puede ser más informativa que precio y superficie por separado.

**Features temporales**: de un timestamp extraer hora, día de semana, mes, estación, si es festivo, días desde un evento. Capturan patrones cíclicos que un timestamp crudo no representa.

**Binning**: convertir continua en categorías. La edad en grupos etarios (18-25, 26-35...) es útil cuando la relación con el target no es monótona sino que varía por rango.

**Agregaciones por grupo**: para un usuario, calcular su gasto promedio, máximo, número de transacciones. Convierte datos transaccionales en un perfil resumido por entidad.

```python
import pandas as pd
import numpy as np

# Log-transform (para distribuciones sesgadas positivamente)
df['log_precio'] = np.log1p(df['precio'])    # log1p = log(1+x), evita log(0)

# Interacción
df['precio_m2'] = df['precio'] / df['superficie']

# Features temporales de una fecha
df['fecha'] = pd.to_datetime(df['fecha'])
df['hora']       = df['fecha'].dt.hour
df['dia_semana'] = df['fecha'].dt.dayofweek
df['mes']        = df['fecha'].dt.month
df['es_fin_de_semana'] = (df['dia_semana'] >= 5).astype(int)

# Agregaciones por grupo (cliente)
agg = df.groupby('cliente_id').agg(
    gasto_total  =('monto', 'sum'),
    gasto_medio  =('monto', 'mean'),
    n_transacc   =('monto', 'count'),
    max_transacc =('monto', 'max'),
).reset_index()
```

---

## 5. Feature Selection

Con muchas features, el modelo puede sobreajustarse y ser más lento. La **feature selection** elimina las variables irrelevantes o redundantes.

### Métodos de filtro

Evalúan cada feature independientemente del modelo. Rápidos pero no capturan interacciones.

- **Varianza cero**: eliminar columnas constantes — aportan nada
- **Correlación con target**: features con alta correlación son probablemente más útiles
- **Test estadístico**: F-score (numérico vs. numérico), chi-cuadrado (categórico vs. categórico), información mutua

### Métodos wrapper

Prueban subsets de features entrenando el modelo. Más precisos pero costosos.

**RFE (Recursive Feature Elimination)**: entrena, elimina la feature menos importante, repite hasta el número deseado.

### Métodos embedded

La selección ocurre durante el entrenamiento:
- **Lasso (L1)**: pone a cero los coeficientes de features irrelevantes
- **Random Forest / XGBoost**: importancia de features basada en splits
- **SHAP**: contribución de cada feature a cada predicción individual

```python
from sklearn.feature_selection import SelectKBest, f_regression, RFE
from sklearn.ensemble import RandomForestRegressor

# Filtro: top K por F-score
selector = SelectKBest(f_regression, k=10)
X_filtrado = selector.fit_transform(X_train, y_train)
features_elegidas = [f for f, s in zip(feature_names, selector.get_support()) if s]

# Embedded: importancia RF
rf = RandomForestRegressor(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
importancias = pd.Series(rf.feature_importances_, index=feature_names)
print(importancias.sort_values(ascending=False).head(10))
```

---

## 6. Datasets Desbalanceados

En clasificación, cuando una clase es mucho menos frecuente (fraude: 0.1%, enfermedad rara: 1%), el modelo tiende a ignorar la clase minoritaria porque predecir siempre la mayoritaria da alta accuracy. Este es el **problema del desbalanceo**.

**Class weights**: penaliza más los errores en la clase minoritaria. Simple y efectivo. La mayoría de algoritmos de sklearn aceptan `class_weight='balanced'`.

**Undersampling**: reducir la clase mayoritaria. Rápido pero desperdicia datos.

**SMOTE (Synthetic Minority Over-sampling Technique)**: genera nuevas muestras sintéticas de la clase minoritaria interpolando entre ejemplos existentes. Para cada ejemplo minoritario, crea puntos nuevos en los segmentos hacia sus $k$ vecinos más cercanos. No duplica — crea muestras sintéticas nuevas.

> [!caution] SMOTE solo en training
> Aplicar SMOTE antes del split contamina el conjunto de validación con muestras sintéticas derivadas del training. El error reportado será irrealmente optimista.

```python
from imblearn.over_sampling import SMOTE
from collections import Counter

print(f"Original: {Counter(y_train)}")

smote = SMOTE(random_state=42, k_neighbors=5)
X_bal, y_bal = smote.fit_resample(X_train, y_train)   # solo en train

print(f"Tras SMOTE: {Counter(y_bal)}")

# Alternativa: class_weight (más simple, sin generar datos)
from sklearn.linear_model import LogisticRegression
modelo = LogisticRegression(class_weight='balanced')
```

---

## 7. Data Augmentation

Cuando el dataset es pequeño, la **data augmentation** crea nuevas muestras mediante transformaciones que preservan el significado.

**Imágenes**: rotaciones, flips, zoom, cambios de brillo, recortes aleatorios. Un gato girado 15° sigue siendo un gato.

**Texto**: sustitución de sinónimos, back-translation (traducir y re-traducir), inserción/eliminación de palabras aleatorias.

**Audio**: cambio de pitch, adición de ruido, time stretching, desplazamiento temporal.

**Datos tabulares**: más delicada. Mixup (interpolación entre pares de ejemplos) puede usarse pero con cuidado — las relaciones entre columnas deben preservarse.

---

## 8. Generación de Datos Sintéticos

Cuando los datos reales son escasos o privados, se generan datos sintéticos que replican la distribución estadística sin exponer datos reales.

**CTGAN**: GAN entrenada para datos tabulares. Aprende la distribución conjunta de todas las columnas.

**SDV (Synthetic Data Vault)**: librería especializada para datos tabulares, relacionales y series de tiempo.

**Evaluación**: los datos sintéticos son útiles si (1) preservan distribuciones marginales, (2) preservan correlaciones entre columnas, y (3) un clasificador no puede distinguirlos de los reales ("real vs. sintético" test).

---

## Resumen

| Técnica | Cuándo | Riesgo |
|:--------|:-------|:-------|
| Min-Max | Rango fijo requerido | Sensible a outliers |
| Z-Score | Modelos lineales, SVM, PCA | — |
| Robust Scaler | Con outliers no eliminables | — |
| Imputación mediana | MCAR simple | Ignora relaciones entre vars |
| MICE / KNN | MAR complejo | Computacionalmente costoso |
| OHE | Nominal, baja cardinalidad | Muchas columnas si alta cardinalidad |
| Target Encoding | Alta cardinalidad | Data leakage si se aplica mal |
| SMOTE | Clasificación desbalanceada | Solo en training set |
| Log transform | Distribución sesgada positiva | — |

---

## Ejercicios

**C1.** Explica por qué calcular la media de una columna sobre el dataset completo (train+test) para imputar valores faltantes constituye data leakage.

**C2.** Tienes "ciudad de origen" con 800 categorías únicas. Argumenta cuál encoding usarías y por qué.

**C3.** Con 98% clase 0 y 2% clase 1, el modelo obtiene 98% de accuracy prediciendo siempre 0. ¿Qué métrica reportarías en su lugar? ¿Qué técnica de balanceo aplicarías?

**P1.** Con el dataset Titanic: crea un pipeline completo (imputer de mediana + OHE + StandardScaler) usando `sklearn.pipeline.Pipeline`. Verifica que no hay data leakage aplicando el pipeline con `fit_transform` en train y `transform` en test.

**P2.** Con el dataset `creditcard` (fraude bancario de Kaggle): compara precision, recall y F1 en la clase fraude usando: (a) sin balanceo, (b) `class_weight='balanced'`, (c) SMOTE. ¿Cuál da mejor recall en fraude?

---

## Ver también

- [[eda]] — exploración previa al preprocesamiento
- [[limpieza-de-datos]] — valores faltantes y outliers antes de transformar
- [[modelos-supervisados]] — los modelos que consumen estos datos preprocesados
- [[metricas]] — cómo evaluar modelos con datos desbalanceados

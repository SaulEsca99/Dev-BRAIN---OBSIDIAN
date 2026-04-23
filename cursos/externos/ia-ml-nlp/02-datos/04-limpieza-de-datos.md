---
tags: [datos, limpieza, preprocesamiento, outliers, encoding, nulos, pandas]
area: ciencia-de-datos
modulo: "02 - Datos"
created: 2026-04-22
repos: [carga-datos-python-ml, pln-expresiones-regulares]
---

# 🧹 Limpieza de Datos

> En un proyecto real de ML, el 80% del tiempo se va en limpiar datos. No es glamoroso, pero es lo que separa un modelo que funciona de uno que falla.

---

## ¿Por qué limpiar?

Los datos del mundo real son **sucios**:
- Formularios con campos vacíos → **valores nulos**
- Errores de captura → **outliers** (valor de edad = 999)
- Texto "CIUDAD", "ciudad", "Ciudad" → **inconsistencias**
- Columnas numéricas guardadas como texto → **tipo de dato incorrecto**

---

## 1. Diagnóstico inicial

Antes de limpiar, entiende qué tienes:

```python
import pandas as pd
import numpy as np

df = pd.read_csv('datos.csv')

# Vista general
print(df.shape)          # filas, columnas
print(df.dtypes)         # tipo de dato por columna
print(df.info())         # resumen con no-nulos

# Valores nulos
print(df.isnull().sum())  # cuántos nulos por columna
print(df.isnull().mean() * 100)  # porcentaje de nulos

# Duplicados
print(df.duplicated().sum())  # filas duplicadas
```

---

## 2. Manejo de Valores Nulos (Missing Values)

### Entender los tipos de nulidad

| Tipo | Descripción | Ejemplo |
|------|------------|---------|
| **MCAR** (Missing Completely At Random) | Falta aleatoriamente, sin patrón | Sensor que falló al azar |
| **MAR** (Missing At Random) | Falta según otra variable | Hombres no responden la pregunta de peso |
| **MNAR** (Missing Not At Random) | Falta por su propio valor | Personas con ingresos muy altos no responden |

### Estrategias

```python
# ❌ Estrategia 1: Eliminar filas con nulos (solo si son pocas, <5%)
df_limpio = df.dropna()

# ✅ Estrategia 2: Imputar con estadísticas (la más común)
# Numéricas → media o mediana
df['edad'].fillna(df['edad'].median(), inplace=True)
df['precio'].fillna(df['precio'].mean(), inplace=True)

# Categóricas → moda (valor más frecuente)
df['ciudad'].fillna(df['ciudad'].mode()[0], inplace=True)

# ✅ Estrategia 3: Imputación inteligente con sklearn
from sklearn.impute import SimpleImputer

imputer = SimpleImputer(strategy='median')  # o 'mean', 'most_frequent', 'constant'
X_imputed = imputer.fit_transform(X)

# ✅ Estrategia 4: Imputación avanzada (KNN)
from sklearn.impute import KNNImputer

knn_imputer = KNNImputer(n_neighbors=5)
X_imputed = knn_imputer.fit_transform(X)
```

> [!tip] ¿Cuándo eliminar vs imputar?
> - **< 5% de nulos** en una columna → eliminar las filas o imputar con media/mediana es igual de válido
> - **5-30% de nulos** → imputar (media, mediana o KNN)
> - **> 30% de nulos** → considera eliminar la **columna** completa, difícilmente tendrá valor predictivo

---

## 3. Detección y Manejo de Outliers

Los outliers son valores extremos que pueden distorsionar el modelo.

### Método 1: Regla del IQR (Rango Intercuartílico)

$$IQR = Q3 - Q1$$

$$\text{Límite inferior} = Q1 - 1.5 \times IQR$$
$$\text{Límite superior} = Q3 + 1.5 \times IQR$$

```python
Q1 = df['salario'].quantile(0.25)
Q3 = df['salario'].quantile(0.75)
IQR = Q3 - Q1

limite_inf = Q1 - 1.5 * IQR
limite_sup = Q3 + 1.5 * IQR

# Ver los outliers
outliers = df[(df['salario'] < limite_inf) | (df['salario'] > limite_sup)]
print(f"Outliers detectados: {len(outliers)}")

# Eliminarlos
df_sin_outliers = df[(df['salario'] >= limite_inf) & (df['salario'] <= limite_sup)]

# O capearlos (winsorizing) — más conservador
df['salario'] = df['salario'].clip(lower=limite_inf, upper=limite_sup)
```

### Método 2: Z-score

$$z = \frac{x - \mu}{\sigma}$$

Si |z| > 3, el valor está a más de 3 desviaciones estándar → outlier

```python
from scipy import stats

z_scores = np.abs(stats.zscore(df['salario']))
df_limpio = df[z_scores < 3]  # Mantener solo los que están ≤ 3σ
```

### Visualización de outliers

```python
import matplotlib.pyplot as plt
import seaborn as sns

# Boxplot — la mejor forma de visualizar outliers
sns.boxplot(x=df['salario'])
plt.title("Distribución de salarios (outliers = puntos fuera)")
plt.show()

# Histograma
df['salario'].hist(bins=50)
plt.title("Histograma de salarios")
plt.show()
```

---

## 4. Encoding de Variables Categóricas

Las variables de texto (categorías) NO pueden entrar directamente en los modelos de ML. Necesitan convertirse a números.

### Label Encoding — para variables ordinales (tienen orden)

```python
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder

# Cuando hay orden: bajo < medio < alto
df['educacion'] = df['educacion'].map({
    'primaria': 0,
    'secundaria': 1,
    'preparatoria': 2,
    'universidad': 3,
    'posgrado': 4
})

# O con OrdinalEncoder de sklearn
enc = OrdinalEncoder(categories=[['primaria','secundaria','universidad','posgrado']])
df['educacion_enc'] = enc.fit_transform(df[['educacion']])
```

### One-Hot Encoding — para variables nominales (sin orden)

```python
# Cuando NO hay orden: Ciudad A, Ciudad B, Ciudad C son iguales
# Crea una columna binaria por cada categoría

# Con pandas
df_encoded = pd.get_dummies(df, columns=['ciudad', 'genero'], drop_first=True)

# Con sklearn (mejor para pipelines)
from sklearn.preprocessing import OneHotEncoder

ohe = OneHotEncoder(sparse=False, drop='first')
ciudad_encoded = ohe.fit_transform(df[['ciudad']])
```

> [!warning] El problema de la alta cardinalidad
> Si una columna tiene 500 categorías únicas (ej: nombres de ciudades de todo México), One-Hot Encoding crea 499 columnas nuevas. En esos casos mejor usa **Target Encoding** o **Embedding**.

### Target Encoding — para alta cardinalidad

```python
# Reemplaza cada categoría por la media del target en esa categoría
target_mean = df.groupby('ciudad')['price'].mean()
df['ciudad_encoded'] = df['ciudad'].map(target_mean)
```

---

## 5. Escalado de Features Numéricas

Necesario para algoritmos sensibles a la magnitud: KNN, SVM, Regresión Logística, Redes Neuronales.

```python
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler

# StandardScaler → media=0, std=1 (general, bueno con outliers moderados)
scaler = StandardScaler()

# MinMaxScaler → rango [0, 1] (cuando no hay outliers)
scaler = MinMaxScaler()

# RobustScaler → usa mediana e IQR (más robusto ante outliers)
scaler = RobustScaler()

# IMPORTANTE: fit solo en train, transform en train y test
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)  # no fit_transform aquí
```

---

## 6. Pipeline completo de limpieza

```python
import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

# Definir qué columnas son numéricas y cuáles categóricas
columnas_num = ['edad', 'salario', 'experiencia']
columnas_cat = ['ciudad', 'genero', 'educacion']

# Pipeline para features numéricas
pipeline_num = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),  # 1. rellenar nulos
    ('scaler',  StandardScaler())                    # 2. normalizar
])

# Pipeline para features categóricas
pipeline_cat = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),  # 1. rellenar nulos
    ('encoder', OneHotEncoder(handle_unknown='ignore'))     # 2. one-hot
])

# Combinar los dos pipelines
preprocessor = ColumnTransformer([
    ('num', pipeline_num, columnas_num),
    ('cat', pipeline_cat, columnas_cat)
])

# Usar con un modelo
from sklearn.ensemble import RandomForestClassifier

pipeline_completo = Pipeline([
    ('preprocessor', preprocessor),
    ('model', RandomForestClassifier())
])

pipeline_completo.fit(X_train, y_train)
y_pred = pipeline_completo.predict(X_test)
```

---

## 🔗 Relacionado

- [[carga-datos-python-ml]] — repo con ejemplos de carga y limpieza
- [[pln-expresiones-regulares]] — limpieza de texto con regex (para datos de texto)
- [[03-ciclo-de-vida-del-dato]] — entender el dataset antes de limpiar
- [[05-analisis-exploratorio]] — EDA para detectar problemas de calidad
- [[06-flujo-de-trabajo-ml]] — el pipeline completo donde va la limpieza

---

## 📌 Resumen rápido

- **Nulos**: imputar con mediana (numéricos) o moda (categóricos). Solo eliminar si < 5%
- **Outliers**: detectar con IQR o Z-score. Capear (clip) es más seguro que eliminar
- **Encoding**: Label para ordinales, One-Hot para nominales (sin orden)
- **Escalar**: siempre antes de KNN, SVM, regresión. Usar `fit` solo en train
- **Pipeline**: encadenar todo con `sklearn.Pipeline` para evitar data leakage

---
tags: [datos, dataset, machine-learning, train-test-split, features, target]
area: ciencia-de-datos
modulo: "02 - Datos"
created: 2026-04-22
repos: [carga-datos-python-ml]
---

# 📦 Ciclo de Vida del Dato en ML

> Un modelo de ML solo es tan bueno como los datos que lo alimentan. "Garbage in, garbage out" — si los datos son malos, el modelo será malo sin importar qué algoritmo uses.

---

## ¿Qué es un Dataset?

Un dataset (conjunto de datos) es la materia prima de cualquier proyecto de ML. Es una tabla donde:
- Cada **fila** = una muestra, observación o ejemplo
- Cada **columna** = una característica (feature) o la variable que queremos predecir (target)

```
edad  | peso | altura | enfermo
------|------|--------|--------
25    | 70   | 1.75   | 0        ← muestra 1
40    | 85   | 1.80   | 1        ← muestra 2
30    | 60   | 1.65   | 0        ← muestra 3
```

```python
import pandas as pd

# Cargar un CSV
df = pd.read_csv('datos_pacientes.csv')

print(df.shape)    # → (1000, 4) → 1000 filas, 4 columnas
print(df.head())   # primeras 5 filas
print(df.dtypes)   # tipo de dato de cada columna
print(df.info())   # resumen completo
```

---

## 🏷️ Features vs Target

| Concepto | Símbolo | Descripción | Ejemplo |
|----------|---------|-------------|---------|
| **Features** (X) | Matriz X | Variables de entrada, lo que el modelo usa para predecir | edad, peso, altura |
| **Target** (y) | Vector y | Variable de salida, lo que queremos predecir | enfermo (0/1) |

```python
# Separar features del target
X = df.drop('enfermo', axis=1)  # todo menos la columna target
y = df['enfermo']                # solo la columna target

print(X.shape)  # → (1000, 3) → 1000 muestras, 3 features
print(y.shape)  # → (1000,)   → 1000 etiquetas
```

---

## ✂️ Train / Validation / Test Split

**El problema central**: si entrenamos y evaluamos con los mismos datos, el modelo "memoriza" en vez de aprender. Necesitamos datos separados para evaluar.

```
Dataset completo (100%)
    ├── Train set (70-80%)      ← el modelo APRENDE aquí
    ├── Validation set (10-15%) ← ajustamos hiperparámetros aquí
    └── Test set (10-15%)       ← evaluación FINAL, solo tocas una vez
```

```python
from sklearn.model_selection import train_test_split

# Split 80% train, 20% test
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,    # para reproducibilidad
    stratify=y          # mantiene la proporción de clases
)

print(f"Train: {X_train.shape}")  # → (800, 3)
print(f"Test:  {X_test.shape}")   # → (200, 3)
```

> [!warning] `random_state=42`
> Siempre usa un `random_state` fijo. Sin él, cada vez que ejecutas el código obtienes un split diferente, haciendo imposible comparar experimentos.

---

## ⚖️ Clases desbalanceadas

El problema más común: tienes 950 ejemplos "no enfermo" y solo 50 "enfermo". El modelo aprenderá a decir "sano" siempre y tendrá 95% de accuracy... sin aprender nada.

```python
print(y.value_counts())
# No enfermo: 950
# Enfermo:     50   ← ¡solo el 5%!
```

**Soluciones:**

```python
# 1. stratify en el split (mínimo que siempre debes hacer)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y  # mantiene 5% en ambas partes
)

# 2. Oversampling: crear muestras sintéticas de la clase minoritaria
from imblearn.over_sampling import SMOTE

smote = SMOTE(random_state=42)
X_res, y_res = smote.fit_resample(X_train, y_train)

# 3. class_weight: penalizar más los errores en la clase minoritaria
from sklearn.linear_model import LogisticRegression
modelo = LogisticRegression(class_weight='balanced')
```

> [!important] Métrica correcta con clases desbalanceadas
> Con clases desbalanceadas, la **accuracy es engañosa**. Usa **F1-score**, **Recall** o **AUC-ROC** en su lugar. Ver [[09-evaluacion-modelos]].

---

## 🧬 Tipos de Features

### Variables Numéricas (continuas)
- Edad, precio, temperatura, distancia
- Ya están en formato que sklearn puede usar directamente (tras normalizar)

### Variables Categóricas
- Color, ciudad, tipo de producto — texto que representa categorías
- **Necesitan encoding antes de usarse en ML**

```python
# Ordinal encoding (cuando hay orden: bajo < medio < alto)
df['educacion'] = df['educacion'].map({'primaria':0, 'secundaria':1, 'universidad':2})

# One-Hot Encoding (cuando NO hay orden: ciudad)
df_encoded = pd.get_dummies(df, columns=['ciudad'], drop_first=True)
```

### Variables de Texto
- Reviews de productos, tweets, artículos
- Requieren **vectorización** → ver [[12-vectorizacion]]

---

## 📋 Checklist: antes de entrenar un modelo

```
□ ¿Cuántas muestras tengo? (< 1000 → cuidado con DL)
□ ¿Hay valores nulos? → ver [[04-limpieza-de-datos]]
□ ¿Están las clases balanceadas?
□ ¿Los tipos de datos son correctos? (fecha como datetime, no string)
□ ¿Normalicé/estandaricé las features numéricas?
□ ¿Encodifiqué las variables categóricas?
□ ¿Separé train/test ANTES de cualquier preprocesamiento?
```

> [!caution] El error más común: Data Leakage
> Nunca uses el conjunto de **test** para ajustar tu preprocesamiento. Si calculas la media del dataset completo para normalizar y LUEGO haces el split, el test "contaminó" el train. Siempre: primero split, luego fit del scaler SOLO en train.
>
> ```python
> # ❌ MAL — leakage
> X_scaled = scaler.fit_transform(X)  # fit en TODO el dataset
> X_train, X_test = train_test_split(X_scaled, ...)
>
> # ✅ BIEN
> X_train, X_test = train_test_split(X, ...)
> X_train = scaler.fit_transform(X_train)   # fit solo en train
> X_test = scaler.transform(X_test)         # solo transform en test
> ```

---

## 🔗 Relacionado

- [[carga-datos-python-ml]] — repo con implementación en Python
- [[04-limpieza-de-datos]] — siguiente paso: limpiar el dataset
- [[05-analisis-exploratorio]] — explorar los datos antes de modelar
- [[06-flujo-de-trabajo-ml]] — todo esto dentro del pipeline de ML

---

## 📌 Resumen rápido

- **Dataset** = tabla de filas (muestras) × columnas (features + target)
- **X** = features (entradas), **y** = target (salida a predecir)
- **Split**: 80% train / 20% test. Siempre con `stratify` y `random_state`
- **Data Leakage**: el error FATAL — nunca dejes que el test informe el train
- **Clases desbalanceadas**: usa SMOTE o `class_weight='balanced'`
- **Variables categóricas**: necesitan encoding antes de ML

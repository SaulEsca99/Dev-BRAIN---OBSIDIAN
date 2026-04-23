---
tags: [ml, sklearn, pipeline, machine-learning, flujo, cross-validation]
area: machine-learning
modulo: "03 - Machine Learning"
created: 2026-04-22
repos: [carga-datos-python-ml, algoritmos-distancias-ml]
---

# ⚙️ Flujo de Trabajo Completo en Machine Learning

> El ML no es magia. Es un proceso sistemático y repetible. Aprender este flujo es lo más importante que puedes hacer.

---

## El Pipeline de ML — Vista General

```
1. DATOS       →  Cargar y explorar el dataset
2. LIMPIEZA    →  Nulos, outliers, encoding
3. FEATURES    →  Selección y transformación de variables
4. SPLIT       →  Train / Test (80/20)
5. MODELO      →  Elegir y entrenar el algoritmo
6. EVALUACIÓN  →  Medir qué tan bueno es
7. TUNING      →  Ajustar hiperparámetros
8. PRODUCCIÓN  →  Guardar y desplegar el modelo
```

---

## 1. Cargar y explorar

```python
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

# Cargar
df = pd.read_csv('datos.csv')

# Exploración básica
print(df.shape)
print(df.describe())
print(df.isnull().sum())
```

---

## 2. Preparar features y target

```python
# Separar X (features) y y (target)
X = df.drop('precio', axis=1)
y = df['precio']

# Split train/test
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)
```

---

## 3. Crear el Pipeline de preprocesamiento

```python
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

# Columnas por tipo
num_features = ['edad', 'experiencia', 'kilometros']
cat_features = ['ciudad', 'marca', 'modelo']

# Sub-pipeline numérico
num_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

# Sub-pipeline categórico
cat_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore', sparse=False))
])

# Combinar
preprocessor = ColumnTransformer([
    ('num', num_pipeline, num_features),
    ('cat', cat_pipeline, cat_features)
])
```

---

## 4. Entrenar el modelo

```python
from sklearn.ensemble import RandomForestRegressor

# Pipeline completo: preprocesamiento + modelo
pipeline = Pipeline([
    ('prep', preprocessor),
    ('model', RandomForestRegressor(n_estimators=100, random_state=42))
])

# Entrenamiento
pipeline.fit(X_train, y_train)
```

---

## 5. Evaluar el modelo

```python
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

# Predicciones en test
y_pred = pipeline.predict(X_test)

# Métricas
mae  = mean_absolute_error(y_test, y_pred)
rmse = mean_squared_error(y_test, y_pred, squared=False)
r2   = r2_score(y_test, y_pred)

print(f"MAE:  {mae:.2f}")   # Error promedio en las mismas unidades del target
print(f"RMSE: {rmse:.2f}")  # Penaliza más los errores grandes
print(f"R²:   {r2:.4f}")    # 1.0 = perfecto, 0.0 = igual que la media
```

---

## 6. Cross-Validation — Evaluación más confiable

Un solo split puede ser "afortunado". La validación cruzada evalúa el modelo K veces con diferentes splits.

```
Dataset:   [------------------------------------------------------------]
Fold 1:    [TEST ][         TRAIN                                      ]
Fold 2:    [     ][TEST][            TRAIN                             ]
Fold 3:    [          ][TEST][                 TRAIN                   ]
           ...
Score final = promedio de todos los folds
```

```python
from sklearn.model_selection import cross_val_score, KFold

cv = KFold(n_splits=5, shuffle=True, random_state=42)

scores = cross_val_score(
    pipeline, X_train, y_train,
    cv=cv,
    scoring='r2'    # o 'accuracy', 'f1', 'neg_mean_squared_error'
)

print(f"R² por fold: {scores}")
print(f"R² promedio: {scores.mean():.4f} ± {scores.std():.4f}")
```

---

## 7. Ajuste de Hiperparámetros

Los **hiperparámetros** son las configuraciones del algoritmo que tú defines (no aprende de los datos). Ejemplo: `n_neighbors` en KNN, `n_estimators` en Random Forest.

### Grid Search — Probar todas las combinaciones

```python
from sklearn.model_selection import GridSearchCV

# Definir la cuadrícula de hiperparámetros
param_grid = {
    'model__n_estimators': [50, 100, 200],
    'model__max_depth': [None, 5, 10, 20],
    'model__min_samples_split': [2, 5, 10]
}

grid_search = GridSearchCV(
    pipeline,
    param_grid,
    cv=5,
    scoring='r2',
    n_jobs=-1,       # usar todos los CPU
    verbose=1
)

grid_search.fit(X_train, y_train)

print(f"Mejores parámetros: {grid_search.best_params_}")
print(f"Mejor R²: {grid_search.best_score_:.4f}")

# Usar el mejor modelo
mejor_modelo = grid_search.best_estimator_
```

### Randomized Search — Más rápido para espacios grandes

```python
from sklearn.model_selection import RandomizedSearchCV
from scipy.stats import randint

param_dist = {
    'model__n_estimators': randint(50, 500),
    'model__max_depth': [None, 5, 10, 20, 30],
    'model__min_samples_split': randint(2, 20)
}

random_search = RandomizedSearchCV(
    pipeline,
    param_dist,
    n_iter=50,       # probar 50 combinaciones aleatorias (no todas)
    cv=5,
    scoring='r2',
    random_state=42,
    n_jobs=-1
)

random_search.fit(X_train, y_train)
```

---

## 8. Guardar y cargar el modelo

```python
import joblib

# Guardar
joblib.dump(mejor_modelo, 'modelo_final.pkl')
print("Modelo guardado.")

# Cargar (en producción, en otro script)
modelo_cargado = joblib.load('modelo_final.pkl')
nueva_prediccion = modelo_cargado.predict(nuevos_datos)
```

---

## 9. Overfitting vs Underfitting

| Problema | Descripción | Señal | Solución |
|----------|------------|-------|----------|
| **Underfitting** | Modelo demasiado simple | Train bajo, Test bajo | Modelo más complejo, más features |
| **Overfitting** | Modelo demasiado complejo | Train alto, Test bajo | Regularización, más datos, reducir complejidad |
| **Buen ajuste** | Balance ideal | Train ≈ Test, ambos altos | 🎯 |

```python
# Comparar train vs test para detectar overfit/underfit
train_score = pipeline.score(X_train, y_train)
test_score  = pipeline.score(X_test, y_test)

print(f"Train R²: {train_score:.4f}")
print(f"Test R²:  {test_score:.4f}")
print(f"Diferencia: {train_score - test_score:.4f}")
# Diferencia > 0.1 sugiere overfitting
```

---

## 🔗 Relacionado

- [[carga-datos-python-ml]] — repo con ejemplos de carga y preprocesamiento
- [[algoritmos-distancias-ml]] — KNN como caso de uso de este pipeline
- [[04-limpieza-de-datos]] — limpieza que va dentro del pipeline
- [[09-evaluacion-modelos]] — métricas detalladas de evaluación
- [[07-algoritmos-distancia]] — KNN con este mismo flujo

---

## 📌 Resumen rápido

1. **Cargar → Limpiar → Split → Pipeline → Entrenar → Evaluar → Tuning**
2. `sklearn.Pipeline` encadena preprocesamiento + modelo sin data leakage
3. `cross_val_score` es más confiable que un solo split train/test
4. `GridSearchCV` mejora hiperparámetros. `RandomizedSearchCV` es más rápido
5. **Overfitting**: train >> test. **Underfitting**: ambos bajos
6. `joblib.dump()` para guardar el modelo entrenado

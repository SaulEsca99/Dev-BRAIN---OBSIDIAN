---
tags: [ml, datos, pandas, eda, python, proyecto-github]
lenguajes: [python]
github: "https://github.com/SaulEsca99/Carga-de-datos-en-Python---ML"
estado: completado
tipo: proyecto-academico
---

# Carga de Datos en Python — ML 📦

> Técnicas de carga, exploración y preprocesamiento de datasets para Machine Learning. Base de cualquier proyecto de ML.

---

## 🎯 Contenido

### 1. Carga de datos

```python title:"Cargar datos con Pandas"
import pandas as pd

# CSV
df = pd.read_csv('datos.csv')

# Excel
df = pd.read_excel('datos.xlsx')

# JSON
df = pd.read_json('datos.json')

# Desde URL (dataset público)
url = "https://raw.githubusercontent.com/.../iris.csv"
df = pd.read_csv(url)
```

### 2. Exploración inicial (EDA)

```python title:"EDA — Exploración inicial"
df.shape            # dimensiones: (filas, columnas)
df.dtypes           # tipos de datos por columna
df.describe()       # estadísticas básicas
df.isnull().sum()   # valores nulos por columna
df.value_counts()   # distribución de clases (clasificación)
```

### 3. Visualización exploratoria

```python title:"Visualización EDA"
import matplotlib.pyplot as plt
import seaborn as sns

# Distribución de features
sns.histplot(df['columna'])

# Correlaciones
sns.heatmap(df.corr(), annot=True)

# Boxplots (detectar outliers)
df.boxplot()
```

### 4. Preprocesamiento

```python title:"Preprocesamiento completo" hl:3,7,11
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer

# Valores nulos → imputar con media
imputer = SimpleImputer(strategy='mean')
X = imputer.fit_transform(X)             # ← siempre antes de escalar

# Normalización
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)       # ← solo fit en train!

# Variables categóricas → numéricas
le = LabelEncoder()
y = le.fit_transform(y_categorica)
```

---

## 🚦 Pipeline de preprocesamiento completo

```text title:"Pipeline ML — orden obligatorio"
Datos raw → Limpieza → Imputación → Encoding → Normalización → Train/Test Split
```

---

## 🔗 Relacionado

- [[aprendizaje-de-maquina]] — Sem. 5
- [[algoritmos-distancias-ml]] — siguiente paso: modelado
- [[pln-vectorizacion-documentos]] — preprocesamiento para texto
- [[python]] — Pandas, NumPy, Matplotlib, Seaborn

## 📍 Repositorio
[github.com/SaulEsca99/Carga-de-datos-en-Python---ML](https://github.com/SaulEsca99/Carga-de-datos-en-Python---ML)

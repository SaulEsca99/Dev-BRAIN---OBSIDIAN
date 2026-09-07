---
tags: [eda, analisis-exploratorio, estadistica-descriptiva, distribucion, correlacion, outliers, visualizacion]
area: ml-clasico
tema: "Análisis Exploratorio de Datos (EDA)"
subtemas: [estadistica-descriptiva, distribuciones, correlacion, outliers, analisis-univariado, analisis-bivariado, visualizacion]
related: [[ciclo-de-vida-del-dato], [limpieza-de-datos], [preprocesamiento], [fundamentos-ml]]
created: 2026-05-27
---

# Análisis Exploratorio de Datos (EDA)

> El EDA es el proceso de examinar un dataset antes de construir cualquier modelo. Su objetivo es entender la estructura, distribuciones y relaciones en los datos — porque un modelo entrenado sobre datos que no entiendes es una caja negra construida sobre arena.

---

## ¿Por Qué Explorar Antes de Modelar?

El EDA previene el error más costoso en ML: invertir semanas entrenando modelos sobre datos que tienen problemas no detectados. Un practicante experimentado pasa el 60-80% de su tiempo en la fase de datos. El EDA es el corazón de esa fase.

El EDA permite:
- **Detectar errores** antes de que distorsionen el modelo
- **Entender distribuciones** — si una variable es muy sesgada, muchos modelos asumen normalidad y pueden fallar
- **Descubrir relaciones** entre variables — correlaciones altas sugieren redundancia
- **Generar hipótesis** sobre qué features serán más útiles
- **Calibrar expectativas** — entender cuánta señal real hay en los datos

---

## 1. Primer Contacto con el Dataset

El primer paso es conocer la estructura básica antes de cualquier cálculo:

```python
import pandas as pd
import numpy as np

df = pd.read_csv("housing.csv")

# Dimensiones y tipos
print(f"Forma: {df.shape}")               # (filas, columnas)
print(df.dtypes.value_counts())           # cuántas columnas de cada tipo

# Valores faltantes
faltantes = df.isnull().sum()
pct = (faltantes / len(df) * 100).round(2)
nulos = pd.DataFrame({'n': faltantes, '%': pct}).query('n > 0').sort_values('%', ascending=False)
print(nulos)

# Variables constantes (aportan nada al modelo)
ctes = [c for c in df.columns if df[c].nunique() <= 1]
print(f"Variables constantes: {ctes}")
```

---

## 2. Estadística Descriptiva

La estadística descriptiva resume cada variable numérica con un conjunto de números representativos.

### Medidas de tendencia central

**Media** $\bar{x}$: el promedio. Sensible a outliers — si 9 salarios son $30k y uno es $2M, la media es $227k, un valor que no representa a nadie.

$$\bar{x} = \frac{1}{n}\sum_{i=1}^n x_i$$

**Mediana**: el valor central en los datos ordenados. Robusta ante outliers — en el ejemplo anterior, la mediana sería $30k.

**Moda**: el valor más frecuente. Más útil para variables categóricas.

### Medidas de dispersión

**Desviación estándar** $\sigma$: cuánto se alejan los valores de la media, en las mismas unidades que los datos.

$$\sigma = \sqrt{\frac{1}{n}\sum_{i=1}^n (x_i - \bar{x})^2}$$

**Rango intercuartil (IQR)**: $Q_3 - Q_1$. El rango del 50% central de los datos. No se ve afectado por outliers.

### Asimetría y curtosis

La **asimetría** (*skewness*) mide la cola de la distribución:
- Positiva (cola derecha): media > mediana. Típico en salarios, precios, tiempos de espera.
- Negativa (cola izquierda): media < mediana.

La **curtosis** mide el peso de las colas vs. la distribución normal. Alta curtosis = más eventos extremos.

```python
precio = df['SalePrice']

print(f"Media:     ${precio.mean():>12,.2f}")
print(f"Mediana:   ${precio.median():>12,.2f}")
print(f"Std:       ${precio.std():>12,.2f}")
print(f"IQR:       ${precio.quantile(0.75) - precio.quantile(0.25):>12,.2f}")
print(f"Asimetría: {precio.skew():>12.4f}")
print(f"Curtosis:  {precio.kurt():>12.4f}")
```

---

## 3. Análisis Univariado

El análisis univariado examina cada variable de forma independiente.

### Variables numéricas — histograma y boxplot

El **histograma** muestra la distribución de frecuencias dividiendo el rango en intervalos. Lo que buscamos: forma general (simétrica, sesgada, bimodal), outliers (barras aisladas), y gaps que puedan indicar errores de medición.

El **boxplot** muestra mediana, cuartiles y outliers compactamente. La caja va de Q1 a Q3, los bigotes hasta $Q1 - 1.5 \times IQR$ y $Q3 + 1.5 \times IQR$. Los puntos fuera son candidatos a outlier.

### Variables categóricas — frecuencias

Para variables categóricas, el análisis se centra en la frecuencia de cada categoría. Buscar: categorías muy poco frecuentes (candidatas a agrupar en "otros") y distribución uniforme vs. muy sesgada.

```python
import matplotlib.pyplot as plt
import seaborn as sns

# Univariado numérico
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
sns.histplot(precio, kde=True, ax=ax1)
ax1.set_title("Distribución del precio")
sns.boxplot(y=precio, ax=ax2)
ax2.set_title("Boxplot — outliers visibles")
plt.tight_layout()

# Univariado categórico
conteos = df['MSZoning'].value_counts()
raras = conteos[conteos / len(df) < 0.01]    # categorías con < 1%
print(f"Categorías raras (<1%): {list(raras.index)}")
```

---

## 4. Análisis Bivariado — Correlación

El análisis bivariado examina las relaciones entre pares de variables.

### Correlación de Pearson

Mide la fuerza de la relación **lineal** entre dos variables numéricas:

$$r = \frac{\sum_i (x_i - \bar{x})(y_i - \bar{y})}{\sigma_x \sigma_y} \in [-1, 1]$$

- $|r| > 0.7$: correlación fuerte
- $0.3 < |r| < 0.7$: moderada
- $|r| < 0.3$: débil

> [!warning] Correlación ≠ Causalidad
> Las ventas de helado y los ahogamientos en el mar están correlacionados — la causa común es el calor. Nunca inferir causalidad solo de correlación.

**Correlación de Spearman**: versión robusta basada en rangos. Detecta relaciones monótonas (no solo lineales) y funciona mejor con outliers.

### Variable numérica vs. categórica

Usar boxplots por grupo para ver si una categoría está asociada a valores distintos del target.

```python
# Correlación con el target
corr = df.select_dtypes('number').corr()['SalePrice'].abs().sort_values(ascending=False)
print("Top 10 correlacionadas con precio:")
print(corr.head(10))

# Heatmap (solo las 12 más correlacionadas)
top = corr.head(12).index
plt.figure(figsize=(10, 8))
sns.heatmap(df[top].corr(), annot=True, fmt='.2f',
            cmap='coolwarm', center=0, vmin=-1, vmax=1,
            mask=np.triu(np.ones((len(top), len(top)), dtype=bool)))
plt.title("Correlaciones — Top features")
plt.tight_layout()
```

---

## 5. Análisis Multivariado

Examina relaciones entre 3+ variables simultáneamente.

**Pair plot**: muestra todas las combinaciones de pares en una grilla. Práctico con máximo 8-10 variables.

**PCA para visualización**: comprime muchas dimensiones a 2 para poder graficar, preservando la estructura global de los datos.

```python
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

vars_clave = ['SalePrice', 'GrLivArea', 'GarageCars', 'TotalBsmtSF', 'FullBath']
sns.pairplot(df[vars_clave].dropna(), diag_kind='kde', plot_kws={'alpha': 0.4})

# PCA a 2D
datos_num = df.select_dtypes('number').dropna(axis=1)
X_scaled = StandardScaler().fit_transform(datos_num)
pca = PCA(n_components=2)
componentes = pca.fit_transform(X_scaled)
print(f"Varianza explicada: {pca.explained_variance_ratio_.sum()*100:.1f}%")
```

---

## 6. Detección de Outliers

Un **outlier** es un valor que difiere significativamente del patrón general. Pueden ser errores o eventos reales e informativos (fraude, falla industrial).

**Método IQR**: valores fuera de $[Q1 - 1.5 \times IQR,\ Q3 + 1.5 \times IQR]$.

**Z-Score**: valores con $|z| > 3$. Solo válido para distribuciones aproximadamente normales.

```python
def outliers_iqr(serie, factor=1.5):
    Q1, Q3 = serie.quantile([0.25, 0.75])
    IQR = Q3 - Q1
    return (serie < Q1 - factor * IQR) | (serie > Q3 + factor * IQR)

out = outliers_iqr(precio)
print(f"Outliers por IQR: {out.sum()} ({out.mean()*100:.1f}%)")
print(precio[out].sort_values(ascending=False).head())
```

---

## Checklist del EDA

| Pregunta | Herramienta |
|:---------|:-----------|
| ¿Dimensiones del dataset? | `df.shape` |
| ¿Tipos de dato? | `df.dtypes` |
| ¿Valores faltantes? | `df.isnull().sum()` |
| ¿Variables constantes? | `df.nunique()` |
| ¿Distribuciones de numéricas? | Histograma, boxplot |
| ¿Outliers? | IQR, Z-score |
| ¿Correlación con el target? | Heatmap |
| ¿Variables muy correlacionadas entre sí? | Heatmap |
| ¿Categorías raras? | `value_counts()` |
| ¿Target balanceado (clasificación)? | `value_counts(normalize=True)` |

---

## Ejercicios

**C1.** ¿Por qué la media puede ser engañosa en distribuciones sesgadas? Da un ejemplo de un dominio real donde reportarías la mediana en lugar de la media.

**C2.** Dos features tienen correlación de Pearson 0.02 pero una es el cuadrado de la otra ($y = x^2$). ¿Por qué la correlación es casi cero si la relación es perfecta?

**C3.** En un dataset de detección de fraude con 0.1% de casos positivos, el modelo predice siempre "no fraude" y obtiene 99.9% de accuracy. ¿Cómo lo detectarías durante el EDA?

**P1.** Con `sns.load_dataset('tips')`: estadística descriptiva de todas las variables, distribución de `total_bill` y `tip`, correlación entre variables numéricas, boxplot de `tip` por `day` y `time`. ¿Qué factores parecen más relacionados con la propina?

**P2.** Con `california_housing` de sklearn: detecta outliers en `MedHouseVal` usando IQR y Z-score. ¿Cuál método detecta más? ¿Coinciden en los mismos valores?

---

## Ver también

- [[ciclo-de-vida-del-dato]] — cómo se recolectan los datos antes del EDA
- [[limpieza-de-datos]] — tratar los problemas detectados durante el EDA
- [[preprocesamiento]] — normalización, encoding y feature engineering
- [[fundamentos-ml]] — cómo el entendimiento de los datos guía la elección del modelo

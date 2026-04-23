---
tags: [eda, exploracion, pandas, matplotlib, seaborn, estadistica, visualizacion]
area: ciencia-de-datos
modulo: "02 - Datos"
created: 2026-04-22
repos: [carga-datos-python-ml]
---

# 🔍 Análisis Exploratorio de Datos (EDA)

> "Los datos que no explorar son datos que no entiendes. Un modelo ciego siempre sorprende, y no siempre de buena manera."

El EDA es el proceso de **explorar y entender el dataset** ANTES de construir cualquier modelo. Es como leer el manual antes de usar una herramienta.

---

## ¿Para qué sirve el EDA?

- Detectar **errores** de calidad antes de que afecten el modelo
- Entender la **distribución** de los datos
- Encontrar **correlaciones** entre variables
- Identificar **outliers** y valores anómalos
- Generar **hipótesis** sobre qué features serán útiles

---

## 1. Primera mirada al dataset

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

plt.style.use('ggplot')  # estilo visual más agradable

df = pd.read_csv('datos.csv')

# El panorama general
print(df.shape)         # (filas, columnas)
print(df.dtypes)        # tipo por columna
print(df.head(10))      # primeras 10 filas
print(df.tail(5))       # últimas 5 filas
print(df.sample(5))     # 5 filas aleatorias

# Resumen estadístico completo
print(df.describe())
# Incluye: count, mean, std, min, 25%, 50%, 75%, max
```

**Salida típica de `describe()`:**
```
       edad      salario  experiencia
count  1000.00  1000.00    1000.00
mean     32.50  45000.00      5.20
std       8.45  15000.00      3.80
min      18.00  15000.00      0.00
25%      26.00  35000.00      2.00
50%      32.00  43000.00      5.00    ← mediana
75%      39.00  54000.00      8.00
max      65.00 180000.00     35.00   ← posible outlier
```

---

## 2. Análisis de Variables Individuales (Univariado)

### Variables Numéricas

```python
columnas_num = df.select_dtypes(include=[np.number]).columns

# Histogramas de todas las variables numéricas
df[columnas_num].hist(figsize=(15, 10), bins=30)
plt.suptitle("Distribuciones")
plt.tight_layout()
plt.show()

# Boxplots para ver outliers
fig, axes = plt.subplots(1, len(columnas_num), figsize=(15, 5))
for i, col in enumerate(columnas_num):
    axes[i].boxplot(df[col].dropna())
    axes[i].set_title(col)
plt.tight_layout()
plt.show()

# Estadísticas de asimetría
for col in columnas_num:
    print(f"{col}: skewness={df[col].skew():.2f}, kurtosis={df[col].kurtosis():.2f}")
```

> [!tip] Interpretar la asimetría (skewness)
> - **skewness ≈ 0**: distribución simétrica (como normal)
> - **skewness > 1**: cola larga a la derecha (muchos valores bajos, pocos muy altos) → posibles outliers altos
> - **skewness < -1**: cola larga a la izquierda

### Variables Categóricas

```python
columnas_cat = df.select_dtypes(include=['object']).columns

for col in columnas_cat:
    print(f"\n{'='*40}")
    print(f"Columna: {col}")
    print(f"  Valores únicos: {df[col].nunique()}")
    print(df[col].value_counts().head(10))

# Gráfica de barras para cada categórica
for col in columnas_cat:
    if df[col].nunique() < 20:  # solo si hay pocas categorías
        df[col].value_counts().plot(kind='bar', figsize=(10, 4))
        plt.title(f"Distribución de {col}")
        plt.ylabel("Frecuencia")
        plt.show()
```

---

## 3. Análisis de la Variable Target

La variable target merece un análisis propio:

```python
target = 'compra'  # o 'precio', 'enfermo', etc.

# Clasificación: distribución de clases
if df[target].nunique() < 10:
    print("Balance de clases:")
    print(df[target].value_counts())
    print(df[target].value_counts(normalize=True) * 100)  # porcentajes

    df[target].value_counts().plot(kind='bar', color=['#3498db', '#e74c3c'])
    plt.title(f"Distribución de {target}")
    plt.ylabel("Cantidad")
    plt.show()

# Regresión: distribución de valores
else:
    df[target].hist(bins=50)
    plt.title(f"Distribución de {target}")
    plt.show()
```

---

## 4. Análisis Bivariado — Relaciones entre variables

### Numérica vs Numérica: Correlaciones

```python
# Matriz de correlación
correlaciones = df[columnas_num].corr()

# Heatmap — la visualización más informativa
plt.figure(figsize=(10, 8))
sns.heatmap(
    correlaciones,
    annot=True,         # mostrar los números
    fmt='.2f',          # 2 decimales
    cmap='coolwarm',    # azul=negativo, rojo=positivo
    vmin=-1, vmax=1,    # escala completa
    square=True
)
plt.title("Matriz de Correlaciones")
plt.tight_layout()
plt.show()
```

**Interpretar coeficiente de Pearson (r):**
| r | Interpretación |
|---|----------------|
| 1.0 | Correlación positiva perfecta |
| 0.7 a 1.0 | Correlación positiva fuerte |
| 0.3 a 0.7 | Correlación positiva moderada |
| -0.3 a 0.3 | Sin correlación significativa |
| -0.7 a -0.3 | Correlación negativa moderada |
| -1.0 a -0.7 | Correlación negativa fuerte |

> [!warning] Correlación ≠ Causalidad
> Que dos variables correlacionen NO significa que una cause la otra. El número de helados vendidos correlaciona con los ahogamientos en playa — ambos aumentan en verano, pero los helados no causan ahogamientos.

### Scatter plots — ver la relación visualmente

```python
# Pairplot: scatter de todas las variables numéricas entre sí
sns.pairplot(df[columnas_num + [target]], hue=target, diag_kind='kde')
plt.suptitle("Relaciones entre variables", y=1.02)
plt.show()

# Scatter de dos variables específicas
plt.scatter(df['experiencia'], df['salario'], alpha=0.5, c='steelblue')
plt.xlabel("Años de experiencia")
plt.ylabel("Salario")
plt.title("Experiencia vs Salario")
plt.show()
```

### Numérica vs Categórica

```python
# Boxplot: distribución de numérica por categoría
sns.boxplot(x='educacion', y='salario', data=df, palette='Set2')
plt.title("Salario por nivel de educación")
plt.show()

# Violinplot: más detallado que el boxplot
sns.violinplot(x='genero', y='salario', data=df)
plt.show()

# Media del target por categoría
df.groupby('ciudad')['salario'].mean().sort_values(ascending=False).plot(kind='barh')
plt.title("Salario promedio por ciudad")
plt.show()
```

---

## 5. Detección de Valores Faltantes — Visualización

```python
import missingno as msno

# Mapa de calor de nulos
msno.heatmap(df)
plt.title("Patrón de valores nulos")
plt.show()

# Barra de completitud por columna
msno.bar(df, color='steelblue')
plt.title("Completitud por columna")
plt.show()
```

---

## 6. Checklist de EDA completo

```
✅ 1. df.shape, df.dtypes, df.info()
✅ 2. df.describe() para estadísticas de numéricas
✅ 3. isnull().sum() para nulos por columna
✅ 4. duplicated().sum() para filas repetidas
✅ 5. Histogramas de cada variable numérica
✅ 6. value_counts() de cada variable categórica
✅ 7. Distribución del target (¿balanceado?)
✅ 8. Heatmap de correlaciones
✅ 9. Pairplot o scatter plots clave
✅ 10. Boxplots para detectar outliers
✅ 11. Nota de hipóteses: ¿qué features parecen importantes?
```

---

## 🔗 Relacionado

- [[carga-datos-python-ml]] — repo con código de carga y exploración
- [[04-limpieza-de-datos]] — qué hacer con los problemas que encontraste
- [[03-ciclo-de-vida-del-dato]] — entender el dataset antes de explorar
- [[06-flujo-de-trabajo-ml]] — cómo el EDA informa el pipeline de ML

---

## 📌 Resumen rápido

- EDA = entender los datos **antes** de modelar
- **Univariado**: histogramas, boxplots, value_counts por columna individual
- **Bivariado**: heatmap de correlaciones, scatter plots, boxplot por categoría
- **Target**: siempre analiza su distribución. ¿Está balanceado?
- **Correlación**: r cercano a ±1 = relación fuerte. r ≈ 0 = no hay relación
- **La herramienta más útil**: seaborn heatmap de correlaciones

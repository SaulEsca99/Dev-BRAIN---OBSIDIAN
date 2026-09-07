---
tags: [limpieza-datos, valores-faltantes, MCAR, MAR, MNAR, outliers, IQR, zscore, duplicados, calidad-datos, imputacion]
area: ml-clasico
tema: "Limpieza y Calidad de Datos"
subtemas: [calidad-datos, valores-faltantes, MCAR, MAR, MNAR, outliers, duplicados, inconsistencias, validacion-esquema]
related: [[ciclo-de-vida-del-dato], [eda], [preprocesamiento], [fundamentos-ml]]
created: 2026-05-27
---

# Limpieza y Calidad de Datos

> Un dataset rara vez llega limpio. Los datos del mundo real están llenos de valores faltantes, errores de captura, duplicados y outliers. La limpieza de datos no es una tarea mecánica — cada decisión (eliminar vs. imputar, descartar vs. corregir) afecta directamente lo que el modelo puede aprender y cómo generaliza.

---

## ¿Por Qué la Calidad de los Datos Importa?

Los modelos de ML aprenden patrones a partir de los datos. Si esos datos tienen errores sistemáticos, el modelo los aprenderá como si fueran patrones reales. Una columna de temperatura con valores de "-999" (código típico de "dato faltante" en sistemas legados) enseñará al modelo que las temperaturas de -999°C están correlacionadas con otros eventos — y eso distorsionará todas sus predicciones.

La calidad de un dataset se evalúa en cinco dimensiones:

- **Completitud**: ¿están presentes todos los valores esperados?
- **Consistencia**: ¿los valores son coherentes entre sí? (edad=150, fecha de nacimiento en el futuro)
- **Exactitud**: ¿los valores representan la realidad? (precio negativo, coordenadas imposibles)
- **Unicidad**: ¿hay registros duplicados?
- **Validez**: ¿los valores respetan el dominio y formato esperado? (email sin "@", código postal de 3 dígitos)

---

## 1. Valores Faltantes

### Tipos de datos faltantes

Antes de imputar, hay que entender **por qué** falta el dato. La estrategia correcta depende del mecanismo de faltante:

**MCAR (Missing Completely At Random)**: el dato falta completamente al azar, sin ninguna relación con otras variables ni con el valor que habría tenido. Ejemplo: un sensor falla por una fluctuación eléctrica aleatoria. Se puede imputar o eliminar filas con bajo riesgo de sesgo.

**MAR (Missing At Random)**: la probabilidad de que falte el dato depende de otras variables observables, pero no del valor faltante mismo. Ejemplo: los hombres tienden a no reportar su peso más que las mujeres, pero dado el género, el peso no-reportado es similar al reportado. Se puede imputar usando las variables relacionadas.

**MNAR (Missing Not At Random)**: el valor falta precisamente porque es extremo o sensible. Ejemplo: personas con ingresos muy altos o muy bajos no reportan sus ingresos. El dato faltante en sí es informativo — imputar sin tenerlo en cuenta introduce sesgo.

### Detectar el mecanismo

Distinguir MCAR de MAR de MNAR no es fácil y generalmente requiere conocimiento del dominio. Algunas pistas:

- Si la tasa de faltantes varía según grupos (género, región, época del año) → probable MAR
- Si los registros completos difieren sistemáticamente de los incompletos en el target → probable MNAR
- Si no hay patrón observable → posible MCAR

```python
import pandas as pd
import numpy as np

df = pd.read_csv("datos.csv")

# 1. Resumen de valores faltantes
faltantes = df.isnull().sum()
pct = (faltantes / len(df) * 100).round(2)
resumen = pd.DataFrame({'conteo': faltantes, 'porcentaje': pct})
resumen = resumen[resumen['conteo'] > 0].sort_values('porcentaje', ascending=False)
print(resumen)

# 2. ¿La tasa de faltantes varía por grupo? (pista de MAR)
# Si 'ingreso' falta más en un género que en otro → MAR respecto a género
if 'genero' in df.columns and 'ingreso' in df.columns:
    tasa_por_grupo = df.groupby('genero')['ingreso'].apply(
        lambda x: x.isnull().mean() * 100
    )
    print("\nTasa de faltantes en ingreso por género:")
    print(tasa_por_grupo.round(2))
```

### Estrategias de imputación

**Eliminar filas**: solo justificado cuando los datos son MCAR y la proporción es pequeña (< 5%). Eliminar muchas filas puede sesgar el análisis hacia los casos más "fáciles" (los que tienen datos completos).

**Eliminar columnas**: si más del 50-70% de los valores faltan en una columna, esa columna probablemente no aporta suficiente información. Pero primero verificar si el hecho de que falte es informativo en sí mismo.

**Imputación con media o mediana**: reemplazar con la media (distribuciones simétricas sin outliers) o la mediana (distribuciones sesgadas o con outliers). Simple y rápido pero ignora las relaciones entre variables — todos los imputados reciben el mismo valor.

**Imputación con moda**: para variables categóricas. La categoría más frecuente reemplaza los faltantes.

**Imputación por K-NN**: para cada observación con valor faltante, busca sus $k$ vecinos más cercanos en el espacio de otras features y usa su promedio (o moda para categóricas). Preserva las relaciones locales entre variables. Computacionalmente costoso con datasets grandes.

**MICE (Multiple Imputation by Chained Equations)**: trata la imputación como un problema de regresión. Ajusta un modelo de regresión para cada variable con faltantes usando las demás como predictores, e itera hasta convergencia. Produce imputaciones realistas que capturan la estructura multivariada. El método más robusto.

**Indicador de faltante**: además de imputar, añadir una columna binaria `variable_faltante` que vale 1 cuando el valor original era nulo. Permite al modelo aprender que el hecho de que falte el dato es informativo (útil en MNAR).

```python
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer

# Imputación simple por mediana — robusta a outliers
imp_median = SimpleImputer(strategy='median')
X_imp_median = imp_median.fit_transform(X_train)

# K-NN (k=5 vecinos) — captura relaciones locales
imp_knn = KNNImputer(n_neighbors=5)
X_imp_knn = imp_knn.fit_transform(X_train)

# MICE — el más sofisticado
imp_mice = IterativeImputer(max_iter=10, random_state=42)
X_imp_mice = imp_mice.fit_transform(X_train)

# Indicador de faltante — añadir antes de imputar
for col in df.columns:
    if df[col].isnull().any():
        df[f'{col}_era_nulo'] = df[col].isnull().astype(int)
```

---

## 2. Outliers

Un **outlier** es un valor que difiere significativamente del patrón general de los datos. Son problemáticos porque pueden distorsionar la media, inflar la varianza y llevar al modelo a aprender patrones espurios.

Pero no todos los outliers son errores — algunos son los eventos más informativos del dataset. En detección de fraude, los outliers **son exactamente lo que buscas**. La decisión de eliminar, transformar o conservar un outlier depende del contexto.

### Tipos de outliers

**Error de captura o medición**: temperatura de -999°C, edad de 0 o 999 años, precio negativo. Estos son errores definitivos que deben eliminarse o corregirse.

**Eventos extremos pero reales**: la mansión de $50M en un dataset de viviendas comunes, la transacción de $100,000 en un dataset de comercio minorista. Pueden o no incluirse dependiendo del objetivo del modelo.

**Outliers de contexto**: un valor normal en un contexto puede ser anómalo en otro. 30°C es normal en verano pero anómalo en enero en Noruega.

### Detección de outliers

**Método del IQR (Regla de Tukey)**: el más robusto. Se consideran outliers los valores fuera de:

$$[\text{Q1} - 1.5 \times \text{IQR},\quad \text{Q3} + 1.5 \times \text{IQR}]$$

Para outliers extremos se usa el factor 3 en lugar de 1.5. No asume distribución normal — funciona con cualquier distribución.

**Z-Score**: mide cuántas desviaciones estándar está un valor de la media. Valores con $|z| > 3$ son candidatos a outlier. **Solo válido si la distribución es aproximadamente normal** — con distribuciones sesgadas, el Z-score también estará sesgado.

**Isolation Forest**: algoritmo de ML para detección de outliers multivariados. Construye árboles de decisión aleatorios y mide cuántos splits se necesitan para aislar cada punto. Los outliers son fáciles de aislar (pocos splits). Detecta anomalías en espacios de alta dimensión donde los métodos univariados fallan.

```python
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

def detectar_outliers_iqr(serie, factor=1.5):
    """Detecta outliers usando el método del IQR."""
    Q1  = serie.quantile(0.25)
    Q3  = serie.quantile(0.75)
    IQR = Q3 - Q1
    return (serie < Q1 - factor * IQR) | (serie > Q3 + factor * IQR)

def detectar_outliers_zscore(serie, umbral=3.0):
    """Detecta outliers usando Z-score. Solo para distribuciones normales."""
    z = (serie - serie.mean()) / serie.std()
    return z.abs() > umbral

# Comparar métodos en una variable
col = df['precio']
out_iqr    = detectar_outliers_iqr(col)
out_zscore = detectar_outliers_zscore(col)

print(f"Outliers IQR:    {out_iqr.sum()} ({out_iqr.mean()*100:.1f}%)")
print(f"Outliers Z-score:{out_zscore.sum()} ({out_zscore.mean()*100:.1f}%)")

# Isolation Forest — para outliers multivariados
iso = IsolationForest(contamination=0.05, random_state=42)
# -1 = outlier, 1 = normal
etiquetas = iso.fit_predict(df.select_dtypes('number').dropna())
print(f"Outliers multivariados: {(etiquetas == -1).sum()}")
```

### Tratamiento de outliers

- **Eliminar**: solo si son errores definitivos y representan una proporción pequeña
- **Winsorizar (clipping)**: reemplazar los valores extremos por el percentil límite (ej. percentil 1 y 99). Conserva la observación sin el efecto distorsionador del valor extremo
- **Transformar**: aplicar log, raíz cuadrada — comprime la escala y reduce el efecto de outliers en distribuciones sesgadas positivamente
- **Conservar**: si los outliers son informativos para el problema (detección de fraude, anomalías industriales)

---

## 3. Duplicados

Los **registros duplicados** ocurren cuando la misma observación aparece más de una vez — por errores en la ingesta, joins incorrectos o fusión de datasets.

Los duplicados exactos son triviales de detectar. Los duplicados parciales (misma entidad pero con diferencias menores en algunos campos) son más difíciles y requieren lógica de negocio.

```python
# Duplicados exactos
n_duplicados = df.duplicated().sum()
print(f"Duplicados exactos: {n_duplicados} ({n_duplicados/len(df)*100:.2f}%)")

# Eliminar duplicados (conservar la primera ocurrencia)
df_limpio = df.drop_duplicates(keep='first')

# Duplicados parciales: misma persona con diferente email
# (requiere definir qué columnas identifican a una entidad)
n_dup_parcial = df.duplicated(subset=['nombre', 'fecha_nacimiento']).sum()
print(f"Posibles duplicados por nombre+fecha: {n_dup_parcial}")
```

---

## 4. Inconsistencias y Errores de Formato

Las inconsistencias son contradicciones internas en los datos:

- Edad = 25, fecha de nacimiento = 1950 (incompatibles)
- Género = "M" en unos registros y "Masculino" en otros (misma categoría, diferente representación)
- Fechas en formatos mixtos: "2024-01-15", "15/01/2024", "Jan 15 2024"
- Texto con mayúsculas/minúsculas inconsistentes: "Madrid", "madrid", "MADRID"

```python
# Normalizar texto: minúsculas y sin espacios extra
df['ciudad'] = df['ciudad'].str.lower().str.strip()

# Mapear variantes a una representación canónica
mapa_genero = {
    'm': 'masculino', 'male': 'masculino', 'hombre': 'masculino',
    'f': 'femenino',  'female': 'femenino', 'mujer': 'femenino'
}
df['genero'] = df['genero'].str.lower().map(mapa_genero)

# Detectar inconsistencias lógicas
inconsistencias = df[df['edad'] != (pd.Timestamp.now().year - df['anio_nacimiento'])]
print(f"Inconsistencias edad/año: {len(inconsistencias)}")

# Parsear fechas en formatos mixtos
df['fecha'] = pd.to_datetime(df['fecha'], infer_datetime_format=True, errors='coerce')
# errors='coerce': fechas inválidas se convierten a NaT (Not a Time)
```

---

## 5. Validación de Esquema

La **validación de esquema** verifica que los datos cumplen un contrato definido: tipos de dato, rangos válidos, valores permitidos, presencia obligatoria. Es el primer paso en cualquier pipeline de datos serio.

```python
import pandera as pa  # librería de validación de esquemas para DataFrames

schema = pa.DataFrameSchema({
    "edad": pa.Column(int,
        checks=[pa.Check.ge(0), pa.Check.le(120)],   # 0 ≤ edad ≤ 120
        nullable=False),
    "ingreso": pa.Column(float,
        checks=pa.Check.ge(0),                         # ingreso ≥ 0
        nullable=True),
    "pais": pa.Column(str,
        checks=pa.Check.isin(["MX","US","CA","BR"]),   # valores permitidos
        nullable=False),
})

try:
    schema.validate(df)
    print("✅ Dataset válido")
except pa.errors.SchemaError as e:
    print(f"❌ Error de validación: {e}")
```

---

## Resumen

| Problema | Detección | Tratamiento |
|:---------|:----------|:------------|
| **Valores faltantes (MCAR)** | `isnull().sum()` | Eliminar filas o imputar con media/mediana |
| **Valores faltantes (MAR)** | Tasa varía por grupo | MICE, KNN imputer |
| **Valores faltantes (MNAR)** | Falta lo extremo | Indicador + imputación cuidadosa |
| **Outliers error** | IQR / Z-score | Eliminar o corregir |
| **Outliers reales** | IQR / Z-score | Winsorizar o transformar |
| **Outliers multivariados** | Isolation Forest | Análisis caso a caso |
| **Duplicados** | `duplicated()` | `drop_duplicates()` |
| **Inconsistencias** | Inspección + reglas | Normalización, mapeo canónico |
| **Formato incorrecto** | Regex, parsing | `str.lower()`, `pd.to_datetime()` |

---

## Ejercicios

**C1.** Tienes una columna "salario" donde los empleados con sueldos muy altos raramente responden la encuesta. ¿Qué tipo de dato faltante es este (MCAR, MAR, MNAR)? ¿Qué estrategia de imputación aplicarías?

**C2.** ¿Por qué no debes calcular el Z-score para detectar outliers en una distribución muy sesgada como la distribución de ingresos? ¿Qué método usarías en su lugar?

**P1.** Con el dataset Titanic: (a) identifica todas las columnas con valores faltantes y su porcentaje, (b) clasifica cada faltante como MCAR, MAR o MNAR justificando tu elección, (c) aplica tres estrategias de imputación para la columna "Age" y compara la distribución resultante.

**P2.** Genera un dataset sintético con outliers conocidos y compara la detección por IQR, Z-score e Isolation Forest. ¿Coinciden en los mismos puntos? ¿Cuál tiene más falsos positivos?

---

## Ver también

- [[ciclo-de-vida-del-dato]] — de dónde vienen los datos y por qué tienen errores
- [[eda]] — explorar los datos para descubrir problemas de calidad
- [[preprocesamiento]] — imputación, normalización y encoding para el modelado

---
tags: [datos, ciclo-de-vida, tipos-de-datos, recoleccion, almacenamiento, versionado, data-pipeline, data-leakage, machine-learning]
area: ml-clasico
tema: "Ciclo de Vida del Dato en Machine Learning"
subtemas: [tipos-de-datos, recoleccion, almacenamiento, versionado, data-pipelines, data-leakage, calidad-datos]
related: [[limpieza-de-datos], [eda], [preprocesamiento], [fundamentos-ml]]
created: 2026-05-27
---

# El Dato en Machine Learning: Ciclo de Vida Completo

> En Machine Learning existe un principio que se repite constantemente: *"Garbage in, garbage out"* — basura entra, basura sale. El algoritmo más sofisticado no puede compensar datos de mala calidad. Antes de entrenar cualquier modelo, el practicante pasa entre el 60% y el 80% de su tiempo gestionando datos. Esta nota explica qué es un dato en ML, qué formas toma y cómo gestionarlo desde su origen hasta que alimenta un modelo.

---

## 1. ¿Qué es un Dato en Machine Learning?

En términos generales, un **dato** es cualquier observación medible del mundo. En el contexto de ML, los datos son la materia prima del aprendizaje: sin ellos, no hay modelo posible.

Un dato en ML tiene tres componentes:

- **Features** (características, variables de entrada, $\mathbf{x}$): las propiedades medibles de cada observación. En un modelo que predice el precio de una casa, los features son: superficie en m², número de habitaciones, barrio, año de construcción.
- **Target** (etiqueta, variable de salida, $y$): lo que queremos predecir o clasificar. En el mismo ejemplo, el target es el precio de la casa.
- **Metadatos**: información sobre el dato — cuándo se recolectó, de qué fuente, quién lo midió. No entran al modelo directamente, pero son críticos para la calidad.

### Tipos de datos según su naturaleza

**Estructurados**: organizados en filas y columnas, como tablas de bases de datos o archivos CSV. Cada fila es una observación y cada columna es una variable. Son los más comunes en ML clásico y los más fáciles de procesar.

**No estructurados**: sin formato fijo. Incluyen:
- Texto libre (artículos, correos, tweets)
- Imágenes y video
- Audio y señales de voz
- PDFs y documentos con formato irregular

Representan la mayoría de los datos del mundo real pero requieren técnicas especiales (embeddings, CNN, Transformers) para convertirlos en representaciones numéricas útiles.

**Semi-estructurados**: tienen alguna organización pero no la rigidez de una tabla. JSON, XML y HTML son ejemplos. Un perfil de usuario en JSON tiene campos definidos pero pueden variar entre usuarios.

**Series de tiempo**: datos donde el orden temporal importa. El precio de una acción, la temperatura por hora, el número de usuarios por día. La característica clave es que observaciones cercanas en el tiempo están correlacionadas.

---

## 2. Tipos de Variables

Dentro de los datos estructurados, cada variable (columna) tiene un tipo que determina cómo procesarla y qué operaciones son válidas sobre ella.

**Variable numérica continua**: puede tomar cualquier valor real en un intervalo. Temperatura (37.4°C), peso (68.2 kg), precio ($24,999.50). Operaciones válidas: suma, resta, media, varianza, comparaciones.

**Variable numérica discreta**: solo toma valores enteros. Número de hijos, número de transacciones al mes, cantidad de clics. Técnicamente numéricas pero a veces tratadas como categóricas si tienen pocos valores únicos.

**Variable categórica nominal**: categorías sin orden. País de origen, tipo de producto, nombre de color. No tiene sentido decir que "rojo > azul". Se codifica con One-Hot Encoding u otros métodos antes de entrar a un modelo.

**Variable categórica ordinal**: categorías con orden significativo. Nivel educativo (primaria < secundaria < licenciatura), satisfacción (bajo < medio < alto). Se puede codificar manteniendo el orden (1, 2, 3).

**Variable binaria / booleana**: solo dos valores posibles, generalmente 0/1 o Verdadero/Falso. Es un caso especial de variable categórica nominal. "¿El cliente hizo clic?" "¿El correo es spam?"

**Variable de texto libre**: cadenas de texto sin estructura fija. Requieren preprocesamiento NLP (tokenización, embeddings) para convertirlas en representaciones numéricas.

---

## 3. Recolección de Datos

La calidad del modelo depende directamente de la calidad de los datos. Y la calidad comienza en la recolección.

### Fuentes de datos

**Bases de datos transaccionales**: el sistema operacional de una empresa — ventas, pedidos, clientes, inventario. Son datos ricos pero normalizados para eficiencia operacional, no para análisis. Requieren desnormalización y joins complejos.

**APIs y servicios web**: Twitter/X, Google Analytics, bancos, servicios meteorológicos. Acceso programático a datos externos. Requieren manejo de rate limits, paginación, autenticación y formatos JSON/XML.

**Web scraping**: extraer datos de páginas web que no tienen API. Útil para precios de competidores, noticias, reseñas de productos. Frágil ante cambios en el HTML y sujeto a restricciones legales (robots.txt, términos de servicio).

**Sensores e IoT**: datos de dispositivos físicos — temperatura, velocidad, consumo eléctrico, coordenadas GPS. Alta frecuencia y volumen. Requieren pipelines de streaming (Kafka, Flink) y procesamiento de señales.

**Datasets públicos**: Kaggle, UCI Machine Learning Repository, Hugging Face Datasets, datos gubernamentales abiertos. Excelentes para aprender y benchmarking. Pueden estar limpios o no.

**Encuestas y anotación humana**: cuando los datos no existen, se crean. Encuestas a usuarios, etiquetado manual de imágenes, transcripción de audio. Costoso pero necesario para tareas especializadas.

### Consideraciones de sesgo en la recolección

El **sesgo de selección** ocurre cuando los datos recolectados no representan la población real. Si entrenas un modelo de reconocimiento facial solo con fotos de personas de ciertos orígenes étnicos, el modelo fallará en otros grupos aunque tenga 99% de accuracy en el set de entrenamiento.

El **sesgo de supervivencia** ocurre cuando solo vemos los casos "exitosos" — los que llegaron a ser registrados. Estudiar solo las empresas exitosas de los 90s nos da una visión distorsionada de qué factores llevan al éxito.

---

## 4. El Pipeline de Datos

Un **pipeline de datos** es la secuencia de pasos automatizados que transforman los datos crudos en datos listos para el modelo. Idealmente es reproducible, versionable y monitoreable.

```
Fuente → Ingesta → Validación → Limpieza → Transformación → Almacenamiento → Modelo
```

**Ingesta**: conectarse a la fuente y extraer los datos. Puede ser batch (descarga periódica) o streaming (datos en tiempo real).

**Validación**: verificar que los datos tienen la estructura esperada — tipos de dato correctos, rangos válidos, sin columnas faltantes. Detectar problemas antes de procesarlos evita errores silenciosos.

**Limpieza**: eliminar duplicados, corregir errores, manejar valores faltantes.

**Transformación**: encoding, normalización, feature engineering.

**Almacenamiento**: guardar los datos transformados en un formato adecuado para el entrenamiento.

```python
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

# Ejemplo de pipeline de preprocesamiento con sklearn
# sklearn.pipeline.Pipeline encadena pasos de transformación
# garantizando que cada paso se ajusta solo con los datos de train
pipeline_numerico = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),    # 1. imputar nulos
    ('scaler',  StandardScaler()),                     # 2. estandarizar
])

# fit() aprende parámetros solo del train set
# transform() aplica la misma transformación a train y test
X_train_proc = pipeline_numerico.fit_transform(X_train)
X_test_proc  = pipeline_numerico.transform(X_test)    # no fit_transform
```

---

## 5. Almacenamiento y Versionado

### Formatos de almacenamiento

**CSV**: el formato más universal. Legible por humanos, compatible con cualquier herramienta. Ineficiente en espacio y velocidad de lectura para datasets grandes.

**Parquet**: formato columnar binario diseñado para análisis. Compresión excelente (10x menor que CSV), lectura rápida de columnas específicas sin cargar todo el archivo. Estándar en entornos de Big Data (Spark, BigQuery).

**HDF5**: formato binario jerárquico. Eficiente para arrays numéricos grandes (imágenes, señales). Usado en Deep Learning para datasets de imágenes o embeddings.

**SQLite / PostgreSQL**: bases de datos relacionales. Ideales cuando los datos tienen estructura relacional compleja (múltiples tablas con relaciones).

### Versionado de datos (DVC)

El código fuente se versiona con Git. Los datos también deberían versionarse, pero son demasiado grandes para Git. **DVC (Data Version Control)** resuelve esto almacenando los datos en un storage externo (S3, GCS, local) y guardando solo un hash en Git.

Esto permite: reproducir cualquier experimento exactamente (mismo código + mismos datos), colaborar con el equipo sin compartir archivos grandes manualmente, y hacer rollback a versiones anteriores de los datos.

---

## 6. Data Leakage — El Error Más Peligroso

El **data leakage** (filtración de datos) ocurre cuando información del futuro o del target se cuela en los features de entrenamiento. El modelo aprende un patrón que no existirá en producción, resultando en métricas de entrenamiento/validación irrealmente buenas pero rendimiento pésimo en producción.

### Tipos de data leakage

**Target leakage**: una feature contiene información directamente derivada del target. Ejemplo: predecir diabetes y usar "insulina prescrita" como feature. Si la insulina se prescribe como resultado del diagnóstico, el modelo aprende la respuesta directamente.

**Temporal leakage**: usar datos del futuro para predecir el pasado. Ejemplo: predecir si un usuario hará una compra mañana usando datos de navegación de toda la semana (incluyendo después de la compra). En producción, esos datos futuros no estarán disponibles.

**Leakage en preprocesamiento**: calcular estadísticos (media para imputación, parámetros de normalización) sobre el dataset completo incluyendo test. El test ya "sabe" la distribución del train.

### Cómo detectar leakage

- Features con correlación sospechosamente alta con el target (> 0.99)
- El modelo tiene accuracy perfecta o casi perfecta en validación pero falla en producción
- Features que conceptualmente "no deberían saber" el target en el momento de la predicción

```python
# ❌ INCORRECTO: normalizar con estadísticos del dataset completo
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_completo)           # leakage
X_train_scaled, X_test_scaled = train_test_split(X_scaled)

# ✅ CORRECTO: ajustar scaler solo con train
X_train, X_test = train_test_split(X_completo)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)         # aprende de train
X_test_scaled  = scaler.transform(X_test)              # aplica sin aprender
```

---

## Resumen

| Concepto | Definición | Importancia práctica |
|:---------|:-----------|:--------------------|
| **Features** | Variables de entrada al modelo | Determinan qué puede aprender el modelo |
| **Target** | Lo que el modelo predice | Define el tipo de problema (clasificación, regresión) |
| **Sesgo de selección** | Los datos no representan la población real | El modelo fallará en subgrupos no representados |
| **Pipeline** | Secuencia reproducible de transformaciones | Garantiza consistencia entre train y producción |
| **Data Leakage** | Información del target en los features | Métricas infladas que no se replican en producción |
| **Versionado** | Registrar qué datos usó cada experimento | Reproducibilidad de experimentos |

---

## Ejercicios

**C1.** Describes un dataset de crédito bancario donde quieres predecir si un cliente incumplirá un pago. ¿Cuáles de estas features podrían causar data leakage y por qué?: (a) historial de pagos de los últimos 12 meses, (b) si el banco ya inició proceso de cobranza, (c) ingresos mensuales del cliente.

**C2.** Un equipo entrena un modelo para predecir ventas diarias. Obtienen 98% de R² en validación pero el modelo falla en producción. ¿Cuáles son las causas más probables de data leakage en este escenario?

**P1.** Descarga el dataset Titanic de Kaggle. Identifica: (a) cuántas variables numéricas continuas, discretas y categóricas hay, (b) qué variables tienen valores faltantes y en qué proporción, (c) qué variable es el target y qué distribución tiene.

---

## Ver también

- [[limpieza-de-datos]] — tratar valores faltantes, outliers y errores en los datos
- [[eda]] — explorar y entender los datos antes de modelar
- [[preprocesamiento]] — normalización, encoding y feature engineering
- [[fundamentos-ml]] — bias-varianza, overfitting y cómo los datos afectan el aprendizaje

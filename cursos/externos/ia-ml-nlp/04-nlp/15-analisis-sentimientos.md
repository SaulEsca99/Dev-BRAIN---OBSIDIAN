---
tags: [nlp, sentimientos, sentiment-analysis, vader, textblob, bert, clasificacion]
area: nlp
modulo: "04 - NLP"
created: 2026-04-22
repos: [sentiment-analysis-app, sentimental-path-finder]
---

# 😊😡 Análisis de Sentimientos

> ¿Cómo sabe una empresa si sus clientes están felices o enojados leyendo miles de reviews al día? El análisis de sentimientos automatiza exactamente eso.

---

## ¿Qué es el Análisis de Sentimientos?

Es la clasificación automática del **tono emocional** de un texto:

```
"Este producto es increíble, lo recomiendo mucho" → 😊 Positivo
"El servicio fue horrible, nunca más compro aquí" → 😡 Negativo
"El producto llegó a tiempo"                       → 😐 Neutro
```

---

## Niveles de granularidad

| Nivel | Descripción | Ejemplo |
|-------|-------------|---------|
| **Documento** | Todo el texto tiene una etiqueta | Review = Positivo |
| **Oración** | Cada oración tiene su sentimiento | "Es bueno pero caro" → neutro |
| **Aspecto** | Sentimiento por aspecto del producto | calidad=positivo, precio=negativo |
| **Emoción** | Va más allá de pos/neg | alegría, enojo, tristeza, miedo |

---

## 1. Enfoque Léxico — VADER y TextBlob

### VADER (Valence Aware Dictionary and sEntiment Reasoner)

Diseñado específicamente para texto de **redes sociales**. No necesita entrenamiento. Entiende:
- Mayúsculas: "INCREÍBLE" > "increíble"
- Puntuación: "!!!" amplifica el sentimiento
- Negaciones: "no es bueno" → negativo

```python
# pip install vaderSentiment
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

analizador = SentimentIntensityAnalyzer()

textos = [
    "This product is AMAZING! I love it!!!",
    "The service was terrible. Never coming back.",
    "The product arrived on time.",
    "It's not bad at all, kind of okay I guess."
]

for texto in textos:
    scores = analizador.polarity_scores(texto)
    print(f"\nTexto: {texto[:50]}")
    print(f"  neg: {scores['neg']:.3f}")
    print(f"  neu: {scores['neu']:.3f}")
    print(f"  pos: {scores['pos']:.3f}")
    print(f"  compound: {scores['compound']:.3f}")  # score global [-1, 1]
    
    # Clasificar
    if scores['compound'] >= 0.05:
        print(f"  → POSITIVO 😊")
    elif scores['compound'] <= -0.05:
        print(f"  → NEGATIVO 😡")
    else:
        print(f"  → NEUTRO 😐")
```

> [!warning] Limitación de VADER
> VADER funciona bien en inglés. Para español, la alternativa es usar recursos léxicos en español o sistemas entrenados en datos en español.

### TextBlob para Español

```python
# pip install textblob-es
from textblob import TextBlob

# Procesamiento básico en español (con extensión)
texto = "Este restaurante tiene comida deliciosa pero el servicio es lento"
blob = TextBlob(texto)

# Necesita traducción o modelo en español
# blob.sentiment → (polarity [-1,1], subjectivity [0,1])
print(blob.sentiment)
```

---

## 2. Enfoque ML Clásico — TF-IDF + Clasificador

El enfoque más práctico para datasets propios en español.

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report, accuracy_score
import re
import nltk
from nltk.corpus import stopwords

nltk.download(['stopwords', 'punkt'], quiet=True)

# =====================
# 1. Preparar los datos
# =====================
# Suponemos un CSV con columnas 'texto' y 'sentimiento'
# Ejemplo de datos
datos = {
    'texto': [
        "Excelente producto, muy recomendable",
        "Pésimo servicio, no lo compren",
        "El precio está bien, la calidad también",
        "Horrible experiencia, nunca más",
        "Me encanta, funciona perfecto",
        "No sirve para nada, una pérdida de dinero",
        "Regular, podría mejorar",
        "Fantástico, superó mis expectativas",
    ],
    'sentimiento': ['positivo','negativo','positivo','negativo',
                    'positivo','negativo','neutro','positivo']
}
df = pd.DataFrame(datos)

# =====================
# 2. Preprocesamiento
# =====================
stop_words = set(stopwords.words('spanish'))
# IMPORTANTE: no eliminar negaciones en análisis de sentimiento
stop_words -= {'no', 'nunca', 'jamás', 'tampoco', 'ni'}

def limpiar_texto(texto):
    texto = texto.lower()
    texto = re.sub(r'[^a-záéíóúüñ\s!?¡¿]', '', texto)  # conservar ! y ?
    texto = re.sub(r'\s+', ' ', texto).strip()
    tokens = texto.split()
    tokens = [t for t in tokens if t not in stop_words]
    return ' '.join(tokens)

df['texto_limpio'] = df['texto'].apply(limpiar_texto)

# =====================
# 3. Split
# =====================
X_train, X_test, y_train, y_test = train_test_split(
    df['texto_limpio'], df['sentimiento'],
    test_size=0.3, random_state=42, stratify=df['sentimiento'] if len(df) > 3 else None
)

# =====================
# 4. Pipeline TF-IDF + Clasificador
# =====================
pipeline_lr = Pipeline([
    ('tfidf', TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=5000,
        sublinear_tf=True
    )),
    ('clf', LogisticRegression(C=1.0, max_iter=1000))
])

pipeline_lr.fit(X_train, y_train)
y_pred = pipeline_lr.predict(X_test)

print("Classification Report (Logistic Regression):")
print(classification_report(y_test, y_pred))

# Predecir nuevos textos
nuevos = [
    "Este producto es una maravilla, lo recomiendo a todos",
    "No me gustó para nada, muy decepcionante",
    "Cumple con lo que promete"
]

nuevos_limpios = [limpiar_texto(t) for t in nuevos]
predicciones = pipeline_lr.predict(nuevos_limpios)
for texto, pred in zip(nuevos, predicciones):
    print(f"'{texto[:50]}' → {pred.upper()}")
```

---

## 3. El Problema de la Negación

Uno de los desafíos clásicos del análisis de sentimiento:

```
"El producto es bueno"         → POSITIVO ✅
"El producto NO es bueno"      → NEGATIVO ✅ (si no eliminas "no")
"El producto NO es malo"       → POSITIVO ✅ (doble negación)
"Nunca pensé que sería tan malo" → NEGATIVO (contexto complejo)
```

```python
# Solución: marcar las palabras después de negaciones
def manejar_negacion(tokens, negaciones={'no', 'nunca', 'jamás', 'sin', 'tampoco'}):
    resultado = []
    negar = False
    for token in tokens:
        if token in negaciones:
            negar = True
            resultado.append(token)
        elif negar:
            resultado.append('NO_' + token)  # marcar como negada
            negar = False
        else:
            resultado.append(token)
    return resultado

tokens = ['el', 'producto', 'no', 'es', 'bueno']
print(manejar_negacion(tokens))
# → ['el', 'producto', 'no', 'NO_es', 'bueno']
# TF-IDF aprende que 'NO_bueno' ≠ 'bueno'
```

---

## 4. Análisis de Sentimiento con Transformers (Estado del Arte)

```python
from transformers import pipeline

# Modelo multilingüe (funciona en español)
sentiment_pipeline = pipeline(
    "sentiment-analysis",
    model="nlptown/bert-base-multilingual-uncased-sentiment"
    # También: "cardiffnlp/twitter-roberta-base-sentiment"
    # En español: "daveni/twitter-xlm-roberta-base-sentiment-es"
)

# Clasificación con estrellas (1-5)
textos = [
    "Este producto es absolutamente increíble, lo recomiendo con los ojos cerrados",
    "Llegó roto y el servicio al cliente fue horrible",
    "Cumple su función, nada especial"
]

for texto in textos:
    resultado = sentiment_pipeline(texto[:512])[0]  # máximo 512 tokens
    print(f"'{texto[:50]}...'")
    print(f"  → {resultado['label']} (confianza: {resultado['score']:.2%})")
```

---

## 5. Análisis por Aspectos (ABSA)

Ir más allá del sentimiento general: ¿qué piensa el usuario de **cada aspecto** del producto?

```
"La cámara es excelente pero la batería dura muy poco"
→ cámara: POSITIVO
→ batería: NEGATIVO
```

```python
# Enfoque simple: reglas + léxico por aspecto
aspectos = {
    'cámara': ['cámara', 'foto', 'imagen', 'resolución', 'lente'],
    'batería': ['batería', 'carga', 'duración', 'autonomía'],
    'precio': ['precio', 'caro', 'barato', 'valor', 'costo'],
    'diseño': ['diseño', 'pantalla', 'funda', 'color', 'peso']
}

def analizar_por_aspecto(texto, modelo_sentimiento, aspectos):
    resultados = {}
    texto_lower = texto.lower()
    
    for aspecto, keywords in aspectos.items():
        # Encontrar oraciones que mencionan el aspecto
        oraciones = texto_lower.split('.')
        oraciones_aspecto = [
            o for o in oraciones
            if any(kw in o for kw in keywords)
        ]
        
        if oraciones_aspecto:
            # Analizar sentimiento de esas oraciones
            sentimiento = modelo_sentimiento(' '.join(oraciones_aspecto)[:512])[0]
            resultados[aspecto] = {
                'sentimiento': sentimiento['label'],
                'score': sentimiento['score']
            }
    
    return resultados

review = "La cámara del teléfono toma fotos increíbles. Sin embargo, la batería se descarga muy rápido y el precio me parece demasiado caro para lo que ofrece."
analisis = analizar_por_aspecto(review, sentiment_pipeline, aspectos)
for aspecto, resultado in analisis.items():
    print(f"  {aspecto}: {resultado['sentimiento']} ({resultado['score']:.2%})")
```

---

## 6. Métricas de evaluación en Sentimiento

```python
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

# Para clasificación multiclase
report = classification_report(y_test, y_pred, target_names=['negativo', 'neutro', 'positivo'])
print(report)

# Matriz de confusión visualizada
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', xticklabels=['neg','neu','pos'], yticklabels=['neg','neu','pos'])
plt.title("Matriz de Confusión — Análisis de Sentimiento")
plt.show()
```

---

## 🔗 Relacionado

- [[sentiment-analysis-app]] — tu app completa de análisis de sentimientos
- [[sentimental-path-finder]] — NLP + búsqueda en grafos combinados
- [[11-preprocesamiento-texto]] — limpieza del texto antes del análisis
- [[12-vectorizacion]] — TF-IDF y embeddings usados en la clasificación
- [[08-clasificacion-regresion]] — los clasificadores usados en este módulo

---

## 📌 Resumen rápido

- **VADER**: léxico, rápido, para inglés en redes sociales. Sin entrenamiento
- **TF-IDF + Logística/NB**: excelente para datasets propios en cualquier idioma
- **Negación**: NO elimines "no", "nunca". Mejor márcalas: `NO_bueno`
- **Transformers (BERT)**: estado del arte. Lento pero muy preciso
- **Por aspectos (ABSA)**: sentimiento por componente del producto/servicio
- Siempre usa **F1-score** como métrica principal (las clases pueden estar desbalanceadas)

---
tags: [nlp, frases-clave, keywords, rake, textrank, keybert, resumen, extraccion]
area: nlp
modulo: "04 - NLP"
created: 2026-04-22
repos: [pln-frases-clave-resumen]
---

# 🔑 Extracción de Frases Clave y Resumen Automático

> Imagina que tienes 1,000 artículos de noticias y necesitas saber de qué trata cada uno en segundos. La extracción de palabras clave y el resumen automático son las herramientas para esto.

---

## ¿Para qué sirve?

- **Indexación**: etiquetar automáticamente artículos, documentos, papers
- **SEO**: encontrar las keywords más importantes de un texto
- **Resumen ejecutivo**: condensar un documento largo en lo esencial
- **Sistemas de búsqueda**: enriquecer el índice con términos clave
- **Análisis de tendencias**: qué temas dominan en un corpus

---

## 1. TF-IDF para Extracción de Keywords

El método más simple: las palabras con **mayor TF-IDF** en un documento son sus palabras clave (son relevantes para ese doc pero no para todos los demás).

```python
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

corpus = [
    "El machine learning es una rama de la inteligencia artificial que permite a los sistemas aprender de datos",
    "Las redes neuronales profundas son la base del deep learning moderno",
    "La inteligencia artificial está revolucionando la medicina y el diagnóstico",
    "Python es el lenguaje de programación más usado en ciencia de datos y machine learning",
]

tfidf = TfidfVectorizer(ngram_range=(1, 2), stop_words='english', max_features=500)
matriz = tfidf.fit_transform(corpus)
features = tfidf.get_feature_names_out()

def extraer_keywords_tfidf(doc_idx, n=5):
    """Extrae las N palabras clave de un documento usando TF-IDF"""
    scores = matriz[doc_idx].toarray().flatten()
    top_indices = scores.argsort()[::-1][:n]
    return [(features[i], round(scores[i], 4)) for i in top_indices]

for i, doc in enumerate(corpus):
    print(f"\nDoc {i+1}: {doc[:60]}...")
    keywords = extraer_keywords_tfidf(i, n=5)
    for kw, score in keywords:
        print(f"  {kw:30} (score: {score})")
```

> [!warning] Limitación del TF-IDF
> TF-IDF extrae palabras individuales y bigramas, pero no captura la **semántica real**. Puede dar keywords irrelevantes si el corpus es pequeño.

---

## 2. RAKE — Rapid Automatic Keyword Extraction

RAKE identifica frases clave usando **puntuación basada en co-ocurrencia** sin necesitar un corpus de entrenamiento. Solo necesita el texto y una lista de stopwords.

### Cómo funciona RAKE

1. Divide el texto en **candidatos de frases** (se dividen por stopwords y puntuación)
2. Para cada palabara, calcula `grado` (co-ocurrencias con otras palabras) y `frecuencia`
3. Score de una palabra = `grado / frecuencia`
4. Score de una frase = suma de scores de sus palabras

```python
# pip install rake-nltk
from rake_nltk import Rake

texto = """
El aprendizaje automático es una forma de inteligencia artificial que permite a las máquinas 
aprender de la experiencia y mejorar su rendimiento en tareas específicas sin ser programadas 
explícitamente. Los algoritmos de machine learning usan datos históricos como entrada para 
predecir nuevos valores de salida. Los métodos de aprendizaje supervisado, no supervisado 
y por refuerzo son los principales paradigmas del campo.
"""

rake = Rake(language='spanish', min_length=1, max_length=4)
rake.extract_keywords_from_text(texto)

# Frases clave rankeadas
frases_clave = rake.get_ranked_phrases_with_scores()
print("Top 10 frases clave (RAKE):")
for score, frase in frases_clave[:10]:
    print(f"  [{score:.2f}] {frase}")
```

---

## 3. TextRank — PageRank para Oraciones

TextRank aplica el algoritmo de **PageRank** (el que usa Google) a oraciones o palabras de un texto.

### Idea central

- Cada oración es un **nodo** en un grafo
- Se conectan con un **peso** = similitud entre ellas
- Las oraciones más "centrales" (conectadas a muchas otras importantes) son las más relevantes

```python
# pip install sumy
from sumy.parsers.plaintext import PlaintextParser
from sumy.nlp.tokenizers import Tokenizer
from sumy.summarizers.text_rank import TextRankSummarizer
from sumy.nlp.stemmers import Stemmer
from sumy.utils import get_stop_words

LANGUAGE = "spanish"

texto_largo = """
La inteligencia artificial ha avanzado enormemente en la última década. 
El deep learning, impulsado por el aumento de la capacidad computacional y la disponibilidad de grandes datasets, 
ha superado al ser humano en tareas específicas como el reconocimiento de imágenes y el ajedrez.
Los transformers, introducidos en 2017, revolucionaron el procesamiento del lenguaje natural.
Modelos como BERT y GPT han establecido nuevos estándares en comprensión de texto.
Sin embargo, la IA general, que sea capaz de realizar cualquier tarea intelectual humana, 
permanece como un objetivo a largo plazo no alcanzado todavía.
"""

parser = PlaintextParser.from_string(texto_largo, Tokenizer(LANGUAGE))
stemmer = Stemmer(LANGUAGE)
summarizer = TextRankSummarizer(stemmer)
summarizer.stop_words = get_stop_words(LANGUAGE)

# Resumir en 2 oraciones
resumen = summarizer(parser.document, sentences_count=2)
print("Resumen (TextRank):")
for sentence in resumen:
    print(f"  - {sentence}")
```

---

## 4. KeyBERT — Extracción con Embeddings de BERT

El método más moderno y semánticamente rico. Usa BERT para encontrar keywords que sean semánticamente similares al documento completo.

```python
# pip install keybert
from keybert import KeyBERT

modelo_kw = KeyBERT(model='all-MiniLM-L6-v2')

texto = """
Machine learning is a method of data analysis that automates analytical model building.
It is based on the idea that systems can learn from data, identify patterns and make decisions 
with minimal human intervention. Deep learning is part of a broader family of machine learning 
methods based on artificial neural networks with representation learning.
"""

# Extraer keywords
keywords = modelo_kw.extract_keywords(
    texto,
    keyphrase_ngram_range=(1, 2),  # unigramas y bigramas
    stop_words='english',
    top_n=10,
    diversity=0.7                   # diversidad: evitar keywords redundantes
)

print("Keywords (KeyBERT):")
for kw, score in keywords:
    print(f"  [{score:.4f}] {kw}")
```

---

## 5. Resumen Extractivo vs Generativo

| Tipo | Cómo funciona | Ejemplo | Ventaja |
|------|--------------|---------|---------|
| **Extractivo** | Selecciona oraciones del texto original | TextRank, LexRank | Fiel al original, rápido |
| **Generativo** | Genera nuevo texto resumiendo | BART, T5, GPT | Más natural, puede parafrasear |

### Resumen Generativo con Transformers

```python
from transformers import pipeline

# Modelo preentrenado para resumen (inglés)
summarizer = pipeline("summarization", model="facebook/bart-large-cnn")

texto = """
Artificial intelligence has made remarkable advances in recent years. 
Deep learning systems can now outperform humans on specific tasks like image recognition and 
strategic games. Large language models, trained on billions of tokens, have demonstrated 
surprising emergent capabilities not present in smaller models. However, these systems still 
lack genuine understanding and can produce confident but incorrect outputs, a phenomenon 
known as hallucination.
"""

resumen = summarizer(
    texto,
    max_length=80,
    min_length=30,
    do_sample=False
)

print("Resumen generativo (BART):")
print(resumen[0]['summary_text'])
```

---

## 6. Comparativa de métodos

| Método | Requiere corpus | Semántica | Velocidad | Calidad |
|--------|----------------|-----------|-----------|---------|
| TF-IDF keywords | ✅ Sí | ❌ Baja | ⚡ Rápido | Regular |
| RAKE | ❌ No | ❌ Baja | ⚡ Muy rápido | Buena para frases |
| TextRank | ❌ No | Parcial | 🔄 Medio | Buena para resumen |
| KeyBERT | ❌ No (usa BERT) | ✅ Alta | 🐢 Lento | Excelente |
| BART/T5 (generativo) | ❌ No (preentrenado) | ✅✅ Muy alta | 🐢 Muy lento | Mejor calidad |

---

## 🔗 Relacionado

- [[pln-frases-clave-resumen]] — tu repo con implementación de RAKE y TF-IDF
- [[12-vectorizacion]] — TF-IDF como base del método de keywords
- [[13-similitud-documentos]] — similitud usada en TextRank entre oraciones
- [[10-fundamentos-nlp]] — el pipeline donde encaja la extracción de keywords

---

## 📌 Resumen rápido

- **TF-IDF Keywords**: palabras con mayor TF-IDF = más representativas del documento
- **RAKE**: frases clave sin corpus. Funciona bien, fácil de usar
- **TextRank**: PageRank aplicado a oraciones. Sin entrenamiento, bueno para resumen extractivo
- **KeyBERT**: usa BERT, semántico, el mejor. Lento pero preciso
- **Extractivo** = selecciona oraciones del texto (TextRank, LexRank)
- **Generativo** = crea nuevo texto (BART, T5, GPT) — más natural pero más caro

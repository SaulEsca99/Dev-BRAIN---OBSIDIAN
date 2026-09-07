---
tags: [bow, tfidf, n-gramas, representacion-texto, sparsidad, vectorizacion, nlp-clasico]
area: nlp
tema: "Representación de Texto: BoW, TF-IDF y N-gramas"
subtemas: [bag-of-words, TF-IDF, n-gramas, sparsidad, cosine-similarity, limitaciones-clasicas]
related: [[fundamentos-nlp], [[embeddings]], [[transformer]], [[modelos-no-supervisados]]]
created: 2026-05-27
---

# Representación de Texto: BoW, TF-IDF y N-gramas

> Antes de que las redes neuronales dominaran el NLP, los documentos se representaban como vectores dispersos basados en recuentos de palabras. Estas representaciones son simples, interpretables y aún útiles como baseline. Entenderlas revela por qué los embeddings densos son tan superiores — y en qué casos los métodos clásicos siguen siendo competitivos.

---

## 1. Bag of Words (BoW)

### Intuición

El modelo **Bag of Words** representa un documento como un vector de conteos de palabras, ignorando completamente el orden. El "bolso" contiene las palabras sin importar su secuencia.

Para un vocabulario de tamaño $|V|$, cada documento se convierte en un vector de dimensión $|V|$ donde el componente $j$ indica cuántas veces aparece la palabra $j$:

**Corpus**:
- Documento 1: "el gato come pescado"
- Documento 2: "el perro come carne"
- Documento 3: "el gato y el perro juegan"

**Vocabulario**: {carne, come, el, gato, juegan, perro, pescado, y}

| | carne | come | el | gato | juegan | perro | pescado | y |
|:-|:-----:|:----:|:--:|:----:|:------:|:-----:|:-------:|:-:|
| Doc 1 | 0 | 1 | 1 | 1 | 0 | 0 | 1 | 0 |
| Doc 2 | 1 | 1 | 1 | 0 | 0 | 1 | 0 | 0 |
| Doc 3 | 0 | 0 | 2 | 1 | 1 | 1 | 0 | 1 |

### Limitaciones

- **Pierde el orden**: "el perro muerde al hombre" y "el hombre muerde al perro" tienen la misma representación BoW
- **Vectores muy dispersos**: vocabularios de 50,000 palabras producen vectores con 99.9% de ceros — ineficiente en memoria y computo
- **Stopwords dominan**: palabras como "el", "la", "de" aparecen en todos los documentos y dominan los vectores sin aportar información

```python
from sklearn.feature_extraction.text import CountVectorizer

corpus = [
    "el gato come pescado",
    "el perro come carne",
    "el gato y el perro juegan"
]

# BoW simple
vectorizer = CountVectorizer()
X_bow = vectorizer.fit_transform(corpus)   # sparse matrix (3, n_vocab)

print("Vocabulario:", vectorizer.get_feature_names_out())
print("Matriz BoW:\n", X_bow.toarray())

# Con preprocesamiento
vectorizer_prep = CountVectorizer(
    stop_words=['el', 'la', 'de', 'y', 'en'],   # eliminar stopwords
    min_df=2,        # ignorar palabras que aparecen en < 2 documentos
    max_df=0.95,     # ignorar palabras en > 95% de los documentos
    max_features=10000  # top 10k palabras más frecuentes
)
```

---

## 2. TF-IDF — Term Frequency-Inverse Document Frequency

### Intuición

BoW da el mismo peso a todas las palabras. Pero "el" aparece en todos los documentos y no distingue entre ellos; "fotosíntesis" aparece en pocos documentos y es muy discriminativa. **TF-IDF** pondera las palabras por su relevancia: alta si es frecuente en un documento pero rara en el corpus general.

**TF** (Term Frequency): qué tan frecuente es la palabra en el documento.

$$\text{TF}(t, d) = \frac{\text{veces que } t \text{ aparece en } d}{\text{total de palabras en } d}$$

**IDF** (Inverse Document Frequency): qué tan rara es la palabra en el corpus. Palabras que aparecen en todos los documentos tienen IDF cercano a 0; palabras raras tienen IDF alto.

$$\text{IDF}(t) = \log\frac{N + 1}{df(t) + 1} + 1$$

donde $N$ es el número de documentos y $df(t)$ es el número de documentos que contienen $t$ (suavizado con +1 para evitar división por cero).

**TF-IDF**:

$$\text{TF-IDF}(t, d) = \text{TF}(t, d) \times \text{IDF}(t)$$

Una palabra tiene TF-IDF alto si es frecuente en ese documento (TF alto) pero rara en el corpus (IDF alto). Una stopword como "el" tiene IDF ≈ 0 → TF-IDF ≈ 0.

```python
from sklearn.feature_extraction.text import TfidfVectorizer

# TF-IDF
tfidf = TfidfVectorizer(
    max_features=20000,
    ngram_range=(1, 2),    # unigramas y bigramas
    sublinear_tf=True,     # TF = 1 + log(TF) — reduce el efecto de palabras muy frecuentes
    min_df=3,
    max_df=0.85
)

X_tfidf = tfidf.fit_transform(corpus_train)   # sparse (n_docs, n_vocab)
X_test_tfidf = tfidf.transform(corpus_test)   # solo transform, sin re-ajustar

# Inspeccionar: top palabras más discriminativas
feature_names = tfidf.get_feature_names_out()
doc_idx = 0
scores = zip(feature_names, X_tfidf[doc_idx].toarray()[0])
top_features = sorted(scores, key=lambda x: -x[1])[:10]
print(f"Top TF-IDF en documento {doc_idx}:")
for palabra, score in top_features:
    print(f"  {palabra:20}: {score:.4f}")
```

---

## 3. N-gramas

Un **n-grama** es una secuencia de $n$ tokens consecutivos. Los n-gramas capturan algo de contexto local sin procesar la secuencia completa.

- **Unigrama** (n=1): "gato", "come", "pescado" — equivale a BoW
- **Bigrama** (n=2): "gato_come", "come_pescado" — pares de palabras consecutivas
- **Trigrama** (n=3): "gato_come_pescado" — triples

Los bigramas permiten distinguir "no es bueno" de "es bueno" — el unigrama "bueno" es positivo, pero el bigrama "no_es_bueno" es negativo. Muy útil para análisis de sentimiento.

**Compromiso**: más n-gramas = más contexto capturado = vocabulario exponencialmente mayor = más sparsidad.

```python
# N-gramas en TF-IDF
tfidf_ngram = TfidfVectorizer(ngram_range=(1, 3), max_features=50000)
X_ngram = tfidf_ngram.fit_transform(corpus)

# N-gramas de caracteres — captura morfología y errores tipográficos
tfidf_char = TfidfVectorizer(
    analyzer='char_wb',    # n-gramas de caracteres dentro de palabras
    ngram_range=(3, 5),
    max_features=30000
)
X_char = tfidf_char.fit_transform(corpus)
```

---

## 4. Similitud entre Documentos

Con vectores TF-IDF, la **similitud coseno** mide cuán similares son dos documentos independientemente de su longitud:

$$\cos(\mathbf{u}, \mathbf{v}) = \frac{\mathbf{u} \cdot \mathbf{v}}{\|\mathbf{u}\|\|\mathbf{v}\|} \in [-1, 1]$$

Documentos con las mismas palabras en proporciones similares tienen similitud ≈ 1; documentos sin palabras en común tienen similitud = 0.

```python
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# Similitud de todos los documentos entre sí
sim_matrix = cosine_similarity(X_tfidf)

# Documentos más similares a un query
def documentos_similares(query, vectorizer, X, documentos, top_k=5):
    query_vec = vectorizer.transform([query])
    sims = cosine_similarity(query_vec, X).flatten()
    top_idx = np.argsort(sims)[::-1][:top_k]
    for idx in top_idx:
        print(f"  [{sims[idx]:.3f}] {documentos[idx][:80]}")

documentos_similares("gato y pescado", tfidf, X_tfidf, corpus)
```

---

## 5. Clasificación de Texto con TF-IDF

TF-IDF + modelos clásicos es un baseline muy fuerte para clasificación de texto. A menudo supera modelos más complejos en datasets pequeños.

```python
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.model_selection import cross_val_score

# Pipeline completo: preprocesamiento + modelo
pipeline_lr = Pipeline([
    ('tfidf', TfidfVectorizer(max_features=20000, ngram_range=(1,2),
                               sublinear_tf=True)),
    ('clf',   LogisticRegression(C=1.0, max_iter=1000))
])

pipeline_svm = Pipeline([
    ('tfidf', TfidfVectorizer(max_features=20000, ngram_range=(1,2),
                               sublinear_tf=True)),
    ('clf',   LinearSVC(C=1.0))
])

for nombre, pipe in [('LR', pipeline_lr), ('SVM', pipeline_svm)]:
    scores = cross_val_score(pipe, X_texto, y, cv=5, scoring='f1_macro')
    print(f"{nombre}: F1 = {scores.mean():.4f} ± {scores.std():.4f}")
```

---

## 6. Limitaciones de las Representaciones Clásicas

Las representaciones BoW y TF-IDF tienen limitaciones fundamentales que los embeddings densos resuelven:

**Sparsidad**: vectores de dimensión 50,000+ con 99.9% de ceros. Ineficientes en memoria y no generalizan bien.

**Sin semántica**: "gato" y "felino" son palabras completamente distintas para BoW aunque sean sinónimos. La similitud entre sus vectores es 0 si no comparten documentos.

**Sin contexto**: "banco" (asiento) y "banco" (financiero) tienen la misma representación BoW aunque sean conceptos completamente distintos.

**Sin orden**: "el perro mordió al hombre" ≡ "el hombre mordió al perro" en BoW.

Los embeddings densos (Word2Vec, GloVe) y los modelos contextuales (BERT, GPT) resuelven estas limitaciones.

---

## Resumen

| Método | Semántica | Orden | Sparse | Úsalo cuando |
|:-------|:---------:|:-----:|:------:|:------------|
| BoW | ❌ | ❌ | ✅ | Dataset muy pequeño, baseline rápido |
| TF-IDF | ❌ | ❌ | ✅ | Clasificación texto, retrieval, baseline |
| N-gramas | ⚠️ Local | ⚠️ Local | ✅ | Cuando el contexto local importa |
| Embeddings | ✅ | ❌ | ❌ | La mayoría de tareas NLP |
| BERT | ✅ | ✅ | ❌ | Tareas complejas con recursos |

---

## Ejercicios

**C1.** ¿Por qué una stopword como "el" tiene TF-IDF casi 0 aunque aparezca muchas veces en un documento?

**C2.** Dos documentos tienen vectores TF-IDF de normas muy diferentes (uno es 10× más largo). ¿Por qué la similitud coseno sigue siendo una comparación justa?

**C3.** Los bigramas capturan contexto local pero aumentan exponencialmente el vocabulario. ¿Cómo `min_df` y `max_features` ayudan a controlar esto?

**P1.** Clasifica el dataset de noticias `fetch_20newsgroups` de sklearn con: (a) BoW + Naive Bayes, (b) TF-IDF + SVM, (c) TF-IDF bigramas + LR. Compara F1-macro.

**P2.** Implementa un buscador simple: dado un query, devuelve los 5 documentos más similares usando TF-IDF + similitud coseno sobre cualquier corpus de texto.

---

## Ver también

- [[fundamentos-nlp]] — tokenización y vocabulario previos a la vectorización
- [[embeddings]] — representaciones densas que superan las limitaciones de TF-IDF
- [[modelos-no-supervisados]] — clustering con vectores TF-IDF para agrupar documentos

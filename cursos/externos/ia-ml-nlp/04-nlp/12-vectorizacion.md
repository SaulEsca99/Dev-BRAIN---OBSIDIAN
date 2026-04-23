---
tags: [nlp, vectorizacion, tfidf, bow, word2vec, embeddings, representacion]
area: nlp
modulo: "04 - NLP"
created: 2026-04-22
repos: [pln-vectorizacion-documentos]
---

# 🔢 Vectorización de Texto — De Palabras a Números

> Los modelos de ML no entienden palabras. Entienden números. La vectorización es el puente que transforma texto en representaciones matemáticas que los algoritmos pueden procesar.

---

## El problema central

```
Texto: "El aprendizaje automático es poderoso"
        ↓
Necesitamos:  [0.2, 0.8, 0.1, 0.5, ...]  ← un vector de números
```

Distintos métodos hacen esta transformación de formas muy diferentes, cada una con ventajas y desventajas.

---

## 1. Bag of Words (BoW) — La Bolsa de Palabras

### Idea
Ignora el orden de las palabras. Solo cuenta **cuántas veces aparece cada palabra** en el documento.

### Construcción paso a paso

**Corpus:**
```
Doc 1: "El gato come pescado"
Doc 2: "El perro come carne"
Doc 3: "El gato y el perro juegan"
```

**Paso 1: Construir el vocabulario**
```
vocabulario = {el, gato, come, pescado, perro, carne, y, juegan}
              (índice: 0   1     2     3       4     5    6    7)
```

**Paso 2: Vectorizar cada documento**
```
         el  gato  come  pescado  perro  carne   y  juegan
Doc 1: [  1,   1,    1,      1,     0,     0,   0,      0]
Doc 2: [  1,   0,    1,      0,     1,     1,   0,      0]
Doc 3: [  2,   1,    0,      0,     1,     0,   1,      1]
```

```python
from sklearn.feature_extraction.text import CountVectorizer

corpus = [
    "El gato come pescado",
    "El perro come carne",
    "El gato y el perro juegan"
]

vectorizer = CountVectorizer()
X = vectorizer.fit_transform(corpus)

print("Vocabulario:", vectorizer.vocabulary_)
print("Matriz BoW:")
print(X.toarray())
print("Features:", vectorizer.get_feature_names_out())
```

> [!warning] Problema con BoW
> - **No captura el orden**: "El perro muerde al hombre" = "El hombre muerde al perro"
> - **Palabras frecuentes dominan**: "el", "de", "la" aparecen en todos los documentos y son ruido
> - **Vectores dispersos**: si el vocabulario tiene 50,000 palabras, cada documento tiene un vector de 50,000 dimensiones con casi todo 0s

---

## 2. TF-IDF — Term Frequency - Inverse Document Frequency

### La idea brillante

No solo contar cuántas veces aparece una palabra (**TF**), sino también penalizar las palabras que aparecen en ***todos*** los documentos (porque no distinguen) usando **IDF**.

### Fórmulas

**TF (Term Frequency)** — relevancia en el documento:
$$TF(t, d) = \frac{\text{veces que aparece } t \text{ en } d}{\text{total de términos en } d}$$

**IDF (Inverse Document Frequency)** — rareza en el corpus:
$$IDF(t) = \log\left(\frac{N}{1 + df(t)}\right)$$

donde N = total de documentos, df(t) = documentos que contienen t

**TF-IDF** = la combinación:
$$\text{TF-IDF}(t, d) = TF(t, d) \times IDF(t)$$

### Intuición

| Palabra | TF en doc | IDF (rareza) | TF-IDF |
|---------|-----------|--------------|--------|
| "el" | Alta | Muy baja (aparece en todos) | Bajo ← **ignorada** |
| "aprendizaje" | Media | Alta (solo en docs de ML) | Alto ← **importante** |
| "máquina" | Alta | Alta | Muy alto ← **muy importante** |

```python
from sklearn.feature_extraction.text import TfidfVectorizer

corpus = [
    "el aprendizaje automático es genial",
    "el aprendizaje profundo usa redes neuronales",
    "las redes neuronales son potentes",
    "el gato come pescado en la cocina"
]

tfidf = TfidfVectorizer(
    max_features=1000,       # vocabulario máximo
    ngram_range=(1, 2),      # unigramas y bigramas
    min_df=2,                # ignorar palabras que aparecen en < 2 docs
    max_df=0.95,             # ignorar palabras en > 95% de docs
    sublinear_tf=True        # usar log(1 + tf) en lugar de tf
)

X_tfidf = tfidf.fit_transform(corpus)

print(f"Shape: {X_tfidf.shape}")  # (4 documentos, n_features)
print("Features:", tfidf.get_feature_names_out()[:10])

# Ver puntajes TF-IDF de un documento
doc_idx = 0
df_scores = pd.DataFrame({
    'palabra': tfidf.get_feature_names_out(),
    'tfidf': X_tfidf[doc_idx].toarray()[0]
})
print(df_scores[df_scores['tfidf'] > 0].sort_values('tfidf', ascending=False).head(10))
```

---

## 3. N-Gramas — Capturar algo de contexto

Un **n-grama** es una secuencia de N tokens consecutivos. Ayuda a capturar algo del contexto que BoW pierde.

```
Texto: "No me gusta el spam"

Unigramas (n=1): ["No", "me", "gusta", "el", "spam"]
Bigramas (n=2):  ["No me", "me gusta", "gusta el", "el spam"]
Trigramas (n=3): ["No me gusta", "me gusta el", "gusta el spam"]
```

```python
# TF-IDF con bigramas captura "no me gusta" como unidad
tfidf_bigram = TfidfVectorizer(ngram_range=(1, 2))
X = tfidf_bigram.fit_transform(corpus)
```

---

## 4. Word2Vec — Embeddings Semánticos

### El salto revolucionario (2013)

BoW y TF-IDF son **dispersos** (sparse) y no capturan semántica. Word2Vec crea vectores **densos** donde palabras similares tienen vectores similares.

```
rey - hombre + mujer ≈ reina
paris - francia + italia ≈ roma
```

### Dos arquitecturas

```
CBOW (Continuous Bag of Words):
  Input: palabras de contexto → Predice: palabra central
  "El ___ come" → predice "gato"

Skip-gram:
  Input: palabra central → Predice: palabras de contexto
  "gato" → predice ["El", "come"]
```

```python
from gensim.models import Word2Vec

# Corpus tokenizado
corpus_tokenizado = [
    ['el', 'aprendizaje', 'automático', 'es', 'genial'],
    ['las', 'redes', 'neuronales', 'aprenden', 'patrones'],
    ['python', 'es', 'el', 'lenguaje', 'de', 'la', 'ia'],
]

# Entrenar Word2Vec
modelo_w2v = Word2Vec(
    sentences=corpus_tokenizado,
    vector_size=100,    # dimensión del vector
    window=5,           # contexto: 5 palabras alrededor
    min_count=1,        # ignorar palabras que aparecen < 1 vez
    workers=4,          # CPUs para entrenamiento
    sg=1                # 0=CBOW, 1=Skip-gram
)

# Obtener vector de una palabra
vector_aprendizaje = modelo_w2v.wv['aprendizaje']  # vector de 100 dimensiones
print(f"Vector shape: {vector_aprendizaje.shape}")

# Palabras más similares
similares = modelo_w2v.wv.most_similar('aprendizaje', topn=5)
print("Más similares a 'aprendizaje':", similares)

# Analogías
# rey - hombre + mujer ≈ ?
resultado = modelo_w2v.wv.most_similar(
    positive=['reina', 'hombre'],
    negative=['mujer'],
    topn=1
)
```

---

## 5. Comparativa de métodos

| Método | Vector | Semántica | Tamaño | Orden | Velocidad |
|--------|--------|-----------|--------|-------|-----------|
| BoW | Disperso | ❌ No | Grande | ❌ No | ⚡ Muy rápido |
| TF-IDF | Disperso | Parcial | Grande | ❌ No | ⚡ Rápido |
| Word2Vec | Denso | ✅ Sí | Pequeño | ❌ No | 🔄 Medio |
| BERT | Denso, contextual | ✅✅ Sí | Pequeño | ✅ Sí | 🐢 Lento |

> [!tip] ¿Qué usar en práctica?
> - **Tarea simple** (clasificación de spam): TF-IDF + Naive Bayes funciona muy bien
> - **Similitud semántica**: Word2Vec o fastText
> - **Estado del arte**: BERT/RoBERTa (HuggingFace Transformers)
> - **En producción rápida**: TF-IDF siempre es un buen punto de partida

---

## 6. Pipeline completo: Texto → TF-IDF → Clasificación

```python
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# Datos de ejemplo
textos = [
    "Oferta especial 50% de descuento llama ya",
    "Hola amigo ¿cómo estás?",
    "Gana dinero fácil desde casa",
    "¿Nos vemos mañana para el café?",
    "Premio millonario te ha tocado",
]
etiquetas = ['spam', 'ham', 'spam', 'ham', 'spam']

X_train, X_test, y_train, y_test = train_test_split(textos, etiquetas, test_size=0.4)

# Pipeline texto → TF-IDF → Naive Bayes
pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(ngram_range=(1, 2))),
    ('clf',   MultinomialNB())
])

pipeline.fit(X_train, y_train)
y_pred = pipeline.predict(X_test)

print(classification_report(y_test, y_pred))

# Predecir nuevos textos
nuevos = ["Tienes un premio esperándote", "¿Cómo fue tu fin de semana?"]
print(pipeline.predict(nuevos))
```

---

## 🔗 Relacionado

- [[pln-vectorizacion-documentos]] — tu repo con implementación de TF-IDF y BoW
- [[11-preprocesamiento-texto]] — el paso anterior: limpiar el texto
- [[13-similitud-documentos]] — usar TF-IDF para medir similitud entre documentos
- [[15-analisis-sentimientos]] — TF-IDF + clasificador para sentimientos

---

## 📌 Resumen rápido

- **BoW**: cuenta ocurrencias de cada palabra. Simple pero pierde orden y semántica
- **TF-IDF**: penaliza palabras comunes, premia palabras raras y relevantes
- **N-gramas**: bigramas "no me gusta" captura más contexto que unigramas
- **Word2Vec**: embeddings densos con semántica. "rey - hombre + mujer ≈ reina"
- **Para clasificación de texto**: TF-IDF + Naive Bayes es el baseline perfecto
- **Estado del arte**: BERT y variantes (contextuales, bidireccionales)

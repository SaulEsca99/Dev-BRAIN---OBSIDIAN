---
tags: [pln, nlp, vectorizacion, tfidf, word2vec, jupyter, proyecto-github]
lenguajes: [python, jupyter-notebook]
github: "https://github.com/SaulEsca99/VECTORIZACI-N-DE-DOCUMENTOS"
estado: completado
tipo: proyecto-academico
---

# Vectorización de Documentos 📊

> Técnicas para convertir texto en representaciones numéricas que los modelos de ML pueden entender.

---

## 🎯 El problema

Los modelos de ML trabajan con números, no con palabras. La **vectorización** convierte texto en vectores numéricos preservando información semántica.

---

## 📐 Métodos implementados

### 1. Bag of Words (BoW)

```python
from sklearn.feature_extraction.text import CountVectorizer

corpus = ["El perro ladra", "El gato maúlla", "El perro y el gato"]
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(corpus)
# X es una matriz sparse: filas=documentos, columnas=palabras
print(vectorizer.get_feature_names_out())
# ['el', 'gato', 'ladra', 'maulla', 'perro', 'y']
```

**Problema**: no considera la importancia relativa de las palabras.

### 2. TF-IDF (Term Frequency — Inverse Document Frequency)

$$\text{TF-IDF}(t, d) = \text{TF}(t,d) \times \log\frac{N}{\text{DF}(t)}$$

```python
from sklearn.feature_extraction.text import TfidfVectorizer

tfidf = TfidfVectorizer()
X = tfidf.fit_transform(corpus)
# Palabras comunes en todos los docs → peso bajo
# Palabras únicas en pocos docs → peso alto
```

**Ventaja**: penaliza palabras muy frecuentes (artículos, preposiciones).

### 3. Word2Vec (Embeddings)

```python
from gensim.models import Word2Vec

sentences = [doc.split() for doc in corpus]
model = Word2Vec(sentences, vector_size=100, window=5, min_count=1)

# Similitud semántica
model.wv.similarity('rey', 'reina')   # → 0.89
model.wv.most_similar('perro')        # → [('gato', 0.85), ...]
```

**Ventaja**: captura relaciones semánticas (rey - hombre + mujer ≈ reina).

---

## ⚖️ Comparativa

| Método | Semántica | Tamaño | Velocidad |
|---|---|---|---|
| BoW | ❌ No | Grande (sparse) | Rápido |
| TF-IDF | ❌ No | Grande (sparse) | Rápido |
| Word2Vec | ✅ Sí | Denso (100-300d) | Medio |
| BERT | ✅ Contextual | Denso (768d) | Lento |

---

## 🔗 Relacionado

- [[tecnologias-de-lenguaje-natural]] — Sem. 5
- [[aprendizaje-de-maquina]] — ML sobre vectores de texto
- [[pln-documentos-similares]] — uso de estas representaciones
- [[pln-expresiones-regulares]] — preprocesamiento previo

## 📍 Repositorio
[github.com/SaulEsca99/VECTORIZACI-N-DE-DOCUMENTOS](https://github.com/SaulEsca99/VECTORIZACI-N-DE-DOCUMENTOS)

---
tags: [pln, nlp, similitud, coseno, jupyter, proyecto-github]
lenguajes: [python, jupyter-notebook]
github: "https://github.com/SaulEsca99/IDENTIFICACI-N-DE-PALABRAS-FRASES-Y-DOCUMENTOS-SIMILARES"
estado: completado
tipo: proyecto-academico
---

# Identificación de Documentos Similares 🔗

> Cálculo de similitud semántica entre palabras, frases y documentos usando álgebra lineal y NLP.

---

## 🎯 Métricas de similitud

### Similitud Coseno (la más usada en NLP)

$$\text{sim}(A, B) = \frac{A \cdot B}{\|A\| \|B\|} = \frac{\sum A_i B_i}{\sqrt{\sum A_i^2} \cdot \sqrt{\sum B_i^2}}$$

```python
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer

documentos = ["ML es fascinante", "Deep Learning es ML avanzado", "Python es un lenguaje"]

tfidf = TfidfVectorizer()
X = tfidf.fit_transform(documentos)

# Matriz de similitud
similitudes = cosine_similarity(X)
# similitudes[0][1] → similitud entre doc 0 y doc 1
```

### Similitud de Jaccard

$$J(A, B) = \frac{|A \cap B|}{|A \cup B|}$$

```python
def jaccard(set_a, set_b):
    interseccion = set_a & set_b
    union = set_a | set_b
    return len(interseccion) / len(union)

tokens_a = set("machine learning es genial".split())
tokens_b = set("machine learning es increible".split())
jaccard(tokens_a, tokens_b)  # → 0.6
```

---

## 📱 Aplicaciones reales

- **Motores de búsqueda**: rankear documentos por relevancia
- **Sistemas de recomendación**: artículos similares
- **Detección de plagio**: similitud alta = posible copia
- **Clustering de noticias**: agrupar por tema

---

## 🔗 Relacionado

- [[tecnologias-de-lenguaje-natural]] — Sem. 5
- [[pln-vectorizacion-documentos]] — vectorización previa
- [[algebra-lineal]] — producto punto y norma (Sem. 2)
- [[trabajo-terminal-I]] — asistente que compara consultas con resultados

## 📍 Repositorio
[github.com/SaulEsca99/IDENTIFICACI-N-DE-PALABRAS-FRASES-Y-DOCUMENTOS-SIMILARES](https://github.com/SaulEsca99/IDENTIFICACI-N-DE-PALABRAS-FRASES-Y-DOCUMENTOS-SIMILARES)

---
tags: [pln, nlp, resumen, textrank, jupyter, proyecto-github]
lenguajes: [python, jupyter-notebook]
github: "https://github.com/SaulEsca99/IDENTIFICACI-N-DE-FRASES-CLAVE-Y-RESUMEN-AUTOM-TICO-DE-TEXTO"
estado: completado
tipo: proyecto-academico
---

# Identificación de Frases Clave y Resumen Automático 📝

> Extracción de las ideas más importantes de un texto usando algoritmos de grafos aplicados a NLP.

---

## 🎯 Dos tareas relacionadas

1. **Extracción de frases clave**: identificar los términos más representativos del documento
2. **Resumen automático extractivo**: seleccionar las oraciones más importantes

---

## 🧠 Algoritmo TextRank (extracción)

TextRank es el **PageRank de Google aplicado a texto**. Trata las oraciones como nodos en un grafo, y la similitud entre ellas como aristas.

```python
import nltk
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer

def textrank_resumen(texto, n_oraciones=3):
    oraciones = nltk.sent_tokenize(texto)
    
    # Vectorizar oraciones
    tfidf = TfidfVectorizer()
    matriz = tfidf.fit_transform(oraciones).toarray()
    
    # Matriz de similitud (grafo)
    similitudes = cosine_similarity(matriz)
    
    # Calcular PageRank sobre el grafo
    scores = similitudes.sum(axis=1)
    indices_top = scores.argsort()[-n_oraciones:][::-1]
    
    return [oraciones[i] for i in sorted(indices_top)]
```

---

## 📊 Evaluación: ROUGE

```python
# ROUGE-N mide el traslape de N-gramas entre resumen generado y referencia
# ROUGE-1: unigramas | ROUGE-2: bigramas | ROUGE-L: subsecuencia más larga

from rouge_score import rouge_scorer
scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2'], use_stemmer=True)
scores = scorer.score(referencia, generado)
```

---

## 🔗 Relacionado

- [[tecnologias-de-lenguaje-natural]] — Sem. 5
- [[pln-vectorizacion-documentos]] — base de vectorización
- [[pln-documentos-similares]] — similitud entre oraciones
- [[trabajo-terminal-I]] — asistente conversacional usa técnicas similares

## 📍 Repositorio
[github.com/SaulEsca99/IDENTIFICACI-N-DE-FRASES-CLAVE-Y-RESUMEN-AUTOM-TICO-DE-TEXTO](https://github.com/SaulEsca99/IDENTIFICACI-N-DE-FRASES-CLAVE-Y-RESUMEN-AUTOM-TICO-DE-TEXTO)

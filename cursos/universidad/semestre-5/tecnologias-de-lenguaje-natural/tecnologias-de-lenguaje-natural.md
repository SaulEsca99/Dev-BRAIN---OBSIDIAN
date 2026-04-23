---
tags: [pln, nlp, texto, semestre-5, escom]
semestre: 5
estado: en-curso
---

# Tecnologías de Lenguaje Natural

## Descripción
Procesamiento automático del lenguaje humano: tokenización, representación de texto, modelos de lenguaje y aplicaciones.

## Temas principales
- Preprocesamiento: tokenización, stemming, lemmatización
- Expresiones regulares → [[pln-expresiones-regulares]]
- Representaciones de texto: BoW, TF-IDF, Word2Vec → [[pln-vectorizacion-documentos]]
- Modelos de lenguaje clásicos (N-gramas)
- Clasificación de texto y análisis de sentimientos
- Similitud de documentos → [[pln-documentos-similares]]
- Frases clave y resumen automático → [[pln-frases-clave-resumen]]
- Transformers y BERT (introducción)

## Librerías
```python
import nltk          # procesamiento básico
import spacy         # NLP avanzado
import re            # expresiones regulares
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import pipeline  # Hugging Face
```

## Proyectos relacionados
- [[pln-expresiones-regulares]]
- [[pln-vectorizacion-documentos]]
- [[pln-documentos-similares]]
- [[pln-frases-clave-resumen]]
- [[sentimental-path-finder]]
- [[sentiment-analysis-app]]
- [[trabajo-terminal-I]] — asistente conversacional

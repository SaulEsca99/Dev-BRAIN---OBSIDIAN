---
tags: [pln, nlp, regex, normalizacion, jupyter, proyecto-github]
lenguajes: [python, jupyter-notebook]
github: "https://github.com/SaulEsca99/Fundamentos-de-PLN-Expresiones-Regulares-y-Normalizaci-n-de-Texto"
estado: completado
tipo: proyecto-academico
---

# Fundamentos de PLN — Expresiones Regulares y Normalización 🔤

> Preprocesamiento de texto: el paso más crítico en cualquier pipeline de NLP. Garbage in → garbage out.

---

## 🎯 Por qué normalizar el texto

Antes de vectorizar o modelar, el texto debe limpiarse:
- "Machine Learning", "machine learning", "ML" → mismo concepto
- "corrió", "correr", "corre" → misma raíz
- URLs, emojis, números → ruido para muchos modelos

---

## 🔧 Técnicas implementadas

### 1. Expresiones regulares básicas

```python
import re

texto = "Hola! Visita https://google.com o llama al 555-1234. 😊"

# Eliminar URLs
sin_urls = re.sub(r'http[s]?://\S+', '', texto)

# Eliminar caracteres especiales (conservar letras y espacios)
limpio = re.sub(r'[^a-záéíóúüñA-Z\s]', '', texto)

# Extraer números de teléfono
telefonos = re.findall(r'\d{3}-\d{4}', texto)

# Tokenizar
tokens = re.split(r'\s+', limpio.strip())
```

### 2. Tokenización y Stopwords

```python
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

nltk.download('punkt')
nltk.download('stopwords')

texto = "El aprendizaje automático es una rama de la inteligencia artificial"
tokens = word_tokenize(texto.lower(), language='spanish')
stop_words = set(stopwords.words('spanish'))
tokens_limpios = [t for t in tokens if t not in stop_words]
# → ['aprendizaje', 'automático', 'rama', 'inteligencia', 'artificial']
```

### 3. Stemming vs Lemmatización

```python
from nltk.stem import SnowballStemmer
import spacy

# Stemming (más rápido, menos preciso)
stemmer = SnowballStemmer('spanish')
stemmer.stem("corriendo")    # → "corr"
stemmer.stem("corrió")       # → "corr"

# Lemmatización (más preciso)
nlp = spacy.load("es_core_news_sm")
doc = nlp("corriendo corrió correr")
[token.lemma_ for token in doc]  # → ["correr", "correr", "correr"]
```

---

## 📦 Pipeline completo

```python
def preprocesar(texto):
    texto = texto.lower()
    texto = re.sub(r'http\S+', '', texto)          # URLs
    texto = re.sub(r'[^a-záéíóúüñ\s]', '', texto) # Caracteres especiales
    tokens = word_tokenize(texto, language='spanish')
    tokens = [t for t in tokens if t not in stop_words]
    tokens = [stemmer.stem(t) for t in tokens]
    return ' '.join(tokens)
```

---

## 🔗 Relacionado

- [[tecnologias-de-lenguaje-natural]] — Sem. 5
- [[pln-vectorizacion-documentos]] — siguiente paso después de preprocesar
- [[python]] — módulo `re`, NLTK, spaCy

## 📍 Repositorio
[github.com/SaulEsca99/Fundamentos-de-PLN-Expresiones-Regulares-y-Normalizaci-n-de-Texto](https://github.com/SaulEsca99/Fundamentos-de-PLN-Expresiones-Regulares-y-Normalizaci-n-de-Texto)

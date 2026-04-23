---
tags: [nlp, fundamentos, corpus, pipeline, nltk, spacy, historia]
area: nlp
modulo: "04 - NLP"
created: 2026-04-22
repos: [pln-expresiones-regulares, pln-vectorizacion-documentos]
---

# 📝 Fundamentos de NLP — Procesamiento de Lenguaje Natural

> "El lenguaje es la forma en que los humanos compartimos el pensamiento. Si queremos que las máquinas entiendan a los humanos, deben entender el lenguaje."

---

## 1. ¿Por qué es difícil el lenguaje natural?

El lenguaje natural (el que hablamos los humanos) NO fue diseñado para las computadoras. Tiene:

### Ambigüedad en múltiples niveles

**Léxica** (una palabra, varios significados):
```
"banco" → institución financiera / asiento para sentarse / banco de peces
"vino" → bebida alcohólica / pasado de "venir"
```

**Sintáctica** (una oración, varias estructuras):
```
"Vi al hombre con el telescopio"
→ ¿Yo usé el telescopio para ver al hombre?
→ ¿El hombre tenía un telescopio?
```

**Semántica** (significado implícito):
```
"¿Puedes pasarme la sal?" → No es una pregunta sobre tu capacidad física
"Genial, otro lunes..." → Sarcasmo, el sentimiento es negativo
```

**Referencial** (pronombres y contexto):
```
"El perro asustó al gato. Estaba asustado."
→ ¿Quién estaba asustado? ¿El perro o el gato?
```

---

## 2. Historia del NLP

```
1950s    → Alan Turing propone el Test de Turing
           Sistemas basados en reglas escritas a mano

1960-80s → ELIZA (el primer "chatbot" con reglas de patrones)
           Gramáticas formales, parsing sintáctico

1990s    → Estadística entra al NLP
           Hidden Markov Models para Part-of-Speech tagging
           N-gramas para modelado de lenguaje

2000s    → SVM y ML clásico dominan el NLP
           TF-IDF se vuelve estándar para IR (Information Retrieval)

2013     → Word2Vec (Google) → los embeddings cambian todo
           Las palabras se representan como vectores densos

2017     → "Attention is All You Need" → Transformers
           BERT, GPT y el NLP moderno nace aquí

2020s    → GPT-3, GPT-4, LLaMA → LLMs (Large Language Models)
           ChatGPT: NLP accesible para el público general
```

---

## 3. Conceptos Fundamentales

### Corpus
Un **corpus** (plural: corpora) es una colección de textos usada para entrenar o evaluar modelos de NLP.

```python
# Un corpus simple
corpus = [
    "El aprendizaje automático es fascinante",
    "Me gusta programar con Python",
    "La inteligencia artificial está cambiando el mundo",
    "Python es el lenguaje más usado en IA"
]
```

Tipos de corpora:
- **Monolingüe**: texto en un solo idioma
- **Bilingüe**: texto en dos idiomas (para traducción)
- **Anotado**: con etiquetas manuales (POS tags, entidades, sentimiento)
- **Especializado**: medicina, derecho, ciencia

### Token y Tokenización

Un **token** es la unidad mínima de texto que el modelo procesa. Puede ser una palabra, subpalabra o carácter.

```
"El gato come pescado" → ["El", "gato", "come", "pescado"]
                        → 4 tokens (nivel palabra)
```

### Vocabulario

El conjunto de todos los tokens únicos en el corpus.

```python
corpus = ["El gato come", "El perro corre", "El gato duerme"]
palabras = [w for sent in corpus for w in sent.lower().split()]
vocabulario = set(palabras)
print(vocabulario)  # {'el', 'gato', 'come', 'perro', 'corre', 'duerme'}
print(f"Tamaño del vocabulario: {len(vocabulario)}")
```

---

## 4. El Pipeline de NLP completo

El pipeline es la secuencia de pasos para procesar texto:

```
Texto crudo
    ↓
1. Limpieza (eliminar HTML, URLs, caracteres especiales)
    ↓
2. Tokenización (dividir en tokens)
    ↓
3. Normalización (lowercase, stopwords, stemming/lemmatización)
    ↓
4. Vectorización (texto → números)
    ↓
5. Modelo (clasificación, extracción, generación...)
    ↓
6. Resultado
```

```python
import re
import nltk
import spacy
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import SnowballStemmer

nltk.download(['punkt', 'stopwords', 'punkt_tab'], quiet=True)

stop_words = set(stopwords.words('spanish'))
stemmer = SnowballStemmer('spanish')

def pipeline_nlp(texto):
    # 1. Lowercase
    texto = texto.lower()
    
    # 2. Eliminar URLs
    texto = re.sub(r'http\S+', '', texto)
    
    # 3. Eliminar caracteres especiales
    texto = re.sub(r'[^a-záéíóúüñ\s]', '', texto)
    
    # 4. Tokenizar
    tokens = word_tokenize(texto, language='spanish')
    
    # 5. Eliminar stopwords
    tokens = [t for t in tokens if t not in stop_words]
    
    # 6. Stemming
    tokens = [stemmer.stem(t) for t in tokens]
    
    return tokens

texto = "El aprendizaje automático está revolucionando el mundo de la IA!"
resultado = pipeline_nlp(texto)
print(resultado)  # → ['aprend', 'automat', 'revolucion', 'mund', 'ia']
```

---

## 5. Herramientas del ecosistema NLP en Python

### NLTK (Natural Language Toolkit)
- El más clásico y educativo
- Muchos algoritmos pero algo lento
- Ideal para aprender los fundamentos

```python
import nltk
# Tokenizar
from nltk.tokenize import word_tokenize, sent_tokenize
# Part-of-Speech tagging
from nltk import pos_tag
# Stopwords
from nltk.corpus import stopwords
# Stemming
from nltk.stem import SnowballStemmer, PorterStemmer
```

### spaCy
- Producción: rápido y eficiente
- Modelos preentrenados en múltiples idiomas
- Lematización, NER, dependencias sintácticas

```python
import spacy

# Cargar modelo en español
nlp = spacy.load("es_core_news_sm")  # pip install spacy; python -m spacy download es_core_news_sm

doc = nlp("El presidente de México visitó la capital argentina.")

# Tokens con info rica
for token in doc:
    print(f"{token.text:15} | lemma: {token.lemma_:12} | POS: {token.pos_:8} | dep: {token.dep_}")

# Entidades nombradas (NER)
for ent in doc.ents:
    print(f"{ent.text} → {ent.label_}")
    # México → GPE (geo-political entity)
    # capital argentina → LOC
```

### Hugging Face Transformers
- Estado del arte: BERT, GPT, T5, etc.
- Modelos preentrenados listos para usar

```python
from transformers import pipeline

# Análisis de sentimiento en español (zero-shot, no necesitas entrenar)
classifier = pipeline("sentiment-analysis", model="nlptown/bert-base-multilingual-uncased-sentiment")
resultado = classifier("Este producto es increíble, lo recomiendo mucho")
print(resultado)  # → [{'label': '5 stars', 'score': 0.87}]
```

---

## 6. Tareas de NLP — El catálogo

| Tarea | Descripción | Input | Output |
|-------|------------|-------|--------|
| **Clasificación de texto** | Categorizar documentos | "Es fraude" | spam / no spam |
| **NER** | Detectar entidades | "Apple lanzó..." | Apple → ORG |
| **POS Tagging** | Etiquetar partes del discurso | "El gato" | El/DET, gato/NOUN |
| **Análisis de sentimiento** | Detectar emoción | "Me encanta" | positivo |
| **Resumen automático** | Resumir documentos | Artículo largo | Párrafo corto |
| **Traducción** | Traduce entre idiomas | "Hola" | "Hello" |
| **QA** | Responder preguntas | Contexto + pregunta | Respuesta |
| **Generación** | Completar/generar texto | "Había una vez..." | Historia |

---

## 🔗 Relacionado

- [[pln-expresiones-regulares]] — repo con el pipeline de preprocesamiento
- [[11-preprocesamiento-texto]] — detalle de limpieza y normalización
- [[12-vectorizacion]] — cómo pasar del texto a números
- [[sentiment-analysis-app]] — aplicación completa de clasificación NLP

---

## 📌 Resumen rápido

- El lenguaje es difícil por la **ambigüedad** en múltiples niveles
- **Corpus** = colección de textos para entrenar/evaluar
- **Token** = unidad mínima (palabra, subpalabra)
- **Pipeline NLP**: limpiar → tokenizar → normalizar → vectorizar → modelo
- **Herramientas**: NLTK (aprender), spaCy (producción), HuggingFace (estado del arte)
- Los transformers (BERT, GPT) revolucionaron el NLP en 2017-2020

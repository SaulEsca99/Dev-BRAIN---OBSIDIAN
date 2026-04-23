---
tags: [nlp, preprocesamiento, regex, tokenizacion, stopwords, stemming, lemmatizacion, nltk, spacy]
area: nlp
modulo: "04 - NLP"
created: 2026-04-22
repos: [pln-expresiones-regulares]
---

# 🔧 Preprocesamiento de Texto en NLP

> "Garbage in, garbage out." El preprocesamiento es el 80% del trabajo en NLP. Un pipeline limpio marca la diferencia entre un modelo bueno y uno malo.

---

## ¿Por qué preprocesar el texto?

El texto crudo del mundo real es ruidoso:
```
"Hola!! Visita http://oferta.com/💥 AHORRA el 50% YA!! 😍😍 #descuento"
```

Un modelo NO puede aprender de esto. Necesitas extraer la señal del ruido:
```
→ "hola visitar ahorrar descuento"
```

---

## 1. Expresiones Regulares (Regex) — La herramienta de limpieza

Las regex son patrones que describes para encontrar o reemplazar texto. Son la herramienta de limpieza más poderosa del NLP.

### Sintaxis básica

| Patrón | Significado | Ejemplo |
|--------|------------|---------|
| `.` | Cualquier carácter | `c.t` → "cat", "cut", "cot" |
| `*` | 0 o más del anterior | `ca*t` → "ct", "cat", "caat" |
| `+` | 1 o más del anterior | `ca+t` → "cat", "caat" |
| `?` | 0 o 1 del anterior | `colou?r` → "color", "colour" |
| `\d` | Dígito [0-9] | `\d{3}` → "123" |
| `\w` | Palabra [a-zA-Z0-9_] | `\w+` → cualquier palabra |
| `\s` | Espacio en blanco | `\s+` → uno o más espacios |
| `^` | Inicio de línea | `^Hola` → líneas que empiezan con "Hola" |
| `$` | Fin de línea | `!\s*$` → líneas que terminan con "!" |
| `[...]` | Conjunto de caracteres | `[aeiou]` → cualquier vocal |
| `[^...]` | Negación del conjunto | `[^a-z]` → no minúsculas |
| `(...)` | Grupo de captura | `(hola|hi)` → "hola" o "hi" |

### Limpieza estándar con regex

```python
import re

texto = "Hola!! Visita http://oferta.com o llama al +52 555-1234. 😍 #descuento"

# 1. Eliminar URLs
texto = re.sub(r'https?://\S+|www\.\S+', '', texto)

# 2. Eliminar menciones y hashtags (para redes sociales)
texto = re.sub(r'@\w+|#\w+', '', texto)

# 3. Eliminar emojis (caracteres Unicode fuera del rango ASCII)
texto = re.sub(r'[^\x00-\x7F]+', '', texto)  # solo ASCII
# o más específico:
texto = re.sub(r'[\U00010000-\U0010ffff]', '', texto, flags=re.UNICODE)

# 4. Eliminar números de teléfono y números en general
texto = re.sub(r'\+?\d[\d -]{8,}\d', '', texto)  # teléfonos
texto = re.sub(r'\d+', '', texto)                   # todos los números

# 5. Conservar solo letras y espacios
texto = re.sub(r'[^a-záéíóúüñA-ZÁÉÍÓÚÜÑ\s]', '', texto)

# 6. Eliminar espacios múltiples
texto = re.sub(r'\s{2,}', ' ', texto).strip()

print(texto)  # → "Hola Visita o llama al descuento"
```

### Extracción con regex

```python
texto = "Contacto: juan@email.com o pedro.garcia@empresa.com.mx"

# Extraer todos los emails
emails = re.findall(r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}', texto)
print(emails)  # → ['juan@email.com', 'pedro.garcia@empresa.com.mx']

# Extraer fechas en formato DD/MM/YYYY
texto2 = "Nacido el 15/03/1999, vence el 01/01/2025"
fechas = re.findall(r'\d{2}/\d{2}/\d{4}', texto2)
print(fechas)  # → ['15/03/1999', '01/01/2025']
```

---

## 2. Tokenización

**Tokenizar** = dividir el texto en unidades (tokens).

### Tokenización por palabras

```python
import nltk
from nltk.tokenize import (
    word_tokenize,      # tokenización estándar
    sent_tokenize,      # por oraciones
    TweetTokenizer,     # para tweets/redes sociales
    MWETokenizer        # para frases multipalabra
)

nltk.download(['punkt', 'punkt_tab'], quiet=True)

texto = "El aprendizaje automático es genial. ¡Aprende Python hoy!"

# Por palabras
tokens_palabras = word_tokenize(texto, language='spanish')
print(tokens_palabras)
# → ['El', 'aprendizaje', 'automático', 'es', 'genial', '.', '¡', 'Aprende', 'Python', 'hoy', '!']

# Por oraciones
tokens_oraciones = sent_tokenize(texto, language='spanish')
print(tokens_oraciones)
# → ['El aprendizaje automático es genial.', '¡Aprende Python hoy!']
```

### Tokenización con spaCy (más avanzada)

```python
import spacy
nlp = spacy.load("es_core_news_sm")

doc = nlp("Aprendí ML en 3 meses con Python. ¡Funciona increíble!")

tokens = [token.text for token in doc if not token.is_space]
print(tokens)
# → ['Aprendí', 'ML', 'en', '3', 'meses', 'con', 'Python', '.', '¡', 'Funciona', 'increíble', '!']
```

---

## 3. Stopwords — Eliminar el Ruido

Las **stopwords** son palabras muy frecuentes que no aportan significado para la mayoría de las tareas:

```
"el", "la", "los", "de", "en", "un", "y", "a", "que", "se"...
```

```python
from nltk.corpus import stopwords

nltk.download('stopwords', quiet=True)

stop_words_es = set(stopwords.words('spanish'))
print(f"Stopwords en español: {len(stop_words_es)}")  # → 313 palabras

tokens = ['el', 'aprendizaje', 'es', 'muy', 'importante', 'para', 'la', 'ia']
tokens_limpios = [t for t in tokens if t.lower() not in stop_words_es]
print(tokens_limpios)  # → ['aprendizaje', 'importante', 'ia']
```

> [!warning] Stopwords no siempre son malas
> Para análisis de sentimiento: "No me gusta" → eliminar "no" cambia el sentimiento a "me gusta". Adápta tus stopwords según la tarea.

```python
# Stopwords personalizadas
mi_stop_words = stop_words_es.copy()
mi_stop_words.discard('no')      # quitar "no" de stopwords
mi_stop_words.discard('nunca')   # quitar "nunca"
mi_stop_words.add('etc')         # agregar palabras propias
```

---

## 4. Stemming — Reducción a la Raíz

**Stemming** corta el sufijo de las palabras para quedarse con la raíz. Es rápido pero puede producir raíces sin significado.

```
"corriendo" → "corr"
"corrió"    → "corr"
"correr"    → "corr"
"corremos"  → "correm"   ← puede ser impreciso
```

```python
from nltk.stem import SnowballStemmer

stemmer = SnowballStemmer('spanish')

palabras = ['aprendizaje', 'aprendiendo', 'aprendió', 'aprender', 'aprendemos']
for p in palabras:
    print(f"{p:20} → {stemmer.stem(p)}")
# aprendizaje          → aprend
# aprendiendo          → aprend
# aprendió             → aprend
# aprender             → aprend
# aprendemos           → aprend
```

---

## 5. Lemmatización — Reducción a la Forma Canónica

**Lemmatización** usa el vocabulario y gramática para encontrar la **forma base** (lemma) de cada palabra. Es más lento pero más preciso.

```
"corriendo" → "correr"    ✅ (verbo infinitivo)
"perros"    → "perro"     ✅ (singular)
"mejores"   → "bueno"     ✅ (superlativo → positivo)
```

```python
import spacy

nlp = spacy.load("es_core_news_sm")

texto = "Los perros estaban corriendo velozmente por los parques"
doc = nlp(texto)

for token in doc:
    print(f"{token.text:15} → lemma: {token.lemma_:12} | POS: {token.pos_}")
# Los            → lemma: el           | POS: DET
# perros         → lemma: perro        | POS: NOUN
# estaban        → lemma: estar        | POS: AUX
# corriendo      → lemma: correr       | POS: VERB
# velozmente     → lemma: velozmente   | POS: ADV
```

### Stemming vs Lemmatización

| Característica | Stemming | Lemmatización |
|---------------|----------|---------------|
| Velocidad | ⚡ Muy rápido | 🐢 Más lento |
| Precisión | Regular (puede deformar) | Alta (forma válida) |
| Contexto | No considera contexto | Usa gramática |
| Uso típico | Búsqueda de información | NLP de producción |
| Ejemplo | "mejor" → "mejor" | "mejores" → "bueno" |

---

## 6. Part-of-Speech (POS) Tagging

Etiquetar cada palabra con su función gramatical:

```python
doc = nlp("El rápido zorro marrón salta sobre el perro perezoso")

for token in doc:
    print(f"{token.text:10} | {token.pos_:6} | {token.tag_:5} | {spacy.explain(token.pos_)}")
# El         | DET    | DA0MS | determiner
# rápido     | ADJ    | AQ0MS | adjective
# zorro      | NOUN   | NCMS0 | noun
# salta      | VERB   | VMIP3 | verb
```

---

## 7. Reconocimiento de Entidades (NER)

```python
texto = "El CEO de Apple, Tim Cook, visitó la sede de Microsoft en Redmond, Washington."
doc = nlp(texto)

for ent in doc.ents:
    print(f"{ent.text:25} → {ent.label_:10} ({spacy.explain(ent.label_)})")
# Apple                     → ORG        (Companies, agencies, institutions)
# Tim Cook                  → PER        (Named person or family)
# Microsoft                 → ORG
# Redmond, Washington       → LOC        (Non-GPE locations)
```

---

## 🔗 Relacionado

- [[pln-expresiones-regulares]] — tu repo con implementación de todo este módulo
- [[10-fundamentos-nlp]] — el pipeline general donde encaja el preprocesamiento
- [[12-vectorizacion]] — el siguiente paso después de preprocesar
- [[04-limpieza-de-datos]] — limpieza de datos tabulares (similar philosophy)

---

## 📌 Resumen rápido

- **Regex**: patrón `re.sub(r'patrón', 'reemplazo', texto)` para limpiar texto
- **Tokenizar**: `word_tokenize()` de NLTK o `nlp(texto)` de spaCy
- **Stopwords**: `[t for t in tokens if t not in stop_words]`
- **Stemming**: rápido, impreciso. `stemmer.stem(palabra)` → raíz cruda
- **Lemmatización**: lento, preciso. `token.lemma_` en spaCy → forma válida
- **POS**: `token.pos_` en spaCy → qué parte del discurso
- **NER**: `doc.ents` en spaCy → detecta personas, lugares, organizaciones

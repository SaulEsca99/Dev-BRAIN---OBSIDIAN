---
tags: [nlp, fundamentos-nlp, tokenizacion, pipeline-nlp, vocabulario, OOV, subword, BPE, wordpiece]
area: nlp
tema: "Fundamentos de NLP"
subtemas: [pipeline-nlp, tokenizacion, vocabulario, OOV, subword-tokenization, BPE, WordPiece, SentencePiece, normalización-texto]
related: [[representacion-texto], [[embeddings]], [[transformer]], [[redes-neuronales-densas]]]
created: 2026-05-27
---

# Fundamentos de NLP

> El Procesamiento del Lenguaje Natural (NLP) es el campo que permite a las máquinas entender, generar y manipular texto humano. El lenguaje es el medio más rico y ambiguo de comunicación: "Banco" puede ser un asiento o una institución financiera; "no es un crimen ser inteligente" es irónico o literal según el contexto. Convertir esa complejidad en representaciones matemáticas que los modelos puedan procesar es el problema central del NLP.

---

## 1. El Pipeline NLP

El **pipeline NLP** es la secuencia de pasos que transforma texto crudo en representaciones procesables. Aunque los modelos modernos (BERT, GPT) aprenden muchos de estos pasos de forma implícita, conocer el pipeline es esencial para entender sus fundamentos.

```
Texto crudo → Normalización → Tokenización → Vocabulario → Representación numérica → Modelo
```

**Normalización**: homogeneizar el texto antes de procesarlo. Incluye:
- Convertir a minúsculas: "Python" → "python"
- Eliminar acentos (o no, según el idioma)
- Expandir contracciones: "don't" → "do not"
- Eliminar caracteres especiales o HTML
- Normalización Unicode: distintas representaciones del mismo carácter

**Tokenización**: dividir el texto en unidades básicas (**tokens**). Es la decisión más crítica del pipeline — define la granularidad del vocabulario.

**Vocabulario**: el conjunto de todos los tokens únicos que el modelo conoce. Define el "diccionario" del modelo.

**Representación numérica**: convertir tokens a vectores numéricos (IDs, embeddings).

---

## 2. Tokenización

### Tokenización por palabras

La forma más intuitiva: dividir por espacios y puntuación.

```
"El gato come pescado." → ["El", "gato", "come", "pescado", "."]
```

**Problema**: el vocabulario puede ser enorme (millones de palabras únicas en todos los idiomas), y las palabras fuera del vocabulario (**OOV** — Out-Of-Vocabulary) como nombres propios, términos técnicos o errores tipográficos no pueden representarse.

### Tokenización por caracteres

Cada carácter individual es un token. Vocabulario muy pequeño (~100 tokens) y sin OOV.

**Problema**: las secuencias son muy largas (cada palabra se convierte en múltiples tokens) y los modelos deben aprender desde cero que "c-a-t" significa gato.

### Tokenización por Subwords — El Estándar Moderno

Los modelos modernos (BERT, GPT) usan tokenización por **subwords**: vocabulario de ~30,000–50,000 subunidades que incluye palabras comunes completas y partes de palabras raras.

**"tokenization"** → `["token", "##ization"]` (BERT)
**"tokenization"** → `["token", "ization"]` (GPT)
**"DeepMind"** → `["Deep", "Mind"]`
**"supercalifragilístico"** → `["super", "cali", "fragi", "lís", "tico"]`

Las palabras raras se descomponen en subwords conocidos — elimina el OOV manteniendo vocabularios manejables.

### BPE — Byte Pair Encoding

BPE construye el vocabulario de subwords fusionando iterativamente los pares de tokens más frecuentes:

1. Inicializar con caracteres individuales
2. Contar todos los pares de tokens adyacentes en el corpus
3. Fusionar el par más frecuente en un token nuevo
4. Repetir hasta alcanzar el tamaño de vocabulario deseado

```python
# Ejemplo conceptual de BPE
corpus_inicial = ["l o w", "l o w e r", "n e w e s t", "w i d e s t"]
# Pares frecuentes: (e,s) aparece 2 veces, (e,w) 2 veces...
# Fusionar (e,s) → "es"
# corpus → ["l o w", "l o w e r", "n e w es t", "w i d es t"]
# Fusionar (es,t) → "est"
# corpus → ["l o w", "l o w e r", "n e w est", "w i d est"]
# etc.
```

### WordPiece

Similar a BPE pero en lugar de fusionar los pares más frecuentes, fusiona los que maximizan la probabilidad del corpus de entrenamiento:

$$\text{score}(A, B) = \frac{P(AB)}{P(A) \cdot P(B)}$$

Prefiere fusionar pares que co-ocurren más de lo esperado por azar. Es el método usado por BERT. Los tokens de continuación se marcan con `##`.

### SentencePiece

Trata el texto como secuencia de bytes Unicode — no necesita tokenización por espacios previa. Funciona con cualquier idioma incluyendo chino, japonés y árabe (sin separadores de palabras). Usado por T5, mBERT y muchos modelos multilingüe.

```python
from transformers import AutoTokenizer

# BERT — WordPiece
tokenizer_bert = AutoTokenizer.from_pretrained('bert-base-uncased')
tokens = tokenizer_bert("tokenization is fascinating")
print(tokens['input_ids'])
print(tokenizer_bert.convert_ids_to_tokens(tokens['input_ids']))
# ['[CLS]', 'token', '##ization', 'is', 'fascinating', '[SEP]']

# GPT-2 — BPE
tokenizer_gpt = AutoTokenizer.from_pretrained('gpt2')
tokens = tokenizer_gpt("tokenization is fascinating")
print(tokenizer_gpt.convert_ids_to_tokens(tokens['input_ids']))
# ['token', 'ization', 'Ġis', 'Ġfascinating']   (Ġ = espacio previo)

# Tokens especiales
print("Token CLS:", tokenizer_bert.cls_token, "→", tokenizer_bert.cls_token_id)
print("Token SEP:", tokenizer_bert.sep_token, "→", tokenizer_bert.sep_token_id)
print("Token PAD:", tokenizer_bert.pad_token, "→", tokenizer_bert.pad_token_id)
```

---

## 3. Vocabulario y Tokens Especiales

El **vocabulario** es el diccionario del modelo — el conjunto de todos los tokens que puede procesar. El tamaño del vocabulario es un balance:

- **Vocabulario pequeño**: más OOV, tokens de subword muy pequeños → secuencias largas
- **Vocabulario grande**: sin OOV, tokens más significativos → más parámetros en la capa de embedding

Valores típicos: BERT usa ~30,000 tokens, GPT-4 usa ~100,000 (tiktoken con BPE).

### Tokens Especiales

Los modelos de NLP usan tokens especiales que no representan texto real sino información estructural:

| Token | Modelo | Significado |
|:------|:-------|:------------|
| `[CLS]` | BERT | Inicio de secuencia — su embedding resume el documento |
| `[SEP]` | BERT | Separador entre oraciones |
| `[MASK]` | BERT | Token enmascarado en preentrenamiento |
| `[PAD]` | BERT/GPT | Relleno para igualar longitudes en un batch |
| `<s>` | GPT | Inicio de texto |
| `</s>` | GPT | Fin de texto |
| `<unk>` | Varios | Token desconocido (OOV) |

---

## 4. Normalización de Texto

Antes de tokenizar, normalizar el texto mejora la consistencia:

```python
import re
import unicodedata

def normalizar_texto(texto, idioma='es'):
    # 1. Unicode NFC — forma canónica
    texto = unicodedata.normalize('NFC', texto)

    # 2. Minúsculas
    texto = texto.lower()

    # 3. Eliminar URLs
    texto = re.sub(r'http\S+|www\S+', ' ', texto)

    # 4. Eliminar menciones y hashtags (para redes sociales)
    texto = re.sub(r'@\w+|#\w+', ' ', texto)

    # 5. Normalizar espacios múltiples
    texto = re.sub(r'\s+', ' ', texto).strip()

    # 6. Expandir contracciones (inglés)
    contracciones = {"don't": "do not", "can't": "cannot", "i'm": "i am"}
    for contraccion, expansion in contracciones.items():
        texto = texto.replace(contraccion, expansion)

    return texto

# Pipeline completo con spaCy
import spacy
nlp = spacy.load('es_core_news_sm')

texto = "El gato NO corrió hacia la tienda."
doc = nlp(texto)
for token in doc:
    print(f"Texto: {token.text:12} | Lemma: {token.lemma_:12} | "
          f"POS: {token.pos_:6} | Es stop: {token.is_stop}")
```

---

## 5. Lematización y Stemming

**Stemming**: elimina los sufijos de una palabra de forma heurística para obtener la raíz. Rápido pero no produce palabras reales: "correr" → "corr", "corriendo" → "corr".

**Lematización**: obtiene la forma canónica (lema) de la palabra usando información morfológica y del contexto. Más lento pero produce palabras reales: "corriendo" → "correr", "mejores" → "bueno".

```python
import spacy
nlp = spacy.load('es_core_news_sm')

palabras = ["corriendo", "mejores", "hubiera", "computadoras", "comiendo"]
doc = nlp(" ".join(palabras))
for token in doc:
    print(f"{token.text:15} → {token.lemma_}")
```

---

## Resumen

| Técnica | Vocabulario | OOV | Longitud secuencia | Úsalo con |
|:--------|:-----------:|:---:|:-----------------:|:----------|
| Por palabras | Grande | Sí | Corta | Modelos legacy |
| Por caracteres | ~100 | No | Muy larga | Modelos de carácter |
| BPE | ~50k | No | Media | GPT, RoBERTa |
| WordPiece | ~30k | No | Media | BERT |
| SentencePiece | Variable | No | Media | T5, modelos multilingüe |

---

## Ejercicios

**C1.** ¿Por qué la tokenización por palabras tiene problemas con idiomas como el árabe o el chino? ¿Cómo lo resuelve SentencePiece?

**C2.** BPE fusiona el par de tokens más frecuente en cada iteración. ¿Qué tipo de palabras terminarán como tokens únicos? ¿Y cuáles se dividirán en subwords?

**C3.** El token `[CLS]` de BERT "resume" el documento. ¿Cómo puede un solo vector representar todo el contenido de un texto?

**P1.** Tokeniza el mismo texto con BERT, GPT-2 y T5. Compara: número de tokens resultantes, cómo manejan palabras raras, palabras en español y nombres propios.

**P2.** Implementa BPE desde cero en Python sobre un corpus pequeño en español. Visualiza cómo evoluciona el vocabulario en las primeras 20 iteraciones.

---

## Ver también

- [[representacion-texto]] — cómo convertir tokens en vectores numéricos
- [[embeddings]] — representaciones densas aprendidas de tokens
- [[transformer]] — la arquitectura que usa estos tokens como entrada
- [[modelos-preentrenados]] — BERT y GPT que definen sus propios tokenizadores

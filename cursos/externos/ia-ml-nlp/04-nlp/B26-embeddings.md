---
tags: [embeddings, word2vec, glove, fasttext, subword, analogias, transfer-learning-nlp]
area: nlp
tema: "Word Embeddings: Word2Vec, GloVe y FastText"
subtemas: [word2vec, skip-gram, CBOW, negative-sampling, GloVe, FastText, analogias, sentence-embeddings]
related: [[fundamentos-nlp], [[representacion-texto]], [[transformer]], [[modelos-preentrenados]]]
created: 2026-05-27
---

# Word Embeddings: Word2Vec, GloVe y FastText

> La hipótesis distribucional — "conocerás una palabra por la compañía que lleva" (Firth, 1957) — es el fundamento de los word embeddings. Las palabras que aparecen en contextos similares tienen significados similares. Los embeddings codifican esto en vectores densos de baja dimensión donde la similitud geométrica refleja la similitud semántica.

---

## 1. ¿Qué es un Embedding?

Un **embedding** convierte un token discreto (un ID de vocabulario) en un vector denso de dimensión continua $d$ (típicamente 50–1024):

$$\text{Embedding}: \{1, 2, \ldots, |V|\} \to \mathbb{R}^d$$

A diferencia de BoW (vectores de dimensión $|V|$ con casi todos ceros), los embeddings son **densos** — todos los componentes tienen valores significativos. La dimensión $d \ll |V|$.

La clave: **la geometría del espacio de embeddings refleja la semántica**. Palabras similares tienen vectores cercanos (alta similitud coseno); palabras con relaciones analógicas tienen vectores con la misma dirección de diferencia.

---

## 2. Word2Vec

### Hipótesis distribucional

Word2Vec aprende embeddings entrenando una red neuronal superficial para predecir el contexto de cada palabra. La idea: para predecir bien qué palabras aparecen cerca de "rey", el modelo debe aprender qué significa "rey".

Word2Vec tiene dos variantes que difieren en la dirección de la predicción:

### Skip-gram: predecir contexto desde la palabra central

Dada una palabra central $w_t$, predecir las palabras de su ventana de contexto $\{w_{t-k}, \ldots, w_{t-1}, w_{t+1}, \ldots, w_{t+k}\}$:

$$\mathcal{L} = \sum_t \sum_{-k \leq j \leq k, j \neq 0} \log P(w_{t+j} | w_t)$$

La probabilidad se define con softmax sobre todos los embeddings de salida:

$$P(w_O | w_I) = \frac{\exp(\mathbf{v}_{w_O}^T \mathbf{v}_{w_I})}{\sum_{w=1}^{|V|} \exp(\mathbf{v}_w^T \mathbf{v}_{w_I})}$$

**Skip-gram** funciona mejor con palabras raras — cada aparición genera múltiples pares de entrenamiento.

### CBOW: predecir la palabra desde el contexto

En lugar de predecir el contexto desde la palabra, **CBOW** (Continuous Bag of Words) predice la palabra central a partir del promedio de los embeddings del contexto. Más rápido y funciona mejor con palabras frecuentes.

### Negative Sampling

El denominador del softmax requiere sumar sobre todo el vocabulario ($|V|$ términos) — prohibitivo con vocabularios de 100k+ palabras. **Negative Sampling** aproxima el objetivo seleccionando solo $k$ palabras negativas (no contexto) para cada par positivo:

$$\mathcal{L} \approx \log \sigma(\mathbf{v}_{w_O}^T \mathbf{v}_{w_I}) + \sum_{i=1}^k \mathbb{E}_{w_i \sim P_n}[\log \sigma(-\mathbf{v}_{w_i}^T \mathbf{v}_{w_I})]$$

Las palabras negativas se muestrean con probabilidad $P_n(w) \propto f(w)^{3/4}$ — palabras frecuentes se muestrean más pero la potencia 3/4 reduce la dominancia de las más comunes.

### Propiedades de los Embeddings Word2Vec

Lo sorprendente de Word2Vec es que las relaciones semánticas se codifican como operaciones vectoriales:

$$\mathbf{v}(\text{rey}) - \mathbf{v}(\text{hombre}) + \mathbf{v}(\text{mujer}) \approx \mathbf{v}(\text{reina})$$

$$\mathbf{v}(\text{Madrid}) - \mathbf{v}(\text{España}) + \mathbf{v}(\text{Francia}) \approx \mathbf{v}(\text{París})$$

Estas **analogías vectoriales** emergen naturalmente del entrenamiento sin supervisiónexplícita.

```python
from gensim.models import Word2Vec
from gensim.models import KeyedVectors
import numpy as np

# Entrenar Word2Vec desde cero
oraciones = [frase.split() for frase in corpus]   # lista de listas de tokens

modelo = Word2Vec(
    sentences=oraciones,
    vector_size=300,     # dimensión de los embeddings
    window=5,            # tamaño de la ventana de contexto
    min_count=5,         # ignorar palabras con < 5 apariciones
    sg=1,                # 1=skip-gram, 0=CBOW
    negative=10,         # número de muestras negativas
    epochs=10,
    workers=4
)

# Guardar y cargar
modelo.wv.save('word2vec.kv')
wv = KeyedVectors.load('word2vec.kv')

# Operaciones semánticas
print("Palabras similares a 'rey':")
for palabra, similitud in wv.most_similar('rey', topn=5):
    print(f"  {palabra}: {similitud:.4f}")

# Analogías: rey - hombre + mujer = ?
resultado = wv.most_similar(
    positive=['rey', 'mujer'],
    negative=['hombre'],
    topn=3
)
print("\nRey - Hombre + Mujer =", resultado[0][0])

# Similitud coseno
print(f"\nSimilitud(rey, reina): {wv.similarity('rey', 'reina'):.4f}")
print(f"Similitud(rey, silla): {wv.similarity('rey', 'silla'):.4f}")

# Vector de una palabra
vector_rey = wv['rey']   # numpy array de shape (300,)
```

---

## 3. GloVe — Global Vectors

Word2Vec aprende de ventanas de contexto locales. **GloVe** (Global Vectors for Word Representation) incorpora estadísticas globales del corpus — la matriz de co-ocurrencia completa.

La función objetivo de GloVe minimiza la diferencia entre el producto de dos vectores de embedding y el logaritmo de la frecuencia de co-ocurrencia:

$$\mathcal{L} = \sum_{i,j=1}^{|V|} f(X_{ij})\left(\mathbf{w}_i^T\tilde{\mathbf{w}}_j + b_i + \tilde{b}_j - \log X_{ij}\right)^2$$

donde $X_{ij}$ es el número de veces que la palabra $j$ aparece en el contexto de $i$, y $f(X_{ij})$ es una función de ponderación que reduce el efecto de co-ocurrencias muy frecuentes.

**GloVe vs. Word2Vec**:
- GloVe incorpora co-ocurrencias globales → mejor para palabras raras
- Word2Vec es más eficiente computacionalmente y escala mejor a corpus muy grandes
- En la práctica, el rendimiento es similar — depende del corpus y la tarea

```python
# Cargar embeddings GloVe preentrenados (de https://nlp.stanford.edu/projects/glove/)
def cargar_glove(path_glove, dim=300):
    embeddings = {}
    with open(path_glove, encoding='utf-8') as f:
        for linea in f:
            partes = linea.strip().split()
            palabra = partes[0]
            vector  = np.array(partes[1:], dtype=np.float32)
            embeddings[palabra] = vector
    print(f"Cargados {len(embeddings)} embeddings de dimensión {dim}")
    return embeddings

# Crear matriz de embeddings para usar con nn.Embedding
def crear_matriz_embeddings(vocab, embeddings_dict, dim=300):
    matriz = np.random.randn(len(vocab), dim).astype(np.float32) * 0.01
    encontrados = 0
    for palabra, idx in vocab.items():
        if palabra.lower() in embeddings_dict:
            matriz[idx] = embeddings_dict[palabra.lower()]
            encontrados += 1
    print(f"Palabras con embedding preentrenado: {encontrados}/{len(vocab)}")
    return matriz
```

---

## 4. FastText — Embeddings de Subword

Word2Vec y GloVe asignan un vector a cada palabra completa. Para palabras fuera del vocabulario (OOV) o variantes morfológicas, no tienen representación.

**FastText** representa cada palabra como la suma de los embeddings de sus **n-gramas de caracteres**:

$$\mathbf{v}(\text{"where"}) = \mathbf{v}(\text{"whe"}) + \mathbf{v}(\text{"her"}) + \mathbf{v}(\text{"ere"}) + \mathbf{v}(\text{"<wh"}) + \mathbf{v}(\text{"re>"})$$

(donde `<` y `>` marcan el inicio y fin de palabra)

**Ventajas**:
- **Sin OOV**: cualquier palabra nueva puede representarse como suma de n-gramas conocidos
- **Morfología**: "correr", "corriendo", "corrió" comparten n-gramas → embeddings similares
- **Errores tipográficos**: "compuatdora" ≈ "computadora" en el espacio de subwords
- **Idiomas morfológicamente ricos**: turco, árabe, finlandés se benefician especialmente

```python
import fasttext

# Entrenar FastText
modelo_ft = fasttext.train_unsupervised(
    'corpus.txt',
    model='skipgram',    # o 'cbow'
    dim=300,
    minCount=5,
    minn=3,              # n-gramas de caracteres: mínimo 3
    maxn=6,              # máximo 6
    epoch=10
)

# OOV con FastText — funciona!
vector_oov = modelo_ft.get_word_vector("computadorra")   # error tipográfico
print(f"Vector OOV shape: {vector_oov.shape}")   # (300,) — tiene vector!

# Palabras similares
print(modelo_ft.get_nearest_neighbors('correr'))

# Clasificación con FastText (más rápido que sklearn + TF-IDF)
modelo_clf = fasttext.train_supervised(
    'datos_train.txt',   # formato: __label__CLASE texto de la instancia
    epoch=25,
    lr=0.5,
    wordNgrams=2
)
resultado = modelo_clf.test('datos_test.txt')
print(f"Precision: {resultado[1]:.4f}, Recall: {resultado[2]:.4f}")
```

---

## 5. Sentence Embeddings

Los embeddings de palabras no capturan el significado de frases completas. Para representar oraciones enteras, varias aproximaciones:

**Promedio simple**: promediar los embeddings de todas las palabras. Rápido y sorprendentemente efectivo como baseline.

**TF-IDF weighted average**: promediar ponderando por TF-IDF — palabras más informativas contribuyen más.

**Sentence-BERT (SBERT)**: fine-tuning de BERT con una pérdida de similitud semántica (siamese network). Produce embeddings de oración muy superiores a los promedios de word embeddings.

```python
from sentence_transformers import SentenceTransformer
import numpy as np

# Modelo preentrenado para español
modelo_st = SentenceTransformer('paraphrase-multilingual-mpnet-base-v2')

oraciones = [
    "El gato está sobre la alfombra",
    "El felino descansa en la alfombra",
    "El perro juega en el jardín"
]

embeddings = modelo_st.encode(oraciones)   # (3, 768)
print(f"Shape: {embeddings.shape}")

# Similitud semántica entre oraciones
from sklearn.metrics.pairwise import cosine_similarity
sim = cosine_similarity(embeddings)
print("\nMatriz de similitud:")
for i, ori in enumerate(oraciones):
    for j, orj in enumerate(oraciones):
        if i < j:
            print(f"  [{sim[i,j]:.3f}] '{ori[:30]}' ↔ '{orj[:30]}'")
```

---

## Resumen

| Método | OOV | Contexto | Morfología | Úsalo cuando |
|:-------|:---:|:--------:|:----------:|:------------|
| Word2Vec | ❌ | Local | ❌ | Corpus grande, palabras comunes |
| GloVe | ❌ | Global | ❌ | Cuando las co-ocurrencias globales importan |
| FastText | ✅ | Local | ✅ | Idiomas morfológicos, errores, OOV |
| SBERT | ✅ | Completo | ✅ | Similitud semántica entre frases |
| BERT | ✅ | Completo | ✅ | Tareas complejas con contexto |

---

## Ejercicios

**C1.** La analogía "rey - hombre + mujer = reina" funciona con Word2Vec. ¿Qué propiedad del entrenamiento hace que estas relaciones emerjan en el espacio de embeddings?

**C2.** FastText puede representar palabras OOV. ¿Qué ventaja tiene esto sobre word2vec en un sistema de producción donde los usuarios escriben errores tipográficos?

**C3.** Promediar embeddings de palabras para obtener embeddings de oración pierde el orden. ¿Puedes pensar en dos oraciones con las mismas palabras pero diferente significado donde el promedio sería idéntico?

**P1.** Entrena Word2Vec sobre el corpus de Wikipedia en español. Verifica 5 analogías semánticas y 5 sintácticas. ¿Cuántas se resuelven correctamente?

**P2.** Compara similitud semántica entre pares de oraciones usando: promedio de Word2Vec, TF-IDF weighted average, y SBERT. ¿Cuál captura mejor el significado?

---

## Ver también

- [[fundamentos-nlp]] — tokenización y vocabulario previo a los embeddings
- [[representacion-texto]] — BoW y TF-IDF que los embeddings superan
- [[transformer]] — BERT y GPT usan embeddings contextuales (un vector diferente por contexto)
- [[modelos-preentrenados]] — usar embeddings preentrenados masivos

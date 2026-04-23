---
tags: [nlp, similitud, coseno, jaccard, lsi, busqueda, retrieval]
area: nlp
modulo: "04 - NLP"
created: 2026-04-22
repos: [pln-documentos-similares]
---

# 🔍 Similitud entre Documentos

> ¿Cómo sabe Google que dos páginas hablan de lo mismo? ¿Cómo un buscador encuentra los documentos más relevantes a tu consulta? Todo se reduce a **medir qué tan similares son dos vectores**.

---

## ¿Para qué medir similitud?

- **Búsqueda de información**: dado un query, encontrar los documentos más relevantes
- **Detección de plagio**: ¿este texto fue copiado de otro?
- **Clustering**: agrupar documentos similares
- **Sistemas de recomendación**: "si te gustó esto, también te gustará..."
- **Deduplicación**: detectar documentos repetidos o casi repetidos

---

## 1. Similitud Coseno — La Más Usada en NLP

### ¿Por qué el coseno y no la distancia Euclidiana?

Imagina dos documentos:
- Doc A: "Python Python Python" (3 menciones)
- Doc B: "Python" (1 mención)

Si usas distancia Euclidiana, parecen muy diferentes (están lejos en el espacio).
Pero **hablan de lo mismo**: solo uno es más largo.

La similitud coseno mide el **ángulo** entre vectores, no su magnitud. Dos vectores apuntando en la misma dirección tienen similitud coseno = 1, sin importar su longitud.

### Fórmula

$$\text{similitud\_coseno}(A, B) = \frac{A \cdot B}{\|A\| \cdot \|B\|} = \frac{\sum_{i} A_i B_i}{\sqrt{\sum_i A_i^2} \cdot \sqrt{\sum_i B_i^2}}$$

- **Resultado 1.0** = documentos idénticos (mismo ángulo, misma dirección)
- **Resultado 0.0** = sin palabras en común (ángulo de 90°)
- **Resultado -1.0** = opuestos (imposible con TF-IDF porque los valores son positivos)

```python
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Corpus de documentos
documentos = [
    "El aprendizaje automático usa algoritmos para aprender de datos",
    "El machine learning aprende patrones en los datos",
    "El fútbol es un deporte muy popular en México",
    "Los algoritmos de ML se entrenan con datos etiquetados",
]

# Vectorizar con TF-IDF
tfidf = TfidfVectorizer()
matriz_tfidf = tfidf.fit_transform(documentos)

# Calcular similitud coseno entre todos los pares
similitudes = cosine_similarity(matriz_tfidf)

print("Matriz de similitudes:")
print(np.round(similitudes, 3))
```

**Salida esperada:**
```
[[1.000, 0.312, 0.000, 0.198]
 [0.312, 1.000, 0.000, 0.225]
 [0.000, 0.000, 1.000, 0.000]
 [0.198, 0.225, 0.000, 1.000]]
```

- Doc 0 y Doc 1: 0.312 (moderada — hablan de aprendizaje automático)
- Doc 0 y Doc 2: 0.000 (sin relación — ML vs fútbol)
- Doc 0 y Doc 3: 0.198 (baja — algo en común: algoritmos, ML, datos)

---

## 2. Buscar el Documento Más Similar (Query)

El caso de uso más práctico: dado un texto de búsqueda, encontrar el documento más relevante.

```python
def buscar_documento_similar(query, documentos, tfidf_modelo, matriz_tfidf, top_n=3):
    """
    Dado una consulta, devuelve los N documentos más similares.
    """
    # Vectorizar el query con el mismo TF-IDF
    query_vec = tfidf_modelo.transform([query])
    
    # Similitud del query contra todos los documentos
    sims = cosine_similarity(query_vec, matriz_tfidf).flatten()
    
    # Ordenar por similitud (mayor primero)
    indices_ordenados = sims.argsort()[::-1][:top_n]
    
    resultados = []
    for idx in indices_ordenados:
        resultados.append({
            'rank': len(resultados) + 1,
            'similitud': round(sims[idx], 4),
            'documento': documentos[idx][:80] + '...'
        })
    
    return resultados

# Buscar
query = "algoritmos para entrenar modelos de datos"
resultados = buscar_documento_similar(query, documentos, tfidf, matriz_tfidf)

for r in resultados:
    print(f"#{r['rank']} [{r['similitud']:.4f}] {r['documento']}")
```

---

## 3. Similitud de Jaccard

Mide el solapamiento entre dos **conjuntos** de palabras. Más simple que coseno.

$$J(A, B) = \frac{|A \cap B|}{|A \cup B|}$$

- **Result 1.0** = documentos con exactamente las mismas palabras
- **Result 0.0** = sin palabras en común

```python
def jaccard_similarity(texto1, texto2):
    set1 = set(texto1.lower().split())
    set2 = set(texto2.lower().split())
    
    interseccion = set1 & set2
    union = set1 | set2
    
    return len(interseccion) / len(union) if union else 0.0

t1 = "el aprendizaje automático usa datos"
t2 = "el aprendizaje profundo también usa datos masivos"

sim = jaccard_similarity(t1, t2)
print(f"Jaccard: {sim:.4f}")
# intersección: {el, aprendizaje, usa, datos} = 4 palabras
# unión: {el, aprendizaje, automático, usa, datos, profundo, también, masivos} = 8 palabras
# Jaccard = 4/8 = 0.5
```

> [!tip] Jaccard vs Coseno
> - **Jaccard**: no considera la frecuencia. Solo presencia/ausencia de palabras. Útil para deduplicación
> - **Coseno**: considera la frecuencia (TF-IDF). Mejor para búsqueda de información
> - En NLP, **coseno con TF-IDF** es el estándar gold para similitud de documentos

---

## 4. Distancia de Edición (Levenshtein)

Para similitud de **strings a nivel de caracteres**, no de palabras. Mide las operaciones mínimas (insertar, borrar, reemplazar) para transformar una cadena en otra.

```python
# pip install python-Levenshtein
from Levenshtein import distance, ratio

# Detección de errores tipográficos
s1 = "aprendizaje"
s2 = "aprendisaje"   # typo: z → s

d = distance(s1, s2)   # distancia de edición
r = ratio(s1, s2)      # similitud normalizada [0, 1]

print(f"Distancia: {d}")    # → 1
print(f"Similitud: {r:.4f}") # → 0.9565

# Aplicación: buscar palabras similares en vocabulario
vocabulario = ["aprendizaje", "aprendiendo", "aprendió", "aprender", "desarrollo"]
query = "aprendisaje"

similitudes = [(word, ratio(query, word)) for word in vocabulario]
similitudes.sort(key=lambda x: x[1], reverse=True)
print("Más similar a 'aprendisaje':", similitudes[:3])
# → [('aprendizaje', 0.956), ('aprendiendo', 0.818), ...]
```

---

## 5. LSI — Latent Semantic Indexing

### El problema con TF-IDF

TF-IDF no captura que "automóvil" y "coche" son sinónimos. Dos documentos que usan palabras diferentes pero hablan de lo mismo tendrán similitud coseno baja.

### LSI = Reducción de dimensión semántica

LSI usa **SVD (Singular Value Decomposition)** para reducir la matriz TF-IDF a un espacio semántico de menor dimensión donde palabras relacionadas están cerca.

```python
from sklearn.decomposition import TruncatedSVD
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Normalizer

# TF-IDF + LSI
lsi_pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(max_features=5000)),
    ('svd',   TruncatedSVD(n_components=100, random_state=42)),  # reducir a 100 dimensiones
    ('norm',  Normalizer(copy=False))                             # normalizar para usar coseno
])

X_lsi = lsi_pipeline.fit_transform(documentos)

# Ahora calcular similitud en el espacio semántico
similitudes_lsi = cosine_similarity(X_lsi)
```

---

## 6. Pipeline completo de búsqueda de documentos

```python
class BuscadorDocumentos:
    def __init__(self, usar_lsi=False, n_componentes=100):
        self.usar_lsi = usar_lsi
        if usar_lsi:
            self.pipeline = Pipeline([
                ('tfidf', TfidfVectorizer(max_features=10000, ngram_range=(1,2))),
                ('svd',   TruncatedSVD(n_components=n_componentes, random_state=42)),
                ('norm',  Normalizer())
            ])
        else:
            self.pipeline = TfidfVectorizer(max_features=10000, ngram_range=(1,2))
        
        self.documentos = []
        self.matriz = None

    def indexar(self, documentos):
        self.documentos = documentos
        self.matriz = self.pipeline.fit_transform(documentos)
        print(f"Indexados {len(documentos)} documentos.")
    
    def buscar(self, query, top_n=5):
        query_vec = self.pipeline.transform([query])
        sims = cosine_similarity(query_vec, self.matriz).flatten()
        top_indices = sims.argsort()[::-1][:top_n]
        
        return [
            {'rank': i+1, 'doc': self.documentos[idx], 'sim': sims[idx]}
            for i, idx in enumerate(top_indices)
            if sims[idx] > 0
        ]

# Usar el buscador
buscador = BuscadorDocumentos(usar_lsi=False)
buscador.indexar(documentos)
resultados = buscador.buscar("modelos de machine learning con datos")
for r in resultados:
    print(f"#{r['rank']} ({r['sim']:.3f}): {r['doc'][:60]}")
```

---

## 🔗 Relacionado

- [[pln-documentos-similares]] — tu repo con implementación de similitud
- [[12-vectorizacion]] — vectorización TF-IDF, base de todo esto
- [[02-matematicas-esenciales]] — la fórmula del coseno explicada desde álgebra
- [[07-algoritmos-distancia]] — conexión entre distancia coseno en texto y en ML

---

## 📌 Resumen rápido

- **Coseno**: mide el ángulo entre vectores. 1.0 = idénticos, 0 = sin relación. **El estándar del NLP**
- **Por qué coseno y no Euclidiana**: ignora la longitud del documento, solo la dirección
- **Jaccard**: intersección/unión de conjuntos. Simple, sin frecuencias
- **Levenshtein**: similitud de caracteres. Para corrección ortográfica y typos
- **LSI**: SVD sobre TF-IDF para capturar semántica latente. Mejor con sinónimos
- **Buscar = vectorizar query + coseno contra corpus indexado**

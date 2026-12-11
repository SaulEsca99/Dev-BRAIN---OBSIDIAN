---
tags: [ia, ml, nlp, curso, indice]
area: inteligencia-artificial
tipo: curso-externo
created: 2026-04-22
---

# 🧠 Curso: Inteligencia Artificial — ML, NLP y Ciencia de Datos

> "La IA no reemplaza la inteligencia humana, la amplifica." — Fei-Fei Li

Este curso contiene **apuntes teóricos completos** organizados desde cero. Están conectados directamente a tus repositorios de GitHub para que la teoría y el código vayan juntos.

---

## 🗺️ Mapa del curso

```
IA (Inteligencia Artificial)
├── Machine Learning (ML)
│   ├── Supervisado → clasificación, regresión
│   ├── No supervisado → clustering, reducción de dimensión
│   └── Por refuerzo → agentes, recompensas
├── Procesamiento de Lenguaje Natural (NLP)
│   ├── Preprocesamiento de texto
│   ├── Representación vectorial
│   └── Modelos de lenguaje
└── Búsqueda e Inteligencia Simbólica
    └── Grafos, BFS, DFS, A*
```

---

## 📚 Módulos

### 🟣 Módulo 0 — Antes de empezar
| Apunte | Descripción |
|--------|------------|
| *(este archivo)* | Índice del curso |

### 🔵 Módulo 1 — Fundamentos
| Apunte | Descripción |
|--------|------------|
| [[01-que-es-ia-ml-nlp]] | Panorama completo: IA, ML, DL, NLP, Agentes |
| [[02-matematicas-esenciales]] | Álgebra lineal, probabilidad y estadística para IA |

### 🟢 Módulo 2 — Ciencia de Datos
| Apunte | Descripción |
|--------|------------|
| [[03-ciclo-de-vida-del-dato]] | Datasets, features, splits, data leakage |
| [[04-limpieza-de-datos]] | Nulos, outliers, encoding, escalado |
| [[05-analisis-exploratorio]] | EDA: estadísticas, correlaciones, visualizaciones |

### 🟡 Módulo 3 — Machine Learning
| Apunte | Descripción |
|--------|------------|
| [[06-flujo-de-trabajo-ml]] | Pipeline completo con scikit-learn |
| [[06b-regresion-lineal]] | Regresión lineal, MSE, gradiente, Ridge, Lasso |
| [[06c-clustering]] | K-Means, DBSCAN, aprendizaje no supervisado |
| [[06d-redes-neuronales]] | Neurona, backpropagation, activaciones, PyTorch |
| [[07-algoritmos-distancia]] | KNN, métricas de distancia, normalización |
| [[08-clasificacion-regresion]] | SVM, árboles de decisión, Random Forest |
| [[09-evaluacion-modelos]] | Accuracy, F1, ROC, cross-validation |

### 🟠 Módulo 4 — NLP (Procesamiento de Lenguaje Natural)
| Apunte | Descripción |
|--------|------------|
| [[10-fundamentos-nlp]] | Historia, corpus, pipeline NLP completo |
| [[11-preprocesamiento-texto]] | Regex, tokenización, stopwords, lematización |
| [[12-vectorizacion]] | Bag of Words, TF-IDF, Word2Vec, embeddings |
| [[13-similitud-documentos]] | Similitud coseno, Jaccard, LSI |
| [[14-extraccion-frases-clave]] | TF-IDF ranking, RAKE, TextRank, KeyBERT |
| [[15-analisis-sentimientos]] | VADER, TextBlob, modelos ML para sentimiento |

### 🔴 Módulo 5 — Algoritmos de Búsqueda
| Apunte | Descripción |
|--------|------------|
| [[16-busqueda-grafos]] | BFS, DFS, A*, aplicaciones en NLP |

### 🟤 Módulo 9 — Datasets de imágenes (guía práctica)
| Apunte | Descripción |
|:-------|:------------|
| [[00-guia-datasets-imagenes]] | Índice, orden de lectura, resumen de una página y lista de verificación |
| [[D01-que-es-un-dataset-de-imagenes]] | Muestra, etiqueta, tensor; qué hay dentro de un dataset descargado |
| [[D02-diseno-del-problema-y-clases]] | Clases, micro vs macroexpresión, tamaño de muestra, ética |
| [[D03-captura-y-etiquetado]] | fps, onset/apex/offset, kappa de Cohen, ruido de etiquetas |
| [[D04-particion-de-datos]] | Train/val/test, fuga por sujeto, LOSO |
| [[D05-preprocesamiento]] | Detección, alineación, normalización, flujo óptico |
| [[D06-desbalance-y-aumento-de-datos]] | Pesos por clase, muestreo ponderado, pérdida focal, aumento |
| [[D07-evaluacion]] | Matriz de confusión, UAR, UF1, bootstrap por sujeto |
| [[D08-organizacion-en-disco]] | Estructuras de carpetas, manifiesto CSV, validación |
| [[D09-como-python-carga-el-dataset]] | `Dataset`, `DataLoader`, `ImageFolder`, secuencias |
| [[D10-proyecto-integrador]] | Pipeline completo ejecutable y paso a datos reales |

---

## 🔗 Repositorios conectados

| Repo | Área | Nota del proyecto |
|------|------|-------------------|
| `Algoritmos-basados-en-distancias-en-Python-ML` | ML | [[algoritmos-distancias-ml]] |
| `Carga-de-datos-en-Python---ML` | Datos | [[carga-datos-python-ml]] |
| `Fundamentos-de-PLN-Expresiones-Regulares...` | NLP | [[pln-expresiones-regulares]] |
| `VECTORIZACI-N-DE-DOCUMENTOS` | NLP | [[pln-vectorizacion-documentos]] |
| `IDENTIFICACI-N-DE-PALABRAS-FRASES...` | NLP | [[pln-documentos-similares]] |
| `IDENTIFICACI-N-DE-FRASES-CLAVE...` | NLP | [[pln-frases-clave-resumen]] |
| `sentiment-analysis-app` | NLP/ML | [[sentiment-analysis-app]] |
| `Sentimental-path-finder` | NLP+Búsqueda | [[sentimental-path-finder]] |
| `Algoritmos-de-B-squeda-BFS-y-DFS-` | Búsqueda | [[algoritmos-busqueda-bfs-dfs]] |

---

> [!tip] ¿Cómo usar este curso?
> 1. Lee los módulos **en orden** la primera vez.
> 2. Cuando implementes un proyecto, salta directo al apunte del área.
> 3. Los `[[links]]` llevan al repo de GitHub donde está el código real.

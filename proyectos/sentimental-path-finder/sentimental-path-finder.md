---
tags: [nlp, sentimientos, amazon-reviews, ml, deep-learning, jupyter, proyecto-github]
lenguajes: [python, jupyter-notebook]
github: "https://github.com/SaulEsca99/Sentimental-path-finder"
estado: completado
tipo: proyecto-academico
materia: "Tecnologías de Lenguaje Natural"
grupo: "5BV1"
profesor: "Ituriel Enrique Flores Estrada"
entrega: 2025-12-21
---

# Sentimental Path Finder — Análisis de Sentimientos (Práctica 5) 🎭

> **Práctica 5 de Tecnologías de Lenguaje Natural.** Sistema de análisis de sentimientos sobre el dataset *Amazon Fine Food Reviews* usando tres enfoques: Lexicons, Machine Learning y Deep Learning.

**Alumno:** Escamilla Lazcano Saúl | **Grupo:** 5BV1 | **Carrera:** Ingeniería en IA

---

## 🎯 Objetivo

Procesar, limpiar y clasificar texto de reseñas de Amazon para determinar si la opinión es **Positiva, Neutral o Negativa** — comparando la efectividad de tres enfoques distintos.

---

## 📊 Dataset

**Amazon Fine Food Reviews** (Kaggle) — reseñas de comida fina en Amazon.

> [!important] Desbalance de clases
> El dataset presenta un sesgo significativo hacia comentarios **positivos**. Esto afecta la evaluación: accuracy alta puede ser engañosa sin métricas balanceadas (F1, balanceo con `imblearn`).

---

## 🔬 Tres enfoques de análisis

### A. Basado en Diccionarios (Lexicons)

```python title:"Lexicons: VADER + Harvard IV-4"
from nltk.sentiment import SentimentIntensityAnalyzer  # VADER
import pysentiment2 as ps                              # Harvard IV-4

# Opinion Lexicon (NLTK)
sia = SentimentIntensityAnalyzer()
score = sia.polarity_scores(texto)['compound']

# Harvard IV-4
lm = ps.LM()
tokens = lm.tokenize(texto)
score = lm.get_score(tokens)  # {'Positive': X, 'Negative': Y}
```

**Ventajas**: sin entrenamiento, interpretable.
**Desventajas**: no considera contexto ni ironía.

---

### B. Machine Learning con TF-IDF

```python title:"ML: TF-IDF + Stacking" hl:9,18
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import StackingClassifier

# Vectorización
tfidf = TfidfVectorizer(max_features=10000, ngram_range=(1,2))
X = tfidf.fit_transform(textos_limpios)  # ← línea clave

# Modelos base
lr = LogisticRegression()
svm = SVC(probability=True)
dt = DecisionTreeClassifier()

# Ensamble: Stacking
stacking = StackingClassifier(
    estimators=[('lr', lr), ('svm', svm), ('dt', dt)],  # ← combina los 3
    final_estimator=LogisticRegression()
)
```

---

### C. Redes Neuronales (Deep Learning)

```python title:"Deep Learning: LSTM + Embeddings" hl:4,7
from tensorflow.keras.layers import Embedding, LSTM, Dense

# Modelo con Embedding aprendido
model = Sequential([
    Embedding(vocab_size, 128, input_length=max_len),
    LSTM(64, return_sequences=False),
    Dense(3, activation='softmax')   # 3 clases: Positivo, Negativo, Neutro
])

# Modelo con Embedding preconstruido (GloVe / Word2Vec)
embedding_matrix = cargar_glove('glove.6B.100d.txt', vocab)
model_pretrained = Sequential([
    Embedding(vocab_size, 100, weights=[embedding_matrix], trainable=False),
    ...
])
```

---

## 🏆 Resultados comparativos

| Ranking | Método | Categoría | Accuracy |
|:-------:|:-------|:----------|:--------:|
| 🥇 1 | **NN Embeddings Entrenados** | Deep Learning | **0.7310** |
| 🥈 2 | Regresión Logística | Machine Learning | 0.7152 |
| 🥉 3 | Árboles de Decisión | Machine Learning | 0.4991 |

```math
acc_deep_learning = 0.7310
acc_regresion_logistica = 0.7152
acc_arbol_decision = 0.4991

mejora_dl_vs_lr = (acc_deep_learning - acc_regresion_logistica) / acc_regresion_logistica * 100 %
mejora_dl_vs_dt = (acc_deep_learning - acc_arbol_decision) / acc_arbol_decision * 100 %
```

> [!tip] Conclusión clave
> El **Deep Learning con embeddings entrenados** supera a los métodos tradicionales. La Regresión Logística con TF-IDF es competitiva y más eficiente computacionalmente. Los Árboles de Decisión son notablemente inferiores en NLP.

---

## 🛠️ Stack completo

| Librería | Uso |
|:---------|:----|
| `pandas`, `numpy` | Procesamiento y limpieza del dataset |
| `nltk`, `textblob` | Tokenización, stopwords, VADER |
| `pysentiment2` | Lexicon Harvard IV-4 |
| `scikit-learn` | TF-IDF, modelos base, Stacking |
| `imblearn` | Balanceo de clases |
| `tensorflow`, `keras` | Modelos LSTM y Embeddings |
| `matplotlib`, `seaborn` | Visualizaciones y gráficas |

---

## 🔗 Relacionado

- [[tecnologias-de-lenguaje-natural]] — Sem. 5 (práctica de la materia)
- [[aprendizaje-de-maquina]] — Sem. 5 (TF-IDF + clasificadores)
- [[redes-neuronales-y-aprendizaje-profundo]] — Sem. 6 (LSTM, embeddings)
- [[pln-vectorizacion-documentos]] — vectorización TF-IDF
- [[sentiment-analysis-app]] — versión en producción de este análisis

## 📍 Repositorio
[github.com/SaulEsca99/Sentimental-path-finder](https://github.com/SaulEsca99/Sentimental-path-finder) · Jupyter Notebook · Python · NLP

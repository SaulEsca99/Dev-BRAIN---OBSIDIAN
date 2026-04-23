---
tags: [ia, ml, nlp, deep-learning, fundamentos, teoria]
area: inteligencia-artificial
modulo: "01 - Fundamentos"
created: 2026-04-22
repos: []
---

# 🤖 ¿Qué es la IA, el ML, el DL y el NLP?

> La inteligencia artificial es el campo que estudia cómo hacer que las máquinas piensen. Todo lo demás —ML, DL, NLP— son diferentes herramientas dentro de esa caja.

---

## 🗺️ El gran mapa

```
INTELIGENCIA ARTIFICIAL (IA)
│
│  El campo completo: reglas, lógica, búsqueda, aprendizaje
│
├── MACHINE LEARNING (ML)
│   │  Las máquinas aprenden de datos, sin programar reglas manualmente
│   │
│   ├── DEEP LEARNING (DL)
│   │   │  ML con redes neuronales de muchas capas
│   │   │
│   │   └── NLP (Procesamiento de Lenguaje Natural)
│   │       El texto como dato: entender, generar, traducir lenguaje humano
│   │
│   ├── Aprendizaje Supervisado
│   ├── Aprendizaje No Supervisado
│   └── Aprendizaje por Refuerzo
│
└── IA Simbólica (reglas, lógica, búsqueda)
    └── BFS, DFS, A*, Algoritmos Genéticos
```

> [!important] Clave conceptual
> **IA** es el campo general. **ML** es una forma de hacer IA. **DL** es una forma de hacer ML. **NLP** es una aplicación de DL/ML al lenguaje.

---

## 🧠 Inteligencia Artificial (IA)

**Definición formal**: Disciplina de la informática que busca crear sistemas capaces de realizar tareas que normalmente requerirían inteligencia humana.

**Categorías principales:**

| Tipo | Descripción | Ejemplo |
|------|-------------|---------|
| IA Débil (Narrow AI) | Experta en UNA sola tarea | AlphaGo, Siri, ChatGPT |
| IA General (AGI) | Igual que un humano en cualquier tarea | Hipotética (aún no existe) |
| IA Superinteligente | Supera a todos los humanos | Ciencia ficción por ahora |

**Enfoques históricos:**
- **Enfoque simbólico (1950-1990)** → reglas escritas a mano, sistemas expertos
- **Enfoque estadístico (1990-2010)** → modelos probabilísticos, SVM, árboles
- **Enfoque conexionista (2010+)** → redes neuronales, transformers, LLMs

---

## 📊 Machine Learning (ML)

**Definición**: Rama de la IA donde los sistemas **aprenden patrones a partir de datos** sin ser programados explícitamente para cada caso.

```
Programación tradicional:  datos + reglas  → respuestas
Machine Learning:          datos + respuestas → reglas (aprendidas)
```

### Tipos de ML

#### 1. Supervisado
- Tienes datos con **etiquetas** (la respuesta correcta)
- El modelo aprende a predecir la etiqueta para datos nuevos

```python
# Ejemplo: predecir si un correo es spam o no spam
# X = características del correo, y = [spam, no spam]
from sklearn.naive_bayes import MultinomialNB

modelo = MultinomialNB()
modelo.fit(X_train, y_train)       # entrenas
prediccion = modelo.predict(X_test) # predices
```

**Tareas supervisadas:**
- **Clasificación**: predecir una categoría (spam/no spam, positivo/negativo)
- **Regresión**: predecir un número continuo (precio de casa, temperatura)

#### 2. No Supervisado
- No tienes etiquetas. El modelo **descubre estructura** por sí solo.

```python
# Ejemplo: agrupar clientes por comportamiento
from sklearn.cluster import KMeans

modelo = KMeans(n_clusters=3)
grupos = modelo.fit_predict(X)  # descubre 3 grupos de clientes
```

**Tareas no supervisadas:**
- **Clustering**: agrupar datos similares (K-Means, DBSCAN)
- **Reducción de dimensión**: comprimir datos (PCA, t-SNE)

#### 3. Aprendizaje por Refuerzo (RL)
- Un **agente** toma acciones en un entorno, recibe **recompensas** y aprende a maximizarlas.
- Ejemplo: un agente que aprende a jugar ajedrez solo.

> [!tip] Analogía del RL
> Como entrenar a un perro: hace algo, si es correcto recibe una galleta (recompensa positiva), si es incorrecto no recibe nada (recompensa negativa). Con el tiempo aprende qué comportamientos maximizan las galletas.

---

## 🧬 Deep Learning (DL)

**Definición**: Subcampo del ML que usa **redes neuronales artificiales** con muchas capas (profundas) para aprender representaciones jerárquicas de los datos.

### Neurona artificial (Perceptrón)

```
Entradas (x₁, x₂, x₃)
     ↓    ↓    ↓
[w₁·x₁ + w₂·x₂ + w₃·x₃ + bias]  ← suma ponderada
     ↓
[función de activación]           ← ej: ReLU, sigmoid
     ↓
  Salida
```

**Matemáticamente:** $y = f\left(\sum_{i=1}^{n} w_i x_i + b\right)$

### Por qué "profundo"
- **Red superficial**: 1-2 capas ocultas → aprende patrones simples
- **Red profunda**: 10+ capas → aprende patrones muy complejos (caras, voces, texto)

**Arquitecturas principales:**
| Arquitectura | Abrev. | Uso principal |
|---|---|---|
| Red Neuronal Densa | MLP | Datos tabulares |
| Red Neuronal Convolucional | CNN | Imágenes, visión artificial |
| Red Neuronal Recurrente | RNN/LSTM | Secuencias, texto (obsoletando) |
| Transformer | — | Texto, audio, imágenes (estado del arte) |

---

## 📝 NLP — Procesamiento de Lenguaje Natural

**Definición**: Rama de la IA que permite a las computadoras **entender, interpretar y generar** lenguaje humano (texto o voz).

### ¿Por qué es difícil el lenguaje?
- **Ambigüedad**: "Vi al hombre con el telescopio" — ¿quién tiene el telescopio?
- **Contexto**: "banco" → ¿institución financiera o asiento?
- **Sarcasmo**: "Grandioso, otro lunes" — el sentimiento opuesto a las palabras
- **Idiomas**: cada idioma tiene reglas totalmente distintas

### Pipeline estándar de NLP

```
Texto crudo → Limpieza → Tokenización → Vectorización → Modelo → Resultado
   "Hola!"  →  "hola"  →  ["hola"]   →   [0.3, 0.7] →  MLP  →  positivo
```

### Tareas principales de NLP

| Tarea | Ejemplo | Algoritmo típico |
|-------|---------|-----------------|
| Clasificación de texto | Spam, sentimiento | Naive Bayes, BERT |
| Reconocimiento de entidades (NER) | "Apple" → empresa | CRF, BERT |
| Traducción automática | ES → EN | Transformers (seq2seq) |
| Resumen automático | Artículo → resumen | BART, T5 |
| Pregunta-respuesta (QA) | Pregunta + contexto → respuesta | BERT, GPT |
| Generación de texto | Completar frases | GPT, LLaMA |

---

## 🔗 Relacionado con tus repos

- [[pln-expresiones-regulares]] — preprocesamiento, el primer paso del pipeline NLP
- [[algoritmos-distancias-ml]] — ML con métricas de distancia (KNN)
- [[carga-datos-python-ml]] — cómo cargar y preparar los datos para ML
- [[sentiment-analysis-app]] — aplicación real de NLP: análisis de sentimientos
- [[sentimental-path-finder]] — NLP + búsqueda en grafos combinados

---

## 📌 Resumen rápido

- **IA** = campo grande que busca que máquinas "piensen"
- **ML** = IA que aprende de datos (sin reglas manuales)
- **DL** = ML con redes neuronales profundas
- **NLP** = ML/DL aplicado al lenguaje humano
- La relación es: IA ⊃ ML ⊃ DL ⊃ muchas apps de NLP
- Tus repos cubren: ML supervisado, NLP clásico y búsqueda simbólica

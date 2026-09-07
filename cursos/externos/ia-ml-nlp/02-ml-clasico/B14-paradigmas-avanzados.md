---
tags: [semi-supervisado, self-supervised, contrastive-learning, multi-task, domain-adaptation, meta-learning, few-shot, active-learning, federated-learning]
area: ml-clasico
tema: "Paradigmas Avanzados de Machine Learning"
subtemas: [semi-supervisado, self-supervised, contrastive, SimCLR, BYOL, multi-task, domain-adaptation, curriculum, meta-learning, MAML, few-shot, zero-shot, active-learning, federated]
related: [[fundamentos-ml], [modelos-supervisados], [modelos-no-supervisados], [metricas]]
created: 2026-05-27
---

# Paradigmas Avanzados de Machine Learning

> Los paradigmas clásicos (supervisado y no supervisado) asumen condiciones ideales: abundancia de etiquetas, distribución estable, un solo dominio, un solo objetivo. El mundo real rara vez cumple estas condiciones. Los paradigmas avanzados extienden el ML para escenarios más complejos: pocos datos etiquetados, múltiples dominios, múltiples tareas, datos privados o restricciones de comunicación.

---

## 1. Aprendizaje Semi-Supervisado

### El problema

Etiquetar datos es caro y lento — un radiólogo tarda minutos por imagen; un anotador legal necesita formación especializada. Pero recolectar datos sin etiquetar es barato. El aprendizaje semi-supervisado aprovecha **una pequeña cantidad de datos etiquetados y una gran cantidad de no etiquetados**.

### Suposiciones fundamentales

Para que el aprendizaje semi-supervisado funcione, debe cumplirse al menos una de estas suposiciones:

**Suposición de suavidad**: si dos puntos $x_i$ y $x_j$ están cerca en el espacio de features, sus etiquetas $y_i$ y $y_j$ deberían ser similares.

**Suposición del cluster**: los puntos que pertenecen al mismo cluster natural tienden a tener la misma etiqueta.

**Suposición del manifold**: los datos de alta dimensión viven en una variedad (manifold) de dimensión mucho menor. El aprendizaje se facilita si se opera en esa variedad.

### Métodos principales

**Self-training (pseudo-labeling)**: el modelo se entrena con los datos etiquetados, predice etiquetas para los no etiquetados, y añade los de mayor confianza al set de entrenamiento. Itera. Es simple y sorprendentemente efectivo, pero amplifica errores del modelo inicial.

**Label propagation**: difunde las etiquetas conocidas a través de un grafo de similitud entre puntos. Los puntos no etiquetados reciben la etiqueta de sus vecinos etiquetados, ponderada por similitud.

**Consistency regularization**: el modelo debe producir la misma predicción para versiones perturbadas del mismo dato (con ruido, augmentation). Fuerza representaciones robustas sin requerir etiquetas.

```python
from sklearn.semi_supervised import LabelPropagation, LabelSpreading
import numpy as np

# -1 indica datos no etiquetados
y_semisup = y_train.copy().astype(float)
mask_no_etiquetado = np.random.rand(len(y_train)) < 0.9   # 90% sin etiqueta
y_semisup[mask_no_etiquetado] = -1

# Label Propagation
lp = LabelPropagation(kernel='rbf', gamma=0.25, max_iter=1000)
lp.fit(X_train, y_semisup)
print(f"Accuracy (label prop): {lp.score(X_test, y_test):.4f}")

# Pseudo-labeling simple
from sklearn.ensemble import RandomForestClassifier
modelo = RandomForestClassifier(random_state=42)

# 1. Entrenar con etiquetados
mask_etiq = y_semisup != -1
modelo.fit(X_train[mask_etiq], y_train[mask_etiq])

# 2. Predecir no etiquetados con alta confianza
proba = modelo.predict_proba(X_train[~mask_etiq])
confianza = proba.max(axis=1)
umbral = 0.95
muy_seguros = confianza > umbral

X_aug = np.vstack([X_train[mask_etiq], X_train[~mask_etiq][muy_seguros]])
y_aug = np.concatenate([y_train[mask_etiq],
                         modelo.predict(X_train[~mask_etiq][muy_seguros])])

# 3. Reentrenar con etiquetados + pseudo-etiquetados
modelo.fit(X_aug, y_aug)
print(f"Accuracy (pseudo-label): {modelo.score(X_test, y_test):.4f}")
```

---

## 2. Aprendizaje Auto-Supervisado (Self-Supervised)

### Intuición

El aprendizaje auto-supervisado crea **tareas pretext** a partir de los datos no etiquetados — tareas cuya respuesta se puede derivar automáticamente de los datos. El modelo aprende representaciones útiles resolviéndolas.

Ejemplos de tareas pretext:
- **Texto**: predecir la siguiente palabra (GPT), predecir palabras enmascaradas (BERT), predecir si dos oraciones son consecutivas
- **Imágenes**: predecir la rotación aplicada (0°, 90°, 180°, 270°), predecir partes faltantes (MAE), ordenar patches aleatorios
- **Audio**: predecir el siguiente frame de audio, predecir si dos clips son del mismo video

La idea clave: la tarea pretext es una excusa. Lo que importa son las **representaciones latentes** que el modelo aprende para resolver esa tarea — representaciones que capturan la semántica de los datos y pueden transferirse a tareas downstream con pocas etiquetas.

Los LLMs (GPT, BERT) son el ejemplo más exitoso de self-supervised learning a escala masiva.

---

## 3. Aprendizaje Contrastivo

### Intuición

El aprendizaje contrastivo entrena el modelo para que representaciones de **instancias similares estén cerca** y representaciones de **instancias distintas estén lejos** en el espacio de embeddings.

Para cada imagen de entrenamiento:
- Se crean dos vistas augmentadas (crops, flips, colores diferentes) de la **misma imagen** — par positivo
- Todas las demás imágenes del batch son **pares negativos**

El modelo aprende a distinguir "mismo objeto con diferente apariencia" de "objetos diferentes".

### SimCLR

SimCLR es el método contrastivo de referencia. Usa la **NT-Xent loss** (Normalized Temperature-scaled Cross Entropy):

$$\mathcal{L} = -\log \frac{\exp(\text{sim}(\mathbf{z}_i, \mathbf{z}_j)/\tau)}{\sum_{k \neq i} \exp(\text{sim}(\mathbf{z}_i, \mathbf{z}_k)/\tau)}$$

donde $\mathbf{z}_i, \mathbf{z}_j$ son los embeddings del par positivo, y el denominador suma sobre todos los pares negativos del batch. $\tau$ (temperatura) controla la "dureza" de los negativos.

### BYOL y MoCo — Sin Negativos

SimCLR requiere batches muy grandes para tener suficientes negativos. BYOL (Bootstrap Your Own Latent) y MoCo son variantes que **no necesitan pares negativos explícitos**, usando arquitecturas de doble red o colas de memoria.

---

## 4. Multi-Task Learning

### Intuición

En multi-task learning, un modelo se entrena simultáneamente en **múltiples tareas relacionadas**, compartiendo representaciones entre ellas. Las señales de entrenamiento de cada tarea actúan como regularización implícita para las demás.

Un modelo de NLP podría aprender simultáneamente:
- Clasificación de sentimiento
- Reconocimiento de entidades nombradas  
- Detección de idioma

Las capas iniciales del modelo aprenden representaciones genéricas del lenguaje útiles para todas las tareas. Solo las capas finales (cabezas) son específicas de cada tarea.

**Cuándo funciona**: las tareas deben estar relacionadas y compartir estructura subyacente. Si las tareas son demasiado diferentes, pueden interferir negativamente.

---

## 5. Domain Adaptation

### El problema

Un modelo entrenado en un dominio (ej. reseñas de películas) suele degradarse al aplicarse en otro dominio diferente (ej. reseñas de productos) aunque la tarea sea la misma. La diferencia en distribución entre dominios se llama **domain shift**.

**Domain Adaptation**: adaptar el modelo del dominio fuente (con etiquetas) al dominio objetivo (sin etiquetas o con pocas).

Estrategias:
- **Fine-tuning**: continuar el entrenamiento en el dominio objetivo con pocas etiquetas
- **Feature alignment**: minimizar la diferencia entre las distribuciones de features de ambos dominios (usando distancias como MMD o adversarial training)
- **DANN (Domain-Adversarial Neural Networks)**: entrena el encoder para producir features que un clasificador de dominio no pueda distinguir — fuerza representaciones invariantes al dominio

---

## 6. Curriculum Learning

### Intuición

Inspirado en la pedagogía humana: los estudiantes aprenden mejor cuando los ejemplos se presentan de más fácil a más difícil. El **curriculum learning** ordena el entrenamiento de la misma manera.

Típicamente:
1. Empezar con ejemplos "fáciles" (alta confianza del modelo, baja pérdida)
2. Gradualmente introducir ejemplos más difíciles

**Self-paced learning**: el modelo mismo decide qué ejemplos son "fáciles" basándose en la pérdida. Al principio solo aprende de los de menor pérdida; conforme avanza, incluye más.

**Beneficios**: convergencia más rápida, mejor generalización en algunos dominios (visión, NLP), resistencia a etiquetas ruidosas (los ejemplos ruidosos suelen ser "difíciles").

---

## 7. Meta-Learning (Aprender a Aprender)

### Intuición

El meta-learning entrena el modelo para **aprender rápidamente nuevas tareas** a partir de muy pocos ejemplos. En lugar de aprender una función fija, aprende un "algoritmo de aprendizaje" — una forma de adaptarse eficientemente.

El ciclo de entrenamiento tiene dos niveles:
- **Nivel exterior (meta)**: aprende una inicialización o estrategia que funciona bien en muchas tareas
- **Nivel interior (task)**: fine-tuning rápido en cada tarea específica

### MAML — Model-Agnostic Meta-Learning

MAML aprende un conjunto de parámetros iniciales $\theta$ tal que con pocos pasos de gradiente se puede adaptar a cualquier nueva tarea. La idea: encontrar el punto en el espacio de parámetros desde donde todas las tareas son alcanzables con pocos pasos.

$$\theta^* = \arg\min_\theta \sum_{\mathcal{T}_i} \mathcal{L}_{\mathcal{T}_i}(f_{\theta - \alpha \nabla \mathcal{L}_{\mathcal{T}_i}(f_\theta)})$$

Se computa el gradiente de los gradientes — lo que hace MAML computacionalmente costoso.

### Prototypical Networks

Más simple que MAML. Para clasificar una nueva clase, calcula el **prototipo** (centroide) de los pocos ejemplos disponibles de esa clase en el espacio de embeddings. Clasifica un nuevo punto asignándolo al prototipo más cercano.

---

## 8. Few-Shot y Zero-Shot Learning

**Few-shot learning**: aprender a clasificar nuevas clases con solo 1-5 ejemplos por clase. Se evalúa en escenarios $N$-way $K$-shot: $N$ clases nuevas con $K$ ejemplos cada una.

**Zero-shot learning**: clasificar clases que **nunca se vieron durante el entrenamiento**. Requiere alguna forma de conocimiento semántico — descripciones textuales de las clases, atributos, o embeddings semánticos. Los LLMs permiten zero-shot en muchas tareas de NLP.

---

## 9. Active Learning

### Intuición

En lugar de etiquetar datos aleatoriamente, el active learning selecciona **qué datos etiquetar** para maximizar el aprendizaje con el menor número de etiquetas posible.

El modelo identifica los ejemplos donde tiene más **incertidumbre** o donde una etiqueta sería más informativa, y los presenta a un anotador humano.

Estrategias de selección:
- **Uncertainty sampling**: seleccionar el ejemplo donde la probabilidad predicha está más cerca de 0.5 (máxima incertidumbre)
- **Query by Committee**: varios modelos distintos "votan"; se elige el ejemplo donde más divergen
- **Expected Model Change**: seleccionar el ejemplo cuya etiqueta causaría el mayor cambio en el modelo

```python
import numpy as np
from sklearn.ensemble import RandomForestClassifier

def seleccionar_con_uncertainty_sampling(modelo, X_sin_etiquetar, n=10):
    """Selecciona los n puntos con mayor incertidumbre (prob más cerca de 0.5)."""
    probas = modelo.predict_proba(X_sin_etiquetar)
    # Para binario: incertidumbre = 1 - |p - 0.5|*2
    incertidumbre = 1 - np.abs(probas[:, 1] - 0.5) * 2
    return np.argsort(incertidumbre)[-n:]   # top-n más inciertos

# Ciclo de active learning
modelo = RandomForestClassifier(random_state=42)
modelo.fit(X_labeled, y_labeled)

for iteracion in range(10):   # 10 rondas de etiquetado
    # 1. Seleccionar los más inciertos
    idx = seleccionar_con_uncertainty_sampling(modelo, X_unlabeled, n=20)

    # 2. [Simular] obtener etiquetas del anotador humano
    nuevas_etiquetas = y_unlabeled[idx]

    # 3. Añadir al pool etiquetado y reentrenar
    X_labeled    = np.vstack([X_labeled, X_unlabeled[idx]])
    y_labeled    = np.concatenate([y_labeled, nuevas_etiquetas])
    X_unlabeled  = np.delete(X_unlabeled, idx, axis=0)
    y_unlabeled  = np.delete(y_unlabeled, idx)

    modelo.fit(X_labeled, y_labeled)
    acc = modelo.score(X_test, y_test)
    print(f"Iteración {iteracion+1}: {len(X_labeled)} etiquetas, Accuracy={acc:.4f}")
```

---

## 10. Aprendizaje Federado

### Intuición

En el aprendizaje federado, el modelo se entrena **sin centralizar los datos**. Cada cliente (hospital, teléfono móvil, banco) mantiene sus datos localmente — solo los **gradientes o actualizaciones del modelo** se comparten con un servidor central, nunca los datos crudos.

**Protocolo FedAvg** (el más común):
1. El servidor distribuye el modelo actual a todos los clientes
2. Cada cliente hace varias iteraciones de entrenamiento con sus datos locales
3. Los clientes envían sus actualizaciones de parámetros (no sus datos)
4. El servidor promedia las actualizaciones (ponderando por cantidad de datos)
5. Actualiza el modelo global y repite

**Desafíos**:
- **Non-IID**: los datos de cada cliente pueden tener distribuciones muy diferentes (hospital pediátrico vs. geriátrico)
- **Comunicación**: transmitir gradientes es costoso; se usan técnicas de compresión y cuantización
- **Privacidad**: aún con gradientes, se puede recuperar información de los datos mediante ataques de inversión. Se combina con **Differential Privacy** para garantías formales.

---

## Resumen

| Paradigma | Cuándo usarlo | Restricción principal |
|:----------|:-------------|:---------------------|
| Semi-supervisado | Pocas etiquetas, muchos datos sin etiquetar | Datos deben cumplir la suposición de clúster/suavidad |
| Self-supervised | Sin etiquetas, quieres representaciones preentrenadas | Requiere diseñar buenas tareas pretext |
| Contrastivo | Aprender embeddings sin etiquetas | Batches grandes o colas de memoria |
| Multi-task | Múltiples tareas relacionadas | Las tareas deben compartir estructura |
| Domain adaptation | Modelo falla en nuevo dominio | Acceso a datos del dominio objetivo |
| Curriculum | Entrenamiento estable en datos ruidosos | Requiere definir "dificultad" |
| Meta-learning | Aprender nuevas tareas con 1-5 ejemplos | Costoso de entrenar |
| Active learning | Presupuesto de etiquetado limitado | Requiere anotador disponible |
| Federado | Datos privados no centralizables | Non-IID, comunicación costosa |

---

## Ejercicios

**C1.** El pseudo-labeling puede "amplificar errores" del modelo inicial. Explica por qué ocurre esto y qué estrategia usarías para mitigarlo.

**C2.** ¿Por qué el aprendizaje contrastivo con SimCLR requiere batches muy grandes? ¿Qué hace BYOL diferente para no necesitar negativos explícitos?

**C3.** En aprendizaje federado, un cliente malicioso podría enviar gradientes manipulados. ¿Cómo podría el servidor detectar esto?

**P1.** Implementa un ciclo de active learning completo con el dataset `digits` de sklearn. Compara la curva de aprendizaje (accuracy vs. número de etiquetas) entre: muestreo aleatorio, uncertainty sampling y query by committee.

**P2.** Descarga un modelo BERT preentrenado con Hugging Face. Prueba su rendimiento en clasificación de sentimiento en zero-shot y en 5-shot (fine-tuning con 5 ejemplos por clase). ¿Cuánto mejora con 5 ejemplos?

---

## Ver también

- [[fundamentos-ml]] — bias-varianza y generalización, base de todos estos paradigmas
- [[modelos-supervisados]] — el punto de partida que estos paradigmas extienden
- [[metricas]] — cómo evaluar en escenarios few-shot y con distribuciones cambiantes
- [[B27-transformer]] — los Transformers son la arquitectura base del self-supervised learning moderno

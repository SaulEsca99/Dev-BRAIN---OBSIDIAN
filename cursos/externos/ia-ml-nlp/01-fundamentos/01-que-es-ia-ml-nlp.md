---
tags: [inteligencia-artificial, machine-learning, deep-learning, nlp, llm, historia-ia, paradigmas, fundamentos]
area: fundamentos
tema: "¿Qué es la Inteligencia Artificial?"
subtemas: [definicion-ia, historia-ia, machine-learning, aprendizaje-supervisado, aprendizaje-no-supervisado, reinforcement-learning, deep-learning, nlp, llm, diferencias]
related: [[algebra-lineal], [calculo-optimizacion], [probabilidad], [redes-neuronales], [transformer]]
created: 2026-05-03
---

# Inteligencia Artificial, Machine Learning, Deep Learning y NLP

> La inteligencia artificial no es un solo campo ni una sola tecnología. Es un conjunto de disciplinas, paradigmas y herramientas que buscan el mismo objetivo: dar a las máquinas la capacidad de realizar tareas que normalmente requieren inteligencia humana. Este documento establece qué es cada cosa, cómo se relacionan y por qué existen.

---

## La Jerarquía de Conceptos

Existe una confusión frecuente al usar los términos Inteligencia Artificial, Machine Learning, Deep Learning y NLP. No son sinónimos ni cosas completamente distintas — forman una jerarquía donde cada término es una especialización del anterior:

- **Inteligencia Artificial** es el campo más amplio: cualquier técnica que haga que una máquina se comporte de manera inteligente.
- **Machine Learning** es una *forma* de hacer IA: en lugar de programar reglas manualmente, la máquina aprende de los datos.
- **Deep Learning** es una *forma* de hacer Machine Learning: usa redes neuronales artificiales con muchas capas de profundidad.
- **NLP** (Procesamiento de Lenguaje Natural) es una *aplicación* del Deep Learning y el ML: se especializa en que las máquinas procesen lenguaje humano.
- **LLMs** (Large Language Models) son el estado del arte actual dentro del NLP: modelos enormes como GPT-4, Claude o Gemini.

---

## 1. Inteligencia Artificial

### ¿Qué es?

La **Inteligencia Artificial** (IA) es la rama de la informática dedicada a crear sistemas capaces de realizar tareas que, si las ejecutara un ser humano, consideraríamos que requieren inteligencia — como razonar, aprender, planificar, percibir el entorno o entender el lenguaje.

El término fue acuñado formalmente en 1956 por John McCarthy en la Conferencia de Dartmouth, aunque la idea existe desde antes: Alan Turing en 1950 propuso el famoso "Test de Turing" como criterio para evaluar si una máquina podía exhibir comportamiento inteligente indistinguible del humano.

### Las tres grandes categorías de IA

**IA Estrecha (Narrow AI)**: sistemas diseñados para realizar una tarea específica con gran competencia, pero que no pueden trasladar ese conocimiento a otra tarea. Todo lo que existe hoy es IA Estrecha. AlphaGo juega Go mejor que cualquier humano, pero no puede jugar ajedrez sin reentrenamiento. ChatGPT genera texto brillantemente, pero no puede conducir un automóvil.

**IA General (AGI — Artificial General Intelligence)**: una IA hipotética con capacidades cognitivas equivalentes a las humanas en *cualquier* dominio. Podría aprender cualquier tarea, razonar sobre problemas nuevos y transferir conocimiento entre dominios. No existe actualmente y es objeto de debate si es técnicamente alcanzable.

**Superinteligencia**: una IA que supera a los mejores humanos en todas las áreas cognitivas. Concepto especulativo y objeto de análisis filosófico y de seguridad en IA.

### La historia en cinco etapas

**Primera etapa (1950–1970): la IA simbólica y los orígenes**

Los primeros investigadores, influenciados por la lógica matemática y la lingüística, creyeron que la inteligencia podía capturarse en reglas explícitas. Construyeron *sistemas expertos*: programas con cientos de reglas del tipo "SI el paciente tiene fiebre mayor a 38°C Y tos persistente, ENTONCES considerar neumonía". Estos sistemas funcionaban bien en dominios acotados pero fallaban completamente fuera de ellos. El problema fundamental: el mundo real tiene millones de casos excepcionales que ningún conjunto de reglas puede cubrir.

**Segunda etapa (1970–1990): las crisis (AI Winters)**

Cuando los sistemas de IA simbólica no cumplieron las expectativas, el financiamiento se cortó drásticamente en dos ocasiones — períodos conocidos como "AI Winters" (inviernos de la IA). Los laboratorios cerraron, los investigadores migraron a otras áreas. La causa: haber prometido más de lo que la tecnología y el conocimiento del momento podían entregar.

**Tercera etapa (1990–2010): el enfoque estadístico**

La IA resurgió con un paradigma completamente distinto: en lugar de escribir reglas, dejar que los datos dicten el comportamiento. Aparecieron las **Máquinas de Vectores de Soporte** (SVM), los modelos probabilísticos Bayesianos, los árboles de decisión y los bosques aleatorios. Estos métodos son el "machine learning clásico" que sigue siendo muy útil hoy. El NLP de esta época usaba modelos estadísticos para traducción, análisis de sentimientos y reconocimiento de habla.

**Cuarta etapa (2010–2018): el renacimiento del Deep Learning**

En 2012, una red neuronal profunda llamada AlexNet aplastó a todos los competidores en ImageNet (un concurso de reconocimiento de imágenes) por un margen enorme. Esto desencadenó una revolución: el Deep Learning funcionaba, y funcionaba porque había suficientes datos y suficiente poder de cómputo (GPUs) para entrenarlo. En 2017, Google publicó el paper "Attention is All You Need" introduciendo la arquitectura Transformer, que transformó el NLP.

**Quinta etapa (2018–presente): la era de los modelos grandes**

BERT (2018), GPT-2 (2019), GPT-3 (2020), ChatGPT (2022), GPT-4 (2023). El patrón es consistente: modelos cada vez más grandes, entrenados en más datos, desarrollan capacidades emergentes — habilidades que no fueron programadas explícitamente pero aparecen como consecuencia de la escala. Hoy los LLMs pueden programar, escribir, razonar matemáticamente, analizar imágenes y mantener conversaciones convincentes.

---

## 2. Machine Learning

### ¿Qué es y por qué existe?

El **Machine Learning** (aprendizaje automático) es el campo de la IA que estudia cómo construir sistemas que aprenden y mejoran con la experiencia, sin ser programados explícitamente para cada situación.

La diferencia fundamental con la programación tradicional es:

En **programación tradicional**, un ingeniero analiza el problema y escribe instrucciones exactas. Para detectar spam, podría escribir: "si el correo contiene 'gana dinero fácil' y tiene más de 3 signos de exclamación, marca como spam". Esto funciona para los casos que el programador anticipó, pero falla con variaciones nuevas.

En **Machine Learning**, en cambio, se muestra al sistema miles de ejemplos de correos spam y correos legítimos, y el algoritmo descubre por sí solo qué patrones distinguen uno del otro. Si el lenguaje del spam evoluciona, se puede reentrenar con nuevos ejemplos sin reescribir reglas.

Esta capacidad de generalizar a partir de ejemplos — aprender patrones que aplican a casos nuevos — es la esencia del Machine Learning.

### Los tres paradigmas del aprendizaje

#### Aprendizaje Supervisado

El **aprendizaje supervisado** trabaja con datos *etiquetados*: para cada ejemplo de entrada $\mathbf{x}$, existe una etiqueta de salida correcta $y$ que sirve de "respuesta maestra". El modelo aprende la función $f: \mathbf{x} \mapsto y$ que mapea entradas a salidas.

El término "supervisado" alude a la analogía de un maestro que corrige al alumno: el algoritmo compara su predicción con la respuesta correcta y ajusta sus parámetros para errar menos.

Existen dos tipos de tareas supervisadas:

**Clasificación**: la salida $y$ es una categoría discreta. Los ejemplos más comunes son detección de spam (spam/no spam), diagnóstico médico (enfermedad A / B / C / sano), reconocimiento de imágenes (gato / perro / pájaro), análisis de sentimientos (positivo / negativo / neutral).

**Regresión**: la salida $y$ es un número continuo. Ejemplos: predecir el precio de una propiedad dado su tamaño y ubicación, estimar la temperatura mañana, proyectar las ventas del próximo trimestre, calcular la vida útil restante de una pieza mecánica.

La distinción entre clasificación y regresión no es sobre el algoritmo sino sobre la naturaleza de lo que se predice. Muchos algoritmos (redes neuronales, árboles de decisión) sirven para ambas tareas con pequeñas modificaciones.

#### Aprendizaje No Supervisado

El **aprendizaje no supervisado** trabaja con datos *sin etiquetar*. No hay respuesta correcta que guíe al algoritmo — su tarea es descubrir estructura, patrones o relaciones ocultas en los datos por sí solo.

Este paradigma es más cercano a cómo los humanos aprendemos muchas cosas: explorando el mundo sin que nadie nos diga explícitamente qué categorías existen. Un niño clasifica objetos en grupos antes de que alguien le diga los nombres de esos grupos.

Las tareas principales son:

**Clustering (agrupamiento)**: dividir los datos en grupos (clusters) donde los elementos de cada grupo son similares entre sí y distintos a los de otros grupos. Aplicaciones: segmentación de clientes para marketing personalizado, agrupación de documentos por tema, identificación de tipos de células en biología.

**Reducción de dimensionalidad**: comprimir los datos a un espacio de menor dimensión conservando la información esencial. Útil para visualizar datos de alta dimensión, eliminar ruido y reducir el costo computacional. Técnicas: PCA (Análisis de Componentes Principales), t-SNE, UMAP.

**Detección de anomalías**: identificar puntos que son inusualmente diferentes del comportamiento normal. Aplicaciones: detección de fraude en transacciones financieras, fallos en maquinaria industrial, intrusiones en redes de seguridad.

**Modelos generativos**: aprender la distribución de probabilidad de los datos para poder *generar* nuevos ejemplos similares. Aplicaciones: generación de imágenes realistas (DALL-E, Stable Diffusion), síntesis de voz, generación de texto.

#### Aprendizaje por Refuerzo

El **aprendizaje por refuerzo** (Reinforcement Learning, RL) modela el aprendizaje como un proceso de interacción de un **agente** con un **entorno**. El agente toma acciones, el entorno responde cambiando de estado y emitiendo una **recompensa** (positiva o negativa), y el objetivo del agente es aprender una política que maximice la recompensa acumulada a largo plazo.

A diferencia del aprendizaje supervisado, no hay un "maestro" que diga qué acción era la correcta — el agente descubre qué acciones son buenas por ensayo y error. Es la forma más cercana al aprendizaje animal por condicionamiento operante.

Los componentes formales son:
- **Estado** $s$: descripción del entorno en un momento dado
- **Acción** $a$: qué puede hacer el agente
- **Política** $\pi(a|s)$: la estrategia del agente — qué acción tomar en cada estado
- **Recompensa** $r$: señal de retroalimentación del entorno
- **Función de valor** $V(s)$: cuán bueno es estar en un estado dado

Aplicaciones destacadas: AlphaGo y AlphaZero (dominio en juegos de tablero), control de robots, optimización de data centers (Google redujo el consumo de energía de sus centros de datos usando RL), y RLHF (Reinforcement Learning from Human Feedback) usado para alinear LLMs con preferencias humanas.

---

## 3. Deep Learning

### ¿Qué distingue al Deep Learning del ML clásico?

La diferencia no está en el objetivo — ambos aprenden de datos — sino en *cómo* representan el problema:

El **ML clásico** requiere *ingeniería de características* (feature engineering): un experto humano analiza el problema y decide qué variables son relevantes. Para clasificar correos spam, alguien decide medir la longitud del correo, la frecuencia de ciertas palabras, el número de links, si tiene adjuntos ejecutables, etc. El algoritmo aprende a combinar estos features, pero los features los diseñó un humano.

El **Deep Learning** aprende las representaciones directamente desde los datos crudos. Una red neuronal profunda para clasificar imágenes de gatos no necesita que nadie le diga "busca orejas puntiagudas" o "busca bigotes". Las primeras capas de la red aprenden a detectar bordes y texturas, las capas intermedias aprenden a combinarlos en formas, y las capas profundas aprenden conceptos de alto nivel como "oreja de gato" o "hocico". Todo esto emerge del entrenamiento.

Esta capacidad de **aprendizaje de representaciones** es la razón por la que el Deep Learning revolucionó el campo: elimina la necesidad de expertise humano para el diseño de features, lo que lo hace aplicable a dominios donde ese expertise no existe o es costoso.

### La neurona artificial

La unidad básica del Deep Learning es la **neurona artificial**, inspirada vagamente en las neuronas biológicas del cerebro. Una neurona:

1. Recibe múltiples entradas $x_1, x_2, \ldots, x_n$
2. Asocia un **peso** $w_i$ a cada entrada, que representa su importancia
3. Suma las entradas ponderadas y agrega un **sesgo** (bias) $b$:
   $$z = \sum_{i=1}^{n} w_i x_i + b = \mathbf{w}^T\mathbf{x} + b$$
4. Aplica una **función de activación** $f$ al resultado:
   $$\text{salida} = f(z)$$

El peso $w_i$ positivo significa que esa entrada tiene influencia positiva sobre la salida; negativo, que la inhibe. El sesgo $b$ desplaza el umbral de activación. La función de activación introduce no-linealidad, que es lo que le da al sistema su capacidad de aprender patrones complejos — sin ella, apilar capas lineales solo produce otra función lineal.

### Funciones de activación comunes

**ReLU (Rectified Linear Unit)**: $f(z) = \max(0, z)$. Si la entrada es positiva, la pasa sin cambios. Si es negativa, la convierte en cero. Simple, eficiente y la más usada en capas ocultas de redes modernas.

**Sigmoid**: $f(z) = \frac{1}{1 + e^{-z}}$. Comprime cualquier valor real al rango $(0, 1)$. Interpreta la salida como una probabilidad. Usada en la capa final de clasificadores binarios.

**Softmax**: generaliza sigmoid para múltiples clases. Convierte un vector de puntuaciones en una distribución de probabilidad que suma 1. Usada en la capa final de clasificadores multiclase.

**Tanh**: $f(z) = \tanh(z)$. Comprime al rango $(-1, 1)$. Preferida en algunos contextos sobre sigmoid porque está centrada en cero.

### Redes neuronales profundas

Una **red neuronal** es un conjunto de neuronas organizadas en **capas**. La información fluye de izquierda a derecha (hacia adelante) durante la predicción, y los gradientes fluyen de derecha a izquierda durante el aprendizaje.

- **Capa de entrada**: recibe los datos crudos (píxeles de una imagen, tokens de texto, valores de un dataset)
- **Capas ocultas**: aprenden representaciones intermedias. Cada capa transforma la representación de la capa anterior
- **Capa de salida**: produce la predicción final (clase, número, distribución de probabilidad)

La palabra "profunda" en Deep Learning se refiere simplemente a tener múltiples capas ocultas. Las redes modernas pueden tener decenas o cientos de capas. La profundidad permite aprender jerarquías de abstracción: features simples → features compuestas → conceptos de alto nivel.

### Cómo aprende una red neuronal

El aprendizaje consiste en ajustar los pesos $\{w_i\}$ y sesgos $\{b\}$ para minimizar el **error** entre las predicciones del modelo y las respuestas reales.

El proceso es:

1. **Forward pass**: dar los datos de entrada a la red, calcular las predicciones
2. **Calcular la pérdida**: medir qué tan equivocadas son las predicciones con una función de pérdida (por ejemplo, el error cuadrático medio)
3. **Backward pass (backpropagation)**: propagar el error hacia atrás por la red usando el cálculo diferencial para saber cuánto contribuyó cada peso al error
4. **Actualizar los pesos**: mover los pesos ligeramente en la dirección que reduce el error, usando el algoritmo de **descenso por gradiente**

Este ciclo se repite miles o millones de veces sobre los datos de entrenamiento.

### Arquitecturas principales

Distintas estructuras de redes neuronales están especializadas para diferentes tipos de datos:

**MLP (Multilayer Perceptron)**: la red densa estándar. Todas las neuronas de una capa están conectadas con todas las de la siguiente. Adecuada para datos tabulares sin estructura espacial o temporal.

**CNN (Red Neuronal Convolucional)**: usa operaciones de convolución que explotan la estructura espacial de las imágenes. Las mismas características (bordes, texturas) pueden aparecer en cualquier parte de la imagen y ser detectadas con los mismos filtros. Dominante en visión por computadora.

**RNN (Red Neuronal Recurrente)**: diseñada para secuencias, mantiene una memoria de los inputs anteriores. Sus variantes LSTM y GRU resuelven el problema del desvanecimiento del gradiente en secuencias largas. Fue el estándar en NLP antes de los Transformers.

**Transformer**: la arquitectura dominante desde 2017. Usa mecanismos de **atención** para relacionar cualquier elemento de una secuencia con cualquier otro, sin importar la distancia. Paralelizable, escala bien con datos y cómputo, y está detrás de todos los LLMs modernos.

---

## 4. Procesamiento de Lenguaje Natural (NLP)

### ¿Qué es y por qué es difícil?

El **Procesamiento de Lenguaje Natural** (NLP, del inglés Natural Language Processing) es el área de la IA dedicada a que las computadoras comprendan, interpreten y generen lenguaje humano — ya sea texto escrito o habla.

El lenguaje humano es radicalmente distinto a los lenguajes de programación: es ambiguo, contextual, dinámico y dependiente de conocimiento implícito del mundo. Esto lo hace extraordinariamente difícil de procesar para las máquinas.

**Ambigüedad léxica**: la misma palabra tiene significados distintos según el contexto. "Banco" puede ser una institución financiera, un mueble para sentarse, o la orilla de un río. "Vino" puede ser la bebida o el pasado del verbo venir.

**Ambigüedad sintáctica**: la misma oración puede tener múltiples interpretaciones estructurales. "Vi al hombre con el telescopio" puede significar que yo usé el telescopio para verlo, o que él tenía el telescopio.

**Dependencia del contexto**: el significado de una palabra o frase depende de todo lo que la rodea. "Está bien" puede ser confirmación, sarcasmo, resignación o elogio dependiendo del contexto.

**Implicaturas y conocimiento del mundo**: cuando alguien dice "¿Puedes pasar la sal?", no espera una respuesta de sí/no — espera que la sal sea pasada. La comprensión requiere conocimiento del mundo que va más allá de las palabras.

**Evolución del lenguaje**: el vocabulario y el uso cambian constantemente. Términos como "tuit", "meme" o "googlear" no existían hace veinte años.

### El pipeline de procesamiento NLP

Un sistema NLP típico transforma el texto crudo a través de varias etapas:

**Tokenización**: dividir el texto en unidades mínimas (tokens). El token puede ser una palabra, un subpalabra o un caracter. Los modelos modernos como GPT usan tokenización por subpalabras (BPE — Byte Pair Encoding), que maneja palabras desconocidas descomponiéndolas en partes familiares.

**Representación numérica**: el texto tokenizado debe convertirse en números para que el modelo lo procese. Las técnicas modernas usan *embeddings* — vectores densos donde palabras semánticamente similares están cerca en el espacio vectorial. La revolución de los embeddings comenzó con Word2Vec (2013): "rey" − "hombre" + "mujer" ≈ "reina".

**Procesamiento con el modelo**: el modelo (BERT, GPT, etc.) procesa los tokens representados como vectores, generando nuevas representaciones enriquecidas con contexto.

**Decodificación de la salida**: según la tarea, se interpreta la salida del modelo — una clase (clasificación), una secuencia de tokens (generación de texto), un vector (embedding semántico).

### Tareas principales en NLP

**Clasificación de texto**: asignar una etiqueta a un texto. Incluye análisis de sentimientos, clasificación de tópicos, detección de spam, identificación de idioma.

**Reconocimiento de entidades nombradas (NER)**: identificar y clasificar entidades en el texto — personas, organizaciones, lugares, fechas, cantidades. "Apple abrió una tienda en Ciudad de México en 2023" → Apple (organización), Ciudad de México (lugar), 2023 (fecha).

**Traducción automática**: convertir texto de un idioma a otro preservando significado y naturalidad.

**Resumen automático**: condensar un documento largo en una versión corta que preserva la información esencial.

**Pregunta-respuesta (QA)**: dado un contexto y una pregunta, extraer o generar la respuesta.

**Generación de texto**: producir texto coherente y relevante dado un prompt (instrucción o contexto inicial).

---

## 5. Large Language Models (LLMs)

### ¿Qué son exactamente?

Los **Large Language Models** (Modelos de Lenguaje de Gran Escala) son redes neuronales basadas en la arquitectura Transformer, entrenadas con cantidades masivas de texto para predecir el siguiente token en una secuencia.

Esta definición sencilla esconde una profundidad enorme: un modelo entrenado para predecir bien el siguiente token en billones de oraciones debe, implícitamente, aprender gramática, hechos del mundo, razonamiento, estilos de escritura, lógica, etc. Todo ello emerge de la tarea de predicción.

Ejemplos actuales: GPT-4 y GPT-4o (OpenAI), Claude 3.5 (Anthropic), Gemini (Google DeepMind), LLaMA 3 (Meta), Mistral (Mistral AI), Qwen (Alibaba).

### ¿Por qué "Large"?

El adjetivo "grande" se refiere a la escala en tres dimensiones:

**Parámetros**: los pesos del modelo. GPT-3 tiene 175 mil millones de parámetros. Los modelos actuales pueden tener cientos de miles de millones o más de un billón.

**Datos de entrenamiento**: se entrenan con potencialmente todo el texto disponible en internet, libros digitalizados, código, artículos científicos. GPT-3 fue entrenado con ~500 GB de texto limpio.

**Cómputo**: el entrenamiento requiere miles de GPUs o TPUs durante semanas o meses, con un costo energético y económico inmenso.

La investigación de DeepMind y OpenAI descubrió **Scaling Laws** (leyes de escala): la performance de los modelos mejora de forma predecible y continua al aumentar el tamaño del modelo, el tamaño del dataset y el cómputo. Esto justificó la carrera hacia modelos cada vez más grandes.

### Capacidades emergentes

Una de las propiedades más sorprendentes de los LLMs grandes es la **emergencia**: habilidades que no estaban presentes en modelos más pequeños aparecen repentinamente al superar cierto umbral de escala. Ejemplos de capacidades emergentes incluyen la aritmética mental, el razonamiento de varios pasos, la generación de código funcional, y seguir instrucciones complejas.

Esto hace que los LLMs sean cualitativamente distintos de los modelos de lenguaje pequeños que los precedieron — es un cambio no solo cuantitativo sino de tipo.

### Fine-tuning y RLHF

Un LLM base (preentrenado) predice texto pero no sigue instrucciones. Para convertirlo en un asistente útil se necesitan dos etapas adicionales:

**Supervised Fine-tuning (SFT)**: el modelo base se entrena adicionalmente sobre ejemplos de conversaciones de alta calidad (instrucción → respuesta ideal). Esto le enseña el formato de conversación y a seguir instrucciones.

**RLHF (Reinforcement Learning from Human Feedback)**: evaluadores humanos comparan pares de respuestas del modelo y señalan cuál prefieren. Un modelo de recompensa aprende a predecir estas preferencias. Luego se usa este modelo de recompensa para refinar el LLM con RL — el LLM aprende a generar respuestas que los humanos prefieren. Esta es la técnica clave detrás de ChatGPT.

**DPO (Direct Preference Optimization)**: alternativa más simple al RLHF que logra resultados similares sin necesitar el modelo de recompensa por separado.

### Capacidades multimodales

Los LLMs más recientes no se limitan al texto. Los modelos **multimodales** procesan y generan texto, imágenes, audio, video y código en un solo sistema. GPT-4o, Gemini y Claude 3.5 son multimodales: pueden analizar imágenes, escuchar audio y describir lo que perciben. La arquitectura subyacente es similar — se codifican todos los tipos de entrada como secuencias de tokens que el Transformer procesa uniformemente.

---

## Las diferencias en una tabla

| Concepto | Definición clave | Problema que resuelve | Ejemplo |
|:---------|:----------------|:---------------------|:--------|
| **IA** | Cualquier técnica que hace comportarse a una máquina de forma inteligente | Automatizar tareas que requieren inteligencia | Sistemas de diagnóstico médico |
| **ML** | Aprender patrones de datos sin programar reglas explícitas | Problemas donde las reglas son demasiado complejas para escribir a mano | Detectar transacciones fraudulentas |
| **Deep Learning** | ML con redes neuronales profundas que aprenden sus propias representaciones | Datos no estructurados (imágenes, audio, texto) donde el feature engineering manual es imposible | Reconocer objetos en imágenes |
| **NLP** | ML/DL aplicado al lenguaje humano | Hacer que las máquinas procesen y generen lenguaje | Traductor automático |
| **LLM** | Transformer masivo entrenado en texto para predecir el siguiente token | Entender y generar lenguaje con calidad y coherencia humana | ChatGPT, Claude, Gemini |

---

## Resumen

La IA es el campo; el ML es el enfoque dominante dentro de la IA; el Deep Learning es el método dentro del ML que ha generado los avances más importantes en la última década; el NLP es la aplicación del Deep Learning al lenguaje; los LLMs son el estado del arte actual del NLP.

Entender esta jerarquía es fundamental porque los conceptos matemáticos y algorítmicos que sustentan cada nivel se acumulan: los LLMs se construyen sobre transformers, que son redes neuronales profundas, que son modelos de ML, que se fundamentan en álgebra lineal, cálculo y probabilidad.

---

## Ejercicios de Comprensión

**C1.** ¿Por qué la IA simbólica (basada en reglas) no escaló? Da un ejemplo concreto de por qué un sistema de diagnóstico médico basado en reglas fallaría ante casos que el programador no anticipó.

**C2.** Clasifica cada uno de los siguientes problemas como supervisado, no supervisado o por refuerzo. Justifica tu respuesta:
- Predecir si un correo es spam o no, con 10,000 correos etiquetados
- Agrupar noticias por tema sin saber de antemano cuántos temas hay
- Entrenar a un agente para que juegue Tetris solo

**C3.** ¿Qué ventaja tiene el Deep Learning sobre el ML clásico en el reconocimiento de imágenes? ¿Por qué fue difícil aplicar ML clásico a imágenes?

**C4.** Explica el proceso de RLHF con tus propias palabras. ¿Por qué no basta con el preentrenamiento de un LLM para tener un asistente útil?

**C5.** ¿Qué es una capacidad emergente en el contexto de los LLMs? ¿Por qué es relevante para el diseño de sistemas de IA?

---

## Ver también

- [[algebra-lineal]] — la matemática detrás de las representaciones vectoriales y las transformaciones en redes neuronales
- [[calculo-optimizacion]] — cómo aprenden los modelos mediante descenso por gradiente y backpropagation
- [[probabilidad]] — los modelos de ML predicen distribuciones de probabilidad, no valores deterministas
- [[redes-neuronales]] — arquitectura detallada de redes neuronales y backpropagation
- [[transformer]] — la arquitectura detrás de todos los LLMs modernos

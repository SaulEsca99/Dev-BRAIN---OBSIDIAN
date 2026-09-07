---
tags: [bert, gpt, t5, roberta, fine-tuning, lora, modelos-preentrenados, transfer-learning-nlp, llm]
area: nlp
tema: "Modelos Preentrenados: BERT, GPT y Fine-Tuning"
subtemas: [BERT, MLM, NSP, GPT, autoregresivo, T5, RoBERTa, fine-tuning-completo, fine-tuning-cabeza, LoRA, PEFT, prompt-engineering]
related: [[transformer], [[embeddings]], [[evaluacion-nlp]], [[optimizacion-dl]]]
created: 2026-05-27
---

# Modelos Preentrenados: BERT, GPT y Fine-Tuning

> El preentrenamiento a escala masiva es la revolución que transformó el NLP. En lugar de entrenar un modelo desde cero para cada tarea (costoso, requiere muchos datos etiquetados), se preentrena un Transformer sobre cientos de gigabytes de texto sin etiquetar, y luego se adapta a la tarea específica con un fine-tuning ligero. "Train once, use everywhere" — con modificaciones.

---

## 1. La Filosofía del Preentrenamiento

El preentrenamiento aprovecha la **transfer learning**: un modelo que ha aprendido la estructura del lenguaje (gramática, semántica, conocimiento del mundo) en un corpus masivo puede transferir ese conocimiento a tareas específicas con pocos datos etiquetados.

El preentrenamiento es autosuprvisado — las etiquetas se derivan del texto mismo:
- **Predecir la siguiente palabra** (GPT): el texto es su propia supervisión
- **Predecir palabras enmascaradas** (BERT): enmascarar tokens y predecir el original
- **Reconstruir texto corrupto** (T5): "denoising" de spans borrados

---

## 2. BERT — Bidirectional Encoder Representations from Transformers

### Arquitectura

BERT usa **solo el encoder** del Transformer. Es **bidireccional** — el encoder ve toda la secuencia simultáneamente, sin máscara causal. Esto permite que la representación de cada token incorpore contexto de izquierda y derecha.

BERT-Base: 12 capas, 12 cabezas, d_model=768, ~110M parámetros.
BERT-Large: 24 capas, 16 cabezas, d_model=1024, ~340M parámetros.

### Preentrenamiento — MLM + NSP

**Masked Language Modeling (MLM)**: enmascarar aleatoriamente el 15% de los tokens y predecir el token original. El 80% de los enmascarados se reemplaza con `[MASK]`, 10% con un token aleatorio, 10% se deja sin cambios. Esto obliga al modelo a aprender representaciones contextuales ricas.

**Next Sentence Prediction (NSP)**: dado un par de oraciones A y B, predecir si B sigue naturalmente a A en el texto. El token `[CLS]` al inicio aprende a resumir la relación entre las dos oraciones.

### Representación de Entrada

La entrada de BERT combina tres tipos de embeddings que se suman:
- **Token Embedding**: el embedding del token
- **Positional Embedding**: posición en la secuencia (aprendible, no sinusoidal)
- **Segment Embedding**: 0 para la oración A, 1 para la oración B

---

## 3. GPT — Generative Pre-trained Transformer

### Arquitectura

GPT usa **solo el decoder** del Transformer con máscara causal — cada token solo ve los tokens anteriores. Es **autoregresivo**: genera texto un token a la vez, usando los tokens previamente generados como contexto.

GPT-2: 1.5B parámetros. GPT-3: 175B. GPT-4: ~1.8T (estimado).

### Preentrenamiento — Language Modeling

GPT se preentrena prediciendo el siguiente token:

$$\mathcal{L} = -\sum_{t=1}^T \log P(w_t | w_1, \ldots, w_{t-1})$$

Es el objetivo más simple posible — el texto es su propia supervisión. A escala masiva, el modelo aprende gramática, razonamiento, código, matemáticas y conocimiento del mundo.

---

## 4. T5 — Text-to-Text Transfer Transformer

T5 reformula **todas las tareas NLP como text-to-text**: tanto la entrada como la salida siempre son texto. Un prefijo en la entrada indica la tarea:

- Clasificación: `"sentiment: This movie is great."` → `"positive"`
- Traducción: `"translate English to Spanish: The cat is on the table."` → `"El gato está sobre la mesa."`
- Resumen: `"summarize: [texto largo]"` → `"[resumen]"`
- QA: `"question: What is the capital of France? context: France is a country in Europe. Paris is its capital."` → `"Paris"`

T5 usa la arquitectura encoder-decoder completa y se preentrena con "span corruption" — en lugar de enmascarar tokens individuales, enmascara **spans** (secuencias de tokens) y los predice.

---

## 5. Fine-Tuning Completo

En el **fine-tuning completo**, se actualiza **todos** los parámetros del modelo preentrenado (más la nueva cabeza de clasificación) con datos etiquetados de la tarea específica.

```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from transformers import Trainer, TrainingArguments
from datasets import load_dataset

# Cargar modelo y tokenizador preentrenados
model_name = 'bert-base-multilingual-cased'   # BERT multilingüe
tokenizer  = AutoTokenizer.from_pretrained(model_name)
modelo     = AutoModelForSequenceClassification.from_pretrained(
    model_name, num_labels=2   # añade cabeza de clasificación
)

# Tokenizar el dataset
dataset = load_dataset('imdb')

def tokenizar(ejemplos):
    return tokenizer(
        ejemplos['text'],
        max_length=512,
        truncation=True,
        padding='max_length'
    )

dataset_tok = dataset.map(tokenizar, batched=True)
dataset_tok = dataset_tok.rename_column('label', 'labels')
dataset_tok.set_format('torch', columns=['input_ids', 'attention_mask', 'labels'])

# Configuración de entrenamiento
args = TrainingArguments(
    output_dir='./resultados',
    num_train_epochs=3,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=32,
    learning_rate=2e-5,           # LR pequeño — actualizar pesos preentrenados
    warmup_ratio=0.1,
    weight_decay=0.01,
    evaluation_strategy='epoch',
    save_strategy='epoch',
    load_best_model_at_end=True,
    fp16=True,
)

trainer = Trainer(
    model=modelo,
    args=args,
    train_dataset=dataset_tok['train'],
    eval_dataset=dataset_tok['test'],
)

trainer.train()
resultados = trainer.evaluate()
print(f"Accuracy: {resultados['eval_accuracy']:.4f}")
```

---

## 6. LoRA — Low-Rank Adaptation

El fine-tuning completo actualiza todos los parámetros del modelo — para GPT-3 (175B parámetros), esto requiere decenas de GPUs con cientos de GB de VRAM. **LoRA** (Low-Rank Adaptation) hace el fine-tuning eficiente congelando los pesos originales y añadiendo matrices de **rango bajo** adaptables.

Para una capa lineal $\mathbf{W} \in \mathbb{R}^{m \times n}$, LoRA añade:

$$\mathbf{W}' = \mathbf{W} + \Delta\mathbf{W} = \mathbf{W} + \mathbf{B}\mathbf{A}$$

donde $\mathbf{A} \in \mathbb{R}^{r \times n}$ y $\mathbf{B} \in \mathbb{R}^{m \times r}$ con $r \ll \min(m, n)$.

Solo se entrenan $\mathbf{A}$ y $\mathbf{B}$ — que con rango $r=16$ tienen solo $r \cdot (m+n)$ parámetros en lugar de $m \cdot n$. Para una capa de 4096×4096, LoRA con $r=16$ usa solo 131k parámetros en lugar de 16M — **~100× menos**.

```python
from peft import LoraConfig, get_peft_model, TaskType

# Configurar LoRA
lora_config = LoraConfig(
    task_type=TaskType.SEQ_CLS,
    r=16,                          # rango de la descomposición
    lora_alpha=32,                 # escala: α/r multiplica ΔW
    target_modules=["query", "value"],   # qué capas adaptar
    lora_dropout=0.1,
    bias="none"
)

modelo_lora = get_peft_model(modelo, lora_config)
modelo_lora.print_trainable_parameters()
# "trainable params: 300,000 || all params: 110,000,000 || trainable%: 0.27%"
```

---

## 7. Prompt Engineering — Zero-Shot y Few-Shot

Con modelos suficientemente grandes (GPT-3+), el fine-tuning puede no ser necesario. Solo diseñando bien el **prompt** (la instrucción), el modelo realiza la tarea.

**Zero-shot**: la tarea se describe en el prompt sin ejemplos:
```
"Clasifica el sentimiento de este texto como positivo o negativo: 
'Esta película es una obra maestra.' 
Sentimiento:"
```

**Few-shot**: incluir algunos ejemplos en el prompt:
```
"Clasifica el sentimiento:
Texto: 'Me encantó.' → Positivo
Texto: 'Terrible experiencia.' → Negativo
Texto: 'Esta película es una obra maestra.' → "
```

```python
from transformers import pipeline

# Pipeline zero-shot con modelo multilingüe
clasificador = pipeline('zero-shot-classification',
                         model='facebook/bart-large-mnli')

texto = "La inteligencia artificial está transformando la industria"
candidatos = ["tecnología", "política", "deportes", "economía"]

resultado = clasificador(texto, candidate_labels=candidatos)
for label, score in zip(resultado['labels'], resultado['scores']):
    print(f"  {label}: {score:.4f}")

# Generación con GPT-2 (few-shot implícito)
generador = pipeline('text-generation', model='gpt2')
prompt    = "The capital of France is"
salida    = generador(prompt, max_new_tokens=20, num_return_sequences=1)
print(salida[0]['generated_text'])
```

---

## Resumen

| Modelo | Arquitectura | Preentrenamiento | Uso principal |
|:-------|:------------|:----------------:|:--------------|
| BERT | Solo encoder | MLM + NSP | Clasificación, NER, QA extractivo |
| RoBERTa | Solo encoder | MLM (sin NSP) | Mejor BERT sin NSP |
| GPT-2/3/4 | Solo decoder | LM autoregresivo | Generación, chat |
| T5 | Encoder-Decoder | Span corruption | Cualquier tarea text-to-text |
| BART | Encoder-Decoder | Denoising | Resumen, traducción |
| mBERT | Solo encoder | MLM multilingüe | NLP multilingüe |

---

## Ejercicios

**C1.** BERT enmascara el 15% de los tokens con `[MASK]`, pero también usa algunos tokens aleatorios y algunos sin cambio. ¿Por qué no enmascarar siempre con `[MASK]`?

**C2.** LoRA añade matrices $\mathbf{BA}$ de rango bajo. ¿Por qué es razonable asumir que los ajustes necesarios para una nueva tarea tienen estructura de bajo rango?

**C3.** GPT genera texto autoregresivamente — un token a la vez. ¿Qué impide usar el Transformer completo para generación paralela (predecir todos los tokens a la vez)?

**P1.** Fine-tuning de `bert-base-multilingual-cased` sobre el dataset de análisis de sentimiento de Yelp en español. Compara: fine-tuning completo vs. LoRA (r=8, r=16, r=32). ¿Qué diferencia de accuracy hay con 100× menos parámetros?

**P2.** Implementa few-shot prompting con GPT-2 para clasificación de sentimiento: incluye 3 ejemplos en el prompt. Compara con fine-tuning completo sobre 100 ejemplos.

---

## Ver también

- [[transformer]] — la arquitectura base de todos estos modelos
- [[optimizacion-dl]] — los optimizadores y LR schedules específicos para fine-tuning
- [[evaluacion-nlp]] — BLEU, ROUGE, BERTScore para evaluar estos modelos
- [[speech-audio]] — Whisper y wav2vec usan Transformers para procesamiento de audio

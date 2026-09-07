---
tags: [evaluacion-nlp, bleu, rouge, bertscore, perplexity, human-eval, metricas-nlp]
area: nlp
tema: "Evaluación en NLP: BLEU, ROUGE y BERTScore"
subtemas: [perplexity, BLEU, ROUGE, BERTScore, human-evaluation, metricas-generacion, metricas-clasificacion-nlp]
related: [[modelos-preentrenados], [[metricas], [transformer]], [[speech-audio]]]
created: 2026-05-27
---

# Evaluación en NLP: BLEU, ROUGE y BERTScore

> Evaluar modelos de NLP es más difícil que evaluar clasificadores de imágenes. "El gato está sobre la alfombra" y "Un felino descansa en la alfombra" significan prácticamente lo mismo pero tienen cero palabras en común excepto artículos. Las métricas de NLP deben capturar la calidad semántica y fluencia del texto generado, no solo la coincidencia exacta de palabras.

---

## 1. Perplejidad (Perplexity)

La **perplejidad** es la métrica intrínseca de los modelos de lenguaje — mide qué tan "sorprendido" está el modelo ante el texto de evaluación. Un modelo de lenguaje con baja perplejidad asigna alta probabilidad al texto real (lo predice bien).

Formalmente, es la exponencial de la entropía cruzada promedio:

$$\text{PPL} = \exp\!\left(-\frac{1}{N}\sum_{t=1}^N \log P(w_t | w_1, \ldots, w_{t-1})\right)$$

donde $N$ es el número de tokens y $P(w_t | \text{contexto})$ es la probabilidad asignada por el modelo al token correcto.

**Interpretación**: una perplejidad de $k$ significa que el modelo está tan confundido como si eligiera uniformemente entre $k$ alternativas en cada paso. Un modelo perfecto tiene PPL=1; un modelo aleatorio sobre un vocabulario de $|V|$ tokens tiene PPL=$|V|$.

```python
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained('gpt2')
modelo    = AutoModelForCausalLM.from_pretrained('gpt2')

texto  = "The capital of France is Paris"
tokens = tokenizer(texto, return_tensors='pt')

with torch.no_grad():
    salida = modelo(**tokens, labels=tokens['input_ids'])
    # salida.loss = cross-entropy media sobre todos los tokens
    ppl = torch.exp(salida.loss)
    print(f"Perplejidad: {ppl.item():.2f}")
```

**Limitaciones**: la perplejidad mide si el modelo predice el texto de evaluación, no si genera texto coherente o útil. Un modelo puede tener baja perplejidad y generar texto factualmente incorrecto o incoherente.

---

## 2. BLEU — Bilingual Evaluation Understudy

**BLEU** es la métrica más usada en traducción automática. Mide la precisión de los n-gramas de la hipótesis (texto generado) que aparecen en la(s) referencia(s) (traducción humana correcta).

La intuición: si la traducción generada comparte muchos n-gramas con la traducción de referencia, probablemente es una buena traducción.

**BLEU-N** es la precisión de n-gramas hasta tamaño $N$:

$$\text{BLEU-N} = \text{BP} \cdot \exp\!\left(\sum_{n=1}^N w_n \log p_n\right)$$

donde:
- $p_n$: precisión de n-gramas (recortada para evitar repetición excesiva)
- $w_n = 1/N$: peso uniforme por orden de n-grama
- **BP** (Brevity Penalty): penaliza traducciones demasiado cortas

$$\text{BP} = \begin{cases} 1 & \text{si } c > r \\ e^{1 - r/c} & \text{si } c \leq r \end{cases}$$

donde $c$ es la longitud del texto generado y $r$ la longitud de referencia.

**BLEU-4** (hasta 4-gramas) es el estándar en traducción.

```python
from sacrebleu.metrics import BLEU, ROUGE
import nltk

# BLEU con sacrebleu (implementación estándar)
bleu = BLEU()

hipotesis  = ["The cat is on the mat"]
referencias = [["The cat is sitting on the mat", "A cat sat on the mat"]]

score = bleu.corpus_score(hipotesis, referencias)
print(f"BLEU: {score.score:.2f}")

# BLEU con NLTK (para mayor control)
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

ref  = [["the", "cat", "is", "on", "the", "mat"]]
hyp  = ["the", "cat", "sits", "on", "the", "mat"]
smooth = SmoothingFunction().method1   # evita BLEU=0 si ningún n-grama coincide

bleu_1 = sentence_bleu(ref, hyp, weights=(1,0,0,0), smoothing_function=smooth)
bleu_4 = sentence_bleu(ref, hyp, weights=(0.25,0.25,0.25,0.25),
                        smoothing_function=smooth)
print(f"BLEU-1: {bleu_1:.4f}")
print(f"BLEU-4: {bleu_4:.4f}")
```

**Limitaciones de BLEU**:
- Solo mide precisión — no recall (¿se incluyeron todos los elementos importantes de la referencia?)
- Ignora la semántica: "el coche" y "el automóvil" son sinónimos pero BLEU los trata como distintos
- Puede ser engañado por texto que coincide en n-gramas sin ser coherente
- Correlación con juicio humano variable según el idioma y la tarea

---

## 3. ROUGE — Recall-Oriented Understudy for Gisting Evaluation

**ROUGE** es la métrica estándar para resumen automático. A diferencia de BLEU (orientado a precisión), ROUGE mide el **recall** — qué porcentaje del contenido de la referencia aparece en la hipótesis.

**ROUGE-N**: recall de n-gramas:

$$\text{ROUGE-N} = \frac{\sum_{\text{ref}} \sum_{n\text{-grama} \in \text{ref}} \text{Count}_{\text{match}}(n\text{-grama})}{\sum_{\text{ref}} \sum_{n\text{-grama} \in \text{ref}} \text{Count}(n\text{-grama})}$$

**ROUGE-L**: basado en la **subsecuencia común más larga** (LCS — Longest Common Subsequence). Captura orden relativo sin requerir coincidencias exactas contiguas. Más flexible que ROUGE-N.

**ROUGE-1** (unigramas) y **ROUGE-2** (bigramas) son los más usados. ROUGE-L es robusto para texto de diferente longitud.

```python
from rouge_score import rouge_scorer

scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'],
                                   use_stemmer=True)

hipotesis = "El presidente firmó la ley de reforma tributaria ayer"
referencia = "Ayer el presidente aprobó la reforma fiscal"

scores = scorer.score(referencia, hipotesis)
for metrica, resultado in scores.items():
    print(f"{metrica}: P={resultado.precision:.4f} R={resultado.recall:.4f} "
          f"F1={resultado.fmeasure:.4f}")
```

---

## 4. BERTScore

**BERTScore** supera las limitaciones de BLEU y ROUGE incorporando semántica mediante embeddings de BERT. En lugar de contar n-gramas exactos, compara los embeddings contextuales de los tokens:

Para cada token de la hipótesis, encuentra el token de la referencia con mayor similitud coseno, y viceversa:

$$R_{\text{BERT}} = \frac{1}{|r|}\sum_{r_j \in r} \max_{h_i \in h} \cos(\mathbf{e}_{r_j}, \mathbf{e}_{h_i})$$

$$P_{\text{BERT}} = \frac{1}{|h|}\sum_{h_i \in h} \max_{r_j \in r} \cos(\mathbf{e}_{h_i}, \mathbf{e}_{r_j})$$

$$F_{\text{BERT}} = 2 \cdot \frac{P_{\text{BERT}} \cdot R_{\text{BERT}}}{P_{\text{BERT}} + R_{\text{BERT}}}$$

**Ventajas**: captura sinónimos y paráfrasis que BLEU ignora. Correlaciona mejor con el juicio humano que BLEU/ROUGE, especialmente en generación libre.

```python
from bert_score import score as bert_score_fn

hipotesis  = ["El gato descansa sobre la alfombra"]
referencias = ["El felino está tumbado en la alfombra"]

P, R, F1 = bert_score_fn(
    hipotesis, referencias,
    lang='es',
    model_type='bert-base-multilingual-cased',
    verbose=False
)

print(f"BERTScore — P: {P.mean():.4f} | R: {R.mean():.4f} | F1: {F1.mean():.4f}")
```

---

## 5. Evaluación Humana

Para modelos de diálogo, generación creativa y sistemas conversacionales, las métricas automáticas son insuficientes. La **evaluación humana** sigue siendo el estándar de oro.

Dimensiones comunes de evaluación humana:

| Dimensión | Pregunta | Escala |
|:---------|:---------|:------:|
| **Fluencia** | ¿Es el texto gramaticalmente correcto y natural? | 1-5 |
| **Adecuación** | ¿Preserva el significado de la fuente? | 1-5 |
| **Coherencia** | ¿Es el texto internamente consistente? | 1-5 |
| **Relevancia** | ¿Responde a la pregunta/tarea? | 1-5 |
| **Factualidad** | ¿Contiene información correcta y verificable? | Sí/No/Parcial |

**Pairwise evaluation** (preferida en práctica): en lugar de puntuar absoluto, los evaluadores comparan dos respuestas y deciden cuál prefieren. Más fácil y consistente que escalas absolutas.

---

## 6. Métricas Específicas por Tarea

| Tarea | Métricas principales |
|:------|:--------------------|
| Traducción automática | BLEU-4, chrF, TER, COMET |
| Resumen automático | ROUGE-1/2/L, BERTScore |
| QA extractivo | Exact Match (EM), F1 a nivel de token |
| QA generativo | BLEU, BERTScore, human eval |
| Clasificación de texto | Accuracy, F1-macro, MCC |
| NER | F1 entidad-nivel (exact match de spans) |
| Diálogo | BLEU, Distinct-N (diversidad), human eval |
| Modelos de lenguaje | Perplexity, bits-per-byte |

**COMET**: métrica neuronal para traducción entrenada con juicios humanos. Correlaciona mejor con evaluación humana que BLEU.

**chrF**: basado en n-gramas de caracteres. Más robusto que BLEU para idiomas morfológicamente ricos y para textos cortos.

```python
# Exact Match y F1 a nivel de token para QA
def exact_match(prediccion, referencia):
    return int(prediccion.strip().lower() == referencia.strip().lower())

def f1_token(prediccion, referencia):
    pred_tokens = prediccion.strip().lower().split()
    ref_tokens  = referencia.strip().lower().split()
    common      = set(pred_tokens) & set(ref_tokens)
    if not common:
        return 0.0
    p  = len(common) / len(pred_tokens)
    r  = len(common) / len(ref_tokens)
    return 2 * p * r / (p + r)

# Evaluación sobre el dataset
resultados_em = [exact_match(p, r) for p, r in zip(predicciones, referencias)]
resultados_f1 = [f1_token(p, r)    for p, r in zip(predicciones, referencias)]
print(f"Exact Match: {sum(resultados_em)/len(resultados_em)*100:.2f}%")
print(f"F1 token:    {sum(resultados_f1)/len(resultados_f1)*100:.2f}%")
```

---

## Resumen

| Métrica | Tarea | Semántica | Costo |
|:--------|:------|:---------:|:-----:|
| Perplexity | Language modeling | ❌ | ⚡ Bajo |
| BLEU | Traducción | ❌ | ⚡ Bajo |
| ROUGE | Resumen | ❌ | ⚡ Bajo |
| BERTScore | Generación general | ✅ | ⚡ Medio |
| COMET | Traducción | ✅ | ⚡ Medio |
| Human eval | Cualquiera | ✅ | 💰 Alto |

---

## Ejercicios

**C1.** BLEU mide precisión de n-gramas pero no recall. ¿Puedes construir un ejemplo donde un texto con BLEU=1.0 sea una mala traducción?

**C2.** ¿Por qué BERTScore correlaciona mejor con el juicio humano que BLEU en generación de texto libre, pero BLEU sigue siendo el estándar en benchmarks de traducción?

**C3.** La perplejidad mide cuánto predice el modelo el texto de evaluación. ¿Por qué la perplejidad en el conjunto de entrenamiento siempre es menor que en el de evaluación?

**P1.** Evalúa 3 traducciones del español al inglés (una buena, una mediocre, una pésima) con BLEU, ROUGE-L y BERTScore. ¿Las tres métricas coinciden en el ranking?

**P2.** Genera resúmenes con un modelo T5 sobre el dataset CNN/DailyMail. Evalúa con ROUGE-1, ROUGE-2 y ROUGE-L. Compara con el baseline "extraer las primeras 3 oraciones".

---

## Ver también

- [[modelos-preentrenados]] — los modelos cuya salida evalúan estas métricas
- [[metricas]] — métricas de clasificación y regresión para tareas NLP supervisadas
- [[speech-audio]] — métricas específicas para ASR (WER, CER)

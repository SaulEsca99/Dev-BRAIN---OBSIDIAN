---
tags: [transformer, self-attention, multi-head-attention, positional-encoding, encoder-decoder, arquitectura-transformer]
area: nlp
tema: "El Transformer: Atención y Arquitectura"
subtemas: [self-attention, scaled-dot-product, multi-head-attention, positional-encoding, feed-forward, encoder, decoder, masked-attention, cross-attention]
related: [[embeddings], [[modelos-preentrenados]], [[rnn-lstm]], [[B04-teoria-informacion]]]
created: 2026-05-27
---

# El Transformer: Atención y Arquitectura

> "Attention is all you need" — Vaswani et al., 2017. El Transformer eliminó las recurrencias y las convoluciones, reemplazándolas con un mecanismo de atención que procesa toda la secuencia en paralelo y puede relacionar cualquier par de posiciones directamente. Es la arquitectura que fundamenta GPT, BERT, T5, y prácticamente todos los modelos de IA generativa modernos.

---

## 1. El Problema de las RNNs

Las RNNs procesan secuencias de forma **secuencial** — el estado oculto del paso $t$ depende del paso $t-1$. Esto tiene dos consecuencias graves:

1. **No paralelizable**: el entrenamiento es lento porque cada paso depende del anterior
2. **Memoria limitada**: la información de pasos lejanos debe comprimirse en el estado oculto, que inevitablemente "olvida"

Los Transformers resuelven ambos problemas: procesan **toda la secuencia en paralelo** y pueden relacionar **cualquier par de posiciones directamente**, sin importar la distancia.

---

## 2. Self-Attention — Scaled Dot-Product

El **self-attention** permite que cada posición de la secuencia "atienda" a todas las demás posiciones y determine cuánta información tomar de cada una.

Cada token genera tres vectores a partir de su embedding mediante proyecciones lineales aprendibles:
- **Query** $\mathbf{Q}$: "¿qué información busco?"
- **Key** $\mathbf{K}$: "¿qué información ofrezco para ser encontrado?"
- **Value** $\mathbf{V}$: "¿qué información transmito si me encuentran?"

El score de atención entre la posición $i$ y la posición $j$ es el producto punto entre el query de $i$ y la key de $j$, normalizado por $\sqrt{d_k}$ para estabilizar los gradientes con dimensiones altas:

$$\text{Attention}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \text{softmax}\!\left(\frac{\mathbf{Q}\mathbf{K}^T}{\sqrt{d_k}}\right)\mathbf{V}$$

La matriz $\mathbf{Q}\mathbf{K}^T \in \mathbb{R}^{n \times n}$ tiene un score para cada par de posiciones — la atención entre los $n^2$ pares. Después del softmax, cada fila suma 1 y representa la distribución de atención de esa posición sobre todas las demás.

**Ejemplo numérico**: para la frase "El banco orilla del río", el token "banco" debería atender fuertemente a "río" y "orilla" para desambiguarse como "ribera" y no como institución financiera.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

def scaled_dot_product_attention(Q, K, V, mask=None):
    """
    Q, K, V: (batch, heads, seq_len, d_k)
    mask: (batch, 1, seq_len, seq_len) — opcional, para causal o padding
    """
    d_k    = Q.shape[-1]
    scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)

    if mask is not None:
        scores = scores.masked_fill(mask == 0, -1e9)   # -inf antes del softmax

    pesos  = F.softmax(scores, dim=-1)   # suma 1 por fila
    salida = torch.matmul(pesos, V)      # suma ponderada de values
    return salida, pesos
```

---

## 3. Multi-Head Attention

En lugar de un solo mecanismo de atención, el **Multi-Head Attention** ejecuta $h$ cabezas de atención en paralelo, cada una aprendiendo a relacionar las posiciones desde un "subespacio" diferente:

$$\text{MultiHead}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \text{Concat}(\text{head}_1, \ldots, \text{head}_h)\mathbf{W}^O$$

$$\text{head}_i = \text{Attention}(\mathbf{Q}\mathbf{W}_i^Q, \mathbf{K}\mathbf{W}_i^K, \mathbf{V}\mathbf{W}_i^V)$$

Cada cabeza usa proyecciones diferentes $\mathbf{W}_i^Q, \mathbf{W}_i^K, \mathbf{W}_i^V$ de dimensión $d_k = d_{\text{model}} / h$.

**¿Por qué múltiples cabezas?** Porque una sola cabeza de atención tiene que comprometer entre diferentes tipos de relaciones. Con múltiples cabezas, diferentes cabezas pueden especializarse en diferentes patrones: una puede capturar dependencias sintácticas (sujeto-verbo), otra referencias anafóricas (pronombre-entidad), otra relaciones semánticas (sinónimos).

```python
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_k    = d_model // n_heads
        self.n_heads = n_heads

        self.W_Q = nn.Linear(d_model, d_model)
        self.W_K = nn.Linear(d_model, d_model)
        self.W_V = nn.Linear(d_model, d_model)
        self.W_O = nn.Linear(d_model, d_model)

    def split_heads(self, x):
        # (batch, seq, d_model) → (batch, heads, seq, d_k)
        batch, seq, _ = x.shape
        x = x.view(batch, seq, self.n_heads, self.d_k)
        return x.transpose(1, 2)

    def forward(self, Q, K, V, mask=None):
        batch = Q.shape[0]
        Q = self.split_heads(self.W_Q(Q))
        K = self.split_heads(self.W_K(K))
        V = self.split_heads(self.W_V(V))

        attn_out, _ = scaled_dot_product_attention(Q, K, V, mask)

        # Concatenar cabezas y proyectar
        attn_out = attn_out.transpose(1, 2).contiguous()
        attn_out = attn_out.view(batch, -1, self.n_heads * self.d_k)
        return self.W_O(attn_out)
```

---

## 4. Positional Encoding

A diferencia de las RNNs, el Transformer procesa todos los tokens en paralelo — no tiene noción de orden. El **positional encoding** inyecta información sobre la posición de cada token.

El encoding original de Vaswani et al. usa funciones seno y coseno de diferentes frecuencias:

$$\text{PE}(pos, 2i) = \sin\!\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right)$$
$$\text{PE}(pos, 2i+1) = \cos\!\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right)$$

Propiedades clave:
- Cada posición tiene una firma única
- Posiciones similares tienen encodings similares (el modelo puede generalizar)
- Se puede extender a secuencias más largas que las vistas en entrenamiento (aunque en la práctica los modelos modernos usan encodings aprendibles o RoPE)

```python
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() *
                        (-math.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(pos * div)   # dimensiones pares
        pe[:, 1::2] = torch.cos(pos * div)   # dimensiones impares
        pe = pe.unsqueeze(0)                   # (1, max_len, d_model)
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x: (batch, seq_len, d_model)
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)
```

---

## 5. Bloque Transformer — Encoder

Un bloque encoder consiste en:
1. **Multi-Head Self-Attention**: cada token atiende a todos los tokens de la secuencia
2. **Add & Norm**: conexión residual + Layer Normalization
3. **Feed-Forward Network** (FFN): dos capas lineales con activación (GELU/ReLU) — aplica la misma función a cada posición independientemente
4. **Add & Norm**: segunda conexión residual

$$\mathbf{x}' = \text{LayerNorm}(\mathbf{x} + \text{MultiHeadAttn}(\mathbf{x}))$$
$$\mathbf{x}'' = \text{LayerNorm}(\mathbf{x}' + \text{FFN}(\mathbf{x}'))$$

```python
class TransformerEncoderBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.attn  = MultiHeadAttention(d_model, n_heads)
        self.ff    = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model)
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.drop  = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        # Pre-LN (variante moderna más estable)
        x = x + self.drop(self.attn(self.norm1(x), self.norm1(x), self.norm1(x), mask))
        x = x + self.drop(self.ff(self.norm2(x)))
        return x
```

---

## 6. El Decoder — Atención Causal y Cross-Attention

El **decoder** del Transformer original (usado en traducción, seq2seq) tiene tres sub-capas:

1. **Masked Self-Attention**: los tokens solo pueden atender a tokens anteriores (no al futuro) — necesario para generación autoregresiva
2. **Cross-Attention**: los tokens del decoder atienden a los tokens del encoder (la oración fuente)
3. **Feed-Forward**

La **máscara causal** (triangular inferior) es la que hace que la atención sea autoregresiva:

```python
def mascara_causal(seq_len):
    """Máscara triangular inferior — token i solo ve posiciones ≤ i"""
    return torch.tril(torch.ones(seq_len, seq_len)).unsqueeze(0).unsqueeze(0)

# BERT usa solo encoder (bidireccional — ve toda la secuencia)
# GPT usa solo decoder con máscara causal (autoregresivo — solo el pasado)
# T5 usa encoder-decoder completo
```

---

## 7. Complejidad Cuadrática

El self-attention tiene complejidad $O(n^2 \cdot d)$ — para cada par de posiciones. Con secuencias de 1000 tokens, la matriz de atención tiene $10^6$ elementos. Para contextos de 100k tokens (GPT-4), esto es prohibitivo.

Variantes de atención eficiente:
- **Sparse Attention**: atiende solo a un subconjunto de posiciones (local + algunos globales)
- **Linear Attention**: aproxima el softmax con funciones de kernel lineales → $O(n \cdot d)$
- **Flash Attention**: reorganiza el cómputo para maximizar el uso de SRAM de la GPU — mismo resultado pero 2-4× más rápido

---

## Resumen — Arquitecturas Transformer

| Arquitectura | Componentes | Preentrenamiento | Úsala para |
|:-------------|:-----------|:----------------:|:-----------|
| **Solo Encoder** (BERT) | Encoder × N | MLM + NSP | Clasificación, NER, QA extractivo |
| **Solo Decoder** (GPT) | Decoder × N (causal) | LM (predecir siguiente token) | Generación de texto |
| **Encoder-Decoder** (T5, BART) | Encoder + Decoder | Span corruption / denoising | Traducción, resumen, QA generativo |

---

## Ejercicios

**C1.** ¿Por qué se divide por $\sqrt{d_k}$ en la atención? ¿Qué pasa con los gradientes si no se hace?

**C2.** El Multi-Head Attention usa $h$ cabezas de dimensión $d_k = d_{\text{model}}/h$. El número de parámetros es el mismo que con una sola cabeza. ¿Cuál es entonces la ventaja de múltiples cabezas?

**C3.** La máscara causal impide que el decoder vea tokens futuros. ¿Por qué es necesario esto durante el entrenamiento aunque en inferencia genere un token a la vez?

**P1.** Implementa un Transformer encoder completo (6 capas, d_model=512, 8 cabezas, d_ff=2048) desde cero en PyTorch. Entrénalo en clasificación de sentimiento de IMDB.

**P2.** Visualiza los pesos de atención de cada cabeza para una oración en español usando BERT. ¿Qué patrones lingüísticos captura cada cabeza?

---

## Ver también

- [[embeddings]] — los tokens pasan por una capa de embedding antes de entrar al Transformer
- [[rnn-lstm]] — la arquitectura que los Transformers reemplazaron en NLP
- [[modelos-preentrenados]] — BERT y GPT son Transformers entrenados a escala masiva
- [[B02-calculo-optimizacion]] — el gradiente fluye a través de la atención como cualquier otra operación diferenciable

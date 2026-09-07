---
tags: [llms, large-language-models, scaling-laws, emergent-abilities, fundamentos, IPN]
area: llms
tema: "Fundamentos de los Grandes Modelos de Lenguaje"
subtemas: [historia-llms, scaling-laws, emergent-abilities, tokenizacion, arquitectura-gpt, benchmark]
related: [[B27-transformer], [B28-modelos-preentrenados], [B32-rlhf-alignment]]
created: 2026-09-06
---

# Fundamentos de los Grandes Modelos de Lenguaje (LLMs)

> Un LLM es un Transformer con miles de millones de parámetros, entrenado sobre prácticamente todo el texto de internet. La sorpresa no fue que funcionaran — era predecible. La sorpresa fue que a cierta escala, emergieron capacidades que nadie entrenó explícitamente: razonamiento matemático, traducción entre idiomas nunca vistos juntos, escritura de código funcional. Esta nota explica cómo llegamos aquí y por qué funciona.

---

## 5.1 Historia y Escala

### La línea del tiempo hacia los LLMs

| Año | Modelo | Parámetros | Hito |
|:----|:-------|:----------:|:-----|
| 2018 | BERT (Google) | 340M | Preentrenamiento bidireccional masivo |
| 2019 | GPT-2 (OpenAI) | 1.5B | "Demasiado peligroso para publicar" — generación coherente de texto largo |
| 2020 | GPT-3 (OpenAI) | 175B | Few-shot learning sin fine-tuning — cambio de paradigma |
| 2022 | PaLM (Google) | 540B | Chain-of-Thought prompting emergente |
| 2022 | ChatGPT | ~175B | RLHF — conversación natural masiva |
| 2023 | GPT-4 (OpenAI) | ~1T (est.) | Multimodal, exámenes profesionales |
| 2023 | LLaMA (Meta) | 7B–70B | LLMs open-source de alta calidad |
| 2024 | Gemini, Claude 3 | Desconocido | Razonamiento multimodal avanzado |

### Scaling Laws — La ley que lo predijo todo

Kaplan et al. (2020) demostraron que el rendimiento de un LLM sigue leyes de potencia predecibles en función de tres variables:

$$\mathcal{L}(N, D, C) \propto N^{-\alpha} + D^{-\beta} + C^{-\gamma}$$

donde $N$ = parámetros, $D$ = datos de entrenamiento (tokens), $C$ = cómputo (FLOPs).

**Implicación práctica (Chinchilla, Hoffmann et al. 2022)**: para un presupuesto de cómputo $C$ fijo, el óptimo es balancear $N$ y $D$ en proporción 1:20 — por cada parámetro, entrenar sobre ~20 tokens. GPT-3 estaba sub-entrenado en datos relativos a su tamaño.

```python
import numpy as np
import matplotlib.pyplot as plt

# Simulación de scaling laws (Kaplan et al.)
def perdida_esperada(N, D, alpha=0.076, beta=0.095,
                     A=406.4, B=410.7, E=1.69):
    """
    Pérdida de un LLM según scaling laws.
    N: número de parámetros
    D: tokens de entrenamiento
    """
    return E + A / N**alpha + B / D**beta

params_range = np.logspace(8, 12, 50)  # 100M a 1T parámetros
tokens_fijos = 3e11                     # 300B tokens (GPT-3 aproximado)

perdidas = [perdida_esperada(N, tokens_fijos) for N in params_range]

plt.figure(figsize=(9, 4))
plt.subplot(1, 2, 1)
plt.plot(params_range / 1e9, perdidas, 'b-', linewidth=2)
plt.xscale('log'); plt.xlabel('Parámetros (B)'); plt.ylabel('Pérdida')
plt.title('Pérdida vs. Tamaño del Modelo\n(tokens fijos = 300B)')
plt.grid(True, alpha=0.3)

# Óptimo Chinchilla: N_opt ≈ C^0.5 / 20
computos = np.logspace(20, 25, 50)  # FLOPs
N_opt = np.sqrt(computos) / 20
D_opt = 20 * N_opt

plt.subplot(1, 2, 2)
plt.loglog(N_opt / 1e9, D_opt / 1e9, 'r-', linewidth=2, label='Óptimo Chinchilla')
plt.xlabel('Parámetros óptimos (B)'); plt.ylabel('Tokens óptimos (B)')
plt.title('Relación Óptima N vs D\n(Chinchilla, 2022)')
plt.legend(); plt.grid(True, alpha=0.3)
plt.tight_layout(); plt.show()
```

---

## 5.2 Capacidades Emergentes

### ¿Qué es una capacidad emergente?

Una capacidad emergente es una habilidad que aparece abruptamente al cruzar cierto umbral de escala — no existe en modelos pequeños y de repente aparece en modelos grandes, sin que nadie la entrenara explícitamente.

Ejemplos documentados:
- **Aritmética de varios dígitos**: GPT-2 (1.5B) falla, GPT-3 (175B) resuelve
- **Analogías de palabras**: emerge alrededor de los 10B parámetros
- **Chain-of-Thought espontáneo**: emerge en modelos de 100B+
- **Calibración de incertidumbre**: emerge en escala
- **Traducción zero-shot**: emerge sin ejemplos en el prompt

**La controversia**: algunos investigadores argumentan que las capacidades "emergentes" son artefactos de las métricas usadas — con métricas más granulares, el crecimiento es continuo, no abrupto. El debate sigue abierto.

```python
# Ilustración: capacidad emergente como función escalonada
import numpy as np
import matplotlib.pyplot as plt

def capacidad_emergente(escala, umbral=1e11, pendiente=10):
    """Modelo simplificado de capacidad emergente (sigmoide)."""
    return 1 / (1 + np.exp(-pendiente * (np.log10(escala) - np.log10(umbral))))

def capacidad_gradual(escala, coef=0.15):
    """Mejora gradual — scaling law simple."""
    return coef * np.log10(escala / 1e8)

escalas = np.logspace(8, 13, 200)

plt.figure(figsize=(9, 4))
plt.subplot(1, 2, 1)
plt.plot(escalas, capacidad_emergente(escalas), 'r-', linewidth=2, label='Emergente (abrupta)')
plt.plot(escalas, np.clip(capacidad_gradual(escalas), 0, 1), 'b--', linewidth=2, label='Gradual (continua)')
plt.xscale('log')
plt.axvline(1e11, color='gray', linestyle=':', alpha=0.7, label='Umbral ~100B params')
plt.xlabel('Parámetros'); plt.ylabel('Rendimiento (normalizado)')
plt.title('Capacidad Emergente vs. Gradual')
plt.legend(); plt.grid(True, alpha=0.3)

# Ejemplo: benchmark de aritmética
plt.subplot(1, 2, 2)
modelos = ['GPT-2\n1.5B', 'GPT-3\n6.7B', 'GPT-3\n13B', 'GPT-3\n175B', 'PaLM\n540B']
accuracy_aritmetica = [2, 5, 8, 58, 80]  # aproximado, 5-digit addition
plt.bar(modelos, accuracy_aritmetica, color=['#d9534f','#d9534f','#d9534f','#5cb85c','#5cb85c'])
plt.ylabel('Accuracy (%) — Suma 5 dígitos')
plt.title('Emergencia en Aritmética')
plt.grid(True, alpha=0.3, axis='y')
plt.tight_layout(); plt.show()
```

---

## 5.3 Tokenización en LLMs

Los LLMs no procesan palabras ni caracteres — procesan **tokens**, que son subpalabras.

### Byte Pair Encoding (BPE)

Algoritmo usado por GPT-2/3/4, LLaMA:

1. Empezar con vocabulario de caracteres individuales
2. Contar todos los pares de tokens adyacentes en el corpus
3. Fusionar el par más frecuente en un nuevo token
4. Repetir hasta alcanzar el tamaño de vocabulario objetivo (~50,000 tokens)

**Por qué subpalabras**: balance entre vocabulario demasiado grande (una palabra por token) y demasiado pequeño (un carácter por token). "running" → ["run", "ning"] o ["running"] según frecuencia en el corpus.

```python
# Tokenización con tiktoken (GPT-4) y HuggingFace
# pip install tiktoken transformers

import tiktoken

# Codificador de GPT-4
enc = tiktoken.get_encoding("cl100k_base")

textos = [
    "Hello, world!",
    "Hola, mundo!",
    "La red neuronal aprende mediante backpropagation.",
    "2 + 2 = 4",
    "ChatGPT"
]

print(f"{'Texto':<50} {'Tokens':>8} {'IDs'}")
print("-" * 80)
for texto in textos:
    tokens = enc.encode(texto)
    decoded = [enc.decode([t]) for t in tokens]
    print(f"{texto:<50} {len(tokens):>8}  {decoded}")

# Ejemplo de eficiencia por idioma
# El inglés suele tener menos tokens por palabra que otros idiomas
# porque BPE fue entrenado mayormente en texto inglés
print("\n=== Tokens por palabra según idioma ===")
for texto in ["running fast", "corriendo rápido", "快速跑步", "бежать быстро"]:
    n_tokens = len(enc.encode(texto))
    n_palabras = len(texto.split())
    print(f"{texto:<25} → {n_tokens} tokens, {n_palabras} palabras "
          f"(ratio: {n_tokens/n_palabras:.1f})")
```

---

## 5.4 Arquitectura Interna de un LLM (GPT-style)

Un LLM moderno es un **Transformer decoder** apilado:

```
Input tokens → Embedding → [Bloque Transformer × L] → LayerNorm → Cabeza LM → Softmax

Cada Bloque Transformer:
  ┌─────────────────────────────────────────────┐
  │  x ──→ LayerNorm ──→ Causal Self-Attention ─┐
  │  └─────────────────────────────────────────→ + ──→ x'
  │  x' ──→ LayerNorm ──→ Feed-Forward ──────────┐
  │  └──────────────────────────────────────────→ + ──→ salida
  └─────────────────────────────────────────────┘
```

**Diferencias clave respecto al Transformer original**:
- **Causal (unidireccional)**: atención enmascarada — cada token solo ve los anteriores
- **Pre-LayerNorm**: normalización antes de la atención (más estable que post-LN)
- **Rotary Positional Embedding (RoPE)**: en LLaMA/Gemini — mejor que senos fijos para secuencias largas
- **Grouped Query Attention (GQA)**: en LLaMA-2 — múltiples heads de Query comparten Keys y Values → eficiencia en inferencia
- **SwiGLU / GeLU**: funciones de activación en la FFN más expresivas que ReLU

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class CausalSelfAttention(nn.Module):
    """
    Atención causal (GPT-style): cada posición solo atiende a posiciones anteriores.
    Implementación simplificada sin optimizaciones de producción.
    """
    
    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        
        self.qkv  = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.drop = nn.Dropout(dropout)
    
    def forward(self, x):
        B, T, C = x.shape
        
        # Calcular Q, K, V en una sola proyección
        Q, K, V = self.qkv(x).split(self.d_model, dim=2)
        
        # Reshape a múltiples cabezas
        Q = Q.view(B, T, self.n_heads, self.d_head).transpose(1, 2)  # (B,H,T,d)
        K = K.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        V = V.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        
        # Atención escalada
        scores = (Q @ K.transpose(-2, -1)) / math.sqrt(self.d_head)
        
        # Máscara causal: no mirar tokens futuros
        mask = torch.triu(torch.ones(T, T, device=x.device), diagonal=1).bool()
        scores = scores.masked_fill(mask, float('-inf'))
        
        weights = F.softmax(scores, dim=-1)
        weights = self.drop(weights)
        
        out = (weights @ V).transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(out)


class BloqueLLM(nn.Module):
    """Bloque Transformer GPT-style con pre-LayerNorm."""
    
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.ln1  = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, dropout)
        self.ln2  = nn.LayerNorm(d_model)
        self.ffn  = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout)
        )
    
    def forward(self, x):
        x = x + self.attn(self.ln1(x))   # conexión residual
        x = x + self.ffn(self.ln2(x))    # conexión residual
        return x


class MiniLLM(nn.Module):
    """
    GPT pequeño para demostración.
    Arquitectura: embedding → N bloques → LN → cabeza de lenguaje
    """
    
    def __init__(self, vocab_size, d_model, n_heads, d_ff, n_layers,
                 max_seq_len, dropout=0.1):
        super().__init__()
        self.embed     = nn.Embedding(vocab_size, d_model)
        self.pos_embed = nn.Embedding(max_seq_len, d_model)
        self.bloques   = nn.ModuleList([
            BloqueLLM(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)
        ])
        self.ln_final  = nn.LayerNorm(d_model)
        self.lm_head   = nn.Linear(d_model, vocab_size, bias=False)
        
        # Compartir pesos entre embedding y cabeza de lenguaje (weight tying)
        self.lm_head.weight = self.embed.weight
        
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)
    
    def forward(self, idx):
        B, T = idx.shape
        pos  = torch.arange(T, device=idx.device)
        
        x = self.embed(idx) + self.pos_embed(pos)
        for bloque in self.bloques:
            x = bloque(x)
        x = self.ln_final(x)
        return self.lm_head(x)
    
    def contar_params(self):
        total = sum(p.numel() for p in self.parameters())
        return f"{total:,} parámetros ({total/1e6:.1f}M)"


# Instanciar un mini-GPT y contar parámetros
modelo = MiniLLM(
    vocab_size=50257,   # vocabulario GPT-2
    d_model=768,         # dimensión del modelo
    n_heads=12,          # cabezas de atención
    d_ff=3072,           # dimensión FFN (4×d_model)
    n_layers=12,         # bloques Transformer
    max_seq_len=1024,    # longitud máxima de secuencia
)
print(f"Arquitectura GPT-2 small: {modelo.contar_params()}")

# Forward pass de prueba
batch = torch.randint(0, 50257, (2, 64))  # batch de 2 secuencias de 64 tokens
logits = modelo(batch)
print(f"Input:  {batch.shape}")
print(f"Output: {logits.shape}")  # (2, 64, 50257) — distribución sobre vocabulario
```

---

## 5.5 Benchmarks de Evaluación

| Benchmark | Qué mide | Métrica |
|:----------|:---------|:--------|
| **MMLU** | Conocimiento en 57 materias académicas | Accuracy |
| **HumanEval** | Generación de código funcional (Python) | pass@k |
| **GSM8K** | Razonamiento matemático (problemas de secundaria) | Accuracy |
| **HellaSwag** | Completar oraciones con sentido común | Accuracy |
| **TruthfulQA** | Evitar afirmaciones falsas pero plausibles | % verdadero |
| **HELM** | Suite completa de tareas NLP | Agregado |
| **BIG-Bench** | 204 tareas diversas, incluyendo emergentes | Variable |

---

## Resumen

| Concepto | Descripción |
|:---------|:------------|
| Scaling Laws | Rendimiento ∝ potencia de (params, datos, cómputo) |
| Chinchilla | Optimal: ~20 tokens por parámetro |
| Capacidades emergentes | Aparecen abruptamente al cruzar umbrales de escala |
| BPE | Tokenización por subpalabras — vocabulario ~50k tokens |
| Arquitectura GPT | Transformer decoder con causal masking + RoPE + pre-LN |
| Weight tying | Embedding y cabeza LM comparten pesos — ahorra parámetros |

---

## Ejercicios

**C1.** ¿Por qué los LLMs usan tokenización por subpalabras (BPE) en lugar de palabras completas o caracteres individuales? Menciona una ventaja de cada alternativa que BPE también captura.

**C2.** Las "Scaling Laws" predicen que doblar los parámetros mejora el rendimiento de forma predecible. Si esto es así, ¿por qué no simplemente entrenamos modelos infinitamente grandes? Menciona al menos 3 limitaciones prácticas.

**C3.** La atención causal aplica una máscara triangular para que cada token solo vea tokens anteriores. ¿Por qué esto es necesario para un modelo generativo? ¿Qué pasaría si elimináramos la máscara?

**P1.** Descarga `tiktoken` y compara el número de tokens de 10 oraciones equivalentes en inglés, español y chino. ¿Qué idioma es más "eficiente" en tokens? ¿Qué implicaciones tiene esto para la capacidad del modelo en distintos idiomas?

**P2.** Implementa una versión de BPE desde cero: dado un corpus pequeño de texto, aplica 10 iteraciones del algoritmo y muestra el vocabulario resultante después de cada fusión.

---

## Ver también

- [[B27-transformer]] — arquitectura base: atención, encoder, decoder
- [[B28-modelos-preentrenados]] — BERT y GPT: preentrenamiento y fine-tuning
- [[B32-rlhf-alignment]] — cómo se alinean los LLMs con preferencias humanas
- [[B33-rag-agentes]] — RAG y agentes: extender LLMs con herramientas y memoria

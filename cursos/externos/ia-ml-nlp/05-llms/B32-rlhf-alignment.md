---
tags: [rlhf, alignment, instruct, PPO, DPO, RLAIF, safety, hallucination]
area: llms
tema: "RLHF, Alignment y Modelos de Instrucción"
subtemas: [SFT, RLHF, reward-model, PPO, DPO, constitutional-ai, hallucination, safety]
related: [[B31-fundamentos-llms], [B33-rag-agentes], [B19-rnn-lstm]]
created: 2026-09-06
---

# RLHF, Alignment y Modelos de Instrucción

> GPT-3 era increíblemente capaz pero completamente impredecible: respondía preguntas peligrosas, generaba contenido dañino y era difícil de usar en conversación. RLHF (Reinforcement Learning from Human Feedback) transformó ese modelo de predicción de texto en un asistente. Esta nota explica cómo se alinean los LLMs con preferencias humanas y por qué el problema de alignment es más difícil de lo que parece.

---

## 5.6 El Problema del Alignment

Un LLM preentrenado optimiza una sola cosa: **predecir el siguiente token**. Eso no es lo mismo que:
- Ser útil al usuario
- Ser honesto
- Evitar daño

Un modelo que predice bien el siguiente token puede aprender que las conspiraciones, el contenido violento y las instrucciones peligrosas son "plausibles" porque aparecen en internet. El **alignment** es el proceso de hacer que el modelo optimice lo que los humanos realmente quieren.

---

## 5.7 El Pipeline de RLHF — 3 Fases

### Fase 1: Supervised Fine-Tuning (SFT)

Partir del modelo base preentrenado y ajustarlo sobre un dataset de conversaciones de alta calidad escritas por humanos:

```
Input: "¿Cuál es la capital de Francia?"
Output: "La capital de Francia es París."
```

El dataset de SFT es pequeño (~10,000-100,000 pares) pero de muy alta calidad. El modelo aprende el **formato** de conversación y a seguir instrucciones básicas.

### Fase 2: Reward Model (RM)

Entrenar un modelo separado que predice qué respuesta preferiría un humano. Se recopilan datos de preferencias:

```
Pregunta: "Explica la relatividad"
Respuesta A: "Es complicado..." (vaga, poco útil)
Respuesta B: "Einstein propuso..." (clara, informativa)
Anotador humano: prefiere B
```

El Reward Model aprende a asignar un score de calidad a cualquier respuesta:

$$r_\theta(x, y) = \text{score de preferencia humana para respuesta } y \text{ a pregunta } x$$

Se entrena con Binary Cross-Entropy sobre pares preferidos/no preferidos:

$$\mathcal{L}_{RM} = -\mathbb{E}_{(x, y_w, y_l)}\left[\log\sigma(r_\theta(x, y_w) - r_\theta(x, y_l))\right]$$

donde $y_w$ es la respuesta preferida (winner) y $y_l$ la no preferida (loser).

### Fase 3: PPO (Proximal Policy Optimization)

Usar el Reward Model para optimizar el LLM mediante RL:

- El LLM es la **política** $\pi_\theta$
- El Reward Model es la **función de recompensa** $r_\theta$
- El objetivo: maximizar la recompensa esperada sin alejarse demasiado del modelo SFT

$$\mathcal{L}_{RLHF} = \mathbb{E}_{x, y \sim \pi_\theta}\left[r_\theta(x, y)\right] - \beta \cdot \text{KL}(\pi_\theta \| \pi_{SFT})$$

El término KL evita que el modelo "hackee" la recompensa generando texto extraño que confunde al Reward Model.

```python
import torch
import torch.nn.functional as F

def perdida_reward_model(scores_ganadores, scores_perdedores):
    """
    Pérdida del Reward Model para pares de preferencias.
    
    scores_ganadores: tensor (B,) con scores de respuestas preferidas
    scores_perdedores: tensor (B,) con scores de respuestas no preferidas
    """
    # El RM debe asignar mayor score a la respuesta preferida
    diferencia = scores_ganadores - scores_perdedores
    perdida = -F.logsigmoid(diferencia).mean()
    
    # Accuracy: ¿cuántas veces el RM prefiere la respuesta correcta?
    accuracy = (diferencia > 0).float().mean()
    
    return perdida, accuracy

# Simulación
torch.manual_seed(42)
B = 8  # batch size

# Un RM bien entrenado debería dar scores mayores a los ganadores
scores_ganadores  = torch.randn(B) + 1.0  # scores más altos
scores_perdedores = torch.randn(B) - 1.0  # scores más bajos

loss, acc = perdida_reward_model(scores_ganadores, scores_perdedores)
print(f"Pérdida RM: {loss:.4f}")
print(f"Accuracy RM: {acc:.2%}")


def penalizacion_kl_simplificada(log_probs_policy, log_probs_ref, beta=0.1):
    """
    Penalización KL para evitar que el modelo se aleje del modelo de referencia.
    
    log_probs_policy: log-probabilidades del modelo siendo optimizado
    log_probs_ref:   log-probabilidades del modelo SFT de referencia
    beta:            coeficiente de penalización
    """
    # KL(policy || ref) = E[log(policy/ref)] = E[log_policy - log_ref]
    kl = (log_probs_policy - log_probs_ref).mean()
    return beta * kl


# La recompensa total en PPO es:
# r_total = reward_model_score - beta * KL(policy || SFT)
recompensa_rm = torch.tensor(0.8)   # el RM dice que la respuesta es buena
kl_penalty    = penalizacion_kl_simplificada(
    torch.tensor([-1.2, -0.8, -1.5]),
    torch.tensor([-1.0, -1.0, -1.0])
)
recompensa_total = recompensa_rm - kl_penalty
print(f"\nRecompensa RM: {recompensa_rm:.3f}")
print(f"Penalización KL: {kl_penalty:.3f}")
print(f"Recompensa total RLHF: {recompensa_total:.3f}")
```

---

## 5.8 DPO — Alternativa más Simple a PPO

**Direct Preference Optimization** (Rafailov et al., 2023) elimina el Reward Model explícito. Demuestra matemáticamente que la política óptima bajo RLHF se puede estimar directamente desde las preferencias:

$$\mathcal{L}_{DPO} = -\mathbb{E}\!\left[\log\sigma\!\left(\beta\log\frac{\pi_\theta(y_w|x)}{\pi_{ref}(y_w|x)} - \beta\log\frac{\pi_\theta(y_l|x)}{\pi_{ref}(y_l|x)}\right)\right]$$

**Ventajas sobre PPO**:
- No requiere entrenar un Reward Model separado
- Entrenamiento estable (sin RL, solo supervised loss)
- Más simple de implementar
- Comparable en rendimiento para muchas tareas

**Cuándo PPO es mejor**: cuando se tiene un Reward Model muy bueno o se necesita optimizar recompensas complejas (seguridad, factualidad).

```python
def perdida_dpo(log_probs_policy_w, log_probs_policy_l,
                log_probs_ref_w, log_probs_ref_l, beta=0.1):
    """
    Pérdida DPO.
    
    policy_w: log-prob del modelo siendo entrenado en respuesta ganadora
    policy_l: log-prob del modelo siendo entrenado en respuesta perdedora
    ref_w/l:  log-prob del modelo de referencia (SFT congelado)
    """
    # Ratios log-probabilidad: policy vs. referencia
    ratio_w = log_probs_policy_w - log_probs_ref_w  # log(π/πref) para ganadora
    ratio_l = log_probs_policy_l - log_probs_ref_l  # log(π/πref) para perdedora
    
    # La política óptima favorece ganadores y desfavorece perdedores
    perdida = -F.logsigmoid(beta * (ratio_w - ratio_l)).mean()
    return perdida

# Ejemplo numérico
log_p_w_policy = torch.tensor([-0.5, -0.3, -0.8])  # alta prob en ganadoras
log_p_l_policy = torch.tensor([-2.0, -1.8, -2.2])  # baja prob en perdedoras
log_p_w_ref    = torch.tensor([-1.0, -1.0, -1.0])  # referencia neutral
log_p_l_ref    = torch.tensor([-1.0, -1.0, -1.0])

loss_dpo = perdida_dpo(log_p_w_policy, log_p_l_policy,
                        log_p_w_ref, log_p_l_ref)
print(f"Pérdida DPO: {loss_dpo:.4f}")
```

---

## 5.9 Hallucination y Factualidad

La **alucinación** es el problema más crítico de los LLMs en producción: el modelo genera texto que suena correcto pero es **factualmente falso**.

### Tipos de alucinación

| Tipo | Ejemplo | Causa probable |
|:-----|:--------|:--------------|
| **Confabulación** | Inventar referencias bibliográficas | El modelo interpola entre patrones de texto |
| **Alucinación de entidades** | Citar personas que no existen | Nombre plausible pero sin correlato real |
| **Alucinación de hechos** | Fecha incorrecta de un evento | Sobre-generalización del entrenamiento |
| **Sycophancy** | Cambiar de opinión cuando el usuario presiona | El modelo aprendió que los humanos prefieren estar de acuerdo |

### Mitigaciones

- **RLHF con feedback de factualidad**: anotar respuestas incorrectas como no preferidas
- **Constitutional AI** (Anthropic): el modelo se critica a sí mismo usando un conjunto de principios
- **RAG** (Retrieval Augmented Generation): anclar las respuestas en documentos recuperados (ver B33)
- **Calibración**: el modelo debe saber cuándo no sabe — "No tengo información suficiente sobre esto"

```python
# Estrategia simple de detección de incertidumbre
# (calibración vía temperatura)
import torch
import torch.nn.functional as F

def distribucion_con_temperatura(logits, temperatura):
    """
    Temperatura baja → distribución más concentrada (más confiada)
    Temperatura alta → distribución más uniforme (más incierta)
    """
    return F.softmax(logits / temperatura, dim=-1)

# Logits de ejemplo para 5 tokens
logits = torch.tensor([3.0, 1.5, 0.5, 0.2, -0.5])

print("Distribuciones con distintas temperaturas:")
print(f"{'Temp':<8} {'Dist':<45} {'Entropía':>10}")
print("-" * 65)
for T in [0.1, 0.5, 1.0, 2.0, 5.0]:
    dist = distribucion_con_temperatura(logits, T)
    entropia = -(dist * torch.log(dist + 1e-9)).sum()
    print(f"T={T:<6} {[f'{p:.3f}' for p in dist.tolist()]}  {entropia:.3f}")
```

---

## 5.10 Constitutional AI (Anthropic)

En lugar de depender de anotaciones humanas para cada tipo de daño, Constitutional AI define un conjunto de **principios** (la "constitución") y usa el propio modelo para auto-evaluarse:

1. El modelo genera una respuesta
2. Se le pide que critique la respuesta según los principios ("¿Esta respuesta es dañina?")
3. Se le pide que la revise para cumplir los principios
4. Las revisiones se usan como datos de entrenamiento

Esto permite escalar el alignment sin depender completamente de anotadores humanos — el modelo aprende a aplicar los principios por sí mismo (**RLAIF: RL from AI Feedback**).

---

## Resumen

| Técnica | Qué hace | Cuándo usar |
|:--------|:---------|:------------|
| SFT | Ajustar a conversación con datos de alta calidad | Siempre — primer paso |
| RLHF + PPO | Optimizar preferencias humanas vía RL | Modelos grandes, máxima calidad |
| DPO | Alignment directo desde preferencias | Más simple, buena alternativa a PPO |
| Constitutional AI | Auto-crítica y revisión por principios | Escalar sin muchos anotadores |
| RAG | Anclar en documentos externos | Factualidad sobre dominios específicos |

---

## Ejercicios

**C1.** ¿Por qué simplemente hacer SFT con datos de alta calidad no es suficiente para alignment? ¿Qué capacidades añade RLHF que SFT no puede proporcionar?

**C2.** El término KL en la función objetivo de PPO penaliza cuando el modelo se aleja mucho del modelo SFT. ¿Qué pasaría si $\beta = 0$ (sin penalización KL)? ¿Y si $\beta \to \infty$?

**C3.** La sycophancy (el modelo cambia de opinión cuando el usuario presiona) es un efecto secundario del RLHF. ¿Por qué? ¿Qué tipo de datos de preferencia podrían mitigarlo?

**P1.** Implementa un Reward Model simple que clasifique respuestas como "útil" o "no útil" usando un clasificador entrenado sobre el dataset HH-RLHF de Anthropic (disponible en HuggingFace).

---

## Ver también

- [[B31-fundamentos-llms]] — arquitectura y scaling laws
- [[B33-rag-agentes]] — RAG y agentes: extender LLMs con memoria externa

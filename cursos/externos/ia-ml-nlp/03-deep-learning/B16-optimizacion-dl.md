---
tags: [optimizacion, SGD, momentum, adam, adamw, lr-scheduling, gradient-clipping, warmup, deep-learning]
area: deep-learning
tema: "Optimización en Deep Learning"
subtemas: [SGD, momentum, AdaGrad, RMSProp, Adam, AdamW, lr-scheduling, warmup, gradient-clipping, loss-landscape]
related: [[redes-neuronales-densas], [[regularizacion-dl]], [[B02-calculo-optimizacion]]]
created: 2026-05-27
---

# Optimización en Deep Learning

> El entrenamiento de una red neuronal es un problema de optimización: encontrar los parámetros $\theta$ que minimizan la función de pérdida $\mathcal{L}(\theta)$. La dificultad es que esta función vive en espacios de millones de dimensiones, está plagada de mínimos locales, mesetas y curvaturas heterogéneas. Los optimizadores son los algoritmos que navegan ese paisaje.

---

## 1. El Paisaje de la Pérdida

La función de pérdida de una red neuronal no es convexa — tiene infinitos mínimos locales, puntos de silla y regiones planas (mesetas) donde el gradiente es casi cero.

La buena noticia: en redes sobreparametrizadas (más parámetros que datos), casi todos los mínimos locales tienen pérdida similar a la del mínimo global. El problema real no es quedar atrapado en mínimos locales, sino navegar eficientemente hasta uno de ellos.

---

## 2. Descenso del Gradiente

El **Descenso del Gradiente** (GD) actualiza los parámetros en la dirección opuesta al gradiente de la pérdida:

$$\theta_{t+1} = \theta_t - \eta \nabla_\theta \mathcal{L}(\theta_t)$$

donde $\eta$ es el **learning rate** (tasa de aprendizaje) — el hiperparámetro más crítico del entrenamiento.

**GD clásico**: calcula el gradiente sobre **todos** los datos. Muy preciso pero prohibitivamente lento con millones de ejemplos.

**SGD (Stochastic GD)**: calcula el gradiente sobre **un solo ejemplo** aleatorio. Rápido pero muy ruidoso — el gradiente de un ejemplo puede apuntar en dirección incorrecta.

**Mini-batch GD**: el balance óptimo. Calcula el gradiente sobre un **mini-batch** de 32-512 ejemplos. El promedio reduce el ruido sin el costo de procesar todo el dataset. Es el estándar en Deep Learning.

```python
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

dataset = TensorDataset(X_tensor, y_tensor)
loader  = DataLoader(dataset, batch_size=64, shuffle=True)

modelo    = MiRed()
optimizer = torch.optim.SGD(modelo.parameters(), lr=0.01)
criterio  = nn.CrossEntropyLoss()

for epoch in range(100):
    for X_batch, y_batch in loader:   # mini-batch loop
        optimizer.zero_grad()
        loss = criterio(modelo(X_batch), y_batch)
        loss.backward()
        optimizer.step()
```

---

## 3. SGD con Momentum

SGD básico oscila en valles estrechos y avanza lentamente en dirección del gradiente correcto. **Momentum** acumula una "velocidad" en la dirección de gradientes anteriores, suavizando el camino:

$$\mathbf{v}_{t+1} = \beta \mathbf{v}_t + (1-\beta)\nabla_\theta \mathcal{L}$$
$$\theta_{t+1} = \theta_t - \eta \mathbf{v}_{t+1}$$

El parámetro $\beta$ (típicamente 0.9) controla cuánto "recuerda" el optimizador su dirección anterior. Con $\beta = 0.9$, la actualización es una media ponderada exponencial de los últimos ~10 gradientes.

**Nesterov momentum**: calcula el gradiente en la posición "anticipada" (donde el momentum llevaría al parámetro). Converge más rápido que momentum estándar.

---

## 4. AdaGrad y RMSProp

SGD usa el mismo learning rate para todos los parámetros. En la práctica, algunos parámetros necesitan pasos grandes y otros pequeños. Los **métodos adaptativos** ajustan el learning rate por parámetro.

### AdaGrad

Acumula la suma de cuadrados de gradientes pasados y divide el learning rate por su raíz:

$$G_t = G_{t-1} + g_t^2$$
$$\theta_{t+1} = \theta_t - \frac{\eta}{\sqrt{G_t + \epsilon}} g_t$$

Parámetros que reciben gradientes grandes (frecuentes) tienen learning rate reducido; parámetros con gradientes pequeños (raros) mantienen su tasa. Excelente para datos dispersos y NLP con vocabularios grandes.

**Problema**: $G_t$ solo crece — eventualmente el learning rate se vuelve tan pequeño que el entrenamiento se detiene.

### RMSProp

Resuelve el problema de AdaGrad usando una **media móvil exponencial** de los cuadrados de gradientes (en lugar de suma acumulada):

$$G_t = \beta G_{t-1} + (1-\beta)g_t^2$$
$$\theta_{t+1} = \theta_t - \frac{\eta}{\sqrt{G_t + \epsilon}} g_t$$

$\beta \approx 0.9$ hace que el denominador "olvide" gradientes muy antiguos. El learning rate efectivo es estable a lo largo del entrenamiento.

---

## 5. Adam — Adaptive Moment Estimation

**Adam** combina momentum (primer momento) y RMSProp (segundo momento). Es el optimizador por defecto para la mayoría de modelos de Deep Learning.

$$m_t = \beta_1 m_{t-1} + (1-\beta_1)g_t \quad \text{(momentum — primer momento)}$$
$$v_t = \beta_2 v_{t-1} + (1-\beta_2)g_t^2 \quad \text{(RMSProp — segundo momento)}$$

**Corrección de sesgo** (crítica en los primeros pasos, donde $m_t$ y $v_t$ están sesgados hacia 0):

$$\hat{m}_t = \frac{m_t}{1-\beta_1^t}, \qquad \hat{v}_t = \frac{v_t}{1-\beta_2^t}$$

**Actualización**:

$$\theta_{t+1} = \theta_t - \frac{\eta}{\sqrt{\hat{v}_t} + \epsilon} \hat{m}_t$$

**Hiperparámetros** (valores por defecto que rara vez se cambian):
- $\eta = 0.001$ (learning rate base)
- $\beta_1 = 0.9$ (decaimiento del momentum)
- $\beta_2 = 0.999$ (decaimiento del segundo momento)
- $\epsilon = 10^{-8}$ (estabilidad numérica)

---

## 6. AdamW — Adam con Weight Decay

Adam tiene un problema sutil: cuando se añade regularización L2 a la pérdida, la decoupling con el segundo momento $v_t$ hace que la regularización sea menos efectiva para parámetros con gradientes grandes.

**AdamW** separa el weight decay de la actualización del gradiente, aplicándolo directamente al parámetro:

$$\theta_{t+1} = \theta_t - \frac{\eta}{\sqrt{\hat{v}_t} + \epsilon} \hat{m}_t - \eta\lambda\theta_t$$

Este es el optimizador estándar para entrenar Transformers (BERT, GPT) y la mayoría de modelos de NLP modernos.

```python
# Comparar optimizadores
optimizadores = {
    'SGD':          torch.optim.SGD(modelo.parameters(), lr=0.01),
    'SGD+Momentum': torch.optim.SGD(modelo.parameters(), lr=0.01, momentum=0.9),
    'Adam':         torch.optim.Adam(modelo.parameters(), lr=0.001),
    'AdamW':        torch.optim.AdamW(modelo.parameters(), lr=0.001, weight_decay=0.01),
}
```

---

## 7. Learning Rate Scheduling

El learning rate óptimo no es constante a lo largo del entrenamiento. En las primeras iteraciones, un LR grande permite movimientos grandes. A medida que nos acercamos a un mínimo, necesitamos LR pequeño para no "saltarlo".

### Step Decay

Reduce el LR por un factor cada cierto número de epochs:

$$\eta_t = \eta_0 \cdot \gamma^{\lfloor t / \text{step\_size} \rfloor}$$

### Cosine Annealing

El LR varía suavemente como una función coseno, desde $\eta_{\max}$ hasta $\eta_{\min}$:

$$\eta_t = \eta_{\min} + \frac{1}{2}(\eta_{\max} - \eta_{\min})\left(1 + \cos\frac{\pi t}{T}\right)$$

Cae suavemente y permite reiniciar (cosine annealing with restarts) para escapar de mínimos locales.

### Linear Warmup

Aumentar el LR linealmente desde 0 durante las primeras iteraciones, luego decaer. Estándar en Transformers — evita que el modelo tome pasos grandes con pesos no inicializados correctamente.

$$\eta_t = \eta_{\max} \cdot \frac{t}{t_{\text{warmup}}} \quad \text{para } t < t_{\text{warmup}}$$

```python
from torch.optim.lr_scheduler import CosineAnnealingLR, OneCycleLR, LinearLR

optimizer = torch.optim.AdamW(modelo.parameters(), lr=1e-4)

# Cosine Annealing
scheduler_cos = CosineAnnealingLR(optimizer, T_max=100, eta_min=1e-6)

# OneCycleLR — warmup + cosine decay (muy popular en práctica)
scheduler_1c = OneCycleLR(optimizer, max_lr=1e-3,
                           steps_per_epoch=len(loader), epochs=100)

# Loop de entrenamiento con scheduler
for epoch in range(100):
    for X_batch, y_batch in loader:
        optimizer.zero_grad()
        loss = criterio(modelo(X_batch), y_batch)
        loss.backward()
        nn.utils.clip_grad_norm_(modelo.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler_1c.step()   # OneCycleLR: step por batch, no por epoch

    print(f"Epoch {epoch}: LR = {optimizer.param_groups[0]['lr']:.2e}")
```

---

## 8. Gradient Clipping

El **gradient clipping** limita la norma del gradiente antes de actualizar los pesos, evitando actualizaciones explosivas:

$$\text{si } \|\mathbf{g}\| > \text{clip\_val}: \quad \mathbf{g} \leftarrow \mathbf{g} \cdot \frac{\text{clip\_val}}{\|\mathbf{g}\|}$$

Es especialmente crítico en:
- RNNs y LSTMs (muy propensas a exploding gradient)
- Transformers grandes
- Cualquier modelo con gradientes inestables

Valor típico: `max_norm=1.0`.

---

## Resumen — Elegir el Optimizador

| Optimizador | Cuándo usar |
|:-----------|:-----------|
| SGD + Momentum | CV, cuando el tiempo de computo importa y el LR está bien ajustado |
| Adam | Default para la mayoría de modelos — rápido y robusto |
| AdamW | Transformers, NLP — regularización separada del gradiente |
| RMSProp | RNNs, en combinación con gradient clipping |

**Regla práctica**: Empieza con AdamW + cosine LR schedule + gradient clipping. Es la receta estándar para el 90% de los modelos modernos.

---

## Ejercicios

**C1.** ¿Por qué SGD básico oscila en valles estrechos? ¿Cómo el momentum reduce estas oscilaciones?

**C2.** AdaGrad "olvida" gradientes antiguos con suma acumulada. RMSProp usa media exponencial. ¿Por qué esto importa para entrenamiento largo?

**C3.** ¿Por qué AdamW separa el weight decay del gradiente? ¿En qué escenario la diferencia entre Adam y AdamW es más significativa?

**P1.** Entrena una red MLP para clasificar MNIST con: SGD, SGD+momentum, Adam y AdamW. Grafica la curva de pérdida vs. epoch para cada uno. ¿Cuál converge más rápido? ¿Cuál generaliza mejor?

**P2.** Implementa learning rate warmup + cosine annealing desde cero en PyTorch (sin usar schedulers predefinidos). Grafica el LR vs. iteración para 10 epochs.

---

## Ver también

- [[redes-neuronales-densas]] — backprop que computa los gradientes que estos optimizadores usan
- [[regularizacion-dl]] — weight decay, dropout y cómo complementan la optimización
- [[B02-calculo-optimizacion]] — gradiente, Jacobiano y Hessiano — fundamentos matemáticos

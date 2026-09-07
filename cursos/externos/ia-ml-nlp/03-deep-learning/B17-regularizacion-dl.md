---
tags: [regularizacion, dropout, batch-norm, layer-norm, group-norm, weight-decay, early-stopping, label-smoothing, deep-learning]
area: deep-learning
tema: "Regularización en Deep Learning"
subtemas: [dropout, batch-normalization, layer-normalization, group-norm, weight-decay, early-stopping, label-smoothing, data-augmentation-dl]
related: [[redes-neuronales-densas], [[optimizacion-dl]], [[fundamentos-ml]]]
created: 2026-05-27
---

# Regularización en Deep Learning

> Las redes neuronales modernas tienen millones de parámetros y pueden memorizar cualquier dataset de entrenamiento. La regularización es el conjunto de técnicas que previene esta memorización y fuerza a la red a aprender representaciones que generalizan a datos nuevos. Sin regularización, el deep learning no funcionaría.

---

## 1. Dropout

### Intuición

El **Dropout** es la técnica de regularización más icónica del Deep Learning. Durante el entrenamiento, en cada forward pass se "apaga" aleatoriamente una fracción $p$ de las neuronas de una capa — sus activaciones se ponen a 0 y no contribuyen al gradiente.

¿Por qué funciona? Dos perspectivas:

**Perspectiva de ensemble**: cada configuración de neuronas activas equivale a una red diferente. Al final, el modelo es el promedio implícito de $2^n$ redes diferentes, donde $n$ es el número de neuronas. Ensembles de modelos generalizan mejor que modelos individuales.

**Perspectiva de co-adaptación**: sin dropout, las neuronas aprenden a depender unas de otras de forma muy específica ("neuronas co-adaptadas"). Si la neurona A siempre puede contar con que la neurona B produce cierta activación, nunca desarrolla representaciones independientes. Dropout fuerza a cada neurona a ser útil por sí sola.

### Implementación

Durante entrenamiento: cada neurona se apaga con probabilidad $p$ (dropout rate). Para mantener el valor esperado de la activación constante, las activaciones supervivientes se escalan por $\frac{1}{1-p}$ (**inverted dropout**).

Durante inferencia: se usan todas las neuronas sin apagar nada.

$$a_i^{\text{train}} = \begin{cases} 0 & \text{con prob. } p \\ \frac{a_i}{1-p} & \text{con prob. } 1-p \end{cases}, \qquad a_i^{\text{test}} = a_i$$

**Hiperparámetro $p$**:
- Capas ocultas densas: $p = 0.3$–$0.5$
- Capas convolucionales: $p = 0.1$–$0.2$ (menor porque hay más parámetros compartidos)
- Demasiado alto ($p > 0.7$): underfitting — apaga demasiadas neuronas útiles

```python
import torch
import torch.nn as nn

class MLP_con_Dropout(nn.Module):
    def __init__(self, n_in, n_hid, n_out, dropout=0.3):
        super().__init__()
        self.red = nn.Sequential(
            nn.Linear(n_in, n_hid),
            nn.ReLU(),
            nn.Dropout(p=dropout),       # apaga neuronas aleatoriamente
            nn.Linear(n_hid, n_hid),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(n_hid, n_out)
        )

    def forward(self, x):
        return self.red(x)

modelo = MLP_con_Dropout(784, 256, 10, dropout=0.3)

# ¡Crítico! Modo train activa dropout, modo eval lo desactiva
modelo.train()   # dropout activo
y_pred_train = modelo(X_batch)

modelo.eval()    # dropout desactivado (inferencia)
with torch.no_grad():
    y_pred_test = modelo(X_test)
```

---

## 2. Batch Normalization

### El Problema: Internal Covariate Shift

Durante el entrenamiento, la distribución de las activaciones de cada capa cambia continuamente — porque los pesos de la capa anterior se actualizan. Esto se llama **internal covariate shift** y hace que cada capa tenga que adaptarse constantemente a una distribución cambiante de entradas, ralentizando el entrenamiento.

### La Solución

**Batch Normalization (BatchNorm)** normaliza las activaciones de cada capa para que tengan media 0 y varianza 1, dentro de cada mini-batch. Luego permite al modelo "deshacer" esa normalización si conviene, mediante parámetros aprendibles $\gamma$ (escala) y $\beta$ (desplazamiento):

$$\hat{z}_i = \frac{z_i - \mu_B}{\sqrt{\sigma_B^2 + \epsilon}}$$
$$y_i = \gamma \hat{z}_i + \beta$$

donde $\mu_B$ y $\sigma_B^2$ son la media y varianza del mini-batch.

Durante inferencia, usa la media y varianza acumuladas durante el entrenamiento (running statistics), no las del batch actual.

### Beneficios de BatchNorm

- Permite usar learning rates más altos (la normalización reduce la sensibilidad)
- Actúa como regularizador adicional (el ruido de estimar estadísticos por mini-batch tiene efecto similar a dropout)
- Reduce la dependencia de la inicialización de pesos
- Acelera significativamente el entrenamiento

```python
class MLP_con_BatchNorm(nn.Module):
    def __init__(self, n_in, n_hid, n_out):
        super().__init__()
        self.red = nn.Sequential(
            nn.Linear(n_in, n_hid),
            nn.BatchNorm1d(n_hid),   # normaliza en la dimensión de features
            nn.ReLU(),
            nn.Linear(n_hid, n_hid),
            nn.BatchNorm1d(n_hid),
            nn.ReLU(),
            nn.Linear(n_hid, n_out)
        )

    def forward(self, x):
        return self.red(x)
```

> [!warning] BatchNorm y batch size pequeño
> BatchNorm estima estadísticos del batch. Con batches muy pequeños (< 8), la estimación es ruidosa y el modelo se degrada. En esos casos usar Layer Norm o Group Norm.

---

## 3. Layer Normalization

**Layer Normalization (LayerNorm)** normaliza a lo largo de las **features** de cada ejemplo, no a lo largo del batch. No depende del tamaño del batch.

$$\hat{z} = \frac{z - \mu_z}{\sqrt{\sigma_z^2 + \epsilon}} \cdot \gamma + \beta$$

donde $\mu_z$ y $\sigma_z^2$ se calculan sobre las features de **un solo ejemplo**.

**Cuándo usar LayerNorm vs. BatchNorm**:
- **BatchNorm**: redes CNN, clasificación de imágenes, datasets grandes con batches grandes
- **LayerNorm**: Transformers, RNNs, NLP — donde el batch size puede ser pequeño o variable, y donde la normalización por features tiene más sentido semántico

LayerNorm es el estándar en todos los Transformers modernos (BERT, GPT, T5).

```python
# LayerNorm — normaliza las features de cada token/ejemplo
layer_norm = nn.LayerNorm(d_model)   # d_model = dimensión del embedding

# BatchNorm — normaliza la dimensión de features a lo largo del batch
batch_norm = nn.BatchNorm1d(d_model)

# Group Norm — divide features en grupos y normaliza dentro de cada grupo
# Útil en CV cuando el batch size es pequeño (detection, segmentation)
group_norm = nn.GroupNorm(num_groups=8, num_channels=64)
```

---

## 4. Weight Decay (L2 Regularization)

El **weight decay** añade una penalización proporcional a la magnitud de los pesos a la función de pérdida, disuadiendo pesos extremadamente grandes:

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{datos}} + \frac{\lambda}{2}\sum_i w_i^2$$

El efecto en la actualización de pesos es que en cada paso se "decaen" los pesos hacia cero:

$$w \leftarrow w - \eta \frac{\partial \mathcal{L}}{\partial w} - \eta\lambda w = w(1 - \eta\lambda) - \eta\frac{\partial \mathcal{L}}{\partial w}$$

Es el equivalente en Deep Learning de la regularización Ridge. Evita que los pesos crezcan demasiado y ayuda a controlar el overfitting.

```python
# AdamW con weight decay (implementación correcta para Transformers)
optimizer = torch.optim.AdamW(
    modelo.parameters(),
    lr=1e-4,
    weight_decay=0.01   # λ = 0.01, típico para Transformers
)
```

---

## 5. Early Stopping

**Early stopping** detiene el entrenamiento cuando la pérdida en validación deja de mejorar, evitando el sobreajuste que ocurre al entrenar demasiadas epochs.

Se monitorea la pérdida de validación. Si no mejora en `patience` epochs consecutivas, se restauran los pesos del mejor checkpoint y se termina el entrenamiento.

```python
class EarlyStopping:
    def __init__(self, patience=10, delta=1e-4):
        self.patience  = patience
        self.delta     = delta
        self.counter   = 0
        self.best_loss = float('inf')
        self.best_weights = None

    def step(self, val_loss, modelo):
        if val_loss < self.best_loss - self.delta:
            self.best_loss    = val_loss
            self.best_weights = {k: v.clone() for k, v in modelo.state_dict().items()}
            self.counter      = 0
            return False   # continuar
        else:
            self.counter += 1
            return self.counter >= self.patience   # True = parar

early_stop = EarlyStopping(patience=15)

for epoch in range(1000):
    # ... entrenamiento ...
    val_loss = evaluar(modelo, X_val, y_val)
    if early_stop.step(val_loss, modelo):
        print(f"Early stopping en epoch {epoch}")
        modelo.load_state_dict(early_stop.best_weights)   # restaurar mejor modelo
        break
```

---

## 6. Label Smoothing

En clasificación con cross-entropy, el modelo es incentivado a producir probabilidades muy cercanas a 0 o 1 (confianza extrema). Esto puede llevar a **overconfidence** — el modelo está muy seguro incluso cuando se equivoca.

**Label smoothing** suaviza las etiquetas duras (0 o 1) a valores cercanos pero no extremos:

$$y_{\text{smooth}} = y(1 - \alpha) + \frac{\alpha}{K}$$

donde $\alpha \in [0.1, 0.2]$ es el factor de suavizado y $K$ es el número de clases. La etiqueta "1" se convierte en $1 - \alpha + \alpha/K \approx 0.9$, y las etiquetas "0" en $\alpha/K \approx 0.01$.

**Beneficios**: mejor calibración, más resistente a etiquetas ruidosas, mejor generalización en clasificación de texto e imágenes.

```python
# Label smoothing en PyTorch
criterio_suavizado = nn.CrossEntropyLoss(label_smoothing=0.1)

# O implementación manual
def cross_entropy_con_smoothing(logits, targets, smoothing=0.1, n_clases=10):
    confianza = 1 - smoothing
    log_probs = torch.log_softmax(logits, dim=-1)
    # Pérdida para la clase correcta
    loss_correcta = -log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
    # Pérdida uniforme para todas las clases (término de suavizado)
    loss_suavizado = -log_probs.mean(dim=-1)
    return confianza * loss_correcta + (smoothing / n_clases) * loss_suavizado
```

---

## 7. Combinación de Técnicas — Receta Estándar

En la práctica, las técnicas de regularización se combinan:

```python
class ModeloCompleto(nn.Module):
    def __init__(self, n_in, n_hid, n_out):
        super().__init__()
        self.capas = nn.Sequential(
            nn.Linear(n_in, n_hid),
            nn.LayerNorm(n_hid),       # normalización
            nn.GELU(),                  # activación suave
            nn.Dropout(0.1),           # dropout ligero
            nn.Linear(n_hid, n_hid),
            nn.LayerNorm(n_hid),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(n_hid, n_out)
        )

    def forward(self, x):
        return self.capas(x)

modelo    = ModeloCompleto(784, 512, 10)
optimizer = torch.optim.AdamW(modelo.parameters(), lr=1e-3, weight_decay=0.01)
criterio  = nn.CrossEntropyLoss(label_smoothing=0.1)
early_stop = EarlyStopping(patience=20)

scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=100)
```

---

## Resumen

| Técnica | Qué previene | Cómo funciona |
|:--------|:-------------|:--------------|
| **Dropout** | Co-adaptación, memorización | Apaga neuronas aleatoriamente en train |
| **BatchNorm** | Internal covariate shift | Normaliza activaciones por mini-batch |
| **LayerNorm** | Internal covariate shift | Normaliza activaciones por ejemplo |
| **Weight Decay** | Pesos extremos | Penaliza magnitud de pesos |
| **Early Stopping** | Overfitting temporal | Para cuando val_loss deja de mejorar |
| **Label Smoothing** | Overconfidence | Suaviza etiquetas duras |

---

## Ejercicios

**C1.** Dropout usa inverted dropout — escala las activaciones supervivientes durante entrenamiento. ¿Por qué es necesario? ¿Qué pasaría si no se escalara?

**C2.** BatchNorm funciona diferente en train y en eval. ¿Qué estadísticos usa en cada modo? ¿Qué pasa si olvidas llamar `modelo.eval()` antes de inferencia?

**C3.** ¿Por qué Label Smoothing mejora la calibración? ¿En qué tipo de problemas es más valioso?

**P1.** Entrena la misma arquitectura MLP sobre MNIST con: (a) sin regularización, (b) dropout 0.3, (c) BatchNorm, (d) ambos. Grafica train_loss y val_loss vs. epoch para los 4 casos.

**P2.** Implementa early stopping con restauración del mejor checkpoint. Úsalo sobre cualquier dataset y compara el rendimiento del modelo al detener vs. al final de todas las epochs.

---

## Ver también

- [[redes-neuronales-densas]] — la arquitectura base sobre la que se aplica regularización
- [[optimizacion-dl]] — la interacción entre optimizadores y regularización
- [[fundamentos-ml]] — bias-varianza — el marco teórico de la regularización
- [[cnn]] — BatchNorm es componente clave de ResNet y otras arquitecturas CNN

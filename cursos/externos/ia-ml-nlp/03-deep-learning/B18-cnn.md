---
tags: [cnn, convolución, redes-convolucionales, ResNet, VGG, EfficientNet, transfer-learning, pooling, receptive-field]
area: deep-learning
tema: "Redes Convolucionales (CNN)"
subtemas: [convolucion, stride, padding, pooling, receptive-field, LeNet, VGG, ResNet, EfficientNet, depthwise-conv, transfer-learning]
related: [[redes-neuronales-densas], [[regularizacion-dl]], [[optimizacion-dl]], [[modelos-generativos]]]
created: 2026-05-27
---

# Redes Convolucionales (CNN)

> Una imagen de 224×224 pixeles tiene 150,528 valores. Conectar cada uno a una neurona con una capa densa requeriría millones de parámetros solo para la primera capa. Las redes convolucionales resuelven esto con tres ideas: localidad (las features visuales son locales), compartición de pesos (el mismo filtro detecta bordes en cualquier posición) y jerarquía (las capas iniciales detectan bordes, las profundas detectan objetos).

---

## 1. La Operación de Convolución

Una **convolución** desliza un filtro (kernel) sobre la imagen y calcula el producto punto en cada posición. El resultado es un **feature map** que indica dónde y cuánto se activa ese filtro.

Para una imagen 2D con un kernel $k \times k$:

$$S(i,j) = \sum_{m=0}^{k-1}\sum_{n=0}^{k-1} I(i+m, j+n) \cdot K(m,n)$$

donde $I$ es la imagen e $K$ es el kernel.

**Ejemplo**: un filtro de detección de bordes verticales:
$$K = \begin{bmatrix} -1 & 0 & 1 \\ -2 & 0 & 2 \\ -1 & 0 & 1 \end{bmatrix}$$

Produce activaciones altas donde hay cambio brusco de intensidad horizontal → detecta bordes verticales.

En una CNN, los **kernels se aprenden** — el entrenamiento descubre automáticamente qué filtros son útiles para la tarea.

### Parámetros de la convolución

**Stride** ($s$): desplazamiento del filtro en cada paso. `stride=1` produce un feature map del mismo tamaño; `stride=2` lo reduce a la mitad.

**Padding** ($p$): píxeles de relleno alrededor del borde de la imagen. `padding='same'` mantiene el tamaño espacial; `padding='valid'` lo reduce.

**Tamaño del feature map de salida**:
$$H_{out} = \left\lfloor \frac{H_{in} + 2p - k}{s} \right\rfloor + 1$$

**Ejemplo numérico**: imagen 32×32, kernel 3×3, stride=1, padding=1:
$$H_{out} = \lfloor (32 + 2(1) - 3) / 1 \rfloor + 1 = 32 \quad ✓$$

### Receptive Field

El **campo receptivo** (receptive field) de una neurona es la región de la imagen original que influye en su activación. Las capas profundas tienen campos receptivos más grandes — "ven" más contexto. Esto es lo que permite detectar objetos completos en capas profundas aunque cada convolución sea local.

---

## 2. Pooling

El **pooling** reduce la resolución espacial del feature map, haciendo el modelo:
- Más eficiente (menos parámetros y operaciones)
- Invariante a pequeñas traslaciones

**Max Pooling**: toma el máximo en cada región. El más común — captura la presencia del feature, no su posición exacta.

**Average Pooling**: toma la media. Más suave, preserva información de intensidad.

**Global Average Pooling (GAP)**: colapsa toda la dimensión espacial a un escalar por canal. Reemplaza las capas densas al final de la red — mucho menos parámetros, mejor regularización.

---

## 3. Arquitecturas Clásicas

### LeNet (1989) — La Pionera

La primera CNN exitosa, para reconocimiento de dígitos escritos a mano. Estructura: Conv → Pool → Conv → Pool → Dense.

### VGG (2014)

Demostró que apilar muchas capas pequeñas (3×3) es más efectivo que pocas capas grandes. VGG-16 tiene 16 capas con pesos. Muy regular y fácil de entender, pero muchos parámetros.

### ResNet (2015) — Conexiones Residuales

El avance más importante en arquitecturas CNN. Resuelve el problema del vanishing gradient en redes muy profundas añadiendo **conexiones residuales** (skip connections) que conectan directamente la entrada de un bloque con su salida:

$$\mathbf{y} = \mathcal{F}(\mathbf{x}) + \mathbf{x}$$

Si las capas $\mathcal{F}$ no aprenden nada útil, el gradiente puede fluir directamente por la conexión residual sin atenuarse. Esto permite entrenar redes de 50, 101, 152 capas. La idea es que es más fácil aprender residuos (diferencias) que funciones completas.

```
x → [Conv → BN → ReLU → Conv → BN] → + x → ReLU
                                   ↑__________|
                                   conexión residual
```

### EfficientNet (2019)

Escala sistemáticamente profundidad, ancho y resolución de la red con un coeficiente compuesto. Logra mejor accuracy que ResNet con menos parámetros.

---

## 4. Convoluciones Avanzadas

**Depthwise Separable Convolution**: separa la convolución en dos pasos — depthwise (un filtro por canal) y pointwise (1×1 que combina canales). Reduce parámetros ~8-9× con poca pérdida de capacidad. Base de MobileNet.

**Dilated (Atrous) Convolution**: añade "huecos" al kernel, aumentando el campo receptivo sin aumentar parámetros. Usada en segmentación semántica (DeepLab).

---

## 5. Transfer Learning

Entrenar CNNs desde cero requiere millones de imágenes y días de GPU. El **transfer learning** usa pesos preentrenados en datasets grandes (ImageNet: 1.2M imágenes, 1000 clases) como punto de partida.

**Filosofía**: las primeras capas de cualquier CNN aprenden detectores de bajo nivel (bordes, colores, texturas) que son útiles para casi cualquier tarea visual. Solo las últimas capas son específicas de la tarea.

**Estrategias**:

**Fine-tuning completo**: descongelar todos los pesos y entrenar con LR muy pequeño (1e-5). Cuando tienes suficientes datos y quieres máxima adaptación.

**Fine-tuning parcial**: congelar las primeras capas (features genéricas) y entrenar solo las últimas (features específicas de la tarea). Cuanto menos datos tengas, más capas congelas.

**Feature extraction**: congelar toda la red, añadir solo una cabeza de clasificación. Para datasets muy pequeños (< 1000 imágenes por clase).

```python
import torch
import torch.nn as nn
from torchvision import models

# Cargar ResNet50 preentrenada en ImageNet
modelo = models.resnet50(weights='ResNet50_Weights.IMAGENET1K_V2')

# Feature extraction: congelar todo excepto la cabeza
for param in modelo.parameters():
    param.requires_grad = False

# Reemplazar la cabeza de clasificación por una nueva
n_features = modelo.fc.in_features
modelo.fc = nn.Sequential(
    nn.Dropout(0.3),
    nn.Linear(n_features, 128),
    nn.ReLU(),
    nn.Linear(128, n_clases)   # n_clases: número de clases del problema
)

# Solo los parámetros de la nueva cabeza se entrenarán
optimizer = torch.optim.AdamW(modelo.fc.parameters(), lr=1e-3)

# --- Fine-tuning: desbloquear las últimas capas ---
for param in modelo.layer4.parameters():   # desbloquear última capa residual
    param.requires_grad = True

# LR diferenciado: capas preentrenadas con LR pequeño
optimizer = torch.optim.AdamW([
    {'params': modelo.layer4.parameters(), 'lr': 1e-5},   # preentrenado
    {'params': modelo.fc.parameters(),     'lr': 1e-3},   # nueva cabeza
])
```

---

## 6. Loop de Entrenamiento Completo

```python
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# Augmentation para entrenamiento
transform_train = transforms.Compose([
    transforms.RandomResizedCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],   # estadísticos de ImageNet
                         std=[0.229, 0.224, 0.225])
])
transform_val = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

train_ds = datasets.ImageFolder("datos/train", transform=transform_train)
val_ds   = datasets.ImageFolder("datos/val",   transform=transform_val)

train_loader = DataLoader(train_ds, batch_size=32, shuffle=True,  num_workers=4)
val_loader   = DataLoader(val_ds,   batch_size=32, shuffle=False, num_workers=4)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
modelo = modelo.to(device)

for epoch in range(20):
    # TRAIN
    modelo.train()
    for imgs, labels in train_loader:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        loss = criterio(modelo(imgs), labels)
        loss.backward()
        optimizer.step()

    # VALIDACIÓN
    modelo.eval()
    correcto, total = 0, 0
    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            preds = modelo(imgs).argmax(dim=1)
            correcto += (preds == labels).sum().item()
            total    += labels.size(0)
    print(f"Epoch {epoch}: val_acc = {correcto/total:.4f}")
```

---

## Resumen

| Arquitectura | Año | Innovación clave |
|:-------------|:---:|:-----------------|
| LeNet | 1989 | Primera CNN exitosa |
| VGG | 2014 | Capas 3×3 profundas |
| ResNet | 2015 | Conexiones residuales — redes de 100+ capas |
| EfficientNet | 2019 | Escalado compuesto (depth/width/resolution) |
| ViT | 2020 | Transformer aplicado a parches de imagen |

---

## Ejercicios

**C1.** ¿Por qué las conexiones residuales resuelven el vanishing gradient? ¿Qué pasa con el gradiente cuando fluye por la conexión residual?

**C2.** Tienes un dataset de 500 imágenes de 5 clases. ¿Usarías feature extraction o fine-tuning completo? ¿Por qué? ¿Cómo cambiaría tu respuesta con 50,000 imágenes?

**C3.** ¿Por qué se usan los estadísticos de ImageNet para normalizar aunque el dataset sea diferente?

**P1.** Fine-tuning de ResNet18 (la versión ligera) sobre CIFAR-10. Compara: (a) entrenado desde cero, (b) feature extraction, (c) fine-tuning de las últimas 2 capas. Registra accuracy final y tiempo de entrenamiento.

**P2.** Implementa un bloque residual desde cero en PyTorch y apílalo 6 veces. Entrénalo en CIFAR-10 y compara con la misma arquitectura sin conexiones residuales.

---

## Ver también

- [[redes-neuronales-densas]] — fundamentos de forward pass y backprop
- [[regularizacion-dl]] — BatchNorm es clave en ResNet
- [[modelos-generativos]] — VAE y GAN usan encoders/decoders convolucionales
- [[interpretabilidad]] — Grad-CAM visualiza qué regiones activan las CNN

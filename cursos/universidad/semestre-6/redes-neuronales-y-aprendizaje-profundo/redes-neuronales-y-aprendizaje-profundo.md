---
tags: [deep-learning, redes-neuronales, pytorch, semestre-6, escom]
semestre: 6
estado: pendiente
---

# Redes Neuronales y Aprendizaje Profundo

## Descripción
Arquitecturas avanzadas de redes neuronales artificiales y su aplicación a visión, lenguaje, series de tiempo y generación.

## Temas principales

### Fundamentos
- Perceptrón y redes feedforward
- Backpropagation y optimización (SGD, Adam)
- Funciones de activación (ReLU, Sigmoid, Softmax)
- Regularización (Dropout, Batch Norm)

### Arquitecturas
- **CNN** (Convolutional Neural Networks) → visión artificial
- **RNN / LSTM / GRU** → series de tiempo → [[trabajo-terminal-I]]
- **Transformers y Attention** → NLP
- **Autoencoders y VAE** → representación
- **GANs** → generación

### Aplicaciones
- Clasificación de imágenes
- Detección de objetos
- Generación de texto
- Predicción de series temporales (LSTM para carteras → [[trabajo-terminal-I]])

## Librerías
```python
import torch           # PyTorch
import torch.nn as nn
import tensorflow as tf  # TensorFlow / Keras
```

## Relacionado con
- [[aprendizaje-de-maquina]] — Sem. 5 (base)
- [[vision-artificial]] — Sem. 5 (CNNs)
- [[tecnologias-de-lenguaje-natural]] — Sem. 5 (Transformers)
- [[trabajo-terminal-I]] — LSTM para predicción financiera

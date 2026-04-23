---
tags: [machine-learning, ml, aprendizaje, modelos, semestre-5, escom]
semestre: 5
estado: en-curso
---

# Aprendizaje de Máquina

## Descripción
Diseño, entrenamiento y evaluación de modelos de aprendizaje automático supervisado, no supervisado y por refuerzo.

## Temas principales

### Aprendizaje Supervisado
- Regresión lineal y logística
- Árboles de decisión y Random Forest
- SVM (Support Vector Machines)
- KNN (K-Nearest Neighbors) → [[algoritmos-distancias-ml]]
- Naive Bayes
- Redes neuronales feedforward

### Aprendizaje No Supervisado
- K-Means clustering
- DBSCAN
- PCA (Análisis de Componentes Principales)

### Evaluación de Modelos
- Train/Validation/Test split
- Cross-validation
- Métricas: accuracy, precision, recall, F1, AUC-ROC
- Overfitting, underfitting, regularización

## Librerías en Python
```python
import sklearn       # scikit-learn: modelos clásicos
import pandas as pd  # manejo de datos
import numpy as np   # álgebra lineal
import matplotlib.pyplot as plt  # visualización
```
→ Ver [[python]], [[jupyter-notebook]]

## Base matemática
- [[algebra-lineal]] — matrices, eigenvalores
- [[probabilidad-y-estadistica]] — distribuciones, Bayes
- [[calculo-multivariable]] — gradiente

## Relacionado con
- [[redes-neuronales-y-aprendizaje-profundo]] — Sem. 6 (extensión)
- [[fundamentos-de-inteligencia-artificial]] — Sem. 4 (base)

## Proyectos relacionados
- [[algoritmos-distancias-ml]]
- [[carga-datos-python-ml]]
- [[sentimental-path-finder]]
- [[sentiment-analysis-app]]

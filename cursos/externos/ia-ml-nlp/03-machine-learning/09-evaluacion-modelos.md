---
tags: [evaluacion, metricas, accuracy, f1, roc, matriz-confusion, cross-validation, ml]
area: machine-learning
modulo: "03 - Machine Learning"
created: 2026-04-22
repos: [algoritmos-distancias-ml, sentiment-analysis-app]
---

# 📊 Evaluación de Modelos de ML

> Un modelo con 99% de accuracy puede ser completamente inútil. Saber **cómo** medir un modelo es tan importante como construirlo.

---

## La Matriz de Confusión — La Base de Todo

Para clasificación binaria (Positivo / Negativo):

```
                    PREDICCIÓN
                  Positivo  Negativo
REAL   Positivo  [  TP    |   FN  ]
       Negativo  [  FP    |   TN  ]
```

| Sigla | Nombre | Descripción |
|-------|--------|-------------|
| **TP** | True Positive | El modelo dijo Positivo y ERA Positivo ✅ |
| **TN** | True Negative | El modelo dijo Negativo y ERA Negativo ✅ |
| **FP** | False Positive (Error tipo I) | El modelo dijo Positivo pero ERA Negativo ❌ |
| **FN** | False Negative (Error tipo II) | El modelo dijo Negativo pero ERA Positivo ❌ |

```python
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

cm = confusion_matrix(y_test, y_pred)

disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['No', 'Sí'])
disp.plot(cmap='Blues')
plt.title("Matriz de Confusión")
plt.show()
```

---

## Las Métricas de Clasificación

### Accuracy (Exactitud)

$$\text{Accuracy} = \frac{TP + TN}{TP + TN + FP + FN}$$

- ¿Qué porcentaje de todas las predicciones son correctas?
- **NO usar con clases desbalanceadas** — un modelo que siempre dice "NO" puede tener 99% accuracy con 1% de positivos

```python
from sklearn.metrics import accuracy_score
acc = accuracy_score(y_test, y_pred)
print(f"Accuracy: {acc:.4f}")  # → 0.9234 = 92.34%
```

---

### Precision (Precisión)

$$\text{Precision} = \frac{TP}{TP + FP}$$

- De todos los que el modelo dijo "Positivo", ¿cuántos realmente lo son?
- **Alta precision = pocos falsos positivos**
- Importante cuando **un falso positivo es muy costoso**

> [!example] Cuándo importa precision
> **Detector de spam**: no quieres que emails importantes caigan en spam (falso positivo = email legítimo marcado como spam = muy malo)

---

### Recall (Sensibilidad / Cobertura)

$$\text{Recall} = \frac{TP}{TP + FN}$$

- De todos los que **realmente son** Positivos, ¿cuántos detectó el modelo?
- **Alto recall = pocos falsos negativos**
- Importante cuando **un falso negativo es muy costoso**

> [!example] Cuándo importa recall
> **Detector de cáncer**: no quieres que un paciente con cáncer sea clasificado como sano (falso negativo = cáncer no detectado = muy peligroso)

---

### F1-Score — El balance entre Precision y Recall

$$F_1 = 2 \cdot \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}$$

- Media armónica de Precision y Recall
- Valor entre 0 y 1. **1.0 = perfecto**
- Ideal cuando necesitas balancear ambas métricas

```python
from sklearn.metrics import precision_score, recall_score, f1_score, classification_report

precision = precision_score(y_test, y_pred)
recall    = recall_score(y_test, y_pred)
f1        = f1_score(y_test, y_pred)

# El reporte completo (lo más útil)
print(classification_report(y_test, y_pred, target_names=['No enfermo', 'Enfermo']))
```

**Salida típica:**
```
              precision    recall  f1-score   support

  No enfermo       0.95      0.98      0.96       190
     Enfermo       0.80      0.60      0.69        10

    accuracy                           0.94       200
   macro avg       0.88      0.79      0.83       200
weighted avg       0.94      0.94      0.94       200
```

---

### Curva ROC y AUC

La curva ROC muestra el tradeoff entre **True Positive Rate (Recall)** y **False Positive Rate** en distintos umbrales de decisión.

$$TPR = \frac{TP}{TP + FN} \quad FPR = \frac{FP}{FP + TN}$$

$$AUC = \text{Área bajo la curva ROC} \in [0.5, 1.0]$$

| AUC | Interpretación |
|-----|----------------|
| 1.0 | Modelo perfecto |
| 0.9 - 1.0 | Excelente |
| 0.8 - 0.9 | Muy bueno |
| 0.7 - 0.8 | Bueno |
| 0.6 - 0.7 | Regular |
| 0.5 | No mejor que azar (inútil) |

```python
from sklearn.metrics import roc_curve, auc

# Necesitas probabilidades, no solo clases
y_proba = modelo.predict_proba(X_test)[:, 1]  # probabilidad de clase positiva

fpr, tpr, thresholds = roc_curve(y_test, y_proba)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='steelblue', lw=2, label=f'ROC (AUC = {roc_auc:.3f})')
plt.plot([0, 1], [0, 1], 'k--', label='Azar (AUC = 0.5)')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate (Recall)')
plt.title('Curva ROC')
plt.legend()
plt.show()
```

---

## Métricas de Regresión

Para cuando el target es un número continuo:

| Métrica | Fórmula | Interpretación |
|---------|---------|----------------|
| **MAE** | $\frac{1}{n}\sum\|y_i - \hat{y}_i\|$ | Error promedio en las mismas unidades |
| **RMSE** | $\sqrt{\frac{1}{n}\sum(y_i - \hat{y}_i)^2}$ | Como MAE pero penaliza más los errores grandes |
| **R²** | $1 - \frac{\sum(y_i-\hat{y}_i)^2}{\sum(y_i-\bar{y})^2}$ | Proporción de varianza explicada. 1=perfecto |
| **MAPE** | $\frac{100}{n}\sum\|\frac{y_i-\hat{y}_i}{y_i}\|$ | Error relativo porcentual |

```python
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

mae  = mean_absolute_error(y_test, y_pred)
rmse = mean_squared_error(y_test, y_pred, squared=False)
r2   = r2_score(y_test, y_pred)

print(f"MAE:   {mae:.2f}  (error promedio en unidades del target)")
print(f"RMSE:  {rmse:.2f} (penaliza más los errores grandes)")
print(f"R²:    {r2:.4f}   (1.0 = perfecto)")
```

---

## Cross-Validation — Evaluación Robusta

```python
from sklearn.model_selection import cross_validate, StratifiedKFold

# Stratified para clasificación (mantiene proporción de clases en cada fold)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

cv_results = cross_validate(
    modelo,
    X, y,
    cv=skf,
    scoring=['accuracy', 'f1', 'roc_auc'],
    return_train_score=True
)

for metric in ['accuracy', 'f1', 'roc_auc']:
    test_score  = cv_results[f'test_{metric}']
    train_score = cv_results[f'train_{metric}']
    print(f"{metric}:")
    print(f"  Test:  {test_score.mean():.4f} ± {test_score.std():.4f}")
    print(f"  Train: {train_score.mean():.4f} ± {train_score.std():.4f}")
```

---

## ¿Qué métrica usar según el contexto?

| Situación | Métrica recomendada |
|-----------|---------------------|
| Clases balanceadas | Accuracy o F1 macro |
| Clases desbalanceadas | F1 weighted o AUC-ROC |
| Detectar enfermedades (FN muy costoso) | Recall |
| Filtrar spam (FP muy costoso) | Precision |
| Comparar modelos de forma general | AUC-ROC |
| Regresión: errores en mismas unidades | MAE |
| Regresión: penalizar errores grandes | RMSE |
| Regresión: varianza explicada | R² |

---

## 🔗 Relacionado

- [[algoritmos-distancias-ml]] — repo donde se evalúa KNN con estas métricas
- [[sentiment-analysis-app]] — análisis de sentimientos evaluado con F1 y accuracy
- [[08-clasificacion-regresion]] — los modelos que se evalúan con estas métricas
- [[06-flujo-de-trabajo-ml]] — el pipeline completo que incluye evaluación

---

## 📌 Resumen rápido

- **Accuracy**: % de predicciones correctas. No usar con clases desbalanceadas
- **Precision**: de los que dije "sí", ¿cuántos realmente son "sí"? → evitar FP
- **Recall**: de los que son "sí", ¿cuántos encontré? → evitar FN
- **F1**: balance de precision y recall. El más general
- **AUC-ROC**: qué tan bien separa el modelo las clases. 1.0 = perfecto
- **R²**: para regresión. 1.0 = explica toda la varianza. < 0 = peor que la media
- Usa **cross-validation** para evaluación confiable, no solo un split

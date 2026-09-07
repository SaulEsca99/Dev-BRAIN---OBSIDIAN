---
tags: [metricas, evaluacion, accuracy, precision, recall, f1, roc-auc, mae, rmse, r2, calibracion, ndcg, FID]
area: ml-clasico
tema: "Métricas y Evaluación de Modelos"
subtemas: [clasificacion, regresion, ranking, calibracion, metricas-generativas, matriz-confusion, ROC-AUC, PR-AUC]
related: [[fundamentos-ml], [modelos-supervisados], [modelos-no-supervisados], [paradigmas-avanzados]]
created: 2026-05-27
---

# Métricas y Evaluación de Modelos

> Una métrica es la brújula del ML. El error que optimizas durante el entrenamiento no siempre es el mismo que importa en el negocio. Elegir la métrica incorrecta puede llevar a modelos con 99% de "accuracy" que son completamente inútiles en producción. Esta nota explica las métricas fundamentales para clasificación, regresión, ranking y modelos generativos.

---

## Por Qué Importa la Métrica Correcta

Imagina un modelo de detección de cáncer. El dataset tiene 99% de casos negativos y 1% positivos. Un modelo que predice siempre "negativo" obtiene **99% de accuracy** — y jamás detectaría un solo cáncer. La accuracy no es la métrica correcta aquí.

La elección de la métrica debe responder: **¿qué tipo de error es más costoso?** ¿Falsos positivos (alarmas falsas) o falsos negativos (casos perdidos)?

---

## 1. Métricas de Clasificación

### La Matriz de Confusión

Todo lo que sigue se deriva de la **matriz de confusión**. Para clasificación binaria (positivo vs. negativo):

|  | Predicho Positivo | Predicho Negativo |
|:-|:-----------------:|:-----------------:|
| **Real Positivo** | TP (Verdadero Positivo) | FN (Falso Negativo) |
| **Real Negativo** | FP (Falso Positivo) | TN (Verdadero Negativo) |

- **TP**: detectamos un positivo real ✅
- **TN**: descartamos un negativo real ✅
- **FP**: error tipo I — alarma falsa (decimos positivo cuando es negativo)
- **FN**: error tipo II — caso perdido (decimos negativo cuando es positivo)

### Accuracy

$$\text{Accuracy} = \frac{TP + TN}{TP + TN + FP + FN}$$

**Cuándo funciona**: datasets balanceados donde todos los errores tienen el mismo costo.

**Cuándo falla**: datos desbalanceados (fraude, enfermedades raras) donde un modelo trivial que predice siempre la clase mayoritaria tiene alta accuracy pero nulo valor.

### Precision, Recall y F1

**Precision** (Valor Predictivo Positivo): de todo lo que predijimos como positivo, ¿qué fracción era realmente positiva? Mide la "pureza" de las alarmas.

$$\text{Precision} = \frac{TP}{TP + FP}$$

**Recall** (Sensibilidad / Tasa de Verdaderos Positivos): de todos los positivos reales, ¿qué fracción detectamos? Mide cuántos casos perdemos.

$$\text{Recall} = \frac{TP}{TP + FN}$$

**El tradeoff**: aumentar el recall generalmente reduce la precision y viceversa. Si bajamos el umbral de clasificación (clasificamos como positivo con menos certeza), detectamos más positivos (↑ recall) pero también más falsos positivos (↓ precision).

**F1 Score**: media armónica de precision y recall. La media armónica penaliza más cuando uno de los dos es muy bajo:

$$F_1 = 2 \cdot \frac{\text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$$

**F-beta**: si FN es más costoso que FP (ej. detección de cáncer), usar $F_\beta$ con $\beta > 1$ para dar más peso al recall:

$$F_\beta = (1 + \beta^2) \cdot \frac{\text{Precision} \cdot \text{Recall}}{\beta^2 \cdot \text{Precision} + \text{Recall}}$$

**Para multiclase**:
- **Macro**: calcula la métrica por clase y promedia con igual peso. Penaliza clases raras igual que comunes.
- **Weighted**: promedia ponderando por el número de muestras en cada clase.
- **Micro**: agrega TP, FP, FN de todas las clases y calcula una sola métrica.

```python
from sklearn.metrics import (classification_report, confusion_matrix,
                              precision_recall_fscore_support)
import seaborn as sns
import matplotlib.pyplot as plt

# Reporte completo
print(classification_report(y_test, y_pred,
                             target_names=['Negativo', 'Positivo']))

# Matriz de confusión normalizada
cm = confusion_matrix(y_test, y_pred, normalize='true')
sns.heatmap(cm, annot=True, fmt='.2%', cmap='Blues',
            xticklabels=['Pred Neg', 'Pred Pos'],
            yticklabels=['Real Neg', 'Real Pos'])
plt.title("Matriz de Confusión (normalizada)")

# Métricas individuales
p, r, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='binary')
print(f"Precision: {p:.4f} | Recall: {r:.4f} | F1: {f1:.4f}")
```

### ROC-AUC

La **curva ROC** (Receiver Operating Characteristic) grafica la Tasa de Verdaderos Positivos (recall) vs. la Tasa de Falsos Positivos a todos los umbrales posibles. El **AUC** (Area Under the Curve) resume la curva en un número:

- AUC = 1.0: clasificador perfecto
- AUC = 0.5: no mejor que el azar (clasificador aleatorio)
- AUC = 0.0: clasificador perfectamente invertido

**Interpretación**: AUC es la probabilidad de que, dado un par aleatorio (positivo, negativo), el modelo le asigne mayor score al positivo.

**Cuándo usar ROC-AUC**: cuando el dataset está relativamente balanceado y ambas clases importan por igual.

### PR-AUC

La **curva Precision-Recall** grafica precision vs. recall. El área bajo ella (PR-AUC) es más informativa que ROC-AUC cuando:
- El dataset está muy desbalanceado
- La clase positiva (minoritaria) es la que importa
- En detección de fraude, spam, enfermedades raras

ROC-AUC puede ser engañosamente alto en datos desbalanceados porque incluye TN (que son muchos) en su cálculo. PR-AUC no usa TN.

```python
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.metrics import roc_curve, precision_recall_curve

# Necesita probabilidades, no etiquetas
y_proba = modelo.predict_proba(X_test)[:, 1]

roc_auc = roc_auc_score(y_test, y_proba)
pr_auc  = average_precision_score(y_test, y_proba)   # PR-AUC
print(f"ROC-AUC: {roc_auc:.4f} | PR-AUC: {pr_auc:.4f}")

# Curvas
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

fpr, tpr, _ = roc_curve(y_test, y_proba)
ax1.plot(fpr, tpr, label=f'AUC={roc_auc:.3f}')
ax1.plot([0,1], [0,1], 'k--', label='Azar')
ax1.set(xlabel='FPR', ylabel='TPR', title='Curva ROC')
ax1.legend()

prec, rec, _ = precision_recall_curve(y_test, y_proba)
ax2.plot(rec, prec, label=f'PR-AUC={pr_auc:.3f}')
ax2.set(xlabel='Recall', ylabel='Precision', title='Curva PR')
ax2.legend()
plt.tight_layout()
```

---

## 2. Métricas de Regresión

Para problemas donde el target es un valor continuo (precio, temperatura, ingresos).

### MAE — Error Absoluto Medio

$$\text{MAE} = \frac{1}{n}\sum_{i=1}^n |y_i - \hat{y}_i|$$

- Unidades iguales al target (intuitivo: "el error promedio es de $X$ unidades")
- Robusto ante outliers — trata todos los errores por igual
- No penaliza extra los errores grandes

### MSE y RMSE — Error Cuadrático Medio

$$\text{MSE} = \frac{1}{n}\sum_{i=1}^n (y_i - \hat{y}_i)^2 \qquad \text{RMSE} = \sqrt{\text{MSE}}$$

- RMSE está en las mismas unidades que el target
- Penaliza fuertemente los errores grandes (al cuadrado)
- Si hay outliers en el target, MSE puede ser dominado por ellos
- RMSE > MAE siempre (excepto cuando son iguales). La diferencia indica cuánto impactan los outliers.

### R² — Coeficiente de Determinación

$$R^2 = 1 - \frac{\sum_i (y_i - \hat{y}_i)^2}{\sum_i (y_i - \bar{y})^2}$$

Mide qué fracción de la varianza del target explica el modelo:
- $R^2 = 1$: predicción perfecta
- $R^2 = 0$: el modelo no es mejor que predecir siempre la media
- $R^2 < 0$: el modelo es peor que predecir la media (ocurre si evalúas en un set diferente al de entrenamiento)

### MAPE — Error Porcentual Absoluto Medio

$$\text{MAPE} = \frac{100\%}{n}\sum_i \left|\frac{y_i - \hat{y}_i}{y_i}\right|$$

Útil cuando los errores relativos importan más que los absolutos (forecasting financiero, ventas). Problemas: undefined cuando $y_i = 0$ y asimétrico (penaliza más las subestimaciones).

```python
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

mae  = mean_absolute_error(y_test, y_pred)
mse  = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2   = r2_score(y_test, y_pred)
mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100

print(f"MAE:  {mae:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"R²:   {r2:.4f}")
print(f"MAPE: {mape:.2f}%")

# Residual plot — diagnóstico visual
residuos = y_test - y_pred
plt.scatter(y_pred, residuos, alpha=0.4)
plt.axhline(0, color='red', linestyle='--')
plt.xlabel("Predicción")
plt.ylabel("Residuo (real - predicho)")
plt.title("Residual Plot — debe ser aleatorio sin patrón")
```

---

## 3. Métricas de Ranking

Usadas en sistemas de recomendación y recuperación de información.

### NDCG — Normalized Discounted Cumulative Gain

Mide la calidad del ranking considerando que los primeros resultados son más importantes. Un resultado relevante en posición 1 vale más que en posición 10.

$$DCG@k = \sum_{i=1}^k \frac{rel_i}{\log_2(i+1)}$$

$$NDCG@k = \frac{DCG@k}{IDCG@k}$$

donde $IDCG$ es el DCG del ranking perfecto. $NDCG \in [0,1]$, con 1 siendo el ranking ideal.

### MAP — Mean Average Precision

Promedia la Average Precision sobre múltiples queries. AP penaliza cuando los elementos relevantes aparecen tarde en el ranking.

```python
from sklearn.metrics import ndcg_score
import numpy as np

# Suponer 3 queries con scores de relevancia reales y predichos
y_real = np.array([[3, 2, 3, 0, 1]])    # relevancia real
y_score = np.array([[0.9, 0.6, 0.8, 0.1, 0.4]])  # scores del modelo

print(f"NDCG@5: {ndcg_score(y_real, y_score):.4f}")
```

---

## 4. Calibración de Modelos

Un modelo está **calibrado** cuando sus probabilidades predichas reflejan la frecuencia real. Si el modelo dice "70% de probabilidad de lluvia" en 100 ocasiones distintas, debería llover en ~70 de ellas.

Un modelo con alta AUC puede estar pobremente calibrado — ordena bien los casos pero las probabilidades absolutas son incorrectas. Esto importa cuando las probabilidades se usan para tomar decisiones (ej. "aprobar crédito si P(pago) > 0.8").

**Platt Scaling**: ajusta una regresión logística sobre las salidas crudas del modelo para calibrarlas.

**Temperature Scaling**: escala los logits por una constante $T > 1$ (suaviza) o $T < 1$ (agudiza).

```python
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
import matplotlib.pyplot as plt

# Calibrar modelo existente
modelo_cal = CalibratedClassifierCV(modelo_base, method='sigmoid', cv=5)
modelo_cal.fit(X_train, y_train)

# Curva de calibración (reliability diagram)
prob_real, prob_pred = calibration_curve(y_test,
                                          modelo_cal.predict_proba(X_test)[:, 1],
                                          n_bins=10)
plt.plot(prob_pred, prob_real, marker='o', label='Calibrado')
plt.plot([0,1], [0,1], 'k--', label='Perfecto')
plt.xlabel("Probabilidad predicha")
plt.ylabel("Frecuencia real")
plt.title("Curva de Calibración")
plt.legend()
```

---

## 5. Métricas para Modelos Generativos

Para modelos que generan imágenes, texto o datos sintéticos, las métricas de clasificación/regresión no aplican.

### FID — Fréchet Inception Distance

Mide la distancia entre la distribución de imágenes reales y generadas usando las features extraídas por Inception-v3. Menor FID = imágenes más realistas y diversas.

$$\text{FID} = \|\mu_r - \mu_g\|^2 + \text{Tr}(\Sigma_r + \Sigma_g - 2(\Sigma_r \Sigma_g)^{1/2})$$

donde $\mu_r, \Sigma_r$ son la media y covarianza de las features de imágenes reales, y $\mu_g, \Sigma_g$ las de las generadas.

### IS — Inception Score

Mide dos cosas: (1) que las imágenes generadas sean reconocibles (alta confianza del clasificador) y (2) que sean diversas (muchas clases representadas). Alto IS = imágenes claras y variadas.

### CLIP Score

Mide alineación entre imagen y texto usando embeddings CLIP. Útil para modelos texto-a-imagen (Stable Diffusion, DALL-E).

---

## Resumen

| Tipo | Métrica | Úsala cuando |
|:-----|:--------|:------------|
| Clasificación | Accuracy | Dataset balanceado |
| Clasificación | F1 | Dataset desbalanceado, errores equivalentes |
| Clasificación | Recall | FN muy costosos (medicina, seguridad) |
| Clasificación | Precision | FP muy costosos (spam, alarmas) |
| Clasificación | ROC-AUC | Ranking de probabilidades, datos balanceados |
| Clasificación | PR-AUC | Datos muy desbalanceados |
| Regresión | MAE | Outliers, interpretabilidad |
| Regresión | RMSE | Penalizar errores grandes |
| Regresión | R² | Varianza explicada |
| Ranking | NDCG | Orden importa, relevancia gradual |
| Ranking | MAP | Orden importa, relevancia binaria |
| Generativos | FID | Calidad de imágenes generadas |

---

## Ejercicios

**C1.** Un modelo de fraude tiene 99.9% de accuracy pero 0% de recall en fraude. ¿Qué está haciendo el modelo? ¿Qué métrica usarías para detectar este problema?

**C2.** Explica el tradeoff precision-recall con un ejemplo concreto de detección de correo spam. ¿Cuándo priorizarías precision? ¿Cuándo recall?

**C3.** ¿Por qué un modelo puede tener alto ROC-AUC pero baja PR-AUC en datos desbalanceados? ¿Cuál reportarías a un cliente?

**P1.** Entrena un RandomForest y un XGBoost en el dataset `creditcard` (fraude). Compara: accuracy, F1, ROC-AUC, PR-AUC. ¿Cuál modelo elegirías? Justifica.

**P2.** Implementa una curva de calibración antes y después de aplicar Platt Scaling a un SVM. ¿Mejora la calibración? ¿Cambia el AUC?

---

## Ver también

- [[fundamentos-ml]] — cross-validation y cómo evaluar sin data leakage
- [[modelos-supervisados]] — los modelos que estas métricas evalúan
- [[preprocesamiento]] — datasets desbalanceados y su impacto en las métricas
- [[paradigmas-avanzados]] — métricas especiales para aprendizaje contrastivo y generativo

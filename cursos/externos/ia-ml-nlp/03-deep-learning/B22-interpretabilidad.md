---
tags: [interpretabilidad, SHAP, LIME, grad-cam, attention-viz, probing, xai, explicabilidad]
area: deep-learning
tema: "Interpretabilidad y Explicabilidad de Modelos"
subtemas: [SHAP, LIME, Grad-CAM, attention-visualization, probing, feature-importance, saliency-maps]
related: [[modelos-supervisados], [[cnn]], [[transformer]], [[metricas]]]
created: 2026-05-27
---

# Interpretabilidad y Explicabilidad de Modelos

> Un modelo que nadie entiende es un modelo que nadie confiará en producción. La interpretabilidad no es lujo — es requisito en medicina, finanzas, derecho y cualquier dominio donde las decisiones afectan personas. Entender por qué el modelo predice lo que predice permite detectar sesgos, depurar errores y construir confianza.

---

## Interpretabilidad vs. Explicabilidad

**Interpretabilidad**: la medida en que un humano puede predecir el comportamiento del modelo — "si cambio esta feature, ¿qué pasa con la predicción?"

**Explicabilidad**: la capacidad de articular en lenguaje humano por qué el modelo tomó una decisión específica para una instancia particular.

**Modelos interpretables por diseño**: regresión lineal (coeficientes), árboles de decisión (reglas si-entonces), KNN (vecinos más cercanos). La interpretabilidad suele venir a costa de capacidad.

**Modelos caja negra con explicación post-hoc**: redes neuronales profundas, XGBoost, Random Forest. Necesitan métodos adicionales para ser explicados.

---

## 1. SHAP — SHapley Additive exPlanations

### Intuición

SHAP asigna a cada feature una **contribución marginal** a la predicción del modelo para una instancia específica. Se basa en los **valores de Shapley** de la teoría de juegos cooperativos.

Para cada instancia, SHAP calcula cuánto contribuye cada feature $j$ comparando la predicción con todas las posibles coaliciones de features:

$$\phi_j = \sum_{S \subseteq F \setminus \{j\}} \frac{|S|!(|F|-|S|-1)!}{|F|!}\left[f(S \cup \{j\}) - f(S)\right]$$

donde $F$ es el conjunto de todas las features y $f(S)$ es la predicción del modelo usando solo las features en $S$.

**Propiedades garantizadas**:
- **Eficiencia**: la suma de todos los SHAP values = diferencia entre la predicción y el valor base (media de predicciones)
- **Simetría**: features con igual contribución reciben igual SHAP value
- **Linealidad**: SHAP values son aditivos
- **Nulidad**: features que no afectan la predicción reciben SHAP = 0

```python
import shap
import numpy as np

# Para modelos tree-based (XGBoost, RF) — exacto y rápido
explainer_tree = shap.TreeExplainer(xgb_modelo)
shap_values = explainer_tree.shap_values(X_test)

# Para cualquier modelo — aproximado
explainer_kernel = shap.KernelExplainer(modelo.predict, shap.sample(X_train, 100))
shap_values_k = explainer_kernel.shap_values(X_test[:50])

# Visualizaciones
# 1. Resumen: importancia global de features
shap.summary_plot(shap_values, X_test, feature_names=feature_names)

# 2. Force plot: explicar una predicción individual
shap.force_plot(explainer_tree.expected_value,
                shap_values[0],
                X_test[0],
                feature_names=feature_names)

# 3. Dependence plot: relación entre una feature y su SHAP value
shap.dependence_plot("edad", shap_values, X_test, feature_names=feature_names)

# 4. Importancia global (media del valor absoluto)
importancia = np.abs(shap_values).mean(axis=0)
feature_imp = dict(zip(feature_names, importancia))
print(sorted(feature_imp.items(), key=lambda x: -x[1])[:10])
```

---

## 2. LIME — Local Interpretable Model-agnostic Explanations

### Intuición

LIME explica predicciones individuales ajustando un **modelo simple e interpretable** (regresión lineal o árbol pequeño) en el vecindario local de la instancia a explicar.

El proceso:
1. Toma una instancia $\mathbf{x}$ a explicar
2. Genera muestras perturbadas en el vecindario de $\mathbf{x}$ (pequeñas variaciones de las features)
3. Obtiene predicciones del modelo caja negra para cada muestra perturbada
4. Ajusta una regresión lineal ponderada (más peso a muestras más cercanas a $\mathbf{x}$)
5. Los coeficientes de esa regresión lineal son la explicación local

**Ventajas**: funciona con cualquier modelo (model-agnostic), aplicable a tabular, texto e imágenes.

**Limitaciones**: la explicación es local — solo válida para esa instancia. Puede ser inestable (pequeñas perturbaciones dan explicaciones muy distintas).

```python
import lime
import lime.lime_tabular

# Crear explainer con datos de entrenamiento
explainer = lime.lime_tabular.LimeTabularExplainer(
    X_train,
    feature_names=feature_names,
    class_names=['Negativo', 'Positivo'],
    discretize_continuous=True
)

# Explicar una instancia
instancia = X_test[0]
exp = explainer.explain_instance(
    instancia,
    modelo.predict_proba,   # función de predicción del modelo
    num_features=10         # top 10 features más influyentes
)

# Mostrar explicación
exp.show_in_notebook()
for feature, peso in exp.as_list():
    print(f"  {feature}: {peso:+.4f}")
```

---

## 3. Grad-CAM — Para CNNs

**Gradient-weighted Class Activation Mapping** identifica qué regiones de la imagen activaron la predicción en una CNN, usando los gradientes de la clase predicha respecto a las activaciones de la última capa convolucional.

Para la clase $c$, el mapa de calor es:

$$L^c_{\text{Grad-CAM}} = \text{ReLU}\!\left(\sum_k \alpha_k^c A^k\right)$$

donde $A^k$ es el feature map del filtro $k$ y $\alpha_k^c = \frac{1}{Z}\sum_{i,j}\frac{\partial y^c}{\partial A^k_{ij}}$ es la importancia de ese filtro para la clase $c$.

La ReLU final retiene solo las activaciones con efecto positivo sobre la predicción.

```python
import torch
import torch.nn.functional as F
from torchvision import models
import numpy as np
import cv2

class GradCAM:
    def __init__(self, modelo, capa_objetivo):
        self.modelo = modelo
        self.activaciones = None
        self.gradientes   = None

        # Registrar hooks para capturar activaciones y gradientes
        capa_objetivo.register_forward_hook(self._guardar_activacion)
        capa_objetivo.register_backward_hook(self._guardar_gradiente)

    def _guardar_activacion(self, module, input, output):
        self.activaciones = output.detach()

    def _guardar_gradiente(self, module, grad_in, grad_out):
        self.gradientes = grad_out[0].detach()

    def generar_mapa(self, imagen, clase_idx=None):
        self.modelo.eval()
        salida = self.modelo(imagen)

        if clase_idx is None:
            clase_idx = salida.argmax(dim=1).item()

        self.modelo.zero_grad()
        salida[:, clase_idx].backward()   # gradientes de la clase objetivo

        # Pesos: media global de los gradientes por canal
        pesos = self.gradientes.mean(dim=(2, 3), keepdim=True)

        # Combinación ponderada de feature maps
        mapa = (pesos * self.activaciones).sum(dim=1).squeeze()
        mapa = F.relu(mapa)

        # Normalizar y redimensionar a tamaño de imagen
        mapa = (mapa - mapa.min()) / (mapa.max() - mapa.min() + 1e-8)
        return mapa.numpy()

# Uso
resnet = models.resnet50(weights='IMAGENET1K_V2')
grad_cam = GradCAM(resnet, resnet.layer4[-1])

imagen = torch.randn(1, 3, 224, 224)   # imagen preprocesada
mapa = grad_cam.generar_mapa(imagen)
```

---

## 4. Visualización de Atención en Transformers

En los Transformers, los pesos de atención ($\alpha_{ij}$) indican cuánto "atiende" el token $i$ al token $j$. Visualizarlos permite entender qué palabras el modelo considera más relacionadas.

```python
from transformers import BertModel, BertTokenizer
import torch
import matplotlib.pyplot as plt
import seaborn as sns

tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
modelo    = BertModel.from_pretrained('bert-base-uncased',
                                       output_attentions=True)

texto  = "El gato que perseguía al ratón era muy rápido"
tokens = tokenizer(texto, return_tensors='pt')

with torch.no_grad():
    outputs = modelo(**tokens)

# outputs.attentions: tupla de (n_capas,) tensores de (batch, heads, seq, seq)
atenciones = outputs.attentions   # 12 capas, 12 cabezas cada una

# Visualizar capa 11, cabeza 0
capa, cabeza = 11, 0
attn_matrix = atenciones[capa][0, cabeza].numpy()
token_labels = tokenizer.convert_ids_to_tokens(tokens['input_ids'][0])

plt.figure(figsize=(10, 8))
sns.heatmap(attn_matrix, xticklabels=token_labels, yticklabels=token_labels,
            cmap='Blues', vmin=0, vmax=1)
plt.title(f"Pesos de atención — Capa {capa+1}, Cabeza {cabeza+1}")
plt.tight_layout()
```

> [!warning] Atención ≠ Explicación
> Los pesos de atención muestran qué tokens se relacionan pero no necesariamente explican la predicción. Un token puede recibir mucha atención sin ser la causa de la predicción final.

---

## 5. Probing — ¿Qué Sabe el Modelo?

El **probing** (análisis de sondeo) evalúa si las representaciones internas de un modelo codifican propiedades lingüísticas o semánticas específicas.

Se toma un clasificador simple (regresión logística) y se entrena sobre las activaciones de una capa específica para predecir alguna propiedad (POS tag, profundidad de árbol sintáctico, NER). Si el clasificador funciona bien, la capa codifica esa propiedad.

```python
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import numpy as np

def probing(activaciones, etiquetas, nombre_propiedad):
    """Prueba si una capa codifica cierta propiedad."""
    from sklearn.model_selection import train_test_split
    X_tr, X_te, y_tr, y_te = train_test_split(
        activaciones, etiquetas, test_size=0.2, random_state=42
    )
    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_tr, y_tr)
    acc = accuracy_score(y_te, clf.predict(X_te))
    print(f"Probing '{nombre_propiedad}': accuracy = {acc:.4f}")
    return acc
```

---

## Resumen

| Método | Aplica a | Scope | Lo que explica |
|:-------|:---------|:-----:|:---------------|
| SHAP | Cualquier modelo | Global + Local | Contribución de cada feature |
| LIME | Cualquier modelo | Local | Aproximación lineal local |
| Grad-CAM | CNN | Local | Regiones de imagen relevantes |
| Attention Viz | Transformer | Local | Relaciones entre tokens |
| Probing | Cualquier red | Global | Propiedades codificadas por capas |

---

## Ejercicios

**C1.** SHAP garantiza que la suma de SHAP values = predicción − valor base. ¿Por qué esta propiedad (eficiencia) es importante para confiar en las explicaciones?

**C2.** LIME genera muestras perturbadas en el vecindario local. ¿Qué pasa si el vecindario está mal definido (ej. en datos de alta dimensión)?

**C3.** Grad-CAM solo muestra las regiones de la última capa convolucional. ¿Cómo podrías aplicar la misma idea a capas intermedias (Guided Grad-CAM)?

**P1.** Con un XGBoost entrenado sobre el dataset `titanic`: genera SHAP summary plot y force plot para 3 ejemplos (sobreviviente, no sobreviviente, caso límite). ¿Qué features dominan?

**P2.** Implementa Grad-CAM para ResNet50 y aplícalo a 5 imágenes de ImageNet. ¿Los mapas de calor resaltan regiones que tienen sentido para la clase predicha?

---

## Ver también

- [[modelos-supervisados]] — SHAP funciona con todos los modelos de ML clásico
- [[cnn]] — Grad-CAM requiere arquitecturas convolucionales con acceso a feature maps
- [[transformer]] — visualización de atención en BERT/GPT
- [[metricas]] — la interpretabilidad complementa las métricas de rendimiento

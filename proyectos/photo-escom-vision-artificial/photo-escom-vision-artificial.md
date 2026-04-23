---
tags: [vision-artificial, opencv, editor-imagenes, tkinter, python, proyecto-github]
lenguajes: [python]
github: "https://github.com/SaulEsca99/PhotoEscom-Artificial-Vision"
estado: completado
tipo: proyecto-academico
---

# PhotoEscom — Editor de Visión Artificial 📸

> Editor de imágenes avanzado construido con **Python + Tkinter**, diseñado como proyecto para el curso de **Visión Artificial** en ESCOM. Implementa desde cero los algoritmos vistos en clase.

---

## 🎯 Descripción

PhotoEscom va mucho más allá de un editor básico. Además de herramientas de edición estándar (rotar, filtros, brillo, zoom, historial), incluye un conjunto completo de **métodos de visión artificial implementados a mano**:

- Detección de bordes (Gradiente, Sobel, Prewitt, Roberts, Kirsch, Robinson, Frei‑Chen, Canny, LoG)
- Umbralización de Otsu (manual y OpenCV)
- Detección de esquinas (Harris manual y OpenCV)
- Esqueletonización (morfológica y Zhang-Suen)
- Análisis de perímetro (Chain Code, contornos, morfológico)
- Segmentación (Threshold, K-means, Watershed, Region Growing)
- Template Matching (SSD, NCC manual y OpenCV multi-escala)

---

## 🚀 Stack tecnológico

| Librería | Uso |
|---|---|
| `Tkinter` | Interfaz gráfica de escritorio |
| `Pillow (PIL)` | Carga, manipulación y formatos de imagen |
| `NumPy` | Operaciones matriciales (convoluciones, gradientes) |
| `SciPy` | Filtros gaussianos, ndimage |
| `OpenCV (cv2)` | Canny, Otsu, Watershed, Template Matching |
| `scikit-learn` | KMeans para segmentación por color |

```bash
pip install pillow numpy scipy opencv-python scikit-learn
```

---

## 📁 Estructura del proyecto

```
PhotoEscom-Artificial-Vision/
├── Photoescom.py            # Aplicación principal (GUI + orquestación)
├── vision_methods.py        # Detección de bordes, Otsu, Harris
├── skeleton_perimeter.py    # Esqueletonización y análisis de perímetro
├── segmentation_template.py # Segmentación y Template Matching
├── demo_examples.py         # Ejemplos de uso de los métodos
├── integration_guide.py     # Guía para integrar en otros proyectos
├── demo.png                 # Captura de la interfaz
└── requirements.txt
```

---

## 🖼️ Interfaz por pestañas

| Pestaña | Funcionalidad |
|---|---|
| **Herramientas básicas** | Cargar/guardar, deshacer/rehacer, zoom, restaurar original |
| **Transformar** | Rotación (±90°, slider libre), volteo H/V |
| **Ajustes** | Brillo, contraste, saturación, nitidez |
| **Filtros** | Escala de grises, sepia, invertir, desenfoque, detalle |
| **Detección de Bordes** | Gradiente, Sobel, Prewitt, Roberts, Kirsch, Robinson, Frei-Chen, Canny, LoG |
| **Otsu** | Binarización automática (manual y OpenCV) |
| **Harris** | Detección de esquinas (manual y OpenCV) |
| **Esqueleto** | Morfológico, modal y Zhang-Suen |
| **Perímetro** | Chain Code, contornos OpenCV, morfológico |
| **Segmentación** | Threshold, K-means clustering, Watershed, Region Growing |
| **Template** | Template matching SSD/NCC manual + OpenCV multi-escala |

---

## 🔬 Implementaciones destacadas

### Algoritmo de Canny (implementado desde cero)
1. Suavizado Gaussiano con σ configurable
2. Cálculo de gradiente con Sobel
3. **Supresión no máxima** — adelgaza los bordes a 1px
4. **Histéresis de doble umbral** — umbral bajo + alto

### Detección de esquinas Harris
$$R = \det(M) - k \cdot (\text{traza}(M))^2$$
donde $M$ es la matriz de estructura del gradiente local.

### Segmentación K-means
```python
from sklearn.cluster import KMeans
img_flat = img.reshape(-1, 3)
kmeans = KMeans(n_clusters=K).fit(img_flat)
segmented = kmeans.cluster_centers_[kmeans.labels_].reshape(img.shape).astype(np.uint8)
```

---

## 🚀 Cómo ejecutar

```bash
git clone https://github.com/SaulEsca99/PhotoEscom-Artificial-Vision.git
cd PhotoEscom-Artificial-Vision
pip install -r requirements.txt
python Photoescom.py
```

---

## 🎓 Conceptos aplicados

- Operadores de gradiente: primera y segunda derivada de intensidad
- Operadores de brújula (Kirsch, Robinson) — 8 direcciones
- Frei-Chen — base vectorial de 9 máscaras
- Laplaciano de la Gaussiana (LoG) y cruce por cero
- Morfología matemática (erosión, dilatación, gradiente morfológico)
- Algoritmo de Zhang-Suen para esqueletonización

---

## 🔗 Relacionado

- [[vision-artificial]] — Sem. 5 (materia base del proyecto)
- [[tracking-vision-artificial]] — siguiente proyecto del grupo de Computer Vision
- [[procesamiento-de-senales]] — Sem. 5 (filtros, convolución, FFT)
- [[python]] — Pillow, NumPy, SciPy, OpenCV, scikit-learn

## 📍 Repositorio

[github.com/SaulEsca99/PhotoEscom-Artificial-Vision](https://github.com/SaulEsca99/PhotoEscom-Artificial-Vision) · Python 3.10+ · Completado

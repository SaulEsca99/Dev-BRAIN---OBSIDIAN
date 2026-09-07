---
tags: [computer-vision, deteccion-objetos, yolo, detr, rcnn, fundamentos-cv]
area: computer-vision
tema: "Detección de Objetos"
subtemas: [R-CNN, Fast-RCNN, Faster-RCNN, YOLO, SSD, DETR, anchor-boxes, NMS, mAP]
related: [[B18-cnn], [B27-transformer], [B36-segmentacion]]
created: 2026-09-06
---

# Detección de Objetos

> Clasificar una imagen es decir "hay un gato". Detectar objetos es decir "hay un gato en las coordenadas (145, 230, 320, 410) y un perro en (50, 80, 200, 300)". Es un problema fundamentalmente más difícil: el modelo debe decidir cuántos objetos hay, dónde están y qué son — todo al mismo tiempo. Esta nota explica los algoritmos que resolvieron este problema.

---

## 6.1 El Problema de la Detección

### Entrada y salida

- **Entrada**: imagen $\mathbf{I} \in \mathbb{R}^{H \times W \times 3}$
- **Salida**: conjunto de predicciones $\{(c_i, b_i)\}$ donde:
  - $c_i \in \{1, \ldots, C\}$ — clase del objeto $i$
  - $b_i = (x, y, w, h)$ — bounding box: centro $(x,y)$, ancho $w$, alto $h$

### Por qué la clasificación no es suficiente

Una CNN clasificadora aplica una cabeza lineal sobre el vector global de features. Para detección necesitamos:
1. Predecir **múltiples objetos** de distintas clases
2. Predecir su **localización espacial** (coordenadas)
3. Manejar **número variable** de objetos por imagen
4. Funcionar con **distintas escalas** (objeto pequeño vs. grande)

---

## 6.2 Evolución: R-CNN → Fast R-CNN → Faster R-CNN

### R-CNN (Girshick et al., 2014) — El origen

```
Imagen → Selective Search (2000 proposals) → [Para cada proposal]
         Warp a 227×227 → CNN → SVM → Regresión de bbox
```

**Problema**: 2000 forward passes por imagen → 47 segundos por imagen.

### Fast R-CNN (2015)

```
Imagen → CNN (una sola vez) → Feature Map
         + Selective Search → ROI Pooling → Clasificador
```

ROI Pooling extrae features de la región de interés directamente del feature map. **Velocidad**: 2.3s/imagen.

### Faster R-CNN (2015) — El estándar clásico

```
Imagen → Backbone CNN → Feature Map
                      ↓
              Region Proposal Network (RPN)
                      ↓
              ROI Align → Clasificador + Regresión bbox
```

El **RPN** reemplaza Selective Search con una red neuronal que propone regiones directamente. **Velocidad**: 0.2s/imagen.

```python
import torch
import torch.nn as nn
import torchvision

# Faster R-CNN preentrenado en COCO (80 clases)
modelo = torchvision.models.detection.fasterrcnn_resnet50_fpn(
    weights=torchvision.models.detection.FasterRCNN_ResNet50_FPN_Weights.DEFAULT
)
modelo.eval()

# Inferencia
from torchvision.transforms import functional as F
from PIL import Image
import numpy as np

def detectar_objetos(imagen_path: str, umbral_confianza: float = 0.7):
    """Detecta objetos en una imagen usando Faster R-CNN."""
    
    # Cargar y transformar
    img = Image.open(imagen_path).convert("RGB")
    tensor = F.to_tensor(img)
    
    with torch.no_grad():
        predicciones = modelo([tensor])[0]
    
    # COCO class names (primeras 20)
    clases_coco = [
        '__background__', 'person', 'bicycle', 'car', 'motorcycle',
        'airplane', 'bus', 'train', 'truck', 'boat', 'traffic light',
        'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird',
        'cat', 'dog', 'horse', 'sheep', 'cow'
    ]
    
    resultados = []
    for bbox, label, score in zip(predicciones['boxes'],
                                   predicciones['labels'],
                                   predicciones['scores']):
        if score > umbral_confianza:
            clase = clases_coco[label.item()] if label < len(clases_coco) else f"class_{label}"
            resultados.append({
                'clase': clase,
                'confianza': round(score.item(), 3),
                'bbox': bbox.tolist()  # [x1, y1, x2, y2]
            })
    
    return resultados

print("Faster R-CNN listo. Uso:")
print("  resultados = detectar_objetos('mi_imagen.jpg')")
print("  for r in resultados:")
print("      print(f\"{r['clase']}: {r['confianza']:.2%} en {r['bbox']}\")")
```

---

## 6.3 YOLO — You Only Look Once

Faster R-CNN es un **detector de dos etapas**: propone regiones y luego las clasifica. YOLO es un **detector de una etapa**: predice boxes y clases en un solo forward pass.

### Idea central de YOLO

Divide la imagen en una cuadrícula $S \times S$ (ej. 7×7). Cada celda predice simultáneamente:
- $B$ bounding boxes con coordenadas $(x, y, w, h)$ y confianza
- $C$ probabilidades de clase

El tensor de salida es $S \times S \times (B \times 5 + C)$.

### Evolución de YOLO

| Versión | Año | FPS | mAP COCO | Innovación |
|:--------|:----|:---:|:--------:|:----------|
| YOLOv1 | 2016 | 45 | — | Primera versión — una sola pasada |
| YOLOv3 | 2018 | 30 | 33.0 | Multi-escala (3 resoluciones), DarkNet-53 |
| YOLOv5 | 2020 | 140 | 48.2 | PyTorch, auto-anchor, data augmentation |
| YOLOv8 | 2023 | 150+ | 53.9 | Arquitectura anchor-free, cabeza desacoplada |
| YOLOv9 | 2024 | — | 55.6 | GELAN, Programmable Gradient Information |

```python
# YOLOv8 con ultralytics (pip install ultralytics)
from ultralytics import YOLO

def detectar_yolo(imagen_path: str, modelo_size: str = 'n'):
    """
    Detecta objetos con YOLOv8.
    modelo_size: 'n'(ano), 's'(mall), 'm'(edium), 'l'(arge), 'x'(large)
    """
    modelo = YOLO(f'yolov8{modelo_size}.pt')  # descarga automática
    
    resultados = modelo(imagen_path, conf=0.25, iou=0.45)
    
    for r in resultados:
        for box in r.boxes:
            clase      = modelo.names[int(box.cls)]
            confianza  = float(box.conf)
            x1,y1,x2,y2 = box.xyxy[0].tolist()
            print(f"{clase:<15} conf={confianza:.2%}  bbox=[{x1:.0f},{y1:.0f},{x2:.0f},{y2:.0f}]")
    
    return resultados

print("YOLOv8 — Uso:")
print("  resultados = detectar_yolo('imagen.jpg', modelo_size='s')")
```

### Non-Maximum Suppression (NMS)

Tanto Faster R-CNN como YOLO generan múltiples boxes para el mismo objeto. NMS elimina los redundantes:

```python
import torch

def nms(boxes: torch.Tensor, scores: torch.Tensor, iou_threshold: float = 0.45):
    """
    Non-Maximum Suppression.
    
    Algoritmo:
    1. Ordenar boxes por confianza (mayor a menor)
    2. Tomar el box con mayor confianza → agregar a resultados
    3. Eliminar todos los boxes con IoU > umbral respecto al seleccionado
    4. Repetir hasta que no queden boxes
    """
    x1 = boxes[:, 0]; y1 = boxes[:, 1]
    x2 = boxes[:, 2]; y2 = boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    
    orden  = scores.argsort(descending=True)
    keep   = []
    
    while len(orden) > 0:
        idx = orden[0].item()
        keep.append(idx)
        
        if len(orden) == 1:
            break
        
        # Calcular IoU entre el box seleccionado y el resto
        otros = orden[1:]
        
        inter_x1 = torch.max(x1[idx], x1[otros])
        inter_y1 = torch.max(y1[idx], y1[otros])
        inter_x2 = torch.min(x2[idx], x2[otros])
        inter_y2 = torch.min(y2[idx], y2[otros])
        
        inter_w = torch.clamp(inter_x2 - inter_x1, min=0)
        inter_h = torch.clamp(inter_y2 - inter_y1, min=0)
        inter   = inter_w * inter_h
        
        union = areas[idx] + areas[otros] - inter
        iou   = inter / (union + 1e-6)
        
        # Conservar solo los boxes con IoU bajo (no superpuestos)
        orden = otros[iou <= iou_threshold]
    
    return keep

# Ejemplo
boxes_ejemplo = torch.tensor([
    [100, 100, 200, 200],  # box A
    [110, 105, 210, 205],  # box B (muy similar a A)
    [300, 300, 400, 400],  # box C (diferente región)
], dtype=torch.float)

scores_ejemplo = torch.tensor([0.95, 0.88, 0.72])

indices_keep = nms(boxes_ejemplo, scores_ejemplo, iou_threshold=0.5)
print("Boxes después de NMS:", indices_keep)
print("Boxes eliminados:", [i for i in range(len(boxes_ejemplo)) if i not in indices_keep])
```

---

## 6.4 DETR — Detection Transformer

**DETR** (Carion et al., 2020) elimina anchor boxes y NMS con un Transformer:

```
Imagen → CNN Backbone → Feature Map (aplanado)
       → Transformer Encoder → Transformer Decoder (con N query embeddings)
       → N predicciones simultáneas (clase + bbox)
```

El Transformer Decoder usa **N object queries** fijos que "atienden" al feature map. Cada query aprende a detectar un tipo de objeto. Las N predicciones se asignan a los objetos reales con **Hungarian matching** (asignación óptima).

```python
import torch
import torchvision.transforms as T
from PIL import Image

# DETR preentrenado
modelo_detr = torch.hub.load('facebookresearch/detr:main', 'detr_resnet50',
                               pretrained=True)
modelo_detr.eval()

transform = T.Compose([
    T.Resize(800),
    T.ToTensor(),
    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

COCO_CLASES = [
    'N/A', 'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus',
    'train', 'truck', 'boat', 'traffic light', 'fire hydrant', 'N/A',
    'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse',
    'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe'
]

def detectar_detr(imagen_path: str, umbral: float = 0.7):
    img = Image.open(imagen_path).convert('RGB')
    tensor = transform(img).unsqueeze(0)
    
    with torch.no_grad():
        outputs = modelo_detr(tensor)
    
    probas = outputs['pred_logits'].softmax(-1)[0, :, :-1]
    keep   = probas.max(-1).values > umbral
    
    for p, b in zip(probas[keep], outputs['pred_boxes'][0][keep]):
        clase = COCO_CLASES[p.argmax()]
        conf  = p.max().item()
        print(f"{clase}: {conf:.2%} en box relativo {b.tolist()}")

print("DETR listo. Ventajas: sin NMS, sin anchors, arquitectura end-to-end")
```

---

## 6.5 mAP — Mean Average Precision

La métrica estándar para detectores de objetos:

$$\text{mAP} = \frac{1}{C} \sum_{c=1}^{C} \text{AP}_c$$

donde $\text{AP}_c$ es el área bajo la curva Precision-Recall para la clase $c$.

```python
def calcular_iou(box1, box2):
    """IoU entre dos boxes [x1, y1, x2, y2]."""
    xi1 = max(box1[0], box2[0]); yi1 = max(box1[1], box2[1])
    xi2 = min(box1[2], box2[2]); yi2 = min(box1[3], box2[3])
    
    inter = max(0, xi2-xi1) * max(0, yi2-yi1)
    area1 = (box1[2]-box1[0]) * (box1[3]-box1[1])
    area2 = (box2[2]-box2[0]) * (box2[3]-box2[1])
    union = area1 + area2 - inter
    
    return inter / (union + 1e-6)

def calcular_ap(predicciones, ground_truths, iou_threshold=0.5):
    """
    Calcula Average Precision para una clase.
    predicciones: lista de (confianza, box)
    ground_truths: lista de boxes reales
    """
    # Ordenar por confianza descendente
    predicciones = sorted(predicciones, key=lambda x: x[0], reverse=True)
    
    tp = []; fp = []
    matched = set()
    
    for conf, pred_box in predicciones:
        mejor_iou = 0; mejor_gt = -1
        
        for i, gt_box in enumerate(ground_truths):
            if i in matched:
                continue
            iou = calcular_iou(pred_box, gt_box)
            if iou > mejor_iou:
                mejor_iou = iou
                mejor_gt  = i
        
        if mejor_iou >= iou_threshold and mejor_gt not in matched:
            tp.append(1); fp.append(0)
            matched.add(mejor_gt)
        else:
            tp.append(0); fp.append(1)
    
    # Curva Precision-Recall
    tp_cum = [sum(tp[:i+1]) for i in range(len(tp))]
    fp_cum = [sum(fp[:i+1]) for i in range(len(fp))]
    
    precisions = [tp_cum[i]/(tp_cum[i]+fp_cum[i]) for i in range(len(tp))]
    recalls    = [tp_cum[i]/len(ground_truths) for i in range(len(tp))]
    
    # AP = área bajo curva P-R (interpolación de 11 puntos)
    ap = 0
    for thr in [i/10 for i in range(11)]:
        p_at_r = [p for p, r in zip(precisions, recalls) if r >= thr]
        ap += max(p_at_r) / 11 if p_at_r else 0
    
    return ap

# Ejemplo
preds = [(0.9, [50, 50, 150, 150]), (0.7, [200, 200, 300, 300]),
         (0.5, [60, 60, 140, 140])]
gts   = [[55, 55, 145, 145], [205, 205, 295, 295]]

ap = calcular_ap(preds, gts, iou_threshold=0.5)
print(f"AP@0.5 para esta clase: {ap:.3f}")
```

---

## Resumen

| Algoritmo | Etapas | Velocidad | mAP | Cuándo usar |
|:----------|:------:|:---------:|:---:|:------------|
| Faster R-CNN | 2 | ~5 FPS | Alta | Alta precisión, sin restricción de tiempo |
| YOLOv8s | 1 | 150 FPS | Alta | Tiempo real, video, robotics |
| DETR | 1 | ~28 FPS | Alta | Escenas complejas, sin anchors |
| SSD | 1 | ~50 FPS | Media | Balance velocidad/precisión |

---

## Ejercicios

**C1.** ¿Por qué YOLO divide la imagen en una cuadrícula para detectar objetos? ¿Qué problema tiene esta estrategia con objetos muy pequeños o muy grandes?

**C2.** NMS elimina boxes con IoU alto. ¿Qué sucede en una escena con muchas personas juntas (multitud)? ¿Cómo el Soft-NMS intenta mitigar este problema?

**C3.** DETR usa Hungarian matching durante el entrenamiento. ¿Por qué es necesario este tipo de asignación? ¿Qué pasaría si se usara una asignación arbitraria entre predicciones y ground truths?

**P1.** Usa `torchvision.models.detection.fasterrcnn_resnet50_fpn` para detectar objetos en 5 imágenes tuyas. Visualiza los bounding boxes y calcula la confianza promedio por clase.

**P2.** Implementa IoU desde cero y verifica que coincide con `torchvision.ops.box_iou`. Luego implementa NMS y compara con `torchvision.ops.nms`.

---

## Ver también

- [[B18-cnn]] — CNNs: el backbone de todos los detectores
- [[B36-segmentacion]] — segmentación semántica e instancias
- [[B27-transformer]] — Transformer: base de DETR

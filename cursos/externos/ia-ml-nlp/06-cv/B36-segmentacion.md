---
tags: [segmentacion, semantica, instancias, panoptica, mask-rcnn, SAM, deeplab, unet]
area: computer-vision
tema: "Segmentación de Imágenes"
subtemas: [segmentacion-semantica, segmentacion-instancias, panoptica, UNet, DeepLab, Mask-RCNN, SAM]
related: [[B35-deteccion-objetos], [B18-cnn], [B37-vision-3d]]
created: 2026-09-06
---

# Segmentación de Imágenes

> La detección de objetos dice "hay un gato en esta región". La segmentación dice "estos píxeles exactos pertenecen al gato". Asignar una clase a cada píxel — no a una región rectangular — es un problema fundamentalmente más difícil que requiere combinar información local (texturas, bordes) con contexto global (qué objeto es). Esta nota cubre las tres modalidades de segmentación y sus arquitecturas.

---

## 6.6 Tres Tipos de Segmentación

```
IMAGEN ORIGINAL          SEMÁNTICA               INSTANCIAS             PANÓPTICA
┌─────────────┐      ┌─────────────┐         ┌─────────────┐        ┌─────────────┐
│  🐱  🐱  🌿 │  →  │  A  A  B   │    →    │  1  2  B   │   →    │  1  2  B   │
│  🌿  🌿  🌿 │     │  B  B  B   │         │  B  B  B   │        │  B  B  B   │
└─────────────┘      └─────────────┘         └─────────────┘        └─────────────┘
                   Gato=A, Fondo=B       Gato1=1, Gato2=2,      Semántica + Instancias
                   (misma clase=         Fondo=B                  (objetos contables
                    mismo color)         (distingue instancias)    + fondo semántico)
```

| Tipo | Granularidad | Distingue instancias | Aplicación |
|:-----|:------------|:--------------------:|:-----------|
| **Semántica** | Por clase de píxel | ❌ | Conducción autónoma (road, sky, car) |
| **Instancias** | Por objeto individual | ✅ | Conteo de objetos, análisis médico |
| **Panóptica** | Semántica + Instancias | ✅ | Comprensión completa de escena |

---

## 6.7 UNet — El Estándar en Segmentación Semántica

### Arquitectura Encoder-Decoder con Skip Connections

UNet (Ronneberger et al., 2015) fue diseñada para segmentación médica. Su arquitectura en "U" tiene dos ramas:

- **Encoder (contraction path)**: capas convolucionales + max pooling → reduce resolución, aumenta canales → captura contexto semántico
- **Decoder (expansion path)**: upsampling + convoluciones → aumenta resolución → recupera detalles espaciales
- **Skip connections**: conectan cada nivel del encoder con el decoder correspondiente → preservan información de alta frecuencia (bordes, texturas)

```
Encoder:                    Decoder:
[H×W×1]   → Conv → [H×W×64]  ←─────────────── concatenar
               ↓ MaxPool                              ↑
          [H/2×W/2×64] → Conv → [H/2×W/2×128] ←── concat
               ↓ MaxPool                              ↑
          [H/4×W/4×128] → Conv → [H/4×W/4×256] ← concat
               ↓ MaxPool                              ↑
          [H/8×W/8×256] → Conv → Bottleneck → Upsample
```

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class DobleConv(nn.Module):
    """Dos capas Conv3×3 + BatchNorm + ReLU (bloque básico de UNet)."""
    
    def __init__(self, ch_in, ch_out):
        super().__init__()
        self.bloque = nn.Sequential(
            nn.Conv2d(ch_in, ch_out, 3, padding=1, bias=False),
            nn.BatchNorm2d(ch_out),
            nn.ReLU(inplace=True),
            nn.Conv2d(ch_out, ch_out, 3, padding=1, bias=False),
            nn.BatchNorm2d(ch_out),
            nn.ReLU(inplace=True),
        )
    
    def forward(self, x):
        return self.bloque(x)


class UNet(nn.Module):
    """
    UNet clásico para segmentación semántica.
    
    Características:
    - Encoder: 4 niveles de downsampling con MaxPool
    - Decoder: 4 niveles de upsampling con skip connections
    - Cabeza: conv 1×1 para mapear a n_clases
    """
    
    def __init__(self, ch_entrada=3, n_clases=2, features=[64, 128, 256, 512]):
        super().__init__()
        
        # Encoder
        self.encoder = nn.ModuleList()
        self.pool    = nn.MaxPool2d(2, 2)
        
        ch = ch_entrada
        for f in features:
            self.encoder.append(DobleConv(ch, f))
            ch = f
        
        # Bottleneck
        self.bottleneck = DobleConv(features[-1], features[-1] * 2)
        
        # Decoder
        self.decoder_up   = nn.ModuleList()
        self.decoder_conv = nn.ModuleList()
        
        for f in reversed(features):
            self.decoder_up.append(
                nn.ConvTranspose2d(f * 2, f, kernel_size=2, stride=2)
            )
            self.decoder_conv.append(DobleConv(f * 2, f))  # f*2 por skip connection
        
        # Cabeza de clasificación
        self.cabeza = nn.Conv2d(features[0], n_clases, kernel_size=1)
    
    def forward(self, x):
        # Encoder: guardar activaciones para skip connections
        skip_conns = []
        
        for enc in self.encoder:
            x = enc(x)
            skip_conns.append(x)
            x = self.pool(x)
        
        # Bottleneck
        x = self.bottleneck(x)
        
        # Decoder: concatenar con skip connections
        for up, conv, skip in zip(self.decoder_up, self.decoder_conv,
                                   reversed(skip_conns)):
            x = up(x)
            
            # Ajustar tamaño si hay diferencia de 1-2 píxeles (padding)
            if x.shape != skip.shape:
                x = F.interpolate(x, size=skip.shape[2:])
            
            x = torch.cat([skip, x], dim=1)
            x = conv(x)
        
        return self.cabeza(x)
    
    def contar_params(self):
        n = sum(p.numel() for p in self.parameters())
        return f"{n:,} ({n/1e6:.1f}M)"


# Verificar arquitectura
modelo = UNet(ch_entrada=3, n_clases=21)  # 21 clases VOC
x      = torch.randn(2, 3, 256, 256)
y      = modelo(x)
print(f"Input:  {x.shape}")
print(f"Output: {y.shape}")        # (2, 21, 256, 256)
print(f"Params: {modelo.contar_params()}")

# Mapa de segmentación predicho
pred_mask = y.argmax(dim=1)        # (2, 256, 256) — clase por píxel
print(f"Máscara predicha: {pred_mask.shape}")
```

### Pérdida de Segmentación

```python
# La segmentación semántica usa Cross-Entropy píxel a píxel
criterion = nn.CrossEntropyLoss(
    weight=None,        # puede darse peso por clase para clases desbalanceadas
    ignore_index=255,   # ignorar píxeles etiquetados como 255 (borde, no etiquetado)
)

# Ejemplo con clases desbalanceadas (común en segmentación médica)
class_weights = torch.tensor([0.3, 2.0, 1.5])  # fondo, objeto, borde
criterion_w   = nn.CrossEntropyLoss(weight=class_weights)

# Dice Loss — alternativa popular en segmentación médica
class DiceLoss(nn.Module):
    """
    Dice Loss = 1 - Dice Coefficient.
    
    Mejor que CE cuando las clases están muy desbalanceadas
    (ej. tumor pequeño vs. fondo enorme en imagen médica).
    
    Dice = 2 * |A ∩ B| / (|A| + |B|)
    """
    def __init__(self, smooth=1e-6):
        super().__init__()
        self.smooth = smooth
    
    def forward(self, logits, targets):
        probs = torch.softmax(logits, dim=1)
        
        # One-hot encode de targets
        n_clases = logits.shape[1]
        targets_oh = F.one_hot(targets, n_clases).permute(0,3,1,2).float()
        
        # Dice por clase
        intersection = (probs * targets_oh).sum(dim=(2,3))
        union        = probs.sum(dim=(2,3)) + targets_oh.sum(dim=(2,3))
        
        dice_por_clase = (2 * intersection + self.smooth) / (union + self.smooth)
        return 1 - dice_por_clase.mean()


# Pérdida combinada (Focal + Dice es el estándar actual en segmentación médica)
class PerdidaSegmentacion(nn.Module):
    def __init__(self, peso_dice=0.5, peso_ce=0.5):
        super().__init__()
        self.dice  = DiceLoss()
        self.ce    = nn.CrossEntropyLoss()
        self.w_d   = peso_dice
        self.w_ce  = peso_ce
    
    def forward(self, logits, targets):
        return self.w_d * self.dice(logits, targets) + self.w_ce * self.ce(logits, targets)
```

---

## 6.8 Mask R-CNN — Segmentación de Instancias

Mask R-CNN (He et al., 2017) extiende Faster R-CNN añadiendo una **cabeza de máscara** que predice la máscara binaria para cada instancia:

```
Imagen → Backbone + FPN → RPN → ROI Align
                                    ↓
                         ┌──────────┤
                         ↓          ↓          ↓
                     Clase      BBox Reg    Máscara 28×28
```

La cabeza de máscara predice una máscara binaria de 28×28 para cada objeto detectado — independientemente para cada clase.

```python
# Mask R-CNN preentrenado en COCO
modelo_mask = torchvision.models.detection.maskrcnn_resnet50_fpn(
    weights=torchvision.models.detection.MaskRCNN_ResNet50_FPN_Weights.DEFAULT
)
modelo_mask.eval()

def segmentar_instancias(imagen_path: str, umbral: float = 0.7):
    """Segmenta instancias individuales con Mask R-CNN."""
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    import numpy as np
    
    img    = Image.open(imagen_path).convert("RGB")
    tensor = F.to_tensor(img)
    
    with torch.no_grad():
        preds = modelo_mask([tensor])[0]
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    axes[0].imshow(img); axes[0].set_title('Original')
    axes[1].imshow(img)
    
    colores = plt.cm.Set3(np.linspace(0, 1, 20))
    
    for i, (mask, label, score) in enumerate(
            zip(preds['masks'], preds['labels'], preds['scores'])):
        if score < umbral:
            continue
        
        # Superponer máscara
        mascara_bin = (mask[0] > 0.5).numpy()
        color       = colores[i % 20]
        overlay     = np.zeros((*mascara_bin.shape, 4))
        overlay[mascara_bin] = [*color[:3], 0.5]
        axes[1].imshow(overlay)
        
        print(f"Instancia {i+1}: clase={label.item()}, conf={score:.2%}, "
              f"píxeles={mascara_bin.sum()}")
    
    axes[1].set_title('Segmentación de Instancias')
    plt.tight_layout(); plt.show()

print("Mask R-CNN listo. Uso:")
print("  segmentar_instancias('imagen.jpg')")
```

---

## 6.9 SAM — Segment Anything Model

**SAM** (Kirillov et al., Meta 2023) es el modelo más influyente en segmentación reciente: puede segmentar cualquier objeto en cualquier imagen con mínima indicación del usuario.

### Arquitectura de SAM

```
Imagen → Image Encoder (ViT-H) → Image Embedding (256×64×64)
                                          ↓
Prompt (punto/box/texto) → Prompt Encoder → Prompt Embedding
                                          ↓
                               Mask Decoder → 3 máscaras candidatas + scores
```

- **Image Encoder**: Vision Transformer (ViT-H) — procesa la imagen una sola vez
- **Prompt Encoder**: codifica puntos, boxes o texto como embeddings
- **Mask Decoder**: Transformer ligero que genera 3 opciones de máscara (whole/part/subpart)

```python
# SAM con segment-anything (pip install segment-anything)
# Requiere descargar checkpoint: sam_vit_h_4b8939.pth

from segment_anything import sam_model_registry, SamPredictor
import numpy as np

def segmentar_con_sam(imagen_path: str,
                       checkpoint_path: str = "sam_vit_h_4b8939.pth"):
    """
    Segmenta un objeto usando SAM con un punto como prompt.
    """
    import cv2
    
    # Cargar SAM
    sam    = sam_model_registry["vit_h"](checkpoint=checkpoint_path)
    predictor = SamPredictor(sam)
    
    # Cargar imagen
    imagen = cv2.imread(imagen_path)
    imagen = cv2.cvtColor(imagen, cv2.COLOR_BGR2RGB)
    predictor.set_image(imagen)
    
    # Prompt: punto en el centro de la imagen
    H, W = imagen.shape[:2]
    punto   = np.array([[W//2, H//2]])   # coordenada del objeto a segmentar
    etiqueta = np.array([1])             # 1 = foreground, 0 = background
    
    mascaras, scores, logits = predictor.predict(
        point_coords=punto,
        point_labels=etiqueta,
        multimask_output=True,          # 3 opciones de máscara
    )
    
    # La mejor máscara
    mejor_idx   = scores.argmax()
    mejor_mask  = mascaras[mejor_idx]
    mejor_score = scores[mejor_idx]
    
    print(f"Máscara predicha: {mejor_mask.shape}, score={mejor_score:.3f}")
    print(f"Píxeles segmentados: {mejor_mask.sum():,} de {H*W:,} total")
    
    return mascaras, scores

print("SAM — Capacidades:")
print("  - Segmentar CUALQUIER objeto con un punto/box/texto como prompt")
print("  - Zero-shot: funciona sin fine-tuning en nuevos dominios")
print("  - Modelo: ViT-H preentrenado en SA-1B (11M imágenes, 1.1B máscaras)")
```

---

## 6.10 Métricas de Segmentación

```python
import numpy as np

def metricas_segmentacion(pred: np.ndarray, gt: np.ndarray, n_clases: int):
    """
    Calcula métricas estándar de segmentación semántica.
    
    pred, gt: arrays (H, W) con clase por píxel
    """
    metricas = {}
    
    # Pixel Accuracy: fracción de píxeles correctamente clasificados
    metricas['pixel_acc'] = (pred == gt).mean()
    
    # IoU por clase y mIoU
    ious = []
    for c in range(n_clases):
        intersection = ((pred == c) & (gt == c)).sum()
        union        = ((pred == c) | (gt == c)).sum()
        
        if union == 0:
            continue  # clase no presente en esta imagen
        ious.append(intersection / union)
    
    metricas['miou']     = np.mean(ious)
    metricas['iou_class'] = ious
    
    # Dice (= F1 por clase, útil en segmentación médica)
    dices = []
    for c in range(n_clases):
        tp = ((pred == c) & (gt == c)).sum()
        fp = ((pred == c) & (gt != c)).sum()
        fn = ((pred != c) & (gt == c)).sum()
        denom = 2*tp + fp + fn
        dices.append((2*tp) / denom if denom > 0 else 0)
    
    metricas['mean_dice'] = np.mean(dices)
    
    return metricas


# Ejemplo con predicción y GT sintéticos
np.random.seed(42)
H, W, C = 64, 64, 4
gt   = np.random.randint(0, C, (H, W))
pred = gt.copy()
# Añadir errores en ~20% de los píxeles
errores = np.random.rand(H, W) < 0.2
pred[errores] = np.random.randint(0, C, errores.sum())

m = metricas_segmentacion(pred, gt, C)
print("=== Métricas de Segmentación ===")
print(f"Pixel Accuracy: {m['pixel_acc']:.3f}")
print(f"mIoU:           {m['miou']:.3f}")
print(f"Mean Dice:      {m['mean_dice']:.3f}")
print(f"IoU por clase:  {[f'{iou:.3f}' for iou in m['iou_class']]}")
```

---

## Resumen

| Arquitectura | Tipo | Ventaja | Cuándo usar |
|:-------------|:----:|:--------|:------------|
| **UNet** | Semántica | Simple, efectivo, bien documentado | Imágenes médicas, drone, satélite |
| **DeepLabv3+** | Semántica | ASPP captura multi-escala | Conducción autónoma |
| **Mask R-CNN** | Instancias | Sólido, preentrenado COCO | Conteo, análisis de objetos |
| **SAM** | Cualquiera | Zero-shot, prompting flexible | Segmentación general interactiva |
| **Panoptic FPN** | Panóptica | Semántica + instancias | Comprensión completa de escena |

---

## Ejercicios

**C1.** ¿Por qué las skip connections en UNet son esenciales para la segmentación? ¿Qué información específica preservan que se perdería sin ellas?

**C2.** La segmentación de instancias requiere distinguir entre dos objetos de la misma clase. ¿Cómo lo hace Mask R-CNN? ¿Por qué la segmentación semántica no puede hacer esto directamente?

**C3.** Dice Loss se usa frecuentemente en segmentación médica. ¿Cuándo es preferible a Cross-Entropy? Da un ejemplo concreto donde Cross-Entropy daría resultados engañosos.

**P1.** Implementa UNet desde el código de esta nota y entrénalo en el dataset Oxford-IIIT Pet (disponible en torchvision) para segmentar mascotas del fondo. Reporta mIoU en el conjunto de test.

**P2.** Usa Mask R-CNN preentrenado para segmentar instancias en 5 imágenes con múltiples objetos. Cuenta cuántos objetos detecta, cuál es la confianza promedio y cuántos píxeles ocupa cada instancia.

---

## Ver también

- [[B35-deteccion-objetos]] — detección de objetos: el problema padre de la segmentación de instancias
- [[B18-cnn]] — CNNs: el backbone de todos los modelos de segmentación
- [[B37-vision-3d]] — visión 3D: segmentación en nubes de puntos

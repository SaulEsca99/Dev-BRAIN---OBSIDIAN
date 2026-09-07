---
tags: [vision-transformer, vit, dino, clip, multimodal, sam, grounding]
area: computer-vision
tema: "Vision Transformers y Modelos Multimodales"
subtemas: [ViT, DeiT, DINO, CLIP, Florence, Grounding-DINO, multimodal, zero-shot-CV]
related: [[B27-transformer], [B35-deteccion-objetos], [B36-segmentacion], [B37-vision-3d]]
created: 2026-09-06
---

# Vision Transformers y Modelos Multimodales

> En 2021, el Transformer conquistó la visión por computadora. ViT demostró que parchear una imagen en tokens y aplicarle atención supera a las CNNs más sofisticadas con suficientes datos. Desde entonces, modelos como CLIP conectaron visión y lenguaje en un espacio compartido — abriendo la puerta a la visión zero-shot: clasificar objetos sin haberlos visto durante el entrenamiento. Esta nota cubre la revolución del Transformer en visión.

---

## 6.17 ViT — Vision Transformer

### Parchear imágenes como tokens

ViT (Dosovitskiy et al., 2021) divide una imagen en parches cuadrados fijos y los trata como tokens:

```
Imagen 224×224×3 con parches 16×16:
→ 196 parches de 16×16×3 = 768 valores cada uno
→ Proyección lineal: 768 → d_model (768 para ViT-Base)
→ Añadir token [CLS] + Positional Embedding
→ Transformer Encoder (12 capas, 12 heads)
→ Token [CLS] → Cabeza de clasificación → Clase
```

**Número de parches**: $N = (H/P) \times (W/P)$ para parches de $P \times P$

```python
import torch
import torch.nn as nn
import math

class EmbeddingParcheViT(nn.Module):
    """
    Convierte una imagen en una secuencia de embeddings de parches.
    El corazón de ViT.
    """
    
    def __init__(self, H=224, W=224, C=3, P=16, d_model=768):
        super().__init__()
        
        assert H % P == 0 and W % P == 0, "Imagen debe ser divisible por tamaño de parche"
        
        self.N = (H // P) * (W // P)   # número de parches
        self.P = P
        self.d = d_model
        
        # Proyección lineal de cada parche P×P×C → d_model
        # Equivalente a una Conv2d con kernel y stride = P
        self.proyeccion = nn.Conv2d(C, d_model, kernel_size=P, stride=P)
        
        # Token [CLS] learnable
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        
        # Positional embeddings learnable (N+1 posiciones: N parches + [CLS])
        self.pos_embed = nn.Parameter(torch.randn(1, self.N + 1, d_model) * 0.02)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, C, H, W)
        retorna: (B, N+1, d_model) — secuencia de tokens para el Transformer
        """
        B = x.shape[0]
        
        # Parchear y proyectar: (B, C, H, W) → (B, d, H/P, W/P) → (B, N, d)
        parches = self.proyeccion(x)           # (B, d, H/P, W/P)
        parches = parches.flatten(2).transpose(1, 2)  # (B, N, d)
        
        # Añadir token [CLS] al inicio
        cls = self.cls_token.expand(B, -1, -1)    # (B, 1, d)
        tokens = torch.cat([cls, parches], dim=1)  # (B, N+1, d)
        
        # Añadir positional embedding
        return tokens + self.pos_embed


class ViT(nn.Module):
    """
    Vision Transformer completo para clasificación de imágenes.
    """
    
    def __init__(self, H=224, W=224, C=3, P=16, d_model=768,
                 n_heads=12, n_layers=12, d_ff=3072, n_clases=1000, dropout=0.1):
        super().__init__()
        
        self.embedding = EmbeddingParcheViT(H, W, C, P, d_model)
        
        # Transformer Encoder estándar
        encoder_layer  = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_ff,
            dropout=dropout, batch_first=True, norm_first=True  # pre-LN
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        
        self.ln_final    = nn.LayerNorm(d_model)
        self.clasificador = nn.Linear(d_model, n_clases)
        
        self._init_pesos()
    
    def _init_pesos(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Parchear
        tokens = self.embedding(x)        # (B, N+1, d)
        
        # Transformer
        tokens = self.transformer(tokens) # (B, N+1, d)
        tokens = self.ln_final(tokens)
        
        # Usar el token [CLS] para clasificación
        cls_token = tokens[:, 0]          # (B, d)
        return self.clasificador(cls_token)
    
    def info(self):
        N     = self.embedding.N
        params = sum(p.numel() for p in self.parameters())
        print(f"ViT Info:")
        print(f"  Número de parches: {N}")
        print(f"  Longitud de secuencia: {N+1} (+ token CLS)")
        print(f"  Parámetros totales: {params:,} ({params/1e6:.0f}M)")


# ViT-Base (la variante estándar)
vit = ViT(H=224, W=224, C=3, P=16, d_model=768,
           n_heads=12, n_layers=12, d_ff=3072, n_clases=1000)

x      = torch.randn(2, 3, 224, 224)
logits = vit(x)
print(f"Input:  {x.shape}")
print(f"Output: {logits.shape}")
vit.info()
```

### ViT vs. CNN: ¿Cuándo usar cada uno?

| | CNN | ViT |
|:--|:---:|:---:|
| Datos pequeños (<10k imgs) | ✅ mejor | ❌ |
| Datos grandes (>1M imgs) | ✅ | ✅✅ |
| Relaciones globales en la imagen | ❌ limitado | ✅ |
| Velocidad en GPU pequeña | ✅ | ❌ |
| Transfer learning | ✅ | ✅✅ |
| Interpretabilidad (attn maps) | ❌ | ✅ |

---

## 6.18 CLIP — Conectando Visión y Lenguaje

**CLIP** (Contrastive Language-Image Pretraining, OpenAI 2021) es el modelo más influyente en visión multimodal. Entrena simultáneamente un encoder de imagen y un encoder de texto para que pares (imagen, descripción) tengan embeddings similares.

### Entrenamiento contrastivo

Dado un batch de $N$ pares (imagen, texto):
- $N$ pares correctos → alta similitud coseno
- $N^2 - N$ pares incorrectos → baja similitud coseno

$$\mathcal{L} = -\frac{1}{N}\sum_{i=1}^N \log \frac{e^{\text{sim}(\mathbf{v}_i, \mathbf{t}_i)/\tau}}{\sum_{j=1}^N e^{\text{sim}(\mathbf{v}_i, \mathbf{t}_j)/\tau}}$$

donde $\tau$ es una temperatura aprendible.

### Clasificación Zero-Shot con CLIP

```python
import torch
import torch.nn.functional as F

def clasificacion_zero_shot_clip(imagen_tensor, descripciones: list,
                                  modelo_clip, tokenizer, preprocesar):
    """
    Clasifica una imagen entre categorías arbitrarias sin entrenamiento adicional.
    
    imagen_tensor: imagen preprocesada
    descripciones: lista de strings, ej. ["una foto de un gato", "una foto de un perro"]
    """
    # Codificar imagen
    with torch.no_grad():
        emb_imagen = modelo_clip.encode_image(imagen_tensor.unsqueeze(0))
        emb_imagen = F.normalize(emb_imagen, dim=-1)
        
        # Codificar todas las descripciones de texto
        tokens_texto = tokenizer(descripciones)
        emb_texto    = modelo_clip.encode_text(tokens_texto)
        emb_texto    = F.normalize(emb_texto, dim=-1)
        
        # Similitud coseno: imagen vs. cada descripción
        similitudes = (emb_imagen @ emb_texto.T).squeeze(0)  # (n_clases,)
        
        # Temperatura de CLIP (~100 en el modelo original)
        logits      = similitudes * 100
        probs       = F.softmax(logits, dim=0)
    
    resultados = sorted(zip(descripciones, probs.tolist()),
                        key=lambda x: x[1], reverse=True)
    return resultados

# Ejemplo de uso (requiere: pip install clip)
print("CLIP — Clasificación Zero-Shot:")
print("  descripciones = [")
print("      'una foto de un perro jugando',")
print("      'una foto de un gato durmiendo',")
print("      'una imagen de un automóvil',")
print("  ]")
print("  resultados = clasificacion_zero_shot_clip(img, descripciones, modelo, ...)")
print()
print("Ventaja: cero ejemplos de entrenamiento necesarios para nuevas categorías")

# Simulación de similitudes CLIP
np.random.seed(42)
import numpy as np
clases    = ["perro", "gato", "automóvil", "avión", "árbol"]
sims_fake = torch.softmax(torch.tensor([0.9, 0.3, 0.1, 0.05, 0.15]), dim=0)

print("\nSimulación de predicción CLIP:")
for clase, prob in sorted(zip(clases, sims_fake.tolist()), key=lambda x: -x[1]):
    barra = "█" * int(prob * 20)
    print(f"  {clase:<12} {prob:.3f}  {barra}")
```

---

## 6.19 DINO y DINOv2 — Aprendizaje Auto-Supervisado

**DINO** (Self-DIstillation with NO labels, Meta 2021) entrena un ViT sin etiquetas usando una arquitectura student-teacher:

- **Teacher**: versión del modelo con pesos actualizados con EMA (Exponential Moving Average)
- **Student**: el modelo entrenado
- **Objetivo**: el Student predice las distribuciones de atención del Teacher para diferentes augmentaciones de la misma imagen

**El resultado sorprendente**: las cabezas de atención de DINO aprenden a segmentar objetos semánticamente **sin supervision de segmentación**. Los mapas de atención son interpretables.

```python
def visualizar_atencion_dino(imagen_path: str):
    """
    Visualiza los mapas de atención de DINO (auto-segmentación emergente).
    """
    import torchvision.transforms as T
    from PIL import Image
    import matplotlib.pyplot as plt
    
    # Cargar DINO preentrenado
    modelo = torch.hub.load('facebookresearch/dino:main', 'dino_vits16')
    modelo.eval()
    
    transform = T.Compose([
        T.Resize(256), T.CenterCrop(224),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    img    = Image.open(imagen_path).convert('RGB')
    tensor = transform(img).unsqueeze(0)
    
    # Obtener mapas de atención
    with torch.no_grad():
        attns = modelo.get_last_selfattention(tensor)  # (1, n_heads, N+1, N+1)
    
    # Atención desde el token [CLS] a todos los parches
    attn_cls = attns[0, :, 0, 1:]           # (n_heads, N)
    N_sqrt   = int(math.sqrt(attn_cls.shape[1]))
    attn_map = attn_cls.reshape(attn_cls.shape[0], N_sqrt, N_sqrt)
    
    # Visualizar
    n_heads  = attn_map.shape[0]
    fig, axes = plt.subplots(2, n_heads//2 + 1, figsize=(16, 5))
    axes[0, 0].imshow(img); axes[0, 0].set_title('Original'); axes[0, 0].axis('off')
    
    for h in range(n_heads):
        ax = axes[(h+1) // (n_heads//2 + 1), (h+1) % (n_heads//2 + 1)]
        ax.imshow(attn_map[h].numpy(), cmap='viridis')
        ax.set_title(f'Head {h+1}'); ax.axis('off')
    
    plt.suptitle('Mapas de Atención DINO — Auto-segmentación emergente')
    plt.tight_layout(); plt.show()

print("DINO — Segmentación emergente sin supervisión:")
print("  Cada cabeza de atención aprende a atender distintos objetos/partes")
print("  Sin ninguna etiqueta de segmentación durante el entrenamiento")
```

---

## 6.20 Grounding DINO — Detección Guiada por Texto

**Grounding DINO** combina DINO (vision backbone) con BERT (text encoder) para detectar objetos arbitrarios descritos en texto natural — sin necesidad de haberlos visto en entrenamiento:

```python
def detectar_con_texto(imagen_path: str, texto_query: str,
                        umbral_caja: float = 0.35,
                        umbral_texto: float = 0.25):
    """
    Detecta objetos descritos en texto natural usando Grounding DINO.
    
    texto_query: descripción del objeto, ej: "gato. perro. persona sentada"
    (separar múltiples objetos con puntos)
    """
    from groundingdino.util.inference import load_model, load_image, predict
    
    # Cargar modelo preentrenado
    modelo = load_model(
        "groundingdino/config/GroundingDINO_SwinT_OGC.py",
        "weights/groundingdino_swint_ogc.pth"
    )
    
    imagen_src, imagen = load_image(imagen_path)
    
    cajas, logits, frases = predict(
        model=modelo,
        image=imagen,
        caption=texto_query,
        box_threshold=umbral_caja,
        text_threshold=umbral_texto,
    )
    
    print(f"Query: '{texto_query}'")
    print(f"Objetos detectados: {len(cajas)}")
    for frase, conf, caja in zip(frases, logits, cajas):
        print(f"  '{frase}': {conf:.2%}  bbox={caja.tolist()}")
    
    return cajas, logits, frases

print("Grounding DINO — Detección guiada por texto:")
print("  detectar_con_texto('imagen.jpg', 'persona con sombrero. bicicleta roja')")
print()
print("Casos de uso:")
print("  - Detección de objetos never-seen en entrenamiento")
print("  - Interfaz natural de búsqueda visual")
print("  - Combinable con SAM para segmentación guiada por texto")
```

---

## 6.21 Pipeline: Grounding DINO + SAM = Open-Vocabulary Segmentation

La combinación más poderosa en CV moderna:

```
Texto: "todos los gatos"
    → Grounding DINO → Bounding boxes de todos los gatos
    → SAM → Máscaras precisas por píxel de cada gato

Resultado: segmentación de instancias guiada por lenguaje natural
           sin entrenamiento adicional en nuevas categorías
```

---

## Resumen

| Modelo | Input | Output | Fortaleza |
|:-------|:------|:-------|:----------|
| **ViT** | Imagen | Clase | Backbone escalable, supera CNNs a escala |
| **DINO** | Imagen | Features | Auto-supervisado, atención interpretable |
| **CLIP** | Imagen + Texto | Similitud | Zero-shot, espacio multimodal compartido |
| **Grounding DINO** | Imagen + Texto | Bounding boxes | Detección open-vocabulary |
| **SAM** | Imagen + Prompt | Máscaras | Segmentación universal |
| **SAM + Grounding DINO** | Imagen + Texto | Máscaras | Segmentación open-vocabulary |

---

## Ejercicios

**C1.** ViT divide la imagen en parches y los procesa como tokens. ¿Qué información pierde con respecto a una CNN? ¿Por qué los positional embeddings son necesarios y por qué son learnable (no fijos como en el Transformer original)?

**C2.** CLIP fue entrenado con pares (imagen, texto) de internet. ¿Qué tipo de sesgos podría haber aprendido? ¿Cómo afectan estos sesgos a su uso en clasificación zero-shot?

**C3.** DINO aprende a segmentar objetos sin supervisión. ¿Qué tipo de tarea de preentrenamiento (student-teacher) induce a la red a aprender esta propiedad? ¿Por qué la distilación self-supervised produce esta capacidad?

**P1.** Carga ViT-B/16 preentrenado de `torchvision` y evalúa su accuracy en 100 imágenes del dataset CIFAR-100 (con resize a 224×224). Compara con ResNet-50 del mismo tamaño aproximado en parámetros.

**P2.** Usa CLIP (`pip install clip`) para clasificación zero-shot en 10 categorías del dataset STL-10. Experimenta con diferentes plantillas de texto: "a photo of a {class}", "a {class} in the wild", etc. ¿Cuál da mejor accuracy?

---

## Ver también

- [[B27-transformer]] — arquitectura Transformer: la base de ViT
- [[B35-deteccion-objetos]] — detección 2D: YOLO, Faster R-CNN, DETR
- [[B36-segmentacion]] — segmentación: UNet, Mask R-CNN, SAM
- [[B28-modelos-preentrenados]] — preentrenamiento masivo: BERT, GPT y sus análogos en visión

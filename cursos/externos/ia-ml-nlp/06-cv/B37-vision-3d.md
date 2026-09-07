---
tags: [vision-3d, point-cloud, nerf, depth-estimation, stereo, lidar, pointnet]
area: computer-vision
tema: "Visión 3D: Estimación de Profundidad y Nubes de Puntos"
subtemas: [stereo-vision, depth-estimation, point-cloud, PointNet, NeRF, SLAM, lidar]
related: [[B36-segmentacion], [B35-deteccion-objetos], [B38-vision-transformers]]
created: 2026-09-06
---

# Visión 3D: Profundidad y Nubes de Puntos

> Una cámara convencional proyecta el mundo 3D en una imagen 2D — perdiendo la dimensión de profundidad. Saber "cuán lejos está ese objeto" es fundamental para robótica, conducción autónoma, realidad aumentada y reconstrucción 3D. Esta nota explica cómo recuperar la tercera dimensión: desde estéreo clásico hasta redes neuronales que estiman profundidad y modelos que reconstruyen escenas completas en 3D.

---

## 6.11 El Problema de la Profundidad

Una imagen 2D pierde la información de profundidad — el problema es **mathematicamente ill-posed**: infinitos mundos 3D distintos producen la misma imagen 2D. Para recuperar la profundidad necesitamos información adicional:

| Fuente | Información | Precisión | Costo |
|:-------|:------------|:---------:|:-----:|
| Estéreo (2 cámaras) | Disparidad entre vistas | Alta a distancias cortas | Bajo (solo 2 cámaras) |
| LiDAR | Tiempo de vuelo de laser | Muy alta, cualquier dist. | Alto (\$3k-\$100k+) |
| ToF (Time of Flight) | Pulsos IR | Media | Medio (Xbox Kinect) |
| Monocular (1 cámara) | Pistas visuales + DL | Media | Mínimo |
| Estéreo activo (IR) | Patrón de luz estructurada | Alta | Bajo-medio (RealSense) |

---

## 6.12 Visión Estéreo

### Geometría Epipolar

Dos cámaras calibradas con línea base $b$ (distancia entre cámaras) y distancia focal $f$ producen imágenes donde el mismo punto 3D aparece en posiciones distintas. La **disparidad** $d$ es la diferencia horizontal entre las posiciones del mismo punto:

$$Z = \frac{f \cdot b}{d}$$

donde $Z$ es la profundidad del punto.

```python
import numpy as np
import matplotlib.pyplot as plt

def profundidad_desde_disparidad(disparidad: np.ndarray,
                                  f: float = 718.8,   # distancia focal (píxeles)
                                  b: float = 0.54):   # línea base (metros)
    """
    Calcula mapa de profundidad a partir de disparidad.
    
    Fórmula: Z = (f * b) / d
    
    disparidad: array (H, W) con valores de disparidad en píxeles
    f: distancia focal en píxeles (de la calibración)
    b: línea base en metros (distancia entre cámaras)
    """
    # Evitar división por cero en zonas sin correspondencia (disparidad=0)
    mascara_valida = disparidad > 0
    profundidad    = np.zeros_like(disparidad, dtype=np.float32)
    profundidad[mascara_valida] = (f * b) / disparidad[mascara_valida]
    
    return profundidad

# Simulación de mapa de disparidad
np.random.seed(42)
H, W = 256, 512
disparidad_sim = np.random.uniform(5, 100, (H, W))
disparidad_sim[:, :100] = 80  # objetos cercanos → alta disparidad
disparidad_sim[:, 400:] = 10  # objetos lejanos → baja disparidad

profundidad = profundidad_desde_disparidad(disparidad_sim)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].imshow(disparidad_sim, cmap='plasma')
axes[0].set_title('Mapa de Disparidad (píxeles)')
plt.colorbar(axes[0].images[0], ax=axes[0])

axes[1].imshow(profundidad, cmap='viridis_r')
axes[1].set_title('Mapa de Profundidad (metros)')
plt.colorbar(axes[1].images[0], ax=axes[1])

plt.tight_layout(); plt.show()
print(f"Profundidad mín: {profundidad[profundidad>0].min():.2f}m")
print(f"Profundidad máx: {profundidad.max():.2f}m")
```

---

## 6.13 Estimación de Profundidad Monocular

Sin segunda cámara, el deep learning puede aprender a estimar profundidad a partir de:
- Tamaño relativo de objetos conocidos
- Defocus (desenfoque de objetos lejanos)
- Perspectiva lineal
- Gradientes de textura
- Oclusiones

### Arquitecturas

**MiDaS / DPT** — El estándar actual:
- Backbone: Vision Transformer (ViT) o EfficientNet
- Decoder: Dense Prediction Transformer (DPT)
- Entrenado en 12 datasets combinados → generalización robusta
- Produce profundidad **relativa** (no métrica)

**Depth Anything v2** (2024):
- Basado en DINOv2 como backbone
- Entrenado en 62M imágenes con pseudo-etiquetas generadas por el propio modelo
- State-of-the-art en generalización zero-shot

```python
import torch

def estimar_profundidad_midas(imagen_path: str, modelo_tipo: str = "DPT_Large"):
    """
    Estima profundidad con MiDaS.
    modelo_tipo: 'DPT_Large', 'DPT_Hybrid', 'MiDaS_small'
    """
    from PIL import Image
    import torchvision.transforms as T
    
    # Cargar modelo y transformación
    midas = torch.hub.load("intel-isl/MiDaS", modelo_tipo, pretrained=True)
    midas.eval()
    
    transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
    transform  = (transforms.dpt_transform if "DPT" in modelo_tipo
                  else transforms.small_transform)
    
    # Procesar imagen
    img    = np.array(Image.open(imagen_path).convert("RGB"))
    input_ = transform(img).unsqueeze(0)
    
    with torch.no_grad():
        pred = midas(input_)
        # Redimensionar a tamaño original
        pred = torch.nn.functional.interpolate(
            pred.unsqueeze(1),
            size=img.shape[:2],
            mode="bicubic",
            align_corners=False
        ).squeeze()
    
    # Normalizar a [0, 1] para visualización
    profundidad = pred.numpy()
    profundidad = (profundidad - profundidad.min()) / (profundidad.max() - profundidad.min())
    
    # Visualizar
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].imshow(img); axes[0].set_title('Imagen RGB')
    axes[1].imshow(profundidad, cmap='inferno')
    axes[1].set_title(f'Profundidad estimada ({modelo_tipo})')
    plt.colorbar(axes[1].images[0], ax=axes[1])
    plt.tight_layout(); plt.show()
    
    return profundidad

print("MiDaS listo. Uso:")
print("  profundidad = estimar_profundidad_midas('foto.jpg')")
print("  Nota: produce profundidad relativa, no métrica")
```

---

## 6.14 Nubes de Puntos y PointNet

Una **nube de puntos** es un conjunto de puntos 3D $\{(x_i, y_i, z_i)\}$ con posiblemente atributos adicionales (color, normal, intensidad). Es la salida natural de sensores LiDAR y cámaras RGB-D.

**Desafío**: las nubes de puntos son **desordenadas** — no hay una cuadrícula regular como en imágenes. Cambiar el orden de los puntos no cambia la nube. Los CNNs tradicionales no pueden procesarlas directamente.

### PointNet — Procesamiento Directo de Nubes de Puntos

```python
import torch
import torch.nn as nn

class PointNet(nn.Module):
    """
    PointNet (Qi et al., 2017): procesa nubes de puntos directamente.
    
    Idea clave: cada punto se procesa independientemente con una MLP,
    luego se aplica max pooling global → invariante al orden de los puntos.
    
    Arquitectura:
    - MLP por punto: (x,y,z) → features de alta dimensión
    - Max Pooling global: agrega todos los puntos → feature global
    - Clasificación: feature global → clase
    """
    
    def __init__(self, n_clases: int = 40, d_feat: int = 1024):
        super().__init__()
        
        # MLP por punto (aplicada independientemente a cada punto)
        self.mlp_punto = nn.Sequential(
            nn.Linear(3, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Linear(128, d_feat),
            nn.BatchNorm1d(d_feat),
            nn.ReLU(),
        )
        
        # Clasificador sobre feature global
        self.clasificador = nn.Sequential(
            nn.Linear(d_feat, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, n_clases),
        )
    
    def forward(self, puntos: torch.Tensor) -> torch.Tensor:
        """
        puntos: (B, N, 3) — batch de B nubes con N puntos cada una
        retorna: (B, n_clases) — logits de clasificación
        """
        B, N, _ = puntos.shape
        
        # Procesar cada punto: (B, N, 3) → (B*N, 3) → MLP → (B*N, d_feat)
        puntos_flat = puntos.view(B * N, 3)
        feats_flat  = self.mlp_punto(puntos_flat)           # (B*N, d_feat)
        feats       = feats_flat.view(B, N, -1)             # (B, N, d_feat)
        
        # Max pooling global: (B, N, d_feat) → (B, d_feat)
        # Invariante al orden de los puntos
        feat_global = feats.max(dim=1).values
        
        # Clasificar
        return self.clasificador(feat_global)


# Verificar
modelo_pnet = PointNet(n_clases=40)  # 40 clases en ModelNet40
nube_puntos = torch.randn(4, 1024, 3)  # batch=4, 1024 puntos, 3D
logits      = modelo_pnet(nube_puntos)

print(f"Input (nubes de puntos): {nube_puntos.shape}")
print(f"Output (logits):         {logits.shape}")
print(f"Params: {sum(p.numel() for p in modelo_pnet.parameters()):,}")
print(f"\nPropiedad de invarianza al orden:")
# Permutación aleatoria de los puntos — debe dar el mismo resultado
perm       = torch.randperm(1024)
nube_perm  = nube_puntos[:, perm, :]
logits_perm = modelo_pnet(nube_perm)
diff = (logits - logits_perm).abs().max().item()
print(f"Diferencia máxima tras permutación: {diff:.6f}  (≈0 si invariante)")
```

---

## 6.15 NeRF — Neural Radiance Fields

**NeRF** (Mildenhall et al., 2020) aprende una representación implícita de una escena 3D a partir de múltiples imágenes 2D con poses conocidas. Una vez entrenado, puede sintetizar nuevas vistas desde cualquier ángulo.

### La Idea

Un MLP aprende la función:

$$F_\Theta(\mathbf{x}, \mathbf{d}) \to (\mathbf{c}, \sigma)$$

donde:
- $\mathbf{x} = (x, y, z)$ — posición 3D
- $\mathbf{d} = (\theta, \phi)$ — dirección de la cámara
- $\mathbf{c} = (r, g, b)$ — color en esa posición desde esa dirección
- $\sigma$ — densidad (opacidad) en esa posición

### Renderizado por Ray Casting

Para sintetizar una imagen, se emite un rayo por cada píxel y se integra el color a lo largo del rayo:

$$\hat{C}(\mathbf{r}) = \int_{t_n}^{t_f} T(t) \cdot \sigma(\mathbf{r}(t)) \cdot \mathbf{c}(\mathbf{r}(t), \mathbf{d}) \, dt$$

donde $T(t) = \exp\!\left(-\int_{t_n}^t \sigma(\mathbf{r}(s)) \, ds\right)$ es la transmitancia acumulada.

```python
import torch
import torch.nn as nn

class NeRF(nn.Module):
    """
    NeRF simplificado: MLP que predice color y densidad por punto.
    """
    
    def __init__(self, d_pos=3, d_dir=3, d_oculta=256, n_capas=8,
                 L_pos=10, L_dir=4):
        """
        L_pos, L_dir: niveles de codificación posicional
        (mapea posiciones a espacio de alta frecuencia)
        """
        super().__init__()
        
        # Codificación posicional: x → [sin(2^k*π*x), cos(2^k*π*x)]
        self.L_pos = L_pos
        self.L_dir = L_dir
        d_pos_enc  = d_pos + 2 * L_pos * d_pos
        d_dir_enc  = d_dir + 2 * L_dir * d_dir
        
        # Red para densidad (solo depende de posición)
        capas = []
        ch_in = d_pos_enc
        for i in range(n_capas):
            if i == 4:  # skip connection en la mitad
                ch_in += d_pos_enc
            capas.extend([nn.Linear(ch_in, d_oculta), nn.ReLU()])
            ch_in = d_oculta
        
        self.red_densidad = nn.Sequential(*capas)
        self.cabeza_sigma = nn.Sequential(nn.Linear(d_oculta, 1), nn.Softplus())
        
        # Red para color (depende de posición + dirección)
        self.red_color = nn.Sequential(
            nn.Linear(d_oculta + d_dir_enc, d_oculta // 2),
            nn.ReLU(),
            nn.Linear(d_oculta // 2, 3),
            nn.Sigmoid(),  # RGB en [0, 1]
        )
    
    def _codificacion_posicional(self, x, L):
        """Fourier feature encoding: extiende coordenadas a alta frecuencia."""
        codificaciones = [x]
        for k in range(L):
            codificaciones.extend([
                torch.sin(2**k * torch.pi * x),
                torch.cos(2**k * torch.pi * x),
            ])
        return torch.cat(codificaciones, dim=-1)
    
    def forward(self, pos, dirs):
        """
        pos:  (N, 3) — posiciones 3D de muestras a lo largo del rayo
        dirs: (N, 3) — dirección del rayo (normalizada)
        """
        pos_enc  = self._codificacion_posicional(pos,  self.L_pos)
        dirs_enc = self._codificacion_posicional(dirs, self.L_dir)
        
        # Red de densidad con skip connection
        h = pos_enc
        for i, capa in enumerate(self.red_densidad):
            if i == 8:  # skip en la mitad
                h = torch.cat([h, pos_enc], dim=-1)
            h = capa(h)
        
        sigma = self.cabeza_sigma(h)                        # densidad (N, 1)
        color = self.red_color(torch.cat([h, dirs_enc], -1))  # RGB (N, 3)
        
        return color, sigma


def renderizar_rayo(nerf, origen, direccion, t_near=2.0, t_far=6.0, N=64):
    """
    Renderiza un solo rayo muestreando N puntos a lo largo del rayo.
    Implementación de la integral de renderizado de NeRF.
    """
    # Muestras de profundidad
    t = torch.linspace(t_near, t_far, N)
    
    # Puntos 3D a lo largo del rayo: p(t) = origen + t*dirección
    puntos = origen.unsqueeze(0) + t.unsqueeze(1) * direccion.unsqueeze(0)
    dirs   = direccion.unsqueeze(0).expand_as(puntos)
    
    # Obtener color y densidad de NeRF
    with torch.no_grad():
        colores, sigmas = nerf(puntos, dirs)
    sigmas = sigmas.squeeze(-1)
    
    # Integrar a lo largo del rayo (renderizado volumétrico)
    delta = t[1] - t[0]  # tamaño de paso
    alpha = 1 - torch.exp(-sigmas * delta)  # opacidad por muestra
    
    # Transmitancia acumulada T(t) = ∏(1 - alpha_i)
    T = torch.cumprod(torch.cat([torch.ones(1), 1 - alpha[:-1]]), dim=0)
    
    # Color del rayo: suma ponderada de colores
    pesos     = alpha * T
    color_ray = (pesos.unsqueeze(-1) * colores).sum(dim=0)
    
    return color_ray, pesos

# Instanciar y probar
nerf  = NeRF()
origen    = torch.tensor([0.0, 0.0, -3.0])
direccion = torch.tensor([0.0, 0.0, 1.0])

color, pesos = renderizar_rayo(nerf, origen, direccion)
print(f"Color del rayo renderizado: RGB = {color.tolist()}")
print(f"Suma de pesos (debería ≈1): {pesos.sum():.3f}")
print(f"Parámetros NeRF: {sum(p.numel() for p in nerf.parameters()):,}")
```

---

## 6.16 Métricas de Visión 3D

```python
import numpy as np

def rmse_profundidad(pred: np.ndarray, gt: np.ndarray,
                      max_depth: float = 80.0) -> dict:
    """
    Métricas estándar para estimación de profundidad (KITTI benchmark).
    """
    mascara = (gt > 0) & (gt < max_depth)
    pred    = pred[mascara]
    gt      = gt[mascara]
    
    # Threshold accuracy δ < 1.25^n
    thresh = np.maximum(pred/gt, gt/pred)
    delta1 = (thresh < 1.25).mean()
    delta2 = (thresh < 1.25**2).mean()
    delta3 = (thresh < 1.25**3).mean()
    
    # Errores absolutos y relativos
    rmse      = np.sqrt(((pred - gt)**2).mean())
    abs_rel   = (np.abs(pred - gt) / gt).mean()
    sq_rel    = (((pred - gt)**2) / gt).mean()
    rmse_log  = np.sqrt(((np.log(pred+1e-6) - np.log(gt+1e-6))**2).mean())
    
    return {
        'RMSE':     rmse,
        'AbsRel':   abs_rel,
        'SqRel':    sq_rel,
        'RMSElog':  rmse_log,
        'δ<1.25':   delta1,
        'δ<1.25²':  delta2,
        'δ<1.25³':  delta3,
    }

# Ejemplo
np.random.seed(42)
gt_depth   = np.random.uniform(2, 50, (100, 100))
pred_depth = gt_depth * (1 + np.random.normal(0, 0.1, gt_depth.shape))

metricas = rmse_profundidad(pred_depth, gt_depth)
print("=== Métricas KITTI Depth ===")
for nombre, valor in metricas.items():
    print(f"  {nombre:<12}: {valor:.4f}")
```

---

## Resumen

| Problema | Método | Ventaja |
|:---------|:-------|:--------|
| Profundidad con 2 cámaras | Estéreo (disparidad) | Profundidad métrica, tiempo real |
| Profundidad con 1 cámara | MiDaS / Depth Anything | Sin calibración, generaliza |
| Clasificación de nube de puntos | PointNet | Invariante al orden, simple |
| Segmentación de nube de puntos | PointNet++ | Multi-escala, más preciso |
| Síntesis de nuevas vistas | NeRF | Representación implícita, alta calidad |
| NeRF rápido | Gaussian Splatting | 100× más rápido en renderizado |

---

## Ejercicios

**C1.** La fórmula $Z = fb/d$ implica que la profundidad es inversamente proporcional a la disparidad. ¿Qué limitación tiene esto para objetos muy lejanos? ¿Y para objetos demasiado cercanos?

**C2.** PointNet usa max pooling global para lograr invarianza al orden de los puntos. ¿Por qué max pooling y no mean pooling? ¿Qué tipo de features preserva el max pooling que el mean pooling podría perder?

**C3.** NeRF requiere muchas imágenes con poses conocidas y tarda horas en entrenarse. ¿En qué aplicaciones justifica este costo? ¿Cuándo sería preferible usar un sistema de reconstrucción 3D tradicional?

**P1.** Usa MiDaS para estimar la profundidad de 5 fotos propias. Para cada imagen: (a) visualiza el mapa de profundidad, (b) identifica qué objetos son correctamente estimados como cercanos/lejanos, (c) identifica fallos.

**P2.** Descarga el dataset ModelNet10 (10 clases de formas 3D) e implementa un clasificador basado en el código PointNet de esta nota. Entrena 20 épocas y reporta accuracy en test.

---

## Ver también

- [[B35-deteccion-objetos]] — detección en 2D: Faster R-CNN, YOLO
- [[B36-segmentacion]] — segmentación semántica y de instancias en 2D
- [[B38-vision-transformers]] — ViT: Vision Transformer para clasificación y más

---
tags: [datasets, desbalance, pesos-por-clase, muestreo-ponderado, focal-loss, aumento-de-datos, data-augmentation, IPN]
area: datasets-imagenes
tema: "Clases desbalanceadas y aumento de datos"
subtemas: [paradoja-de-la-exactitud, pesos-por-clase, sobremuestreo, submuestreo, focal-loss, aumento-de-datos, transformaciones-que-preservan-etiqueta, aumento-con-flujo]
related: ["[[D04-particion-de-datos]]", "[[D05-preprocesamiento]]", "[[D07-evaluacion]]", "[[B10-preprocesamiento]]", "[[B13-metricas]]", "[[B17-regularizacion-dl]]", "[[B23-pytorch]]"]
created: 2026-12-11
fecha: 2026-12-11
---

# Clases desbalanceadas y aumento de datos

> En casi cualquier dataset real de expresiones hay clases muy frecuentes y clases raras: la gente pone cara neutra la mayor parte del tiempo, y las microexpresiones de cada emoción son escasas. Si no haces nada, la red aprende la solución más barata: **decir siempre la clase más común**. Esta nota explica por qué eso pasa, cuatro maneras de corregirlo, y cómo el aumento de datos amplía lo que tienes sin romper las etiquetas.

---

## 1. La paradoja de la exactitud

Imagina un conjunto con 90 % de "neutral", 5 % de "enojo" y 5 % de "sorpresa". Una "red" que ignora la imagen y responde siempre *neutral*:

$$
\text{exactitud} = 0.90,\qquad
\text{recall}_{neutral}=1,\ \ \text{recall}_{enojo}=0,\ \ \text{recall}_{sorpresa}=0
$$

Tiene 90 % de exactitud y es **completamente inútil** para lo que queremos (detectar enojo y sorpresa). La métrica global se deja arrastrar por la clase mayoritaria. Dos consecuencias:

1. **Al entrenar:** la función de pérdida promedia sobre muestras, así que la clase mayoritaria domina el gradiente. Equivocarse en las raras "cuesta poco" en el total.
2. **Al evaluar:** usa métricas que miran cada clase por separado (UAR, UF1; ver [[D07-evaluacion]]). El **piso de comparación** de una red que siempre responde la clase mayoritaria es $\text{UAR}=1/K$.

---

## 2. Cuatro formas de tratarlo

| Estrategia | Qué hace | Ventaja | Inconveniente |
|:-----------|:---------|:--------|:--------------|
| **Pesos por clase** | Multiplica la pérdida de cada muestra por un peso mayor si su clase es rara | Simple, no cambia los datos | Con clases extremadamente raras es inestable |
| **Sobremuestreo** | Repite (con aumento) muestras de clases raras | Cada batch ve más ejemplos raros | Repetir sin variar favorece la memorización |
| **Submuestreo** | Descarta muestras de la clase común | Entrena rápido | Tira información valiosa |
| **Pérdida focal** | Reduce el peso de los ejemplos "fáciles" | Se centra en lo difícil | Más hiperparámetros; no sustituye a las métricas correctas |

> [!warning] No combines todo a la vez
> Usar pesos por clase **y** sobremuestreo balanceado corrige dos veces el mismo problema y la red pasa a favorecer de más a las clases raras (muchos falsos positivos). Elige una estrategia, mide, y solo añade otra si hace falta.

---

## 3. Pesos por clase

Sea $N$ el número de muestras de train, $K$ las clases y $n_c$ las muestras de la clase $c$. El peso estándar es

$$
w_c = \frac{N}{K\,n_c}
$$

y la pérdida ponderada es $\mathcal{L}=\frac{1}{N}\sum_{i} w_{y_i}\,\ell(\hat{\mathbf{y}}_i,y_i)$.

**Por qué esa fórmula:** cada clase $c$ aporta en total $n_c\cdot w_c = N/K$ al peso de la pérdida: **todas las clases pesan lo mismo**, sin importar cuántas muestras tengan.

### Ejemplo hecho a mano

Tomemos las cifras reales del dataset sintético que genera `02_construir_dataset.py` (conjunto de train): 171 enojo, 137 feliz, 172 sorpresa, de modo que $N=480$ y $K=3$:

$$
w_{enojo}=\frac{480}{3\cdot171}=0.936,\qquad
w_{feliz}=\frac{480}{3\cdot137}=1.168,\qquad
w_{sorpresa}=\frac{480}{3\cdot172}=0.930
$$

Comprobación: $171\cdot0.936=137\cdot1.168=172\cdot0.930=160=480/3$ ✓. En este dataset el desbalance es leve, por eso los pesos están cerca de 1. Con un dataset 900/80/20 los pesos serían $\approx 0.37,\ 4.17,\ 16.7$.

```python title:"pesos_por_clase.py"
import numpy as np
import torch
import torch.nn as nn

def pesos_por_clase(etiquetas, k):
    conteos = np.bincount(etiquetas, minlength=k)
    return len(etiquetas) / (k * np.maximum(conteos, 1)), conteos

# 1) Dataset del texto
y = np.array([0] * 171 + [1] * 137 + [2] * 172)
w, n = pesos_por_clase(y, 3)
print("conteos:", n, "| pesos:", w.round(3), "| aportes n_c*w_c:", (n * w).round(1))

# 2) Dataset muy desbalanceado
y2 = np.array([0] * 900 + [1] * 80 + [2] * 20)
w2, n2 = pesos_por_clase(y2, 3)
print("conteos:", n2, "| pesos:", w2.round(2))

# 3) Cómo se pasan a PyTorch
perdida = nn.CrossEntropyLoss(weight=torch.tensor(w2, dtype=torch.float32))
logits = torch.tensor([[2.0, 0.1, 0.1]])           # la red está muy segura de la clase 0
print("pérdida si la verdadera es 0:", perdida(logits, torch.tensor([0])).item())
print("pérdida si la verdadera es 2:", perdida(logits, torch.tensor([2])).item(), "← mucho mayor")

# 4) La paradoja de la exactitud con el dataset 900/80/20
siempre_0 = np.zeros_like(y2)
print("exactitud de 'siempre clase 0':", (siempre_0 == y2).mean())
```

---

## 4. Muestreo ponderado (sobremuestreo automático)

En lugar de cambiar la pérdida, cambiamos **qué muestras salen en cada batch**. Cada muestra se escoge con probabilidad proporcional a $1/n_{c(i)}$, de modo que, en esperanza, cada clase aparece con la misma frecuencia $1/K$ en los lotes. En PyTorch se usa `WeightedRandomSampler` (con `replacement=True`: una muestra rara puede salir varias veces).

```python title:"muestreo_ponderado.py"
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

torch.manual_seed(0)
y = np.array([0] * 900 + [1] * 80 + [2] * 20)
X = torch.randn(len(y), 4)                            # datos de juguete
ds = TensorDataset(X, torch.tensor(y))

peso_por_muestra = 1.0 / np.bincount(y)[y]            # 1 / n_c de la clase de cada muestra
sampler = WeightedRandomSampler(torch.tensor(peso_por_muestra, dtype=torch.double),
                                num_samples=len(y), replacement=True)
loader = DataLoader(ds, batch_size=50, sampler=sampler)   # OJO: sampler y shuffle son excluyentes

vistas = np.concatenate([lote_y.numpy() for _, lote_y in loader])
print("frecuencia real en el dataset :", (np.bincount(y) / len(y)).round(3))
print("frecuencia vista por la red   :", (np.bincount(vistas, minlength=3) / len(vistas)).round(3))
print("la clase 2 solo tiene", np.bincount(y)[2], "muestras distintas,",
      "pero aparece", int((vistas == 2).sum()), "veces por época → se repite mucho")
```

La última línea muestra el riesgo: la clase con 20 muestras aparece unas 330–350 veces por época (en la ejecución de referencia, 345), ¡cada muestra se repite unas 17 veces! La red tiende a **memorizarlas**. Por eso el sobremuestreo debe ir acompañado de **aumento de datos** (sección 6), que hace que cada repetición sea ligeramente distinta.

---

## 5. Pérdida focal

La pérdida de entropía cruzada para la probabilidad $p_t$ que la red asigna a la clase correcta es $\text{CE}=-\log p_t$. La *pérdida focal* añade un factor que apaga los ejemplos que la red ya domina:

$$
\text{FL}(p_t) = -\alpha_t\,(1-p_t)^{\gamma}\,\log p_t
$$

con $\gamma\ge0$ (típicamente 2) y $\alpha_t$ un peso opcional por clase.

**Ejemplo a mano** con $\gamma=2$, $\alpha_t=1$:

| Caso | $p_t$ | CE $=-\ln p_t$ | Factor $(1-p_t)^2$ | FL |
|:-----|------:|--------------:|-------------------:|---:|
| Fácil (la red acierta con 90 %) | 0.9 | 0.1054 | 0.01 | 0.00105 |
| Difícil (la red solo da 10 %) | 0.1 | 2.3026 | 0.81 | 1.865 |

Un ejemplo fácil pierde el 99 % de su peso; uno difícil conserva el 81 %. Como las muestras fáciles suelen ser las de la clase mayoritaria, el entrenamiento se concentra en las difíciles (que suelen ser las raras).

```python title:"perdida_focal.py"
import torch
import torch.nn.functional as F

def perdida_focal(logits, y, gamma=2.0, alpha=None):
    logp = F.log_softmax(logits, dim=1)
    logp_t = logp.gather(1, y[:, None]).squeeze(1)           # log p_t de la clase correcta
    p_t = logp_t.exp()
    factor = (1 - p_t) ** gamma
    w = 1.0 if alpha is None else alpha[y]
    return (-(w * factor * logp_t)).mean()

# Reproducimos la tabla del texto con una sola clase "correcta" de probabilidad p_t
for p in (0.9, 0.1):
    logits = torch.log(torch.tensor([[p, 1 - p]]))            # softmax(logits) = [p, 1-p]
    y = torch.tensor([0])
    ce = F.cross_entropy(logits, y).item()
    fl = perdida_focal(logits, y).item()
    print(f"p_t={p}:  CE={ce:.4f}  FL={fl:.5f}  (FL/CE = {fl / ce:.3f} = (1-p_t)² = {(1 - p) ** 2:.2f})")

# Con gamma=0 la focal se reduce a la entropía cruzada
logits = torch.randn(5, 3); y = torch.tensor([0, 1, 2, 0, 1])
print("gamma=0 igual a CE:", torch.allclose(perdida_focal(logits, y, gamma=0.0), F.cross_entropy(logits, y)))
```

---

## 6. Aumento de datos (*data augmentation*)

### 6.1 La idea

Aplicar transformaciones aleatorias a las imágenes de entrenamiento que **no cambian su etiqueta**. Una foto de "feliz" rotada 5° sigue siendo "feliz". Cada época la red ve una versión ligeramente distinta, lo que actúa como regularización ([[B17-regularizacion-dl]]) y ayuda con clases raras.

Matemáticamente: si sabemos que la etiqueta es invariante bajo un conjunto de transformaciones $\mathcal{T}$, entrenamos con $(t(\mathbf{x}),y)$ para $t\sim\mathcal{T}$ en lugar de $(\mathbf{x},y)$.

### 6.2 Reglas que no se rompen

1. **Solo en train.** Val y test se evalúan con imágenes sin transformaciones aleatorias (solo el preprocesamiento determinista).
2. **Después de dividir** (ver fuga en [[D04-particion-de-datos]]).
3. **Que preserve la etiqueta.** Eso depende de la tarea (tabla siguiente).
4. **No cuenta como datos nuevos independientes.** Aumentar 10 veces las fotos de una persona no equivale a tener 10 personas más: **no crea sujetos nuevos**. Para generalizar a personas nuevas se necesita más diversidad de personas.

### 6.3 Qué usar y qué evitar en expresiones y microexpresiones

| Transformación | ¿Usar? | Comentario |
|:---------------|:------:|:-----------|
| Rotación pequeña ($\pm5$–$10^\circ$) | Sí | Simula inclinación de cabeza |
| Traslación / recorte pequeño (≤ 5 %) | Sí | Simula error del detector |
| Cambio leve de brillo/contraste | Sí | Simula iluminación distinta |
| Ruido gaussiano leve | Sí | Simula cámara distinta |
| Espejo horizontal | **Con cuidado** | Válido para emociones simétricas; con **flujo óptico** hay que invertir el signo de $u$ (ver abajo) y puede confundir si se anotaron AUs izquierda/derecha |
| Rotación grande, recortes agresivos | No | Pueden sacar la boca o las cejas del encuadre |
| Cambios de color fuertes | No | Alteran el tono de piel (otro tema) |
| **Invertir el tiempo** de una secuencia | **No** | Intercambia *onset* y *offset*; el clip pierde su dinámica |
| Blur fuerte | No | Borra justo el detalle sutil que importa |

```python title:"aumento_de_datos.py"
import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

rng = np.random.default_rng(0)
cara = Image.fromarray(rng.integers(60, 200, (48, 48), dtype=np.uint8))

# Transformaciones de ENTRENAMIENTO: aleatorias y suaves
tf_train = transforms.Compose([
    transforms.RandomAffine(degrees=8, translate=(0.04, 0.04), scale=(0.95, 1.05)),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
])
# Transformaciones de VALIDACIÓN/TEST: deterministas
tf_eval = transforms.Compose([transforms.ToTensor()])

a, b = tf_train(cara), tf_train(cara)
print("dos pasadas de train distintas:", not torch.equal(a, b), "| forma:", tuple(a.shape))
print("dos pasadas de eval iguales   :", torch.equal(tf_eval(cara), tf_eval(cara)))

# --- Espejo horizontal de un campo de flujo: se invierte el signo de u ---
def espejo_con_flujo(flujo: np.ndarray) -> np.ndarray:
    """flujo: (H, W, 2) con canales (u, v). Devuelve el flujo del cuadro espejado."""
    espejado = flujo[:, ::-1, :].copy()
    espejado[..., 0] *= -1                   # u cambia de signo
    return espejado

H = W = 96
yy, xx = np.mgrid[0:H, 0:W]
bulto = lambda cx, cy: (255 * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * 8 ** 2))).astype(np.uint8)
onset, apex = bulto(40, 48), bulto(42, 49)                     # se mueve (+2, +1)
flujo = cv2.calcOpticalFlowFarneback(onset, apex, None, 0.5, 3, 15, 3, 5, 1.2, 0)

# Camino A: calcular el flujo en las imágenes espejadas
fA = cv2.calcOpticalFlowFarneback(onset[:, ::-1].copy(), apex[:, ::-1].copy(), None, 0.5, 3, 15, 3, 5, 1.2, 0)
# Camino B: espejar el flujo ya calculado con la regla u' = -u
fB = espejo_con_flujo(flujo)
zona = onset[:, ::-1] > 100
print("u medio (A, imágenes espejadas):", fA[..., 0][zona].mean().round(2), "| (B, regla):", fB[..., 0][zona].mean().round(2))
print("v medio (A):", fA[..., 1][zona].mean().round(2), "| (B):", fB[..., 1][zona].mean().round(2))
# Si NO invirtieras u, obtendrías +2 en vez de -2: un ejemplo físicamente incorrecto.
```

---

## 7. Ruta práctica recomendada

1. **Mide primero** el desbalance (`05_validar_dataset.py` imprime la razón mayor/menor).
2. Entrena **sin** corrección y mira UAR/UF1 por clase ([[D07-evaluacion]]); es tu línea base.
3. Prueba **pesos por clase** (lo más simple).
4. Si las clases raras son muy raras, añade **aumento de datos** y, si hace falta, muestreo ponderado.
5. Compara con **LOSO** ([[D04-particion-de-datos]]), no con una sola partición.
6. Reporta qué usaste: es parte del resultado.

---

## Resumen

| Concepto | Idea clave |
|:---------|:-----------|
| Paradoja de la exactitud | Con 90 % de una clase, "siempre esa clase" da 90 % y es inútil; el piso de UAR es $1/K$ |
| Pesos por clase | $w_c=N/(K n_c)$; hace que cada clase aporte $N/K$ a la pérdida |
| Muestreo ponderado | Probabilidad $\propto 1/n_c$; ve más ejemplos raros, pero los repite |
| Pérdida focal | $\text{FL}=-(1-p_t)^\gamma\log p_t$; apaga lo fácil y se centra en lo difícil |
| Aumento de datos | Transformaciones que preservan la etiqueta; solo train y después de dividir |
| Límite del aumento | No crea sujetos nuevos; la diversidad de personas se consigue capturando |
| Espejo con flujo | Hay que cambiar el signo de $u$; invertir el tiempo está prohibido |

---

## Ejercicios

**C1.** ¿Por qué usar pesos por clase **y** `WeightedRandomSampler` a la vez suele ser mala idea? ¿Qué efecto esperas en las predicciones?

**C2.** Explica por qué el aumento de datos no sustituye a tener más personas en el dataset, aunque multiplique varias veces el número de imágenes.

**C3.** Un compañero invierte el orden de los cuadros de cada clip para duplicar su dataset de microexpresiones. ¿Por qué es un error conceptual y no solo "otra variación"?

**P1.** Con `pesos_por_clase.py`, calcula los pesos para un dataset de conteos $(1200, 300, 100, 50)$. Verifica que $n_c w_c = N/K$ para todas las clases.

**P2.** Usando `perdida_focal.py`, grafica la pérdida focal frente a $p_t\in(0,1)$ para $\gamma\in\{0,1,2,5\}$. ¿Cómo cambia la forma de la curva al subir $\gamma$?

---

## Ver también

- [[D04-particion-de-datos]] — por qué el aumento va después de dividir
- [[D05-preprocesamiento]] — flujo óptico y su espejo
- [[D07-evaluacion]] — UAR y UF1, las métricas que no se dejan engañar por el desbalance
- [[B10-preprocesamiento]] — desbalance y aumento en datos tabulares
- [[B17-regularizacion-dl]] — aumento de datos como regularización
- [[B13-metricas]] — precisión, recall y F1

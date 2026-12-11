---
tags: [datasets, pytorch, dataset, dataloader, imagefolder, transforms, batches, keras, secuencias, IPN]
area: datasets-imagenes
tema: "Cómo Python carga un dataset de imágenes"
subtemas: [protocolo-dataset, getitem-len, imagefolder-por-dentro, dataloader, batch, shuffle, collate, num-workers, dataset-propio-csv, dataset-de-secuencias, keras]
related: ["[[D01-que-es-un-dataset-de-imagenes]]", "[[D05-preprocesamiento]]", "[[D06-desbalance-y-aumento-de-datos]]", "[[D08-organizacion-en-disco]]", "[[B23-pytorch]]", "[[B18-cnn]]"]
created: 2026-12-11
fecha: 2026-12-11
---

# Cómo Python carga un dataset de imágenes

> Cuando dices "usa este dataset" y Python lo hace, no hay nada mágico: hay un objeto con dos métodos que responde a dos preguntas — *¿cuántas muestras hay?* y *dame la muestra número $i$*. Esta nota abre ese objeto. Cuando lo entiendas, podrás convertir **cualquier** organización de carpetas en un dataset que la red consuma, y también leer el código de los datasets que descargan las librerías.

---

## 1. El protocolo de dos métodos

En PyTorch, un dataset es cualquier objeto que implemente:

| Método | Pregunta que responde | Devuelve |
|:-------|:----------------------|:---------|
| `__len__(self)` | ¿Cuántas muestras tienes? | un entero $N$ |
| `__getitem__(self, i)` | Dame la muestra número $i$ | normalmente `(imagen, etiqueta)` |

Eso es todo. `torchvision.datasets.CIFAR10`, `ImageFolder` o tu propia clase son iguales de cara al resto del sistema. Un `DataLoader` solo necesita llamar a esos dos métodos.

```
              ┌───────────────────────────────┐
carpetas/CSV ─►  Dataset (__len__, __getitem__)│─► muestra (x_i, y_i)
              └───────────────────────────────┘
                              │ se agrupan de B en B
                              ▼
                     ┌─────────────────┐
                     │   DataLoader    │──► batch: X (B,C,H,W), y (B,)
                     └─────────────────┘
                              │
                              ▼
                       red neuronal
```

Dos ideas importantes sobre el diseño:

- El dataset **no carga todas las imágenes en memoria** al crearse; guarda una lista de rutas y etiquetas, y abre el archivo solo cuando `__getitem__` lo pide (*carga perezosa*). Por eso un dataset de 30 GB puede usarse con 8 GB de RAM.
- `__getitem__` es donde se aplican las transformaciones (`transform`): redimensionar, convertir a tensor, aumento aleatorio.

---

## 2. `ImageFolder` por dentro: reconstruirlo en 25 líneas

Para que no sea una caja negra, escribimos nuestra propia versión y comprobamos que coincide con la de `torchvision` sobre la estructura creada por `02_construir_dataset.py`.

```python title:"mi_imagefolder.py"
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import datasets, transforms

EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

class MiImageFolder(Dataset):
    def __init__(self, raiz, transform=None):
        raiz = Path(raiz)
        # 1) Clases = subcarpetas de primer nivel, en orden alfabético
        self.classes = sorted(p.name for p in raiz.iterdir() if p.is_dir())
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        # 2) Lista de (ruta, etiqueta): se recorre TODO una vez, pero sin abrir las imágenes
        self.samples = []
        for c in self.classes:
            for f in sorted((raiz / c).rglob("*")):
                if f.suffix.lower() in EXT:
                    self.samples.append((f, self.class_to_idx[c]))
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        ruta, etiqueta = self.samples[i]
        imagen = Image.open(ruta).convert("L")        # AQUÍ se lee el archivo (carga perezosa)
        if self.transform:
            imagen = self.transform(imagen)
        return imagen, etiqueta

tf = transforms.Compose([transforms.Grayscale(), transforms.ToTensor()])
raiz = "dataset/train"                                  # creado por 02_construir_dataset.py
propio, oficial = MiImageFolder(raiz, tf), datasets.ImageFolder(raiz, tf)

print("clases iguales        :", propio.classes == oficial.classes)
print("mismo nº de muestras  :", len(propio), "==", len(oficial))
x1, y1 = propio[0]
x2, y2 = oficial[0]
print("primera muestra igual :", torch.equal(x1, x2), "| etiqueta:", y1, y2)
print("forma de una muestra  :", tuple(x1.shape), "| tipo:", x1.dtype, "| rango:", (x1.min().item(), x1.max().item()))
```

Observa las tres cosas que explican "magia" del dataset descargado: **clases por orden alfabético**, **lista de pares (ruta, etiqueta)** y **lectura del archivo en el momento de pedirlo**.

---

## 3. Qué hace `transforms.ToTensor()` y la cadena de transformaciones

`ToTensor()` convierte una imagen PIL/NumPy $(H,W,C)$ `uint8` en un tensor $(C,H,W)$ `float32` dividiendo entre 255 (ver [[D01-que-es-un-dataset-de-imagenes]]). Las transformaciones se encadenan con `Compose` y **el orden importa**:

```
PIL.Image ──► Resize ──► (aumento aleatorio solo en train) ──► ToTensor ──► Normalize ──► tensor
```

- `Normalize(mean, std)` va **después** de `ToTensor` porque opera sobre valores en $[0,1]$.
- El aumento aleatorio va **antes** de `ToTensor` (opera sobre la imagen PIL) y **solo en train** ([[D06-desbalance-y-aumento-de-datos]]).

---

## 4. El `DataLoader`: de muestras a batches

El `DataLoader` recorre el dataset y entrega **lotes**. Parámetros importantes:

| Parámetro | Qué hace | Recomendación |
|:----------|:---------|:--------------|
| `batch_size=B` | Cuántas muestras por lote | 16–64 para imágenes pequeñas; limitado por la memoria |
| `shuffle=True` | Baraja el orden **cada época** | Sí en train; **No** en val/test (para que la evaluación sea reproducible) |
| `num_workers` | Procesos que cargan datos en paralelo | 0 en pruebas; 2–8 al entrenar con muchos archivos |
| `drop_last` | Descarta el último lote incompleto | Útil con `BatchNorm` si el último lote queda con 1 muestra |
| `sampler` | Reemplaza a `shuffle` con un muestreo propio | Para el muestreo ponderado ([[D06-desbalance-y-aumento-de-datos]]) |
| `collate_fn` | Cómo apilar las muestras en un lote | Solo si las muestras tienen forma distinta |

Cuántas iteraciones hay por época (con $N$ muestras y lotes de $B$):

$$
\text{iteraciones por época}=\left\lceil \frac{N}{B}\right\rceil
$$

Con $N=480$ y $B=32$: $\lceil 480/32\rceil = 15$. Con $N=500$: $\lceil 15.6\rceil = 16$ (el último lote tiene $500-15\cdot32=20$ muestras, o se descarta si `drop_last=True`).

**¿Por qué barajar en train?** Si el dataset está ordenado por clase, los primeros lotes serían todos "enojo", luego todos "feliz"…: el gradiente de cada paso empujaría la red en una sola dirección, y entrenaría de forma inestable. Barajar hace que cada lote sea una muestra representativa del conjunto.

```python title:"dataloader_en_accion.py"
import math

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

tf = transforms.Compose([transforms.Grayscale(), transforms.ToTensor()])
train = datasets.ImageFolder("dataset/train", transform=tf)
val = datasets.ImageFolder("dataset/val", transform=tf)

torch.manual_seed(0)                                      # reproducibilidad de la barajada
dl_train = DataLoader(train, batch_size=32, shuffle=True, drop_last=False)
dl_val = DataLoader(val, batch_size=32, shuffle=False)

N, B = len(train), 32
print(f"N={N}, B={B} -> iteraciones esperadas = {math.ceil(N / B)}, reales = {len(dl_train)}")

X, y = next(iter(dl_train))
print("batch X:", tuple(X.shape), X.dtype, "| batch y:", tuple(y.shape), y.dtype)
print("clases en este lote:", torch.bincount(y, minlength=len(train.classes)).tolist(),
      "(shuffle=True: mezcladas)")

# El orden cambia cada época con shuffle=True, y es igual en val (shuffle=False)
epoca1 = next(iter(dl_train))[1][:5].tolist()      # etiquetas del primer lote, época 1
epoca2 = next(iter(dl_train))[1][:5].tolist()      # ... y de la época 2 (otra barajada)
print("dos épocas, primeras etiquetas:", epoca1, epoca2)
yv1 = next(iter(dl_val))[1][:5].tolist(); yv2 = next(iter(dl_val))[1][:5].tolist()
print("val determinista:", yv1 == yv2)

# El último lote es más pequeño cuando N no es múltiplo de B
tamanos = [len(yb) for _, yb in dl_train]
print("tamaños de los lotes:", tamanos[:3], "...", tamanos[-1])
```

---

## 5. Cuando las etiquetas viven en un CSV: dataset propio

Es el caso del **esquema B** de [[D08-organizacion-en-disco]]: imágenes en una carpeta y un `manifiesto.csv` con sujeto, clase y partición. Escribimos un `Dataset` que lee la tabla y filtra por partición. Es lo mismo que `ImageFolder`, solo que la lista `samples` se construye desde el CSV:

```python title:"dataset_desde_csv.py"
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

class DatasetCSV(Dataset):
    def __init__(self, raiz, particion, clases, transform=None):
        df = pd.read_csv(f"{raiz}/manifiesto.csv")
        self.df = df[df["particion"] == particion].reset_index(drop=True)   # filtra train/val/test
        self.raiz, self.particion, self.transform = raiz, particion, transform
        self.idx = {c: i for i, c in enumerate(clases)}                     # nombre -> índice

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        fila = self.df.iloc[i]
        ruta = f"{self.raiz}/{self.particion}/{fila['clase']}/{fila['archivo'].replace('/', '_')}"
        img = Image.open(ruta).convert("L")
        if self.transform:
            img = self.transform(img)
        # Devolvemos también el sujeto: útil para analizar errores por persona
        return img, self.idx[fila["clase"]], fila["sujeto"]

clases = ["enojo", "feliz", "sorpresa"]                      # ¡orden FIJO y guardado!
ds = DatasetCSV("dataset", "val", clases, transforms.ToTensor())
print("muestras en val:", len(ds), "| sujetos:", sorted(ds.df["sujeto"].unique()))

# El DataLoader no sabe qué es un 'sujeto' (cadena): el collate por defecto la deja como lista
X, y, s = next(iter(DataLoader(ds, batch_size=4)))
print("X:", tuple(X.shape), "| y:", y.tolist(), "| sujetos del lote:", list(s))
```

> [!important] Fija el orden de las clases
> Con `ImageFolder` el orden sale de las carpetas; con un CSV **tú lo decides**. Guarda la lista `clases` en un archivo (`clases.json`) junto al modelo entrenado. Si más adelante el orden cambia, la salida "1" del modelo significará otra clase y tendrás un error silencioso.

---

## 6. Un dataset de secuencias: clips → flujo óptico

Para microexpresiones, la muestra es un clip. `__getitem__` lee los cuadros *onset* y *apex* (los índices vienen del manifiesto), calcula el flujo y devuelve un tensor de 2 canales. Mostramos el mecanismo con cuadros sintéticos para que sea ejecutable:

```python title:"dataset_de_secuencias.py"
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

class DatasetFlujo(Dataset):
    """Cada muestra = un clip (carpeta de cuadros). Devuelve el flujo onset->apex (2, H, W)."""
    def __init__(self, raiz, tabla, clases):
        self.raiz, self.t = Path(raiz), tabla.reset_index(drop=True)
        self.idx = {c: i for i, c in enumerate(clases)}

    def __len__(self):
        return len(self.t)

    def __getitem__(self, i):
        f = self.t.iloc[i]
        carpeta = self.raiz / f["clip"]
        a = cv2.imread(str(carpeta / f"frame_{f['onset']:04d}.png"), cv2.IMREAD_GRAYSCALE)
        b = cv2.imread(str(carpeta / f"frame_{f['apex']:04d}.png"), cv2.IMREAD_GRAYSCALE)
        flujo = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 3, 15, 3, 5, 1.2, 0)   # (H, W, 2)
        x = torch.from_numpy(flujo.transpose(2, 0, 1).astype(np.float32))              # (2, H, W)
        return x, self.idx[f["clase"]]

# --- Datos sintéticos: 3 clips con un "bulto" que se desplaza distinto según la clase ---
H = W = 64
yy, xx = np.mgrid[0:H, 0:W]
bulto = lambda cx, cy: (255 * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * 6 ** 2))).astype(np.uint8)
desplazamiento = {"feliz": (2, 0), "enojo": (0, 2), "sorpresa": (-2, -2)}

with tempfile.TemporaryDirectory() as t:
    filas = []
    for k, (clase, (dx, dy)) in enumerate(desplazamiento.items()):
        carpeta = Path(t) / f"clip_{k:03d}"; carpeta.mkdir()
        cv2.imwrite(str(carpeta / "frame_0000.png"), bulto(32, 32))
        cv2.imwrite(str(carpeta / "frame_0005.png"), bulto(32 + dx, 32 + dy))
        filas.append({"clip": carpeta.name, "clase": clase, "onset": 0, "apex": 5})

    ds = DatasetFlujo(t, pd.DataFrame(filas), list(desplazamiento))
    X, y = next(iter(DataLoader(ds, batch_size=3)))
    print("batch de flujo:", tuple(X.shape), "(B, 2 canales u/v, H, W)")
    for j, c in enumerate(desplazamiento):
        zona = bulto(32, 32) > 100
        print(f"{c:9s}  u medio={X[j, 0][torch.from_numpy(zona)].mean():+.2f}  v medio={X[j, 1][torch.from_numpy(zona)].mean():+.2f}")
```

La red que consuma este tensor debe tener **2 canales de entrada** en la primera convolución: `nn.Conv2d(2, 16, 3)` en lugar de `nn.Conv2d(1, 16, 3)`. Observa en la salida que el flujo de cada clase "huele" distinto: ahí está la señal que la red aprenderá, sin depender de quién sea la persona.

---

## 7. Equivalente en Keras

Si prefieres TensorFlow/Keras, la estructura `train/clase/archivo` (esquema A de [[D08-organizacion-en-disco]]) se lee con una sola llamada. (Se muestra como referencia; el código de esta carpeta se verificó con PyTorch.)

```python title:"keras_equivalente.py (referencia)"
# Requiere tensorflow:  pip install tensorflow
# import tensorflow as tf
# train = tf.keras.utils.image_dataset_from_directory(
#     "dataset/train", labels="inferred", label_mode="int",
#     color_mode="grayscale", image_size=(48, 48), batch_size=32, shuffle=True, seed=0)
# print(train.class_names)          # mismo orden alfabético que ImageFolder
# for X, y in train.take(1):
#     print(X.shape, y.shape)       # (32, 48, 48, 1) (32,)   <- OJO: Keras usa (B, H, W, C)
```

---

## 8. Errores frecuentes y cómo diagnosticarlos

| Síntoma | Causa probable | Cómo comprobar |
|:--------|:---------------|:---------------|
| `Found no valid file for the classes ...` | Carpeta de clase vacía o con extensiones raras | `ls` de la carpeta; revisar `EXT` |
| Entrena bien pero predice siempre la misma clase | Desbalance o etiquetas mal asignadas | `Counter(dataset.targets)`; ver una imagen por clase |
| Error de forma `mat1 and mat2 shapes cannot be multiplied` | Imágenes de tamaño distinto a lo que espera la capa lineal | Imprimir `X.shape`; añadir `Resize` |
| Exactitud en val "mágica" (99 %) | Fuga de datos | `05_validar_dataset.py` ([[D04-particion-de-datos]]) |
| Resultados distintos en cada ejecución | Sin semilla fija / `shuffle` aleatorio | `torch.manual_seed(...)` |
| Cada época tarda muchísimo | Se decodifican miles de PNG en cada época | Preprocesar una vez y guardar `.npy`; subir `num_workers` |
| `num_workers>0` falla en Windows | Falta el guard `if __name__ == "__main__":` | Envolver el script |

> [!tip] El mejor diagnóstico
> Antes de entrenar, guarda un **mosaico** de 16 muestras de un lote con sus etiquetas escritas encima (`matplotlib.pyplot.imshow`). Un error de etiquetas, de orientación o de normalización se ve en 5 segundos y ahorra horas.

---

## Resumen

| Concepto | Idea clave |
|:---------|:-----------|
| `Dataset` | Objeto con `__len__` y `__getitem__`; lee el archivo solo al pedirlo (carga perezosa) |
| `ImageFolder` | Lista (ruta, etiqueta) con clases en orden alfabético; se puede reescribir en 25 líneas |
| `transform` | Cadena: Resize → aumento (solo train) → `ToTensor` → `Normalize` |
| `DataLoader` | Agrupa en batches $(B,C,H,W)$; iteraciones $=\lceil N/B\rceil$; `shuffle` solo en train |
| Dataset con CSV | Mismo patrón; **fija y guarda el orden de las clases** |
| Dataset de secuencias | `__getitem__` lee cuadros, calcula flujo y devuelve $(2,H,W)$; la red usa 2 canales de entrada |
| Diagnóstico | Mosaico de muestras y comprobación de formas antes de entrenar |

---

## Ejercicios

**C1.** ¿Qué significa que un `Dataset` use "carga perezosa" y por qué permite trabajar con datasets más grandes que la memoria RAM?

**C2.** ¿Por qué `shuffle=True` en train y `shuffle=False` en val/test? ¿Qué se pierde si barajas el test?

**C3.** Tu red espera entradas de $48\times48$ y una imagen llega de $64\times64$. Explica qué error aparece y en qué capa, y cómo lo evitas con una transformación.

**P1.** Extiende `MiImageFolder` para que, además de `(imagen, etiqueta)`, devuelva el nombre del archivo. Úsalo para listar los nombres de los 5 primeros errores de un clasificador en val.

**P2.** Modifica `dataset_de_secuencias.py` para que `__getitem__` devuelva además la magnitud del flujo como tercer canal, produciendo tensores $(3,H,W)$. ¿Cuántos canales debe tener ahora la primera convolución?

---

## Ver también

- [[D01-que-es-un-dataset-de-imagenes]] — qué hay dentro de los datasets descargados
- [[D05-preprocesamiento]] — transformaciones y flujo óptico
- [[D06-desbalance-y-aumento-de-datos]] — `WeightedRandomSampler` y aumento
- [[D08-organizacion-en-disco]] — las estructuras de carpetas que este dataset consume
- [[B23-pytorch]] — `Dataset`, `DataLoader` y el loop de entrenamiento
- [[B18-cnn]] — la red que recibe los batches

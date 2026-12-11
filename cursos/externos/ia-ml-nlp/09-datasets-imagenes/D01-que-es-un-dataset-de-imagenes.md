---
tags: [datasets, imagenes, tensores, etiquetas, fundamentos, microexpresiones, IPN]
area: datasets-imagenes
tema: "Qué es un dataset de imágenes y qué le pide una red neuronal"
subtemas: [muestra, etiqueta, metadatos, tensor-imagen, tamaño-fijo, formatos-descargados, hipotesis-iid]
related: ["[[B09-fundamentos-ml]]", "[[03-ciclo-de-vida-del-dato]]", "[[B18-cnn]]", "[[B23-pytorch]]", "[[D02-diseno-del-problema-y-clases]]", "[[D08-organizacion-en-disco]]"]
created: 2026-12-11
fecha: 2026-12-11
---

# Qué es un dataset de imágenes y qué le pide una red neuronal

> Una red neuronal no "ve" fotos: recibe números. Todo lo que hace falta para entrenarla es una lista muy grande de pares *(imagen, etiqueta)* organizada de forma que Python pueda recorrerla sin ambigüedad. Esta nota explica qué es exactamente ese objeto, por qué los datasets descargados "no se entienden" al abrir la carpeta, y qué exige la red para aceptar tus datos.

---

## 1. La idea: un dataset es una lista de ejemplos resueltos

En aprendizaje supervisado nunca le decimos a la red *cómo* reconocer una expresión. Le mostramos miles de ejemplos ya resueltos y dejamos que ajuste sus pesos. Formalmente, un dataset es un conjunto

$$
\mathcal{D} = \{(\mathbf{x}_i,\, y_i)\}_{i=1}^{N}
$$

donde:

- $N$ es el número de muestras (cuántas imágenes tienes),
- $\mathbf{x}_i$ es la **entrada** de la muestra $i$ (aquí, una imagen convertida a números),
- $y_i \in \{1,\dots,K\}$ es la **etiqueta** (la clase correcta: *feliz*, *enojo*, *sorpresa*…) y $K$ es el número de clases.

Casi siempre se añade un tercer elemento que **no entra a la red** pero es vital para organizar bien los datos: los **metadatos** $m_i$ (¿de qué persona es?, ¿de qué video viene?, ¿en qué fotograma?, ¿quién la etiquetó?). Así que, en la práctica, cada muestra es una tripleta:

$$
\text{muestra}_i = (\mathbf{x}_i,\ y_i,\ m_i)
$$

> [!important] La idea más importante de toda esta carpeta
> Los metadatos no sirven para entrenar, sirven para **no engañarte**. Más adelante verás ([[D04-particion-de-datos]]) que el sujeto al que pertenece cada foto decide si tu evaluación es honesta o inflada.

### ¿Por qué un dataset "bueno" es más que muchas fotos?

La teoría de aprendizaje estadístico supone que las muestras son **independientes y se extraen de la misma distribución** (hipótesis *i.i.d.*). Cuando entrenas y luego pruebas con datos "nuevos", lo haces suponiendo que los datos de prueba son tan distintos de los de entrenamiento como lo serán los datos reales del futuro. Si cinco fotos casi idénticas de la misma persona están repartidas entre entrenamiento y prueba, esa suposición se rompe: la prueba ya no es "nueva". Casi todos los errores graves al armar datasets son violaciones de esta hipótesis.

---

## 2. Una imagen es un tensor de números

Una imagen digital es una cuadrícula de **píxeles**. Cada píxel guarda una intensidad entre 0 (negro) y 255 (blanco) en un byte (`uint8`).

- **Escala de grises:** una matriz de tamaño $H \times W$ (alto × ancho).
- **Color RGB:** tres matrices apiladas (rojo, verde, azul): tamaño $H \times W \times 3$.

$$
\mathbf{x} \in \{0,1,\dots,255\}^{H \times W \times C}
$$

con $C=1$ (gris) o $C=3$ (color). El número de valores que la red recibe por imagen es $H\cdot W\cdot C$. Ejemplo hecho a mano:

- Una imagen de $48\times 48$ en gris: $48\cdot 48\cdot 1 = 2{,}304$ números.
- La misma en color: $48\cdot 48\cdot 3 = 6{,}912$ números.
- Una de $224\times 224$ en color (tamaño típico de ImageNet): $150{,}528$ números.

```python title:"imagen_a_numeros.py"
import numpy as np
from PIL import Image

# Creamos una "foto" de 6x6 para ver los números (un gradiente de izquierda a derecha)
base = np.tile(np.linspace(0, 255, 6).astype(np.uint8), (6, 1))
Image.fromarray(base).save("mini.png")

# Leer una imagen = convertirla en un arreglo de NumPy
img = np.array(Image.open("mini.png"))
print("forma  :", img.shape)       # (6, 6)        -> alto, ancho
print("tipo   :", img.dtype)       # uint8         -> enteros 0..255
print("mínimo :", img.min(), "máximo:", img.max())
print(img)
```

### El orden de los ejes importa (y confunde a todos)

| Librería | Orden de ejes | Rango típico |
|:---------|:--------------|:-------------|
| PIL / OpenCV / NumPy | $(H, W, C)$ | `uint8` 0–255 |
| PyTorch (`ToTensor`) | $(C, H, W)$ | `float32` 0.0–1.0 |
| Keras / TensorFlow | $(H, W, C)$ | `float32` (tú decides la escala) |

PyTorch exige $(C,H,W)$ porque las convoluciones recorren primero los canales. La transformación `transforms.ToTensor()` hace dos cosas a la vez: **reordena los ejes** y **divide entre 255**. Si olvidas eso, la red recibirá números enormes y entrenará mal.

### Un *batch* añade un eje más

La red no procesa una imagen a la vez sino un lote (*batch*) de $B$ imágenes. El tensor que realmente entra tiene forma $(B, C, H, W)$. Con $B=32$ imágenes en gris de $48\times48$: $(32, 1, 48, 48)$.

---

## 3. Por qué todas las imágenes deben medir lo mismo

Esta es la primera exigencia de la red y la causa de que "preparar el dataset" sea un trabajo en sí mismo. Hay dos razones.

**Razón 1 — apilar en un batch.** Para formar el tensor $(B,C,H,W)$ todas las imágenes del lote deben tener el mismo $H$ y $W$. Si una mide $48\times48$ y otra $64\times64$, no se pueden apilar.

**Razón 2 — la capa final tiene un tamaño fijo.** Después de las convoluciones, una red como la del ejemplo hace `Flatten` y entra a una capa lineal. Esa capa tiene una matriz de pesos de forma $(\text{entradas}, K)$ definida **al construir la red**:

$$
\text{entradas} = C_{\text{salida}} \cdot \frac{H}{4}\cdot\frac{W}{4}
$$

(el `/4` viene de dos capas de *max-pooling* de factor 2). Con $C_{\text{salida}}=32$ y $H=W=48$: $32\cdot 12 \cdot 12 = 4{,}608$ entradas. Si una imagen llega con otro tamaño, el número de entradas cambia y la multiplicación matricial **no se puede hacer**. Por eso se hace `Resize` a un tamaño fijo antes de entrar a la red (ver [[D05-preprocesamiento]]).

---

## 4. La etiqueta: del nombre al número

La red no entiende la palabra "feliz". Trabaja con índices $0,1,\dots,K-1$. La asignación nombre→índice se llama `class_to_idx`:

```
{'enojo': 0, 'feliz': 1, 'sorpresa': 2}
```

Dos formas de representar la misma etiqueta:

| Representación | Ejemplo para "feliz" ($K=3$) | Quién la usa |
|:---------------|:-----------------------------|:-------------|
| Índice entero | `1` | `CrossEntropyLoss` de PyTorch |
| *One-hot* | `[0, 1, 0]` | Keras con `categorical_crossentropy` |

> [!warning] Cuidado con el orden de las clases
> PyTorch asigna los índices por **orden alfabético** de los nombres de carpeta, no por el orden que tú imaginas. Si guardas `class_to_idx` en un archivo junto al modelo, nunca tendrás dudas de qué significa la salida "1" cuando uses la red meses después.

La red devuelve $K$ números (logits). La clase predicha es el índice del mayor: $\hat{y} = \arg\max_k z_k$.

---

## 5. ¿Qué hay realmente dentro de un dataset "descargado"?

Aquí está la duda que motivó esta carpeta: cuando una clase de Python dice "usa este dataset, ya está en la red" y lo baja a tu disco, la carpeta resultante **no se parece** a una carpeta de fotos. Eso es normal: la librería descarga el dataset en el **formato interno más cómodo para ella**, no en el más cómodo para que lo leas tú. Tres casos reales:

| Dataset | Qué se descarga | Cómo guarda las imágenes |
|:--------|:----------------|:-------------------------|
| **MNIST** | 4 archivos `.gz` (formato "idx") | Un solo archivo binario con *todas* las imágenes seguidas, y otro con *todas* las etiquetas |
| **CIFAR-10** | `cifar-10-python.tar.gz` → carpeta `cifar-10-batches-py/` con `data_batch_1` … `test_batch` | Archivos *pickle* de Python: un diccionario con una matriz `data` de $N\times3072$ y una lista `labels` |
| **FER2013** | `fer2013.csv` | Una fila por imagen: columna `emotion`, columna `pixels` (2,304 números separados por espacios) y columna `Usage` (Training / PublicTest / PrivateTest) |

Es decir: **la partición, las etiquetas y los píxeles están dentro de archivos binarios o de texto**, y la clase `Dataset` de la librería sabe leerlos y entregarte `(imagen, etiqueta)` cuando se lo pides. No hay magia: tú puedes hacer lo mismo con tu propia organización (ver [[D08-organizacion-en-disco]] y [[D09-como-python-carga-el-dataset]]).

Veamos cómo se ve "por dentro" un formato tipo CIFAR y un formato tipo FER2013. Los creamos nosotros para que el código sea ejecutable sin descargar nada:

```python title:"abrir_formatos_de_datasets.py"
import pickle
import numpy as np

rng = np.random.default_rng(0)

# --- Formato tipo CIFAR-10: un pickle con 'data' y 'labels' ---
lote = {
    "data": rng.integers(0, 256, size=(4, 3 * 8 * 8), dtype=np.uint8),  # 4 imágenes 8x8 en color, "aplanadas"
    "labels": [1, 0, 2, 1],
}
with open("data_batch_demo", "wb") as f:
    pickle.dump(lote, f)

with open("data_batch_demo", "rb") as f:
    d = pickle.load(f)
print("CIFAR-like: data =", d["data"].shape, "| labels =", d["labels"])

# Para ver la primera imagen hay que desaplanar: (3072,) -> (3, 32, 32) en CIFAR real
primera = d["data"][0].reshape(3, 8, 8).transpose(1, 2, 0)   # (C,H,W) -> (H,W,C)
print("Primera imagen ya como imagen:", primera.shape)

# --- Formato tipo FER2013: texto con píxeles separados por espacios ---
fila = "3," + " ".join(str(v) for v in rng.integers(0, 256, 48 * 48)) + ",Training"
emocion, pixeles, uso = fila.split(",")
cara = np.array(pixeles.split(), dtype=np.uint8).reshape(48, 48)
print("FER-like: emoción =", emocion, "| uso =", uso, "| imagen =", cara.shape)
```

Observa el patrón: **datos aplanados + metadatos de forma + etiquetas**. Todo dataset de imágenes, por raro que parezca, se reduce a eso.

---

## 6. Qué características mínimas debe cumplir tu dataset

Antes de profundizar en cada punto en las siguientes notas, este es el contrato mínimo que la red (y la evaluación honesta) esperan:

| # | Requisito | Dónde se explica |
|:-:|:----------|:-----------------|
| 1 | Cada imagen tiene **una etiqueta confiable** | [[D03-captura-y-etiquetado]] |
| 2 | Todas las imágenes tienen **el mismo tamaño y canales** | [[D05-preprocesamiento]] |
| 3 | Hay **suficientes ejemplos por clase** y variedad de personas | [[D02-diseno-del-problema-y-clases]] |
| 4 | Está dividido en **train / val / test sin que una persona aparezca en dos** | [[D04-particion-de-datos]] |
| 5 | Se conoce y trata el **desbalance** entre clases | [[D06-desbalance-y-aumento-de-datos]] |
| 6 | Se evalúa con **métricas adecuadas** | [[D07-evaluacion]] |
| 7 | Está **organizado en disco** de forma que Python lo lea sin ambigüedad | [[D08-organizacion-en-disco]] |

---

## Resumen

| Concepto | Idea clave |
|:---------|:-----------|
| Dataset | Lista de muestras $(\mathbf{x}_i, y_i, m_i)$: entrada, etiqueta y metadatos |
| Imagen | Tensor $H\times W\times C$ de enteros 0–255; PyTorch la usa como $(C,H,W)$ en $[0,1]$ |
| Tamaño fijo | Necesario para apilar en batches y porque la capa final espera un número fijo de entradas |
| Etiqueta | Se guarda como nombre (carpeta/CSV) y la librería la convierte a índice con `class_to_idx` |
| Datasets descargados | Se guardan en formatos binarios/CSV internos; una clase `Dataset` los traduce a pares |
| Hipótesis i.i.d. | Entrenamiento y prueba deben ser independientes; romperla produce evaluaciones infladas |

---

## Ejercicios

**C1.** Explica con tus palabras por qué una red convolucional con capa lineal final no puede recibir imágenes de dos tamaños distintos sin un paso previo. ¿Qué cambia en la matriz de pesos de la capa lineal?

**C2.** ¿Qué diferencia hay entre una etiqueta y un metadato? Da un ejemplo de metadato que nunca entra a la red pero que cambia cómo debes dividir los datos.

**C3.** PyTorch asigna los índices de clase por orden alfabético de carpeta. Si entrenas con carpetas `{feliz, enojo, sorpresa}` y luego alguien añade `asco`, ¿qué le pasa a los índices ya existentes y por qué eso puede romper un modelo guardado?

**P1.** Calcula a mano cuántos números recibe la red por imagen y cuántos por batch de 64 para: (a) $48\times48$ gris, (b) $96\times96$ RGB, (c) $224\times224$ RGB. Verifica con `torch.zeros(64, C, H, W).numel()`.

**P2.** Crea 10 imágenes aleatorias de $8\times8$ y guárdalas en un pickle con el mismo esquema `{"data": ..., "labels": ...}` que CIFAR. Escribe una función que lea el pickle y devuelva la imagen $i$ en formato $(H,W,C)$ junto con su etiqueta.

---

## Ver también

- [[03-ciclo-de-vida-del-dato]] — qué es un dato en ML y cómo se mueve por un pipeline
- [[B09-fundamentos-ml]] — aprendizaje supervisado, generalización y la hipótesis i.i.d.
- [[B18-cnn]] — la red que consumirá estos tensores
- [[B23-pytorch]] — tensores, `Dataset` y `DataLoader` en PyTorch
- [[D02-diseno-del-problema-y-clases]] — siguiente nota: decidir qué clases y cuántos datos necesitas

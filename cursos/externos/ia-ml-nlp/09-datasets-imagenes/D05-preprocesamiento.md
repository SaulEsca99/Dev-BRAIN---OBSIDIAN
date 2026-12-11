---
tags: [datasets, preprocesamiento, deteccion-de-rostro, alineacion, normalizacion, flujo-optico, lucas-kanade, microexpresiones, IPN]
area: datasets-imagenes
tema: "Preprocesamiento de imágenes y secuencias faciales"
subtemas: [pipeline, deteccion-facial, alineacion-por-ojos, escala-de-grises, interpolacion, normalizacion, flujo-optico, lucas-kanade, farneback, secuencias]
related: ["[[D01-que-es-un-dataset-de-imagenes]]", "[[D03-captura-y-etiquetado]]", "[[D04-particion-de-datos]]", "[[B10-preprocesamiento]]", "[[B01-algebra-lineal]]", "[[B08-matematicas-senales]]", "[[B18-cnn]]"]
created: 2026-12-11
fecha: 2026-12-11
---

# Preprocesamiento de imágenes y secuencias faciales

> Las imágenes crudas llegan con caras en posiciones distintas, tamaños distintos y luz distinta. Si dejas que la red lidie con todo eso, gastará su capacidad aprendiendo *dónde está la cara* en lugar de *qué expresión tiene*. El preprocesamiento elimina las variaciones que no te interesan para que la red vea solo la que sí te interesa. Esta nota recorre el pipeline paso a paso, con la matemática de cada paso y, para microexpresiones, cómo pasar de cuadros sueltos a **movimiento** con flujo óptico.

---

## 1. El pipeline y su orden

```
cuadro crudo
   │
   ▼
1. Detectar el rostro ───────────► recorte aproximado
   │
   ▼
2. Alinear (rotar/escalar por los ojos) ─► rostro "de frente y centrado"
   │
   ▼
3. Recortar a una región fija y redimensionar ─► H × W fijo
   │
   ▼
4. Escala de grises (opcional)
   │
   ▼
5. Normalizar valores (media 0, desv. 1)  ◄── estadísticos SOLO de train
   │
   ▼
(Secuencias) 6. Elegir cuadros y calcular movimiento (flujo óptico)
```

Los pasos 1–4 son **deterministas y no aprenden nada de los datos**: pueden aplicarse a todo el dataset **una sola vez**, antes de dividir o después, sin riesgo de fuga. El paso 5 sí usa estadísticas del conjunto, por eso se calcula **solo con train** (ver [[D04-particion-de-datos]]).

---

## 2. Detectar el rostro

Hay detectores clásicos (cascadas de Haar de OpenCV: rápidas, menos robustas) y detectores basados en redes (por ejemplo los de MediaPipe, RetinaFace o MTCNN: más robustos ante poses y luz). Para el dataset de un curso, la cascada de Haar es suficiente y no requiere GPU.

```python title:"detectar_y_recortar_rostro.py"
import cv2
import numpy as np

def cargar_detector() -> cv2.CascadeClassifier:
    # El archivo XML viene incluido con la instalación estándar de opencv-python
    ruta = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(ruta)
    if detector.empty():
        raise FileNotFoundError(f"No se pudo cargar el detector: {ruta}")
    return detector

def recortar_rostro(gris: np.ndarray, detector, margen: float = 0.15, lado: int = 48):
    """Devuelve el rostro más grande recortado y redimensionado, o None si no hay rostro."""
    cajas = detector.detectMultiScale(gris, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
    if len(cajas) == 0:
        return None
    x, y, w, h = max(cajas, key=lambda c: c[2] * c[3])      # nos quedamos con el más grande
    m = int(margen * w)                                      # margen alrededor de la caja
    x0, y0 = max(x - m, 0), max(y - m, 0)
    x1, y1 = min(x + w + m, gris.shape[1]), min(y + h + m, gris.shape[0])
    return cv2.resize(gris[y0:y1, x0:x1], (lado, lado), interpolation=cv2.INTER_AREA)

detector = cargar_detector()
vacia = np.full((200, 200), 128, dtype=np.uint8)             # imagen sin rostro
print("Imagen sin rostro ->", recortar_rostro(vacia, detector))   # None
# Con una foto real: recortar_rostro(cv2.imread("foto.png", 0), detector).shape  -> (48, 48)
```

> [!warning] Registra los fallos
> Cuando el detector no encuentra rostro (`None`), **no descartes la imagen en silencio**: guarda su nombre en un registro. Si los fallos se concentran en un sujeto o en una clase, tu dataset queda sesgado sin que lo notes.

---

## 3. Alinear el rostro con los ojos

Si una persona inclina la cabeza, la red tendría que aprender cada expresión para cada inclinación. Es más barato **enderezar** el rostro antes. A partir de las posiciones de los dos ojos (obtenidas con un detector de puntos faciales o anotadas), se calcula una **transformación de similitud** (rotación + escala + traslación).

Sea el ojo izquierdo en $(x_i,y_i)$ y el derecho en $(x_d,y_d)$:

$$
\Delta x = x_d - x_i,\qquad \Delta y = y_d - y_i,\qquad
\theta = \operatorname{atan2}(\Delta y,\ \Delta x),\qquad d = \sqrt{\Delta x^2 + \Delta y^2}
$$

- $\theta$ es la inclinación de la línea de los ojos: hay que **girar** la imagen ese ángulo para dejarla horizontal.
- $d$ es la distancia entre ojos; con una distancia objetivo $d^*$ la escala es $s = d^*/d$.

La matriz de rotación + escala alrededor del punto medio $\mathbf{c}$ entre los ojos es:

$$
\mathbf{M} =
\begin{pmatrix}
s\cos\theta & s\sin\theta & (1-s\cos\theta)\,c_x - s\sin\theta\,c_y \\
-s\sin\theta & s\cos\theta & s\sin\theta\,c_x + (1-s\cos\theta)\,c_y
\end{pmatrix}
$$

(es la matriz que construye `cv2.getRotationMatrix2D`) y se aplica a cada píxel con `cv2.warpAffine`.

### Ejemplo hecho a mano

Ojos en $(30,40)$ y $(70,50)$; queremos $d^*=40$ píxeles.

$$
\Delta x = 40,\quad \Delta y = 10,\quad
\theta = \arctan\!\left(\tfrac{10}{40}\right)\approx 14.04^\circ,\quad
d=\sqrt{40^2+10^2}=\sqrt{1700}\approx 41.23,\quad
s=\tfrac{40}{41.23}\approx 0.970
$$

Tras aplicar $\mathbf{M}$ con centro en $(50,45)$, ambos ojos quedan a la misma altura ($y=45$) y a 40 píxeles de distancia: el ojo izquierdo en $(30,45)$ y el derecho en $(70,45)$. (El código de abajo, además, **traslada** el punto medio de los ojos a una posición fija del lienzo de salida, por eso imprime otras coordenadas absolutas; lo que se conserva es que los ojos quedan a la misma altura y a 40 píxeles.)

```python title:"alinear_rostro.py"
import cv2
import numpy as np

def matriz_de_alineacion(ojo_izq, ojo_der, dist_objetivo=40.0, tam=96, altura_ojos=0.40):
    """Rotación + escala que deja los ojos horizontales, a dist_objetivo píxeles, y
    el punto medio de los ojos en (tam/2, altura_ojos*tam)."""
    ojo_izq, ojo_der = np.asarray(ojo_izq, float), np.asarray(ojo_der, float)
    dx, dy = ojo_der - ojo_izq
    angulo = np.degrees(np.arctan2(dy, dx))
    escala = dist_objetivo / np.hypot(dx, dy)
    centro = (ojo_izq + ojo_der) / 2
    M = cv2.getRotationMatrix2D(tuple(centro), angulo, escala)
    M[:, 2] += np.array([tam / 2, altura_ojos * tam]) - centro      # traslación al destino
    return M, angulo, escala

# Ejemplo del texto
M, ang, esc = matriz_de_alineacion((30, 40), (70, 50), dist_objetivo=40, tam=96)
print(f"ángulo = {ang:.2f}°   escala = {esc:.3f}")

aplica = lambda p: M @ np.array([p[0], p[1], 1.0])
oi, od = aplica((30, 40)), aplica((70, 50))
print("ojos tras alinear:", oi.round(2), od.round(2))
print("misma altura:", np.isclose(oi[1], od[1]), "| distancia:", round(float(np.hypot(*(od - oi))), 2))

# Aplicar a una imagen: warpAffine con tamaño de salida fijo
imagen = np.random.default_rng(0).integers(0, 256, (120, 120), dtype=np.uint8)
alineada = cv2.warpAffine(imagen, M, (96, 96), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
print("imagen alineada:", alineada.shape)
```

---

## 4. Escala de grises y tamaño fijo

**Grises.** Se combina el color con pesos que reflejan la sensibilidad del ojo humano:

$$
Y = 0.299\,R + 0.587\,G + 0.114\,B
$$

Reduce el tamaño de la entrada a un tercio y quita información de color que, para expresiones, suele ser irrelevante (e incluso engañosa: el tono de piel y la iluminación). Si la tarea fuera, por ejemplo, detectar rubor, entonces el color sí importaría.

**Redimensionar.** Para reducir una imagen usa `cv2.INTER_AREA` (promedia los píxeles cubiertos y evita *aliasing*); para ampliar, `INTER_LINEAR` o `INTER_CUBIC`. Elige un tamaño pequeño pero suficiente: $48\times48$ (como FER2013) funciona para macroexpresiones; para microexpresiones sutiles suele convenir mantener más resolución, por ejemplo $96\times96$ o $128\times128$, porque los movimientos abarcan pocos píxeles.

---

## 5. Normalización con estadísticos de train

La red entrena mejor cuando las entradas tienen escala parecida: valores cercanos a 0 con desviación cercana a 1 (el descenso de gradiente converge más rápido y de forma más estable). Primero se divide entre 255 (para tener $[0,1]$) y luego se estandariza:

$$
x' = \frac{x-\mu}{\sigma},\qquad
\mu=\frac{1}{M}\sum_{p} x_p,\qquad
\sigma^2=\underbrace{\frac{1}{M}\sum_p x_p^2}_{E[x^2]}-\mu^2
$$

donde la suma recorre **todos los píxeles de todas las imágenes de train** ($M$ píxeles en total). La segunda forma de $\sigma^2$ (*varianza = media de los cuadrados menos cuadrado de la media*) permite calcularla recorriendo las imágenes **una sola vez**, acumulando $\sum x$ y $\sum x^2$ sin cargar todo en memoria.

### Ejemplo hecho a mano

Seis píxeles $\{0,51,102,153,204,255\}/255 = \{0,\,0.2,\,0.4,\,0.6,\,0.8,\,1.0\}$:

$$
\mu = \frac{0+0.2+0.4+0.6+0.8+1.0}{6}=0.5,\qquad
E[x^2]=\frac{0+0.04+0.16+0.36+0.64+1.0}{6}=\frac{2.2}{6}\approx0.3667
$$

$$
\sigma^2 = 0.3667-0.5^2 = 0.1167,\qquad \sigma=\sqrt{0.1167}\approx 0.3416
$$

Un píxel de valor $1.0$ pasa a $x'=(1.0-0.5)/0.3416\approx 1.46$.

```python title:"normalizacion_a_mano.py"
import numpy as np

px = np.array([0, 51, 102, 153, 204, 255]) / 255
mu, e2 = px.mean(), (px ** 2).mean()
var = e2 - mu ** 2
print(f"media={mu:.4f}  E[x²]={e2:.4f}  varianza={var:.4f}  desv={np.sqrt(var):.4f}")
print("1.0 estandarizado ->", round((1.0 - mu) / np.sqrt(var), 3))
print("coincide con np.std:", np.isclose(np.sqrt(var), px.std()))

# Acumulado "en una pasada" sobre muchas imágenes (así lo hace el script 03)
rng = np.random.default_rng(0)
lote = [rng.random((48, 48)) for _ in range(100)]
suma = sum(img.sum() for img in lote)
suma2 = sum((img ** 2).sum() for img in lote)
n = sum(img.size for img in lote)
mu_acum = suma / n
print("desv acumulada:", round(float(np.sqrt(suma2 / n - mu_acum ** 2)), 5),
      "| desv directa:", round(float(np.concatenate([i.ravel() for i in lote]).std()), 5))
```

> [!important] Guarda $\mu$ y $\sigma$
> El mismo $\mu$ y $\sigma$ calculados con train deben aplicarse a val, test y a **cualquier imagen futura** que uses para predecir. Guárdalos junto al modelo.

---

## 6. Secuencias: del cuadro suelto al movimiento

Una microexpresión **es** un movimiento. Una foto de su cuadro apex dice poco porque la cara casi no cambia respecto a la neutra; lo informativo es la **diferencia entre el cuadro de inicio (onset) y el apex**. Hay tres maneras comunes de representar ese movimiento:

| Representación | Qué es | Ventaja | Inconveniente |
|:---------------|:-------|:--------|:--------------|
| Pila de cuadros | Los $T$ cuadros como canales (o con una CNN 3D) | Conserva todo | Mucho dato; sensible a la identidad |
| Diferencia onset–apex | $I_{apex}-I_{onset}$ | Simple y barata | Sensible a cambios de luz |
| **Flujo óptico** | Campo $(u,v)$ de desplazamiento de cada píxel | Describe movimiento, suprime la identidad | Hay que calcularlo; ruidoso con poca textura |

### 6.1 Normalizar la longitud temporal

Los clips tienen distinta duración. Se remuestrean a $T$ cuadros fijos escogiendo índices equiespaciados: `np.linspace(onset, offset, T).round().astype(int)`.

### 6.2 Flujo óptico: derivación

Suponemos que un punto conserva su brillo al moverse (restricción de constancia de brillo):

$$
I(x+u,\ y+v,\ t+1) = I(x,y,t)
$$

Con una aproximación de Taylor de primer orden del lado izquierdo:

$$
I_x\,u + I_y\,v + I_t = 0
$$

donde $I_x, I_y$ son las derivadas espaciales y $I_t$ la temporal. **Una ecuación y dos incógnitas** $(u,v)$ por píxel: es el *problema de apertura* (mirando por un agujero pequeño solo ves el movimiento perpendicular al borde).

**Lucas–Kanade** lo resuelve suponiendo que $(u,v)$ es **constante en una ventana** de $n$ píxeles. Cada píxel $j$ de la ventana aporta una ecuación y se obtiene un sistema sobredeterminado $\mathbf{A}\,\mathbf{w}=\mathbf{b}$ con

$$
\mathbf{A}=\begin{pmatrix} I_{x1} & I_{y1}\\ \vdots & \vdots \\ I_{xn} & I_{yn}\end{pmatrix},\quad
\mathbf{w}=\begin{pmatrix}u\\v\end{pmatrix},\quad
\mathbf{b}=-\begin{pmatrix} I_{t1}\\ \vdots\\ I_{tn}\end{pmatrix}
\quad\Rightarrow\quad
\mathbf{w}=(\mathbf{A}^{\top}\mathbf{A})^{-1}\mathbf{A}^{\top}\mathbf{b}
$$

(mínimos cuadrados, como en [[B01-algebra-lineal]]). Solo funciona si $\mathbf{A}^\top\mathbf{A}$ es invertible, es decir, si la ventana tiene textura en **dos** direcciones.

**Ejemplo a mano.** Ventana de 3 píxeles con $(I_x,I_y,I_t)$ = $(1,0,-1)$, $(0,1,-1)$, $(1,1,-2)$:

$$
\mathbf{A}=\begin{pmatrix}1&0\\0&1\\1&1\end{pmatrix},\quad
\mathbf{b}=\begin{pmatrix}1\\1\\2\end{pmatrix},\quad
\mathbf{A}^{\top}\mathbf{A}=\begin{pmatrix}2&1\\1&2\end{pmatrix},\quad
\mathbf{A}^{\top}\mathbf{b}=\begin{pmatrix}3\\3\end{pmatrix}
$$

$$
\mathbf{w}=\tfrac{1}{3}\begin{pmatrix}2&-1\\-1&2\end{pmatrix}\begin{pmatrix}3\\3\end{pmatrix}=\begin{pmatrix}1\\1\end{pmatrix}
$$

El desplazamiento es $(u,v)=(1,1)$ píxel. Con un poco de ruido en $\mathbf{b}=(1.1,\,0.9,\,2.0)^{\top}$ se obtiene $(1.1,\,0.9)$: la solución es estable porque usa más ecuaciones que incógnitas.

En la práctica se usa **Farnebäck** (`cv2.calcOpticalFlowFarneback`), que estima el flujo **denso** (un vector por píxel) ajustando polinomios locales.

```python title:"flujo_optico.py"
import cv2
import numpy as np

# --- Lucas-Kanade a mano (el ejemplo del texto) ---
A = np.array([[1, 0], [0, 1], [1, 1]], float)
for b in (np.array([1, 1, 2.0]), np.array([1.1, 0.9, 2.0])):
    w = np.linalg.solve(A.T @ A, A.T @ b)
    print("b =", b, "->  (u, v) =", w.round(3))

# --- Flujo denso: un "bulto" que se desplaza 2 px a la derecha y 1 px hacia abajo ---
H = W = 96
yy, xx = np.mgrid[0:H, 0:W]
def bulto(cx, cy):
    return (255 * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * 8 ** 2))).astype(np.uint8)

onset, apex = bulto(48, 48), bulto(50, 49)
flujo = cv2.calcOpticalFlowFarneback(onset, apex, None, 0.5, 3, 15, 3, 5, 1.2, 0)   # (H, W, 2)
zona = bulto(48, 48) > 100                                      # píxeles donde hay "textura"
print("flujo medio en el bulto: u =", flujo[..., 0][zona].mean().round(2),
      " v =", flujo[..., 1][zona].mean().round(2), "   (esperado ≈ 2 y 1)")

# --- Pasar el flujo a un tensor de entrada para la red: 2 canales (u, v) ---
entrada = flujo.transpose(2, 0, 1).astype(np.float32)           # (2, H, W)
magnitud = np.hypot(flujo[..., 0], flujo[..., 1])
print("tensor de entrada:", entrada.shape, "| magnitud máxima:", magnitud.max().round(2))

# --- Remuestrear un clip a T cuadros ---
onset_i, offset_i, T = 18, 33, 8
print("cuadros elegidos:", np.linspace(onset_i, offset_i, T).round().astype(int))
```

### 6.3 Detalle importante para el aumento de datos con flujo

Si volteas horizontalmente (espejo) una imagen **y** su flujo, hay que **cambiar el signo** de la componente horizontal $u$: lo que se movía hacia la derecha ahora se mueve hacia la izquierda. Olvidarlo produce ejemplos físicamente incorrectos:

$$
\text{espejo:}\quad u'(x,y) = -\,u(W-1-x,\,y),\qquad v'(x,y)=v(W-1-x,\,y)
$$

Más en [[D06-desbalance-y-aumento-de-datos]].

---

## 7. Resumen del pipeline y qué guardar

| Paso | ¿Aprende de los datos? | ¿Dónde se calcula? |
|:-----|:----------------------:|:-------------------|
| Detección y recorte | No | Todo el dataset, una vez |
| Alineación | No | Todo el dataset, una vez |
| Grises + tamaño fijo | No | Todo el dataset, una vez |
| Flujo óptico | No | Todo el dataset, una vez |
| Normalización $\mu,\sigma$ | **Sí** | **Solo train**; guardar y reutilizar |

Guarda el resultado del preprocesamiento (por ejemplo `dataset/…/*.png` o arreglos `.npy`) para no repetirlo cada vez que entrenas, y guarda el **script** que lo produjo: el preprocesamiento *forma parte del modelo*.

---

## Resumen

| Concepto | Idea clave |
|:---------|:-----------|
| Objetivo | Eliminar variaciones irrelevantes (posición, inclinación, tamaño, luz) |
| Detección | Haar (rápido) o detectores con redes (robustos); registra los fallos |
| Alineación | $\theta=\operatorname{atan2}(\Delta y,\Delta x)$, $s=d^*/d$; deja los ojos horizontales y a distancia fija |
| Grises y tamaño | $Y=0.299R+0.587G+0.114B$; `INTER_AREA` al reducir |
| Normalización | $x'=(x-\mu)/\sigma$ con $\mu,\sigma$ **solo de train**; $\sigma^2=E[x^2]-\mu^2$ |
| Secuencias | Elegir cuadros equiespaciados entre onset y offset |
| Flujo óptico | $I_xu+I_yv+I_t=0$; Lucas–Kanade: $\mathbf{w}=(\mathbf{A}^\top\mathbf{A})^{-1}\mathbf{A}^\top\mathbf{b}$ |
| Espejo con flujo | Hay que invertir el signo de $u$ |

---

## Ejercicios

**C1.** ¿Por qué el paso de normalización es el único del pipeline que puede causar fuga de datos si se calcula mal? ¿Por qué los demás pasos no?

**C2.** Explica con tus palabras el *problema de apertura*: ¿por qué una sola ecuación $I_xu+I_yv+I_t=0$ no basta para saber el movimiento de un píxel, y cómo lo resuelve Lucas–Kanade?

**C3.** Una microexpresión comienza en el cuadro 12 y termina en el 30. Dibuja (o escribe) qué cuadros eliges si necesitas $T=5$ cuadros equiespaciados. ¿Qué pasa con el significado de "apex" si tomas cuadros equiespaciados en vez de el cuadro de máxima intensidad?

**P1.** Calcula a mano el ángulo y la escala para ojos en $(25,60)$ y $(75,52)$ con $d^*=50$. Verifica con `matriz_de_alineacion` que los ojos quedan horizontales.

**P2.** Modifica `flujo_optico.py` para que el bulto se mueva $(-3,+2)$ píxeles y verifica que el flujo medio resulta cercano a $(-3,2)$. Luego voltea horizontalmente ambas imágenes, recalcula el flujo y comprueba la regla $u'=-u$ (espejado).

---

## Ver también

- [[D01-que-es-un-dataset-de-imagenes]] — por qué la red exige tamaño fijo
- [[D03-captura-y-etiquetado]] — onset, apex y offset como metadatos
- [[D04-particion-de-datos]] — dónde puede haber fuga al normalizar
- [[D06-desbalance-y-aumento-de-datos]] — aumento de datos con imágenes y flujo
- [[B10-preprocesamiento]] — normalización y estandarización en datos tabulares
- [[B01-algebra-lineal]] — mínimos cuadrados y matrices de transformación
- [[B08-matematicas-senales]] — convolución y filtros

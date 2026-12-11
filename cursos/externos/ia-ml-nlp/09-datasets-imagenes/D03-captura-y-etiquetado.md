---
tags: [datasets, captura, etiquetado, kappa, microexpresiones, fps, calidad-de-etiquetas, IPN]
area: datasets-imagenes
tema: "Captura de imágenes y etiquetado con calidad"
subtemas: [frecuencia-de-cuadros, induccion-de-emociones, onset-apex-offset, kappa-de-cohen, ruido-de-etiquetas, manual-de-etiquetado]
related: ["[[D02-diseno-del-problema-y-clases]]", "[[D04-particion-de-datos]]", "[[B03-probabilidad]]", "[[B13-metricas]]", "[[04-limpieza-de-datos]]"]
created: 2026-12-11
fecha: 2026-12-11
---

# Captura de imágenes y etiquetado con calidad

> La red solo puede ser tan buena como lo sean sus etiquetas. Si dos personas expertas no se ponen de acuerdo sobre qué expresión es, ninguna red podrá "acertar" de forma consistente: no hay una respuesta correcta que aprender. Esta nota explica cómo capturar el material, cómo etiquetarlo y, sobre todo, cómo **medir** qué tan confiables son las etiquetas.

---

## 1. Captura: el hardware decide qué puedes aprender

### 1.1 Frecuencia de cuadros (fps)

Una microexpresión dura muy poco. El número de cuadros que la cámara capta durante ese lapso es:

$$
\text{cuadros} = \text{duración (s)} \times \text{fps}
$$

| Duración del evento | 30 fps | 100 fps | 200 fps |
|:--------------------|-------:|--------:|--------:|
| 500 ms | 15 | 50 | 100 |
| 200 ms | 6 | 20 | 40 |
| 40 ms | 1.2 | 4 | 8 |

Con 30 fps (webcam común) un evento de 40 ms apenas aparece en **un** cuadro: no hay forma de ver movimiento, solo un cambio brusco. Por eso los datasets de microexpresiones usan cámaras de alta velocidad (del orden de 100–200 fps). Si tu cámara es de 30 fps, tu proyecto puede detectar expresiones sutiles pero **no** microexpresiones en sentido estricto, y conviene decirlo así en tu reporte.

### 1.2 Otras decisiones de captura

| Factor | Recomendación | Razón |
|:-------|:--------------|:------|
| Resolución | Que el rostro ocupe al menos varios cientos de píxeles de ancho | Los movimientos sutiles abarcan pocos píxeles |
| Iluminación | Uniforme, **sin parpadeo** (cuidado con luz fluorescente a 50/60 Hz) | El parpadeo de luz se confunde con movimiento facial |
| Cámara | Fija (trípode) y a la misma distancia | Evita movimiento global que contamina el análisis |
| Fondo | Liso y consistente | Reduce atajos espurios |
| Formato de guardado | Sin pérdida (PNG, o video sin compresión agresiva) | Ver sección 1.3 |
| Sincronía | Guarda el *marca de tiempo* de cada cuadro | Permite localizar *onset* y *apex* con precisión |

### 1.3 Cuidado con la compresión

JPEG y los codecs de video con compresión entre cuadros (por ejemplo H.264) **descartan información** para ahorrar espacio, y lo que descartan suele ser justo la variación muy pequeña. Para microexpresiones, guarda los cuadros en **PNG** (sin pérdida) o conserva el video original. Convertir a JPEG "para ahorrar espacio" puede borrar el fenómeno que quieres estudiar.

### 1.4 Cómo se provoca una microexpresión

Como no se puede posar (ver [[D02-diseno-del-problema-y-clases]]), los protocolos típicos son:

1. El participante ve videos o escenas diseñados para provocar una emoción.
2. Se le pide **suprimir** toda expresión y mantener el rostro neutro.
3. Aparecen movimientos faciales breves e involuntarios; se registran en video de alta velocidad.
4. Después el participante reporta qué sintió, y eso se usa como **referencia adicional** al etiquetar.

---

## 2. Qué se etiqueta: *onset*, *apex*, *offset*

Un clip de microexpresión no es una sola imagen. Se anotan tres momentos:

```
intensidad
   ▲              apex (pico)
   │               ╱╲
   │              ╱  ╲
   │             ╱    ╲
   │   _________╱      ╲_________
   └──────────────────────────────▶ tiempo (cuadros)
            onset              offset
        (comienza el        (la cara vuelve
         movimiento)         a neutra)
```

- **Onset:** primer cuadro donde empieza el movimiento.
- **Apex:** cuadro de máxima intensidad.
- **Offset:** cuadro donde la cara regresa a neutra.

Esos tres números por clip forman parte de los **metadatos** ($m_i$ en [[D01-que-es-un-dataset-de-imagenes]]). Muchos métodos usan la pareja *(onset, apex)* para calcular el movimiento (flujo óptico, ver [[D05-preprocesamiento]]), así que si no los guardas durante el etiquetado, luego no podrás recuperarlos.

---

## 3. El proceso de etiquetado

1. **Manual de etiquetado.** Un documento corto con la definición de cada clase, con ejemplos y contraejemplos, y qué hacer en caso de duda.
2. **Etiquetado independiente.** Al menos **dos** personas etiquetan todo, sin verse las respuestas.
3. **Medir acuerdo** entre ambas (sección 4).
4. **Adjudicación.** En los desacuerdos, una tercera persona decide o se discute hasta consenso; se guarda *quién resolvió*.
5. **Auditoría por muestreo.** Revisa al azar una fracción de etiquetas ya cerradas.

> [!tip] Guarda también las etiquetas "en disputa"
> No tires la información de los desacuerdos. Una muestra donde los anotadores discreparon es una muestra **difícil**, y saberlo te sirve luego para analizar errores de la red.

---

## 4. Medir la confiabilidad: el kappa de Cohen

La forma ingenua de medir acuerdo es la proporción de coincidencias observadas $p_o$. Tiene un problema: parte de ese acuerdo ocurriría **por casualidad** (si ambas personas etiquetan casi todo como "feliz", coinciden mucho sin haber hecho ningún análisis fino). El estadístico *kappa de Cohen* descuenta el azar:

$$
\kappa \;=\; \frac{p_o - p_e}{1 - p_e}
$$

donde:

- $p_o$ = proporción de muestras en que ambas personas dieron la misma etiqueta,
- $p_e$ = acuerdo esperado por azar: $p_e = \sum_{k} p_k^{(A)}\, p_k^{(B)}$, con $p_k^{(A)}$ la proporción de veces que la persona A usó la clase $k$ (igual para B).

Interpretación: $\kappa = 1$ acuerdo perfecto, $\kappa = 0$ no mejor que el azar, $\kappa<0$ peor que el azar. Una escala orientativa muy citada (Landis y Koch) llama "sustancial" a 0.61–0.80 y "casi perfecto" a más de 0.80.

### Ejemplo resuelto a mano

Dos anotadores etiquetan 50 imágenes en tres clases. Filas: Anotador A; columnas: Anotador B.

| A \\ B | feliz | enojo | sorpresa | Total A |
|:-------|------:|------:|---------:|--------:|
| **feliz** | 18 | 2 | 0 | 20 |
| **enojo** | 1 | 12 | 2 | 15 |
| **sorpresa** | 0 | 3 | 12 | 15 |
| **Total B** | 19 | 17 | 14 | 50 |

**Paso 1 — acuerdo observado.** La diagonal suma $18+12+12=42$:

$$
p_o = \frac{42}{50} = 0.84
$$

**Paso 2 — acuerdo por azar.** Proporciones marginales de A: $0.40,\,0.30,\,0.30$; de B: $0.38,\,0.34,\,0.28$.

$$
p_e = 0.40\cdot0.38 + 0.30\cdot0.34 + 0.30\cdot0.28 = 0.152 + 0.102 + 0.084 = 0.338
$$

**Paso 3 — kappa.**

$$
\kappa = \frac{0.84 - 0.338}{1 - 0.338} = \frac{0.502}{0.662} \approx 0.758
$$

El acuerdo bruto era 84 %, pero descontado el azar queda $\kappa\approx0.76$: bueno, no perfecto. Para más de dos anotadores se usa una generalización (*kappa de Fleiss*).

```python title:"kappa_de_cohen.py"
import numpy as np

def kappa_de_cohen(matriz: np.ndarray) -> float:
    """matriz[i, j] = nº de muestras que A etiquetó i y B etiquetó j."""
    m = np.asarray(matriz, dtype=float)
    n = m.sum()
    p_o = np.trace(m) / n
    p_e = (m.sum(axis=1) / n) @ (m.sum(axis=0) / n)
    return (p_o - p_e) / (1 - p_e)

confusion = np.array([[18, 2, 0],
                      [1, 12, 2],
                      [0, 3, 12]])
print("p_o   =", np.trace(confusion) / confusion.sum())
print("kappa =", round(kappa_de_cohen(confusion), 4))   # ≈ 0.7583

# Verificación con scikit-learn a partir de listas de etiquetas
from sklearn.metrics import cohen_kappa_score
A, B = [], []
for i in range(3):
    for j in range(3):
        A += [i] * confusion[i, j]
        B += [j] * confusion[i, j]
print("kappa (sklearn) =", round(cohen_kappa_score(A, B), 4))
```

---

## 5. Cómo afectan las etiquetas erróneas al resultado

Supón que una fracción $\varepsilon$ de las etiquetas está equivocada, y que cuando se equivocan eligen cualquiera de las otras $K-1$ clases con igual probabilidad (ruido simétrico). Si tu red tuviera en realidad una exactitud verdadera $a$ respecto a las etiquetas *correctas*, la exactitud que **mediría** contra las etiquetas ruidosas sería:

$$
a_{\text{medida}} \;=\; a\,(1-\varepsilon) \;+\; (1-a)\,\frac{\varepsilon}{K-1}
$$

**Ejemplo:** $a=0.90$, $\varepsilon=0.20$, $K=3$:

$$
a_{\text{medida}} = 0.90\cdot0.80 + 0.10\cdot\frac{0.20}{2} = 0.72 + 0.01 = 0.73
$$

Una red de 90 % real "parece" de 73 %. Lo contrario también ocurre con el *entrenamiento*: la red aprende parte del ruido. Conclusión práctica: **mejorar etiquetas suele rendir más que cambiar de arquitectura**.

```python title:"ruido_de_etiquetas.py"
import numpy as np

rng = np.random.default_rng(0)
K, N, a, eps = 3, 200_000, 0.90, 0.20

real = rng.integers(0, K, N)
# Predicciones con exactitud verdadera a
acierta = rng.random(N) < a
pred = np.where(acierta, real, (real + rng.integers(1, K, N)) % K)

# Etiquetas ruidosas: con prob. eps cambian a otra clase al azar
cambia = rng.random(N) < eps
ruidosa = np.where(cambia, (real + rng.integers(1, K, N)) % K, real)

print("exactitud real    :", round((pred == real).mean(), 4))
print("exactitud medida  :", round((pred == ruidosa).mean(), 4))
print("fórmula           :", a * (1 - eps) + (1 - a) * eps / (K - 1))
```

---

## 6. El manifiesto: registrar todo desde el inicio

Mientras capturas y etiquetas, ve llenando una tabla (CSV). Las columnas que más adelante te evitarán problemas:

| Columna | Ejemplo | Para qué sirve |
|:--------|:--------|:---------------|
| `archivo` | `S03/clip_014/frame_0021.png` | Ruta relativa a la carpeta cruda |
| `sujeto` | `S03` | **Evitar fuga**: partición por persona |
| `clip` | `clip_014` | Cuadros del mismo clip no deben separarse |
| `clase` | `enojo` | Etiqueta final |
| `onset`, `apex`, `offset` | `18, 24, 33` | Posición temporal del evento |
| `anotador_1`, `anotador_2` | `enojo, enojo` | Calcular kappa y auditar |
| `fecha_sesion` | `2026-03-04` | Detectar efectos de sesión |
| `camara` / `fps` | `cam2 / 200` | Detectar sesgos de equipo |

Así, la organización final en carpetas ([[D08-organizacion-en-disco]]) se **genera automáticamente** desde este CSV y no al revés.

---

## Resumen

| Concepto | Idea clave |
|:---------|:-----------|
| fps | $\text{cuadros}=\text{duración}\times\text{fps}$; con 30 fps una microexpresión casi no se ve |
| Compresión | JPEG/video comprimido destruye variaciones sutiles: guarda en PNG o sin pérdida |
| Inducción | La microexpresión se provoca (video emotivo + suprimir la cara), no se posa |
| Onset/apex/offset | Tres cuadros de metadatos por clip; guárdalos al etiquetar |
| Kappa de Cohen | $\kappa=(p_o-p_e)/(1-p_e)$ mide acuerdo descontando el azar |
| Ruido de etiquetas | $a_{\text{medida}}=a(1-\varepsilon)+(1-a)\varepsilon/(K-1)$: etiquetas malas esconden la calidad real |
| Manifiesto | CSV con sujeto, clip, clase, anotadores y fechas; de ahí se genera todo lo demás |

---

## Ejercicios

**C1.** Dos anotadores coinciden en el 90 % de las muestras, pero el 95 % de las muestras son de una sola clase. ¿Por qué ese 90 % puede ser engañoso y qué estadístico lo corrige?

**C2.** Explica por qué guardar los cuadros en JPEG puede perjudicar a un detector de microexpresiones aunque las imágenes "se vean iguales" a simple vista.

**C3.** Un clip tiene onset en el cuadro 18, apex en el 24 y offset en el 33, grabado a 200 fps. Calcula la duración total del evento en milisegundos. ¿Califica como microexpresión según el criterio de "menos de 0.5 s"?

**P1.** Modifica `kappa_de_cohen.py` para calcular además el kappa de la matriz $\begin{pmatrix}40&10\\10&40\end{pmatrix}$ y de $\begin{pmatrix}85&5\\5&5\end{pmatrix}$. Ambas tienen exactitud observada distinta; compara $p_o$ y $\kappa$ y explica la diferencia.

**P2.** Con `ruido_de_etiquetas.py`, varía $\varepsilon$ de 0 a 0.4 en pasos de 0.1 y grafica la exactitud medida. ¿A qué valor de $\varepsilon$ la exactitud medida de una red perfecta ($a=1$, $K=3$) cae por debajo de 0.7?

---

## Ver también

- [[D02-diseno-del-problema-y-clases]] — definir clases y entender micro vs macro
- [[D04-particion-de-datos]] — por qué `sujeto` y `clip` se guardan como metadatos
- [[D05-preprocesamiento]] — cómo se usan onset y apex para calcular el movimiento
- [[B03-probabilidad]] — probabilidad condicional y eventos independientes
- [[04-limpieza-de-datos]] — detección de errores e inconsistencias

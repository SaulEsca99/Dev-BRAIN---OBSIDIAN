---
tags: [datasets, evaluacion, metricas, matriz-de-confusion, uar, uf1, bootstrap, loso, microexpresiones, IPN]
area: datasets-imagenes
tema: "Evaluar un clasificador de expresiones con datos desbalanceados"
subtemas: [matriz-de-confusion, recall-por-clase, f1-macro, uar, uf1, linea-base, evaluacion-loso, bootstrap-por-sujeto, analisis-de-errores]
related: ["[[D04-particion-de-datos]]", "[[D06-desbalance-y-aumento-de-datos]]", "[[B13-metricas]]", "[[B05-estadistica]]", "[[B06-estadistica-avanzada]]", "[[D10-proyecto-integrador]]"]
created: 2026-12-11
fecha: 2026-12-11
---

# Evaluar un clasificador de expresiones con datos desbalanceados

> Entrenar la red es la mitad del trabajo; saber **qué tan buena resultó** es la otra mitad, y es la que más se hace mal. Un solo número ("92 % de exactitud") puede ocultar que la red ignora las clases que importan. Esta nota explica qué calcular, cómo se calcula a mano, por qué las métricas de microexpresiones son *UAR* y *UF1*, y cómo poner una barra de incertidumbre a tu resultado.

---

## 1. La matriz de confusión: la base de todo

Para $K$ clases, la matriz de confusión $\mathbf{C}$ es de tamaño $K\times K$:

$$
C_{ij} = \text{número de muestras cuya clase real es } i \text{ y que la red predijo como } j
$$

(Convención de esta carpeta: **filas = real, columnas = predicción**; `sklearn` usa la misma.) La diagonal son los aciertos; todo lo demás son errores, y *dónde* caen es información: "enojo" confundido con "sorpresa" te dice algo distinto que "enojo" confundido con "feliz".

### Ejemplo que usaremos en toda la nota

150 muestras de prueba, 3 clases (feliz, enojo, sorpresa):

| Real \\ Predicho | feliz | enojo | sorpresa | Total real |
|:-----------------|------:|------:|---------:|-----------:|
| **feliz** | 90 | 6 | 4 | 100 |
| **enojo** | 10 | 15 | 5 | 30 |
| **sorpresa** | 5 | 5 | 10 | 20 |
| **Total predicho** | 105 | 26 | 19 | 150 |

---

## 2. Métricas por clase

Para cada clase $c$ se definen, tratándola como "positiva" y las demás como "negativas":

- $TP_c = C_{cc}$ (verdaderos positivos),
- $FN_c = \sum_{j\neq c} C_{cj}$ (de la clase $c$ pero predichos como otra),
- $FP_c = \sum_{i\neq c} C_{ic}$ (de otra clase pero predichos como $c$).

$$
\text{Recall}_c = \frac{TP_c}{TP_c + FN_c},\qquad
\text{Precisión}_c = \frac{TP_c}{TP_c + FP_c},\qquad
F1_c = \frac{2\,\text{Precisión}_c\,\text{Recall}_c}{\text{Precisión}_c + \text{Recall}_c}
$$

- **Recall** responde: *de las muestras que realmente eran $c$, ¿cuántas encontré?*
- **Precisión** responde: *de las que dije que eran $c$, ¿cuántas lo eran?*
- **F1** es su media armónica (castiga que alguna de las dos sea baja).

### A mano, con la tabla de arriba

| Clase | Recall | Precisión | F1 |
|:------|-------:|----------:|---:|
| feliz | $90/100=0.900$ | $90/105=0.857$ | $\frac{2\cdot0.857\cdot0.900}{0.857+0.900}=0.878$ |
| enojo | $15/30=0.500$ | $15/26=0.577$ | $\frac{2\cdot0.577\cdot0.500}{0.577+0.500}=0.536$ |
| sorpresa | $10/20=0.500$ | $10/19=0.526$ | $\frac{2\cdot0.526\cdot0.500}{0.526+0.500}=0.513$ |

---

## 3. Métricas globales: cuál usar y por qué

$$
\text{Exactitud}=\frac{\sum_c C_{cc}}{N}=\frac{90+15+10}{150}=0.767
$$

$$
\text{UAR}=\frac{1}{K}\sum_{c=1}^{K}\text{Recall}_c=\frac{0.900+0.500+0.500}{3}=0.633
$$

$$
\text{UF1}=\frac{1}{K}\sum_{c=1}^{K}F1_c=\frac{0.878+0.536+0.513}{3}=0.642
$$

- **UAR** (*Unweighted Average Recall*): promedio **sin ponderar** de los recalls por clase. Es la exactitud que tendrías si todas las clases tuvieran el mismo tamaño. También se le llama *balanced accuracy*.
- **UF1** (*Unweighted F1*): promedio sin ponderar de los F1 por clase; en `sklearn` es `f1_score(..., average="macro")`.

La palabra clave es **"sin ponderar"**: cada clase vale lo mismo, aunque tenga 20 o 100 muestras. En la exactitud la clase "feliz" pesa 5 veces más que "sorpresa" simplemente por ser más frecuente. Mira lo que pasa en el ejemplo:

| Métrica | Valor | Qué dice |
|:--------|------:|:---------|
| Exactitud | **0.767** | "Parece bastante bien" |
| Exactitud de la línea base "siempre feliz" | 0.667 | La red apenas supera a un clasificador trivial |
| **UAR** | **0.633** | Enojo y sorpresa se detectan solo la mitad de las veces |
| UAR de la línea base "siempre feliz" | 0.333 ($=1/K$) | Piso real de comparación |

> [!important] Cómo reportar
> Para datasets de expresiones desbalanceados reporta **UAR y UF1** (como hacen los retos y benchmarks de microexpresiones, por ejemplo los *Micro-Expression Grand Challenge*), junto con la **matriz de confusión** y las **líneas base**. La exactitud sola no se acepta como resultado principal.

### Línea base: ¿contra qué comparas?

Un número sin referencia no significa nada. Calcula siempre al menos:

1. **Clase mayoritaria:** exactitud $=\max_c n_c/N$ y $\text{UAR}=1/K$.
2. **Azar estratificado:** predecir al azar respetando las proporciones.
3. **Un modelo simple** (regresión logística sobre píxeles, o vecinos más cercanos).

Si tu red profunda no supera claramente al modelo simple, el problema no es la arquitectura: son los datos o la partición.

---

## 4. Código: métricas desde cero y comparación con scikit-learn

```python title:"metricas_desde_cero.py"
import numpy as np
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score

def matriz_confusion(y_real, y_pred, k):
    C = np.zeros((k, k), dtype=int)
    for r, p in zip(y_real, y_pred):
        C[r, p] += 1
    return C

def metricas(C):
    tp = np.diag(C).astype(float)
    recall = tp / C.sum(axis=1)                 # por fila  (lo real)
    precision = tp / C.sum(axis=0)              # por columna (lo predicho)
    f1 = 2 * precision * recall / (precision + recall)
    return {"exactitud": tp.sum() / C.sum(),
            "recall": recall, "precision": precision, "f1": f1,
            "UAR": recall.mean(), "UF1": f1.mean()}

# --- La tabla del texto ---
C = np.array([[90, 6, 4],
              [10, 15, 5],
              [5, 5, 10]])
m = metricas(C)
print("recall   :", m["recall"].round(3))
print("precisión:", m["precision"].round(3))
print("F1       :", m["f1"].round(3))
print(f"exactitud={m['exactitud']:.3f}  UAR={m['UAR']:.3f}  UF1={m['UF1']:.3f}")

base = np.array([[100, 0, 0], [30, 0, 0], [20, 0, 0]])           # "siempre feliz"
print("línea base 'siempre feliz': exactitud =", round(np.trace(base) / base.sum(), 3),
      "| UAR =", round(float((np.diag(base) / base.sum(axis=1)).mean()), 3))

# --- Verificación con scikit-learn a partir de etiquetas explícitas ---
y_real, y_pred = [], []
for i in range(3):
    for j in range(3):
        y_real += [i] * C[i, j]
        y_pred += [j] * C[i, j]
assert (confusion_matrix(y_real, y_pred) == C).all()
print("UAR sklearn =", round(balanced_accuracy_score(y_real, y_pred), 3),
      "| UF1 sklearn =", round(f1_score(y_real, y_pred, average="macro"), 3))
```

---

## 5. Evaluar con LOSO: juntar predicciones

Con validación *leave-one-subject-out* ([[D04-particion-de-datos]]) obtienes predicciones para **todas** las muestras, cada una hecha por un modelo que **nunca vio a esa persona**. El procedimiento correcto:

1. Concatena las etiquetas reales y las predicciones de todas las vueltas.
2. Construye **una** matriz de confusión con todo.
3. Calcula UAR y UF1 de esa matriz.

**No** calcules UAR por sujeto y luego promedies: cada sujeto aporta pocas muestras y a veces carece de clases enteras, así que el recall de esa clase estaría indefinido ($0/0$), y los promedios de promedios se dejan arrastrar por los sujetos con pocas muestras.

Sí vale la pena mirar **por sujeto** otra cosa distinta: la exactitud individual, para detectar sujetos "difíciles" (iluminación distinta, rasgos poco representados). En la ejecución de referencia de `06_validacion_loso.py` sobre el dataset sintético, la exactitud por sujeto fue desde **0.075** (S08) hasta **1.000** (S03), con un resultado global de UAR = 0.679. Esa dispersión es la razón por la cual una partición única con 2 sujetos de test es poco fiable.

---

## 6. ¿Qué tan seguro es el resultado? Bootstrap por sujeto

Un UAR de 0.68 sin barras de incertidumbre no dice cuánto puedes confiar en él. Se puede estimar con *bootstrap*: repetir muchas veces el cálculo sobre muestras remuestreadas de los datos. La clave en este problema: se remuestrean **sujetos**, no imágenes, porque las imágenes de una misma persona no son independientes (misma lógica que la fuga, [[D04-particion-de-datos]]).

**Algoritmo (bootstrap por sujeto):**

1. Para $b=1,\dots,B$ (por ejemplo $B=1000$): elige $S$ sujetos **con reemplazo** de los $S$ originales.
2. Junta las predicciones de esos sujetos (un sujeto repetido aporta sus muestras repetidas).
3. Calcula el UAR $\to$ $\text{UAR}^{(b)}$.
4. El intervalo de confianza del 95 % es el rango entre los percentiles 2.5 y 97.5 de $\{\text{UAR}^{(b)}\}$.

```python title:"bootstrap_por_sujeto.py"
import numpy as np

rng = np.random.default_rng(0)
K, S, por_sujeto = 3, 16, 40

# Datos simulados: cada sujeto tiene su propia "dificultad" (exactitud entre 0.45 y 0.95)
sujeto = np.repeat(np.arange(S), por_sujeto)
real = rng.integers(0, K, S * por_sujeto)
dificultad = rng.uniform(0.45, 0.95, S)
acierta = rng.random(S * por_sujeto) < dificultad[sujeto]
pred = np.where(acierta, real, (real + rng.integers(1, K, S * por_sujeto)) % K)

def uar(y, p, k=K):
    return np.mean([(p[y == c] == c).mean() for c in range(k) if (y == c).any()])

print("UAR global (todas las predicciones juntas):", round(uar(real, pred), 3))

B = 1000
valores = []
for _ in range(B):
    elegidos = rng.integers(0, S, S)                          # S sujetos CON reemplazo
    idx = np.concatenate([np.where(sujeto == s)[0] for s in elegidos])
    valores.append(uar(real[idx], pred[idx]))
lo, hi = np.percentile(valores, [2.5, 97.5])
print(f"Intervalo de confianza 95 % (bootstrap por sujeto): [{lo:.3f}, {hi:.3f}]")

# Comparación: bootstrap por IMAGEN (incorrecto) da un intervalo más estrecho de lo que merece
valores_img = []
for _ in range(B):
    idx = rng.integers(0, len(real), len(real))
    valores_img.append(uar(real[idx], pred[idx]))
lo2, hi2 = np.percentile(valores_img, [2.5, 97.5])
print(f"Bootstrap por imagen (demasiado optimista)  : [{lo2:.3f}, {hi2:.3f}]  ancho={hi2 - lo2:.3f} vs {hi - lo:.3f}")
```

El intervalo por sujeto es **más ancho** que el por imagen: refleja que realmente tienes 16 unidades independientes, no 640. Reportar el intervalo estrecho sería fingir más certeza de la que existe.

---

## 7. Análisis de errores: más allá del número

Después de calcular las métricas, **mira los errores**:

- **Matriz de confusión normalizada por fila** (cada fila suma 1): muestra el porcentaje del recall y a dónde se van los errores.
- **Muestras mal clasificadas con más confianza:** ¿son etiquetas dudosas? ([[D03-captura-y-etiquetado]], muestras con desacuerdo entre anotadores.)
- **Errores por sujeto, por cámara o por sesión:** si se concentran en un grupo, hay un sesgo de captura.
- **Errores por clase raras:** ¿la red nunca predice cierta clase? (señal de que necesita más peso o más datos.)

---

## 8. Plantilla para reportar resultados

```
Protocolo:    LOSO (16 sujetos), predicciones agrupadas
Preprocesam.: recorte facial 48x48, grises, normalización con train
Desbalance:   pesos por clase w_c = N/(K n_c)
Resultados:   UAR = 0.68  [IC 95 % bootstrap por sujeto: 0.60 – 0.76]
              UF1 = 0.68
              Exactitud = 0.69   (línea base mayoritaria: 0.40)
Matriz de confusión:  <tabla>
Rango por sujeto:     <mín> – <máx> (exactitud)
Limitaciones: <pocos sujetos, captura en una sola sesión, etc.>
```

---

## Resumen

| Concepto | Idea clave |
|:---------|:-----------|
| Matriz de confusión | Filas = real, columnas = predicción; la diagonal son aciertos |
| Recall y precisión | Recall: de las reales $c$, ¿cuántas encontré? Precisión: de las que dije $c$, ¿cuántas acerté? |
| UAR | Promedio sin ponderar de los recalls; piso de la línea base mayoritaria $=1/K$ |
| UF1 | Promedio sin ponderar de los F1 por clase (F1 macro) |
| Exactitud | Se deja arrastrar por la clase mayoritaria; no usar sola |
| LOSO | Se juntan las predicciones de todos los sujetos y se calcula una sola vez |
| Bootstrap por sujeto | Remuestrear **sujetos** con reemplazo para obtener un intervalo de confianza honesto |
| Líneas base | Mayoría, azar estratificado y modelo simple |

---

## Ejercicios

**C1.** Una red tiene exactitud 0.95 y UAR 0.55 en un problema de tres clases. ¿Qué te dice esa diferencia sobre sus predicciones?

**C2.** ¿Por qué se calculan UAR y UF1 sobre las predicciones agrupadas de LOSO y no promediando el UAR de cada sujeto?

**C3.** Explica en qué se parecen la fuga por sujeto y el error de hacer un bootstrap por imagen. ¿Qué suposición falsa comparten?

**P1.** Con `metricas_desde_cero.py`, reemplaza la matriz por $\begin{pmatrix}50&0&0\\10&40&0\\0&5&45\end{pmatrix}$ y calcula a mano UAR y UF1 antes de ejecutar. ¿Coinciden?

**P2.** Modifica `bootstrap_por_sujeto.py` para usar $S=64$ sujetos con 10 imágenes cada uno (mismo total de imágenes). ¿Cómo cambia el ancho del intervalo por sujeto y por qué?

---

## Ver también

- [[D04-particion-de-datos]] — LOSO y por qué se juntan las predicciones
- [[D06-desbalance-y-aumento-de-datos]] — cómo corregir el desbalance al entrenar
- [[B13-metricas]] — precisión, recall, F1, ROC-AUC y PR-AUC
- [[B05-estadistica]] — intervalos de confianza
- [[B06-estadistica-avanzada]] — remuestreo (bootstrap)
- [[D10-proyecto-integrador]] — pipeline completo con evaluación LOSO

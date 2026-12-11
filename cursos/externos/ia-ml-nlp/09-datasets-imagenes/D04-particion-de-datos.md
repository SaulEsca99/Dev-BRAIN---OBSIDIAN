---
tags: [datasets, particion, train-val-test, fuga-de-datos, loso, validacion-cruzada, estratificacion, IPN]
area: datasets-imagenes
tema: "Partición de datos: train / val / test sin fuga"
subtemas: [generalizacion, train-val-test, estratificacion, fuga-por-sujeto, group-kfold, leave-one-subject-out, particion-determinista]
related: ["[[D01-que-es-un-dataset-de-imagenes]]", "[[D03-captura-y-etiquetado]]", "[[D07-evaluacion]]", "[[B09-fundamentos-ml]]", "[[03-ciclo-de-vida-del-dato]]", "[[B13-metricas]]"]
created: 2026-12-11
fecha: 2026-12-11
---

# Partición de datos: train / val / test sin fuga

> Dividir un dataset parece lo más simple del proceso: "80 % para entrenar, 20 % para probar". Es también donde se cometen los errores más caros, porque **un error aquí no produce una advertencia: produce un resultado excelente y falso**. Esta nota explica para qué sirve cada partición, qué es la fuga de datos y cómo dividir correctamente un dataset donde cada persona aporta muchas imágenes.

---

## 1. Para qué sirve cada partición

Lo que nos interesa de un modelo no es qué tan bien reproduce los ejemplos que ya vio, sino qué tan bien funciona con ejemplos **nuevos**: su **error de generalización**. Como los datos nuevos del futuro no los tenemos, los simulamos reservando una parte del dataset que la red nunca toca durante el entrenamiento.

| Partición | Quién la usa | Para qué | ¿Se puede mirar muchas veces? |
|:----------|:-------------|:---------|:------------------------------|
| **Train** | El algoritmo de optimización | Ajustar los pesos | Sí, es el material de estudio |
| **Val** (validación) | **Tú**, durante el desarrollo | Elegir hiperparámetros, arquitectura, época de parada | Sí, pero cada vez que decides algo con ella, se "contamina" un poco |
| **Test** | Solo al final | Reportar el resultado honesto | **Una sola vez** |

La analogía: *train* son los ejercicios con que estudias, *val* es el examen de práctica que usas para decidir cómo estudiar, y *test* es el examen final. Si ves las preguntas del examen final antes de estudiar, tu calificación ya no mide lo que sabes.

Proporciones habituales: 70/15/15 o 80/10/10. Con **pocos sujetos** (decenas, como en microexpresiones) estas proporciones son poco fiables y se prefiere la validación cruzada por sujeto (sección 6).

---

## 2. La fuga de datos (*data leakage*)

Hay **fuga** cuando información del conjunto de prueba influye, de forma directa o indirecta, en el entrenamiento. El modelo parece generalizar, pero en realidad "vio" parte de la respuesta. Ya viste una versión tabular en [[03-ciclo-de-vida-del-dato]]; en imágenes aparecen formas propias:

| Tipo de fuga | Cómo ocurre | Cómo evitarla |
|:-------------|:------------|:--------------|
| **Por sujeto** | Fotos de la misma persona en train y test | Dividir por *sujeto*, no por imagen |
| **Por clip / secuencia** | Cuadros consecutivos del mismo video repartidos entre particiones | Un clip completo va a una sola partición |
| **Duplicados** | La misma imagen (o copias recortadas) en dos particiones | Detectar con *hash* de contenido ([[D08-organizacion-en-disco]]) |
| **Aumento antes de dividir** | Generar variaciones (giros, brillo) y luego dividir: la copia de test es "hermana" de una de train | Dividir **primero**, aumentar **después** y solo en train |
| **Normalización global** | Calcular media y desviación con *todo* el dataset | Calcularlas solo con train ([[D05-preprocesamiento]]) |
| **Selección con test** | Elegir el mejor modelo mirando el test | Elegir con val; test solo reporta |

### ¿Por qué la fuga por sujeto es tan engañosa?

Una red es muy buena para reconocer **personas**: forma de la cara, tono de piel, cámara, luz. Esas diferencias entre personas suelen ser mucho más grandes que la diferencia sutil entre dos expresiones. Si la misma persona está en train y test, la red puede acertar el test aprendiendo "esta es la cara de Ana, y Ana casi siempre hace esta expresión", sin haber aprendido nada generalizable sobre la expresión. En la práctica real, tu modelo verá **personas nuevas**, y ahí el resultado cae.

> [!important] Regla de oro
> La unidad de división debe ser la **unidad independiente más grande** que comparten las muestras: el *sujeto*. Todo lo que pertenece a una persona va a una sola partición.

---

## 3. Demostración con números

El script `04_demo_fuga_de_datos.py` (en `scripts/`) entrena el mismo clasificador (vecinos más cercanos sobre píxeles) en un dataset sintético de 16 sujetos con expresiones sutiles y compara dos formas de dividir, repitiendo 10 veces con semillas distintas:

```
A) Partición por IMAGEN  (hay fuga)   : exactitud media = 0.606 ± 0.041
B) Partición por SUJETO  (sin fuga)   : exactitud media = 0.470 ± 0.069
Optimismo por la fuga: +0.136
```

El **mismo modelo** y los **mismos datos** dan 13.6 puntos más de exactitud cuando la partición permite la fuga. Con 3 clases, el azar está en ≈33 %: la partición honesta (47 %) muestra que el modelo apenas supera al azar, mientras la deshonesta (61 %) sugiere un modelo decente. Resultado real, números reales de ejecutar el script; en datos auténticos el tamaño del efecto dependerá del dataset.

---

## 4. Estratificación: conservar las proporciones de clase

Si tu dataset es 50 % "feliz", 30 % "enojo", 20 % "sorpresa" y divides al azar, por mala suerte el test puede quedar sin ningún ejemplo de "sorpresa". La **división estratificada** garantiza que cada partición conserve (aprox.) las proporciones originales.

**Ejemplo a mano.** 200 muestras: 100 feliz, 60 enojo, 40 sorpresa; test del 20 % = 40 muestras. Una división estratificada reserva para test:

$$
40\cdot\tfrac{100}{200}=20 \text{ feliz},\quad 40\cdot\tfrac{60}{200}=12\text{ enojo},\quad 40\cdot\tfrac{40}{200}=8\text{ sorpresa}
$$

El problema: la estratificación por *imagen* choca con la separación por *sujeto*, porque ahora no puedes repartir las imágenes libremente. La solución es hacer ambas cosas a la vez: **estratificar por clase respetando grupos**, que en scikit-learn se llama `StratifiedGroupKFold`. Con pocos sujetos el balance de clases solo será aproximado.

---

## 5. Cuántas particiones posibles hay (y por qué una sola no basta)

Con $S$ sujetos, escoger cuáles $s$ van a test da $\binom{S}{s}$ posibilidades. Con $S=16$ y $s=2$:

$$
\binom{16}{2} = \frac{16\cdot15}{2} = 120
$$

Cada una de esas 120 particiones da un resultado **distinto**, porque cada sujeto es "fácil" o "difícil" a su manera. Elegir **una** y reportar su resultado equivale a tirar un dado: puede salir muy bien o muy mal por simple suerte. Ejemplo real con el dataset sintético: una división única con 2 sujetos de test dio `UAR = 1.000`; cuando se evaluó a **cada** sujeto por separado (sección 6) la exactitud individual varió entre **0.075 y 1.000**, y el resultado global quedó en `UAR = 0.679`. (Las dos corridas usan configuraciones de red ligeramente distintas, pero la lección es el *orden de magnitud* de la variabilidad.)

---

## 6. Leave-One-Subject-Out (LOSO)

Es la forma estándar de evaluar cuando hay pocos sujetos, y la que usan los benchmarks de microexpresiones. Con $S$ sujetos:

1. Para $i = 1,\dots,S$: el sujeto $i$ es el **test**; los otros $S-1$ son train (y de ellos se separa una parte para validación).
2. Entrena un modelo nuevo y predice sobre el sujeto $i$.
3. Al terminar, **junta todas las predicciones** (las de los $S$ sujetos) y calcula las métricas **una sola vez** sobre el conjunto completo.

```
sujetos:   S01 S02 S03 S04 ... S16
vuelta 1:  TEST train train train ...
vuelta 2:  train TEST train train ...
vuelta 3:  train train TEST train ...
   ...
```

Ventajas: usa casi todos los datos para entrenar en cada vuelta, **todas** las imágenes se usan para test exactamente una vez, y no depende de una barajada afortunada. Costo: entrenas $S$ modelos.

> [!tip] ¿Por qué se juntan las predicciones en lugar de promediar las métricas por sujeto?
> Cada sujeto aporta pocas muestras de algunas clases; hay sujetos que ni siquiera tienen una clase. Calcular UAR/F1 por sujeto produciría valores indefinidos o muy ruidosos. Al juntar todas las predicciones, cada clase tiene suficientes ejemplos. Ver [[D07-evaluacion]].

El script `06_validacion_loso.py` lo implementa y produce, por ejemplo:

```
Vuelta  3 | sujeto de test = S03 | acc = 1.000
Vuelta  8 | sujeto de test = S08 | acc = 0.075
...
LOSO (predicciones agrupadas): UAR = 0.679   UF1 = 0.675
```

---

## 7. Código: tres formas correctas de dividir

```python title:"particiones_correctas.py"
import hashlib
import numpy as np
import pandas as pd
from sklearn.model_selection import (GroupShuffleSplit, LeaveOneGroupOut,
                                     StratifiedGroupKFold)

# Tabla de ejemplo: 16 sujetos x 20 imágenes, 3 clases
rng = np.random.default_rng(0)
df = pd.DataFrame({
    "sujeto": np.repeat([f"S{i:02d}" for i in range(1, 17)], 20),
    "clase": rng.choice(["feliz", "enojo", "sorpresa"], 320, p=[0.5, 0.3, 0.2]),
})
X = np.zeros((len(df), 1))                      # (las imágenes no importan para dividir)
y, g = df["clase"].to_numpy(), df["sujeto"].to_numpy()

# 1) Una división por sujeto: ningún sujeto en dos particiones
tr, te = next(GroupShuffleSplit(1, test_size=0.2, random_state=0).split(X, y, g))
assert set(g[tr]).isdisjoint(g[te])
print("1) test:", sorted(set(g[te])))

# 2) Estratificada por clase y respetando sujetos (5 pliegues)
for k, (tr, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(X, y, g)):
    assert set(g[tr]).isdisjoint(g[te])
    prop = pd.Series(y[te]).value_counts(normalize=True).round(2).to_dict()
    print(f"2) pliegue {k}: {len(set(g[te]))} sujetos de test, clases = {prop}")

# 3) LOSO: 16 vueltas
n = sum(1 for _ in LeaveOneGroupOut().split(X, y, g))
print("3) vueltas de LOSO:", n)

# 4) Partición DETERMINISTA por sujeto con hash: si mañana llegan sujetos
#    nuevos, los sujetos antiguos NO cambian de partición.
def particion_de(sujeto: str, f_val=0.15, f_test=0.15) -> str:
    h = int(hashlib.md5(sujeto.encode()).hexdigest(), 16) % 1000 / 1000   # número estable en [0,1)
    if h < f_test:
        return "test"
    if h < f_test + f_val:
        return "val"
    return "train"

print("4)", {s: particion_de(s) for s in sorted(df["sujeto"].unique())})
```

El método (4) es un truco práctico: con una barajada aleatoria normal, agregar un sujeto nuevo cambia la partición de **todos** (si usas la misma semilla pero distinto tamaño, el reparto se reorganiza). Con el *hash* del identificador, cada sujeto siempre cae en la misma partición, y los experimentos anteriores siguen siendo comparables.

---

## 8. Lista de verificación antes de entrenar

- [ ] ¿Cada sujeto aparece en **una sola** partición? (`05_validar_dataset.py` lo comprueba.)
- [ ] ¿Cada clip/secuencia completa está en una sola partición?
- [ ] ¿No hay imágenes duplicadas entre particiones?
- [ ] ¿La normalización (media, desviación) se calculó solo con train?
- [ ] ¿El aumento de datos se aplica solo a train y después de dividir?
- [ ] ¿Las hiperparámetros se eligieron con val, no con test?
- [ ] ¿El test se evaluó una sola vez (o se usó LOSO con predicciones agrupadas)?
- [ ] ¿Guardé la semilla y la lista de sujetos de cada partición?

---

## Resumen

| Concepto | Idea clave |
|:---------|:-----------|
| Train / Val / Test | Estudiar / decidir cómo estudiar / examen final (una sola vez) |
| Fuga de datos | Información del test que influye en el entrenamiento; produce resultados falsamente buenos |
| Fuga por sujeto | La red reconoce a la persona en vez de la expresión; dividir por **sujeto**, no por imagen |
| Estratificación | Conserva las proporciones de clase; combinarla con grupos: `StratifiedGroupKFold` |
| Número de particiones | $\binom{S}{s}$ posibles; una sola es una apuesta, no una medición |
| LOSO | Un modelo por sujeto de test; se juntan predicciones y se calculan métricas una vez |
| Partición por hash | Asignación estable por identificador: agregar datos no reorganiza lo anterior |

---

## Ejercicios

**C1.** Un compañero divide 3,000 fotogramas de 10 videos en 80/20 al azar y obtiene 95 % de exactitud. Explica por qué ese número no es confiable y qué haría falta cambiar.

**C2.** ¿Por qué el aumento de datos debe aplicarse *después* de dividir y solo sobre train? Describe un caso concreto de fuga si se hace al revés.

**C3.** En LOSO se calculan las métricas con las predicciones de todos los sujetos juntas y no promediando el resultado de cada sujeto. Da dos razones.

**P1.** Ejecuta `01_generar_dataset_sintetico.py` y `04_demo_fuga_de_datos.py` con `--sesgo_sujeto 0.0` y luego con `--sesgo_sujeto 0.95`. ¿Cómo cambia el "optimismo por la fuga"? ¿Qué te dice eso sobre cuándo es más peligrosa la fuga?

**P2.** Con `particion_de` (hash), calcula en una lista de 1,000 identificadores `S0001…S1000` qué fracción cae en cada partición y compara con 70/15/15. ¿Se cumple exactamente? ¿Por qué no, y se vuelve más exacta con más sujetos?

---

## Ver también

- [[D03-captura-y-etiquetado]] — por qué `sujeto` y `clip` se registran desde la captura
- [[D07-evaluacion]] — cómo calcular UAR y UF1 con predicciones agrupadas
- [[D08-organizacion-en-disco]] — estructura de carpetas resultante y verificación automática
- [[B09-fundamentos-ml]] — generalización, sobreajuste y validación cruzada
- [[03-ciclo-de-vida-del-dato]] — data leakage en datos tabulares

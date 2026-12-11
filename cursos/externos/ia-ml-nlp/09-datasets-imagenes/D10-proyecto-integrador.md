---
tags: [datasets, proyecto, pipeline, loso, imagefolder, cnn, guia-practica, microexpresiones, IPN]
area: datasets-imagenes
tema: "Proyecto integrador: de imágenes sueltas a una red evaluada con honestidad"
subtemas: [pipeline-completo, scripts, adaptacion-a-datos-reales, preguntas-frecuentes, plantilla-de-informe, extensiones]
related: ["[[D01-que-es-un-dataset-de-imagenes]]", "[[D04-particion-de-datos]]", "[[D05-preprocesamiento]]", "[[D07-evaluacion]]", "[[D08-organizacion-en-disco]]", "[[D09-como-python-carga-el-dataset]]", "[[B18-cnn]]", "[[B23-pytorch]]"]
created: 2026-12-11
fecha: 2026-12-11
---

# Proyecto integrador: de imágenes sueltas a una red evaluada con honestidad

> Este es el cierre práctico. Juntamos todo lo anterior en un flujo que **se ejecuta de principio a fin en un minuto**: se generan imágenes, se arma el dataset con partición por sujeto, se valida, se carga con Python, se entrena una red y se evalúa con LOSO. Está hecho con caras sintéticas para que cualquiera lo ejecute sin datos personales, y cada paso indica **qué cambiar cuando uses tus propias imágenes**.

---

## 1. Qué hace cada pieza y dónde se explica

| Script (`scripts/`) | Qué hace | Teoría |
|:--------------------|:---------|:-------|
| `01_generar_dataset_sintetico.py` | Crea imágenes sintéticas y `etiquetas.csv` (sujeto, clase, onset/apex/offset) | [[D02-diseno-del-problema-y-clases]], [[D03-captura-y-etiquetado]] |
| `02_construir_dataset.py` | Particiona **por sujeto**, preprocesa (gris, tamaño fijo) y arma `train/val/test` + `manifiesto.csv` | [[D04-particion-de-datos]], [[D05-preprocesamiento]], [[D08-organizacion-en-disco]] |
| `05_validar_dataset.py` | Audita estructura, formatos, duplicados, fuga por sujeto, desbalance | [[D08-organizacion-en-disco]] |
| `03_cargar_y_entrenar.py` | Carga con `ImageFolder`, calcula $\mu,\sigma$ y pesos por clase, entrena una CNN, reporta UAR/UF1 | [[D06-desbalance-y-aumento-de-datos]], [[D07-evaluacion]], [[D09-como-python-carga-el-dataset]] |
| `04_demo_fuga_de_datos.py` | Mide cuánta exactitud "regala" una mala partición | [[D04-particion-de-datos]] |
| `06_validacion_loso.py` | Evalúa con *leave-one-subject-out* y predicciones agrupadas | [[D04-particion-de-datos]], [[D07-evaluacion]] |
| `00_ejecutar_todo.sh` | Ejecuta todo lo anterior en orden | — |

---

## 2. Ejecutarlo

Necesitas Python 3.10+ y las librerías de `scripts/requirements.txt`:

```bash
pip install -r requirements.txt
bash 00_ejecutar_todo.sh trabajo_datasets
```

O paso por paso (así se entiende mejor), desde una carpeta de trabajo vacía:

```bash
python 01_generar_dataset_sintetico.py --salida crudo          # 640 imágenes, 16 sujetos
python 02_construir_dataset.py --crudo crudo --csv etiquetas.csv --salida dataset
python 05_validar_dataset.py --raiz dataset
python 03_cargar_y_entrenar.py --dataset dataset --epocas 10
python 04_demo_fuga_de_datos.py --crudo crudo --csv etiquetas.csv
python 06_validacion_loso.py --crudo crudo --csv etiquetas.csv --epocas 5
```

### Lo que debes ver (ejecución de referencia, semillas fijas)

```
Imágenes por partición y clase:
clase      enojo  feliz  sorpresa
particion
test          32     16        32
train        171    137       172
val           28     21        31

Verificación de fuga: OK (cada sujeto está en una sola partición)
...
Clases (orden alfabético de las carpetas): ['enojo', 'feliz', 'sorpresa']
Media=0.5882  Desv=0.1672  (calculadas solo con train)
Pesos por clase: {'enojo': 0.936, 'feliz': 1.168, 'sorpresa': 0.93}
...
TEST (una sola vez, al final): UAR=1.000  UF1=1.000

A) Partición por IMAGEN  (hay fuga)   : exactitud media = 0.606 ± 0.041
B) Partición por SUJETO  (sin fuga)   : exactitud media = 0.470 ± 0.069

LOSO (predicciones agrupadas): UAR = 0.679   UF1 = 0.675
```

---

## 3. Cómo leer estos resultados (la parte que más se aprende)

Los números **parecen contradictorios** y esa es la lección:

| Evaluación | Resultado | ¿Por qué? |
|:-----------|:----------|:----------|
| Un solo *split* por sujeto, test = **2 sujetos** | UAR = **1.000** | Con 2 personas de test, el resultado depende de qué personas tocaron; en esta partición, resultaron "fáciles" |
| **LOSO**, 16 sujetos, predicciones agrupadas | UAR = **0.679** | Cada sujeto es test una vez; se promedia la dificultad de **todos** |
| Fuga: partición **por imagen** | exactitud 0.606 | Optimista: la red reconoce a la persona |
| Sin fuga: partición **por sujeto** | exactitud 0.470 | Estimación honesta con el clasificador de píxeles |

Moraleja: el UAR = 1.000 del paso 3 **no es un buen resultado: es un resultado poco informativo**. Una evaluación con tan pocas personas de test tiene una incertidumbre enorme ([[D07-evaluacion]], sección 6). Lo que sí puedes reportar con confianza es la cifra de LOSO con su intervalo de confianza por sujeto.

> [!warning] Sobre los datos sintéticos
> Las caras sintéticas tienen una dificultad artificial: la expresión es una variación de contraste deliberadamente sutil, y cada sujeto tiene un "hábito" de expresión (`--sesgo_sujeto`) para que la fuga por sujeto se pueda observar. Los números absolutos **no son predicciones** sobre datos reales; lo que sí se transfiere son las **diferencias** entre procedimientos (con fuga vs sin fuga; una partición vs LOSO).

---

## 4. Del ejemplo a tus datos reales: qué cambiar

El diseño es el mismo; cambian estos puntos.

| Paso | En el ejemplo | Con datos reales |
|:-----|:--------------|:-----------------|
| Origen | Imágenes generadas por código | Tus fotos o cuadros, guardados en `crudo/<sujeto>/...` |
| `etiquetas.csv` | Generado automáticamente | Tú lo construyes durante el etiquetado ([[D03-captura-y-etiquetado]]): `archivo, sujeto, clase` (+ `clip, onset, apex, offset`) |
| Preprocesamiento (`preprocesar` en `02_...`) | Solo gris + `resize` | Añade detección/recorte de rostro y alineación ([[D05-preprocesamiento]]); registra las imágenes donde falla |
| Tamaño (`--lado`) | 48 | 48 para macroexpresiones; 96–128 si buscas movimientos sutiles |
| Clases | `feliz, enojo, sorpresa` | Las de tu taxonomía; revisa desbalance con `05_validar_dataset.py` |
| Partición | `particionar_por_sujeto` (mejor de 200 barajadas) | Igual; con pocos sujetos usa además LOSO |
| Red | CNN de 2 capas | Empieza igual; si hay pocos datos, prueba transferencia de aprendizaje ([[B18-cnn]]) |
| Entrada para microexpresiones | Imagen en gris (1 canal) | Flujo óptico onset→apex (2 canales); cambia `Conv2d(1,…)` por `Conv2d(2,…)` ([[D09-como-python-carga-el-dataset]], sección 6) |

### Dónde está "el dataset" para Python

Respondiendo la pregunta original de forma directa: Python **no adivina** dónde están tus datos; se lo dices con **una ruta**, y la estructura de carpetas bajo esa ruta le dice todo lo demás:

```python
from torchvision import datasets, transforms
# Cambia "dataset/train" por la ruta de TU carpeta de entrenamiento
train = datasets.ImageFolder("dataset/train", transform=transforms.ToTensor())   # ← esta línea ES "agárralo de aquí"
print(train.classes, len(train))
```

Todo lo que una clase "descargable" (`CIFAR10`, `FER2013`…) hace de más es **bajar y desempaquetar** primero ([[D01-que-es-un-dataset-de-imagenes]], sección 5); después la lectura funciona igual que `ImageFolder` o que tu propio `Dataset` con CSV ([[D09-como-python-carga-el-dataset]]).

---

## 5. Generar la ficha del dataset automáticamente

Parte de la ficha ([[D02-diseno-del-problema-y-clases]], sección 8) se puede producir desde el manifiesto. Esto evita que el documento y los datos se desincronicen:

```python title:"ficha_automatica.py"
import pandas as pd      # (to_markdown() requiere: pip install tabulate)

man = pd.read_csv("dataset/manifiesto.csv")

print("# Ficha automática del dataset\n")
print(f"- Imágenes totales : {len(man)}")
print(f"- Sujetos          : {man['sujeto'].nunique()}")
print(f"- Clases           : {sorted(man['clase'].unique())}\n")

print("## Imágenes por partición y clase")
print(pd.crosstab(man["particion"], man["clase"], margins=True).to_markdown(), "\n")

print("## Sujetos por partición")
sujetos = man.groupby("particion")["sujeto"].agg(lambda s: ", ".join(sorted(s.unique())))
for particion, lista in sujetos.items():
    print(f"- {particion}: {lista}")

fuga = man.groupby("sujeto")["particion"].nunique().max() > 1
print(f"\n## Verificación de fuga por sujeto: {'¡FUGA!' if fuga else 'sin fuga'}")
print("## Razón de desbalance (mayor/menor):",
      round(man['clase'].value_counts().max() / man['clase'].value_counts().min(), 2))
```

---

## 6. Plantilla de informe para entregar

Un resultado sin su protocolo no se puede interpretar ni repetir. Estructura mínima (más detalle en [[D07-evaluacion]], sección 8):

1. **Problema y clases** (con definición de cada una).
2. **Datos**: origen, número de sujetos, de imágenes y distribución por clase; cámara y fps; consentimiento.
3. **Etiquetado**: quién, manual, acuerdo entre anotadores ($\kappa$).
4. **Preprocesamiento**: detección, alineación, tamaño, normalización (con $\mu,\sigma$).
5. **Partición**: por sujeto, semilla, lista de sujetos por partición, verificación de fuga.
6. **Modelo y entrenamiento**: arquitectura, pérdida (¿con pesos?), optimizador, épocas.
7. **Evaluación**: protocolo (LOSO), UAR, UF1, exactitud, líneas base, intervalo de confianza por sujeto, matriz de confusión.
8. **Análisis de errores y limitaciones.**

---

## 7. Extensiones para seguir aprendiendo

1. **Intervalos de confianza:** añade a `06_validacion_loso.py` el bootstrap por sujeto de [[D07-evaluacion]].
2. **Aumento de datos:** agrega las transformaciones suaves de [[D06-desbalance-y-aumento-de-datos]] al `transform` de train y mide el cambio en UAR con LOSO.
3. **Flujo óptico como entrada:** usa `DatasetFlujo` ([[D09-como-python-carga-el-dataset]]) y una CNN de 2 canales; compara contra la red con imágenes en gris. En datos con identidades distintas, ¿cuál sufre más con el cambio de sujeto?
4. **Desbalance fuerte:** corre el generador con proporciones muy desiguales y compara sin corrección, con pesos y con muestreo ponderado.
5. **Transferencia de aprendizaje:** reemplaza la CNN por una red preentrenada ([[B18-cnn]]) y observa qué ocurre con pocos sujetos.
6. **Con tus datos reales:** repite el pipeline y compara contra la línea base mayoritaria.

---

## Resumen

| Concepto | Idea clave |
|:---------|:-----------|
| Pipeline | crudo + CSV → partición por sujeto + preprocesamiento → validación → carga → entrenamiento → LOSO |
| Automatizar | Un script regenera todo el dataset: nada se organiza a mano |
| "Agárralo de aquí" | Una ruta + una estructura de carpetas conocida (o un `Dataset` propio) |
| Un solo split vs LOSO | Con pocos sujetos de test, un resultado excelente puede ser solo suerte; LOSO es la estimación fiable |
| Fuga | La misma red parece mucho mejor si la partición mezcla imágenes de una persona |
| Datos sintéticos | Sirven para aprender el procedimiento, no para predecir resultados reales |
| Informe | Protocolo completo: sin él, el número no se puede interpretar |

---

## Ejercicios

**C1.** En el ejemplo, la prueba con 2 sujetos dio UAR = 1.000 y LOSO dio 0.679. Un compañero dice "usemos el resultado de 1.000 porque es mejor". Redacta en tres frases por qué es un error.

**C2.** Lista, en orden, los seis pasos que ejecuta el pipeline y señala en cuáles puede producirse fuga de datos si se hacen mal.

**C3.** ¿Qué modificaciones concretas harías a `03_cargar_y_entrenar.py` para pasar de imágenes en gris a flujo óptico de 2 canales? Menciona al menos tres líneas/lugares.

**P1.** Ejecuta el pipeline con `--sesgo_sujeto 0.0` en el generador y compara el "optimismo por la fuga" con el obtenido con 0.8. Explica por qué cambia.

**P2.** Crea una carpeta `crudo_mio/` con 3 sujetos ficticios (imágenes de ruido aleatorio de $64\times64$) y un `etiquetas_mio.csv` a mano. Adapta `02_construir_dataset.py` para que acepte `--semilla` distinta y verifica con `05_validar_dataset.py` que el resultado es válido.

---

## Ver también

- [[D01-que-es-un-dataset-de-imagenes]] a [[D09-como-python-carga-el-dataset]] — la teoría de cada paso
- [[B18-cnn]] — redes convolucionales y transferencia de aprendizaje
- [[B23-pytorch]] — el loop de entrenamiento completo
- [[B13-metricas]] — métricas de clasificación en detalle
- [[03-ciclo-de-vida-del-dato]] — el ciclo del dato desde la recolección hasta el versionado

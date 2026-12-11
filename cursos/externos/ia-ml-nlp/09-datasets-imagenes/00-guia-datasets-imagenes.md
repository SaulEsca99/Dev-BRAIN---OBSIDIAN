---
tags: [datasets, imagenes, guia, indice, microexpresiones, IPN]
area: datasets-imagenes
tema: "Guía: cómo diseñar, organizar y cargar un dataset de imágenes para entrenar una red"
subtemas: [indice, orden-de-lectura, resumen-de-una-pagina, lista-de-verificacion, glosario]
related: ["[[D01-que-es-un-dataset-de-imagenes]]", "[[D10-proyecto-integrador]]", "[[00-indice]]", "[[B18-cnn]]", "[[B23-pytorch]]"]
created: 2026-12-11
fecha: 2026-12-11
---

# Guía: cómo diseñar, organizar y cargar un dataset de imágenes

> Esta carpeta responde, de principio a fin, una pregunta concreta: **¿cómo se genera un conjunto de datos de imágenes, qué características debe tener, cómo se organiza y cómo le dice uno a Python "este es mi dataset, tómalo de aquí"?** Se escribió para que alguien que sabe programar pero **nunca ha armado un dataset** pueda hacerlo por su cuenta, entendiendo la teoría que hay detrás de cada decisión. El caso guía son las **expresiones y microexpresiones faciales**, pero todo aplica a cualquier clasificación de imágenes.

---

## 1. Orden de lectura

Primero toda la teoría ("por qué"), luego la práctica ("cómo"):

| # | Nota | Pregunta que responde |
|:-:|:-----|:----------------------|
| **Teoría** | | |
| 1 | [[D01-que-es-un-dataset-de-imagenes]] | ¿Qué es un dataset? ¿Qué le exige la red a mis imágenes? ¿Qué hay dentro de los datasets descargados? |
| 2 | [[D02-diseno-del-problema-y-clases]] | ¿Qué clases defino? ¿Cuántos datos necesito? ¿Qué permisos y ética? |
| 3 | [[D03-captura-y-etiquetado]] | ¿Cómo capturo y etiqueto con calidad? ¿Cómo mido si las etiquetas son confiables? |
| 4 | [[D04-particion-de-datos]] | ¿Cómo divido en train/val/test sin engañarme? (fuga de datos, LOSO) |
| 5 | [[D05-preprocesamiento]] | ¿Cómo dejo todas las imágenes en el mismo formato? ¿Qué es el flujo óptico? |
| 6 | [[D06-desbalance-y-aumento-de-datos]] | ¿Qué hago si hay clases raras? ¿Cómo amplío los datos sin romper etiquetas? |
| 7 | [[D07-evaluacion]] | ¿Cómo sé qué tan buena resultó la red? (UAR, UF1, intervalos) |
| **Práctica** | | |
| 8 | [[D08-organizacion-en-disco]] | ¿Cómo organizo las carpetas y el manifiesto? |
| 9 | [[D09-como-python-carga-el-dataset]] | ¿Cómo hace Python para leerlo? (`Dataset`, `DataLoader`, `ImageFolder`) |
| 10 | [[D10-proyecto-integrador]] | Todo junto, ejecutable, y cómo pasarlo a datos reales |

> [!tip] Si solo tienes 30 minutos
> Lee la sección 2 de esta guía (resumen de una página), luego [[D04-particion-de-datos]] y [[D08-organizacion-en-disco]], y ejecuta `scripts/00_ejecutar_todo.sh`.

---

## 2. Resumen de una página

**1. Un dataset es una lista de ejemplos resueltos.** Cada muestra es una imagen (un tensor de números), su etiqueta y metadatos (sobre todo: *¿de qué persona es?*). La red solo ve imagen y etiqueta; los metadatos sirven para no engañarte.

**2. La carpeta es la etiqueta.** La forma más simple de organizar es `dataset/{train,val,test}/<clase>/imagen.png`. Con esa estructura, una línea de Python (`ImageFolder("dataset/train")`) lee todo: las clases salen de los nombres de carpeta (en orden alfabético).

**3. Cuando hay metadatos, usa un manifiesto.** Un CSV con `archivo, sujeto, clase, particion…` y un script que genera las carpetas desde él. Nunca ordenes a mano.

**4. Todas las imágenes deben tener el mismo tamaño y canales.** Porque la red apila imágenes en lotes y su capa final espera un número fijo de entradas. Se logra detectando el rostro, alineándolo, recortando y redimensionando.

**5. Divide por persona, no por imagen.** Si fotos de la misma persona están en entrenamiento y prueba, la red reconoce a la persona y el resultado sale inflado. Con pocos sujetos usa *leave-one-subject-out* y junta las predicciones.

**6. Las clases casi nunca están balanceadas.** Usa pesos por clase o muestreo ponderado y **mide con UAR/UF1**, no con exactitud.

**7. Las microexpresiones son movimiento.** Duran fracciones de segundo; necesitan cámaras de alta velocidad, no se pueden posar y se representan mejor con flujo óptico entre el cuadro inicial y el pico.

**8. La calidad de las etiquetas manda.** Dos anotadores independientes y el kappa de Cohen ($\kappa$) miden la confiabilidad.

**9. El rostro es dato personal.** Consentimiento informado, seudónimos en los archivos y revisión institucional antes de capturar.

---

## 3. Lista de verificación de un dataset listo para entrenar

- [ ] La pregunta, las clases y su definición están escritas ([[D02-diseno-del-problema-y-clases]]).
- [ ] Hay consentimiento y los archivos usan códigos, no nombres.
- [ ] Hay un manifiesto con `sujeto`, `clase` y (si aplica) `clip`, `onset`, `apex`, `offset` ([[D03-captura-y-etiquetado]]).
- [ ] Se midió el acuerdo entre anotadores ($\kappa$).
- [ ] La partición es **por sujeto** y verificada automáticamente ([[D04-particion-de-datos]]).
- [ ] Todas las imágenes tienen mismo tamaño, canales y formato sin pérdida ([[D05-preprocesamiento]]).
- [ ] La normalización se calculó solo con train y se guardó.
- [ ] Se conoce el desbalance y se eligió una estrategia ([[D06-desbalance-y-aumento-de-datos]]).
- [ ] El aumento de datos es solo en train y después de dividir.
- [ ] Se reportan UAR, UF1, líneas base e intervalo de confianza ([[D07-evaluacion]]).
- [ ] El dataset se regenera con un script a partir del crudo y el manifiesto ([[D08-organizacion-en-disco]]).
- [ ] El orden de las clases está guardado junto al modelo ([[D09-como-python-carga-el-dataset]]).

---

## 4. Los scripts

La subcarpeta `scripts/` contiene código completo, probado y comentado:

```
scripts/
├── 00_ejecutar_todo.sh               # corre los seis pasos en orden
├── 01_generar_dataset_sintetico.py   # imágenes de ejemplo + etiquetas.csv
├── 02_construir_dataset.py           # partición por sujeto + preprocesamiento
├── 03_cargar_y_entrenar.py           # ImageFolder, DataLoader, CNN, UAR/UF1
├── 04_demo_fuga_de_datos.py          # cuánto "regala" una mala partición
├── 05_validar_dataset.py             # auditoría automática del dataset
├── 06_validacion_loso.py             # leave-one-subject-out
└── requirements.txt
```

Uso rápido:

```bash
pip install -r scripts/requirements.txt
bash scripts/00_ejecutar_todo.sh trabajo_datasets
```

---

## 5. Glosario rápido

| Término | Significado |
|:--------|:------------|
| Muestra | Un ejemplo: imagen (o clip) + etiqueta + metadatos |
| Etiqueta | La clase correcta asignada a la muestra |
| Metadatos | Datos sobre la muestra que no entran a la red (sujeto, clip, fecha…) |
| Partición | Subconjunto del dataset: train, val o test |
| Fuga de datos | Información del test que contamina el entrenamiento; infla el resultado |
| LOSO | *Leave-One-Subject-Out*: cada sujeto es test una vez |
| Manifiesto | CSV que describe cada muestra y su partición |
| Onset / apex / offset | Cuadros de inicio, pico y fin de un movimiento facial |
| Flujo óptico | Campo de desplazamientos píxel a píxel entre dos cuadros |
| UAR / UF1 | Recall y F1 promediados **sin ponderar** por clase |
| Kappa de Cohen | Acuerdo entre dos anotadores descontando el azar |
| `Dataset` / `DataLoader` | Objeto que entrega muestras / objeto que las agrupa en lotes |

---

## Ver también

- [[00-indice]] — índice general del banco de conocimiento
- [[03-ciclo-de-vida-del-dato]] — el ciclo del dato en ML
- [[B10-preprocesamiento]] — preprocesamiento de datos tabulares
- [[B13-metricas]] — métricas de clasificación
- [[B18-cnn]] — redes convolucionales
- [[B23-pytorch]] — PyTorch en la práctica

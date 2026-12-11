---
tags: [datasets, organizacion, estructura-de-carpetas, manifiesto, imagefolder, nomenclatura, reproducibilidad, IPN]
area: datasets-imagenes
tema: "Organización del dataset en disco"
subtemas: [imagefolder, manifiesto-csv, secuencias-de-cuadros, nomenclatura, enlaces-simbolicos, hash-de-contenido, tamano-en-disco, versionado]
related: ["[[D01-que-es-un-dataset-de-imagenes]]", "[[D03-captura-y-etiquetado]]", "[[D04-particion-de-datos]]", "[[D09-como-python-carga-el-dataset]]", "[[03-ciclo-de-vida-del-dato]]"]
created: 2026-12-11
fecha: 2026-12-11
---

# Organización del dataset en disco

> La carpeta **es** la interfaz entre tus datos y Python. Si la estructura sigue una convención conocida, una sola línea de código la lee; si es caprichosa, tendrás que escribir (y depurar) tu propio lector. Esta nota responde la pregunta práctica del profe: *"¿cómo organizo mis imágenes para decirle a Python: este es mi conjunto de datos, agárralo de aquí?"*

---

## 1. Tres esquemas de organización

### Esquema A — Carpeta por clase (convención `ImageFolder`)

```
dataset/
├── train/
│   ├── enojo/      S01_f000.png  S01_f003.png  S02_f001.png ...
│   ├── feliz/      ...
│   └── sorpresa/   ...
├── val/
│   ├── enojo/ ...
│   └── ...
└── test/
    └── ...
```

La **etiqueta es el nombre de la carpeta** y la **partición es la carpeta de primer nivel**. Es el esquema que `torchvision.datasets.ImageFolder` y `tf.keras.utils.image_dataset_from_directory` entienden sin configuración.

### Esquema B — Carpeta plana + manifiesto CSV

```
dataset/
├── imagenes/   img_000001.png  img_000002.png  ...
└── manifiesto.csv
        archivo,sujeto,clase,particion
        img_000001.png,S01,feliz,train
        img_000002.png,S03,enojo,test
```

Aquí las carpetas no cargan significado; **todo está en la tabla**. Es más flexible (puedes reasignar particiones cambiando una columna, sin mover archivos) y necesaria cuando hay metadatos adicionales (sujeto, clip, anotadores). Se lee con un `Dataset` propio ([[D09-como-python-carga-el-dataset]]).

### Esquema C — Secuencias: una carpeta por clip

```
crudo/
└── S03/
    └── clip_014/
        ├── frame_0000.png
        ├── frame_0001.png
        └── ...
etiquetas.csv      (clip, sujeto, clase, onset, apex, offset)
```

Para microexpresiones, la muestra no es una imagen sino un **clip**. Cada clip es una carpeta de cuadros numerados, y el CSV dice a qué clase pertenece y dónde están *onset*, *apex* y *offset* ([[D03-captura-y-etiquetado]]).

### ¿Cuál elegir?

| Situación | Esquema recomendado |
|:----------|:--------------------|
| Fotos sueltas, una etiqueta por foto, pocas columnas de metadatos | **A** (la más simple) |
| Necesitas sujeto, clip o varias anotaciones; vas a cambiar particiones | **B** |
| Secuencias de video / microexpresiones | **C** como "crudo" y **A o B** como dataset derivado |

> [!tip] La combinación que recomiendo
> Guarda siempre el material **crudo** (esquema C o plano) y un **manifiesto** (CSV). Genera el esquema A **con un script** a partir de ellos. Así la organización es reproducible: si cambias la semilla o el criterio de partición, regeneras todo en segundos y nada queda "a mano".

---

## 2. Qué espera exactamente `ImageFolder`

Reglas (verificables con el script de abajo):

1. La raíz que le das (por ejemplo `dataset/train`) debe contener **una subcarpeta por clase**.
2. El nombre de cada subcarpeta es el nombre de la clase; los índices se asignan por **orden alfabético**.
3. Dentro de cada carpeta de clase **puede haber subcarpetas**; las imágenes se buscan recursivamente (útil para `enojo/S01/…`).
4. Solo toma archivos con extensiones de imagen conocidas (`.png`, `.jpg`, `.jpeg`, `.bmp`, `.tif`…); ignora `.DS_Store`, `Thumbs.db`, etc.
5. Una carpeta de clase **vacía** produce un error: no puede existir una clase sin ejemplos.
6. **Debes crear una instancia por partición** (`ImageFolder("dataset/train")`, `ImageFolder("dataset/val")`…); las clases deben coincidir en las tres.

```python title:"reglas_de_imagefolder.py"
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
from torchvision import datasets

def crear(ruta: Path):
    ruta.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.zeros((8, 8), dtype=np.uint8)).save(ruta)

with tempfile.TemporaryDirectory() as t:
    raiz = Path(t) / "train"
    crear(raiz / "feliz" / "a.png")
    crear(raiz / "feliz" / "S01" / "b.png")          # subcarpeta DENTRO de la clase
    crear(raiz / "enojo" / "c.png")
    (raiz / "enojo" / ".DS_Store").write_text("basura de macOS")   # se ignora

    ds = datasets.ImageFolder(str(raiz))
    print("clases        :", ds.classes)               # ['enojo', 'feliz'] (orden alfabético)
    print("class_to_idx  :", ds.class_to_idx)
    print("nº de muestras:", len(ds), "(incluye la subcarpeta, ignora .DS_Store)")
    print("muestras      :", [(Path(p).name, c) for p, c in ds.samples])

    (raiz / "sorpresa").mkdir()                        # clase vacía
    try:
        datasets.ImageFolder(str(raiz))
    except FileNotFoundError as e:
        print("clase vacía -> error:", str(e)[:70], "...")
```

---

## 3. Generar la estructura desde el manifiesto

Esta es la forma de no "ordenar a mano". Dado el crudo y un CSV con la columna `particion`:

```python title:"crear_estructura_desde_manifiesto.py"
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

def construir(manifiesto: pd.DataFrame, crudo: Path, destino: Path, enlaces: bool = True):
    """Crea destino/<particion>/<clase>/<archivo> a partir del manifiesto.
    enlaces=True usa enlaces simbólicos (no duplica los archivos en disco)."""
    for _, f in manifiesto.iterrows():
        origen = (crudo / f["archivo"]).resolve()
        carpeta = destino / f["particion"] / f["clase"]
        carpeta.mkdir(parents=True, exist_ok=True)
        nuevo = carpeta / f["archivo"].replace("/", "_")      # nombre único aplanado
        if enlaces:
            os.symlink(origen, nuevo)
        else:
            shutil.copy2(origen, nuevo)

def arbol(raiz: Path, nivel_max: int = 2):
    for p in sorted(raiz.rglob("*")):
        if len(p.relative_to(raiz).parts) <= nivel_max:
            print("  " * (len(p.relative_to(raiz).parts) - 1) + p.name + ("/" if p.is_dir() else ""))

# Demostración con datos de juguete en una carpeta temporal
with tempfile.TemporaryDirectory() as t:
    t = Path(t)
    filas = []
    for s, clase, part in [("S01", "feliz", "train"), ("S01", "enojo", "train"),
                           ("S02", "feliz", "val"), ("S03", "enojo", "test")]:
        (t / "crudo" / s).mkdir(parents=True, exist_ok=True)
        archivo = f"{s}/{clase}_000.png"
        Image.fromarray(np.zeros((8, 8), dtype=np.uint8)).save(t / "crudo" / archivo)
        filas.append((archivo, s, clase, part))
    man = pd.DataFrame(filas, columns=["archivo", "sujeto", "clase", "particion"])

    construir(man, t / "crudo", t / "dataset", enlaces=True)
    arbol(t / "dataset", nivel_max=3)
    print("enlace apunta a:", (t / "dataset/train/feliz/S01_feliz_000.png").resolve().name)
```

**Enlaces simbólicos vs. copias.** El enlace es un "atajo" al archivo original: no ocupa espacio extra y permite regenerar la estructura al instante. Las copias duplican el espacio pero hacen el dataset autónomo (útil para comprimirlo y compartirlo). En Windows, crear enlaces simbólicos puede requerir permisos de administrador; si falla, usa `enlaces=False`.

---

## 4. Nomenclatura de archivos

Reglas que ahorran horas de depuración:

| Regla | Ejemplo bueno | Ejemplo malo |
|:------|:--------------|:-------------|
| Solo letras ASCII, números, `_` y `-` | `S03_clip014_f0021.png` | `Sujeto 3 (copia) é.png` |
| Sin espacios ni acentos | `sorpresa` | `Sorpresa ` / `sorpresá` |
| Ceros a la izquierda para ordenar | `f0021` antes de `f0100` | `f21` después de `f100` (orden alfabético) |
| El identificador del sujeto va en el nombre | `S03_...` | `IMG_0045.png` (no sabes de quién es) |
| Clases en minúsculas y consistentes | `enojo` | `Enojo` en una carpeta y `enojo` en otra |

Los ceros a la izquierda importan porque el orden alfabético compara carácter por carácter: `"f100" < "f21"` es verdadero, y tus cuadros quedarían desordenados.

---

## 5. Cuánto pesa (y por qué importa elegir bien el formato)

Una imagen en gris sin comprimir pesa $H\times W$ bytes; en color, $H\times W\times3$.

| Caso | Cálculo | Tamaño |
|:-----|:--------|-------:|
| 640 imágenes $48\times48$ gris | $640\cdot2304$ B | ≈ 1.4 MB |
| 1 cuadro $640\times480$ gris | $307{,}200$ B | ≈ 0.3 MB |
| 1 s de video a 200 fps, $640\times480$ gris sin comprimir | $200\cdot307{,}200$ B | ≈ 61 MB |
| Un clip de 0.5 s (100 cuadros) | | ≈ 31 MB |
| 250 clips de 0.5 s | | ≈ 7.7 GB |

PNG comprime sin pérdida (típicamente a un tercio o menos para caras), así que un dataset real de microexpresiones puede ocupar decenas de GB. Consecuencias prácticas:

- Preprocesa **una vez** (recorte, alineación, tamaño) y entrena con el resultado pequeño; no recortes en cada época.
- **No subas las imágenes a GitHub:** pesan demasiado y, además, son datos personales ([[D02-diseno-del-problema-y-clases]]). Sube el código, el manifiesto *sin rutas personales* y la ficha del dataset.
- Para datasets grandes, guarda los tensores preprocesados en `.npy` o `.npz`: se leen mucho más rápido que miles de PNG.

---

## 6. Verificaciones automáticas

Un dataset organizado a mano siempre tiene errores. Estas comprobaciones se automatizan (`scripts/05_validar_dataset.py` las ejecuta todas):

| Comprobación | Qué detecta |
|:-------------|:------------|
| Existen train/val/test y cada una tiene todas las clases | Particiones o clases faltantes |
| Todas las imágenes se abren y tienen el mismo tamaño/modo | Archivos corruptos o formatos mezclados |
| Ningún sujeto en más de una partición | **Fuga por sujeto** |
| Ninguna imagen repetida entre particiones (hash de contenido) | Duplicados, que son fuga |
| El manifiesto coincide con los archivos en disco | Archivos huérfanos o faltantes |
| Razón de desbalance | Necesidad de pesos o muestreo ([[D06-desbalance-y-aumento-de-datos]]) |

El **hash de contenido** (MD5 o SHA-256) es una "huella digital" del archivo: dos archivos con el mismo contenido tienen el mismo hash, aunque se llamen distinto.

```python title:"hash_y_duplicados.py"
import hashlib
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

def md5(ruta: Path) -> str:
    return hashlib.md5(ruta.read_bytes()).hexdigest()

with tempfile.TemporaryDirectory() as t:
    t = Path(t)
    rng = np.random.default_rng(0)
    for nombre in ("train_a.png", "train_b.png", "test_c.png"):
        Image.fromarray(rng.integers(0, 256, (16, 16), dtype=np.uint8)).save(t / nombre)
    # test_d es una COPIA exacta de train_a con otro nombre (fuga!)
    (t / "test_d.png").write_bytes((t / "train_a.png").read_bytes())

    grupos = defaultdict(list)
    for f in sorted(t.glob("*.png")):
        grupos[md5(f)].append(f.name)
    for h, nombres in grupos.items():
        if len(nombres) > 1:
            print("DUPLICADOS:", nombres, "-> hash", h[:10], "...")
```

---

## 7. Reproducibilidad y versionado

Lo que debe poder repetirse **sin tu memoria**: que otra persona (o tú dentro de seis meses) obtenga exactamente el mismo dataset. Guarda junto al dataset:

1. El **manifiesto** final (con la columna `particion`).
2. La **semilla** y el script que generó la partición (`02_construir_dataset.py`).
3. La **ficha del dataset** ([[D02-diseno-del-problema-y-clases]]).
4. La lista de sujetos por partición.
5. Un **hash del manifiesto** (para detectar si alguien lo modificó).
6. Si el dataset cambia con el tiempo: una herramienta de versionado de datos (DVC, mencionada en [[03-ciclo-de-vida-del-dato]]).

---

## Resumen

| Concepto | Idea clave |
|:---------|:-----------|
| Esquema A | `partición/clase/archivo`: el que `ImageFolder` entiende solo |
| Esquema B | Carpeta plana + CSV: flexible, imprescindible con metadatos |
| Esquema C | Una carpeta por clip de cuadros: la unidad en microexpresiones |
| Buena práctica | Crudo + manifiesto → **script** → dataset derivado |
| `ImageFolder` | Clases por orden alfabético, busca recursivamente, ignora archivos no-imagen, falla con clases vacías |
| Nombres | ASCII, sin espacios, ceros a la izquierda, sujeto en el nombre |
| Tamaño | 200 fps × $640\times480$ gris ≈ 61 MB/s sin comprimir; preprocesa una vez |
| Validación | Automatizar: particiones, formatos, fuga por sujeto, duplicados por hash |

---

## Ejercicios

**C1.** ¿Qué ventaja tiene guardar la partición como una columna del manifiesto en lugar de mover archivos a carpetas `train/val/test` a mano?

**C2.** Explica por qué `f21` aparece después de `f100` al ordenar alfabéticamente y cómo evitarlo al nombrar los cuadros.

**C3.** ¿Por qué un duplicado exacto entre `train` y `test` es una fuga de datos aunque ningún sujeto "esté repartido"? ¿Qué herramienta lo detecta?

**P1.** Ejecuta `01_generar_dataset_sintetico.py` y `02_construir_dataset.py`, luego `05_validar_dataset.py`. Después copia a mano una imagen de `train` a `test` y vuelve a validar. ¿Qué errores aparecen?

**P2.** Calcula cuánto ocupa un dataset de 26 sujetos con 10 clips cada uno, de 80 cuadros a $480\times640$ en gris, sin comprimir. Si PNG lo reduce a la mitad, ¿cuánto queda?

---

## Ver también

- [[D01-que-es-un-dataset-de-imagenes]] — qué contienen los datasets descargados
- [[D03-captura-y-etiquetado]] — columnas del manifiesto
- [[D04-particion-de-datos]] — cómo se decide la columna `particion`
- [[D09-como-python-carga-el-dataset]] — leer esta estructura desde Python
- [[03-ciclo-de-vida-del-dato]] — almacenamiento y versionado (DVC)

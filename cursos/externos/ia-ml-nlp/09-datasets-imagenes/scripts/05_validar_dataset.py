"""
Auditoría automática de un dataset de imágenes organizado en
    <raiz>/{train,val,test}/<clase>/*.png      +   <raiz>/manifiesto.csv

Revisa (y falla con un mensaje claro si algo está mal):
  1. Que existan las tres particiones y todas las clases en cada una.
  2. Que todas las imágenes se puedan abrir y tengan el mismo tamaño/canales.
  3. Que no haya imágenes duplicadas (mismo contenido) entre particiones.
  4. Que ningún sujeto aparezca en más de una partición (si hay manifiesto).
  5. Que el manifiesto y los archivos en disco coincidan.
  6. Reporta el desbalance de clases.

Uso:
    python 05_validar_dataset.py --raiz dataset
"""
import argparse
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
from PIL import Image

PARTICIONES = ("train", "val", "test")
EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def md5(ruta: Path) -> str:
    return hashlib.md5(ruta.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raiz", default="dataset")
    args = ap.parse_args()
    raiz = Path(args.raiz)
    errores, avisos = [], []

    # 1) Estructura
    clases_por_part = {}
    for p in PARTICIONES:
        d = raiz / p
        if not d.is_dir():
            errores.append(f"Falta la carpeta de partición: {d}")
            continue
        clases_por_part[p] = sorted(c.name for c in d.iterdir() if c.is_dir())
    todas = set().union(*clases_por_part.values()) if clases_por_part else set()
    for p, cl in clases_por_part.items():
        faltan = todas - set(cl)
        if faltan:
            errores.append(f"'{p}' no tiene las clases: {sorted(faltan)}")

    # 2) Lectura y formato uniforme + 3) duplicados
    formatos, hashes, conteo = Counter(), defaultdict(list), Counter()
    archivos_disco = set()
    for p in clases_por_part:
        for c in clases_por_part[p]:
            for f in sorted((raiz / p / c).iterdir()):
                if f.suffix.lower() not in EXT:
                    continue
                try:
                    with Image.open(f) as im:
                        formatos[(im.size, im.mode)] += 1
                except Exception as e:  # imagen corrupta
                    errores.append(f"No se puede abrir {f}: {e}")
                    continue
                hashes[md5(f)].append((p, str(f)))
                conteo[(p, c)] += 1
                archivos_disco.add(f.name)

    if len(formatos) > 1:
        errores.append(f"Formatos mezclados (tamaño, modo): {dict(formatos)}")
    for h, lugares in hashes.items():
        if len(lugares) > 1 and len({p for p, _ in lugares}) > 1:
            errores.append(f"Imagen duplicada en varias particiones: {[l for _, l in lugares]}")

    # 4) y 5) Manifiesto
    man = raiz / "manifiesto.csv"
    if man.exists():
        df = pd.read_csv(man)
        multi = df.groupby("sujeto")["particion"].nunique()
        multi = multi[multi > 1]
        if len(multi):
            errores.append(f"FUGA: sujetos en más de una partición: {list(multi.index)}")
        en_manifiesto = {a.replace("/", "_") for a in df["archivo"]}
        if en_manifiesto != archivos_disco:
            errores.append(f"Manifiesto y disco no coinciden "
                           f"({len(en_manifiesto ^ archivos_disco)} archivos de diferencia)")
    else:
        avisos.append("No hay manifiesto.csv: no se puede verificar la fuga por sujeto.")

    # 6) Desbalance
    print("Conteo por partición y clase:")
    tabla = pd.DataFrame(
        [[conteo[(p, c)] for c in sorted(todas)] for p in clases_por_part],
        index=list(clases_por_part), columns=sorted(todas))
    print(tabla)
    total_por_clase = tabla.sum()
    razon = total_por_clase.max() / max(total_por_clase.min(), 1)
    print(f"\nRazón de desbalance (clase mayor / clase menor): {razon:.2f}")
    if razon > 3:
        avisos.append("Desbalance fuerte (>3): usa pesos por clase o muestreo ponderado y reporta UAR/UF1.")
    print("Formato de imagen (tamaño, modo):", dict(formatos))

    for a in avisos:
        print("AVISO:", a)
    if errores:
        print("\nERRORES:")
        for e in errores:
            print(" -", e)
        raise SystemExit(1)
    print("\nDataset VÁLIDO.")


if __name__ == "__main__":
    main()

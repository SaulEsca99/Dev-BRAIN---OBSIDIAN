"""
Convierte imágenes crudas + etiquetas.csv en un dataset listo para entrenar:

    dataset/
      train/<clase>/*.png
      val/<clase>/*.png
      test/<clase>/*.png
      manifiesto.csv         (archivo, sujeto, clase, particion)

Reglas que implementa (explicadas en D04, D05 y D08):
  1. La partición se hace POR SUJETO (nunca se separan las fotos de una persona
     entre train y test) -> evita la fuga de datos.
  2. Se intenta que cada partición tenga todas las clases (estratificación
     aproximada a nivel sujeto).
  3. Preprocesamiento uniforme: escala de grises, tamaño fijo.

Uso:
    python 02_construir_dataset.py --crudo crudo --csv etiquetas.csv --salida dataset
"""
import argparse
import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


def particionar_por_sujeto(df: pd.DataFrame, f_val: float, f_test: float, semilla: int, intentos: int = 200):
    """Asigna cada SUJETO a train/val/test. Prueba varias barajadas y se queda
    con la que mejor conserva la proporción de clases en cada partición."""
    sujetos = df["sujeto"].unique()
    n = len(sujetos)
    n_test, n_val = max(1, round(n * f_test)), max(1, round(n * f_val))
    global_p = df["clase"].value_counts(normalize=True)

    rng = np.random.default_rng(semilla)
    mejor, mejor_costo = None, np.inf
    for _ in range(intentos):
        perm = rng.permutation(sujetos)
        asign = {s: "test" for s in perm[:n_test]}
        asign.update({s: "val" for s in perm[n_test:n_test + n_val]})
        asign.update({s: "train" for s in perm[n_test + n_val:]})
        part = df["sujeto"].map(asign)
        costo = 0.0
        for p in ("train", "val", "test"):
            sub = df[part == p]["clase"].value_counts(normalize=True).reindex(global_p.index, fill_value=0)
            costo += float(np.abs(sub - global_p).sum())
        if costo < mejor_costo:
            mejor, mejor_costo = asign, costo
    return df["sujeto"].map(mejor)


def preprocesar(ruta: Path, lado: int) -> np.ndarray:
    img = cv2.imread(str(ruta), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(ruta)
    return cv2.resize(img, (lado, lado), interpolation=cv2.INTER_AREA)


def verificar_sin_fuga(df: pd.DataFrame) -> None:
    por_sujeto = df.groupby("sujeto")["particion"].nunique()
    malos = por_sujeto[por_sujeto > 1]
    assert malos.empty, f"¡Fuga! Sujetos en más de una partición: {list(malos.index)}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--crudo", default="crudo")
    ap.add_argument("--csv", default="etiquetas.csv")
    ap.add_argument("--salida", default="dataset")
    ap.add_argument("--lado", type=int, default=48)
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--test", type=float, default=0.15)
    ap.add_argument("--semilla", type=int, default=42)
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    df["particion"] = particionar_por_sujeto(df, args.val, args.test, args.semilla)
    verificar_sin_fuga(df)

    salida = Path(args.salida)
    if salida.exists():
        shutil.rmtree(salida)
    for _, fila in df.iterrows():
        destino = salida / fila["particion"] / fila["clase"]
        destino.mkdir(parents=True, exist_ok=True)
        img = preprocesar(Path(args.crudo) / fila["archivo"], args.lado)
        nombre = fila["archivo"].replace("/", "_")
        cv2.imwrite(str(destino / nombre), img)

    df[["archivo", "sujeto", "clase", "particion"]].to_csv(salida / "manifiesto.csv", index=False)

    print("Imágenes por partición y clase:")
    print(pd.crosstab(df["particion"], df["clase"]))
    print("\nSujetos por partición:")
    print(df.groupby("particion")["sujeto"].nunique())
    print("\nVerificación de fuga: OK (cada sujeto está en una sola partición)")


if __name__ == "__main__":
    main()

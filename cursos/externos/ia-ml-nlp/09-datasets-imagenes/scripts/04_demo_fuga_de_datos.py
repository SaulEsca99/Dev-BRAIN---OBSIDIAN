"""
Demuestra la FUGA DE DATOS por sujeto: el mismo clasificador obtiene un
resultado "mejor" cuando la partición reparte las fotos de una misma persona
entre train y test, aunque el modelo no haya aprendido nada útil sobre
la expresión.

Compara:
   A) partición aleatoria por imagen   (INCORRECTA)
   B) partición por sujeto             (CORRECTA)

Uso (después de 01_generar_dataset_sintetico.py):
    python 04_demo_fuga_de_datos.py --crudo crudo --csv etiquetas.csv
"""
import argparse

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.neighbors import KNeighborsClassifier


def cargar(crudo: str, df: pd.DataFrame, lado: int = 24) -> np.ndarray:
    X = []
    for ruta in df["archivo"]:
        img = cv2.imread(f"{crudo}/{ruta}", cv2.IMREAD_GRAYSCALE)
        X.append(cv2.resize(img, (lado, lado), interpolation=cv2.INTER_AREA).ravel() / 255.0)
    return np.array(X)


def exactitud(X, y, tr, te) -> float:
    return KNeighborsClassifier(n_neighbors=3).fit(X[tr], y[tr]).score(X[te], y[te])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--crudo", default="crudo")
    ap.add_argument("--csv", default="etiquetas.csv")
    ap.add_argument("--repeticiones", type=int, default=10)
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    X, y, g = cargar(args.crudo, df), df["clase"].to_numpy(), df["sujeto"].to_numpy()
    idx = np.arange(len(df))

    a, b = [], []
    for semilla in range(args.repeticiones):
        tr, te = train_test_split(idx, test_size=0.25, random_state=semilla, stratify=y)       # A) por imagen
        a.append(exactitud(X, y, tr, te))
        tr, te = next(GroupShuffleSplit(1, test_size=0.25, random_state=semilla).split(X, y, g))  # B) por sujeto
        b.append(exactitud(X, y, tr, te))

    print(f"A) Partición por IMAGEN  (hay fuga)   : exactitud media = {np.mean(a):.3f} ± {np.std(a):.3f}")
    print(f"B) Partición por SUJETO  (sin fuga)   : exactitud media = {np.mean(b):.3f} ± {np.std(b):.3f}")
    print(f"Optimismo por la fuga: {np.mean(a) - np.mean(b):+.3f}")


if __name__ == "__main__":
    main()

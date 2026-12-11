"""
Validación Leave-One-Subject-Out (LOSO): en cada vuelta, un sujeto distinto
es el test y los demás son train. Se juntan (pool) todas las predicciones y
se calcula UAR / UF1 una sola vez al final (así lo hacen los benchmarks de
microexpresiones).

Trabaja directamente sobre la carpeta cruda + etiquetas.csv.

Uso:
    python 06_validacion_loso.py --crudo crudo --csv etiquetas.csv --epocas 6 --max_sujetos 6
"""
import argparse

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import LeaveOneGroupOut

LADO = 32


def cargar(crudo: str, df: pd.DataFrame) -> np.ndarray:
    X = []
    for ruta in df["archivo"]:
        img = cv2.imread(f"{crudo}/{ruta}", cv2.IMREAD_GRAYSCALE)
        X.append(cv2.resize(img, (LADO, LADO), interpolation=cv2.INTER_AREA))
    return np.array(X, dtype=np.float32)[:, None] / 255.0       # (N, 1, H, W)


def red(k: int) -> nn.Module:
    return nn.Sequential(
        nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Dropout(0.3), nn.Linear(32 * (LADO // 4) ** 2, k))


def metricas(y, p, k):
    rec, f1 = [], []
    for c in range(k):
        tp = np.sum((y == c) & (p == c)); fp = np.sum((y != c) & (p == c)); fn = np.sum((y == c) & (p != c))
        r = tp / (tp + fn) if tp + fn else 0.0
        pr = tp / (tp + fp) if tp + fp else 0.0
        rec.append(r); f1.append(2 * pr * r / (pr + r) if pr + r else 0.0)
    return np.mean(rec), np.mean(f1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--crudo", default="crudo")
    ap.add_argument("--csv", default="etiquetas.csv")
    ap.add_argument("--epocas", type=int, default=6)
    ap.add_argument("--max_sujetos", type=int, default=0, help="0 = todos (LOSO completo)")
    args = ap.parse_args()
    torch.manual_seed(0)

    df = pd.read_csv(args.csv)
    if args.max_sujetos:
        df = df[df["sujeto"].isin(sorted(df["sujeto"].unique())[: args.max_sujetos])].reset_index(drop=True)
    clases = sorted(df["clase"].unique())
    y = df["clase"].map({c: i for i, c in enumerate(clases)}).to_numpy()
    X = cargar(args.crudo, df)
    g = df["sujeto"].to_numpy()
    k = len(clases)

    reales, preds = [], []
    for vuelta, (tr, te) in enumerate(LeaveOneGroupOut().split(X, y, g), 1):
        # Normalización con estadísticos SOLO del train de esta vuelta
        mu, sd = X[tr].mean(), X[tr].std()
        xtr, xte = torch.tensor((X[tr] - mu) / sd), torch.tensor((X[te] - mu) / sd)
        ytr = torch.tensor(y[tr])
        w = torch.tensor(len(tr) / (k * np.maximum(np.bincount(y[tr], minlength=k), 1)), dtype=torch.float32)
        m = red(k)
        opt = torch.optim.Adam(m.parameters(), lr=1e-3)
        lf = nn.CrossEntropyLoss(weight=w)
        for _ in range(args.epocas):
            m.train()
            perm = torch.randperm(len(tr))
            for i in range(0, len(tr), 32):
                b = perm[i:i + 32]
                opt.zero_grad(); lf(m(xtr[b]), ytr[b]).backward(); opt.step()
        m.eval()
        with torch.no_grad():
            p = m(xte).argmax(1).numpy()
        reales.append(y[te]); preds.append(p)
        print(f"Vuelta {vuelta:2d} | sujeto de test = {g[te][0]} | acc = {(p == y[te]).mean():.3f}")

    uar, uf1 = metricas(np.concatenate(reales), np.concatenate(preds), k)
    print(f"\nLOSO (predicciones agrupadas): UAR = {uar:.3f}   UF1 = {uf1:.3f}")


if __name__ == "__main__":
    main()

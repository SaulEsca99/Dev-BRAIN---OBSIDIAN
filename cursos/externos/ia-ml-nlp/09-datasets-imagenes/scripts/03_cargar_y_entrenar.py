"""
Carga el dataset construido por 02_construir_dataset.py y entrena una CNN pequeña.
Muestra las dos formas de cargarlo (ImageFolder y Dataset propio con CSV),
calcula media/desviación, pesos por clase y las métricas UAR / UF1.

Uso:
    python 03_cargar_y_entrenar.py --dataset dataset --epocas 8
"""
import argparse

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms


# ---------- 1) Dataset propio (lee manifiesto.csv) ----------
class DatasetCSV(Dataset):
    """Equivalente manual de ImageFolder, útil cuando las etiquetas viven en un CSV."""

    def __init__(self, raiz: str, particion: str, clases: list[str], transform=None):
        df = pd.read_csv(f"{raiz}/manifiesto.csv")
        self.df = df[df["particion"] == particion].reset_index(drop=True)
        self.raiz, self.particion, self.transform = raiz, particion, transform
        self.idx = {c: i for i, c in enumerate(clases)}

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, i: int):
        fila = self.df.iloc[i]
        ruta = f"{self.raiz}/{self.particion}/{fila['clase']}/{fila['archivo'].replace('/', '_')}"
        img = Image.open(ruta).convert("L")
        if self.transform:
            img = self.transform(img)
        return img, self.idx[fila["clase"]]


# ---------- 2) Estadísticos de normalización (SOLO con train) ----------
def media_desv(ds) -> tuple[float, float]:
    s, s2, n = 0.0, 0.0, 0
    for x, _ in ds:
        s += x.sum().item()
        s2 += (x ** 2).sum().item()
        n += x.numel()
    media = s / n
    return media, float(np.sqrt(s2 / n - media ** 2))   # Var = E[x^2] - E[x]^2


# ---------- 3) CNN pequeña ----------
class CNN(nn.Module):
    def __init__(self, n_clases: int, lado: int = 48):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.c = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(32 * (lado // 4) ** 2, n_clases))

    def forward(self, x):
        return self.c(self.f(x))


# ---------- 4) Métricas para desbalance ----------
def uar_uf1(y_real: np.ndarray, y_pred: np.ndarray, k: int) -> tuple[float, float]:
    """UAR = promedio de recalls por clase; UF1 = promedio de F1 por clase (macro)."""
    recalls, f1s = [], []
    for c in range(k):
        tp = np.sum((y_real == c) & (y_pred == c))
        fp = np.sum((y_real != c) & (y_pred == c))
        fn = np.sum((y_real == c) & (y_pred != c))
        rec = tp / (tp + fn) if tp + fn else 0.0
        pre = tp / (tp + fp) if tp + fp else 0.0
        recalls.append(rec)
        f1s.append(2 * pre * rec / (pre + rec) if pre + rec else 0.0)
    return float(np.mean(recalls)), float(np.mean(f1s))


def evaluar(modelo, loader, k):
    modelo.eval()
    reales, preds = [], []
    with torch.no_grad():
        for x, y in loader:
            reales.append(y.numpy())
            preds.append(modelo(x).argmax(1).numpy())
    return uar_uf1(np.concatenate(reales), np.concatenate(preds), k)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="dataset")
    ap.add_argument("--epocas", type=int, default=8)
    ap.add_argument("--lote", type=int, default=32)
    args = ap.parse_args()
    torch.manual_seed(0)

    base = transforms.Compose([transforms.Grayscale(), transforms.ToTensor()])
    crudo_train = datasets.ImageFolder(f"{args.dataset}/train", transform=base)
    clases = crudo_train.classes
    print("Clases (orden alfabético de las carpetas):", clases)
    print("class_to_idx:", crudo_train.class_to_idx)

    media, desv = media_desv(crudo_train)
    print(f"Media={media:.4f}  Desv={desv:.4f}  (calculadas solo con train)")

    tf = transforms.Compose([transforms.Grayscale(), transforms.ToTensor(), transforms.Normalize([media], [desv])])
    train = datasets.ImageFolder(f"{args.dataset}/train", transform=tf)
    val = datasets.ImageFolder(f"{args.dataset}/val", transform=tf)
    test = datasets.ImageFolder(f"{args.dataset}/test", transform=tf)

    # Comprobación: ImageFolder y el Dataset propio ven lo mismo
    propio = DatasetCSV(args.dataset, "train", clases, transform=tf)
    assert len(propio) == len(train), "Los dos cargadores deberían coincidir"
    print(f"DatasetCSV y ImageFolder coinciden: {len(propio)} imágenes de entrenamiento")

    # Pesos por clase: w_c = N / (K * n_c)
    conteos = np.bincount(train.targets, minlength=len(clases))
    pesos = len(train) / (len(clases) * conteos)
    print("Conteos train:", dict(zip(clases, conteos.tolist())))
    print("Pesos por clase:", dict(zip(clases, np.round(pesos, 3).tolist())))

    dl_train = DataLoader(train, batch_size=args.lote, shuffle=True)
    dl_val = DataLoader(val, batch_size=args.lote)
    dl_test = DataLoader(test, batch_size=args.lote)

    modelo = CNN(len(clases))
    perdida = nn.CrossEntropyLoss(weight=torch.tensor(pesos, dtype=torch.float32))
    opt = torch.optim.Adam(modelo.parameters(), lr=1e-3)

    for ep in range(1, args.epocas + 1):
        modelo.train()
        total = 0.0
        for x, y in dl_train:
            opt.zero_grad()
            l = perdida(modelo(x), y)
            l.backward()
            opt.step()
            total += l.item() * len(y)
        uar, uf1 = evaluar(modelo, dl_val, len(clases))
        print(f"Época {ep:2d} | pérdida={total / len(train):.4f} | val UAR={uar:.3f}  UF1={uf1:.3f}")

    uar, uf1 = evaluar(modelo, dl_test, len(clases))
    print(f"\nTEST (una sola vez, al final): UAR={uar:.3f}  UF1={uf1:.3f}")


if __name__ == "__main__":
    main()

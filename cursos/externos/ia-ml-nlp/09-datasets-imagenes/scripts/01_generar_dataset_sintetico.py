"""
Genera un dataset SINTÉTICO de "caras" para practicar todo el pipeline
sin depender de datos reales (ni de permisos de privacidad).

Estructura de salida:
    crudo/
      S01/ feliz_000.png, enojo_001.png, ...
      S02/ ...
    etiquetas.csv   (archivo, sujeto, clase, cuadro_inicio, cuadro_pico, cuadro_fin)

Cada sujeto tiene su propio "estilo" (brillo, tamaño de cara, ruido) para que
la fuga de datos entre sujetos sea visible si se divide mal el dataset.

Uso:
    python 01_generar_dataset_sintetico.py --salida crudo --sujetos 12
"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

CLASES = ["feliz", "enojo", "sorpresa"]
# Desbalance intencional: "feliz" es más frecuente que "sorpresa"
PROPORCION = {"feliz": 0.5, "enojo": 0.3, "sorpresa": 0.2}


def dibujar_cara(clase: str, estilo: dict, rng: np.random.Generator, lado: int = 96, contraste: float = 1.0) -> np.ndarray:
    """Devuelve una imagen en escala de grises (lado x lado, uint8)."""
    img = np.full((lado, lado), estilo["fondo"], dtype=np.uint8)
    cx, cy = lado // 2 + int(rng.integers(-3, 4)), lado // 2 + int(rng.integers(-3, 4))
    r = int(lado * estilo["tam"])
    # Color del trazo de la expresión: contraste=1 (muy visible) ... 0 (invisible)
    trazo = int(estilo["piel"] - contraste * (estilo["piel"] - 30))

    # Cara: elipse
    cv2.ellipse(img, (cx, cy), (r, int(r * 1.2)), 0, 0, 360, estilo["piel"], -1)
    # Ojos
    cv2.circle(img, (cx - r // 2, cy - r // 3), 3, 30, -1)
    cv2.circle(img, (cx + r // 2, cy - r // 3), 3, 30, -1)

    if clase == "feliz":      # boca curva hacia arriba
        cv2.ellipse(img, (cx, cy + r // 3), (r // 2, r // 4), 0, 0, 180, trazo, 2)
    elif clase == "enojo":    # cejas inclinadas hacia el centro + boca recta
        cv2.line(img, (cx - r // 2 - 6, cy - r // 2 - 6), (cx - r // 2 + 8, cy - r // 2 + 2), trazo, 2)
        cv2.line(img, (cx + r // 2 + 6, cy - r // 2 - 6), (cx + r // 2 - 8, cy - r // 2 + 2), trazo, 2)
        cv2.line(img, (cx - r // 3, cy + r // 2), (cx + r // 3, cy + r // 2), trazo, 2)
    else:                     # sorpresa: cejas altas + boca abierta (círculo)
        cv2.line(img, (cx - r // 2 - 6, cy - r // 2 - 10), (cx - r // 2 + 8, cy - r // 2 - 10), trazo, 2)
        cv2.line(img, (cx + r // 2 - 8, cy - r // 2 - 10), (cx + r // 2 + 6, cy - r // 2 - 10), trazo, 2)
        cv2.circle(img, (cx, cy + r // 2), r // 5, trazo, 2)

    # Ruido propio del sujeto (simula cámara/iluminación distinta)
    ruido = rng.normal(0, estilo["ruido"], img.shape)
    return np.clip(img + ruido, 0, 255).astype(np.uint8)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--salida", default="crudo")
    ap.add_argument("--sujetos", type=int, default=16)
    ap.add_argument("--por_sujeto", type=int, default=40)
    ap.add_argument("--semilla", type=int, default=42)
    ap.add_argument("--contraste", type=float, default=0.25,
                    help="visibilidad de la expresión (1=obvia, 0.2=sutil como una microexpresión)")
    ap.add_argument("--sesgo_sujeto", type=float, default=0.8,
                    help="0=todos los sujetos igual; 1=cada sujeto casi siempre hace la misma expresión")
    args = ap.parse_args()

    rng = np.random.default_rng(args.semilla)
    salida = Path(args.salida)
    filas = []

    for s in range(1, args.sujetos + 1):
        sid = f"S{s:02d}"
        (salida / sid).mkdir(parents=True, exist_ok=True)
        estilo = {
            "fondo": int(rng.integers(90, 200)),
            "piel": int(rng.integers(150, 235)),
            "tam": float(rng.uniform(0.28, 0.40)),
            "ruido": float(rng.uniform(2, 10)),
        }
        base = np.array([PROPORCION[c] for c in CLASES])
        habito = rng.dirichlet(np.ones(len(CLASES)) * 0.7)           # costumbre propia del sujeto
        p = (1 - args.sesgo_sujeto) * base + args.sesgo_sujeto * habito
        clases = rng.choice(CLASES, size=args.por_sujeto, p=p / p.sum())
        for k, clase in enumerate(clases):
            img = dibujar_cara(str(clase), estilo, rng, contraste=args.contraste)
            nombre = f"{clase}_{k:03d}.png"
            cv2.imwrite(str(salida / sid / nombre), img)
            # Metadatos tipo CASME II: cuadros de inicio / pico / fin del clip original
            ini = int(rng.integers(10, 40))
            filas.append([f"{sid}/{nombre}", sid, str(clase), ini, ini + int(rng.integers(3, 8)), ini + int(rng.integers(9, 20))])

    with open(salida.parent / "etiquetas.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["archivo", "sujeto", "clase", "cuadro_inicio", "cuadro_pico", "cuadro_fin"])
        w.writerows(filas)

    print(f"Generadas {len(filas)} imágenes de {args.sujetos} sujetos en '{salida}/'")
    print("Metadatos en", salida.parent / "etiquetas.csv")


if __name__ == "__main__":
    main()

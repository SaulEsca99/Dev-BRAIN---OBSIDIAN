#!/usr/bin/env bash
# Ejecuta todo el pipeline de ejemplo (datos SINTÉTICOS) en una carpeta de trabajo.
# Uso:  bash 00_ejecutar_todo.sh [carpeta_de_trabajo]
set -euo pipefail

AQUI="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TRABAJO="${1:-trabajo_datasets}"
mkdir -p "$TRABAJO"
cd "$TRABAJO"

echo "=== 1/6  Generar imágenes sintéticas + etiquetas.csv ==="
python "$AQUI/01_generar_dataset_sintetico.py" --salida crudo

echo; echo "=== 2/6  Construir el dataset (partición POR SUJETO, preprocesamiento) ==="
python "$AQUI/02_construir_dataset.py" --crudo crudo --csv etiquetas.csv --salida dataset

echo; echo "=== 3/6  Validar el dataset (estructura, fuga, duplicados) ==="
python "$AQUI/05_validar_dataset.py" --raiz dataset

echo; echo "=== 4/6  Cargar con ImageFolder y entrenar una CNN pequeña ==="
python "$AQUI/03_cargar_y_entrenar.py" --dataset dataset --epocas 10

echo; echo "=== 5/6  Demostración de la fuga de datos ==="
python "$AQUI/04_demo_fuga_de_datos.py" --crudo crudo --csv etiquetas.csv

echo; echo "=== 6/6  Validación Leave-One-Subject-Out ==="
python "$AQUI/06_validacion_loso.py" --crudo crudo --csv etiquetas.csv --epocas 5

echo; echo "Listo. Resultados en: $(pwd)"

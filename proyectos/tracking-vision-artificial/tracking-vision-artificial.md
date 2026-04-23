---
tags: [vision-artificial, tracking, opencv, yolo, kalman, streamlit, python, proyecto-github]
lenguajes: [python]
github: "https://github.com/SaulEsca99/Tracking-Vision-Artificial"
estado: completado
tipo: proyecto-academico
---

# Tracking — Visión Artificial 👁️

> Aplicación de **seguimiento de objetos en tiempo real** con OpenCV, YOLO y Filtro Kalman. Soporta múltiples algoritmos con interfaz web en Streamlit y modo CLI.

---

## 🎯 Descripción

Sistema completo de tracking con dos modos de uso:
1. **Interfaz Web** (Streamlit) — panel de control visual, fácil de usar
2. **CLI** — máximo rendimiento por consola

Soporta **detección automática** con YOLO y **tracking manual** seleccionando la región de interés (ROI).

---

## ✨ Características

- Múltiples algoritmos: CSRT, KCF, MOSSE, MedianFlow, MIL, Boosting
- **Detección automática con YOLO** — encuentra personas y autos automáticamente
- **Seguimiento multi-objeto** — rastrea varios objetos simultáneamente
- **Filtro de Kalman** — suavizado y predicción del movimiento
- **Métricas en tiempo real**: velocidad (px/s), trayectoria

---

## 📊 Comparativa de algoritmos

| Algoritmo | Velocidad | Precisión | Cuándo usar |
|:----------|:---------:|:---------:|:------------|
| **KCF** ⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐ | **Mejor opción general** — buen balance |
| **CSRT** | ⭐⭐ | ⭐⭐⭐⭐⭐ | Alta precisión, soporta oclusiones parciales |
| **MOSSE** | ⭐⭐⭐⭐⭐ | ⭐⭐ | Hardware limitado, velocidad extrema |
| **MedianFlow** | ⭐⭐⭐⭐ | ⭐⭐ | Movimiento predecible y pequeño |

---

## 📁 Estructura del proyecto

```text title:"Estructura del proyecto"
vision-tracking-project/
├── src/
│   ├── app.py              # Interfaz Web (Streamlit)
│   ├── main.py             # CLI
│   ├── controllers/        # Lógica de control de tracking
│   └── models/             # Algoritmos: Tracker, Kalman, YOLO
├── videos/                 # Videos de prueba
├── tests/                  # Suite de pruebas unitarias
└── requirements.txt
```

---

## 🚀 Uso

### Interfaz Web (recomendado)
```bash title:"Instalar y ejecutar (Web)"
pip install -r requirements.txt
streamlit run src/app.py
# → http://localhost:8501
```

**Flujo:**
1. Elegir fuente: "Archivo de Video" o "Webcam"
2. Seleccionar tracker (KCF recomendado)
3. Activar Auto-Detección YOLO si quieres detección automática
4. Clic en **Start Tracking**

### CLI (máximo rendimiento)
```bash title:"CLI — Comandos disponibles"
# Video con tracker KCF
uv run src/main.py --video videos/demo.mp4 --tracker KCF

# Webcam
uv run src/main.py --camera 0 --tracker KCF

# Multi-objeto (2 objetos)
uv run src/main.py --video videos/demo.mp4 --multi --num-objects 2

# Con Filtro Kalman (movimiento más suave)
uv run src/main.py --video videos/demo.mp4 --kalman

# Tests
pytest tests/
```

---

## 🔬 Conceptos aplicados

### Filtro de Kalman
Predice la posición del objeto entre frames para mantener el tracking cuando hay pérdida momentánea de señal:

```math
# Predicción (modelo de movimiento lineal)
x_pred = A * x_prev + B * u
P_pred = A * P_prev + Q

# Ganancia óptima de Kalman
K = P_pred / (P_pred + R)

# Corrección con medición z (posición real observada)
z = 320 px
x_corr = x_pred + K * (z - x_pred)
P_corr = (1 - K) * P_pred
```

### Correlación (KCF — Kernelized Correlation Filters)
Aprende un filtro de correlación en el espacio de Fourier para encontrar el objeto en el siguiente frame con alta velocidad.

### YOLO para detección inicial
Auto-detecta objetos de interés (personas, vehículos) en el primer frame para inicializar el tracker sin selección manual.

---

## 🔗 Relacionado

- [[vision-artificial]] — Sem. 5 (materia base)
- [[photo-escom-vision-artificial]] — mismo grupo de proyectos CV
- [[procesamiento-de-senales]] — Sem. 5 (filtros, Kalman)
- [[python]] — OpenCV, Streamlit, YOLO

## 📍 Repositorio
[github.com/SaulEsca99/Tracking-Vision-Artificial](https://github.com/SaulEsca99/Tracking-Vision-Artificial) · Python · OpenCV · YOLO · Streamlit

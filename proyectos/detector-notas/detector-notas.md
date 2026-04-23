---
tags: [audio, fft, notas-musicales, streamlit, procesamiento-senales, python, proyecto-github]
lenguajes: [python]
github: "https://github.com/SaulEsca99/Detector-Notas"
estado: completado
tipo: proyecto-academico
---

# Detector de Notas Musicales (FFT) 🎵

> Aplicación web con **Streamlit** que detecta la nota musical predominante en archivos de audio utilizando la **Transformada Rápida de Fourier (FFT)**.

---

## 🎯 Descripción

Sube un archivo de audio (guitarra, piano, violín...) y la app analiza las frecuencias para identificar qué nota musical estás tocando, con información de desafinación en *cents*.

---

## ✨ Funcionalidades

- **Soporte multi-formato**: `.wav`, `.mp3`, `.m4a`, `.ogg`
- **Análisis espectral**: STFT con `librosa` para encontrar frecuencias dominantes
- **Detección de notas**: Convierte frecuencia → nota musical + desafinación en cents
- **Post-procesamiento**:
  - Filtro de silencio dinámico
  - Suavizado temporal para evitar ruido de notas
  - Agrupación de eventos musicales (secuencia "Do Re Mi...")
- **Visualización**: Timeline interactivo + estadísticas de notas más frecuentes

---

## 🔬 Cómo funciona

### Del audio a la nota

```python
import librosa
import numpy as np

# 1. Cargar audio
audio, sr = librosa.load('nota.wav', sr=22050)

# 2. STFT (Short-Time Fourier Transform)
D = librosa.stft(audio)
magnitudes = np.abs(D)

# 3. Encontrar frecuencia dominante por frame
pitches, magnitudes = librosa.piptrack(y=audio, sr=sr)
freq_dominante = pitches[magnitudes.argmax(axis=0), range(magnitudes.shape[1])]

# 4. Frecuencia → Nota musical
nota = librosa.hz_to_note(freq_dominante)
```

### Desafinación en cents

$$\text{cents} = 1200 \times \log_2\left(\frac{f_{\text{real}}}{f_{\text{referencia}}}\right)$$

100 cents = 1 semitono. La nota está perfectamente afinada si |cents| < 10.

---

## 🚀 Stack

| Librería | Uso |
|---|---|
| `streamlit` | Interfaz web interactiva |
| `librosa` | STFT, análisis de pitch, carga de audio |
| `numpy` | Cálculos vectoriales de FFT |
| `pandas` | Tablas de notas y estadísticas |

```bash
pip install streamlit librosa numpy pandas
streamlit run PSFINAL.PY
# → http://localhost:8501
```

---

## ⚙️ Configuración en la app

| Parámetro | Opciones |
|---|---|
| Sample Rate | 22050 Hz / 44100 Hz |
| Resolución FFT | Tamaño de ventana |
| Filtro de Silencio | Umbral de energía mínima |
| Duración Mínima | Filtra notas demasiado cortas |

---

## 🎓 Conceptos aplicados

- **Transformada de Fourier Discreta (DFT / FFT)**: convierte señal temporal → espectro de frecuencias
- **STFT (Short-Time Fourier Transform)**: análisis en ventanas deslizantes para audio no estacionario
- **Escala musical temperada**: $f_n = 440 \times 2^{(n-69)/12}$ Hz (donde $n=69$ = La4)
- **Análisis de pitch**: detección de frecuencia fundamental con `librosa.piptrack`

---

## 🔗 Relacionado

- [[procesamiento-de-senales]] — Sem. 5 (FFT, STFT, análisis espectral)
- [[vision-artificial]] — Sem. 5 (señales, que comparte el semestre)
- [[python]] — librosa, NumPy, Streamlit

## 📍 Repositorio
[github.com/SaulEsca99/Detector-Notas](https://github.com/SaulEsca99/Detector-Notas) · Python · Streamlit · FFT

---
tags: [senales, fourier, FFT, espectrograma, convolucion, wavelets, fundamentos, matematicas, audio, vision]
area: fundamentos-matematicos
fase: 1
bloque: "B08"
nivel: fundamentos
prerequisitos: [[B01-algebra-lineal], [B02-calculo-optimizacion], [B03-probabilidad]]
siguiente: [[B09-fundamentos-ml]]
temas-cubiertos: [numeros-complejos, series-fourier, transformada-fourier, DFT, FFT, espectrograma, STFT, convolucion, wavelets, mel-filterbank, MFCC]
created: 2026-05-03
---

# B08 — Matemáticas para Señales

> Las señales (audio, imágenes, texto como secuencia) son el input natural del Deep Learning. Entender cómo representar, transformar y analizar señales desbloquea: procesamiento de audio, visión por computadora, y por qué la convolución funciona tan bien.

---

## Mapa del bloque

```text title:"Temas del B08 — Matemáticas para Señales"
76. Números complejos — repaso con intución geométrica
77. Series de Fourier — señales periódicas como suma de senos
78. Transformada de Fourier — generalización a señales no periódicas
79. DFT y FFT — versión discreta y eficiente
80. Espectrograma y STFT — tiempo-frecuencia
81. Mel Filterbank y MFCC — cómo percibe el oído
82. Convolución — operación fundamental
83. CNNs y la convolución discreta
84. Wavelets — representación multi-resolución
```

---

## 76. Números Complejos — Base Matemática

> Los números complejos son esenciales en análisis de señales porque permiten representar tanto **amplitud** como **fase** en un solo número.

> [!definition|1] Número complejo
> $$z = a + bi \in \mathbb{C}, \quad a,b \in \mathbb{R}, \quad i = \sqrt{-1}$$
> - $a = \text{Re}(z)$: parte real
> - $b = \text{Im}(z)$: parte imaginaria
> - $|z| = \sqrt{a^2 + b^2}$: módulo (amplitud)
> - $\angle z = \arctan(b/a)$: argumento (fase)

### Forma exponencial de Euler

$$e^{i\theta} = \cos\theta + i\sin\theta \quad \text{(fórmula de Euler)}$$
$$z = |z| \cdot e^{i\angle z} \quad \text{(forma polar)}$$

```text title:"Número complejo — geometría en el plano"
  Plano complejo (Im arriba, Re a la derecha):
  
  Im
  ↑
  │        • z = 3 + 4i
  4 │      ╱|
    │    ╱  |
    │  ╱   4i (parte imaginaria)
    │╱θ    |
  ──┼──────┼──── Re
    0     3
    
  |z| = √(3² + 4²) = 5
  θ   = arctan(4/3) ≈ 53.13°
  z   = 5·e^(i·53.13°)
```

```python title:"Números complejos en Python" hl:4,18
import numpy as np

# Crear y operar con números complejos
z1 = 3 + 4j          # Python usa j para la unidad imaginaria
z2 = 1 - 2j

print(f"z1 = {z1}")
print(f"Módulo |z1| = {abs(z1):.4f}")      # √(9+16) = 5
print(f"Fase ∠z1 = {np.angle(z1)*180/np.pi:.2f}°")
print(f"Conjugado z1* = {z1.conjugate()}")  # 3 - 4j

# Operaciones
print(f"z1 + z2 = {z1 + z2}")
print(f"z1 * z2 = {z1 * z2}")   # Producto → rota en el plano complejo

# Fórmula de Euler: e^(iθ) = cos(θ) + i·sin(θ)
theta = np.pi / 4   # 45 grados
euler = np.exp(1j * theta)
print(f"\ne^(iπ/4) = {euler}")
print(f"cos(45°) = {np.cos(theta):.6f}, sin(45°) = {np.sin(theta):.6f}")
print(f"Coincide: Re={euler.real:.6f}, Im={euler.imag:.6f}")

# La fórmula más hermosa de las matemáticas: e^(iπ) + 1 = 0
print(f"\ne^(iπ) + 1 = {np.exp(1j*np.pi) + 1:.2e}")   # ≈ 0
```

---

## 77. Series de Fourier

> **Idea central**: cualquier función periódica se puede expresar como suma de senos y cosenos de diferentes frecuencias.

> [!theorem|1] Serie de Fourier
> Para una función periódica $f(t)$ con período $T$:
> $$f(t) = \frac{a_0}{2} + \sum_{n=1}^{\infty} \left[a_n \cos\left(\frac{2\pi n}{T}t\right) + b_n \sin\left(\frac{2\pi n}{T}t\right)\right]$$
>
> En forma compleja (más compacta):
> $$f(t) = \sum_{n=-\infty}^{\infty} c_n e^{i2\pi n t/T}, \quad c_n = \frac{1}{T}\int_0^T f(t) e^{-i2\pi n t/T} dt$$

```text title:"Descomposición de Fourier — intuición"
  Señal cuadrada (onda cuadrada)
  ─────────────────────────────
  
  Suma de senos:
  
  Armónico 1 (frecuencia base):  ╭────╮    ╭────╮ 
                                  │    │    │    │
  ───────────────────────────────╯    ╰────╯    ╰──
  
  +Armónico 3 (3× frecuencia):  menos ondulación
  
  +Armónico 5 (5× frecuencia):  más esquinas rectas
  
  +... más armónicos ...
  
  = Onda cuadrada perfecta
  
  La serie de Fourier "descompone" cualquier señal en frecuencias puras.
```

```python title:"Series de Fourier — aproximación de onda cuadrada" hl:5,18
import numpy as np

def onda_cuadrada_fourier(t, n_armonicos=10):
    """
    Aproxima una onda cuadrada mediante serie de Fourier.
    Solo armónicos impares: f(t) = Σ (4/πn)·sin(2πnt), n=1,3,5,...
    """
    resultado = np.zeros_like(t)
    for n in range(1, 2*n_armonicos, 2):   # solo impares: 1, 3, 5, ...
        resultado += (4 / (np.pi * n)) * np.sin(2 * np.pi * n * t)
    return resultado

t = np.linspace(0, 2, 1000)   # 2 períodos

# Comparar con diferente número de armónicos
for n in [1, 5, 20, 100]:
    aprox = onda_cuadrada_fourier(t, n)
    onda_ideal = np.sign(np.sin(2 * np.pi * t))  # onda cuadrada perfecta
    error = np.mean((aprox - onda_ideal)**2)
    print(f"n_armonicos={n:3d}: MSE={error:.6f}")
```

---

## 78. Transformada de Fourier (Continua)

> [!definition|2] Transformada de Fourier
> Generaliza las series de Fourier a señales **no periódicas**:
> $$\hat{f}(\xi) = \mathcal{F}\{f\}(\xi) = \int_{-\infty}^{\infty} f(t) e^{-2\pi i \xi t} dt$$
> $\hat{f}(\xi)$ es la **componente a frecuencia** $\xi$ de la señal $f(t)$.

### Intuición

```text title:"Transformada de Fourier — dominio tiempo vs frecuencia"
  DOMINIO TIEMPO:              DOMINIO FRECUENCIA:
  
  f(t)                         |F̂(ξ)|
    │  ╭──╮                      │
    │ ╱    ╲     ╭─╮             │    █
    │╱      ╲___╱   ╲            │  █   █
    └─────────────────── t       └──────────── ξ
                                   f₁  f₂   ← componentes
  
  La señal en tiempo puede ser compleja y difícil de analizar.
  En frecuencia, vemos directamente qué "notas" componen la señal.
  
  Audio: en tiempo = formas de onda raras → en frecuencia = espectro de frecuencias
  Voz humana: energía concentrada en 100-4000 Hz
  Música: verías las notas dominantes
```

> [!theorem|2] Teorema de Parseval
> La energía total se conserva entre dominios:
> $$\int_{-\infty}^{\infty} |f(t)|^2 dt = \int_{-\infty}^{\infty} |\hat{f}(\xi)|^2 d\xi$$

---

## 79. DFT y FFT

### DFT — Transformada de Fourier Discreta

Para señales digitales (muestras) en lugar de continuas:

$$X[k] = \sum_{n=0}^{N-1} x[n] \cdot e^{-i 2\pi k n / N}, \quad k = 0, 1, \ldots, N-1$$

La DFT naïve tiene complejidad $O(N^2)$.

### FFT — Fast Fourier Transform

El algoritmo de **Cooley-Tukey** calcula la DFT en $O(N \log N)$ dividiendo recursivamente el problema.

```text title:"FFT — razón de la rapidez"
  DFT directa: N² multiplicaciones
  N=1024: 1,048,576 operaciones
  
  FFT (radix-2): N·log₂N multiplicaciones
  N=1024: 1024 × 10 = 10,240 operaciones
  
  ¡102 veces más rápido!
  Para N=1M: FFT es 50,000 veces más rápido que DFT naïve.
```

```python title:"FFT — análisis de señales de audio" hl:5,26
import numpy as np

def analizar_fft(senal, fs):
    """
    Calcula y analiza el espectro de frecuencias de una señal.
    senal: array de muestras
    fs: frecuencia de muestreo en Hz
    """
    N = len(senal)
    # FFT
    X = np.fft.fft(senal)
    magnitudes = np.abs(X[:N//2])   # solo mitad positiva (señal real)
    frecuencias = np.fft.fftfreq(N, d=1/fs)[:N//2]

    # Energía por frecuencia (espectro de potencia)
    potencia = magnitudes**2 / N

    # Frecuencia dominante
    freq_dom = frecuencias[np.argmax(magnitudes)]

    return frecuencias, magnitudes, potencia, freq_dom

# Señal sintética: suma de dos tonos (440 Hz + 880 Hz = A4 + A5)
fs = 44100          # frecuencia de muestreo (estándar audio)
duracion = 0.5      # segundos
t = np.linspace(0, duracion, int(fs * duracion))

# Senales puras
tono_440  = np.sin(2 * np.pi * 440  * t)   # La (A4)
tono_880  = np.sin(2 * np.pi * 880  * t)   # La (A5)
tono_1760 = 0.3 * np.sin(2 * np.pi * 1760 * t)  # La (A6) más suave
senal = tono_440 + tono_880 + tono_1760 + 0.05 * np.random.randn(len(t))

# Análisis FFT
freqs, mags, potencia, f_dom = analizar_fft(senal, fs)
print(f"Frecuencia dominante: {f_dom:.1f} Hz (esperado: 440 Hz)")

# Picos de frecuencia (notas en la señal)
from scipy.signal import find_peaks
picos, _ = find_peaks(mags, height=mags.max()*0.1)
print("\nComponentes detectadas:")
for pico in picos[:5]:
    print(f"  {freqs[pico]:.1f} Hz — amplitud: {mags[pico]:.1f}")
```

### FFT en convolución

Una de las aplicaciones más importantes: convolución en frecuencia = **multiplicación** puntual.

$$f * g = \mathcal{F}^{-1}\{\mathcal{F}\{f\} \cdot \mathcal{F}\{g\}\}$$

```python title:"Convolución via FFT — O(N log N) vs O(N²)"
import numpy as np
import time

# Convolución directa: O(N²)
def convolucion_directa(x, h):
    N, M = len(x), len(h)
    y = np.zeros(N + M - 1)
    for i in range(N):
        for j in range(M):
            y[i+j] += x[i] * h[j]
    return y

# Convolución via FFT: O(N log N)
def convolucion_fft(x, h):
    N = len(x) + len(h) - 1
    X = np.fft.fft(x, n=N)
    H = np.fft.fft(h, n=N)
    return np.real(np.fft.ifft(X * H))

# Comparar velocidad
np.random.seed(42)
N = 5000
x = np.random.randn(N)
h = np.random.randn(1000)   # filtro de 1000 puntos

t0 = time.time()
y_directa = convolucion_directa(x, h)
t_directa = time.time() - t0

t0 = time.time()
y_fft = convolucion_fft(x, h)
t_fft = time.time() - t0

print(f"Convolución directa: {t_directa:.3f}s")
print(f"Convolución FFT:     {t_fft:.4f}s")
print(f"Speedup: {t_directa/t_fft:.1f}×")
print(f"Error numérico: {np.max(np.abs(y_directa - y_fft[:len(y_directa)])):.2e}")
```

---

## 80. Espectrograma y STFT

### El problema de ventanas de tiempo

La FFT da el espectro **global** — no dice **cuándo** aparece cada frecuencia. Para señales no estacionarias (habla, música) necesitamos el espectrograma.

> [!definition|3] STFT (Short-Time Fourier Transform)
> $$X(\tau, \omega) = \int_{-\infty}^{\infty} x(t) \cdot w(t - \tau) \cdot e^{-i\omega t} dt$$
> Calcula la FFT en **ventanas temporales cortas** desplazadas, generando una representación 2D: **tiempo × frecuencia**.

```text title:"Espectrograma — representación 2D"
  Señal de audio (tiempo)             Espectrograma (tiempo × frecuencia)
  
  │╭╮  ╭╮    ╭───╮                    Frecuencia
  │╯╰──╯╰────╯   ╰──── t             (Hz)
                                         ▲  ████          ████
                                     8k  │  ████  ████   ████
  Ventanas cortas con overlap:        4k  │ ████ ████ ████████
  ← τ₁ →← τ₂ →← τ₃ →               2k  │████  ████ ████████
  [====][====][====][====]            0Hz └──────────────────→ t
     ↓     ↓     ↓     ↓
  FFT₁  FFT₂  FFT₃  FFT₄            Más intenso = más energía (dB)
```

```python title:"Espectrograma — generación con scipy" hl:5,22
import numpy as np
from scipy import signal

# Señal de chirp: frecuencia aumenta con el tiempo (como sirena)
fs = 8000   # 8 kHz
duracion = 3.0
t = np.linspace(0, duracion, int(fs * duracion))

# Chirp: de 200 Hz a 2000 Hz en 3 segundos
chirp = signal.chirp(t, f0=200, f1=2000, t1=duracion, method='linear')
# Agregar un tono constante de 1000 Hz
tono = 0.3 * np.sin(2 * np.pi * 1000 * t)
senal_combinada = chirp + tono

# STFT — espectrograma
nperseg = 256          # tamaño de ventana
noverlap = nperseg // 2  # overlap del 50%

freqs, tiempos, Zxx = signal.stft(
    senal_combinada, fs=fs, nperseg=nperseg, noverlap=noverlap, window='hann'
)
magnitud_db = 20 * np.log10(np.abs(Zxx) + 1e-10)   # en decibelios

print(f"Forma del espectrograma: {magnitud_db.shape}")
print(f"  Frecuencias: {len(freqs)} bins (0 a {freqs[-1]:.0f} Hz)")
print(f"  Tiempo:      {len(tiempos)} frames ({tiempos[-1]:.2f} s)")
print(f"  Resolución:  {freqs[1]-freqs[0]:.1f} Hz/bin, {tiempos[1]-tiempos[0]*1000:.1f} ms/frame")

# Verificar que vemos el chirp y el tono
print(f"\nEnergía máx en 1er segundo (espera baja freq): {magnitud_db[:40, :len(tiempos)//3].max():.1f} dB")
print(f"Energía máx en 3er segundo (espera alta freq):  {magnitud_db[-40:, 2*len(tiempos)//3:].max():.1f} dB")
```

---

## 81. Mel Filterbank y MFCC

### ¿Por qué Mel?

El oído humano no percibe las frecuencias de forma lineal — **es más sensible a frecuencias bajas** y menos sensible a las altas. La escala **Mel** modela esta percepción:

$$m = 2595 \log_{10}\left(1 + \frac{f}{700}\right)$$

```text title:"Escala Hz vs Mel — diferencia perceptual"
  Hz:   100  200  500  1000  2000  4000  8000
  Mel:  150  283  607   999  1332  1719  2146
  
  De 100 a 1000 Hz: ganamos 849 mels (alta sensibilidad)
  De 1000 a 8000 Hz: ganamos solo 1147 mels (menor sensibilidad)
  
  Los Mel Filterbanks aplican filtros que reflejan esta percepción.
  Resultado: representación del audio como el sistema auditivo humano.
```

### MFCC — Mel Frequency Cepstral Coefficients

Los **MFCCs** son la representación estándar para audio en ML (antes de los spectrogramas aprendidos por CNNs/Transformers):

$$\text{MFCC} = \text{DCT}\left(\log(\text{Mel Filterbank Energy})\right)$$

```python title:"MFCC — cálculo desde cero y con librosa" hl:5,35
import numpy as np
from scipy import signal as sig

def compute_mfcc_simple(audio, fs, n_mfcc=13, n_mels=40, n_fft=512, hop_length=160):
    """
    Calcula MFCCs paso a paso:
    1. Pre-énfasis (acentuar altas frecuencias)
    2. Framing (dividir en ventanas)
    3. Ventana de Hann
    4. FFT por frame
    5. Mel Filterbank
    6. Log de la energía
    7. DCT
    """
    # 1. Pre-énfasis: y[n] = x[n] - α·x[n-1], α=0.97
    alpha = 0.97
    audio_emphasized = np.append(audio[0], audio[1:] - alpha * audio[:-1])

    # 2. Framing
    frame_length = n_fft
    frames = []
    for i in range(0, len(audio_emphasized) - frame_length, hop_length):
        frames.append(audio_emphasized[i:i+frame_length])
    frames = np.array(frames)   # (n_frames, frame_length)

    # 3. Ventana de Hann
    window = np.hanning(frame_length)
    frames = frames * window

    # 4. FFT
    fft_frames = np.fft.rfft(frames, n=n_fft)
    power = (np.abs(fft_frames) ** 2) / n_fft   # espectro de potencia

    # 5. Mel Filterbank
    def mel(f): return 2595 * np.log10(1 + f/700)
    def imel(m): return 700 * (10**(m/2595) - 1)

    mel_min, mel_max = mel(0), mel(fs/2)
    mel_puntos = np.linspace(mel_min, mel_max, n_mels + 2)
    hz_puntos  = imel(mel_puntos)
    bins        = np.floor((n_fft+1) * hz_puntos / fs).astype(int)

    filterbank = np.zeros((n_mels, n_fft//2 + 1))
    for m in range(1, n_mels + 1):
        f_m_minus = bins[m-1]
        f_m       = bins[m]
        f_m_plus  = bins[m+1]
        for k in range(f_m_minus, f_m):
            filterbank[m-1, k] = (k - f_m_minus) / (f_m - f_m_minus)
        for k in range(f_m, f_m_plus):
            filterbank[m-1, k] = (f_m_plus - k) / (f_m_plus - f_m)

    # 6. Energía en escala log
    mel_energy = np.dot(power, filterbank.T)
    log_mel = np.log(mel_energy + 1e-10)

    # 7. DCT para desCorrelacionar
    from scipy.fftpack import dct
    mfcc = dct(log_mel, type=2, n=n_mfcc, axis=1) / (2 * n_mels)

    return mfcc

# Generar audio de prueba: voz sintética
np.random.seed(42)
fs = 16000   # 16 kHz (calidad de voz)
t = np.linspace(0, 1, fs)
# Simular vocal "a" con armónicos
f0 = 120   # frecuencia fundamental (pitch masculino)
audio = sum(np.sin(2*np.pi*k*f0*t)*(1/k) for k in range(1, 10))
audio += 0.01 * hnp.random.randn(len(t))    # ruido

mfccs = compute_mfcc_simple(audio, fs)
print(f"MFCCs shape: {mfccs.shape}")   # (n_frames, 13)
print(f"  {mfccs.shape[0]} frames temporales")
print(f"  {mfccs.shape[1]} coeficientes MFCC")
print(f"  Frame 10, coeficientes 1-5: {mfccs[10, :5].round(3)}")

# Con librosa (en producción)
try:
    import librosa
    mfcc_lr = librosa.feature.mfcc(y=audio.astype(float), sr=fs, n_mfcc=13).T
    print(f"\nlibrosa MFCCs shape: {mfcc_lr.shape} (n_frames, 13)")
except ImportError:
    print("(librosa no instalado: pip install librosa)")
```

---

## 82 & 83. Convolución — La Operación de las CNNs

> [!definition|4] Convolución (discreta 1D)
> $$(x * h)[n] = \sum_{k=-\infty}^{\infty} x[k] \cdot h[n - k]$$
> El **kernel** $h$ se desliza sobre la señal $x$, generando la respuesta filtrada.

### ¿Qué detectan los kernels?

```text title:"Kernels clásicos de imagen — qué detectan"
  SUAVIZADO (Gaussiano):        DETECCIÓN DE BORDES (Sobel):
  
  1  2  1                       -1  0  1
  2  4  2  ÷ 16                 -2  0  2
  1  2  1                       -1  0  1
  
  → Suaviza ruido                → Detecta bordes verticales
  
  NITIDEZ (Sharpening):         DETECTOR DE ESQUINAS:
  
   0 -1  0                       Combina Sobel X y Sobel Y
  -1  5 -1                       → Harris Corner Detector
   0 -1  0
  
  → Acentúa bordes               → Detecta esquinas
  
  En CNNs: los kernels SE APRENDEN por backprop,
  no son diseñados a mano.
```

```python title:"Convolución 2D — desde cero y con scipy" hl:5,24
import numpy as np
from scipy import signal as sp_signal

def convolve2d_manual(imagen, kernel):
    """Convolución 2D desde cero (sin padding, paso=1)."""
    Ih, Iw = imagen.shape
    Kh, Kw = kernel.shape
    Oh, Ow = Ih - Kh + 1, Iw - Kw + 1   # dimensiones salida

    salida = np.zeros((Oh, Ow))
    for i in range(Oh):
        for j in range(Ow):
            # Producto elemento a elemento del parche con el kernel
            salida[i, j] = (imagen[i:i+Kh, j:j+Kw] * kernel).sum()
    return salida

# Imagen sintética (gradiente diagonal)
imagen = np.array([
    [1, 2, 3, 4, 5],
    [2, 3, 4, 5, 6],
    [3, 4, 5, 6, 7],
    [4, 5, 6, 7, 8],
    [5, 6, 7, 8, 9],
], dtype=float)

# Kernel Sobel-X (detecta bordes verticales)
sobel_x = np.array([[-1, 0, 1],
                     [-2, 0, 2],
                     [-1, 0, 1]], dtype=float)

resultado_manual = convolve2d_manual(imagen, sobel_x)
resultado_scipy  = sp_signal.convolve2d(imagen, sobel_x, mode='valid')

print("Convolución manual:")
print(resultado_manual.astype(int))
print("\nConvolución scipy:")
print(resultado_scipy.astype(int))
print(f"\nIguales: {np.allclose(resultado_manual, resultado_scipy)}")

# Convolución en PyTorch (como en CNNs)
try:
    import torch
    import torch.nn.functional as F

    img_tensor    = torch.FloatTensor(imagen).unsqueeze(0).unsqueeze(0)   # (1,1,5,5)
    kernel_tensor = torch.FloatTensor(sobel_x).unsqueeze(0).unsqueeze(0) # (1,1,3,3)

    out = F.conv2d(img_tensor, kernel_tensor, padding=0)
    print(f"\nConvolución PyTorch: {out.shape}")
    print(out.squeeze().numpy().astype(int))
except ImportError:
    print("(PyTorch no instalado)")
```

### Conceptos clave en CNNs

| Concepto | Fórmula | Descripción |
|:---------|:--------|:-----------|
| **Padding** | — | Agregar ceros en los bordes para mantener tamaño |
| **Stride** $s$ | $\lfloor(I - K + 2P)/s\rfloor + 1$ | Cuánto se mueve el kernel |
| **Dilación** $d$ | — | Espaciar los puntos del kernel (campo receptivo más grande) |
| **Depthwise** | — | Convolución separada por canal (eficiente, MobileNet) |

```python title:"Convolución con padding, stride y dilatación" hl:4
import numpy as np

def conv2d_completa(imagen, kernel, padding=0, stride=1, dilation=1):
    """Convolución 2D con padding, stride y dilatación."""
    # Dilatar kernel
    if dilation > 1:
        H, W = kernel.shape
        k_dil = np.zeros(((H-1)*dilation+1, (W-1)*dilation+1))
        k_dil[::dilation, ::dilation] = kernel
        kernel = k_dil

    # Padding
    if padding > 0:
        imagen = np.pad(imagen, padding, mode='constant')

    Ih, Iw = imagen.shape
    Kh, Kw = kernel.shape
    Oh = (Ih - Kh) // stride + 1
    Ow = (Iw - Kw) // stride + 1

    salida = np.zeros((Oh, Ow))
    for i in range(Oh):
        for j in range(Ow):
            salida[i, j] = (imagen[i*stride:i*stride+Kh, j*stride:j*stride+Kw] * kernel).sum()
    return salida

img = np.random.randn(8, 8)
kernel = np.ones((3,3)) / 9   # filtro promedio

print(f"Sin padding, stride=1: {conv2d_completa(img, kernel, 0, 1).shape}")
print(f"Padding=1, stride=1:   {conv2d_completa(img, kernel, 1, 1).shape}")
print(f"Sin padding, stride=2: {conv2d_completa(img, kernel, 0, 2).shape}")
print(f"Dilatación=2:          {conv2d_completa(img, kernel, 0, 1, 2).shape}")
```

---

## 84. Wavelets — Multi-resolución

> Mientras la FFT da resolución perfecta en **frecuencia** pero ninguna en **tiempo**, las wavelets dan un balance: **buena resolución en tiempo para frecuencias altas** y **buena resolución en frecuencia para bajas**.

```text title:"Incertidumbre tiempo-frecuencia — Gabor vs Wavelet"
  Principio de Heisenberg: no puedes tener resolución perfecta en ambos.
  
  FFT: ─────────────────────────────── (alta res. frec., sin info tiempo)
       │████████████████████████████│
  
  STFT: ────────────────────────────── (resolución fija en ambos)
        │██│██│██│██│██│██│██│██│██│
  
  Wavelet: ─────────────────────────── (multi-resolución)
        Freq alta: │█│█│█│█│   (pequeñas ventanas — buena res. tiempo)
        Freq baja: │████████│  (grandes ventanas — buena res. frec.)
```

```python title:"Transformada Wavelet — PyWavelets" hl:4,18
try:
    import pywt
    import numpy as np

    # Señal con componentes de diferente frecuencia
    t = np.linspace(0, 1, 512)
    senal = (np.sin(2*np.pi*5*t) +         # 5 Hz — baja frecuencia
             np.sin(2*np.pi*50*t) * (t > 0.5))  # 50 Hz — solo segunda mitad

    # Wavelet Discreta (DWT): descomposición en niveles
    wavelet = 'db4'   # Daubechies 4 — popular en análisis de señales
    niveles = 5
    coefs = pywt.wavedec(senal, wavelet, level=niveles)

    print(f"Wavelet: {wavelet}")
    print(f"Descomposición en {niveles} niveles:")
    for i, c in enumerate(coefs):
        nombre = f"cA{niveles}" if i == 0 else f"cD{niveles-i+1}"
        print(f"  {nombre}: {len(c)} coeficientes — resuelve ~{len(senal)/(2**i):.0f} Hz")

    # Reconstrucción perfecta
    senal_reconstruida = pywt.waverec(coefs, wavelet)
    error = np.max(np.abs(senal - senal_reconstruida[:len(senal)]))
    print(f"\nError de reconstrucción: {error:.2e}")

    # Uso en ML: denoising (umbralización de coeficientes)
    umbral = 0.1
    coefs_den = [pywt.threshold(c, umbral, mode='soft') for c in coefs[1:]]
    coefs_filtrados = [coefs[0]] + coefs_den
    senal_filtrada = pywt.waverec(coefs_filtrados, wavelet)

    ruido_antes  = np.std(senal)
    ruido_despues = np.std(senal_filtrada[:len(senal)] - np.sin(2*np.pi*5*t))
    print(f"Denoising: std residual antes={ruido_antes:.4f}, después={ruido_despues:.4f}")

except ImportError:
    print("PyWavelets no instalado: pip install PyWavelets")
```

---

## 📌 Resumen — Matemáticas para Señales

| Herramienta | Dominio | Resolución | Uso en ML |
|:-----------|:--------|:-----------|:----------|
| **FFT** | Tiempo → Frecuencia | Alta en frec., 0 en tiempo | Análisis espectral global |
| **STFT** | Tiempo → Tiempo×Frec | Fija en ambos | Espectrogramas para audio |
| **Mel Filterbank** | — | Perceptual | Features de audio para habla |
| **MFCC** | Mel → Cepstrum | 13-40 dim | ASR clásico, speaker ID |
| **Convolución** | Espacial/temporal | Local | CNNs, filtros de imagen |
| **Wavelet** | Tiempo → Escalas | Multi-resolución | Análisis de series, denoising |

### El flujo completo del audio a modelo

```text title:"Pipeline: Audio → Features → Modelo"
  Audio WAV (formas de onda)
       ↓ Pre-énfasis
  Señal reforzada en altas frecuencias
       ↓ STFT (ventanas de 25ms, hop 10ms)
  Espectrograma (tiempo × frecuencia)
       ↓ Mel Filterbank (40-80 filtros)
  Mel Espectrograma (tiempo × mels)
       ↓ Log de la energía
  Log-Mel Espectrograma
       ↓ CNN / Transformer
  Modelo (Whisper, wav2vec2, etc.)
       ↓
  Transcripción / Clase / Embedding
```

---

## 🔗 Relacionado

- [[B01-algebra-lineal]] — la DFT es una multiplicación matricial con la matriz de Fourier $F \in \mathbb{C}^{N \times N}$
- [[B02-calculo-optimizacion]] — la convolución se optimiza vía gradient descent igual que cualquier operación
- [[B18-cnn]] — las CNNs aprenden kernels de convolución por backpropagation
- [[B30-speech-audio]] — Whisper, wav2vec2, Encodec — modelos de audio modernos
- [[B24-tokenizacion-nlp]] — audio → tokens es análogo a texto → tokens

---

## 📝 Problemas propuestos

**P1.** Crea una señal compuesta de 3 frecuencias: 100 Hz, 500 Hz y 1200 Hz con amplitudes 1.0, 0.5 y 0.3. Aplica FFT y verifica que los 3 picos aparecen en el espectro. ¿Qué pasa con la resolución si tienes 0.5 segundos vs 5 segundos de señal?

**P2.** Implementa un filtro paso-bajo en el dominio de la frecuencia: calcula la FFT, pon a cero todas las componentes con frecuencia > 500 Hz, y aplica la IFFT. Verifica auditiva/visualmente que eliminaste las frecuencias altas.

**P3.** Aplica diferentes kernels a una imagen (usa `skimage.data.camera()`): Gaussiano, Sobel-X, Sobel-Y, Laplaciano. Describe lo que detecta cada uno.

**P4.** Calcula los MFCCs de una señal de una vocal (graba o sintetiza) y visualiza el mapa de calor de los 13 coeficientes a lo largo del tiempo. ¿Cuáles coeficientes varían más?

**P5.** La DFT de una señal real tiene simetría hermítica: $X[N-k] = X[k]^*$. Demuéstralo numéricamente y explica por qué significa que solo necesitas guardar $N/2 + 1$ valores.

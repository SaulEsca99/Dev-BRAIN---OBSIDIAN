---
tags: [speech, audio, asr, tts, whisper, wav2vec, ctc, tacotron, alineacion-forzada, procesamiento-audio]
area: nlp
tema: "Procesamiento de Audio y Voz: ASR y TTS"
subtemas: [ASR, pipeline-asr, CTC, Whisper, wav2vec2, HuBERT, TTS, Tacotron2, vocoder, WER, CER]
related: [[transformer], [[B08-matematicas-senales]], [[modelos-preentrenados]], [[evaluacion-nlp]]]
created: 2026-05-27
---

# Procesamiento de Audio y Voz: ASR y TTS

> La voz es la interfaz más natural entre humanos y máquinas. El reconocimiento de voz (ASR) convierte audio a texto; la síntesis de voz (TTS) convierte texto a audio. Estas tecnologías están en asistentes virtuales, subtítulos automáticos, accesibilidad, dictado médico y traducción simultánea. Los Transformers han revolucionado ambos campos.

---

## 1. El Pipeline de Procesamiento de Audio

El audio bruto no puede procesarse directamente por modelos de ML. Primero debe convertirse a representaciones numéricas:

```
Audio bruto → Muestreo → Forma de onda → Espectrograma → Features → Modelo
```

**Frecuencia de muestreo**: número de muestras por segundo. La mayoría de modelos de voz usan 16 kHz (16,000 muestras/segundo). El audio de CD usa 44.1 kHz. La frecuencia de muestreo determina la máxima frecuencia representable (teorema de Nyquist: $f_{\max} = f_s/2$).

**Forma de onda** (waveform): la representación más básica — amplitud de la señal a lo largo del tiempo. Directamente usada por modelos como wav2vec 2.0.

**Espectrograma**: convierte la forma de onda de dominio temporal a dominio tiempo-frecuencia mediante la STFT (Short-Time Fourier Transform). Representa qué frecuencias están presentes en cada instante de tiempo.

**Mel Spectrogram**: espectrograma con eje de frecuencia en escala Mel (aproxima la percepción humana del tono — la escala Mel es logarítmica en frecuencia alta). Más compacto y alineado con la percepción auditiva.

**MFCC** (Mel-Frequency Cepstral Coefficients): características compactas derivadas del mel spectrogram mediante una DCT. Históricamente el feature estándar de ASR clásico. Los modelos modernos prefieren el mel spectrogram directamente.

```python
import librosa
import librosa.display
import numpy as np
import matplotlib.pyplot as plt

# Cargar audio
audio, sr = librosa.load('audio.wav', sr=16000)   # resamplear a 16kHz
print(f"Duración: {len(audio)/sr:.2f}s | Samples: {len(audio)} | SR: {sr}")

# Mel Spectrogram
mel_spec = librosa.feature.melspectrogram(
    y=audio, sr=sr,
    n_mels=80,           # 80 bandas mel (estándar en ASR)
    n_fft=400,           # ventana FFT de 25ms (400 samples a 16kHz)
    hop_length=160,      # paso de 10ms (160 samples)
    fmin=50,             # frecuencia mínima en Hz
    fmax=8000            # frecuencia máxima en Hz
)
mel_db = librosa.power_to_db(mel_spec, ref=np.max)   # en decibeles

# MFCC (históricamente relevante)
mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
mfcc_delta = librosa.feature.delta(mfcc)    # velocidad de cambio

# Visualizar
fig, axes = plt.subplots(2, 1, figsize=(12, 6))
librosa.display.specshow(mel_db, sr=sr, hop_length=160,
                          x_axis='time', y_axis='mel', ax=axes[0])
axes[0].set_title('Mel Spectrogram (dB)')

librosa.display.specshow(mfcc, sr=sr, hop_length=160,
                          x_axis='time', ax=axes[1])
axes[1].set_title('MFCC')
plt.tight_layout()
```

---

## 2. ASR — Reconocimiento Automático del Habla

El **ASR** (Automatic Speech Recognition) convierte audio a texto. El sistema debe:
1. Modelar la acústica: qué sonidos (fonemas) hay en el audio
2. Modelar el lenguaje: qué secuencias de palabras son probables
3. Alinear audio y texto: qué parte del audio corresponde a qué palabra

### CTC — Connectionist Temporal Classification

**CTC** resuelve el problema de alineación audio-texto sin necesitar alineación explícita (que es muy costosa de anotar). CTC permite que el modelo emita el mismo token varias veces (para tokens prolongados) y define un token especial `<blank>` para frames de audio que no corresponden a ningún token.

El modelo emite una secuencia de tokens (incluyendo `<blank>`) para cada frame de audio. CTC marginaliza sobre **todas las posibles alineaciones** que producen la transcripción objetivo, sumando sus probabilidades:

$$P(\mathbf{y}|\mathbf{x}) = \sum_{\pi \in \mathcal{B}^{-1}(\mathbf{y})} P(\pi|\mathbf{x})$$

donde $\mathcal{B}$ es la función que colapsa una secuencia con `<blank>` y repeticiones a la transcripción final.

---

## 3. Whisper — El Estándar Actual de ASR

**Whisper** (OpenAI, 2022) es el modelo de ASR más influyente de los últimos años. Es un Transformer encoder-decoder entrenado en 680,000 horas de audio multilingüe.

**Arquitectura**:
- **Encoder**: procesa el mel spectrogram (80 bandas, hasta 30 segundos)
- **Decoder**: genera texto token a token (autoregresivo, como GPT)

**Capacidades**:
- Transcripción en 99 idiomas
- Traducción a inglés desde cualquier idioma soportado
- Detección automática del idioma
- Timestamps a nivel de palabra

**Variantes por tamaño**: Tiny (39M params), Base (74M), Small (244M), Medium (769M), Large-v3 (1.5B).

```python
import whisper
import torch

# Cargar modelo (descarga automática)
modelo = whisper.load_model("medium")   # o "large-v3" para máxima calidad

# Transcripción básica
resultado = modelo.transcribe(
    "audio.wav",
    language='es',         # None = detección automática
    task='transcribe',     # o 'translate' para traducir a inglés
    word_timestamps=True   # timestamps por palabra
)

print("Transcripción:", resultado['text'])
print("Idioma detectado:", resultado['language'])

for segmento in resultado['segments']:
    print(f"[{segmento['start']:.2f}s → {segmento['end']:.2f}s] {segmento['text']}")

# Con HuggingFace (más flexible para customización)
from transformers import WhisperProcessor, WhisperForConditionalGeneration

processor = WhisperProcessor.from_pretrained("openai/whisper-medium")
model_hf  = WhisperForConditionalGeneration.from_pretrained("openai/whisper-medium")

# Procesar audio
import librosa
audio, _ = librosa.load('audio.wav', sr=16000)
features  = processor(audio, sampling_rate=16000, return_tensors='pt').input_features

# Generar transcripción
with torch.no_grad():
    tokens = model_hf.generate(features, language='spanish')
transcripcion = processor.batch_decode(tokens, skip_special_tokens=True)
print(transcripcion[0])
```

---

## 4. wav2vec 2.0 y HuBERT

**wav2vec 2.0** (Meta, 2020) aplica el paradigma del preentrenamiento auto-supervisado al audio. La red aprende a predecir representaciones de audio enmascaradas — análogo al MLM de BERT pero para audio.

**Arquitectura**:
1. **Encoder local** (convolucional): convierte la forma de onda cruda en representaciones de frames
2. **Transformer**: procesa las representaciones con atención
3. **Quantization**: discretiza las representaciones a "unidades de audio" (similares a fonemas)

En preentrenamiento, se enmascaran algunos frames y el modelo predice sus unidades cuantizadas. El fine-tuning sobre transcripciones etiquetadas con CTC requiere solo horas de datos etiquetados — en contraste con los miles de horas del ASR clásico.

**HuBERT** mejora wav2vec 2.0 usando clustering k-means offline para generar las "etiquetas" discretas en lugar de quantization online.

```python
from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC
import librosa
import torch

processor = Wav2Vec2Processor.from_pretrained(
    "facebook/wav2vec2-large-xlsr-53-spanish"   # multilingüe fine-tuned en español
)
modelo_w2v = Wav2Vec2ForCTC.from_pretrained(
    "facebook/wav2vec2-large-xlsr-53-spanish"
)

# Cargar y procesar audio
audio, sr = librosa.load('audio.wav', sr=16000)
inputs    = processor(audio, sampling_rate=16000, return_tensors='pt', padding=True)

with torch.no_grad():
    logits = modelo_w2v(inputs.input_values).logits

# CTC decoding: argmax por frame + colapsar
ids   = torch.argmax(logits, dim=-1)
texto = processor.batch_decode(ids)
print("Transcripción wav2vec:", texto[0])
```

---

## 5. TTS — Síntesis de Voz

La **TTS** (Text-to-Speech) convierte texto a audio. Los sistemas modernos producen audio indistinguible de la voz humana.

### Pipeline TTS

```
Texto → Normalización → Phonemización → Modelo acústico → Vocoder → Audio
```

**Normalización**: expandir números ("123" → "ciento veintitrés"), abreviaturas, fechas.

**Phonemización**: convertir texto a fonemas — la representación de los sonidos del habla. "through" → "θruː" en inglés.

**Modelo acústico**: genera la representación acústica (mel spectrogram) a partir de los fonemas. Tacotron 2 y FastSpeech 2 son los modelos estándar.

**Vocoder**: convierte el mel spectrogram en forma de onda de audio. HiFi-GAN y WaveGlow son los más usados.

### Tacotron 2

Tacotron 2 usa un encoder-decoder con mecanismo de atención. El encoder procesa la secuencia de fonemas; el decoder genera el mel spectrogram frame a frame usando atención sobre el encoder.

### FastSpeech 2 — TTS No Autoregresiva

Tacotron es autoregresivo — lento en inferencia y propenso a errores de atención (repetir o saltar palabras). **FastSpeech 2** es paralelo — genera todos los frames del mel spectrogram simultáneamente:

- **Duration predictor**: predice cuántos frames de audio corresponden a cada fonema
- **Pitch predictor**: predice la altura tonal (F0) para naturalidad
- **Energy predictor**: predice la energía del audio para énfasis

```python
from TTS.api import TTS

# TTS con Coqui (librería open source)
tts = TTS("tts_models/es/css10/vits", progress_bar=False)

# Síntesis básica
tts.tts_to_file(
    text="La inteligencia artificial está transformando el mundo.",
    file_path="salida.wav"
)

# Con clonación de voz (zero-shot TTS)
tts_clone = TTS("tts_models/multilingual/multi-dataset/xtts_v2")
tts_clone.tts_to_file(
    text="Hola, este es mi texto sintetizado.",
    speaker_wav="voz_referencia.wav",   # 3-10 segundos de audio de referencia
    language="es",
    file_path="clonada.wav"
)
```

---

## 6. Evaluación de ASR y TTS

### ASR — WER y CER

**WER** (Word Error Rate): el porcentaje de palabras que difieren entre la transcripción generada y la referencia:

$$\text{WER} = \frac{S + D + I}{N}$$

donde $S$ = sustituciones, $D$ = eliminaciones, $I$ = inserciones de palabras, $N$ = total de palabras en la referencia.

**CER** (Character Error Rate): igual pero a nivel de caracteres. Más informativo para idiomas con palabras complejas.

```python
from jiwer import wer, cer

referencia = "el gato está sobre la alfombra"
hipotesis  = "el gato está sobre la alfombr"

print(f"WER: {wer(referencia, hipotesis)*100:.2f}%")
print(f"CER: {cer(referencia, hipotesis)*100:.2f}%")

# WER de múltiples ejemplos
referencias = ["texto uno correcto", "texto dos correcto"]
hipotesis   = ["texto uno incorrecto", "texto dos correcto"]
print(f"WER corpus: {wer(referencias, hipotesis)*100:.2f}%")
```

### TTS — MOS y métricas automatizadas

**MOS** (Mean Opinion Score): evaluación humana en escala 1-5 de la naturalidad del audio. Es el estándar de oro pero costoso.

**Métricas automatizadas**:
- **PESQ/DNSMOS**: calidad perceptual del audio
- **MCD** (Mel Cepstral Distortion): distancia entre mel spectrograms real y generado
- **F0 RMSE**: error en la predicción de tono

---

## Resumen

| Tarea | Modelo | Métrica clave |
|:------|:-------|:-------------|
| ASR general | Whisper Large-v3 | WER |
| ASR con pocos datos | wav2vec 2.0 + fine-tuning | WER |
| ASR en tiempo real | Whisper Tiny/Base | WER + latencia |
| TTS alta calidad | XTTS v2 / Tacotron 2 | MOS |
| TTS rápida | FastSpeech 2 | MOS + RTF |
| Voice cloning | XTTS / YourTTS | MOS |

---

## Ejercicios

**C1.** CTC permite predecir la misma letra varias veces y marginaliza sobre todas las alineaciones válidas. ¿Por qué es necesario el token `<blank>`? ¿Qué pasaría sin él al predecir una palabra con letras repetidas como "llama"?

**C2.** Whisper es encoder-decoder; wav2vec 2.0 es solo encoder + CTC. ¿Qué ventaja tiene el decoder autoregresivo de Whisper para el ASR? ¿Qué ventaja tiene CTC?

**C3.** FastSpeech 2 es no autoregresivo — genera todos los frames del mel spectrogram a la vez. ¿Por qué Tacotron 2 (autoregresivo) puede repetir o saltar palabras, y cómo lo evita FastSpeech?

**P1.** Transcribe 10 minutos de audio en español con Whisper Medium y wav2vec 2.0 (fine-tuned en español). Compara WER y tiempo de transcripción.

**P2.** Genera audio con Coqui TTS en español. Evalúa con 5 personas usando MOS. ¿En qué tipos de frases (largas, con nombres propios, con números) la calidad es peor?

---

## Ver también

- [[B08-matematicas-senales]] — Fourier, STFT, MFCC — fundamentos de procesamiento de señales
- [[transformer]] — Whisper y wav2vec 2.0 son arquitecturas Transformer
- [[modelos-preentrenados]] — el preentrenamiento auto-supervisado de wav2vec 2.0 sigue el mismo principio que BERT
- [[evaluacion-nlp]] — métricas de texto generado que complementan WER/CER

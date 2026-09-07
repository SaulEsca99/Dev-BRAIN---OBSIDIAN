---
tags: [rnn, lstm, gru, seq2seq, recurrentes, vanishing-gradient, secuencias, series-tiempo, nlp]
area: deep-learning
tema: "Redes Recurrentes: RNN, LSTM y GRU"
subtemas: [RNN, vanishing-gradient-recurrente, LSTM, celdas-de-memoria, GRU, seq2seq, bidireccional, teacher-forcing]
related: [[redes-neuronales-densas], [[cnn]], [[transformer]], [[B08-matematicas-senales]]]
created: 2026-05-27
---

# Redes Recurrentes: RNN, LSTM y GRU

> Las redes densas y convolucionales tratan cada entrada de forma independiente. Pero el lenguaje, el audio, las series de tiempo y cualquier secuencia tienen una propiedad fundamental: el orden importa. "El perro mordió al hombre" y "El hombre mordió al perro" tienen las mismas palabras pero significados completamente distintos. Las redes recurrentes procesan secuencias manteniendo un estado interno que captura el contexto previo.

---

## 1. Redes Recurrentes (RNN)

### Intuición

Una RNN procesa una secuencia paso a paso. En cada paso $t$, toma la entrada actual $\mathbf{x}_t$ y el **estado oculto** previo $\mathbf{h}_{t-1}$, y produce un nuevo estado oculto $\mathbf{h}_t$:

$$\mathbf{h}_t = \tanh(\mathbf{W}_{hh}\mathbf{h}_{t-1} + \mathbf{W}_{xh}\mathbf{x}_t + \mathbf{b}_h)$$

El estado oculto $\mathbf{h}_t$ actúa como "memoria" — contiene información comprimida de todos los pasos anteriores. La predicción en el paso $t$ es:

$$\mathbf{y}_t = \mathbf{W}_{hy}\mathbf{h}_t + \mathbf{b}_y$$

**Parámetros compartidos**: los mismos $\mathbf{W}_{hh}$, $\mathbf{W}_{xh}$ se usan en cada paso — la red aprende una función de transición que aplica repetidamente. Esto es lo que permite procesar secuencias de longitud variable.

### Backpropagation Through Time (BPTT)

Para entrenar RNNs se usa **BPTT**: desenrollar la red en el tiempo y aplicar backpropagation. Si la secuencia tiene $T$ pasos, el grafo desenrollado tiene $T$ capas — y el gradiente debe fluir por todas ellas.

Aquí aparece el problema del **vanishing gradient**: el gradiente en el paso $t$ respecto a la entrada en el paso $t-k$ se multiplica por $\mathbf{W}_{hh}^k$. Si los eigenvalores de $\mathbf{W}_{hh}$ son menores a 1, el gradiente decae exponencialmente con $k$ — la red "olvida" el pasado lejano.

```python
import torch
import torch.nn as nn

# RNN simple
rnn = nn.RNN(input_size=10, hidden_size=64, num_layers=2,
             batch_first=True, dropout=0.1)

# input shape: (batch, seq_len, input_size)
x = torch.randn(32, 50, 10)   # batch=32, seq=50, features=10
h0 = torch.zeros(2, 32, 64)   # (num_layers, batch, hidden_size)

output, hn = rnn(x, h0)
# output: (32, 50, 64) — salida en cada paso
# hn:     (2, 32, 64)  — estado oculto final
```

---

## 2. LSTM — Long Short-Term Memory

### Intuición — El Problema de la Memoria

La RNN simple tiene una sola variable de estado $\mathbf{h}_t$ que debe comprimir todo el contexto relevante del pasado. Para secuencias largas, la información de pasos lejanos se diluye inevitablemente.

La **LSTM** introduce una **celda de memoria** $\mathbf{c}_t$ separada del estado oculto. La celda puede retener información por muchos pasos sin que el gradiente decaiga, controlada por **puertas** (gates) — mecanismos que aprenden qué recordar y qué olvidar.

### Las Cuatro Puertas

Todas las puertas reciben la misma entrada $[\mathbf{h}_{t-1}, \mathbf{x}_t]$, pero con diferentes pesos y activaciones:

**Puerta de olvido** ($\mathbf{f}_t$): decide qué información de la celda anterior desechar. Sigmoide → valores en $[0, 1]$:

$$\mathbf{f}_t = \sigma(\mathbf{W}_f[\mathbf{h}_{t-1}, \mathbf{x}_t] + \mathbf{b}_f)$$

**Puerta de entrada** ($\mathbf{i}_t$) y candidato ($\tilde{\mathbf{c}}_t$): decide qué información nueva añadir a la celda:

$$\mathbf{i}_t = \sigma(\mathbf{W}_i[\mathbf{h}_{t-1}, \mathbf{x}_t] + \mathbf{b}_i)$$
$$\tilde{\mathbf{c}}_t = \tanh(\mathbf{W}_c[\mathbf{h}_{t-1}, \mathbf{x}_t] + \mathbf{b}_c)$$

**Actualización de la celda**: combina olvidar lo viejo y añadir lo nuevo:

$$\mathbf{c}_t = \mathbf{f}_t \odot \mathbf{c}_{t-1} + \mathbf{i}_t \odot \tilde{\mathbf{c}}_t$$

**Puerta de salida** ($\mathbf{o}_t$): decide qué parte de la celda exponer como estado oculto:

$$\mathbf{o}_t = \sigma(\mathbf{W}_o[\mathbf{h}_{t-1}, \mathbf{x}_t] + \mathbf{b}_o)$$
$$\mathbf{h}_t = \mathbf{o}_t \odot \tanh(\mathbf{c}_t)$$

La clave del éxito de LSTM: la celda $\mathbf{c}_t$ se actualiza mediante sumas (no multiplicaciones de matrices), lo que crea una "autopista" de gradiente que puede fluir a través de muchos pasos sin desvanecerse.

```python
# LSTM en PyTorch
lstm = nn.LSTM(input_size=10, hidden_size=128, num_layers=2,
               batch_first=True, dropout=0.2, bidirectional=False)

x  = torch.randn(32, 100, 10)
h0 = torch.zeros(2, 32, 128)   # estado oculto inicial
c0 = torch.zeros(2, 32, 128)   # celda de memoria inicial

output, (hn, cn) = lstm(x, (h0, c0))
# output: (32, 100, 128) — salida en cada paso
# hn:     (2, 32, 128)   — estado oculto final
# cn:     (2, 32, 128)   — celda de memoria final

# Para clasificación de secuencia: usar solo el último paso
ultimo_estado = output[:, -1, :]   # (32, 128)
logits = nn.Linear(128, n_clases)(ultimo_estado)
```

---

## 3. GRU — Gated Recurrent Unit

La **GRU** simplifica la LSTM fusionando las puertas de olvido y entrada en una sola **puerta de reset**, y eliminando la celda de memoria separada:

$$\mathbf{z}_t = \sigma(\mathbf{W}_z[\mathbf{h}_{t-1}, \mathbf{x}_t])  \quad \text{(puerta de actualización)}$$
$$\mathbf{r}_t = \sigma(\mathbf{W}_r[\mathbf{h}_{t-1}, \mathbf{x}_t])  \quad \text{(puerta de reset)}$$
$$\tilde{\mathbf{h}}_t = \tanh(\mathbf{W}[\mathbf{r}_t \odot \mathbf{h}_{t-1}, \mathbf{x}_t])$$
$$\mathbf{h}_t = (1 - \mathbf{z}_t) \odot \mathbf{h}_{t-1} + \mathbf{z}_t \odot \tilde{\mathbf{h}}_t$$

**GRU vs. LSTM**:
- GRU: menos parámetros, entrena más rápido, comparable en rendimiento para muchas tareas
- LSTM: mayor capacidad, mejor en secuencias muy largas o dependencias complejas
- En la práctica: probar ambas con cross-validation

```python
gru = nn.GRU(input_size=10, hidden_size=128, num_layers=2,
             batch_first=True, dropout=0.2)
output, hn = gru(x)
```

---

## 4. Bidirectional RNN/LSTM

Una RNN estándar solo procesa la secuencia de izquierda a derecha — solo ve el pasado. En muchas tareas de NLP (clasificación de sentimiento, reconocimiento de entidades), el contexto futuro también es importante.

Una **LSTM bidireccional** (BiLSTM) procesa la secuencia en ambas direcciones y concatena los estados ocultos:

$$\overrightarrow{\mathbf{h}}_t = \text{LSTM}_{\text{forward}}(\mathbf{x}_1, \ldots, \mathbf{x}_t)$$
$$\overleftarrow{\mathbf{h}}_t = \text{LSTM}_{\text{backward}}(\mathbf{x}_T, \ldots, \mathbf{x}_t)$$
$$\mathbf{h}_t = [\overrightarrow{\mathbf{h}}_t; \overleftarrow{\mathbf{h}}_t]$$

```python
bilstm = nn.LSTM(input_size=10, hidden_size=64, num_layers=2,
                 batch_first=True, bidirectional=True)
output, _ = bilstm(x)
# output: (batch, seq, 2*64=128) — concatena forward y backward
```

---

## 5. Seq2Seq — Secuencia a Secuencia

La arquitectura **seq2seq** es el fundamento de la traducción automática, el resumen de texto, y el diálogo. Consiste en dos componentes:

**Encoder**: procesa la secuencia de entrada y comprime toda la información en un vector de contexto (el estado oculto final de la LSTM).

**Decoder**: genera la secuencia de salida paso a paso, usando el vector de contexto del encoder como estado inicial y tomando como entrada el token generado en el paso anterior.

**Teacher forcing**: durante entrenamiento, el decoder recibe como entrada el token real (del ground truth) en lugar del token que predijo. Acelera el entrenamiento pero puede crear una brecha entre train y test (scheduled sampling lo mitiga).

```python
class Encoder(nn.Module):
    def __init__(self, vocab_size, emb_dim, hid_dim):
        super().__init__()
        self.emb  = nn.Embedding(vocab_size, emb_dim)
        self.lstm = nn.LSTM(emb_dim, hid_dim, batch_first=True)

    def forward(self, src):
        embedded = self.emb(src)           # (batch, src_len, emb_dim)
        _, (hn, cn) = self.lstm(embedded)  # comprimir en vector de contexto
        return hn, cn                      # (1, batch, hid_dim)

class Decoder(nn.Module):
    def __init__(self, vocab_size, emb_dim, hid_dim):
        super().__init__()
        self.emb  = nn.Embedding(vocab_size, emb_dim)
        self.lstm = nn.LSTM(emb_dim, hid_dim, batch_first=True)
        self.fc   = nn.Linear(hid_dim, vocab_size)

    def forward(self, token, hn, cn):
        token = token.unsqueeze(1)          # (batch, 1)
        emb   = self.emb(token)             # (batch, 1, emb_dim)
        out, (hn, cn) = self.lstm(emb, (hn, cn))
        pred  = self.fc(out.squeeze(1))     # (batch, vocab_size)
        return pred, hn, cn
```

---

## Resumen

| Modelo | Memoria a largo plazo | Parámetros | Mejor para |
|:-------|:---------------------:|:----------:|:-----------|
| RNN | ❌ Vanishing gradient | Pocos | Secuencias cortas, baseline |
| LSTM | ✅ Celda de memoria | Muchos | Secuencias largas, texto |
| GRU | ✅ Puertas fusionadas | Intermedios | Alternativa eficiente a LSTM |
| BiLSTM | ✅ Contexto bidireccional | 2× LSTM | NLP donde el contexto futuro importa |
| Seq2Seq | ✅ Vector de contexto | Variable | Traducción, resumen, diálogo |

> **Nota**: en NLP moderno, los Transformers han reemplazado a las RNNs para la mayoría de tareas. Las RNNs siguen siendo relevantes para series de tiempo con recursos limitados y aplicaciones en edge computing.

---

## Ejercicios

**C1.** La RNN simple sufre vanishing gradient. ¿Por qué la LSTM mitiga este problema? ¿Qué operación matemática específica en la actualización de la celda lo permite?

**C2.** ¿Cuándo usarías una LSTM bidireccional vs. una unidireccional? Da un ejemplo donde la dirección única sea suficiente y uno donde necesites contexto bidireccional.

**C3.** El teacher forcing acelera el entrenamiento pero crea una brecha train-test. ¿Por qué? ¿Qué estrategia usarías para reducir esa brecha?

**P1.** Implementa un clasificador de sentimiento para IMDB con BiLSTM: embedding → BiLSTM → Global Max Pool → Linear. Compara con una CNN 1D sobre los mismos datos.

**P2.** Implementa un generador de texto carácter por carácter con LSTM sobre cualquier texto en español. Genera muestras con diferentes temperaturas (0.5, 1.0, 1.5) y observa el efecto.

---

## Ver también

- [[redes-neuronales-densas]] — fundamentos de backprop que se aplican como BPTT
- [[optimizacion-dl]] — gradient clipping es crítico para RNNs
- [[transformer]] — la arquitectura que reemplazó a las RNNs en NLP
- [[B08-matematicas-senales]] — series de tiempo y señales temporales

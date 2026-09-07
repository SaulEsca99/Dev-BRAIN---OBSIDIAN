---
tags: [pytorch, tensores, autograd, dataset, dataloader, training-loop, gpu, checkpoint, distributed]
area: deep-learning
tema: "PyTorch — Guía Práctica Completa"
subtemas: [tensores, autograd, nn-module, dataset-dataloader, training-loop, gpu-cuda, checkpoints, mixed-precision, distributed-training]
related: [[redes-neuronales-densas], [[optimizacion-dl]], [[regularizacion-dl]], [[cnn]]]
created: 2026-05-27
---

# PyTorch — Guía Práctica Completa

> PyTorch es el framework de Deep Learning dominante en investigación y, cada vez más, en producción. Su diseño imperativo (define-by-run) hace que los modelos se definan y ejecuten como código Python normal, facilitando el debugging. Esta nota cubre los conceptos esenciales para entrenar cualquier modelo.

---

## 1. Tensores

Los **tensores** son el tipo de dato fundamental en PyTorch — arrays multidimensionales con soporte para operaciones en GPU y diferenciación automática.

```python
import torch
import numpy as np

# Crear tensores
t1 = torch.tensor([1.0, 2.0, 3.0])           # desde lista
t2 = torch.zeros(3, 4)                         # 3×4 de ceros
t3 = torch.ones(2, 3, dtype=torch.float32)    # 2×3 de unos
t4 = torch.randn(4, 4)                         # Normal estándar
t5 = torch.arange(0, 10, step=2)              # [0, 2, 4, 6, 8]

# Desde NumPy (comparte memoria — sin copia)
arr = np.array([1.0, 2.0, 3.0])
t6  = torch.from_numpy(arr)
arr2 = t6.numpy()   # de vuelta a NumPy (sin copia)

# Formas y tipos
print(t4.shape)    # torch.Size([4, 4])
print(t4.dtype)    # torch.float32
print(t4.device)   # device(type='cpu')

# Operaciones básicas
t_sum = t1 + t2[:, 0]       # broadcasting automático
t_mm  = t4 @ t4.T           # multiplicación matricial
t_red = t4.sum(dim=0)       # suma por columna → (4,)
t_sq  = t4.pow(2)           # cuadrado elemento a elemento

# Reshape y slicing
t_flat = t4.view(-1)        # aplanar: (16,)
t_perm = t4.permute(1, 0)   # transponer: (4, 4)
t_crop = t4[:2, 1:3]        # slicing como NumPy
```

---

## 2. Autograd — Diferenciación Automática

PyTorch mantiene un **grafo computacional** de todas las operaciones sobre tensores con `requires_grad=True`. Al llamar `.backward()`, calcula los gradientes de forma exacta usando la regla de la cadena.

```python
# Tensores con gradiente
w = torch.tensor(2.0, requires_grad=True)
b = torch.tensor(1.0, requires_grad=True)
x = torch.tensor(3.0)   # input — no necesita gradiente

# Forward pass
y = w * x + b      # y = 7.0 (no es random: 2*3+1=7)
loss = (y - 5.0)**2  # pérdida: (7-5)² = 4

# Backward pass — calcula ∂loss/∂w y ∂loss/∂b
loss.backward()

print(f"∂loss/∂w = {w.grad}")   # 2*(y-5)*x = 2*2*3 = 12
print(f"∂loss/∂b = {b.grad}")   # 2*(y-5)*1 = 2*2 = 4

# No acumula gradientes entre pasos — siempre limpiar
w.grad.zero_()
b.grad.zero_()

# torch.no_grad() — bloquea el grafo (más eficiente en inferencia)
with torch.no_grad():
    pred = w * x + b   # no se construye grafo → 3× más rápido
```

---

## 3. nn.Module — Definir Modelos

Todos los modelos en PyTorch heredan de `nn.Module`. El método `forward()` define el cómputo; PyTorch construye el grafo automáticamente.

```python
import torch.nn as nn
import torch.nn.functional as F

class MiRed(nn.Module):
    def __init__(self, n_in, n_hid, n_out, dropout=0.3):
        super().__init__()   # ¡siempre llamar al padre!
        # Capas registradas como parámetros del módulo
        self.fc1 = nn.Linear(n_in, n_hid)
        self.fc2 = nn.Linear(n_hid, n_hid)
        self.fc3 = nn.Linear(n_hid, n_out)
        self.bn1 = nn.BatchNorm1d(n_hid)
        self.bn2 = nn.BatchNorm1d(n_hid)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        x = F.relu(self.bn1(self.fc1(x)))
        x = self.drop(x)
        x = F.relu(self.bn2(self.fc2(x)))
        x = self.drop(x)
        return self.fc3(x)   # logits sin activación final

modelo = MiRed(n_in=784, n_hid=256, n_out=10)
print(f"Parámetros totales: {sum(p.numel() for p in modelo.parameters()):,}")

# Inspeccionar parámetros
for nombre, param in modelo.named_parameters():
    print(f"{nombre}: {param.shape}")
```

---

## 4. Dataset y DataLoader

`Dataset` encapsula los datos y cómo acceder a ellos. `DataLoader` los sirve en mini-batches con shuffling, padding y procesamiento paralelo.

```python
from torch.utils.data import Dataset, DataLoader

class MiDataset(Dataset):
    def __init__(self, X, y, transform=None):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)
        self.transform = transform

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x, y = self.X[idx], self.y[idx]
        if self.transform:
            x = self.transform(x)
        return x, y

# DataLoaders
train_ds = MiDataset(X_train, y_train)
val_ds   = MiDataset(X_val, y_val)

train_loader = DataLoader(train_ds, batch_size=64, shuffle=True,
                           num_workers=4, pin_memory=True)   # pin_memory acelera GPU
val_loader   = DataLoader(val_ds, batch_size=128, shuffle=False, num_workers=4)
```

---

## 5. Loop de Entrenamiento Completo

```python
import torch
from torch.cuda.amp import GradScaler, autocast   # mixed precision

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
modelo    = MiRed(784, 256, 10).to(device)
optimizer = torch.optim.AdamW(modelo.parameters(), lr=1e-3, weight_decay=1e-4)
criterio  = nn.CrossEntropyLoss(label_smoothing=0.1)
scheduler = torch.optim.lr_scheduler.OneCycleLR(
    optimizer, max_lr=1e-3, steps_per_epoch=len(train_loader), epochs=30
)
scaler = GradScaler()   # para mixed precision (FP16)

def entrenar_epoch(loader):
    modelo.train()
    total_loss, correcto = 0, 0
    for X, y in loader:
        X, y = X.to(device), y.to(device)
        optimizer.zero_grad()

        with autocast():   # mixed precision: parte del cómputo en FP16
            logits = modelo(X)
            loss   = criterio(logits, y)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(modelo.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        total_loss += loss.item() * X.size(0)
        correcto   += (logits.argmax(1) == y).sum().item()
    return total_loss / len(loader.dataset), correcto / len(loader.dataset)

@torch.no_grad()
def evaluar(loader):
    modelo.eval()
    total_loss, correcto = 0, 0
    for X, y in loader:
        X, y = X.to(device), y.to(device)
        logits = modelo(X)
        total_loss += criterio(logits, y).item() * X.size(0)
        correcto   += (logits.argmax(1) == y).sum().item()
    return total_loss / len(loader.dataset), correcto / len(loader.dataset)

historial = {'train_loss': [], 'val_loss': [], 'val_acc': []}
mejor_val_loss = float('inf')

for epoch in range(30):
    tr_loss, tr_acc = entrenar_epoch(train_loader)
    va_loss, va_acc = evaluar(val_loader)

    historial['train_loss'].append(tr_loss)
    historial['val_loss'].append(va_loss)
    historial['val_acc'].append(va_acc)

    print(f"Epoch {epoch+1:2d}: "
          f"train_loss={tr_loss:.4f} | val_loss={va_loss:.4f} | val_acc={va_acc:.4f}")
```

---

## 6. Checkpoints — Guardar y Cargar Modelos

```python
import os

def guardar_checkpoint(epoch, modelo, optimizer, val_loss, path):
    torch.save({
        'epoch':            epoch,
        'model_state_dict': modelo.state_dict(),
        'optim_state_dict': optimizer.state_dict(),
        'val_loss':         val_loss,
    }, path)
    print(f"✅ Checkpoint guardado: {path}")

def cargar_checkpoint(path, modelo, optimizer=None):
    checkpoint = torch.load(path, map_location=device)
    modelo.load_state_dict(checkpoint['model_state_dict'])
    if optimizer:
        optimizer.load_state_dict(checkpoint['optim_state_dict'])
    print(f"✅ Checkpoint cargado desde epoch {checkpoint['epoch']}")
    return checkpoint['epoch'], checkpoint['val_loss']

# Guardar el mejor modelo
if va_loss < mejor_val_loss:
    mejor_val_loss = va_loss
    guardar_checkpoint(epoch, modelo, optimizer, va_loss, 'mejor_modelo.pt')

# Cargar para inferencia
modelo_cargado = MiRed(784, 256, 10).to(device)
cargar_checkpoint('mejor_modelo.pt', modelo_cargado)
modelo_cargado.eval()
```

---

## 7. GPU y Mixed Precision

```python
# Verificar GPU disponible
print(f"CUDA disponible: {torch.cuda.is_available()}")
print(f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A'}")
print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

# Mover tensores entre dispositivos
tensor_cpu = torch.randn(100, 100)
tensor_gpu = tensor_cpu.cuda()            # mover a GPU
tensor_cpu2 = tensor_gpu.cpu()           # volver a CPU
tensor_gpu2 = tensor_cpu.to('cuda:0')   # GPU explícita

# Mixed Precision — FP16 para forward/backward, FP32 para updates
# Ventaja: 2× más rápido, ~50% menos VRAM, sin pérdida de precisión
from torch.cuda.amp import GradScaler, autocast
scaler = GradScaler()

with autocast():   # dentro del forward pass
    logits = modelo(X_gpu)
    loss   = criterio(logits, y_gpu)

scaler.scale(loss).backward()   # escala la pérdida para evitar underflow en FP16
scaler.step(optimizer)
scaler.update()
```

---

## 8. Entrenamiento Distribuido

Para modelos muy grandes o datasets enormes, se entrena en múltiples GPUs o máquinas.

**DataParallel** (simple, en una sola máquina):
```python
if torch.cuda.device_count() > 1:
    modelo = nn.DataParallel(modelo)   # usa todas las GPUs disponibles
modelo = modelo.to(device)
```

**DistributedDataParallel** (DDP) — el estándar en producción:
```python
import torch.distributed as dist

# Lanzar con: torchrun --nproc_per_node=4 script.py
dist.init_process_group('nccl')
rank = dist.get_rank()
torch.cuda.set_device(rank)

modelo = MiRed(784, 256, 10).to(rank)
modelo = nn.parallel.DistributedDataParallel(modelo, device_ids=[rank])

# Sampler distribuido para que cada GPU procese datos diferentes
from torch.utils.data.distributed import DistributedSampler
sampler     = DistributedSampler(train_ds)
train_loader = DataLoader(train_ds, sampler=sampler, batch_size=64)
```

---

## Resumen — Cheatsheet PyTorch

```python
# Template mínimo de entrenamiento
device    = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
modelo    = MiRed().to(device)
optimizer = torch.optim.AdamW(modelo.parameters(), lr=1e-3)
criterio  = nn.CrossEntropyLoss()

for epoch in range(n_epochs):
    # TRAIN
    modelo.train()
    for X, y in train_loader:
        X, y = X.to(device), y.to(device)
        optimizer.zero_grad()
        loss = criterio(modelo(X), y)
        loss.backward()
        nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
        optimizer.step()

    # EVAL
    modelo.eval()
    with torch.no_grad():
        # calcular métricas de validación
        pass
```

---

## Ejercicios

**C1.** ¿Por qué es necesario llamar `optimizer.zero_grad()` antes de `loss.backward()`? ¿Qué pasa si no lo haces?

**C2.** `pin_memory=True` en el DataLoader acelera la transferencia CPU→GPU. ¿Por qué? ¿Cuándo no tiene sentido usarlo?

**C3.** Mixed Precision usa FP16 para forward/backward pero FP32 para actualizar pesos. ¿Por qué no actualizar también en FP16?

**P1.** Implementa el loop de entrenamiento completo para clasificar MNIST. Incluye: mixed precision, gradient clipping, LR scheduling, early stopping y guardado del mejor checkpoint.

**P2.** Compara el tiempo de entrenamiento por epoch con y sin mixed precision en MNIST. Si tienes GPU, compara CPU vs. GPU. Si no tienes GPU, usa Google Colab.

---

## Ver también

- [[redes-neuronales-densas]] — la arquitectura base que PyTorch implementa
- [[optimizacion-dl]] — los optimizadores (Adam, AdamW) usados en el loop
- [[regularizacion-dl]] — Dropout y BatchNorm que se configuran en nn.Module
- [[cnn]] — `nn.Conv2d`, `models.resnet50()` y transfer learning con PyTorch

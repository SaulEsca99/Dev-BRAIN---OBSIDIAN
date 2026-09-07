---
tags: [peft, lora, qlora, quantization, fine-tuning, eficiencia, inferencia]
area: llms
tema: "Fine-Tuning Eficiente y Cuantización"
subtemas: [LoRA, QLoRA, PEFT, INT8, INT4, GPTQ, bitsandbytes, inferencia-eficiente]
related: [[B31-fundamentos-llms], [B32-rlhf-alignment], [B33-rag-agentes]]
created: 2026-09-06
---

# Fine-Tuning Eficiente y Cuantización de LLMs

> Un modelo de 70B parámetros en FP32 necesita 280GB de VRAM — más de lo que cabe en cualquier GPU de consumo. Las técnicas de esta nota permiten entrenar y ejecutar LLMs en hardware accesible: LoRA permite fine-tuning con 1/1000 de los parámetros originales, y la cuantización reduce el tamaño del modelo 4-8× con pérdida mínima de calidad. Estas técnicas son las que hacen posible la IA accesible.

---

## 5.14 ¿Por qué el Fine-Tuning Completo es Prohibitivo?

Para un LLM de 7B parámetros en FP32 (4 bytes por parámetro):
- **Pesos**: $7 \times 10^9 \times 4 \text{ bytes} = 28\text{ GB}$
- **Gradientes**: otros 28 GB
- **Optimizer states** (Adam): otros 56 GB (2 momentos × 28 GB)
- **Activaciones** (para backprop): depende del batch size, ~10-50 GB
- **Total mínimo**: ~120-160 GB de VRAM

Una A100 de 80GB no alcanza. PEFT resuelve esto: en lugar de actualizar todos los parámetros, solo actualizamos una **fracción pequeña**.

---

## 5.15 LoRA — Low-Rank Adaptation

### La Idea Central

Los cambios de pesos durante el fine-tuning tienen **rango bajo**: la diferencia entre los pesos preentrenados y los fine-tuned vive en un subespacio de baja dimensionalidad.

Si el peso original es $\mathbf{W}_0 \in \mathbb{R}^{d \times k}$, en lugar de aprender $\Delta\mathbf{W}$ (misma forma, demasiados parámetros), aprendemos:

$$\Delta\mathbf{W} = \mathbf{B}\mathbf{A}$$

donde $\mathbf{A} \in \mathbb{R}^{r \times k}$ y $\mathbf{B} \in \mathbb{R}^{d \times r}$ con rango $r \ll \min(d, k)$.

La salida modificada es:

$$\mathbf{h} = \mathbf{W}_0\mathbf{x} + \Delta\mathbf{W}\mathbf{x} = \mathbf{W}_0\mathbf{x} + \mathbf{B}\mathbf{A}\mathbf{x}$$

**Ahorro de parámetros**: $d \times k$ → $r \times (d + k)$

Para $d = k = 4096$ (GPT-3 layer) y $r = 16$:
- Original: $4096 \times 4096 = 16.8M$ parámetros
- LoRA: $16 \times (4096 + 4096) = 131K$ parámetros → **128× menos**

```python
import torch
import torch.nn as nn
import math

class CapaLoRA(nn.Module):
    """
    Capa lineal con adaptadores LoRA.
    
    Durante el fine-tuning:
    - W_0 está CONGELADO (no recibe gradientes)
    - A y B son las únicas matrices que se actualizan
    
    En inferencia:
    - Se puede fusionar: W = W_0 + alpha/r * B @ A
    - Sin overhead de latencia
    """
    
    def __init__(self, d_in: int, d_out: int, r: int = 16, alpha: float = 32):
        super().__init__()
        
        # Peso base preentrenado — CONGELADO
        self.W_0 = nn.Linear(d_in, d_out, bias=False)
        self.W_0.weight.requires_grad = False
        
        # Adaptadores LoRA — ENTRENABLES
        self.A = nn.Parameter(torch.randn(r, d_in) / math.sqrt(r))   # init aleatoria
        self.B = nn.Parameter(torch.zeros(d_out, r))                  # init en cero
        
        self.r     = r
        self.alpha = alpha
        self.scale = alpha / r  # escala de la actualización
    
    def forward(self, x):
        # Salida base (congelada) + actualización LoRA
        y_base = self.W_0(x)
        y_lora = (x @ self.A.T) @ self.B.T  # x → A → B
        return y_base + self.scale * y_lora
    
    def fusionar_pesos(self):
        """
        Fusiona W_0 + alpha/r * B @ A para inferencia sin overhead.
        Solo llamar antes de inferencia, no durante entrenamiento.
        """
        with torch.no_grad():
            delta_W = self.scale * (self.B @ self.A)
            self.W_0.weight.add_(delta_W)
        # Marcar como fusionado
        self.A.requires_grad = False
        self.B.requires_grad = False
    
    def params_entrenables(self):
        return sum(p.numel() for p in [self.A, self.B])
    
    def params_totales(self):
        return sum(p.numel() for p in self.parameters())


# Comparativa de parámetros
d_in, d_out = 4096, 4096

for r in [4, 8, 16, 32, 64]:
    capa = CapaLoRA(d_in, d_out, r=r)
    params_orig = d_in * d_out
    params_lora = capa.params_entrenables()
    ratio       = params_orig / params_lora
    print(f"r={r:3d}: {params_lora:>8,} params entrenables / {params_orig:>10,} originales "
          f"(1/{ratio:.0f}×)")

print()

# Forward pass
capa = CapaLoRA(d_in, d_out, r=16)
x    = torch.randn(2, 10, d_in)  # batch=2, seq_len=10, d_model=4096
y    = capa(x)
print(f"Input:  {x.shape}")
print(f"Output: {y.shape}")
print(f"Parámetros entrenables: {capa.params_entrenables():,}")
print(f"Parámetros totales:     {capa.params_totales():,}")
print(f"Fracción entrenable:    {capa.params_entrenables()/capa.params_totales():.2%}")
```

### LoRA con HuggingFace PEFT

```python
# pip install peft transformers
from peft import LoraConfig, get_peft_model, TaskType
from transformers import AutoModelForCausalLM, AutoTokenizer

def aplicar_lora(nombre_modelo="facebook/opt-125m", r=16, alpha=32,
                 target_modules=["q_proj", "v_proj"]):
    """
    Aplica LoRA a un modelo HuggingFace.
    
    target_modules: capas donde aplicar LoRA
    Por convención: matrices Q y V de la atención (no K y la proyección de salida)
    """
    # Cargar modelo base
    modelo = AutoModelForCausalLM.from_pretrained(nombre_modelo)
    
    # Configurar LoRA
    config_lora = LoraConfig(
        r=r,
        lora_alpha=alpha,
        target_modules=target_modules,
        lora_dropout=0.1,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    
    # Aplicar adaptadores LoRA
    modelo_lora = get_peft_model(modelo, config_lora)
    
    # Estadísticas
    params_total      = sum(p.numel() for p in modelo_lora.parameters())
    params_entrenables = sum(p.numel() for p in modelo_lora.parameters()
                             if p.requires_grad)
    
    print(f"Modelo: {nombre_modelo}")
    print(f"Parámetros totales:      {params_total:>12,}")
    print(f"Parámetros entrenables:  {params_entrenables:>12,}")
    print(f"Fracción entrenable:     {params_entrenables/params_total:.4%}")
    
    return modelo_lora

# modelo_lora = aplicar_lora()  # requiere descarga del modelo
```

---

## 5.16 QLoRA — Cuantización + LoRA

**QLoRA** (Dettmers et al., 2023) combina cuantización del modelo base con adaptadores LoRA:

1. **Cuantizar** el modelo base a 4-bit (NF4 — Normal Float 4)
2. **Descongelar** solo los adaptadores LoRA en precisión completa (BF16)
3. **Entrenar** solo los adaptadores

Resultado: fine-tuning de un modelo de 65B en una sola GPU de 48GB.

```python
# QLoRA en la práctica (requiere bitsandbytes y GPU)
from transformers import AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
import torch

def configurar_qlora(nombre_modelo: str):
    """
    Configura un modelo para QLoRA:
    - Base en 4-bit (NF4)
    - Adaptadores LoRA en BF16
    """
    # Configuración de cuantización 4-bit
    config_bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",          # Normal Float 4 — mejor para pesos de redes neuronales
        bnb_4bit_compute_dtype=torch.bfloat16,  # cómputo en BF16
        bnb_4bit_use_double_quant=True,      # cuantizar los factores de escala también
    )
    
    # Cargar modelo en 4-bit
    modelo = AutoModelForCausalLM.from_pretrained(
        nombre_modelo,
        quantization_config=config_bnb,
        device_map="auto",
    )
    
    # Preparar para entrenamiento k-bit
    modelo = prepare_model_for_kbit_training(modelo)
    
    # Aplicar LoRA
    config_lora = LoraConfig(
        r=64,
        lora_alpha=16,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    
    return get_peft_model(modelo, config_lora)

print("Configuración QLoRA (sin ejecutar — requiere GPU + modelo grande):")
print("  - Modelo base: 4-bit NF4")
print("  - Adaptadores LoRA: BF16")
print("  - Overhead de memoria vs. full FP16: ~25%")
print("  - Ejemplo: LLaMA-65B (>130GB en FP16) → ~40GB con QLoRA")
```

---

## 5.17 Cuantización para Inferencia

La cuantización reduce la precisión de los pesos para reducir memoria y acelerar la inferencia.

### Tipos de cuantización

| Tipo | Bits por peso | Factor de compresión | Pérdida de calidad |
|:-----|:------------:|:--------------------:|:-----------------:|
| FP32 | 32 | 1× (referencia) | — |
| FP16 / BF16 | 16 | 2× | Mínima |
| INT8 | 8 | 4× | Pequeña |
| INT4 (GPTQ, AWQ) | 4 | 8× | Moderada |
| INT2/INT1 | 2-1 | 16-32× | Significativa |

### Cuantización Post-Training (PTQ)

No requiere re-entrenamiento — se aplica al modelo ya entrenado:

```python
import numpy as np

def cuantizar_tensor(tensor: np.ndarray, bits: int = 8) -> tuple:
    """
    Cuantización simétrica de un tensor a `bits` bits.
    
    Mapea el rango [min, max] del tensor a [-2^(bits-1), 2^(bits-1)-1]
    """
    n_niveles = 2**bits - 1
    
    # Escala: rango del tensor → rango del entero
    abs_max   = np.abs(tensor).max()
    escala    = abs_max / (n_niveles // 2)
    
    # Cuantizar: float → entero
    tensor_int = np.round(tensor / escala).astype(np.int8 if bits==8 else np.int16)
    tensor_int = np.clip(tensor_int, -(n_niveles//2), n_niveles//2)
    
    return tensor_int, escala

def descuantizar_tensor(tensor_int: np.ndarray, escala: float) -> np.ndarray:
    """Recuperar aproximación float desde tensor cuantizado."""
    return tensor_int.astype(np.float32) * escala

# Demostración del error de cuantización
np.random.seed(42)
pesos_originales = np.random.normal(0, 0.1, (100, 100)).astype(np.float32)

print(f"{'Bits':<6} {'Error MSE':>12} {'Error Max':>12} {'Ratio Mem':>12}")
print("-" * 44)
for bits in [16, 8, 4]:
    tensor_int, escala = cuantizar_tensor(pesos_originales, bits)
    pesos_recuperados  = descuantizar_tensor(tensor_int, escala)
    
    mse     = np.mean((pesos_originales - pesos_recuperados)**2)
    err_max = np.abs(pesos_originales - pesos_recuperados).max()
    ratio   = 32 / bits
    
    print(f"{bits:<6} {mse:>12.6f} {err_max:>12.6f} {ratio:>11.1f}×")

# Cuantización de un modelo completo con bitsandbytes (producción)
print("\n=== Tamaño de modelo según cuantización ===")
params = 7e9  # 7B parámetros (LLaMA-7B)
for nombre, bytes_por_param in [("FP32", 4), ("FP16", 2), ("INT8", 1), ("INT4", 0.5)]:
    gb = params * bytes_por_param / 1e9
    print(f"{nombre:<6}: {gb:.1f} GB")
```

### GPTQ — Cuantización Precisa en 4-bit

```python
# Cargar modelo GPTQ precompilado (mucho más rápido que QLoRA para inferencia pura)
# pip install auto-gptq transformers

from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

def inferencia_modelo_cuantizado(nombre_modelo="TheBloke/Llama-2-7B-GPTQ"):
    """
    Carga un modelo cuantizado en 4-bit para inferencia eficiente.
    Los modelos GPTQ están precompilados — listo para usar sin calibración.
    """
    print(f"Cargando {nombre_modelo}...")
    
    tokenizer = AutoTokenizer.from_pretrained(nombre_modelo)
    model     = AutoModelForCausalLM.from_pretrained(
        nombre_modelo,
        device_map="auto",
        torch_dtype=torch.float16,
    )
    
    # Inferencia
    prompt   = "Las redes neuronales son"
    inputs   = tokenizer(prompt, return_tensors="pt").to(model.device)
    outputs  = model.generate(**inputs, max_new_tokens=50, do_sample=True,
                               temperature=0.7, top_p=0.9)
    respuesta = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    print(f"Prompt: {prompt}")
    print(f"Respuesta: {respuesta}")
    return respuesta

print("Ejemplo de carga GPTQ (requiere GPU):")
print("  modelo = inferencia_modelo_cuantizado('TheBloke/Llama-2-7B-GPTQ')")
print("  Uso de VRAM: ~4.5GB (vs. 14GB en FP16)")
```

---

## 5.18 Guía de Decisión: ¿Qué Técnica Usar?

```
¿Tienes GPU con suficiente VRAM para el modelo base?
├── SÍ → Fine-tuning completo (máxima calidad)
└── NO → ¿Cuánta VRAM tienes?
    ├── > 24GB → LoRA en FP16 (modelo 7B-13B)
    ├── 16-24GB → QLoRA 4-bit (modelo 7B-13B)
    ├── 8-16GB → QLoRA 4-bit (modelo 7B) o modelo 3B
    └── < 8GB → Modelos pequeños cuantizados (Phi-2, Gemma-2B)

¿Solo necesitas inferencia (no fine-tuning)?
└── Usar modelo GPTQ/AWQ precompilado → máxima eficiencia
```

| Escenario | Técnica | VRAM necesaria | Calidad |
|:----------|:--------|:--------------:|:-------:|
| Máxima calidad, muchos recursos | Full Fine-tuning FP16 | 160GB+ (7B) | ⭐⭐⭐⭐⭐ |
| Balance calidad/recursos | LoRA en FP16 | 14GB (7B) | ⭐⭐⭐⭐ |
| Recursos limitados | QLoRA 4-bit | 6GB (7B) | ⭐⭐⭐⭐ |
| Solo inferencia | GPTQ/AWQ | 4-6GB (7B) | ⭐⭐⭐⭐ |
| CPU / sin GPU | llama.cpp GGUF | RAM + CPU | ⭐⭐⭐ |

---

## Resumen

| Técnica | Qué hace | Parámetros entrenables |
|:--------|:---------|:----------------------:|
| Full Fine-tuning | Actualiza todos los pesos | 100% |
| LoRA | Descompone $\Delta W = BA$ en rango bajo | 0.1-1% |
| QLoRA | LoRA + base cuantizada a 4-bit | 0.1-1% (en BF16) |
| GPTQ | Cuantización post-training a 4-bit para inferencia | 0% (solo inferencia) |
| AWQ | Cuantización adaptativa preservando pesos importantes | 0% (solo inferencia) |

---

## Ejercicios

**C1.** LoRA añade matrices $\mathbf{B}\mathbf{A}$ de rango $r$. ¿Por qué inicializar $\mathbf{B}$ en cero es importante al inicio del fine-tuning? ¿Qué pasa si se inicializa aleatoriamente?

**C2.** La cuantización a INT4 reduce el modelo 8× pero introduce error. ¿En qué tipo de capas esperarías que el error de cuantización impacte más la calidad? ¿Por qué?

**C3.** LoRA se aplica generalmente a las matrices Q y V de la atención, no a todas las capas. ¿Por qué estas matrices son más importantes para la adaptación a nuevos dominios?

**P1.** Implementa `CapaLoRA` del código de esta nota y compara el error de aproximación con $r \in \{1, 4, 16, 64\}$ aplicando una transformación lineal conocida. Grafica el error vs. el número de parámetros.

**P2.** Usa `bitsandbytes` para cargar un modelo pequeño (GPT-2) en INT8 y en FP16. Compara: (a) tiempo de carga, (b) uso de memoria, (c) calidad de generación en 5 prompts de prueba.

---

## Ver también

- [[B31-fundamentos-llms]] — arquitectura y parámetros del modelo base
- [[B32-rlhf-alignment]] — fine-tuning para alignment (usa LoRA/QLoRA)
- [[B33-rag-agentes]] — RAG como alternativa al fine-tuning para conocimiento específico

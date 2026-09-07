---
tags: [rag, agentes, function-calling, langchain, vector-database, memoria, tool-use]
area: llms
tema: "RAG y Agentes de IA"
subtemas: [rag-pipeline, embeddings-recuperacion, vector-db, agentes, function-calling, ReAct, memoria]
related: [[B31-fundamentos-llms], [B32-rlhf-alignment], [B26-embeddings]]
created: 2026-09-06
---

# RAG y Agentes de IA

> Un LLM solo tiene el conocimiento que vio durante el entrenamiento — y ese conocimiento tiene fecha de corte. RAG (Retrieval Augmented Generation) le da acceso a cualquier base de conocimiento en tiempo real. Los Agentes van un paso más allá: le dan al LLM herramientas para actuar en el mundo — buscar en internet, ejecutar código, llamar APIs, leer archivos. Esta nota explica cómo construir ambos sistemas.

---

## 5.11 RAG — Retrieval Augmented Generation

### El problema que RAG resuelve

Un LLM entrenado en 2023 no sabe qué pasó en 2024. Un LLM de propósito general no conoce los documentos internos de tu empresa. Hacer fine-tuning para cada nuevo dominio es costoso e ineficiente. RAG resuelve esto en tiempo de inferencia: **recupera los documentos relevantes y los incluye en el contexto del prompt**.

### Pipeline RAG completo

```
1. INDEXACIÓN (offline):
   Documentos → Chunking → Embeddings → Vector Database

2. RECUPERACIÓN (online, por query):
   Query → Embedding → Búsqueda por similitud → Top-k chunks

3. GENERACIÓN:
   Prompt = [Sistema] + [Chunks recuperados] + [Query] → LLM → Respuesta
```

### Paso 1 — Chunking

Los documentos se dividen en fragmentos (chunks) de tamaño manejable:

```python
from langchain.text_splitter import RecursiveCharacterTextSplitter

def chunk_documento(texto: str, chunk_size=512, chunk_overlap=64):
    """
    Divide texto en chunks con solapamiento para preservar contexto
    entre fragmentos adyacentes.
    
    chunk_size:    máximo de caracteres por chunk
    chunk_overlap: caracteres compartidos entre chunks consecutivos
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    chunks = splitter.split_text(texto)
    return chunks

# Ejemplo
texto_largo = """
Las redes neuronales son sistemas computacionales inspirados en el cerebro.
Aprenden mediante el ajuste de pesos a través del algoritmo de backpropagation.

El backpropagation calcula el gradiente de la función de pérdida respecto
a cada peso usando la regla de la cadena del cálculo diferencial.

Las CNNs son especialmente efectivas para procesar imágenes porque explotan
la localidad espacial mediante filtros convolucionales compartidos.
"""

chunks = chunk_documento(texto_largo, chunk_size=200, chunk_overlap=40)
for i, chunk in enumerate(chunks):
    print(f"--- Chunk {i+1} ({len(chunk)} chars) ---")
    print(chunk[:100] + "..." if len(chunk) > 100 else chunk)
    print()
```

### Paso 2 — Embeddings y Vector Database

```python
import numpy as np
from sentence_transformers import SentenceTransformer

# Modelo de embeddings — transforma texto a vectores densos
modelo_emb = SentenceTransformer('all-MiniLM-L6-v2')  # 384 dimensiones, rápido

# Base de conocimiento de ejemplo
documentos = [
    "Las redes convolucionales (CNN) son ideales para procesar imágenes.",
    "El backpropagation propaga el gradiente hacia atrás a través de la red.",
    "El Transformer usa mecanismo de atención para procesar secuencias.",
    "BERT es un modelo bidireccional preentrenado con Masked Language Modeling.",
    "GPT genera texto autorregresivamente prediciendo el siguiente token.",
    "El algoritmo de K-Means agrupa datos en k clusters por similitud.",
    "Las GAN consisten en un Generador y un Discriminador que compiten.",
]

# Generar embeddings para todos los documentos (indexación)
print("Generando embeddings de documentos...")
embeddings_docs = modelo_emb.encode(documentos, normalize_embeddings=True)
print(f"Forma del índice: {embeddings_docs.shape}")  # (7, 384)

def recuperar_top_k(query: str, k: int = 3):
    """
    Recupera los k documentos más similares a la query.
    Usa similitud coseno (equivalente a producto punto con vectores normalizados).
    """
    emb_query = modelo_emb.encode([query], normalize_embeddings=True)[0]
    
    # Similitud coseno = producto punto (vectores normalizados)
    similitudes = embeddings_docs @ emb_query
    
    # Ordenar por similitud descendente
    top_k_idx = np.argsort(similitudes)[::-1][:k]
    
    resultados = []
    for idx in top_k_idx:
        resultados.append({
            'documento': documentos[idx],
            'similitud': float(similitudes[idx])
        })
    return resultados

# Probar recuperación
queries_prueba = [
    "¿Cómo funciona el aprendizaje en redes neuronales?",
    "¿Qué es BERT y cómo se entrena?",
    "¿Cuál es la diferencia entre GAN y VAE?",
]

for query in queries_prueba:
    print(f"\nQuery: {query}")
    resultados = recuperar_top_k(query, k=2)
    for r in resultados:
        print(f"  [{r['similitud']:.3f}] {r['documento']}")
```

### Paso 3 — Generación con contexto recuperado

```python
def pipeline_rag(query: str, k: int = 3, modelo_generativo=None):
    """
    Pipeline RAG completo:
    1. Recuperar documentos relevantes
    2. Construir prompt con contexto
    3. Generar respuesta
    """
    # 1. Recuperar
    docs_recuperados = recuperar_top_k(query, k)
    
    # 2. Construir contexto
    contexto = "\n".join([
        f"[Documento {i+1}]: {doc['documento']}"
        for i, doc in enumerate(docs_recuperados)
    ])
    
    # 3. Prompt RAG
    prompt = f"""Usa SOLO la información de los documentos proporcionados para responder.
Si la información no está en los documentos, di "No tengo información suficiente."

DOCUMENTOS:
{contexto}

PREGUNTA: {query}

RESPUESTA:"""
    
    print(f"=== PROMPT RAG ===\n{prompt}\n")
    
    # En producción: modelo_generativo.generate(prompt)
    # Para la demo, retornamos el prompt construido
    return prompt

_ = pipeline_rag("¿Cómo funciona backpropagation?")
```

### Vector Databases en Producción

| Base de datos | Ventaja | Cuándo usar |
|:-------------|:--------|:------------|
| **FAISS** (Meta) | Ultra-rápido, en memoria | Prototipos, datasets < 10M vectores |
| **ChromaDB** | Simple, local, open-source | Desarrollo, proyectos pequeños |
| **Pinecone** | Managed, serverless, escala | Producción, escala grande |
| **Weaviate** | Grafos + vectores, multi-modal | Búsqueda semántica compleja |
| **Qdrant** | Open-source, Rust, alta perf. | Producción self-hosted |

```python
# FAISS — búsqueda vectorial eficiente
import faiss
import numpy as np

d = 384  # dimensión de los embeddings

# Crear índice
# IndexFlatIP: búsqueda exacta con producto interno (= coseno si vectores normalizados)
index = faiss.IndexFlatIP(d)

# Añadir vectores
vectors = embeddings_docs.astype(np.float32)
index.add(vectors)
print(f"Índice FAISS: {index.ntotal} vectores de dimensión {d}")

# Buscar los 3 más similares a una query
modelo_emb_local = SentenceTransformer('all-MiniLM-L6-v2')
query_emb = modelo_emb_local.encode(["¿Qué es el Transformer?"],
                                     normalize_embeddings=True).astype(np.float32)

distancias, indices = index.search(query_emb, k=3)
print("\nTop-3 documentos más similares:")
for dist, idx in zip(distancias[0], indices[0]):
    print(f"  [{dist:.3f}] {documentos[idx]}")
```

---

## 5.12 Agentes de IA

### ¿Qué es un Agente?

Un **agente** es un LLM que puede:
1. **Razonar** sobre qué pasos dar para resolver un problema
2. **Usar herramientas** (funciones, APIs, búsquedas) para obtener información o ejecutar acciones
3. **Observar** los resultados y ajustar su plan
4. **Iterar** hasta completar la tarea

La diferencia con un LLM estático: un LLM responde con lo que sabe; un agente actúa en el mundo para obtener lo que necesita.

### ReAct — Razonamiento + Acción

**ReAct** (Yao et al., 2022) es el paradigma más influyente para agentes:

```
Thought: Necesito saber la temperatura actual en Madrid.
Action: buscar_web("temperatura actual Madrid")
Observation: "Madrid: 24°C, parcialmente nublado"
Thought: Ahora sé la temperatura. Debo calcular la diferencia con ayer.
Action: calcular(24 - 19)
Observation: 5
Thought: La diferencia es 5 grados. Ya puedo responder.
Final Answer: Hoy está 5°C más caliente que ayer en Madrid.
```

```python
from typing import Callable, Any

class AgenteReAct:
    """
    Agente ReAct simplificado.
    En producción se usa LangChain, LlamaIndex o frameworks similares.
    """
    
    def __init__(self, herramientas: dict[str, Callable]):
        """
        herramientas: diccionario nombre → función
        """
        self.herramientas = herramientas
        self.historial = []
        self.max_pasos = 10
    
    def _describir_herramientas(self):
        return "\n".join([f"- {nombre}: {fn.__doc__}"
                          for nombre, fn in self.herramientas.items()])
    
    def _construir_prompt(self, tarea: str) -> str:
        return f"""Tienes acceso a las siguientes herramientas:
{self._describir_herramientas()}

Para resolver la tarea, usa el formato:
Thought: [tu razonamiento]
Action: nombre_herramienta(argumento)
Observation: [resultado automático]
... (repetir hasta resolver)
Final Answer: [respuesta final]

Tarea: {tarea}

{chr(10).join(self.historial)}"""
    
    def _parsear_accion(self, respuesta: str):
        """Extrae el nombre de la herramienta y argumento de 'Action: tool(arg)'."""
        import re
        match = re.search(r'Action:\s*(\w+)\(([^)]*)\)', respuesta)
        if match:
            return match.group(1), match.group(2).strip('"\'')
        return None, None
    
    def ejecutar(self, tarea: str, llm_fn: Callable) -> str:
        """
        llm_fn: función que toma un prompt y devuelve texto (simulada aquí).
        """
        self.historial = []
        
        for paso in range(self.max_pasos):
            prompt = self._construir_prompt(tarea)
            respuesta = llm_fn(prompt)
            
            self.historial.append(respuesta)
            
            if "Final Answer:" in respuesta:
                idx = respuesta.index("Final Answer:")
                return respuesta[idx + 13:].strip()
            
            herramienta, argumento = self._parsear_accion(respuesta)
            if herramienta and herramienta in self.herramientas:
                resultado = self.herramientas[herramienta](argumento)
                self.historial.append(f"Observation: {resultado}")
            else:
                self.historial.append("Observation: Herramienta no encontrada.")
        
        return "No se pudo resolver en el número máximo de pasos."


# ─── Herramientas de ejemplo ──────────────────────────────────────────────────
def buscar_wikipedia(query: str) -> str:
    """Busca información en Wikipedia sobre un tema."""
    # En producción: llama a la API real de Wikipedia
    db_simulada = {
        "backpropagation": "Algoritmo que calcula gradientes en redes neuronales usando la regla de la cadena.",
        "transformer": "Arquitectura de deep learning basada en mecanismos de atención, introducida en 2017.",
        "python": "Lenguaje de programación de alto nivel, interpretado y multiparadigma.",
    }
    query_lower = query.lower()
    for clave, valor in db_simulada.items():
        if clave in query_lower:
            return valor
    return "No se encontró información."

def calcular(expresion: str) -> str:
    """Evalúa una expresión matemática simple."""
    try:
        resultado = eval(expresion, {"__builtins__": {}}, {})
        return str(resultado)
    except Exception as e:
        return f"Error: {e}"

def obtener_fecha_actual(_: str = "") -> str:
    """Obtiene la fecha y hora actual."""
    from datetime import datetime
    return datetime.now().strftime("%Y-%m-%d %H:%M")

# Crear agente con herramientas
agente = AgenteReAct(herramientas={
    "buscar_wikipedia": buscar_wikipedia,
    "calcular":         calcular,
    "obtener_fecha":    obtener_fecha_actual,
})

print("Herramientas disponibles:")
for nombre, fn in agente.herramientas.items():
    print(f"  - {nombre}: {fn.__doc__}")
```

### Function Calling (OpenAI API)

La implementación más usada de agentes en producción es el **Function Calling** de OpenAI — el modelo aprende a emitir llamadas a funciones estructuradas (JSON):

```python
import json

# Definir herramientas en formato OpenAI
herramientas_openai = [
    {
        "type": "function",
        "function": {
            "name": "buscar_wikipedia",
            "description": "Busca información sobre un tema en Wikipedia",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "El término o concepto a buscar"
                    }
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "calcular",
            "description": "Evalúa una expresión matemática",
            "parameters": {
                "type": "object",
                "properties": {
                    "expresion": {
                        "type": "string",
                        "description": "Expresión matemática a calcular, ej: '2 ** 10'"
                    }
                },
                "required": ["expresion"]
            }
        }
    }
]

# Simulación de respuesta del modelo con function call
respuesta_modelo_simulada = {
    "role": "assistant",
    "content": None,
    "tool_calls": [
        {
            "id": "call_abc123",
            "type": "function",
            "function": {
                "name": "calcular",
                "arguments": json.dumps({"expresion": "2 ** 32"})
            }
        }
    ]
}

# Procesar la llamada a función
def procesar_tool_call(tool_call: dict) -> str:
    nombre    = tool_call["function"]["name"]
    argumentos = json.loads(tool_call["function"]["arguments"])
    
    mapa_funciones = {
        "buscar_wikipedia": buscar_wikipedia,
        "calcular":         lambda kwargs: calcular(kwargs.get("expresion", "")),
    }
    
    if nombre in mapa_funciones:
        if nombre == "calcular":
            return mapa_funciones[nombre](argumentos)
        else:
            return mapa_funciones[nombre](list(argumentos.values())[0])
    return "Función no encontrada"

for tool_call in respuesta_modelo_simulada["tool_calls"]:
    resultado = procesar_tool_call(tool_call)
    print(f"Herramienta: {tool_call['function']['name']}")
    print(f"Argumentos: {tool_call['function']['arguments']}")
    print(f"Resultado: {resultado}")
```

---

## 5.13 Memoria en Agentes

Los LLMs son sin estado — cada llamada comienza desde cero. Los agentes necesitan memoria para conversaciones largas:

| Tipo | Descripción | Implementación |
|:-----|:------------|:--------------|
| **Buffer** | Historial completo en el contexto | Append de mensajes — simple pero limitado por context window |
| **Ventana deslizante** | Solo los últimos N mensajes | Truncar historial antiguo |
| **Resumen** | Comprimir historial largo en resumen | LLM genera resumen periódico |
| **Vectorial** | Buscar recuerdos relevantes por similitud | Igual que RAG pero sobre historial |
| **Entidad** | Extraer y actualizar hechos sobre entidades | "El usuario se llama Pedro, trabaja en ML" |

```python
from collections import deque

class MemoriaConversacional:
    """
    Memoria con ventana deslizante + resumen automático.
    """
    
    def __init__(self, max_mensajes=20, summarize_at=15):
        self.mensajes        = deque(maxlen=max_mensajes)
        self.resumen         = ""
        self.summarize_at    = summarize_at
        self.total_mensajes  = 0
    
    def agregar(self, rol: str, contenido: str):
        self.mensajes.append({"role": rol, "content": contenido})
        self.total_mensajes += 1
        
        # Resumir cuando el historial se acerca al límite
        if len(self.mensajes) >= self.summarize_at:
            self._resumir()
    
    def _resumir(self):
        """En producción: llamar al LLM para comprimir el historial."""
        # Simulación simplificada
        n = len(self.mensajes) // 2
        mensajes_viejos = list(self.mensajes)[:n]
        self.resumen = f"[Resumen de {n} mensajes anteriores sobre la conversación]"
        
        # Eliminar mensajes ya resumidos
        nuevos = list(self.mensajes)[n:]
        self.mensajes.clear()
        self.mensajes.extend(nuevos)
    
    def contexto_completo(self) -> list:
        """Retorna la memoria completa para incluir en el prompt."""
        contexto = []
        if self.resumen:
            contexto.append({"role": "system",
                             "content": f"Resumen previo: {self.resumen}"})
        contexto.extend(list(self.mensajes))
        return contexto
    
    def __len__(self):
        return len(self.mensajes)

# Demostración
memoria = MemoriaConversacional(max_mensajes=10, summarize_at=8)
conversacion = [
    ("user",      "Hola, quiero aprender sobre redes neuronales"),
    ("assistant", "¡Perfecto! ¿Por dónde quieres empezar?"),
    ("user",      "¿Qué es backpropagation?"),
    ("assistant", "Backpropagation es el algoritmo que calcula gradientes..."),
    ("user",      "¿Y qué es el learning rate?"),
    ("assistant", "El learning rate controla el tamaño del paso en GD..."),
]

for rol, contenido in conversacion:
    memoria.agregar(rol, contenido)

contexto = memoria.contexto_completo()
print(f"Mensajes en memoria: {len(memoria)}")
print(f"Resumen activo: {bool(memoria.resumen)}")
print(f"Tokens estimados en contexto: ~{sum(len(m['content'].split())*1.3 for m in contexto):.0f}")
```

---

## Resumen

| Componente | Función | Tecnologías |
|:-----------|:--------|:------------|
| Chunking | Dividir documentos en fragmentos manejables | LangChain TextSplitter |
| Embeddings | Convertir texto a vectores de significado | sentence-transformers, OpenAI ada-002 |
| Vector DB | Almacenar y recuperar por similitud | FAISS, Chroma, Pinecone |
| Generación RAG | LLM + contexto recuperado → respuesta | GPT-4, LLaMA, Claude |
| Agente ReAct | Razonar + usar herramientas iterativamente | LangChain Agents, LlamaIndex |
| Function Calling | Llamadas a funciones estructuradas (JSON) | OpenAI API, Mistral |
| Memoria | Persistir contexto entre turnos | Buffer, resumen, vectorial |

---

## Ejercicios

**C1.** ¿Por qué los chunks del RAG se superponen (chunk_overlap)? ¿Qué información podría perderse sin solapamiento?

**C2.** En el patrón ReAct, el agente alterna entre Thought y Action. ¿Qué pasaría si el LLM genera una Action inválida (herramienta inexistente)? ¿Cómo debería manejarse?

**C3.** La memoria de tipo "resumen" comprime el historial pero puede perder detalles. ¿En qué tipo de aplicación preferiría memoria vectorial sobre memoria de resumen? ¿Y al revés?

**P1.** Construye un chatbot RAG sobre tus propias notas: (1) carga los archivos `.md` del módulo, (2) haz chunking, (3) genera embeddings con `sentence-transformers`, (4) construye el índice FAISS, (5) responde preguntas usando recuperación + prompt estructurado.

**P2.** Implementa un agente con 3 herramientas: (a) calculadora, (b) buscar en tus notas (RAG), (c) obtener fecha actual. Pruébalo con tareas que requieran combinar múltiples herramientas.

---

## Ver también

- [[B31-fundamentos-llms]] — arquitectura y escala de los LLMs
- [[B32-rlhf-alignment]] — cómo se alinean los LLMs con preferencias humanas
- [[B34-peft-quantization]] — fine-tuning eficiente y cuantización para correr LLMs localmente

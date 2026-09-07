---
tags: [gnn, grafos, gcn, graphsage, gat, message-passing, graph-neural-networks, redes-grafos]
area: deep-learning
tema: "Graph Neural Networks (GNN)"
subtemas: [grafos-en-ml, message-passing, GCN, GraphSAGE, GAT, aplicaciones-gnn, pooling-grafos]
related: [[B07-teoria-grafos], [[redes-neuronales-densas]], [[transformer]], [[modelos-no-supervisados]]]
created: 2026-05-27
---

# Graph Neural Networks (GNN)

> Las redes densas y convolucionales operan sobre datos regulares: vectores, matrices, grillas de pixeles. El mundo real está lleno de datos irregulares con estructura de grafo: redes sociales, moléculas, mapas de carreteras, grafos de conocimiento. Las GNNs extienden el deep learning a estos dominios.

---

## 1. ¿Por Qué Grafos?

Muchos problemas tienen estructura relacional que las arquitecturas estándar no pueden capturar:

- **Redes sociales**: usuarios (nodos), amistades (aristas). Predecir si dos usuarios se conectarán.
- **Moléculas**: átomos (nodos), enlaces químicos (aristas). Predecir propiedades moleculares o toxicidad.
- **Sistemas de recomendación**: usuarios y productos como nodos, interacciones como aristas.
- **Mapas**: intersecciones (nodos), calles (aristas). Estimación de tiempo de viaje.
- **Grafos de conocimiento**: entidades (nodos), relaciones (aristas). Razonamiento.

Un grafo $G = (V, E)$ donde $V$ son los nodos y $E$ las aristas. Cada nodo $v$ tiene un vector de features $\mathbf{h}_v$ y cada arista puede tener features propias.

---

## 2. El Framework de Message Passing

Todas las GNNs modernas siguen el paradigma de **Message Passing Neural Networks (MPNN)**: en cada capa, cada nodo:

1. **Agrega** mensajes de sus vecinos
2. **Actualiza** su representación combinando su estado actual con los mensajes agregados

Formalmente, para la capa $l$:

$$\mathbf{m}_v^{(l)} = \text{AGGREGATE}\left(\{\mathbf{h}_u^{(l-1)} : u \in \mathcal{N}(v)\}\right)$$

$$\mathbf{h}_v^{(l)} = \text{UPDATE}\left(\mathbf{h}_v^{(l-1)},\; \mathbf{m}_v^{(l)}\right)$$

donde $\mathcal{N}(v)$ son los vecinos del nodo $v$.

Después de $k$ capas, la representación de cada nodo incorpora información de su vecindario a distancia $k$. Con 2 capas, un nodo "ve" a sus vecinos y vecinos de vecinos.

---

## 3. Graph Convolutional Network (GCN)

La GCN es la arquitectura más simple. Define AGGREGATE como una suma normalizada y UPDATE como una transformación lineal + activación:

$$\mathbf{H}^{(l+1)} = \sigma\!\left(\tilde{\mathbf{D}}^{-1/2}\tilde{\mathbf{A}}\tilde{\mathbf{D}}^{-1/2}\mathbf{H}^{(l)}\mathbf{W}^{(l)}\right)$$

donde:
- $\tilde{\mathbf{A}} = \mathbf{A} + \mathbf{I}$: matriz de adyacencia con auto-conexiones
- $\tilde{\mathbf{D}}$: matriz de grado de $\tilde{\mathbf{A}}$
- $\mathbf{W}^{(l)}$: parámetros aprendibles de la capa

La normalización por $\tilde{\mathbf{D}}^{-1/2}\cdot\tilde{\mathbf{D}}^{-1/2}$ evita que nodos con muchos vecinos tengan representaciones mucho mayores que nodos con pocos.

```python
import torch
import torch.nn as nn
from torch_geometric.nn import GCNConv, GATConv, SAGEConv
from torch_geometric.data import Data

# Datos del grafo: nodos con features y aristas
nodos    = torch.randn(100, 16)    # 100 nodos, 16 features cada uno
aristas  = torch.randint(0, 100, (2, 300))  # 300 aristas (formato COO)
etiquetas = torch.randint(0, 3, (100,))     # 3 clases

grafo = Data(x=nodos, edge_index=aristas, y=etiquetas)

# GCN de 2 capas para clasificación de nodos
class GCN(nn.Module):
    def __init__(self, in_dim, hid_dim, n_clases):
        super().__init__()
        self.conv1 = GCNConv(in_dim, hid_dim)
        self.conv2 = GCNConv(hid_dim, n_clases)

    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        x = torch.relu(self.conv1(x, edge_index))
        x = torch.dropout(x, p=0.3, train=self.training)
        x = self.conv2(x, edge_index)
        return x   # logits por nodo

modelo = GCN(in_dim=16, hid_dim=64, n_clases=3)
```

---

## 4. GraphSAGE — Inductive Learning

GCN es **transductiva**: necesita ver todo el grafo durante el entrenamiento. No puede generalizar a nodos nuevos que se añaden después (el caso real de redes sociales).

**GraphSAGE** (Graph SAmple and aggreGatE) es **inductivo**: aprende una función de agregación que puede aplicarse a cualquier nodo con cualquier estructura de vecindario.

En lugar de usar todos los vecinos (costoso para nodos con miles de conexiones), muestrea un número fijo $K$ de vecinos en cada capa:

$$\mathbf{h}_{\mathcal{N}(v)}^{(l)} = \text{AGGREGATE}\left(\{\mathbf{h}_u^{(l-1)} : u \in \text{SAMPLE}(\mathcal{N}(v), K)\}\right)$$

$$\mathbf{h}_v^{(l)} = \sigma\!\left(\mathbf{W}^{(l)}\cdot\text{CONCAT}(\mathbf{h}_v^{(l-1)}, \mathbf{h}_{\mathcal{N}(v)}^{(l)})\right)$$

```python
class GraphSAGE(nn.Module):
    def __init__(self, in_dim, hid_dim, n_clases):
        super().__init__()
        self.conv1 = SAGEConv(in_dim, hid_dim, aggr='mean')
        self.conv2 = SAGEConv(hid_dim, n_clases, aggr='mean')

    def forward(self, data):
        x = torch.relu(self.conv1(data.x, data.edge_index))
        return self.conv2(x, data.edge_index)
```

---

## 5. Graph Attention Network (GAT)

GCN y GraphSAGE tratan a todos los vecinos por igual (o con pesos fijos por grado). **GAT** aprende a **ponderar** cuánto contribuye cada vecino usando un mecanismo de atención:

$$\alpha_{vu} = \text{softmax}_u\!\left(\text{LeakyReLU}(\mathbf{a}^T[\mathbf{W}\mathbf{h}_v \| \mathbf{W}\mathbf{h}_u])\right)$$

$$\mathbf{h}_v^{(l)} = \sigma\!\left(\sum_{u \in \mathcal{N}(v)} \alpha_{vu} \mathbf{W}\mathbf{h}_u\right)$$

Multi-head attention: usar $K$ cabezas de atención independientes y concatenar o promediar sus salidas. Análogo al multi-head attention de los Transformers.

```python
class GAT(nn.Module):
    def __init__(self, in_dim, hid_dim, n_clases, heads=4):
        super().__init__()
        self.conv1 = GATConv(in_dim, hid_dim, heads=heads, dropout=0.3)
        self.conv2 = GATConv(hid_dim * heads, n_clases, heads=1)

    def forward(self, data):
        x = torch.elu(self.conv1(data.x, data.edge_index))
        return self.conv2(x, data.edge_index)
```

---

## 6. Tipos de Tareas en GNNs

**Clasificación de nodos**: predecir la categoría de cada nodo (ej. detectar bots en una red social). Las GNNs producen un embedding por nodo que alimenta un clasificador.

**Predicción de aristas / link prediction**: predecir si existirá una arista entre dos nodos (ej. recomendación, predicción de interacciones proteína-proteína). Se calcula el score entre los embeddings de los dos nodos.

**Clasificación de grafos**: predecir una etiqueta para el grafo completo (ej. clasificar moléculas como tóxicas o no). Requiere **graph pooling** — agregar todos los embeddings de nodos en un solo vector.

```python
from torch_geometric.nn import global_mean_pool, global_max_pool

class GNN_Clasificacion_Grafo(nn.Module):
    def __init__(self, in_dim, hid_dim, n_clases):
        super().__init__()
        self.conv1 = GCNConv(in_dim, hid_dim)
        self.conv2 = GCNConv(hid_dim, hid_dim)
        self.clf   = nn.Linear(hid_dim, n_clases)

    def forward(self, data):
        x = torch.relu(self.conv1(data.x, data.edge_index))
        x = torch.relu(self.conv2(x, data.edge_index))
        # Graph pooling: agrega nodos → vector del grafo
        x = global_mean_pool(x, data.batch)   # data.batch: índice de grafo por nodo
        return self.clf(x)
```

---

## Resumen

| Modelo | Tipo | Ventaja clave |
|:-------|:-----|:--------------|
| GCN | Transductivo | Simple, efectivo, bien entendido teóricamente |
| GraphSAGE | Inductivo | Escala a grafos dinámicos y nodos nuevos |
| GAT | Inductivo | Atención diferenciada por vecino |

---

## Ejercicios

**C1.** GCN es transductivo — ¿qué significa esto y por qué es una limitación para aplicaciones reales como redes sociales?

**C2.** El mecanismo de atención en GAT aprende qué vecinos son más relevantes. ¿En qué aplicaciones es más importante esta ponderación vs. GCN que pondera igual a todos?

**C3.** Con $k$ capas GNN, un nodo "ve" su vecindario hasta distancia $k$. ¿Qué problema surge al usar demasiadas capas?

**P1.** Usando PyTorch Geometric y el dataset `Cora` (grafo de citas académicas): implementa GCN, GraphSAGE y GAT para clasificación de nodos. Compara accuracy de test.

**P2.** Usando el dataset `MUTAG` (moléculas): implementa clasificación de grafos con GCN + global_mean_pool. ¿Qué subgrafos activan más las últimas capas?

---

## Ver también

- [[B07-teoria-grafos]] — grafos, adyacencia, BFS/DFS — fundamentos matemáticos
- [[transformer]] — el mecanismo de atención de GAT es análogo al self-attention
- [[modelos-no-supervisados]] — embeddings de nodos como representaciones no supervisadas

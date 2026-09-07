---
tags: [teoria-grafos, grafos, BFS, DFS, Dijkstra, Bellman-Ford, MST, PageRank, GNN, fundamentos, matematicas]
area: fundamentos-matematicos
fase: 1
bloque: "B07"
nivel: fundamentos
prerequisitos: [[B01-algebra-lineal], [B05-estadistica]]
siguiente: [[B08-matematicas-senales]]
temas-cubiertos: [que-es-un-grafo, tipos-grafos, representaciones, BFS, DFS, Dijkstra, Bellman-Ford, MST, deteccion-ciclos, componentes, PageRank, grafo-conocimiento, GNN]
created: 2026-05-03
---

# B07 — Teoría de Grafos para ML

> Los grafos son una de las estructuras matemáticas más ricas y universales. Las redes sociales, las moléculas, los sistemas de recomendación, los mapas, el grafo de conocimiento de Google — todos son grafos. Las **Graph Neural Networks (GNNs)** son el estado del arte para aprender sobre datos estructurados en grafos.

---

## Mapa del bloque

```text title:"Temas del B07 — Teoría de Grafos"
62. ¿Qué es un grafo? Nodos, aristas, tipos
63. Grafos dirigidos y no dirigidos
64. Representaciones: matriz de adyacencia, lista de adyacencia
65. Propiedades: grado, caminos, conectividad, componentes
66. Árboles y grafos acíclicos (DAGs)
67. BFS — Búsqueda en Amplitud
68. DFS — Búsqueda en Profundidad
69. Dijkstra — Caminos más cortos (pesos positivos)
70. Bellman-Ford — Caminos más cortos (con pesos negativos)
71. MST — Árbol de Expansión Mínima (Kruskal, Prim)
72. Detección de ciclos
73. PageRank — rango con paseo aleatorio
74. Grafos de conocimiento (Knowledge Graphs)
75. Graph Neural Networks — intuición
```

---

## 62. ¿Qué es un Grafo?

> [!definition|1] Grafo
> Un **grafo** $G = (V, E)$ es un par de conjuntos:
> - $V$ = vértices (nodos) — las entidades
> - $E \subseteq V \times V$ = aristas (edges) — las relaciones entre entidades
> - Tamaño: $|V| = n$ nodos, $|E| = m$ aristas

### Ejemplos reales

```text title:"Grafos en el mundo real"
  SISTEMA DE RECOMENDACIÓN:
    Nodos: usuarios + películas
    Aristas: "usuario U vio película P" (ponderada con rating)
    → Netflix, Spotify usan este grafo para recomendar
  
  RED SOCIAL:
    Nodos: personas
    Aristas dirigidas: "A sigue a B" (Twitter)
    Aristas no dirigidas: "A y B son amigos" (Facebook)
  
  MOLÉCULA QUÍMICA:
    Nodos: átomos
    Aristas: enlaces covalentes
    → GNNs predicen propiedades de fármacos (DrugDiscovery)
  
  MAPA / RUTEO:
    Nodos: intersecciones
    Aristas ponderadas: carreteras con distancia/tiempo
    → Dijkstra en Google Maps
  
  GRAFO DE CONOCIMIENTO:
    Nodos: entidades (personas, lugares, conceptos)
    Aristas etiquetadas: (Einstein, nacido-en, Ulm)
    → Wikidata, Google Knowledge Graph
```

---

## 63. Tipos de Grafos

| Tipo | Descripción | Ejemplo |
|:-----|:-----------|:--------|
| **No dirigido** | Aristas sin dirección, $\{u,v\} = \{v,u\}$ | Amistad en Facebook |
| **Dirigido (dígrafo)** | Aristas con dirección, $(u,v) \neq (v,u)$ | Follow en Twitter |
| **Ponderado** | Cada arista tiene un peso $w(u,v)$ | Distancias en mapa |
| **Bipartito** | Nodos en dos grupos, aristas solo entre grupos | Usuarios ↔ Películas |
| **Multigrafo** | Múltiples aristas entre el mismo par | Vuelos aerolíneas |
| **Completo** $K_n$ | Todas las aristas posibles existen | $\binom{n}{2}$ aristas |
| **DAG** | Dirigido y sin ciclos | Dependencias de tareas, Redes Bayesianas |

---

## 64. Representaciones de Grafos

### Opción 1: Matriz de Adyacencia

$$A \in \{0,1\}^{n \times n}, \quad A_{ij} = \begin{cases} 1 & \text{si existe arista } (i,j) \\ 0 & \text{si no} \end{cases}$$

Para grafos ponderados: $A_{ij} = w(i,j)$.

```text title:"Ejemplo: grafo de 4 nodos"
  Grafo:           Matriz A:
  
  0 ─── 1          A = [[0, 1, 1, 0],
  │   ╱            │    [1, 0, 1, 0],
  │  ╱             │    [1, 1, 0, 1],
  2 ─── 3          │    [0, 0, 1, 0]]
  
  Fila i = vecinos de i
  Simétrica si es no dirigido
  Diagonal = 0 si no hay self-loops
```

### Opción 2: Lista de Adyacencia

Para grafos dispersos ($m \ll n^2$), mucho más eficiente:

```python title:"Representaciones de grafos en Python" hl:5,18,32
import numpy as np
from collections import defaultdict

# ── Función para construir ambas representaciones ──────
def crear_grafo(n_nodos, aristas_lista, ponderado=False):
    """
    aristas_lista: lista de (u, v) o (u, v, w)
    Devuelve matriz de adyacencia y lista de adyacencia.
    """
    # Matriz de adyacencia
    A = np.zeros((n_nodos, n_nodos))
    # Lista de adyacencia
    lista_adj = defaultdict(list)

    for arista in aristas_lista:
        if ponderado:
            u, v, w = arista
        else:
            u, v, w = arista[0], arista[1], 1

        A[u][v] = w
        A[v][u] = w   # no dirigido
        lista_adj[u].append((v, w))
        lista_adj[v].append((u, w))   # no dirigido

    return A, dict(lista_adj)

# Crear grafo ejemplo
n = 5
aristas = [(0,1,4), (0,2,1), (1,2,2), (1,3,5), (2,4,3), (3,4,1)]
A, adj = crear_grafo(n, aristas, ponderado=True)

print("Matriz de adyacencia:")
print(A.astype(int))
print("\nLista de adyacencia:")
for nodo, vecinos in adj.items():
    print(f"  {nodo} → {vecinos}")

# Complejidad de espacio:
# Matriz: O(n²) — mala para grafos grandes y dispersos
# Lista:  O(n + m) — eficiente para grafos reales (sparse)
```

---

## 65. Propiedades Fundamentales

### Grado

- **Grado de un nodo** $d(v)$: número de aristas que conectan a $v$
- En grafos dirigidos: grado de entrada ($d_{in}$) y salida ($d_{out}$)
- **Relación**: $\sum_{v \in V} d(v) = 2|E|$ (handshaking lemma)

```python title:"Propiedades de un grafo" hl:4
import numpy as np

def propiedades_grafo(A):
    """Calcula propiedades clave del grafo dada su matriz de adyacencia."""
    n = A.shape[0]
    A_bin = (A > 0).astype(int)   # versión binaria

    grados = A_bin.sum(axis=1)
    print(f"Número de nodos: {n}")
    print(f"Número de aristas: {A_bin.sum() // 2}")
    print(f"Grado de cada nodo: {grados}")
    print(f"Grado máximo: {grados.max()}")
    print(f"Grado mínimo: {grados.min()}")
    print(f"Grado promedio: {grados.mean():.2f}")

    # Densidad: cuántas aristas existen vs el máximo posible
    densidad = A_bin.sum() / (n * (n - 1))
    print(f"Densidad: {densidad:.4f} (1.0 = grafo completo)")

    # Matriz de grado D (diagonal)
    D = np.diag(grados)
    # Laplaciano del grafo: L = D - A (crucial para GNNs)
    L = D - A_bin
    print(f"\nMatriz Laplaciana L:\n{L}")
    print(f"Eigenvalores de L: {np.linalg.eigvalsh(L).round(3)}")
    # El menor eigenvalor de L es 0. Si hay k eigenvalores = 0 → k componentes

propiedades_grafo(A.astype(int))
```

> [!tip] Laplaciano del grafo en ML
> El **Laplaciano** $L = D - A$ es fundamental en:
> - **Spectral Clustering**: usa los eigenvectores de $L$ para clustering
> - **GNNs**: las convoluciones en grafos son operaciones con $L$ o $A$
> - **Optimización en grafos**: laplacian smoothing, semi-supervised learning

---

## 66. Árboles y DAGs

> [!definition|2] Árbol
> Un grafo no dirigido **conexo** y **acíclico**. Propiedades:
> - $|E| = |V| - 1$ (exactamente)
> - Existe exactamente UN camino entre cualquier par de nodos
> - Eliminar una arista → desconecta el grafo

> [!definition|3] DAG (Directed Acyclic Graph)
> Grafo **dirigido** sin **ciclos**. Propiedades:
> - Existe al menos un "ordenamiento topológico"
> - Fundamental para: dependencias de tareas, Redes Bayesianas, cómputo diferenciable

```text title:"Árbol vs DAG — estructuras"
  ÁRBOL:              DAG — dependencias de compilación:
  
      A               numpy ──→ pandas ──→ sklearn
     / \                          ↓
    B   C             matplotlib ──→ seaborn
   / \   \
  D   E   F          (numpy debe compilarse ANTES que pandas)
  
  Un árbol ES un DAG, pero un DAG no es necesariamente un árbol.
```

```python title:"Ordenamiento Topológico — Kahn's Algorithm"
from collections import deque, defaultdict

def topological_sort(n_nodos, dependencias):
    """
    Ordenamiento topológico de un DAG.
    dependencias: lista de (A, B) = "A debe ocurrir antes que B"
    Retorna orden de ejecución o [] si hay ciclo.
    """
    in_degree = [0] * n_nodos
    adj = defaultdict(list)

    for u, v in dependencias:
        adj[u].append(v)
        in_degree[v] += 1

    # Iniciar con nodos sin dependencias (in_degree = 0)
    queue = deque([i for i in range(n_nodos) if in_degree[i] == 0])
    orden = []

    while queue:
        nodo = queue.popleft()
        orden.append(nodo)
        for vecino in adj[nodo]:
            in_degree[vecino] -= 1
            if in_degree[vecino] == 0:
                queue.append(vecino)

    if len(orden) == n_nodos:
        return orden   # éxito
    else:
        return []   # ciclo detectado

# Dependencias de un pipeline ML:
# 0=datos_crudos, 1=limpieza, 2=features, 3=split, 4=modelo, 5=evaluación
deps = [(0,1), (1,2), (1,3), (2,4), (3,4), (4,5)]
orden = topological_sort(6, deps)
nombres = ["datos_crudos", "limpieza", "features", "split", "modelo", "evaluación"]
print("Orden de ejecución del pipeline:")
for i, paso in enumerate(orden):
    print(f"  {i+1}. {nombres[paso]}")
```

---

## 67. BFS — Búsqueda en Amplitud

> **BFS** explora el grafo **nivel por nivel** desde un nodo origen. Garantiza encontrar el camino **más corto** (en número de aristas) en grafos no ponderados.

```text title:"BFS — exploración nivel a nivel"
  Grafo:              BFS desde nodo 0:
  
  0 ─── 1 ─── 4      Nivel 0: [0]
  │     │             Nivel 1: [1, 2]      (vecinos de 0)
  2 ─── 3 ─── 5      Nivel 2: [4, 3]      (vecinos de 1 y 2 no visitados)
                      Nivel 3: [5]         (vecinos de 3 y 4 no visitados)
  
  Cola: FIFO — primero en entrar, primero en salir
  Complejidad: O(V + E)
```

```python title:"BFS — implementación completa" hl:4,27
from collections import deque

def bfs(grafo, inicio):
    """
    BFS desde 'inicio'. Retorna distancias mínimas y árbol BFS.
    grafo: diccionario {nodo: [vecinos]}
    """
    visitado   = {inicio}
    distancias = {inicio: 0}
    padre      = {inicio: None}
    cola       = deque([inicio])

    while cola:
        nodo = cola.popleft()   # FIFO
        for vecino in grafo.get(nodo, []):
            if vecino not in visitado:
                visitado.add(vecino)
                distancias[vecino] = distancias[nodo] + 1
                padre[vecino] = nodo
                cola.append(vecino)

    return distancias, padre

def reconstruir_camino(padre, destino):
    """Reconstruye el camino más corto desde el árbol BFS."""
    camino = []
    nodo = destino
    while nodo is not None:
        camino.append(nodo)
        nodo = padre[nodo]
    return list(reversed(camino))

# Red social — grados de separación
red_social = {
    'Alice':  ['Bob', 'Carol', 'David'],
    'Bob':    ['Alice', 'Eve'],
    'Carol':  ['Alice', 'Frank'],
    'David':  ['Alice'],
    'Eve':    ['Bob', 'Grace'],
    'Frank':  ['Carol'],
    'Grace':  ['Eve'],
}

dist, padre_bfs = bfs(red_social, 'Alice')
print("Grados de separación desde Alice:")
for persona, d in sorted(dist.items(), key=lambda x: x[1]):
    camino = reconstruir_camino(padre_bfs, persona)
    print(f"  {persona:6s}: {d} grado(s) — camino: {' → '.join(camino)}")
```

---

## 68. DFS — Búsqueda en Profundidad

> **DFS** explora tan profundo como sea posible antes de retroceder (backtrack). Útil para: ordenamiento topológico, detección de ciclos, componentes fuertemente conexas.

```python title:"DFS — iterativo y recursivo" hl:4,25
def dfs_recursivo(grafo, nodo, visitado=None, orden_salida=None):
    """DFS recursivo — registra orden de salida para top. sort."""
    if visitado is None:
        visitado = set()
        orden_salida = []

    visitado.add(nodo)
    for vecino in grafo.get(nodo, []):
        if vecino not in visitado:
            dfs_recursivo(grafo, vecino, visitado, orden_salida)

    orden_salida.append(nodo)   # se agrega AL SALIR del nodo
    return visitado, orden_salida

def detectar_ciclo(grafo, n_nodos):
    """Detecta ciclos en un grafo dirigido con DFS."""
    BLANCO, GRIS, NEGRO = 0, 1, 2   # no visitado, en proceso, terminado
    color = {nodo: BLANCO for nodo in grafo}

    def dfs_ciclo(nodo):
        color[nodo] = GRIS
        for vecino in grafo.get(nodo, []):
            if color.get(vecino, BLANCO) == GRIS:
                return True   # arista de retroceso → ciclo!
            if color.get(vecino, BLANCO) == BLANCO:
                if dfs_ciclo(vecino):
                    return True
        color[nodo] = NEGRO
        return False

    for nodo in grafo:
        if color[nodo] == BLANCO:
            if dfs_ciclo(nodo):
                return True
    return False

# Grafo con ciclo
g_ciclo   = {'A': ['B'], 'B': ['C'], 'C': ['A']}
# Grafo sin ciclo (DAG)
g_dag     = {'A': ['B', 'C'], 'B': ['D'], 'C': ['D'], 'D': []}

print(f"¿g_ciclo tiene ciclo? {detectar_ciclo(g_ciclo, 3)}")    # True
print(f"¿g_dag tiene ciclo?   {detectar_ciclo(g_dag, 4)}")      # False
```

---

## 69. Dijkstra — Caminos Más Cortos

> Dijkstra encuentra el camino de mínimo costo desde un nodo a todos los demás en un grafo con **pesos positivos**.

$$d[v] = \min_{u \in \text{vecinos}(v)} \left(d[u] + w(u,v)\right)$$

```text title:"Dijkstra — relajación de aristas (greedy)"
  Nodos por procesar: cola de prioridad (heap mínimo)
  
  Inicializar: d[inicio]=0, d[demás]=∞
  
  Repetir:
    1. Extraer nodo u con menor d[u] de la cola
    2. Para cada vecino v de u:
       Si d[u] + w(u,v) < d[v]:
           d[v] = d[u] + w(u,v)   ← relajar la arista
           agregar v a la cola
  
  Complejidad: O((V + E) log V) con heap binario
```

```python title:"Dijkstra — implementación con heapq" hl:5,30
import heapq
from math import inf

def dijkstra(grafo_pesos, inicio):
    """
    Dijkstra con cola de prioridad (heap mínimo).
    grafo_pesos: {nodo: [(vecino, peso), ...]}
    Retorna distancias mínimas y árbol de caminos más cortos.
    """
    n = len(grafo_pesos)
    distancias = {nodo: inf for nodo in grafo_pesos}
    distancias[inicio] = 0
    padre = {inicio: None}

    # Heap: (distancia_acumulada, nodo)
    heap = [(0, inicio)]

    while heap:
        d_actual, u = heapq.heappop(heap)

        # Si ya encontramos un camino mejor, ignorar
        if d_actual > distancias[u]:
            continue

        for v, peso in grafo_pesos.get(u, []):
            nueva_dist = distancias[u] + peso
            if nueva_dist < distancias[v]:
                distancias[v] = nueva_dist
                padre[v] = u
                heapq.heappush(heap, (nueva_dist, v))

    return distancias, padre

# Mapa de ciudades con distancias en km
mapa = {
    'CDMX':       [('Querétaro', 210), ('Toluca', 65), ('Cuernavaca', 85)],
    'Querétaro':  [('CDMX', 210), ('León', 150), ('SLP', 200)],
    'Toluca':     [('CDMX', 65), ('Cuernavaca', 130)],
    'Cuernavaca': [('CDMX', 85), ('Toluca', 130), ('Puebla', 170)],
    'León':       [('Querétaro', 150), ('SLP', 150), ('Guadalajara', 180)],
    'SLP':        [('Querétaro', 200), ('León', 150), ('Guadalajara', 330)],
    'Puebla':     [('Cuernavaca', 170), ('Oaxaca', 360)],
    'Guadalajara':  [('León', 180), ('SLP', 330)],
    'Oaxaca':     [('Puebla', 360)],
}

dists, padres = dijkstra(mapa, 'CDMX')
print("Distancias mínimas desde CDMX:")
for ciudad, d in sorted(dists.items(), key=lambda x: x[1]):
    print(f"  {ciudad:15s}: {d:4d} km")
```

### 🔹 Ejercicio resuelto

**Problema**: ¿Cuál es el camino más corto de CDMX a Guadalajara?

```python title:"Reconstrucción del camino más corto"
def camino_mas_corto(padres, destino):
    camino = []
    nodo = destino
    while nodo is not None:
        camino.append(nodo)
        nodo = padres.get(nodo)
    return list(reversed(camino))

camino = camino_mas_corto(padres, 'Guadalajara')
print(f"Ruta CDMX → Guadalajara: {' → '.join(camino)}")
print(f"Distancia total: {dists['Guadalajara']} km")
# CDMX → Querétaro → León → Guadalajara = 540 km
```

---

## 70. Bellman-Ford — Pesos Negativos

```python title:"Bellman-Ford — V-1 relajaciones" hl:4
def bellman_ford(n_nodos, aristas, inicio):
    """
    Bellman-Ford: permite pesos negativos, detecta ciclos negativos.
    aristas: lista de (u, v, peso)
    """
    distancias = [inf] * n_nodos
    distancias[inicio] = 0

    # V-1 relajaciones
    for _ in range(n_nodos - 1):
        for u, v, w in aristas:
            if distancias[u] != inf and distancias[u] + w < distancias[v]:
                distancias[v] = distancias[u] + w

    # Verificar ciclos de peso negativo
    for u, v, w in aristas:
        if distancias[u] != inf and distancias[u] + w < distancias[v]:
            return None, True   # ciclo negativo detectado

    return distancias, False

aristas_neg = [(0,1,4), (0,2,5), (1,3,-3), (2,1,-2), (3,2,1)]
dists_bf, ciclo = bellman_ford(4, aristas_neg, 0)
print(f"Bellman-Ford: {dists_bf}, ciclo negativo: {ciclo}")
```

---

## 71. MST — Árbol de Expansión Mínima

> Un **MST** conecta todos los nodos con el mínimo costo total de aristas. Usado en: redes eléctricas, clustering jerárquico, aproximación de TSP.

```python title:"Kruskal — MST con Union-Find" hl:5,28
def kruskal_mst(n_nodos, aristas_con_peso):
    """
    Kruskal: ordenar aristas por peso y agregar si no forman ciclo.
    Usa Union-Find para detección eficiente de ciclos.
    aristas_con_peso: lista de (peso, u, v)
    """
    # Union-Find (Disjoint Set Union)
    padre = list(range(n_nodos))

    def find(x):
        if padre[x] != x:
            padre[x] = find(padre[x])   # path compression
        return padre[x]

    def union(x, y):
        px, py = find(x), find(y)
        if px == py:
            return False   # ya están en el mismo componente → ciclo
        padre[px] = py
        return True

    aristas_ordenadas = sorted(aristas_con_peso)
    mst = []
    costo_total = 0

    for peso, u, v in aristas_ordenadas:
        if union(u, v):
            mst.append((u, v, peso))
            costo_total += peso
            if len(mst) == n_nodos - 1:
                break   # MST completo

    return mst, costo_total

# Red de fibra óptica entre 5 ciudades
# Minimizar el costo total de cable
aristas_red = [(4,0,1), (8,0,2), (11,1,2), (7,1,3), (9,2,4), (14,3,4), (10,3,2), (2,3,5), (6,4,5)]
mst, costo = kruskal_mst(6, aristas_red)
print("Árbol de Expansión Mínima:")
for u, v, w in mst:
    print(f"  Nodo {u} ↔ Nodo {v}: costo {w}")
print(f"Costo total de la red: {costo}")
```

---

## 73. PageRank — Ranking con Paseo Aleatorio

> [!definition|4] PageRank
> PageRank mide la importancia de un nodo por el número y calidad de nodos que apuntan a él. Usado originalmente por Google para rankear páginas web.
>
> $$PR(v) = \frac{1-d}{N} + d \sum_{u \in \text{In}(v)} \frac{PR(u)}{|\text{Out}(u)|}$$
>
> donde $d \approx 0.85$ es el factor de amortiguación (damping factor).

```python title:"PageRank — desde cero (iteración de potencia)" hl:6,22
import numpy as np

def pagerank(A, d=0.85, n_iter=100, tol=1e-8):
    """
    PageRank via iteración de potencia.
    A: matriz de adyacencia (dirigida)
    d: damping factor
    """
    n = A.shape[0]
    # Normalizar columnas (probabilidades de transición)
    col_sum = A.sum(axis=0)
    col_sum[col_sum == 0] = 1   # evitar división por cero
    M = A / col_sum             # M[i,j] = P(ir de j a i)

    # Inicializar PR uniformemente
    pr = np.ones(n) / n

    for _ in range(n_iter):
        pr_nuevo = (1 - d) / n + d * M @ pr
        if np.max(np.abs(pr_nuevo - pr)) < tol:
            break
        pr = pr_nuevo

    return pr

# Red de 5 páginas web con links
# Página 0 es "hub" que todos citan
A_web = np.array([
    [0, 1, 1, 1, 1],   # 0 es citado por 1,2,3,4
    [1, 0, 0, 0, 0],   # 1 cita solo a 0
    [1, 0, 0, 1, 0],   # 2 cita a 0 y 3
    [1, 0, 0, 0, 0],   # 3 cita solo a 0
    [1, 0, 0, 0, 0],   # 4 cita solo a 0
], dtype=float)

pr = pagerank(A_web)
print("PageRank de cada página:")
for i, score in enumerate(pr):
    barra = "█" * int(score * 50)
    print(f"  Página {i}: {score:.4f} {barra}")
# Página 0 debería tener el PR más alto
```

---

## 75. Graph Neural Networks — Intuición

> Las **GNNs** generalizan las redes neuronales convolucionales a grafos. La idea: cada nodo actualiza su representación **agregando información de sus vecinos**.

```text title:"GNN — operación de mensaje-paso (Message Passing)"
  Iteración t → t+1 para cada nodo v:
  
  1. AGREGACIÓN: combinar las representaciones de vecinos
     m_v^(t) = AGGREGATE({h_u^(t) | u ∈ N(v)})
     (puede ser: suma, media, max, atención)
  
  2. ACTUALIZACIÓN: combinar con propia representación
     h_v^(t+1) = UPDATE(h_v^(t), m_v^(t))
     (típicamente: capa lineal + activación)
  
  Después de K iteraciones, h_v^(K) captura información
  de los vecinos a K saltos de distancia.
```

```python title:"GNN simple — Graph Convolutional Network (GCN)" hl:6,26
import numpy as np

def gcn_layer(A, H, W):
    """
    Una capa GCN: H' = σ(Â * H * W)
    Â = D^(-1/2) (A + I) D^(-1/2)  ← normalización espectral
    A: matriz de adyacencia (n x n)
    H: features de nodos (n x d)
    W: pesos de la capa (d x d')
    """
    n = A.shape[0]
    A_tilde = A + np.eye(n)          # auto-loops: incluir el nodo mismo
    D_tilde = np.diag(A_tilde.sum(axis=1))
    D_inv_sqrt = np.diag(1 / np.sqrt(np.diag(D_tilde)))
    A_hat = D_inv_sqrt @ A_tilde @ D_inv_sqrt   # normalización simétrica

    # Propagación
    Z = A_hat @ H @ W    # (n×n) @ (n×d) @ (d×d') = (n×d')
    return np.maximum(0, Z)          # ReLU

# Grafo de 4 nodos: molécula simple
A = np.array([
    [0, 1, 1, 0],
    [1, 0, 1, 0],
    [1, 1, 0, 1],
    [0, 0, 1, 0],
], dtype=float)

# Features iniciales de cada nodo (ej: número atómico, carga)
H0 = np.array([
    [1.0, 0.0],   # nodo 0: Carbono
    [0.0, 1.0],   # nodo 1: Oxígeno
    [1.0, 0.5],   # nodo 2: Carbono (diferente)
    [0.5, 0.0],   # nodo 3: Hidrógeno
])

# Pesos aleatorios (en práctica se aprenden por backprop)
np.random.seed(42)
W1 = np.random.randn(2, 4) * 0.1   # d=2 → d'=4
W2 = np.random.randn(4, 2) * 0.1   # d=4 → d'=2

# 2 capas de GCN
H1 = gcn_layer(A, H0, W1)
H2 = gcn_layer(A, H1, W2)

print("Features después de 2 capas GCN:")
print("(Cada nodo ahora contiene info de sus vecinos a 2 saltos)")
print(H2.round(4))
```

---

## 📌 Resumen — Teoría de Grafos

| Concepto | Complejidad | Uso en ML/IA |
|:---------|:-----------:|:------------|
| **BFS** | $O(V+E)$ | Camino más corto (sin pesos), nivel de separación |
| **DFS** | $O(V+E)$ | Top. sort, ciclos, componentes conexas |
| **Dijkstra** | $O((V+E)\log V)$ | Rutas, búsqueda en grafo de conocimiento |
| **Bellman-Ford** | $O(VE)$ | Cuando hay pesos negativos |
| **Kruskal (MST)** | $O(E\log E)$ | Clustering jerárquico, redes |
| **PageRank** | $O(k(V+E))$ | Ranking, importancia de nodos |
| **GCN** | $O(kE \cdot d)$ | Node classification, graph classification |

---

## 🔗 Relacionado

- [[B01-algebra-lineal]] — la matriz de adyacencia y el Laplaciano son matrices
- [[B06-estadistica-avanzada]] — DAGs causales son grafos dirigidos acíclicos
- [[B07-teoria-grafos]] — este mismo bloque
- [[B21-gnn]] — Graph Neural Networks completo (arquitecturas avanzadas)
- [[B09-fundamentos-ml]] — clustering en grafos (community detection)

---

## 📝 Problemas propuestos

**P1.** Implementa BFS para encontrar el "número de Bacon" (grados de separación en una red de actores) dado un grafo de co-apariciones en películas.

**P2.** Escribe Dijkstra para el grafo del metro de CDMX (puedes simplificarlo a 10 estaciones). ¿Cuál es la ruta más corta en tiempo de Indios Verdes a Tasqueña?

**P3.** Demuestra que el Laplaciano $L = D - A$ siempre tiene un eigenvalor $\lambda = 0$. ¿Cuántos eigenvalores iguales a 0 hay si el grafo tiene 3 componentes conexas?

**P4.** Implementa Kruskal para diseñar la red de fibra óptica mínima que conecte 6 ciudades dado una lista de posibles conexiones con costos.

**P5.** Modifica la implementación de GCN para incluir una tarea de clasificación de nodos (node classification): dado un grafo de citas académicas donde algunos artículos tienen etiqueta de tema, predice el tema de artículos sin etiquetar.

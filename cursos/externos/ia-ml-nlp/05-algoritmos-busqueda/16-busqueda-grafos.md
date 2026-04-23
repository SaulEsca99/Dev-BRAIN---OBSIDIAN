---
tags: [busqueda, grafos, bfs, dfs, astar, heuristica, ia, algoritmos]
area: inteligencia-artificial
modulo: "05 - Algoritmos de Búsqueda"
created: 2026-04-22
repos: [algoritmos-busqueda-bfs-dfs, sentimental-path-finder]
---

# 🔍 Búsqueda en Grafos — BFS, DFS y A*

> Los grafos son la estructura matemática que describe casi todo lo que existe: redes sociales, mapas, el internet, las dependencias entre palabras en NLP. Saber buscar en ellos es una habilidad fundamental de la IA.

---

## ¿Qué es un Grafo?

Un **grafo** G = (V, E) está compuesto por:
- **V** = vertices (nodos) — los objetos
- **E** = edges (aristas) — las conexiones entre objetos

```
Ciudad A ──── Ciudad B
    \              |
     \             |
      Ciudad C ── Ciudad D
```

**Tipos:**
| Tipo | Descripción | Ejemplo |
|------|-------------|---------|
| Dirigido | Las aristas tienen dirección | Twitter (sigues a alguien) |
| No dirigido | Las aristas son bidireccionales | Facebook (amistad) |
| Ponderado | Las aristas tienen un costo/peso | Mapa con distancias |
| No ponderado | Todas las aristas valen igual | Laberinto |

```python
# Representación como diccionario de adyacencia
grafo_no_dirigido = {
    'A': ['B', 'C'],
    'B': ['A', 'D', 'E'],
    'C': ['A', 'F'],
    'D': ['B'],
    'E': ['B', 'F'],
    'F': ['C', 'E']
}

# Grafo ponderado (ciudad: [(vecino, costo)])
grafo_ponderado = {
    'CDMX':   [('Guadalajara', 550), ('Puebla', 130), ('Querétaro', 220)],
    'Puebla':  [('CDMX', 130), ('Oaxaca', 340)],
    'Oaxaca':  [('Puebla', 340)],
    'Guadalajara': [('CDMX', 550), ('Querétaro', 280)],
    'Querétaro': [('CDMX', 220), ('Guadalajara', 280)]
}
```

---

## 1. BFS — Breadth-First Search (Búsqueda en Amplitud)

### Idea

Explora el grafo **nivel por nivel** (capa por capa). Primero todos los vecinos directos, luego los vecinos de los vecinos, etc.

Usa una **cola** (FIFO — First In, First Out).

```
Inicio: A

Nivel 0:  A
Nivel 1:  B, C          (vecinos de A)
Nivel 2:  D, E, F       (vecinos de B y C)
Nivel 3:  ...
```

### Implementación

```python
from collections import deque

def bfs(grafo, inicio, objetivo):
    """
    BFS para encontrar el camino más corto (en número de aristas).
    Retorna: (camino, nodos_visitados)
    """
    cola = deque([[inicio]])        # lista de caminos a explorar
    visitados = set([inicio])       # nodos ya explorados
    
    while cola:
        camino_actual = cola.popleft()  # tomar el primer camino de la cola
        nodo_actual = camino_actual[-1]  # último nodo del camino
        
        # ¿Llegamos al objetivo?
        if nodo_actual == objetivo:
            return camino_actual, visitados
        
        # Explorar vecinos no visitados
        for vecino in grafo.get(nodo_actual, []):
            if vecino not in visitados:
                visitados.add(vecino)
                nuevo_camino = camino_actual + [vecino]
                cola.append(nuevo_camino)
    
    return None, visitados  # No se encontró camino

# Usar BFS
grafo = {
    'A': ['B', 'C'],
    'B': ['A', 'D', 'E'],
    'C': ['A', 'F'],
    'D': ['B'],
    'E': ['B', 'F'],
    'F': ['C', 'E']
}

camino, visitados = bfs(grafo, 'A', 'F')
print(f"Camino más corto A→F: {' → '.join(camino)}")
# → A → C → F  (o A → B → E → F)
print(f"Nodos visitados: {visitados}")
```

### ¿Cuándo usar BFS?

- **Camino más corto en grafos no ponderados** (mismo costo todas las aristas)
- **Verificar conexión** entre dos nodos
- **Encontrar todos los nodos a distancia K**
- Laberintos, puzzles, mapas de cuadrículas

### Complejidad

- **Tiempo**: O(V + E) — visita cada nodo y arista una vez
- **Espacio**: O(V) — almacena la cola con los nodos por explorar

---

## 2. DFS — Depth-First Search (Búsqueda en Profundidad)

### Idea

Va tan **profundo** como puede por un camino antes de retroceder. Usa una **pila** (LIFO — Last In, First Out).

```
Inicio: A

Exploración (un camino posible):
A → B → D (sin más vecinos, retrocede)
A → B → E → F (sin más vecinos, retrocede)
A → B → E (ya visto F, retrocede)
A → C → F (ya visitado, retrocede)
```

### Implementación (recursiva)

```python
def dfs(grafo, nodo, objetivo, visitados=None, camino=None):
    """
    DFS recursivo.
    Retorna el camino si encuentra el objetivo, None si no.
    """
    if visitados is None:
        visitados = set()
    if camino is None:
        camino = []
    
    visitados.add(nodo)
    camino = camino + [nodo]
    
    if nodo == objetivo:
        return camino
    
    for vecino in grafo.get(nodo, []):
        if vecino not in visitados:
            resultado = dfs(grafo, vecino, objetivo, visitados, camino)
            if resultado is not None:
                return resultado
    
    return None  # No encontrado por esta rama

# Implementación iterativa (con pila explícita)
def dfs_iterativo(grafo, inicio, objetivo):
    pila = [[inicio]]        # lista de caminos en la pila
    visitados = set([inicio])
    
    while pila:
        camino_actual = pila.pop()   # tomar el ÚLTIMO (LIFO)
        nodo_actual = camino_actual[-1]
        
        if nodo_actual == objetivo:
            return camino_actual, visitados
        
        for vecino in grafo.get(nodo_actual, []):
            if vecino not in visitados:
                visitados.add(vecino)
                pila.append(camino_actual + [vecino])
    
    return None, visitados

# Probar
camino_dfs = dfs(grafo, 'A', 'F')
print(f"DFS A→F: {' → '.join(camino_dfs)}")
```

### BFS vs DFS — Comparativa

| Característica | BFS | DFS |
|---------------|-----|-----|
| Estructura | Cola (FIFO) | Pila (LIFO) |
| Camino más corto no pond. | ✅ Garantiza | ❌ No garantiza |
| Memoria | Mayor (todos los vecinos) | Menor (solo el camino actual) |
| Implementación | Iterativa | Recursiva o iterativa |
| Completo en grafos finitos | ✅ Sí | ✅ Sí |
| Mejor para | Caminos cortos, mapas | Laberintos, ciclos, DFS-backtracking |

---

## 3. A* — El Algoritmo de Búsqueda Inteligente

### El problema de BFS y DFS

En BFS, explorar sin dirección es ineficiente. En un mapa enorme, BFS explora en todas las direcciones por igual. ¿No sería mejor dirigirse hacia el objetivo?

**A*** combina el costo real recorrido con una **heurística** que estima la distancia al objetivo.

### La fórmula de A*

$$f(n) = g(n) + h(n)$$

Donde:
- $f(n)$ = costo estimado total del camino pasando por n
- $g(n)$ = costo real acumulado desde el inicio hasta n
- $h(n)$ = **heurística**: estimación del costo desde n hasta el objetivo

> [!important] La heurística debe ser admisible
> Para que A* encuentre el camino óptimo, la heurística debe ser **admisible**: nunca sobreestimar el costo real. En mapas 2D, la distancia Euclidiana y la Manhattan son admisibles.

### Implementación de A*

```python
import heapq

def heuristica(a, b):
    """Distancia Manhattan entre dos puntos (x, y)"""
    return abs(a[0] - b[0]) + abs(a[1] - b[1])

def astar(grid, inicio, objetivo):
    """
    A* en una cuadrícula 2D.
    grid: lista 2D donde 0=libre, 1=obstáculo
    """
    filas, columnas = len(grid), len(grid[0])
    
    # Heap: (f_cost, g_cost, nodo, camino)
    heap = [(0 + heuristica(inicio, objetivo), 0, inicio, [inicio])]
    visitados = set()
    
    while heap:
        f, g, nodo, camino = heapq.heappop(heap)
        
        if nodo in visitados:
            continue
        visitados.add(nodo)
        
        if nodo == objetivo:
            return camino, visitados
        
        # Vecinos (arriba, abajo, izquierda, derecha)
        for dy, dx in [(-1,0), (1,0), (0,-1), (0,1)]:
            ny, nx = nodo[0] + dy, nodo[1] + dx
            vecino = (ny, nx)
            
            # Verificar límites y obstáculos
            if 0 <= ny < filas and 0 <= nx < columnas and grid[ny][nx] == 0:
                if vecino not in visitados:
                    g_nuevo = g + 1  # costo uniforme (cada paso = 1)
                    f_nuevo = g_nuevo + heuristica(vecino, objetivo)
                    heapq.heappush(heap, (f_nuevo, g_nuevo, vecino, camino + [vecino]))
    
    return None, visitados  # No hay camino

# Mapa ejemplo (0=libre, 1=pared)
mapa = [
    [0, 0, 0, 0, 0],
    [0, 1, 1, 1, 0],
    [0, 0, 0, 1, 0],
    [0, 1, 0, 0, 0],
    [0, 0, 0, 0, 0],
]

inicio = (0, 0)
objetivo = (4, 4)

camino, visitados = astar(mapa, inicio, objetivo)
print(f"Camino A*: {camino}")
print(f"Nodos explorados: {len(visitados)}")
```

---

## 4. A* con Grafos Ponderados (Mapas de Ciudades)

```python
def astar_ciudades(grafo_ponderado, inicio, objetivo, heuristica_fn):
    """
    A* para grafos ponderados.
    grafo_ponderado: {nodo: [(vecino, costo), ...]}
    heuristica_fn: función(nodo, objetivo) → estimación de costo
    """
    heap = [(heuristica_fn(inicio, objetivo), 0, inicio, [inicio])]
    visitados = {}  # nodo → menor g_cost visto
    
    while heap:
        f, g, nodo, camino = heapq.heappop(heap)
        
        if nodo in visitados and visitados[nodo] <= g:
            continue
        visitados[nodo] = g
        
        if nodo == objetivo:
            return camino, g  # retorna camino y costo total
        
        for vecino, costo in grafo_ponderado.get(nodo, []):
            g_nuevo = g + costo
            f_nuevo = g_nuevo + heuristica_fn(vecino, objetivo)
            heapq.heappush(heap, (f_nuevo, g_nuevo, vecino, camino + [vecino]))
    
    return None, float('inf')
```

---

## 5. Conexión con NLP — Grafos en Lenguaje Natural

Los grafos también aparecen en NLP:

### WordNet — Grafo de significados

```python
import nltk
nltk.download('wordnet', quiet=True)
from nltk.corpus import wordnet as wn

# Buscar sinónimos y relaciones semánticas
for syn in wn.synsets('machine'):
    print(f"Significado: {syn.definition()}")
    print(f"Ejemplos: {syn.examples()[:2]}")
    print(f"Hiperónimos (padre): {[h.name() for h in syn.hypernyms()]}")
    print(f"Hipónimos (hijos): {[h.name() for h in syn.hyponyms()[:3]]}")
```

### Grafo de co-ocurrencia de palabras

```python
import networkx as nx

def construir_grafo_coocurrencia(corpus, ventana=2):
    """Construye un grafo donde las aristas representan co-ocurrencia en ventana."""
    G = nx.Graph()
    
    for documento in corpus:
        palabras = documento.lower().split()
        for i, palabra in enumerate(palabras):
            inicio = max(0, i - ventana)
            fin = min(len(palabras), i + ventana + 1)
            for j in range(inicio, fin):
                if i != j:
                    if G.has_edge(palabras[i], palabras[j]):
                        G[palabras[i]][palabras[j]]['peso'] += 1
                    else:
                        G.add_edge(palabras[i], palabras[j], peso=1)
    return G

corpus = [
    "el aprendizaje automático usa redes neuronales",
    "las redes neuronales aprenden de datos",
    "el aprendizaje de máquina requiere datos"
]

G = construir_grafo_coocurrencia(corpus)
print(f"Nodos: {G.number_of_nodes()}")
print(f"Aristas: {G.number_of_edges()}")

# TextRank usa este tipo de grafo con PageRank
pagerank_scores = nx.pagerank(G, weight='peso')
top_palabras = sorted(pagerank_scores.items(), key=lambda x: x[1], reverse=True)[:5]
print("Palabras más centrales (TextRank):")
for palabra, score in top_palabras:
    print(f"  {palabra}: {score:.4f}")
```

### sentimental-path-finder — NLP + BFS

Tu repo `sentimental-path-finder` combina ambos mundos: usa análisis de sentimiento para ponderar aristas en un grafo y luego BFS/DFS para encontrar el "camino más positivo" entre nodos.

---

## 🔗 Relacionado

- [[algoritmos-busqueda-bfs-dfs]] — tu repo con implementación de BFS y DFS
- [[sentimental-path-finder]] — NLP + búsqueda en grafos
- [[01-que-es-ia-ml-nlp]] — BFS/DFS como parte de la IA simbólica
- [[14-extraccion-frases-clave]] — TextRank usa PageRank (basado en grafos)

---

## 📌 Resumen rápido

- **Grafo** = V(nodos) + E(aristas). Puede ser dirigido, no dirigido, ponderado
- **BFS**: capa por capa con una **cola**. Garantiza el camino más corto no ponderado
- **DFS**: tan profundo como sea posible con una **pila**. Para ciclos y backtracking
- **A***: BFS inteligente. Usa heurística h(n) para dirigirse al objetivo. Óptimo si h es admisible
- **f(n) = g(n) + h(n)**: costo real acumulado + estimación al objetivo
- En NLP: WordNet es un grafo de significados, TextRank es PageRank sobre un grafo de oraciones

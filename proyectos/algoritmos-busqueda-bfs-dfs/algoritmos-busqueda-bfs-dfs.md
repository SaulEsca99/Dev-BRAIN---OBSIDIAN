---
tags: [algoritmos, grafos, busqueda, bfs, dfs, python, proyecto-github]
lenguajes: [python]
github: "https://github.com/SaulEsca99/Algoritmos-de-B-squeda-BFS-y-DFS-"
estado: completado
tipo: proyecto-academico
---

# Algoritmos de Búsqueda BFS y DFS 🔍

> Implementación y comparación de los dos algoritmos de búsqueda en grafos más fundamentales en Ciencias de la Computación.

---

## 🎯 Algoritmos implementados

### BFS — Breadth-First Search (Búsqueda en Anchura)

```python
from collections import deque

def bfs(grafo, inicio, objetivo):
    visitados = set()
    cola = deque([(inicio, [inicio])])
    
    while cola:
        nodo, camino = cola.popleft()
        if nodo == objetivo:
            return camino
        if nodo not in visitados:
            visitados.add(nodo)
            for vecino in grafo[nodo]:
                if vecino not in visitados:
                    cola.append((vecino, camino + [vecino]))
    return None
```

**Garantiza**: camino más corto en grafos no ponderados.
**Complejidad**: $O(V + E)$

### DFS — Depth-First Search (Búsqueda en Profundidad)

```python
def dfs(grafo, inicio, objetivo, visitados=None):
    if visitados is None:
        visitados = set()
    visitados.add(inicio)
    
    if inicio == objetivo:
        return [inicio]
    
    for vecino in grafo[inicio]:
        if vecino not in visitados:
            camino = dfs(grafo, vecino, objetivo, visitados)
            if camino:
                return [inicio] + camino
    return None
```

**No garantiza**: camino más corto.
**Complejidad**: $O(V + E)$

---

## ⚖️ Comparativa BFS vs DFS

| Característica | BFS | DFS |
|---|---|---|
| Camino más corto | ✅ Sí (grafos sin peso) | ❌ No garantiza |
| Memoria | Alta (almacena nivel actual) | Baja (solo el camino actual) |
| Útil para | Znajdowanie najkrótszej ścieżki | Detección de ciclos, componentes |
| Implementación | Cola (FIFO) | Pila / Recursión |

---

## �� Aplicaciones reales

- **BFS**: GPS (camino más corto sin pesos), LinkedIn (grados de conexión)
- **DFS**: Laberintos, detección de ciclos, orden topológico, componentes conexas

---

## 🔗 Relacionado

- [[algoritmos-y-estructuras-de-datos]] — Sem. 2 (grafos básicos)
- [[analisis-y-diseno-de-algoritmos]] — Sem. 3 (complejidad)
- [[fundamentos-de-inteligencia-artificial]] — búsqueda en IA (Sem. 4)
- [[school-path-finder]] — usa búsqueda de rutas en campus

## 📍 Repositorio
[github.com/SaulEsca99/Algoritmos-de-B-squeda-BFS-y-DFS-](https://github.com/SaulEsca99/Algoritmos-de-B-squeda-BFS-y-DFS-)

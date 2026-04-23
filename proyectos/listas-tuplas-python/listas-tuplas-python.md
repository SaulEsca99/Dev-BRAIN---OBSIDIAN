---
tags: [python, estructuras-datos, basico, jupyter, proyecto-github]
lenguajes: [python, jupyter-notebook]
github: "https://github.com/SaulEsca99/Listas-y-tuplas-en-Python"
estado: completado
tipo: proyecto-academico
---

# Listas y Tuplas en Python 🐍

> Fundamentos de las estructuras de datos secuenciales en Python: listas (mutables) y tuplas (inmutables).

---

## 📋 Listas — Todo lo esencial

```python
# Crear
numeros = [1, 2, 3, 4, 5]
mixta = [1, "hola", True, 3.14]
vacia = []

# Acceder
numeros[0]      # → 1 (primero)
numeros[-1]     # → 5 (último)
numeros[1:3]    # → [2, 3] (slicing)

# Modificar
numeros.append(6)           # agregar al final
numeros.insert(0, 0)        # insertar en posición
numeros.remove(3)           # eliminar por valor
del numeros[0]              # eliminar por índice
numeros.pop()               # eliminar y retornar último

# Operaciones
numeros.sort()              # ordenar (in-place)
sorted(numeros)             # ordenar (nueva lista)
numeros.reverse()           # invertir
len(numeros)                # longitud
3 in numeros                # pertenencia

# List comprehension (Pythónico)
cuadrados = [x**2 for x in range(10)]
pares = [x for x in numeros if x % 2 == 0]
```

---

## 📌 Tuplas — Inmutables

```python
# Crear
coordenada = (19.4326, -99.1332)   # lat, lon de CDMX
rgb = (255, 128, 0)
un_elemento = (42,)                 # necesita la coma

# Acceder (igual que listas)
coordenada[0]               # → 19.4326
x, y = coordenada           # desempaquetado

# Diferencia clave: NO se puede modificar
coordenada[0] = 20          # ❌ TypeError!

# Usos típicos
def minmax(lista):
    return min(lista), max(lista)   # retorna tupla

mn, mx = minmax([3, 1, 4, 1, 5])  # desempaquetado
```

---

## ⚖️ ¿Cuándo usar cada una?

| | Lista | Tupla |
|---|---|---|
| Mutable | ✅ Sí | ❌ No |
| Como key de dict | ❌ No | ✅ Sí |
| Velocidad | Normal | Ligeramente más rápida |
| Uso | Colecciones que cambian | Coordenadas, configuración fija |

---

## 🔗 Relacionado

- [[fundamentos-de-programacion]] — Sem. 1
- [[algoritmos-y-estructuras-de-datos]] — Sem. 2
- [[python]] — referencia completa del lenguaje
- [[jupyter-notebook]] — entorno usado

## 📍 Repositorio
[github.com/SaulEsca99/Listas-y-tuplas-en-Python](https://github.com/SaulEsca99/Listas-y-tuplas-en-Python)

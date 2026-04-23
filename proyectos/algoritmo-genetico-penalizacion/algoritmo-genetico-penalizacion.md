---
tags: [algoritmos-geneticos, penalizacion, restricciones, python, proyecto-github]
lenguajes: [python]
github: "https://github.com/SaulEsca99/Algoritmo-Genetico-Penalizaci-n-Exterior"
estado: completado
tipo: proyecto-academico
---

# Algoritmo Genético — Penalización Exterior ⚠️

> Manejo de **restricciones en AGs** mediante la técnica de penalización exterior. Clave para problemas de optimización con restricciones como carteras de inversión o TSP-TW.

---

## 🎯 El problema de las restricciones

Los AGs estándar no manejan restricciones por defecto. Las soluciones infactibles (que violan restricciones) deben penalizarse para que el AG las evite.

---

## 🔧 Técnica: Penalización Exterior

```python
def fitness_con_penalizacion(individuo):
    fitness_base = evaluar(individuo)
    
    # Si viola restricciones, reducir el fitness
    penalizacion = 0
    for restriccion in restricciones:
        if restriccion.se_viola(individuo):
            penalizacion += PESO * restriccion.magnitud_violacion(individuo)
    
    return fitness_base - penalizacion
```

**Ventajas**: Simple de implementar, no requiere reparación de soluciones.
**Desventajas**: El peso de penalización es difícil de calibrar correctamente.

---

## 📊 Comparativa

| Método | Descripción |
|---|---|
| Sin restricciones | AG libre, ignora infactibilidad |
| Penalización exterior | Penaliza soluciones infactibles |
| Reparación | Corrige soluciones infactibles |
| Decodificación | Transforma para garantizar factibilidad |

---

## 🔗 Relacionado

- [[algoritmos-bioinspirados]] — Sem. 5
- [[tsp-tw-mexico]] — usa penalización para ventanas de tiempo
- [[optimizacion-cartera-ag]] — restricción: pesos suman 1
- [[trabajo-terminal-I]] — restricciones en carteras (TT)

## 📍 Repositorio
[github.com/SaulEsca99/Algoritmo-Genetico-Penalizaci-n-Exterior](https://github.com/SaulEsca99/Algoritmo-Genetico-Penalizaci-n-Exterior)

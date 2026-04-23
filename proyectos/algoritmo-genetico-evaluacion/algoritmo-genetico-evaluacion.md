---
tags: [algoritmos-geneticos, evaluacion, poblacion, python, proyecto-github]
lenguajes: [python]
github: "https://github.com/SaulEsca99/Algoritmo-Gen-tico-Evaluaci-n-de-Poblaci-n"
estado: completado
tipo: proyecto-academico
---

# Algoritmo Genético — Evaluación de Población 🧬

> Estudio del comportamiento evolutivo de un AG: análisis de la población a lo largo de las generaciones.

---

## 🎯 Objetivo

Implementar un AG con énfasis en la **evaluación y análisis de la población**:
- ¿Cómo evoluciona la distribución de aptitudes generación a generación?
- ¿Cuándo converge el algoritmo?
- ¿Qué tan diversa es la población en cada etapa?

---

## 📊 Métricas analizadas

| Métrica | Descripción |
|---|---|
| Fitness promedio | Promedio de aptitud de toda la población |
| Mejor fitness | El mejor individuo por generación |
| Diversidad genética | Varianza de genes en la población |
| Tasa de convergencia | Velocidad de mejora entre generaciones |

---

## 🧬 Componentes del AG

```python
# Ciclo básico del AG
for generacion in range(MAX_GENERACIONES):
    poblacion = evaluar(poblacion)          # calcular fitness de cada individuo
    seleccionados = seleccion(poblacion)    # torneo o ruleta
    hijos = cruce(seleccionados)            # generar nueva generación
    hijos = mutacion(hijos)                 # variación aleatoria
    poblacion = reemplazo(poblacion, hijos) # nueva generación
    registrar_metricas(poblacion, gen)      # análisis
```

---

## 🔗 Relacionado

- [[algoritmos-bioinspirados]] — Sem. 5
- [[optimizacion-cartera-ag]] — AG aplicado a finanzas
- [[tsp-tw-mexico]] — AG aplicado a rutas
- [[trabajo-terminal-I]] — TT usa este conocimiento

## 📍 Repositorio
[github.com/SaulEsca99/Algoritmo-Gen-tico-Evaluaci-n-de-Poblaci-n](https://github.com/SaulEsca99/Algoritmo-Gen-tico-Evaluaci-n-de-Poblaci-n)

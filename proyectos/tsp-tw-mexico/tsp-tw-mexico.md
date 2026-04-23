---
tags: [algoritmos-geneticos, tsp, optimizacion, python, metaheuristica, proyecto-github]
lenguajes: [python]
github: "https://github.com/SaulEsca99/TSP-TW-Mexico"
estado: completado
creado: 2026-01-01
ultima-actualizacion: 2026-01-19
version: "1.0.0"
tipo: proyecto-academico
---

# TSP-TW Mexico 🗺️

> **Resolución del Problema del Agente Viajero con Ventanas de Tiempo para las 32 capitales de México.**

Implementación de un **Algoritmo Genético** para resolver el **TSP-TW** (Traveling Salesman Problem with Time Windows) usando datos geográficos reales de México.

---

## 🎯 Problema que resuelve

El **TSP clásico** busca la ruta más corta para visitar N ciudades una sola vez. La variante **TSP-TW** agrega una restricción: cada ciudad debe visitarse dentro de una **ventana de tiempo** específica.

En este proyecto:
- **32 ciudades**: capitales estatales de México + CDMX
- **Ventanas de tiempo**: 9:00 – 21:00 para todas
- **Velocidad**: 60 km/h constante
- **Inicio y fin**: Ciudad de México obligatorio

> [!important] Por qué es difícil
> El TSP es un problema **NP-completo**: con 32 ciudades hay ~32! posibles rutas (≈ 2.6 × 10³⁵). Imposible explorarlas todas. Por eso se usan **metaheurísticas** como el Algoritmo Genético.

---

## 🏆 Resultados obtenidos

| Configuración | Mejor resultado | Tiempo estimado |
|---|---|---|
| Evaluación inicial (10 runs, pop=100, gen=500) | 251.51 h (10.48 días) | ~15–20 min |
| **Búsqueda optimizada (5 runs, pop=200, gen=1000)** | **247.53 h (10.31 días) ⭐** | ~30–40 min |

**Ruta ganadora:**
- Distancia total: **14,263 km**
- Penalizaciones: **0 horas** ✅ (todas las ventanas cumplidas)
- Eficiencia: **96%** (tiempo de viaje / tiempo total)

> [!tip] Insight clave
> La ruta óptima recorre MÁS distancia (14,263 km vs 11,419 km) pero tarda MENOS tiempo. ¿Por qué? Reduce las horas de espera antes de que abran las ciudades: de 62.63h → 9.81h. **En TSP-TW, la ruta más corta NO siempre es la más rápida.**

---

## 🧬 El Algoritmo Genético

### Representación
Cada **cromosoma** = una permutación de las 32 ciudades (preservando CDMX en posición 0).

### Parámetros optimizados

| Parámetro | Valor |
|---|---|
| Población | 200 individuos |
| Generaciones | 1000 |
| Tasa de mutación | 0.05 (5%) |
| Tasa de cruce | 0.85 (85%) |
| Elitismo | 15% |

### Operadores genéticos

**Selección:** Torneo de tamaño 5

**Cruce:**
- `OX` (Order Crossover) — preserva orden relativo
- `PMX` (Partially Mapped Crossover) — preserva posiciones

**Mutación:**
- Swap: intercambia 2 ciudades aleatorias
- Inversion: invierte un segmento
- Scramble: mezcla un segmento

### Función de aptitud

```python
fitness = tiempo_viaje + tiempo_espera + penalizaciones

# donde:
tiempo_viaje   = Σ matriz_tiempos[ruta[i]][ruta[i+1]]
tiempo_espera  = tiempo esperando a que abran ciudades
penalizaciones = 100 * horas_fuera_de_ventana
```

### Optimización local: 2-opt
Después del AG, se aplica una heurística **2-opt** para refinamiento local.

---

## 📁 Estructura del proyecto

```
TSP-TW-Mexico/
│
├── data/
│   ├── raw/                    # Shapefiles originales de México
│   │   ├── México_Estados.shp
│   │   └── México_Ciudades.shp
│   └── processed/              # Datos procesados
│       ├── coordenadas_capitales.csv   # 32 capitales con lat/lon
│       ├── matriz_distancias.csv       # Distancias geodésicas entre todas
│       └── matriz_tiempos.csv          # Tiempos a 60 km/h
│
├── src/                        # Código fuente modular
│   ├── data_loader.py          # Carga y procesa shapefiles
│   ├── distance_calculator.py  # Calcula distancias geodésicas
│   ├── time_windows.py         # Lógica de ventanas de tiempo ⭐
│   ├── genetic_algorithm.py    # Implementación del AG
│   ├── fitness_function.py     # Función de aptitud con penalización TW
│   ├── operators.py            # Selección, cruce, mutación
│   ├── local_search.py         # Heurística 2-opt
│   └── visualizer.py           # Visualización de rutas con GeoPandas
│
├── results/                    # Resultados de experimentos guardados
├── docs/                       # Informe y presentación
│
├── main.py                     # Punto de entrada principal
├── config.py                   # Parámetros del AG (modificar aquí)
├── generate_data.py            # Genera los datos procesados
├── test_tsp_tw.py              # Prueba rápida del sistema
├── run_evaluation.py           # Evaluación 10 runs
├── run_optimized_search.py     # Búsqueda con parámetros mejorados
├── analyze_route.py            # Análisis de calidad de ruta
├── compare_routes.py           # Comparación entre rutas
└── visualize_results.py        # Genera las 4 gráficas
```

---

## 🚀 Cómo ejecutar

```bash
# 1. Instalar dependencias
pip install -r requirements.txt

# 2. Generar datos procesados (solo la primera vez)
python3 generate_data.py

# 3. Prueba rápida (50 individuos, 100 generaciones)
python3 test_tsp_tw.py

# 4. Evaluación completa (10 runs, ~15-20 min)
python3 run_evaluation.py

# 5. Búsqueda optimizada (5 runs, ~30-40 min)
python3 run_optimized_search.py

# 6. Visualizar resultados
python3 visualize_results.py results/<nombre_carpeta_resultados>
```

---

## 🛠️ Tecnologías

| Librería | Uso |
|---|---|
| `numpy` | Cálculos numéricos y matrices de distancias |
| `pandas` | Manipulación de datos de ciudades |
| `geopandas` | Procesamiento de shapefiles y mapas geográficos |
| `geopy` | Cálculo de distancias geodésicas (haversine) |
| `matplotlib` | Visualización de convergencia y rutas |
| `shapely` | Operaciones geométricas |

---

## 🎓 Contexto académico

✅ Resuelve todos los requerimientos del proyecto:
- Formulación rigurosa de TSP-TW
- Datos geo-referenciados reales (shapefiles)
- Distancias reales calculadas con haversine
- AG con cromosomas de permutación
- Heurísticas 2-opt
- 10 ejecuciones independientes con estadísticas completas

---

## 🔗 Relacionado

- [[algoritmos-bioinspirados]] — materia base (Sem. 5)
- [[analisis-y-diseno-de-algoritmos]] — complejidad NP (Sem. 3)
- [[optimizacion-cartera-ag]] — mismo AG aplicado a finanzas
- [[algoritmo-genetico-evaluacion]] — estudio del AG
- [[trabajo-terminal-I]] — TT usa GA + PSO + DE para carteras

## 📍 Repositorio

[github.com/SaulEsca99/TSP-TW-Mexico](https://github.com/SaulEsca99/TSP-TW-Mexico) · Python · Completado Ene 2026

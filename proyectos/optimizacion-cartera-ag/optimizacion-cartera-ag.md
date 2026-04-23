---
tags: [algoritmos-geneticos, finanzas, optimizacion, python, proyecto-github]
lenguajes: [python]
github: "https://github.com/SaulEsca99/Optimizaci-n-de-Cartera-de-Inversi-n-con-AG"
estado: completado
tipo: proyecto-academico
---

# Optimización de Cartera de Inversión con AG 📈

> Aplicación de **Algoritmo Genético** para resolver la optimización multiobjetivo de carteras de inversión financiera — el prototipo directo del TT.

---

## 🎯 Problema

Dado un conjunto de activos financieros, ¿cómo distribuir el capital para **maximizar el rendimiento esperado** y **minimizar el riesgo** al mismo tiempo?

El modelo clásico de **Markowitz** asume rendimientos normales y relaciones lineales — limitaciones que los algoritmos bioinspirados pueden superar.

---

## 🧬 Implementación del AG

### Representación
- **Cromosoma**: vector de pesos $[w_1, w_2, ..., w_n]$ donde $\sum w_i = 1$
- Cada peso representa la fracción del capital asignada al activo $i$

### Función objetivo (Markowitz adaptada)

$$\text{fitness} = \frac{\mu_p}{\sigma_p} \quad \text{(Sharpe Ratio)}$$

donde:
- $\mu_p = \sum w_i \mu_i$ → rendimiento esperado del portafolio
- $\sigma_p = \sqrt{w^T \Sigma w}$ → riesgo (desviación estándar)

### Operadores
- **Selección**: torneo
- **Cruce**: cruce aritmético (preserva $\sum w_i = 1$)
- **Mutación**: perturbación gaussiana con renormalización

---

## 🛠️ Tecnologías

| Librería | Uso |
|---|---|
| `numpy` | Álgebra lineal, matrices de covarianza |
| `pandas` | Manejo de datos históricos de activos |
| `matplotlib` | Gráfica de frontera eficiente y convergencia |
| `yfinance` (posible) | Datos históricos de mercado |

---

## 🔗 Relación con el TT

> [!important] Prototipo del Trabajo Terminal
> Este proyecto es el **prototipo directo del módulo de Algoritmo Genético** de [[trabajo-terminal-I]]. Las ideas y el código base de este repo evolucionaron al TT.

**TT agrega sobre esto:**
- Dos algoritmos más: PSO y DE
- Modelos LSTM para predicción de rendimientos
- Asistente conversacional
- Interfaz web completa

---

## 🔗 Relacionado

- [[trabajo-terminal-I]] — TT basado en este proyecto
- [[algoritmo-genetico-evaluacion]] — estudio del AG
- [[algoritmo-genetico-penalizacion]] — manejo de restricciones
- [[tsp-tw-mexico]] — mismo AG aplicado a rutas
- [[algoritmos-bioinspirados]] — Sem. 5
- [[probabilidad-y-estadistica]] — base matemática (Sem. 4)

## 📍 Repositorio
[github.com/SaulEsca99/Optimizaci-n-de-Cartera-de-Inversi-n-con-AG](https://github.com/SaulEsca99/Optimizaci-n-de-Cartera-de-Inversi-n-con-AG)

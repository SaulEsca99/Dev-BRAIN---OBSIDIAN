---
tags: [tt, trabajo-terminal, ia, algoritmos-bioinspirados, optimizacion, finanzas]
semestre: 7
estado: en-progreso
colaborador: "Vázquez Pérez Ángel Martín"
fecha-inicio: 2024-08-01
repo: ""
---

# Trabajo Terminal I — Optimización de Carteras de Inversión Mediante Algoritmos Bioinspirados e IA

> [!important] Protocolo
> El protocolo completo está en `[[recursos/protocolos/Protocolo_tt_ELS_MVP.pdf]]`

## Descripción General

Sistema web que integra **algoritmos bioinspirados** y **modelos predictivos de IA** para la optimización multiobjetivo de carteras de inversión, con un asistente conversacional que explica los resultados en lenguaje natural.

El proyecto aborda las limitaciones del modelo de Markowitz clásico, que asume rendimientos estables y relaciones lineales entre activos — condiciones que no siempre se cumplen en mercados reales.

## Integrantes

| Alumno | Rol principal |
|---|---|
| **Escamilla Lazcano Saúl** (yo) | Frontend, wireframes, interfaz web, integración |
| Vázquez Pérez Ángel Martín | Backend, algoritmos bioinspirados, modelos IA |

## Objetivo General

Desarrollar una aplicación web que integre algoritmos bioinspirados y modelos de IA para optimizar carteras de inversión, comparando su desempeño contra benchmarks tradicionales como el modelo de Markowitz.

## Objetivos Específicos

- Analizar modelos clásicos de optimización de carteras
- Investigar APIs de datos históricos de mercado financiero
- Seleccionar e implementar algoritmos bioinspirados aplicables
- Implementar modelos predictivos de IA para estimar rendimientos y riesgos (LSTM)
- Diseñar e implementar arquitectura web
- Comparar desempeño con benchmarks tradicionales (Markowitz, 1/N, índices)
- Desarrollar asistente conversacional para interpretación de resultados
- Evaluar desempeño mediante backtesting

## Productos Esperados

1. **Aplicación web funcional** con algoritmos bioinspirados, modelos predictivos y asistente conversacional
2. **Reporte de experimentación** con análisis comparativo contra Markowitz
3. **Manual de usuario**
4. **Reporte técnico final**

## Tecnologías

| Área | Tecnología |
|---|---|
| Frontend | Web (Saúl) → [[typescript]], [[react]] |
| Backend | Python, APIs financieras → [[python]] |
| Modelos IA | LSTM (series de tiempo) |
| Algoritmos | Algoritmo Genético (GA), PSO, DE |
| Datos | APIs financieras históricas |

## Algoritmos Bioinspirados

- **Algoritmo Genético (GA)** — ver [[algoritmo-genetico-evaluacion]] y [[optimizacion-cartera-ag]]
- **PSO — Optimización por Enjambre de Partículas**
- **DE — Evolución Diferencial**

Relacionado con la materia [[algoritmos-bioinspirados]] (Semestre 5).

## Metodología (5 Fases)

```
Fase 1 → Investigación y Análisis
Fase 2 → Diseño (arquitectura, BD, wireframes)
Fase 3 → Implementación del Núcleo (datos, modelos IA, algoritmos)
Fase 4 → Implementación Complementaria (asistente, interfaz, integración)
Fase 5 → Evaluación y Validación (backtesting, pruebas, reporte)
```

Metodología Scrum adaptada con **sprints de ~2 semanas**.

## Plan de Sprints (Saúl - Frontend)

| Sprint | Actividad |
|---|---|
| 1 | Investigación y estado del arte |
| 2 | Análisis de requerimientos |
| 3 | Wireframes y diseño de interfaz |
| 4 | Setup del entorno frontend |
| 5 | Primeras vistas funcionales |
| 6 | Componentes visuales con datos mock |
| 7 | Visualización de resultados de optimización |
| 8 | Primera integración frontend–backend |
| 9 | Pruebas parciales y corrección de errores |
| **10** | **📋 Preparación y presentación TT1** |
| 11 | Refinamiento de interfaz (feedback TT1) |
| 12 | Módulo de seguimiento de portafolio |
| 13–14 | Asistente conversacional |
| 15 | Visualización de backtesting |
| 16 | Ajustes pantalla comparativa |
| 17 | Integración final |
| 18 | Pruebas de usabilidad y ajustes finales |
| 19 | Demo final |

## Cronograma

Agosto → Mayo (curso académico completo)

- **TT1**: evaluación en Sprint 10 (aproximadamente noviembre/diciembre)
- **TT2**: evaluación al final (abril/mayo)

## Materias relacionadas

- [[algoritmos-bioinspirados]] — Sem. 5
- [[aprendizaje-de-maquina]] — Sem. 5
- [[tecnologias-de-lenguaje-natural]] — Sem. 5 (asistente conversacional)
- [[tecnologias-para-el-desarrollo-web]] — Sem. 4 (frontend)
- [[probabilidad-y-estadistica]] — Sem. 4 (backtesting)
- [[analisis-y-diseno-de-sistemas]] — Sem. 4 (arquitectura)

## Proyectos relacionados

- [[optimizacion-cartera-ag]] — repo de prueba de AG en cartera
- [[algoritmo-genetico-evaluacion]] — repo de evaluación de AG
- [[sentimental-path-finder]] — proyecto anterior de IA/NLP

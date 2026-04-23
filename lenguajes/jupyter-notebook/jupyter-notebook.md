---
tags: [jupyter, python, notebook, ciencia-de-datos, referencia]
tipo: referencia-lenguaje
---

# Jupyter Notebook 📓

Entorno interactivo para Python. Estándar en Machine Learning, análisis de datos y proyectos de IA.

## Flujo de trabajo
```bash
jupyter notebook          # abrir en navegador
jupyter lab               # versión moderna (JupyterLab)
jupyter nbconvert --to html notebook.ipynb  # exportar
```

## Atajos de teclado esenciales
| Atajo | Acción |
|---|---|
| `Shift + Enter` | Ejecutar celda y pasar a siguiente |
| `Ctrl + Enter` | Ejecutar celda y quedarse |
| `A` / `B` | Nueva celda arriba/abajo |
| `M` / `Y` | Cambiar a Markdown/Code |
| `DD` | Eliminar celda |
| `Shift + M` | Unir celdas |

## Comandos mágicos útiles
```python
%timeit funcion()          # medir tiempo de ejecución
%matplotlib inline         # mostrar gráficas en el notebook
%%bash                     # ejecutar celda como shell
%who                       # listar variables en memoria
%load_ext autoreload       # autorecargar módulos
```

## Estructura recomendada de notebooks
```
1. Título y descripción (Markdown)
2. Imports
3. Carga de datos
4. EDA (Análisis Exploratorio)
5. Preprocesamiento
6. Modelado / Algoritmo
7. Evaluación y resultados
8. Conclusiones
```

## Proyectos en Jupyter
- [[sentimental-path-finder]]
- [[pln-expresiones-regulares]]
- [[pln-vectorizacion-documentos]]
- [[pln-documentos-similares]]
- [[pln-frases-clave-resumen]]
- [[algoritmos-distancias-ml]]
- [[listas-tuplas-python]]

## Ver también
- [[python]] — lenguaje base
- [[aprendizaje-de-maquina]] — uso principal

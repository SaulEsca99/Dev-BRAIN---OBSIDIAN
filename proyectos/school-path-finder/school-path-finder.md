---
tags: [web, html, css, javascript, campus, upiita, mapa, proyecto-github]
lenguajes: [html-css]
github: "https://github.com/SaulEsca99/SchoolPathFinder-UPIITA"
estado: completado
tipo: proyecto-academico
---

# SchoolPathFinder — UPIITA 🏫

> Sitio web informativo e interactivo del campus **UPIITA-IPN**, con mapa interactivo para orientarse dentro de la unidad. Proyecto 100% estático (HTML + CSS + JS).

---

## 🎯 Descripción

Portal web de la Unidad Profesional Interdisciplinaria en Ingeniería y Tecnologías Avanzadas (UPIITA) del IPN. Incluye:

- Información de departamentos, carreras y comunidad
- Redes sociales de la unidad
- **Mapa interactivo** del campus con búsqueda de edificios/aulas

No requiere servidor — todo corre en el navegador.

---

## 🖼️ Páginas del sitio

| Página | Descripción |
|---|---|
| Inicio | Presentación de la unidad y lema |
| Conócenos | Historia y departamentos |
| Oferta Educativa | Carreras disponibles en UPIITA |
| Comunidad | Grupos y actividades |
| Red de Género | Programas de inclusión |
| Redes Sociales | Cards de redes con métricas |
| Mapa Interactivo | Campus con filtros por categoría |

---

## 🚀 Stack

| Capa | Tecnología |
|---|---|
| Estructura | HTML5 semántico |
| Estilos | CSS3 (Flexbox, Grid, media queries) |
| Interactividad | JavaScript vanilla |
| Iconos | Font Awesome |

**Sin frameworks, sin dependencias externas.**

---

## ⚙️ Lógica JavaScript

```javascript
// 1. Activación de categorías del mapa
document.querySelectorAll('.category-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.category-btn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    filterBuildings(btn.dataset.category);
  });
});

// 2. Simulación de búsqueda de aulas
function performSearch(query) {
  const results = aulaIndex.filter(a => 
    a.nombre.toLowerCase().includes(query.toLowerCase())
  );
  highlightBuilding(results[0]);
}

// 3. Controles de mapa: zoom in, zoom out, centrar
document.querySelector('.zoom-in').addEventListener('click', () => zoomMap(1.2));
document.querySelector('.zoom-out').addEventListener('click', () => zoomMap(0.8));
```

---

## 🎨 Componentes de UI

| Componente | Descripción |
|---|---|
| `.main-header` | Encabezado con nombre de la unidad |
| `.primary-nav` | Barra de navegación con botones activos |
| `.department-card` | Tarjetas de departamentos |
| `.career-card` | Tarjetas de carreras educativas |
| `.social-card` | Cards de redes sociales con métricas |
| Mapa + `.map-control-btn` | Zoom, centrar, filtros por categoría |

**Responsive**: media queries para móvil — nav apilada, grid a 1 columna.

---

## 🚀 Cómo ejecutar

```bash
# Simplemente abrir en el navegador:
SchoolPathFinder-main/ProyectoED1/Index.html
```

No requiere instalación ni servidor.

---

## 🔮 Mejoras futuras planteadas

1. Zoom y scroll reales en el mapa (CSS transforms + JS)
2. Búsqueda de aulas con índice (A1-xxx → ubicación exacta)
3. Integración de horarios de clases y laboratorios
4. Menú hamburguesa para móvil

---

## 🔗 Relacionado

- [[algoritmos-busqueda-bfs-dfs]] — el pathfinding real usaría BFS/Dijkstra
- [[html-css]] — tecnología base
- [[tecnologias-para-el-desarrollo-web]] — Sem. 4

## 📍 Repositorio
[github.com/SaulEsca99/SchoolPathFinder-UPIITA](https://github.com/SaulEsca99/SchoolPathFinder-UPIITA) · HTML + CSS + JS · Estático

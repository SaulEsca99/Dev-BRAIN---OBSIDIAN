---
tags: [html, css, javascript, web, frontend, referencia]
tipo: referencia-lenguaje
---

# HTML & CSS 🌐

Lenguajes base de la web. HTML estructura el contenido, CSS lo estiliza.

## HTML esencial
```html
<!DOCTYPE html>
<html lang="es">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Título</title>
</head>
<body>
  <header>...</header>
  <main>
    <section>...</section>
  </main>
  <footer>...</footer>
</body>
</html>
```

## CSS moderno
```css
/* Variables CSS */
:root {
  --color-primario: #3b82f6;
}

/* Flexbox */
.contenedor {
  display: flex;
  gap: 1rem;
  align-items: center;
}

/* Grid */
.cuadricula {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
}

/* Media queries */
@media (max-width: 768px) { ... }
```

## Proyectos en HTML/CSS
- [[alfa-ia-plataforma-web]]
- [[school-path-finder]]
- [[cuestionario]]

## Paso siguiente
- → [[typescript]] para interactividad avanzada
- → [[react]] para componentes reutilizables

## Materias relacionadas
- [[tecnologias-para-el-desarrollo-web]] — Sem. 4

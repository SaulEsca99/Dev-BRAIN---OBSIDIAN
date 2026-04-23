---
tags: [indice, proyectos, github]
tipo: indice
---

# 📂 Índice de Proyectos

> Vista dinámica de todos los proyectos de GitHub en la bóveda con su estado y tecnologías.

---

## 🔥 Proyectos activos

```dataview
TABLE github, lenguajes, ultima-actualizacion AS "Última actualización"
FROM "proyectos"
WHERE estado = "activo"
SORT ultima-actualizacion DESC
```

---

## ✅ Proyectos completados

```dataview
TABLE lenguajes, tipo
FROM "proyectos"
WHERE estado = "completado"
SORT tipo ASC, file.name ASC
```

---

## 🔧 En desarrollo

```dataview
TABLE github, lenguajes
FROM "proyectos"
WHERE estado = "en-desarrollo" OR estado = "fork-activo"
```

---

## 📊 Por tecnología

### Python
```dataview
LIST
FROM "proyectos"
WHERE contains(lenguajes, "python")
SORT file.name ASC
```

### TypeScript / React
```dataview
LIST
FROM "proyectos"
WHERE contains(lenguajes, "typescript")
SORT file.name ASC
```

### HTML / CSS / JS
```dataview
LIST
FROM "proyectos"
WHERE contains(lenguajes, "html-css")
SORT file.name ASC
```

---

## 📋 Todos los proyectos

```dataview
TABLE lenguajes, estado, tipo
FROM "proyectos"
SORT tipo ASC, file.name ASC
```

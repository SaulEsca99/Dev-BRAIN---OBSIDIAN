---
tags: [react, javascript, typescript, frontend, lenguaje, referencia]
tipo: referencia-lenguaje
---

# React ⚛️

Biblioteca de JavaScript/TypeScript para construir interfaces de usuario basadas en componentes.

## Conceptos esenciales

### Componentes funcionales
```tsx
interface Props {
  nombre: string
}

export function Saludo({ nombre }: Props) {
  return <h1>Hola, {nombre}</h1>
}
```

### Hooks principales
```tsx
import { useState, useEffect, useCallback, useMemo } from 'react'

// Estado
const [count, setCount] = useState(0)

// Efectos secundarios
useEffect(() => {
  // se ejecuta al montar o cuando cambian las dependencias
  return () => { /* cleanup */ }
}, [dependencia])

// Estado derivado memoizado
const resultado = useMemo(() => calcular(datos), [datos])
```

### Estado global
- **Context API** — estado simple compartido
- **Zustand** — estado global ligero
- **Redux Toolkit** — estado complejo

## Ecosistema
| Herramienta | Uso |
|---|---|
| Next.js | SSR/SSG con React |
| React Router | Navegación SPA |
| Tailwind CSS | Estilos utilitarios |
| shadcn/ui | Componentes accesibles |
| React Query / TanStack | Fetching de datos |

## Proyectos relacionados
- [[linkia]]
- [[donamed]]

## Materias relacionadas
- [[tecnologias-para-el-desarrollo-web]] — Sem. 4
- → [[typescript]] para tipado en React

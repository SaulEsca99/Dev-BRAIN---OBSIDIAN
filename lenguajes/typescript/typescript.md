---
tags: [typescript, javascript, lenguaje, web, referencia]
tipo: referencia-lenguaje
---

# TypeScript

Lenguaje de programación tipado sobre JavaScript. Usado en proyectos web y fullstack modernos.

## Conceptos clave
```typescript
// Tipos básicos
let nombre: string = "Saúl"
let edad: number = 22
let activo: boolean = true

// Interfaces
interface Usuario {
  id: number
  nombre: string
  email?: string  // opcional
}

// Tipos genéricos
function identidad<T>(arg: T): T {
  return arg
}

// Tipos de utilidad
type Parcial = Partial<Usuario>  // todos opcionales
type Solo = Pick<Usuario, 'id' | 'nombre'>
```

## Ecosistema
| Herramienta | Uso |
|---|---|
| Next.js | Framework fullstack React |
| React | Biblioteca UI |
| Drizzle ORM | ORM para bases de datos |
| Better Auth | Autenticación |
| Vite | Bundler rápido |
| Zod | Validación de esquemas |

## Proyectos en TypeScript
- [[linkia]] — proyecto más reciente
- [[donamed]] — plataforma médica
- [[dona-med-mockup-2]] — prototipo UI
- [[cuestionario21]] — cuestionario web

## Materias relacionadas
- [[tecnologias-para-el-desarrollo-web]] — Sem. 4
- → Ver [[react]] para componentes UI

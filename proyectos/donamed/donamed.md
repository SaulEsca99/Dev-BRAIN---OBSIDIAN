---
tags: [web, typescript, nextjs, salud, hexagonal, proyecto-github, fork]
lenguajes: [typescript, react]
github: "https://github.com/SaulEsca99/Donamed"
deploy: "https://donamed-ten.vercel.app"
estado: fork-activo
creado: 2026-01-19
fork-de: "JavierVargasIPN2018/donamed"
colaboradores: ["Javier Vargas", "Saúl Escamilla", "Edwin Astudillo"]
tipo: proyecto-colaborativo
---

# Donamed 🏥

> Plataforma web de gestión médica con arquitectura hexagonal. Fork colaborativo sobre el que se desarrolló trabajo propio.

🌐 **Deploy activo**: [donamed-ten.vercel.app](https://donamed-ten.vercel.app)

---

## 🎯 Propósito

Sistema web para gestión de donaciones médicas / registro de pacientes. Proyecto de colaboración académica en ESCOM-IPN.

---

## 👥 Equipo

| Colaborador | GitHub |
|:------------|:-------|
| Javier Vargas (autor original) | [JavierVargasIPN2018](https://github.com/JavierVargasIPN2018) |
| **Saúl Escamilla** (tú) | [SaulEsca99](https://github.com/SaulEsca99) |
| Edwin Astudillo | [EdwinUrielAstudillo](https://github.com/EdwinUrielAstudillo) |

---

## 🚀 Stack tecnológico

> [!note] Stack compartido con Linkia
> Donamed y [[linkia]] comparten el mismo stack base. Trabajar en Donamed te dio experiencia directa que luego aplicaste en Linkia.

| Capa | Tecnología |
|:-----|:----------|
| Framework | Next.js (App Router) |
| Lenguaje | [[typescript]] |
| UI | React + shadcn/ui + Radix UI |
| Estilos | Tailwind CSS |
| Base de datos | PostgreSQL + Drizzle ORM |
| Auth | Better Auth |
| Infraestructura | Docker Compose |
| Deploy | Vercel |

---

## 📁 Estructura del proyecto

```text title:"Estructura Donamed"
Donamed/
├── src/
│   ├── app/                   # Next.js App Router
│   │   ├── (routes)/          # Páginas por dominio
│   │   └── api/               # Route handlers
│   ├── client/
│   │   └── components/
│   │       ├── ui/            # shadcn/ui base
│   │       └── (dominio)/     # Componentes por feature
│   └── server/
│       └── modules/           # Módulos de dominio (arquitectura hexagonal)
│
├── docs/                      # Documentación técnica
├── docker-compose.yml
├── drizzle.config.ts
└── .env.example
```

---

## 🛠️ Arquitectura hexagonal

El proyecto usa **arquitectura hexagonal** (Ports & Adapters):

```text title:"Arquitectura Hexagonal"
      ┌─────────────────────┐
      │      UI (React)      │
      └──────────┬───────────┘
                 │
      ┌──────────▼───────────┐
      │  Application Layer   │  ← casos de uso
      └──────────┬───────────┘
                 │
      ┌──────────▼───────────┐
      │    Domain Modules    │  ← lógica de negocio pura
      └──────────┬───────────┘
                 │
      ┌──────────▼───────────┐
      │ Infrastructure       │  ← Drizzle ORM, Better Auth
      └─────────────────────┘
```

> [!tip] Por qué importa aprenderla
> Esta arquitectura es estándar en proyectos profesionales. Desacopla la lógica de negocio de los frameworks, facilitando testing y mantenimiento. Ver [[ingenieria-de-software-sistemas-inteligentes]].

---

## 🚀 Cómo levantar el proyecto

```bash title:"Setup Donamed"
# 1. Clonar fork
git clone https://github.com/SaulEsca99/Donamed.git
cd Donamed

# 2. Instalar dependencias
pnpm install

# 3. Variables de entorno
cp .env.example .env.local

# 4. Levantar base de datos
docker compose up -d

# 5. Migraciones
pnpm db:migrate

# 6. Desarrollo
pnpm dev  # → http://localhost:3000
```

---

## 📚 Qué aprendí en este proyecto

- Arquitectura hexagonal en un proyecto real
- Stack Next.js + Drizzle ORM + Better Auth completo
- Flujo de work en equipo con GitHub (forks, PRs)
- Deploy en Vercel con variables de entorno

---

## 🔗 Relacionado

- [[linkia]] — proyecto propio posterior con el mismo stack
- [[dona-med-mockup-2]] — prototipo UI de Donamed
- [[typescript]] — lenguaje principal
- [[react]] — UI
- [[bases-de-datos]] — Drizzle ORM (Sem. 3)
- [[analisis-y-diseno-de-sistemas]] — arquitectura (Sem. 4)

## 📍 Repositorio

[github.com/SaulEsca99/Donamed](https://github.com/SaulEsca99/Donamed) · Fork de JavierVargasIPN2018 · TypeScript

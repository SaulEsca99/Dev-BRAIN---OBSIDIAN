---
tags: [web, typescript, nextjs, ia, openai, plataforma-empleo, proyecto-github]
lenguajes: [typescript, react]
github: "https://github.com/SaulEsca99/Linkia"
estado: activo
creado: 2026-04-14
ultima-actualizacion: 2026-04-16
tipo: proyecto-personal
---

# Linkia 🔗✨

> **Tu copiloto inteligente para encontrar trabajo en México y LATAM.**

Plataforma web impulsada por IA que analiza tu CV, encuentra vacantes compatibles y genera una versión adaptada para cada oferta — todo en minutos.

---

## 🎯 Propósito

El problema que resuelve: adaptar tu CV a cada oferta de trabajo es lento y tedioso. Linkia lo automatiza usando GPT-4o para:
1. Analizar el CV subido en PDF
2. Buscar vacantes compatibles (scraping con Cheerio)
3. Generar un CV adaptado para cada oferta específica

---

## 🚀 Stack tecnológico

| Capa | Tecnología | Versión |
|---|---|---|
| Framework | Next.js | 16.0.7 |
| Lenguaje | [[typescript]] | ^5 |
| UI | React + shadcn/ui + Radix UI | 19.2.0 |
| Estilos | Tailwind CSS | v4 |
| Base de datos | PostgreSQL + Drizzle ORM | ^0.45.0 |
| Auth | Better Auth | ^1.4.6 |
| IA | OpenAI GPT-4o + Google Genai | ^4.80.0 |
| Scraping | Cheerio | ^1.2.0 |
| PDF | pdf-parse | ^1.1.1 |
| Estado global | Zustand | ^5.0.9 |
| Fetching | TanStack Query | ^5.90.16 |
| Formularios | TanStack Form | ^1.29.0 |
| Validación | Zod | ^4.1.13 |
| Gráficas | Recharts | 2.15.4 |
| Infraestructura | Docker Compose | — |

---

## 📁 Estructura del proyecto

```
src/
├── app/                         # Next.js App Router
│   ├── (routes)/
│   │   ├── (landing)/           # Página principal pública
│   │   ├── (auth)/              # sign-in, sign-up
│   │   └── dashboard/           # App principal (autenticado)
│   └── api/                     # Route handlers (API)
│
├── client/
│   └── components/
│       ├── landing/             # Componentes de la landing page
│       ├── dashboard/           # Sidebar, MobileNav, layout
│       └── ui/                  # shadcn/ui components base
│
└── server/
    └── modules/                 # Arquitectura hexagonal por dominio
        ├── cv/                  # Análisis de CV con OpenAI
        ├── identity/            # Autenticación con Better Auth
        ├── jobs/                # Schema y lógica de vacantes
        └── match/               # Schema y lógica de matches CV↔vacante
```

---

## ⚙️ Flujo principal

```
Usuario sube PDF de CV
        ↓
pdf-parse extrae el texto
        ↓
GPT-4o analiza habilidades, experiencia, stack
        ↓
Cheerio scrape vacantes de OCC/Computrabajo
        ↓
IA calcula match CV ↔ vacante
        ↓
Dashboard muestra vacantes ordenadas por compatibilidad
        ↓
Usuario selecciona vacante → IA genera CV adaptado
```

---

## 🛠️ Cómo levantar el proyecto

```bash
# 1. Instalar dependencias
pnpm install

# 2. Copiar variables de entorno
cp .env.example .env.local
# Edita .env.local con tus credenciales

# 3. Levantar base de datos (Docker)
docker compose up -d

# 4. Correr migraciones
pnpm db:migrate

# 5. Iniciar servidor de desarrollo
pnpm dev
# → http://localhost:3000
```

### Variables de entorno clave

```env
DATABASE_URL=postgresql://linkia:password@localhost:5432/linkia-db
BETTER_AUTH_SECRET=tu_secret_aqui
OPENAI_API_KEY=sk-proj-...
```

### Comandos disponibles

```bash
pnpm dev           # Servidor de desarrollo
pnpm build         # Build de producción
pnpm db:generate   # Generar migraciones Drizzle
pnpm db:migrate    # Ejecutar migraciones
pnpm db:push       # Push directo a DB
pnpm db:studio     # Drizzle Studio (UI de la BD)
```

---

## 📐 Arquitectura

Sigue una **arquitectura hexagonal** (también llamada Ports & Adapters):
- Los módulos de `server/` son independientes del framework
- La UI en `client/` solo consume desde la capa de aplicación
- Facilita pruebas unitarias y reutilización de lógica

> [!tip] Por qué es importante aprenderla
> Esta arquitectura es estándar en proyectos de producción. Linkia es una referencia práctica real de `[[analisis-y-diseno-de-sistemas]]`.

---

## 🎓 Conceptos aplicados

- **IA generativa** (GPT-4o) para análisis y generación de texto → [[aprendizaje-de-maquina]]
- **Web scraping** con Cheerio — extracción de datos estructurados de HTML
- **Arquitectura hexagonal** — diseño de software desacoplado → [[ingenieria-de-software-sistemas-inteligentes]]
- **ORM relacional** con Drizzle → [[bases-de-datos]]
- **Autenticación** JWT con Better Auth

---

## 🔗 Relacionado

- [[donamed]] — proyecto anterior con stack similar (fork base)
- [[typescript]] — lenguaje principal
- [[react]] — librería UI
- [[tecnologias-para-el-desarrollo-web]] — Sem. 4

## 📍 Repositorio

[github.com/SaulEsca99/Linkia](https://github.com/SaulEsca99/Linkia) ⭐ 1

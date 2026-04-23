# DEV BRAIN — Bóveda de Conocimiento Personal
## Ingeniería en Inteligencia Artificial | ESCOM - IPN

---

## ¿Qué es esta bóveda?

Esta es la bóveda de conocimiento personal (PKM) de **Saúl Escamilla Lazcano**, estudiante de Ingeniería en Inteligencia Artificial en la ESCOM (IPN). Sirve como sistema central de aprendizaje, organización de proyectos y gestión del conocimiento a lo largo de la carrera.

---

## Reglas de formato (SIEMPRE aplicar)

1. **Todo en Markdown** — cada nota es un archivo `.md`
2. **Frontmatter YAML obligatorio** en toda nota nueva:
   ```yaml
   ---
   tags: [tema1, tema2]
   fecha: YYYY-MM-DD
   ---
   ```
3. **Enlaces internos** con formato `[[Nombre de nota]]` — nunca URLs absolutas para notas de la bóveda
4. **Nombres de archivo**: minúsculas, guiones, español — ejemplo: `redes-neuronales-clase-3.md`
5. **Fórmulas matemáticas**: LaTeX inline `$formula$` y bloque `$$formula$$`
6. **Código**: siempre con bloque y lenguaje especificado ` ```python `
7. **Un solo `# H1`** por nota — el título de la nota
8. **Callouts** para información importante: `> [!important]`, `> [!tip]`, `> [!warning]`

---

## Estructura de la bóveda

```
DEV BRAIN/
├── CLAUDE.md                    ← Este archivo
│
├── proyectos/                   ← Una CARPETA por repositorio de GitHub
│   ├── tsp-tw-mexico/
│   │   ├── tsp-tw-mexico.md     ← nota principal del proyecto
│   │   └── (notas de avance, capturas, etc.)
│   └── ... (24 proyectos)
│
├── cursos/
│   ├── universidad/
│   │   ├── semestre-1/
│   │   │   ├── calculo/
│   │   │   │   ├── calculo.md   ← nota principal de la materia
│   │   │   │   └── clase-1.md  ← apuntes van aquí
│   │   │   └── ... (6 materias/carpetas)
│   │   ├── semestre-2/ (6 carpetas)
│   │   ├── semestre-3/ (6 carpetas)
│   │   ├── semestre-4/ (6 carpetas)
│   │   ├── semestre-5/ (6 carpetas — núcleo de IA)
│   │   ├── semestre-6/ (4 carpetas)
│   │   ├── semestre-7/ (3 carpetas — incluye TT1)
│   │   └── semestre-8/ (3 carpetas — incluye TT2)
│   └── externos/
│       ├── cs50-harvard/
│       │   ├── cs50-harvard.md  ← índice del curso
│       │   └── semana-1-c.md   ← apuntes por semana
│       └── cisco-packet-tracer/
│           └── cisco-packet-tracer.md
│
├── lenguajes/                   ← Una CARPETA por lenguaje
│   ├── python/
│   │   ├── python.md            ← referencia y cheatsheet
│   │   └── (apuntes avanzados de Python)
│   ├── typescript/
│   ├── react/
│   ├── jupyter-notebook/
│   └── html-css/
│
├── investigacion/               ← Conceptos profundos y hallazgos
├── recursos/
│   └── protocolos/
│       └── Protocolo_tt_ELS_MVP.pdf
├── notas-diarias/
├── personas/
└── entrada/                     ← INBOX: aquí sueltas tus apuntes sin procesar
```

---

## GitHub integrado

Cuenta de GitHub: **SaulEsca99** — [github.com/SaulEsca99](https://github.com/SaulEsca99)

Los proyectos están documentados en `proyectos/`. Cada nota incluye tecnologías, funcionalidad y enlaces a materias relacionadas.

---

## Trabajo Terminal

- **TT1**: [[trabajo-terminal-I]] → `cursos/universidad/semestre-7/trabajo-terminal-I.md`
- **TT2**: [[trabajo-terminal-II]] → `cursos/universidad/semestre-8/trabajo-terminal-II.md`
- **Protocolo**: `recursos/protocolos/Protocolo_tt_ELS_MVP.pdf`
- **Título**: *Optimización de Carteras de Inversión Mediante Algoritmos Bioinspirados e IA*

---

## Skill: Organizar Apuntes (📥 INBOX)

**Cómo usar el inbox:**
1. Guarda tus apuntes (como quieras, sin preocuparte por el formato) en `entrada/`
2. Dile al agente: **"ya te subí mis apuntes, organízalos"**
3. El agente procesa cada archivo: mejora formato, añade frontmatter, enlaces, mueve a la carpeta correcta

**La skill está en**: `.claude/skills/organizar-apuntes/SKILL.md`

---

## Skills de Obsidian instaladas

`.claude/skills/` contiene:
- `obsidian-markdown/` — sintaxis específica de Obsidian
- `obsidian-bases/` — bases de datos de notas
- `json-canvas/` — canvases visuales
- `obsidian-cli/` — herramientas CLI
- `defuddle/` — extracción de contenido web
- `organizar-apuntes/` — skill personalizada para el inbox
- `obsidian-plugins/` ⭐ — **plugins instalados y cómo usarlos al crear notas**

> [!important] Plugins activos en la bóveda
> Al crear o mejorar notas, consultar `.claude/skills/obsidian-plugins/SKILL.md` para aplicar:
> - **Code Styler**: añadir `title:"..."` a bloques de código
> - **Dataview**: queries en índices de materias y proyectos
> - **Numerals**: bloques `math` para cálculos
> - **Tasks**: tareas con fechas en notas de TT y proyectos activos
> - **Advanced Tables**: alineación explícita en todas las tablas

---

## Comandos útiles para el agente

```bash
# Ver estructura
find . -not -path './.obsidian/*' -not -path './.claude/*' | sort

# Ver proyectos documentados
ls proyectos/

# Ver materias por semestre
ls cursos/universidad/semestre-5/

# Ver apuntes sin procesar
ls entrada/
```

---

## Notas de codificación para el agente

- **Dueño de la bóveda**: Saúl Escamilla Lazcano (SaulEsca99)
- **Carrera**: Ingeniería en Inteligencia Artificial — ESCOM, IPN
- **Semestre actual**: inferir del contexto
- **Idioma de las notas**: Español (con términos técnicos en inglés cuando aplique)
- **Proyecto de TT**: Optimización de Carteras — GA + PSO + DE + LSTM

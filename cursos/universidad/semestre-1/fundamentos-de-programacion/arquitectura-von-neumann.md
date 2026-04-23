---
tags: [arquitectura, computadoras, hardware, fundamentos, von-neumann]
fecha: 2025-07-11
nivel: básico
fuente: "Programacion Brain / 01-FUNDAMENTOS"
---

# Arquitectura de Von Neumann

> Diseño conceptual propuesto por John von Neumann en 1945 que define la estructura de las computadoras modernas mediante el concepto de **programa almacenado**.

---

## Componentes Principales

### 1. CPU (Unidad Central de Procesamiento)

#### 1.1 ALU (Unidad Aritmético-Lógica)
- Operaciones aritméticas: `+`, `-`, `×`, `÷`
- Operaciones lógicas: `AND`, `OR`, `NOT`, `XOR`
- Comparaciones: `>`, `<`, `=`
- Desplazamiento de bits

#### 1.2 UC (Unidad de Control)
- Interpreta instrucciones
- Genera señales de control
- Gestiona el ciclo [[fetch-decode-execute]]
- Controla flujo de datos

### 2. Memoria Principal
- Almacena programas **y** datos (programa almacenado)
- Organizada en celdas numeradas
- Acceso aleatorio (RAM)
- Generalmente volátil

### 3. Unidades de E/S
- **Entrada**: Teclado, ratón, sensores
- **Salida**: Monitor, impresora, actuadores

### 4. Buses del Sistema

```
CPU ←→ [Bus de Datos]       ←→ Memoria
CPU →  [Bus de Direcciones] →  Memoria
CPU ←→ [Bus de Control]     ←→ Memoria
```

---

## Ciclo de Instrucción (Fetch → Decode → Execute)

### Fetch (Búsqueda)
1. `PC` apunta a la dirección de la instrucción
2. Leer instrucción de memoria
3. Cargar en `IR` (Instruction Register)
4. Incrementar `PC`

### Decode (Decodificación)
1. Interpretar el código de operación (opcode)
2. Identificar operandos
3. Determinar qué acciones realizar

### Execute (Ejecución)
1. Realizar las operaciones (ALU u otras)
2. Acceder a memoria si es necesario
3. Actualizar registros
4. Almacenar resultados

---

## Registros Fundamentales

| Registro | Sigla | Función |
|---|---|---|
| Contador de Programa | PC | Dirección de la próxima instrucción |
| Registro de Instrucción | IR | Instrucción actual en ejecución |
| Registro Dirección Memoria | MAR | Dirección a la que se quiere acceder |
| Registro Datos Memoria | MDR | Datos leídos o escritos en memoria |
| Acumulador | AC | Operaciones aritméticas |

---

## Principios Fundamentales

### 1. Programa Almacenado

> [!important] Concepto revolucionario
> Las instrucciones se almacenan en memoria **junto con los datos**. Esto permite programas modificables y computadoras de propósito general.

### 2. Ejecución Secuencial
- Instrucciones ejecutadas una tras otra
- Los saltos (jumps) alteran el flujo normal
- Base del control de programa

### 3. Arquitectura de Palabra Única
- Instrucciones y datos comparten la misma memoria
- El mismo bus se usa para ambos → simplicidad vs. rendimiento

---

## Ventajas y Limitaciones

### ✅ Ventajas
1. **Simplicidad** — diseño claro y comprensible
2. **Flexibilidad** — propósito general
3. **Modificabilidad** — los programas son datos que se pueden modificar
4. **Economía** — uso eficiente de la memoria

### ❌ Cuello de Botella de Von Neumann

> [!warning] Limitación principal
> El bus compartido entre CPU y memoria limita la velocidad: la CPU debe esperar a que lleguen las instrucciones o datos de memoria, creando un embotellamiento.

Otras limitaciones:
- Dificultad para procesamiento paralelo
- Vulnerabilidad a sobrescritura de código
- Latencia en acceso a memoria

---

## Evoluciones Modernas

### Memoria Caché
- Reduce accesos a memoria principal
- Niveles: L1 (más rápida) → L2 → L3 (más grande)
- Principio de localidad

### Arquitectura Harvard Modificada
- Separa buses de instrucciones y datos en caché
- Memoria principal sigue siendo unificada

### Pipeline

```
Instrucción 1: [Fetch][Decode][Execute]
Instrucción 2:         [Fetch][Decode][Execute]
Instrucción 3:                 [Fetch][Decode][Execute]
```
Varias instrucciones en distintas etapas al mismo tiempo.

### Procesamiento Paralelo
- Múltiples cores
- SIMD / MIMD
- Computación distribuida

---

## Referencias

- Von Neumann, J. (1945). *First Draft of a Report on the EDVAC*
- Tanenbaum, A. S. *Organización de Computadoras*
- Patterson & Hennessy. *Computer Organization and Design*

## Relacionado

- [[computadora]] — concepto base de computadora
- [[fetch-decode-execute]] — ciclo de instrucción detallado
- [[fundamentos-de-programacion]] — Sem. 1
- [[teoria-de-la-computacion]] — Sem. 5

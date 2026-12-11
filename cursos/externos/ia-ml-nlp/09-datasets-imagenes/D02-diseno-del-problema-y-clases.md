---
tags: [datasets, diseno-experimental, microexpresiones, clases, tamano-muestral, etica, IPN]
area: datasets-imagenes
tema: "Diseño del problema: qué clases, cuántos datos y con qué permisos"
subtemas: [taxonomia-de-clases, microexpresiones, datasets-publicos, tamano-muestral, intervalo-de-confianza, etica-y-privacidad, ficha-del-dataset]
related: ["[[D01-que-es-un-dataset-de-imagenes]]", "[[D03-captura-y-etiquetado]]", "[[B05-estadistica]]", "[[B13-metricas]]", "[[03-ciclo-de-vida-del-dato]]"]
created: 2026-12-11
fecha: 2026-12-11
---

# Diseño del problema: qué clases, cuántos datos y con qué permisos

> Antes de fotografiar a una sola persona hay que decidir qué quieres que la red distinga. Un dataset mal diseñado no se arregla con una red mejor: las clases ambiguas, las muestras insuficientes o la falta de consentimiento se arrastran hasta el resultado final. Esta nota convierte la idea vaga "quiero detectar microexpresiones" en un diseño concreto y defendible.

---

## 1. Primero la pregunta, después los datos

Todo dataset responde una pregunta. Antes de escribir una línea de código, contesta por escrito:

1. **¿Qué predice la red?** (una emoción, la presencia de un movimiento facial, un nivel de intensidad…)
2. **¿Qué recibe como entrada?** (una foto, un cuadro recortado, una secuencia de cuadros, el flujo óptico entre dos cuadros)
3. **¿Quién y dónde la usará?** (laboratorio con cámara controlada, o cualquier persona con webcam)
4. **¿Qué error es más grave?** (confundir "enojo" con "feliz" ¿cuesta lo mismo que confundir "neutral" con "sorpresa"?)

La respuesta a (3) fija la **distribución objetivo**: tu dataset debe parecerse a las condiciones reales de uso. Un modelo entrenado con rostros frontales bajo luz de laboratorio falla con una webcam de sala; no es un defecto de la red, es un defecto del diseño.

---

## 2. Macroexpresión vs. microexpresión

La diferencia no es de gustos, cambia **todo** el diseño del dataset:

| Característica | Macroexpresión | Microexpresión |
|:---------------|:---------------|:---------------|
| Duración | Aproximadamente de 0.5 a 4 s | Típicamente menos de 0.5 s (varias decenas a pocos cientos de milisegundos) |
| Intensidad | Alta, visible a simple vista | Muy baja, localizada en pocos músculos |
| Control voluntario | Sí (puede fingirse) | Involuntaria, aparece al *intentar ocultar* una emoción |
| Qué se necesita capturar | Una foto suele bastar | **Video de alta velocidad** y análisis de *movimiento* |
| Etiquetado | Una persona común puede hacerlo | Requiere codificadores entrenados |

> [!important] Consecuencia práctica
> Una microexpresión **no se puede posar**. Si le pides a una persona que "haga una microexpresión de enojo", obtienes una macroexpresión actuada muy corta, no una microexpresión real. Los datasets serios *inducen* la emoción (por ejemplo con videos emotivos) mientras se pide al participante que mantenga la cara neutra, y luego registran los movimientos faciales involuntarios que aparecen. Más detalle en [[D03-captura-y-etiquetado]].

Si tu proyecto solo tiene fotos fijas, lo honesto es decir que clasificas **expresiones faciales** (macro) y no microexpresiones. Una sola imagen no contiene el movimiento que *define* a una microexpresión.

---

## 3. Diseñar la taxonomía de clases

Las clases son el vocabulario de la red. Reglas para elegirlas:

**Regla 1 — Mutuamente excluyentes y colectivamente exhaustivas.** Cada muestra debe caer en una sola clase. Si una muestra puede ser "feliz" y "sorpresa" a la vez, necesitas multietiqueta (otro problema) o una clase nueva.

**Regla 2 — Pocas y bien separadas es mejor que muchas y confusas.** Cada clase extra aumenta la cantidad de datos necesaria y los errores de etiquetado. Muchos datasets de microexpresiones colapsan a 3 clases (*positiva, negativa, sorpresa*) precisamente porque las categorías finas casi no tienen ejemplos.

**Regla 3 — Decide qué hacer con lo ambiguo.** Casi siempre hace falta una clase *otro / neutral / indefinido*. Sin ella, la red se ve forzada a inventar una emoción cuando no hay ninguna.

**Regla 4 — Define cada clase por escrito.** Un manual de etiquetado de media página ("*enojo*: cejas bajas y juntas, tensión en los labios…") reduce discrepancias entre quienes etiquetan ([[D03-captura-y-etiquetado]]).

### Alternativa objetiva: etiquetar movimientos, no emociones

El sistema **FACS** (*Facial Action Coding System*) describe la cara como combinaciones de **Unidades de Acción (AUs)**: por ejemplo, *AU12* = jalar las comisuras de los labios hacia arriba. Etiquetar AUs es más objetivo que etiquetar emociones (describe *qué se mueve*, no *qué se siente*), y la emoción se infiere después con reglas. Varios datasets de microexpresiones incluyen ambas anotaciones.

---

## 4. Datasets públicos de referencia

Conviene conocerlos por tres razones: puedes usarlos si no tienes recursos para capturar, sirven de **modelo de diseño**, y permiten comparar tu red con la literatura. Las cifras son aproximadas y de memoria: **verifícalas siempre en el artículo original** antes de citarlas.

| Dataset | Tipo | Captura (aprox.) | Notas de diseño |
|:--------|:-----|:-----------------|:----------------|
| **CASME II** | Micro | ~200 cuadros/s | Participantes con rostro neutro mientras ven videos emotivos; clips con *onset / apex / offset* y AUs anotadas |
| **SAMM** | Micro | ~200 cuadros/s | Más diversidad de edad y etnia entre participantes; anotación con AUs |
| **SMIC** | Micro | ~100 cuadros/s (versión de alta velocidad) | Clases gruesas: positiva / negativa / sorpresa |
| **CAS(ME)²** | Macro y micro | ~30 cuadros/s | Videos largos donde aparecen ambas, útil para *detectar cuándo ocurre* |
| **FER2013** | Macro (fotos) | Fotos $48\times48$ | Miles de imágenes recolectadas de internet; etiquetas ruidosas |

Observa una constante: **pocos sujetos** (decenas) y **pocas muestras por clase** (decenas o cientos). Eso condiciona todo lo demás: por eso en [[D04-particion-de-datos]] se usa *leave-one-subject-out* y en [[D06-desbalance-y-aumento-de-datos]] se ataca el desbalance.

---

## 5. ¿Cuántos datos necesitas?

No hay un número mágico, pero sí dos formas de razonar con rigor.

### 5.1 Desde la precisión de la evaluación

Aunque tu red fuera perfecta, un conjunto de prueba pequeño da una medición **incierta**. Si evalúas $n$ muestras independientes y aciertas una proporción $\hat p$, el error estándar es $\sqrt{\hat p(1-\hat p)/n}$ y un intervalo de confianza aproximado al 95 % es

$$
\hat p \;\pm\; 1.96\,\sqrt{\frac{\hat p\,(1-\hat p)}{n}}
$$

**Ejemplo a mano.** Con $n=100$ imágenes de prueba y $\hat p = 0.80$:

$$
1.96\sqrt{\frac{0.80\cdot 0.20}{100}} = 1.96\cdot\sqrt{0.0016} = 1.96\cdot 0.04 = 0.0784
$$

La exactitud verdadera está entre ≈ 72 % y ≈ 88 %. Si comparas dos redes que difieren en 3 puntos con ese conjunto de prueba, **no puedes concluir que una sea mejor**: la diferencia está dentro del ruido.

Para fijar de antemano el tamaño de prueba necesario con margen de error $e$ (peor caso $p=0.5$):

$$
n \;\ge\; \frac{z^{2}\,p(1-p)}{e^{2}}
\qquad\Rightarrow\qquad
n \ge \frac{1.96^{2}\cdot 0.25}{0.05^{2}} = \frac{0.9604}{0.0025} \approx 385
$$

Para un margen de ±5 % necesitas unas **385 muestras de prueba independientes**. "Independientes" es la palabra clave: 385 fotogramas del mismo video *no* son 385 muestras independientes (ver [[D04-particion-de-datos]]).

### 5.2 Desde la complejidad del modelo

Una red con muchos parámetros y pocos datos **memoriza**. Reglas prácticas (orientativas, no leyes):

- Con pocos datos: red pequeña, regularización fuerte, o **transferencia de aprendizaje** desde una red preentrenada ([[B18-cnn]]).
- Más importante que el número de imágenes es el número de **sujetos distintos**: 30 personas con 100 fotos cada una enseñan mucho menos sobre "expresión" que 300 personas con 10 fotos, porque la red aprende a reconocer a la persona.
- Las **curvas de aprendizaje** (entrenar con 25 %, 50 %, 75 %, 100 % de los datos y graficar el desempeño en validación) te dicen empíricamente si más datos ayudarían: si la curva ya es plana, no.

```python title:"tamano_de_prueba.py"
import math

def intervalo_95(p_hat: float, n: int) -> tuple[float, float]:
    """Intervalo de confianza aproximado (Wald) del 95 % para una proporción."""
    margen = 1.96 * math.sqrt(p_hat * (1 - p_hat) / n)
    return p_hat - margen, p_hat + margen

def n_necesario(margen: float, p: float = 0.5, z: float = 1.96) -> int:
    """Muestras de prueba necesarias para un margen de error dado."""
    return math.ceil(z**2 * p * (1 - p) / margen**2)

print("n=100, acc=0.80 ->", tuple(round(v, 3) for v in intervalo_95(0.80, 100)))
print("n=385 para ±5 %  ->", n_necesario(0.05))
print("n para ±3 %      ->", n_necesario(0.03))
for n in (50, 100, 400, 1600):
    lo, hi = intervalo_95(0.80, n)
    print(f"n={n:5d}  ancho del intervalo = {hi - lo:.3f}")
```

La última línea muestra una ley útil: para reducir el ancho del intervalo a la mitad necesitas **cuatro veces más** muestras ($\propto 1/\sqrt{n}$).

---

## 6. Variedad: ¿de qué debe variar tu dataset?

Un dataset útil varía en todo lo que variará el mundo real **excepto** en la etiqueta:

| Factor | Qué variar | Qué pasa si no varía |
|:-------|:-----------|:---------------------|
| Personas | Edad, sexo, tono de piel, rasgos, lentes, barba | La red aprende a "reconocer a Juan", no la expresión |
| Iluminación | Fuente, intensidad, dirección | La red usa el brillo como atajo |
| Fondo y cámara | Distinto fondo, resolución, distancia | Falla en cuanto cambias la cámara |
| Pose | Pequeñas rotaciones de cabeza | Falla si la cabeza se inclina |
| Sesión | Distintos días | Depende de condiciones de un solo día |

Una trampa clásica son los **atajos espurios**: si todas las fotos "feliz" se tomaron por la tarde y las "enojo" por la mañana, la red puede aprender la luz, no la cara. Por eso la etiqueta debe estar **balanceada respecto al resto de factores** durante la captura (que cada persona produzca todas las clases en las mismas condiciones).

---

## 7. Ética y privacidad: no es un trámite

El rostro es un **dato personal** (y, usado para identificar o analizar a la persona, puede considerarse dato sensible). Un dataset de rostros y emociones requiere, como mínimo:

- **Consentimiento informado y por escrito**: qué se captura, para qué se usa, cuánto tiempo se guarda, quién tendrá acceso y que puede retirarse en cualquier momento.
- **Minimización**: captura solo lo necesario; si basta recortar el rostro, no guardes el cuarto.
- **Seudonimización**: en los archivos usa códigos (`S01`, `S02`), nunca nombres; guarda la tabla código→persona en un lugar aparte y protegido.
- **Almacenamiento y acceso controlados**: no subas fotos de personas reales a un repositorio público.
- **Revisión institucional**: consulta el comité de ética o el área correspondiente de tu escuela y la normativa de protección de datos personales aplicable en tu país antes de capturar.

> [!warning] Para este módulo
> Los ejemplos y scripts de esta carpeta usan **caras sintéticas dibujadas por código** precisamente para que cualquiera pueda practicar el pipeline completo sin manejar datos de personas reales.

---

## 8. La ficha del dataset (*data card*)

Escribe un documento corto que acompañe el dataset. Si alguien más (o tú en seis meses) lo abre, debe poder entenderlo sin preguntarte. Plantilla mínima:

```markdown
# Ficha del dataset: <nombre>
- Propósito: qué predice y para quién
- Clases: lista con definición de una línea cada una
- Captura: cámara, fps, resolución, iluminación, protocolo de inducción
- Participantes: número, rangos de edad, criterios de inclusión
- Muestras: total y por clase (tabla)
- Etiquetado: quién, con qué manual, acuerdo entre anotadores (kappa)
- Particiones: cómo se dividió (por sujeto) y semilla
- Limitaciones conocidas: sesgos, qué NO representa
- Consentimiento y licencia de uso
- Versión y fecha
```

---

## Resumen

| Concepto | Idea clave |
|:---------|:-----------|
| Pregunta primero | Define qué predice la red, con qué entrada y bajo qué condiciones reales de uso |
| Micro vs macro | La microexpresión es breve, sutil e involuntaria: exige video de alta velocidad e inducción, no se puede posar |
| Taxonomía | Clases excluyentes, pocas, definidas por escrito y con una clase para lo ambiguo |
| Tamaño de prueba | El intervalo $\pm 1.96\sqrt{\hat p(1-\hat p)/n}$ limita lo que puedes concluir; ≈385 muestras *independientes* para ±5 % |
| Más sujetos > más fotos | La variedad de personas importa más que repetir fotos de las mismas |
| Ética | Consentimiento, minimización, seudonimización y revisión institucional antes de capturar |
| Ficha del dataset | Documento que describe clases, captura, particiones y limitaciones |

---

## Ejercicios

**C1.** Explica por qué un dataset de fotos fijas tomadas a personas que "posan" una emoción **no** sirve para estudiar microexpresiones, aunque tenga miles de imágenes.

**C2.** Tienes 5 clases pero dos de ellas ("miedo" y "sorpresa") se confunden constantemente entre quienes etiquetan. Menciona dos decisiones de diseño posibles (sobre la taxonomía) y el costo de cada una.

**C3.** Dos redes obtienen 81 % y 84 % de exactitud en un conjunto de prueba de 100 imágenes. ¿Puedes afirmar que la segunda es mejor? Justifica con el intervalo de confianza.

**P1.** Usa `tamano_de_prueba.py` para calcular cuántas muestras de prueba independientes necesitas para un margen de ±2 %. ¿Es realista para un dataset de microexpresiones con 26 sujetos?

**P2.** Escribe la ficha del dataset de tu propio proyecto con la plantilla de la sección 8, dejando en blanco lo que aún no sepas. ¿Qué campos descubres que no habías considerado?

---

## Ver también

- [[D01-que-es-un-dataset-de-imagenes]] — qué es una muestra y qué le exige la red
- [[D03-captura-y-etiquetado]] — cómo capturar y etiquetar con calidad
- [[B05-estadistica]] — intervalos de confianza y tamaño de muestra
- [[B13-metricas]] — métricas para evaluar lo que predices
- [[03-ciclo-de-vida-del-dato]] — recolección y sesgos de recolección

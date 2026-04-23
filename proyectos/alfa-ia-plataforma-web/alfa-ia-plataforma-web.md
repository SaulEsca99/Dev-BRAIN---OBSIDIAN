---
tags: [web, flask, python, mysql, audio, educacion, pronunciacion, proyecto-github]
lenguajes: [python, html-css]
github: "https://github.com/SaulEsca99/AlfaIA-Plataforma-Web-para-Lectura-y-Pronunciaci-n-en-Espa-ol"
estado: completado
tipo: proyecto-academico
colaboradores: ["Escamilla Lazcano Saúl", "Valencia Hernandez Kevin Guadalupe"]
---

# AlfaIA — Plataforma Web para Lectura y Pronunciación 🗣️

> Aplicación web educativa para apoyar el **aprendizaje de lectura y pronunciación en español**, con procesamiento de audio en tiempo real.

**Autores:** Saúl Escamilla Lazcano & Kevin Guadalupe Valencia Hernandez

---

## 🎯 Descripción

AlfaIA combina un backend web Flask con módulos de procesamiento de audio (FFmpeg + Python) para:

- Proponer **ejercicios interactivos** de lectura y pronunciación
- Registrar el **progreso de cada usuario** con base de datos
- Ofrecer **retroalimentación automática** basada en análisis de audio

Orientado a ser base de sistemas educativos inteligentes y asistentes de lectura en español.

---

## 🚀 Stack tecnológico

| Capa | Tecnología |
|---|---|
| Backend | Python 3.8+ + Flask |
| Base de datos | MySQL |
| Procesamiento de audio | FFmpeg + librosa |
| Templates | Jinja2 (HTML) |
| Frontend | CSS + JavaScript |

---

## 📁 Estructura del proyecto

```
AlfaIA/AlfaIA/
├── app.py                      # Punto de entrada Flask (rutas + servidor)
├── modules/
│   ├── auth.py                 # Autenticación y sesiones
│   ├── database.py             # Conexión a MySQL
│   ├── database_manager.py     # Operaciones sobre la BD
│   ├── ejercicios_lectura.py   # Lógica de ejercicios
│   ├── generador_ejercicios.py # Generación de ejercicios
│   ├── juegos_interactivos.py  # Minijuegos educativos
│   ├── procesarAudio.py        # Análisis de grabaciones del usuario ⭐
│   ├── progreso_usuario.py     # Seguimiento de avance
│   ├── retroalimentacion.py    # Generación de feedback automático
│   ├── config.py               # Configuración global
│   └── utils.py                # Funciones auxiliares
├── templates/                  # Vistas Jinja2 (login, dashboard, ejercicios...)
├── static/                     # CSS, JS, imágenes
├── uploads/                    # Audio temporal de los usuarios
└── database_structure.sql      # Script para crear la BD
```

---

## ⚙️ Flujo principal

```
Usuario graba pronunciación
         ↓
procesarAudio.py (FFmpeg + Python)
         ↓
Análisis de frecuencias / fonemas
         ↓
retroalimentacion.py genera feedback
         ↓
progreso_usuario.py registra en MySQL
```

---

## 🚀 Instalación

```bash
# 1. Clonar
git clone <repo>
cd AlfaIA-main

# 2. Instalar dependencias Python
pip install -r AlfaIA/AlfaIA/requirements.txt

# 3. Crear base de datos MySQL
mysql -u <usuario> -p < AlfaIA/AlfaIA/database_structure.sql

# 4. Configurar credenciales en modules/database.py

# 5. Verificar FFmpeg
ffmpeg -version

# 6. Ejecutar
cd AlfaIA/AlfaIA
python app.py
# → http://localhost:5000
```

---

## 🔮 Mejoras futuras planteadas

1. Comparación automática de pronunciación con audio de referencia (DTW, similitud espectral)
2. Gamificación: sistema de logros y tablas de clasificación
3. Panel docente con estadísticas por grupo
4. Deploy con Gunicorn + Nginx + Docker

---

## 🎓 Conceptos aplicados

- Desarrollo web con **Flask** (routing, plantillas Jinja2, sesiones)
- Diseño de BD relacional **MySQL** (usuarios, ejercicios, progreso, logros)
- Procesamiento de **audio digital** con FFmpeg y Python
- Arquitectura modular en Python

---

## 🔗 Relacionado

- [[procesamiento-de-senales]] — Sem. 5 (base de análisis de audio)
- [[tecnologias-de-lenguaje-natural]] — Sem. 5 (NLP + voz)
- [[reconocimiento-de-voz]] — Sem. 7 (área relacionada)
- [[python]] — Flask, librosa, FFmpeg
- [[bases-de-datos]] — MySQL (Sem. 3)

## 📍 Repositorio
[github.com/SaulEsca99/AlfaIA-Plataforma-Web...](https://github.com/SaulEsca99/AlfaIA-Plataforma-Web-para-Lectura-y-Pronunciaci-n-en-Espa-ol) · Python · Flask · MySQL

---
tags: [nlp, sentimientos, bert, flask, react, deep-learning, proyecto-github]
lenguajes: [python]
github: "https://github.com/SaulEsca99/sentiment-analysis-app"
estado: en-desarrollo
tipo: proyecto-personal
---

# Sentiment Analysis App 🎭

> Sistema de análisis de sentimientos usando **BERT** (Transformers) para clasificar opiniones en español e inglés como positivas, negativas o neutrales. Proyecto en desarrollo activo.

---

## 🎯 Descripción

Evolución del análisis de sentimientos de [[sentimental-path-finder]] hacia una **aplicación web completa** con API REST, usando modelos de Transformers (BERT) en lugar de métodos clásicos.

---

## 🚀 Stack tecnológico

| Capa | Tecnología |
|---|---|
| Backend | Python 3.9+ + Flask |
| IA | Transformers (Hugging Face) + PyTorch |
| Frontend | React (planeado) |
| Modelo | BERT (multilingüe para ES + EN) |

---

## 📋 Funcionalidades planeadas

- [ ] API REST para análisis de texto
- [ ] Análisis en tiempo real desde la web
- [ ] Procesamiento por lotes (batch)
- [ ] Dashboard interactivo con estadísticas
- [ ] Soporte multiidioma (español e inglés)
- [ ] Exportación de resultados a CSV

---

## 🔬 Arquitectura del modelo

```python
from transformers import pipeline

# BERT multilingüe para sentimiento
sentiment = pipeline(
    "sentiment-analysis",
    model="nlptown/bert-base-multilingual-uncased-sentiment"
)

result = sentiment("Este producto es increíble, lo recomiendo totalmente")
# → [{'label': '5 stars', 'score': 0.92}]
```

**¿Por qué BERT sobre VADER?**
- BERT entiende **contexto** — detecta ironía y negaciones
- Multilingüe — funciona en español sin ajuste adicional
- Estado del arte en clasificación de texto

---

## 🚀 Instalación

```bash
git clone https://github.com/SaulEsca99/sentiment-analysis-app
cd sentiment-analysis-app

# Entorno virtual
conda activate sentiment-env
# o
python -m venv venv && source venv/bin/activate

pip install -r requirements.txt
python src/main.py
```

---

## 🔗 Relacionado

- [[sentimental-path-finder]] — versión Jupyter (investigación base)
- [[tecnologias-de-lenguaje-natural]] — Sem. 5
- [[redes-neuronales-y-aprendizaje-profundo]] — Sem. 6 (BERT = Transformer)
- [[trabajo-terminal-I]] — el asistente conversacional del TT usa técnicas similares

## 📍 Repositorio
[github.com/SaulEsca99/sentiment-analysis-app](https://github.com/SaulEsca99/sentiment-analysis-app) · Python · BERT · En desarrollo

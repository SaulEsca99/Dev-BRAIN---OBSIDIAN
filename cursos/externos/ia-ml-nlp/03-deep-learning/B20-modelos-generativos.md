---
tags: [modelos-generativos, autoencoder, VAE, GAN, DCGAN, diffusion, latent-space, generacion]
area: deep-learning
tema: "Modelos Generativos: VAE, GAN y Diffusion"
subtemas: [autoencoder, VAE, espacio-latente, reparametrization-trick, GAN, discriminador, generador, DCGAN, StyleGAN, diffusion-models, DDPM]
related: [[redes-neuronales-densas], [[cnn]], [[B03-probabilidad]], [[interpretabilidad]]]
created: 2026-05-27
---

# Modelos Generativos: VAE, GAN y Diffusion

> Un modelo discriminativo aprende $P(y|\mathbf{x})$ — dada una imagen, ¿qué clase es? Un modelo generativo aprende $P(\mathbf{x})$ — ¿qué aspecto tienen las imágenes de esta distribución? Con esa comprensión puede generar muestras nuevas, comprimir datos, detectar anomalías e imaginar variaciones de ejemplos existentes.

---

## 1. Autoencoders

### Intuición

Un **autoencoder** aprende a comprimir datos a una representación compacta (el **espacio latente**) y luego reconstruirlos. La arquitectura tiene dos partes:

- **Encoder** $q_\phi$: comprime la entrada $\mathbf{x}$ a un vector latente $\mathbf{z}$ de menor dimensión
- **Decoder** $p_\theta$: reconstruye $\hat{\mathbf{x}}$ a partir de $\mathbf{z}$

La pérdida es la diferencia entre entrada y reconstrucción:

$$\mathcal{L} = \|\mathbf{x} - \hat{\mathbf{x}}\|^2$$

El cuello de botella (latent space) fuerza al modelo a aprender las representaciones más informativas del dato. Aplicaciones: compresión, eliminación de ruido (denoising autoencoder), detección de anomalías (ejemplos que se reconstruyen mal = anómalos).

**Limitación**: el espacio latente no está estructurado — no podemos muestrear nuevos puntos y esperar reconstrucciones realistas.

---

## 2. Variational Autoencoder (VAE)

### Intuición

El **VAE** resuelve el problema de estructura del espacio latente. En lugar de comprimir $\mathbf{x}$ a un punto $\mathbf{z}$, el encoder produce una **distribución** Normal sobre $\mathbf{z}$:

$$q_\phi(\mathbf{z}|\mathbf{x}) = \mathcal{N}(\boldsymbol{\mu}_\phi(\mathbf{x}),\; \text{diag}(\boldsymbol{\sigma}^2_\phi(\mathbf{x})))$$

Para generar, se muestrea $\mathbf{z} \sim q_\phi(\mathbf{z}|\mathbf{x})$ y se pasa por el decoder.

### La Función de Pérdida ELBO

La pérdida del VAE tiene dos términos:

$$\mathcal{L}_{\text{VAE}} = \underbrace{\mathbb{E}_{q_\phi}[\log p_\theta(\mathbf{x}|\mathbf{z})]}_{\text{Reconstrucción}} - \underbrace{D_{KL}(q_\phi(\mathbf{z}|\mathbf{x}) \| p(\mathbf{z}))}_{\text{Regularización latente}}$$

- **Reconstrucción**: el decoder debe reconstruir bien la entrada (como un autoencoder normal)
- **KL divergence**: el espacio latente debe parecerse a una Normal estándar $\mathcal{N}(0, I)$. Esto estructura el espacio latente — puntos cercanos corresponden a datos similares, y se puede muestrear para generar.

### Reparametrization Trick

No se puede calcular el gradiente de un muestreo estocástico $\mathbf{z} \sim \mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\sigma}^2)$. El **reparametrization trick** reescribe el muestreo como una transformación determinista de ruido externo:

$$\mathbf{z} = \boldsymbol{\mu} + \boldsymbol{\sigma} \odot \boldsymbol{\epsilon}, \quad \boldsymbol{\epsilon} \sim \mathcal{N}(0, I)$$

Ahora el gradiente puede fluir a través de $\boldsymbol{\mu}$ y $\boldsymbol{\sigma}$ — el ruido $\boldsymbol{\epsilon}$ es externo al grafo computacional.

```python
import torch
import torch.nn as nn

class VAE(nn.Module):
    def __init__(self, input_dim, latent_dim):
        super().__init__()
        # Encoder produce μ y log(σ²)
        self.encoder = nn.Sequential(nn.Linear(input_dim, 256), nn.ReLU())
        self.fc_mu   = nn.Linear(256, latent_dim)
        self.fc_log_var = nn.Linear(256, latent_dim)
        # Decoder reconstruye desde z
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 256), nn.ReLU(),
            nn.Linear(256, input_dim), nn.Sigmoid()
        )

    def encode(self, x):
        h = self.encoder(x)
        return self.fc_mu(h), self.fc_log_var(h)

    def reparametrize(self, mu, log_var):
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)        # ruido externo
        return mu + std * eps              # reparametrization trick

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        mu, log_var = self.encode(x)
        z           = self.reparametrize(mu, log_var)
        x_recon     = self.decode(z)
        return x_recon, mu, log_var

def vae_loss(x_recon, x, mu, log_var, beta=1.0):
    # Reconstrucción (BCE para datos binarios)
    recon = nn.functional.binary_cross_entropy(x_recon, x, reduction='sum')
    # KL divergence (fórmula analítica para Normal vs. Normal estándar)
    kl    = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp())
    return recon + beta * kl   # beta-VAE: beta > 1 para mejor disentanglement
```

---

## 3. Generative Adversarial Networks (GAN)

### Intuición — El Juego del Falsificador

La GAN propone un **juego adversarial** entre dos redes:

- **Generador** $G$: aprende a generar muestras realistas a partir de ruido aleatorio $\mathbf{z} \sim \mathcal{N}(0, I)$
- **Discriminador** $D$: aprende a distinguir muestras reales de generadas

El generador intenta engañar al discriminador; el discriminador intenta no ser engañado. Entrenados juntos, el generador aprende a generar muestras indistinguibles de las reales.

El equilibrio de Nash del juego ocurre cuando el generador produce la distribución real exacta y el discriminador no puede distinguirlos (predice 0.5 para todo).

### La Función Objetivo

$$\min_G \max_D \; \mathbb{E}_{\mathbf{x} \sim p_{\text{data}}}[\log D(\mathbf{x})] + \mathbb{E}_{\mathbf{z} \sim p_z}[\log(1 - D(G(\mathbf{z})))]$$

El discriminador maximiza: clasifica correctamente reales (→ 1) y generadas (→ 0).
El generador minimiza: quiere que el discriminador clasifique sus muestras como reales.

### Entrenamiento Alternado

GAN se entrena alternando:
1. **Paso del discriminador**: generar muestras falsas, calcular pérdida del discriminador, actualizar $D$
2. **Paso del generador**: generar muestras falsas, calcular pérdida del generador (que las falsas sean clasificadas como reales), actualizar $G$

### Desafíos del Entrenamiento de GANs

**Mode collapse**: el generador aprende a producir solo un subconjunto de la distribución (ej. siempre el mismo dígito) para "engañar" fácilmente al discriminador.

**Vanishing gradient para G**: cuando el discriminador es muy bueno, $D(G(\mathbf{z})) \approx 0$ y el gradiente para el generador desaparece. Solución: usar la pérdida no-saturante $-\log D(G(\mathbf{z}))$ en lugar de $\log(1 - D(G(\mathbf{z})))$.

**Inestabilidad**: el entrenamiento de GANs es notoriamente difícil — los dos objetivos compiten y el equilibrio es frágil.

```python
class Generador(nn.Module):
    def __init__(self, latent_dim, img_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, 256), nn.LeakyReLU(0.2),
            nn.Linear(256, 512),        nn.LeakyReLU(0.2),
            nn.Linear(512, img_dim),    nn.Tanh()   # salida en [-1, 1]
        )
    def forward(self, z): return self.net(z)

class Discriminador(nn.Module):
    def __init__(self, img_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(img_dim, 512), nn.LeakyReLU(0.2), nn.Dropout(0.3),
            nn.Linear(512, 256),     nn.LeakyReLU(0.2), nn.Dropout(0.3),
            nn.Linear(256, 1),       nn.Sigmoid()
        )
    def forward(self, x): return self.net(x)

G = Generador(latent_dim=100, img_dim=784)
D = Discriminador(img_dim=784)
opt_G = torch.optim.Adam(G.parameters(), lr=2e-4, betas=(0.5, 0.999))
opt_D = torch.optim.Adam(D.parameters(), lr=2e-4, betas=(0.5, 0.999))
criterio = nn.BCELoss()

for batch_real in dataloader:
    batch_size = batch_real.size(0)
    real_labels = torch.ones(batch_size, 1)
    fake_labels = torch.zeros(batch_size, 1)

    # --- Entrenar Discriminador ---
    z        = torch.randn(batch_size, 100)
    fake     = G(z).detach()   # detach: no actualizar G aquí
    loss_D   = (criterio(D(batch_real), real_labels) +
                criterio(D(fake),       fake_labels)) / 2
    opt_D.zero_grad(); loss_D.backward(); opt_D.step()

    # --- Entrenar Generador ---
    z      = torch.randn(batch_size, 100)
    fake   = G(z)
    loss_G = criterio(D(fake), real_labels)   # quiere que D diga "real"
    opt_G.zero_grad(); loss_G.backward(); opt_G.step()
```

---

## 4. DCGAN, StyleGAN y Variantes

**DCGAN** (Deep Convolutional GAN): reemplaza capas densas por convoluciones en el generador y discriminador. Mucho más estable que la GAN original. Usa BatchNorm, LeakyReLU en el discriminador y ReLU + Tanh en el generador.

**WGAN** (Wasserstein GAN): reemplaza la pérdida de BCE por la distancia de Wasserstein, que provee gradientes más informativos incluso cuando las distribuciones no se solapan. Resuelve muchos problemas de estabilidad.

**StyleGAN / StyleGAN2**: controla el estilo a diferentes escalas mediante "style vectors" que modulan las capas de la red. Produce imágenes fotorrealistas de caras humanas de alta resolución.

---

## 5. Diffusion Models

### Intuición

Los **modelos de difusión** (Stable Diffusion, DALL-E 2, Sora) son hoy el estado del arte en generación de imágenes. La idea es opuesta a las GANs:

**Forward process**: corrompe gradualmente una imagen real añadiendo ruido gaussiano en $T$ pasos, hasta que sea ruido puro:

$$q(\mathbf{x}_t | \mathbf{x}_{t-1}) = \mathcal{N}(\mathbf{x}_t; \sqrt{1-\beta_t}\mathbf{x}_{t-1},\; \beta_t \mathbf{I})$$

**Reverse process**: la red neuronal aprende a **deshacer** ese proceso de corrupción — dado $\mathbf{x}_t$, predice $\mathbf{x}_{t-1}$:

$$p_\theta(\mathbf{x}_{t-1}|\mathbf{x}_t) = \mathcal{N}(\mathbf{x}_{t-1}; \boldsymbol{\mu}_\theta(\mathbf{x}_t, t),\; \boldsymbol{\Sigma}_\theta(\mathbf{x}_t, t))$$

En la práctica, la red aprende a predecir el **ruido añadido** en cada paso (DDPM). Para generar, se empieza con ruido puro y se aplica el proceso inverso $T$ veces.

**Ventajas sobre GANs**: entrenamiento estable, sin mode collapse, calidad de imagen superior. **Desventaja**: generación lenta (muchos pasos de denoising).

---

## Resumen

| Modelo | Paradigma | Calidad | Estabilidad | Velocidad gen. |
|:-------|:----------|:-------:|:-----------:|:--------------:|
| Autoencoder | Reconstrucción | ⭐⭐ | ✅ Alta | ⚡ Rápido |
| VAE | Probabilístico | ⭐⭐⭐ | ✅ Alta | ⚡ Rápido |
| GAN | Adversarial | ⭐⭐⭐⭐ | ⚠️ Frágil | ⚡ Rápido |
| StyleGAN | Adversarial | ⭐⭐⭐⭐⭐ | ⚠️ Frágil | ⚡ Rápido |
| Diffusion | Denoising | ⭐⭐⭐⭐⭐ | ✅ Alta | 🐌 Lento |

---

## Ejercicios

**C1.** El autoencoder y el VAE tienen arquitecturas similares pero el VAE produce un espacio latente estructurado. ¿Qué término en la pérdida del VAE fuerza esta estructura y cómo funciona?

**C2.** El mode collapse en GANs ocurre cuando el generador produce solo una moda de la distribución real. ¿Por qué este equilibrio es estable para el generador?

**C3.** Los modelos de difusión son más estables que las GANs pero más lentos en generación. ¿Qué estrategias se usan para acelerar el proceso de denoising?

**P1.** Implementa un VAE sobre MNIST. Visualiza el espacio latente en 2D (usando PCA o t-SNE sobre los vectores $\mu$) coloreado por dígito. ¿Se separan los dígitos en el espacio latente?

**P2.** Implementa una DCGAN sobre CelebA (o MNIST). Monitorea loss_G y loss_D durante entrenamiento. ¿Qué ocurre cuando loss_D cae a 0?

---

## Ver también

- [[redes-neuronales-densas]] — fundamentos de forward/backward pass
- [[cnn]] — los encoders/decoders usan arquitecturas convolucionales
- [[B03-probabilidad]] — KL divergence, distribuciones que fundamentan el VAE
- [[metricas]] — FID e Inception Score para evaluar modelos generativos

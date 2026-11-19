# Galaxea Planner

Task planner multimodal para robótica — fine-tuning de **Qwen2.5-VL-3B-Instruct** sobre el **Galaxea Open-World Dataset** para construir un modelo que, dada una imagen de una escena y una instrucción verbal del usuario, responda con un plan paso a paso que un robot podría ejecutar.

---

## Contexto académico

- **Materia:** Manejo de Grandes Volúmenes de Datos
- **Universidad:** Universidad de Guadalajara - Centro Universitario de Guadalajara
- **Equipo:** Jael Cabrera, Hanna Ramírez, Montserrat Chacón
- **Reto:** Procesamiento del "Reto del Terabyte" — trabajo con dataset de escala TB con join entre entidades y columna de alta cardinalidad.

---

## Arquitectura

```
Usuario
  │  foto + "ayúdame a tender la cama"
  ▼
Preprocesamiento (imagen + texto)
  │
  ▼
Qwen2.5-VL-3B-Instruct  ◄── fine-tuneado con LoRA sobre Galaxea
  │
  ▼
Plan paso a paso en texto
  │
  ▼  (opcional - Extra)
Cosmos 3 (vía API NVIDIA) → generación de trayectoria/video
  │
  ▼  (opcional - Extra)
NVIDIA Isaac Sim → visualización en robot virtual
```

---

## Stack técnico

| Componente | Herramienta |
|---|---|
| Modelo base | Qwen/Qwen2.5-VL-3B-Instruct |
| Fine-tuning | PEFT (LoRA) |
| Framework | PyTorch 2.6 + Transformers |
| Cuantización | bitsandbytes (4-bit) |
| Dataset | Galaxea Open-World Dataset (HuggingFace) |
| Training | Colab Pro (GPU L4) |
| Inferencia local | WSL2 + RTX 3060 Ti (8 GB) |
| Webapp | Gradio |
| World Model (opcional) | NVIDIA Cosmos 3 (API) |
| Simulación (opcional) | NVIDIA Isaac Sim |

---

## Estructura del repositorio

```
galaxea-planner/
├── data/              # Datasets (no versionados)
│   ├── raw/           # Datos crudos desde HuggingFace
│   ├── interim/       # Datos en proceso de limpieza
│   ├── processed/     # Datos listos para entrenamiento
│   └── samples/       # Mini-muestras para testing
├── src/               # Código reutilizable
│   ├── data/          # Scripts de descarga y limpieza
│   ├── models/        # Carga del modelo y configuración LoRA
│   └── utils/         # Utilidades generales
├── notebooks/         # Jupyter notebooks (EDA, experimentos)
├── configs/           # Archivos YAML/JSON de configuración
├── scripts/           # Scripts CLI (train.py, evaluate.py)
├── checkpoints/       # Pesos entrenados (no versionados)
├── reports/           # Reporte final, slides, figuras
└── webapp/            # Interfaz Gradio
```

---

## Setup del entorno

### Requisitos previos

- Linux o WSL2 (Ubuntu 22.04)
- NVIDIA GPU con al menos 8 GB VRAM (para inferencia local)
- Miniconda o Anaconda
- Cuenta en Hugging Face con access token

### Instalación

```bash
# Clonar el repo
git clone https://github.com/jaelcabrerart/galaxea-planner.git
cd galaxea-planner

# Crear y activar entorno conda
conda create -n galaxea python=3.11 -y
conda activate galaxea

# Instalar PyTorch con CUDA 12.4
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# Instalar librerías de ML
pip install transformers peft accelerate bitsandbytes datasets

# Verificar GPU
python -c "import torch; print('CUDA:', torch.cuda.is_available())"
```

### Variables de entorno

Crear un archivo `.env` en la raíz con:

```
HF_TOKEN=tu_token_de_huggingface_aqui
```

---

## Roadmap

- [x] Setup del entorno (WSL + conda + PyTorch GPU)
- [x] Librerías base (transformers, peft, accelerate, bitsandbytes, datasets)
- [x] Estructura del repositorio
- [ ] Descarga del subset del dataset Galaxea
- [ ] Ficha de candidatura del dataset (Hito 1)
- [ ] EDA del subset
- [ ] Pipeline de limpieza
- [ ] Preparación de pares (imagen, instrucción, plan) para training
- [ ] Notebook de fine-tuning con LoRA en Colab Pro
- [ ] Webapp Gradio para demo
- [ ] Integración opcional con Cosmos 3 e Isaac Sim
- [ ] Reporte final y slides

---

## Dataset

**Galaxea Open-World Dataset** — Galaxea Team (2025)
- Paper: https://arxiv.org/abs/2509.00576
- HuggingFace: https://huggingface.co/datasets/OpenGalaxea
- Contenido: ~500h de manipulación robótica single-embodiment con anotaciones de lenguaje + ~1700h cross-embodiment sin etiquetar.

## Modelo base

**Qwen2.5-VL-3B-Instruct** — Alibaba Qwen Team (2025)
- Paper: https://arxiv.org/abs/2502.13923
- HuggingFace: https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct

---

## Licencia

Código bajo **MIT License** (ver `LICENSE`).
Dataset y modelo mantienen sus licencias originales respectivas.

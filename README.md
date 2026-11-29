# Galaxea Planner

Task planner multimodal para un robot humanoide de dos brazos. A partir de una foto de la escena, el sistema propone la siguiente acción que el robot debe ejecutar (objeto, acción y mano a usar), la verifica con un segundo modelo y genera un video sintético de cómo se vería ejecutada.

El núcleo del proyecto es un fine-tuning con **QLoRA** de **Qwen2.5-VL-3B-Instruct** sobre un subset del **Galaxea Open-World Dataset** (2.9 TB de video real de robot).

[Abrir el notebook principal en Colab](https://colab.research.google.com/github/jaelcabrerart/galaxea-planner/blob/main/notebooks/02_training.ipynb)

---

## Contexto académico

- **Materia:** Manejo de Grandes Volúmenes de Datos
- **Universidad:** Universidad de Guadalajara - Centro Universitario de Guadalajara
- **Equipo:**
  - Jael Sadai Cabrera Gómez
  - Hanna Ramírez
  - Montserrat Chacón
  - NOMBRE_DEL_COMPAÑERO
- **Reto:** "Reto del Terabyte" — trabajo con un dataset de escala TB, join entre entidades y columna de alta cardinalidad.

---

## Resultados principales

| Métrica | Valor |
|---|---|
| Exact match global sobre validación | **77.2 %** (71 / 92) |
| Eval loss final | 0.106 |
| Parámetros entrenables (LoRA) | 7,372,800 de 3,761,995,776 (**0.196 %**) |
| VRAM de entrenamiento | ~7 GB en GPU L4 de 24 GB |

Desglose por tarea:

| Tarea | Exact match |
|---|---|
| Turn_On_Off_The_Light | 23 / 24 = 95.8 % |
| Make_The_Bed | 18 / 20 = 90.0 % |
| Arrange_The_Tray | 18 / 26 = 69.2 % |
| Clean_The_Sink | 12 / 22 = 54.5 % |

Exact match es la métrica más estricta: la instrucción generada tiene que ser idéntica, palabra por palabra, a la del dataset. De los 21 errores, el 14 % son cambios de mano izquierda/derecha con la acción correcta. Las tareas con instrucciones más repetitivas (la luz, la cama) se aprenden mejor que las que involucran muchos objetos distintos (el lavabo).

---

## Arquitectura final

El sistema final integra tres modelos con roles complementarios, inspirado en la arquitectura dual-system (razonador + ejecutor) del paper Galaxea G0.

```
Foto de la escena (Gradio)
        |
        v
Python en Colab (orquestador)
        |
        v
1. PLANNER  - Qwen2.5-VL-3B fine-tuneado con QLoRA (GPU local)
        |    "Pick up the bowl with your left hand and place it on the plate."
        |
        +--------------------------+
        v                          v
2. VERIFIER                  3. IMAGINATION
   Nemotron 3.5 Super VL        NVIDIA Cosmos 3 Edge
   120B MoE (API NVIDIA)        4B (GPU local)
   Evalúa coherencia,           Genera un video sintético
   resultado esperado y         de ~5 s de la acción
   siguiente acción             propuesta
        |                          |
        +------------+-------------+
                     v
   Gradio muestra: instrucción + análisis + razonamiento + video
```

Los modelos no se comunican directamente: Python es el orquestador y el idioma común entre ellos es texto en lenguaje natural. La instrucción del Planner llega al Verifier y al Imagination; el veredicto del Verifier no se pasa al Imagination.

| Componente | Modelo | Dónde corre | Latencia aprox. |
|---|---|---|---|
| Planner | Qwen2.5-VL-3B-Instruct + adaptador LoRA propio | GPU de Colab | ~2 s |
| Verifier | `nvidia/nemotron-3.5-super-vl-120b-a12b` | API de NVIDIA | 5-25 s |
| Imagination | `nvidia/Cosmos3-Edge` | GPU de Colab | ~33 s en A100 |

El Verifier es un reasoning model: además de su respuesta devuelve el razonamiento completo (`reasoning_content`), que la webapp muestra en un panel desplegable para interpretabilidad.

---

## Pipeline de datos

```
Galaxea Open-World completo      2.9 TB, 177 categorías de tareas
        |  exploración remota de metadatos con HfFileSystem
        v
Subset de 4 tareas               7.64 GB, 239 episodios
        |  limpieza (17.1 % de anotaciones basura en tasks.jsonl)
        v
Episodios válidos                236 (98.7 % de yield)
        |  1 frame central por episodio, cámara principal
        v
236 imágenes PNG
        |  duplicación bilingüe (pregunta en inglés y en español)
        v
472 ejemplos                     380 entrenamiento / 92 validación (seed 42)
```

Tareas seleccionadas: `Make_The_Bed`, `Clean_The_Sink`, `Arrange_The_Tray`, `Turn_On_Off_The_Light`.

Problema técnico encontrado: el codec AV1 de los videos no reporta el número de frames en sus metadatos. Se resolvió usando `episodes.jsonl` del dataset como fuente de verdad (ver `src/data/clean.py`).

---

## Fine-tuning con QLoRA

| Parámetro | Valor |
|---|---|
| Modelo base | Qwen/Qwen2.5-VL-3B-Instruct |
| Cuantización | 4-bit NF4, doble cuantización, cómputo en bfloat16 |
| LoRA | r = 16, alpha = 32, dropout = 0.05 |
| Módulos adaptados | `q_proj`, `k_proj`, `v_proj`, `o_proj` (atención) |
| Batch | 1, con gradient accumulation de 4 |
| Learning rate | 2e-4 |
| Épocas | 3 (285 steps) |
| GPU | NVIDIA L4 (24 GB) en Colab Pro |

Detalle clave del entrenamiento: la función `collate_fn` enmascara con `-100` el system prompt y la pregunta del usuario, de modo que el modelo solo se califica por la respuesta. Sin este enmascaramiento la loss arrancaba en ~16; con él, en ~1.

System prompt usado en entrenamiento e inferencia:

> You are a task planner for a Galaxea R1 Lite dual-arm humanoid robot. Given an image of the current scene, respond with one concise actionable instruction specifying the object, the action, and which hand (or both hands) to use.

---

## Recursos publicados

| Recurso | Enlace |
|---|---|
| Dataset procesado (imágenes + JSONL) | https://huggingface.co/datasets/jaelcabrerart/galaxea-planner-processed |
| Adaptador LoRA entrenado | https://huggingface.co/jaelcabrerart/galaxea-planner-lora |
| Notebook de entrenamiento y demo | `notebooks/02_training.ipynb` |

---

## Cómo ejecutar la demo

La demo completa corre en Google Colab; no requiere instalar nada en la computadora local.

1. Abrir `notebooks/02_training.ipynb` en Colab (enlace al inicio de este README).
2. Seleccionar GPU: **Entorno de ejecución → Cambiar tipo de entorno → L4 o A100**. Qwen y Cosmos Edge juntos usan hasta ~20 GB de VRAM, así que T4 no alcanza.
3. Agregar en **Secrets** de Colab (icono de llave):
   - `HF_TOKEN`: token de HuggingFace.
   - `NVIDIA_API_KEY`: key de https://build.nvidia.com (para el Verifier).
4. Ejecutar las secciones en orden: carga del modelo y adaptador, Paso 15 (Verifier, instalación de `diffusers` dev, carga de Cosmos 3 Edge) y la celda de la webapp.
5. La celda de la webapp imprime un enlace público temporal de Gradio.

La primera ejecución descarga ~14 GB de pesos (Qwen + Cosmos Edge) y tarda entre 20 y 45 minutos según la conexión. La evaluación cuantitativa sobre los 92 ejemplos (sección 14.2) es opcional para la demo y tarda 10-15 minutos.

Cosmos 3 Edge requiere la versión de desarrollo de `diffusers` (`pip install "diffusers @ git+https://github.com/huggingface/diffusers.git"`), porque `Cosmos3OmniPipeline` aún no está en la versión estable.

---

## Hallazgos principales

1. **El Verifier detecta errores que el Planner no ve.** Con una imagen del dataset donde el bowl ya estaba sobre el plato, Qwen propuso "pick up the bowl and place it on the plate". Nemotron respondió que la acción era redundante y sugirió recoger la cuchara. El Planner aprendió a reconocer escenas, pero no a razonar sobre su estado.
2. **El Planner generaliza fuera del dataset.** Con la foto de un cuarto desordenado (no visto en entrenamiento), Qwen propuso recoger una chamarra azul del piso y ponerla en la cama, y Nemotron confirmó la coherencia.
3. **Cosmos 3 Edge preserva la escena pero tiende a generar humanos.** El video mantiene los objetos y ejecuta la acción de forma plausible, pero en escenas domésticas el actor suele ser una persona en lugar de un robot. Un prompt reforzado con negative prompt empeoró la coherencia, así que se mantuvo el prompt simple.
4. **Ante la misma incongruencia, los dos modelos se comportan distinto.** El Verifier la señala y propone una alternativa; el generador de video la ejecuta de todos modos.

---

## Experimentos descartados (documentados en el notebook)

| Experimento | Resultado | Dónde |
|---|---|---|
| Cosmos 3 Nano vía API hospedada de NVIDIA | El endpoint responde 404 con cualquier formato de petición; no está disponible en el tier gratuito | Apéndice A |
| `nvidia/cosmos-reason2-8b` como Verifier | Aparece en el catálogo pero no está habilitado para la cuenta (404 "Function not found") | Apéndice A |
| Cosmos 3 Super vía fal.ai | La cuenta nueva no incluía créditos gratuitos | - |
| CogVideoX-5B como generador de video | Funciona, pero los videos no son coherentes para escenas robóticas (modelo de video general) | Apéndice B |
| Cosmos3-Edge-Policy-DROID | La especialización en brazos de laboratorio no mejoró los resultados en escenas domésticas | Apéndice B |

---

## Estructura del repositorio

```
galaxea-planner/
├── data/processed/
│   └── pairs.parquet                 # Pares limpios (imagen, instrucción), 236 filas
├── notebooks/
│   ├── 01_eda_subset.ipynb           # Análisis exploratorio del subset
│   └── 02_training.ipynb             # Fine-tuning, evaluación, pipeline y webapp
├── reports/figures/                  # Figuras del EDA
├── scripts/
│   ├── explore_dataset.py            # Exploración remota de metadatos
│   ├── download_subset.py            # Descarga de las 4 tareas
│   ├── test_hf_token.py              # Verificación del token de HuggingFace
│   ├── validate_training_format.py   # Smoke test del formato chat de Qwen
│   ├── upload_dataset_to_hf.py       # Publicación del dataset en HF Hub
│   └── build_training_notebook.py    # Generador del notebook de entrenamiento
├── src/data/
│   ├── clean.py                      # Limpieza y extracción de frames
│   └── prepare_for_training.py       # Conversión a JSONL en formato chat
├── requirements.txt
└── LICENSE
```

El dataset crudo (7.64 GB), las imágenes procesadas y el archivo `.env` no se versionan en el repositorio.

---

## Setup local (opcional)

Solo necesario para correr los scripts de datos; el entrenamiento y la demo corren en Colab.

```bash
git clone https://github.com/jaelcabrerart/galaxea-planner.git
cd galaxea-planner

conda create -n galaxea python=3.11 -y
conda activate galaxea

pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

Crear un archivo `.env` en la raíz con:

```
HF_TOKEN=tu_token_de_huggingface_aqui
```

---

## Avance del proyecto

- [x] Setup del entorno (WSL2 + conda + PyTorch GPU)
- [x] Estructura del repositorio
- [x] Exploración remota del dataset de 2.9 TB y selección de 4 tareas
- [x] Descarga del subset (7.64 GB) y EDA
- [x] Pipeline de limpieza (236 episodios válidos)
- [x] Conversión a formato chat multimodal bilingüe (472 ejemplos)
- [x] Publicación del dataset procesado en HuggingFace Hub
- [x] Fine-tuning QLoRA en Colab Pro y publicación del adaptador
- [x] Evaluación cualitativa y cuantitativa (77.2 % exact match)
- [x] Webapp Gradio
- [x] Integración del Verifier (Nemotron 3.5 Super VL)
- [x] Integración del Imagination (NVIDIA Cosmos 3 Edge)
- [x] Presentación final
- [ ] Deploy permanente en HuggingFace Spaces

---

## Cambios respecto al planteamiento inicial

| Planteamiento inicial | Versión final | Motivo |
|---|---|---|
| El modelo responde un plan paso a paso | Responde una sola instrucción accionable (objeto, acción y mano) | Es el formato de las anotaciones del dataset |
| Cosmos 3 como extra opcional vía API | Cosmos 3 Edge corriendo localmente en la GPU | La API hospedada de Cosmos 3 Nano no estaba disponible |
| Sin verificación de la salida | Verifier con Nemotron 3.5 Super VL | Agrega razonamiento crítico e interpretabilidad al pipeline |
| Visualización en NVIDIA Isaac Sim | Descartada | Fuera del alcance de tiempo del proyecto |
| Inferencia local en RTX 3060 Ti (8 GB) | Todo en Colab (L4 / A100) | Qwen + Cosmos Edge necesitan ~20 GB de VRAM |
| Webapp en `webapp/` | Webapp dentro del notebook | Comparte el modelo ya cargado en la sesión de Colab |

---

## Limitaciones y trabajo futuro

- **Contexto temporal:** pasar la instrucción previa al Planner para evitar acciones ya ejecutadas.
- **Más frames por episodio:** 3 a 5 en lugar de 1, para que el modelo vea estados intermedios. Hoy hay 472 ejemplos pero solo 236 imágenes únicas.
- **Más tareas:** el dataset completo tiene 177 categorías; se usaron 4.
- **Búsqueda de hiperparámetros:** probar distintas épocas y rangos de LoRA de forma sistemática.
- **Conectar Verifier e Imagination:** que el video solo se genere si el Verifier aprueba la acción.
- **Fine-tuning del world model:** adaptar Cosmos 3 Edge con datos de Galaxea para que genere el robot en lugar de humanos.
- **Deploy permanente** en HuggingFace Spaces.

---

## Referencias

- Galaxea Team (2025). *Galaxea Open-World Dataset and G0 Dual-System VLA Model.* https://arxiv.org/abs/2509.00576 — Dataset: https://huggingface.co/datasets/OpenGalaxea
- Qwen Team (2025). *Qwen2.5-VL Technical Report.* https://arxiv.org/abs/2502.13923 — Modelo: https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct
- Dettmers et al. (2023). *QLoRA: Efficient Finetuning of Quantized LLMs.* https://arxiv.org/abs/2305.14314
- NVIDIA (2026). *Cosmos 3: Omnimodal World Models for Physical AI.* https://huggingface.co/nvidia/Cosmos3-Edge
- NVIDIA Nemotron 3.5 Super VL. https://build.nvidia.com

---

## Licencia

Código bajo **MIT License** (ver `LICENSE`).
El dataset y los modelos mantienen sus licencias originales.

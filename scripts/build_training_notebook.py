#!/usr/bin/env python3
"""
build_training_notebook.py

Genera notebooks/02_training.ipynb listo para ejecutarse en Google Colab Pro
con GPU L4 (24 GB). El notebook hace fine-tuning QLoRA de Qwen2.5-VL-3B-Instruct
sobre el subset de Galaxea publicado en jaelcabrerart/galaxea-planner-processed.

Uso:
    python scripts/build_training_notebook.py
"""
from __future__ import annotations

import sys
from pathlib import Path

try:
    import nbformat
    from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell
except ImportError:
    print("ERROR: falta nbformat. Instalalo con: pip install nbformat", file=sys.stderr)
    sys.exit(1)


OUT_PATH = Path("notebooks/02_training.ipynb")


# ---------------------------------------------------------------------------
# Lista de celdas. Cada tupla es (tipo, contenido). En orden de ejecucion.
# ---------------------------------------------------------------------------

CELLS = []

# ---- Portada ----
CELLS.append(("md", """# Galaxea Planner — Fine-tuning QLoRA

Fine-tunea `Qwen/Qwen2.5-VL-3B-Instruct` con QLoRA sobre el subset procesado del
dataset Galaxea Open-World ([`jaelcabrerart/galaxea-planner-processed`](https://huggingface.co/datasets/jaelcabrerart/galaxea-planner-processed)).

**Requiere:** Colab Pro con runtime GPU **L4** (24 GB VRAM).

Ejecuta las celdas **en orden**. El smoke test de la Seccion 9 verifica que
todo el pipeline funciona antes del training completo de la Seccion 10.
"""))

# ---- 1. Setup ----
CELLS.append(("md", """## 1. Setup e instalacion de dependencias"""))
CELLS.append(("code", """!pip install -q -U transformers peft bitsandbytes accelerate datasets huggingface_hub qwen-vl-utils

import torch
print(f"PyTorch: {torch.__version__}")
print(f"CUDA disponible: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    gpu = torch.cuda.get_device_properties(0)
    print(f"GPU: {gpu.name}")
    print(f"VRAM total: {gpu.total_memory / 1e9:.1f} GB")
else:
    raise RuntimeError("No hay GPU. Ve a 'Entorno de ejecucion' > 'Cambiar tipo de entorno' y elige GPU L4.")
"""))

# ---- 2. Auth ----
CELLS.append(("md", """## 2. Autenticacion con HuggingFace (opcional al inicio)

Intenta cargar `HF_TOKEN` desde los Secrets de Colab. Si no esta configurado,
continua sin login; solo fallara la celda de upload del LoRA (seccion 11).
El resto (descargar dataset, modelo, training) funciona sin token porque el
dataset y el modelo son publicos.

Configura el secret: barra izquierda de Colab > icono de llave > "Add new secret"
> nombre `HF_TOKEN` > valor = token con permisos de escritura > activa "Notebook access".
"""))
CELLS.append(("code", """HF_LOGGED_IN = False
try:
    from google.colab import userdata
    from huggingface_hub import login
    token = userdata.get("HF_TOKEN")
    if token:
        login(token=token, add_to_git_credential=False)
        HF_LOGGED_IN = True
        print("Autenticado con HuggingFace.")
    else:
        print("HF_TOKEN no esta en Colab Secrets. Continuo sin login.")
except Exception as e:
    print(f"No se pudo hacer login automatico ({e}). Continuo sin login.")

print(f"HF_LOGGED_IN = {HF_LOGGED_IN}")
"""))

# ---- 3. Descargar dataset ----
CELLS.append(("md", """## 3. Descargar el dataset procesado (~105 MB)"""))
CELLS.append(("code", """from huggingface_hub import snapshot_download
from pathlib import Path

DATASET_REPO = "jaelcabrerart/galaxea-planner-processed"

dataset_path = snapshot_download(
    repo_id=DATASET_REPO,
    repo_type="dataset",
    local_dir="galaxea-planner-processed",
)
DATASET_ROOT = Path(dataset_path)
print(f"Dataset en: {DATASET_ROOT.resolve()}")

for name in ["pairs.parquet", "train.jsonl", "val.jsonl", "frames"]:
    exists = (DATASET_ROOT / name).exists()
    print(f"  {'[OK]' if exists else '[FALTA]'} {name}")
"""))

# ---- 4. Modelo ----
CELLS.append(("md", """## 4. Cargar modelo + processor (QLoRA 4-bit)

Carga Qwen2.5-VL-3B con cuantizacion 4-bit NF4 usando BitsAndBytesConfig.
Reduce la memoria del modelo de ~12 GB a ~3 GB.
"""))
CELLS.append(("code", """from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration, BitsAndBytesConfig
import torch

MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)

print("Cargando processor...")
processor = AutoProcessor.from_pretrained(MODEL_ID)

print("Cargando modelo (2-5 min la primera vez)...")
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    MODEL_ID,
    quantization_config=bnb_config,
    device_map="auto",
    torch_dtype=torch.bfloat16,
)

print(f"\\nVRAM usada: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
"""))

# ---- 5. LoRA ----
CELLS.append(("md", """## 5. Configurar LoRA (r=16, alpha=32, atencion)"""))
CELLS.append(("code", """from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

model = prepare_model_for_kbit_training(model)

lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()
"""))

# ---- 6. Reescribir rutas ----
CELLS.append(("md", """## 6. Reescribir rutas de los JSONL

Los JSONL del HF Hub tienen rutas relativas (`frames/.../ep_000.png`). Aqui las
hacemos absolutas apuntando al directorio donde Colab descargo el dataset.
"""))
CELLS.append(("code", """import json

def rewrite_paths(jsonl_in: Path, jsonl_out: Path, root: Path) -> int:
    n = 0
    with jsonl_in.open("r", encoding="utf-8") as fin, jsonl_out.open("w", encoding="utf-8") as fout:
        for line in fin:
            obj = json.loads(line)
            for msg in obj["messages"]:
                for block in msg["content"]:
                    if block.get("type") == "image":
                        block["image"] = str(root / block["image"])
            fout.write(json.dumps(obj, ensure_ascii=False) + "\\n")
            n += 1
    return n

train_jsonl = Path("train_abs.jsonl")
val_jsonl = Path("val_abs.jsonl")

n_train = rewrite_paths(DATASET_ROOT / "train.jsonl", train_jsonl, DATASET_ROOT)
n_val = rewrite_paths(DATASET_ROOT / "val.jsonl", val_jsonl, DATASET_ROOT)
print(f"train: {n_train} ejemplos")
print(f"val:   {n_val} ejemplos")

with train_jsonl.open() as fh:
    first = json.loads(fh.readline())
first_img = first["messages"][1]["content"][0]["image"]
print(f"\\nPrimera imagen: {first_img}")
print(f"Existe: {Path(first_img).exists()}")
"""))

# ---- 7. Dataset + collate ----
CELLS.append(("md", """## 7. Dataset + collate function"""))
CELLS.append(("code", """from datasets import load_dataset
from PIL import Image

train_ds = load_dataset("json", data_files=str(train_jsonl), split="train")
val_ds = load_dataset("json", data_files=str(val_jsonl), split="train")
print(f"Train: {len(train_ds)} ejemplos")
print(f"Val:   {len(val_ds)} ejemplos")

def collate_fn(examples):
    texts, images_batch = [], []
    for ex in examples:
        messages = ex["messages"]
        ex_images = []
        for msg in messages:
            for block in msg["content"]:
                if block.get("type") == "image":
                    ex_images.append(Image.open(block["image"]).convert("RGB"))
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        texts.append(text)
        images_batch.append(ex_images)

    batch = processor(text=texts, images=images_batch, return_tensors="pt", padding=True)
    labels = batch["input_ids"].clone()
    labels[labels == processor.tokenizer.pad_token_id] = -100
    batch["labels"] = labels
    return batch

sample_batch = collate_fn([train_ds[0], train_ds[1]])
print(f"\\nCollate OK. Keys: {list(sample_batch.keys())}")
print(f"input_ids: {sample_batch['input_ids'].shape}")
print(f"pixel_values: {sample_batch['pixel_values'].shape}")
"""))

# ---- 8. Trainer ----
CELLS.append(("md", """## 8. TrainingArguments + Trainer"""))
CELLS.append(("code", """from transformers import TrainingArguments

training_args = TrainingArguments(
    output_dir="./lora_checkpoint",
    num_train_epochs=3,
    per_device_train_batch_size=1,
    per_device_eval_batch_size=1,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,
    lr_scheduler_type="cosine",
    warmup_ratio=0.1,
    logging_steps=5,
    save_strategy="steps",
    save_steps=50,
    save_total_limit=2,
    eval_strategy="steps",
    eval_steps=50,
    bf16=True,
    optim="paged_adamw_8bit",
    report_to="none",
    remove_unused_columns=False,
    label_names=["labels"],
    dataloader_pin_memory=False,
)
print("TrainingArguments configurado.")
"""))

CELLS.append(("code", """from transformers import Trainer

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    data_collator=collate_fn,
)
print("Trainer listo.")
"""))

# ---- 9. Smoke test ----
CELLS.append(("md", """## 9. Smoke test (20 steps)

Prueba rapida para verificar que no hay OOM, chat template mismatch, o problemas
con las labels. Deberia mostrar el loss bajando aunque sea un poco.
"""))
CELLS.append(("code", """_orig_max_steps = trainer.args.max_steps
_orig_epochs = trainer.args.num_train_epochs

trainer.args.max_steps = 20
trainer.args.num_train_epochs = 1

print("Corriendo smoke test (20 steps)...")
trainer.train()
print("\\nSmoke test OK.")

trainer.args.max_steps = _orig_max_steps
trainer.args.num_train_epochs = _orig_epochs
"""))

# ---- 10. Training completo ----
CELLS.append(("md", """## 10. Training completo (3 epochs, ~1-4h)

Comentado por seguridad. Descomenta `trainer.train()` cuando estes list@ y
el smoke test haya pasado. Puedes cerrar la pestana; Colab sigue corriendo
mientras no cierres el navegador completo.
"""))
CELLS.append(("code", """# Descomenta la siguiente linea cuando el smoke test haya pasado.
# trainer.train()

print("Training completo comentado. Descomenta 'trainer.train()' y vuelve a correr.")
"""))

# ---- 11. Guardar + subir ----
CELLS.append(("md", """## 11. Guardar y subir el adaptador LoRA"""))
CELLS.append(("code", """LORA_REPO = "jaelcabrerart/galaxea-planner-lora"
LORA_LOCAL = "galaxea-planner-lora"

model.save_pretrained(LORA_LOCAL)
print(f"LoRA guardado en: {LORA_LOCAL}/")

if HF_LOGGED_IN:
    from huggingface_hub import HfApi
    api = HfApi()
    api.create_repo(repo_id=LORA_REPO, repo_type="model", exist_ok=True, private=False)
    api.upload_folder(
        folder_path=LORA_LOCAL,
        repo_id=LORA_REPO,
        repo_type="model",
        commit_message="LoRA adapter trained on Galaxea subset",
    )
    print(f"\\nSubido a: https://huggingface.co/{LORA_REPO}")
else:
    print(f"\\nSin HF_TOKEN. El LoRA quedo en {LORA_LOCAL}/ pero no se subio.")
"""))

# ---- 12. Verificacion ----
CELLS.append(("md", """## 12. Verificacion rapida (inferencia sobre 1 ejemplo de val)"""))
CELLS.append(("code", """from PIL import Image

sample = val_ds[0]
sample_system = sample_img_path = sample_user_prompt = None
for msg in sample["messages"]:
    if msg["role"] == "system":
        sample_system = msg["content"][0]["text"]
    if msg["role"] == "user":
        for block in msg["content"]:
            if block.get("type") == "image":
                sample_img_path = block["image"]
            if block.get("type") == "text":
                sample_user_prompt = block["text"]
expected = sample["messages"][-1]["content"][0]["text"]

inference_messages = [
    {"role": "system", "content": [{"type": "text", "text": sample_system}]},
    {"role": "user", "content": [
        {"type": "image", "image": sample_img_path},
        {"type": "text", "text": sample_user_prompt},
    ]},
]

text = processor.apply_chat_template(inference_messages, tokenize=False, add_generation_prompt=True)
image = Image.open(sample_img_path).convert("RGB")
inputs = processor(text=[text], images=[[image]], return_tensors="pt", padding=True).to("cuda")

with torch.no_grad():
    output_ids = model.generate(**inputs, max_new_tokens=64, do_sample=False)
generated = processor.batch_decode(
    output_ids[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True
)[0]

print(f"Imagen:    {sample_img_path}")
print(f"Prompt:    {sample_user_prompt}")
print(f"Esperado:  {expected}")
print(f"Generado:  {generated.strip()}")
"""))

# ---------------------------------------------------------------------------
# Construir y escribir el notebook
# ---------------------------------------------------------------------------

def build_notebook():
    nb = new_notebook()
    nb.cells = []
    for kind, body in CELLS:
        if kind == "md":
            nb.cells.append(new_markdown_cell(body))
        elif kind == "code":
            nb.cells.append(new_code_cell(body))
    nb.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "accelerator": "GPU",
        "colab": {"provenance": [], "gpuType": "L4"},
    }
    return nb


def main() -> int:
    nb = build_notebook()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8") as fh:
        nbformat.write(nb, fh)
    md = sum(1 for c in nb.cells if c.cell_type == "markdown")
    code = sum(1 for c in nb.cells if c.cell_type == "code")
    print(f"Notebook escrito: {OUT_PATH.resolve()}")
    print(f"Celdas: {len(nb.cells)} (md={md}, code={code})")
    return 0


if __name__ == "__main__":
    sys.exit(main())

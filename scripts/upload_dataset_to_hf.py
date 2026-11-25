"""
upload_dataset_to_hf.py

Sube el dataset procesado de Galaxea Planner a HuggingFace Hub como
un dataset publico en jaelcabrerart/galaxea-planner-processed.

Sube:
- pairs.parquet (manifiesto 12.5 KB)
- train.jsonl / val.jsonl (formato chat Qwen2.5-VL, rutas relativas)
- frames/ (236 PNGs extraidos de los 4 subsets del dataset Galaxea)
- README.md (auto-generado)

Requisitos:
- HF_TOKEN en .env con permisos de escritura.
- Los JSONL deben estar regenerados con --relative-paths antes de subir.

Uso:
    python scripts/upload_dataset_to_hf.py --dry-run
    python scripts/upload_dataset_to_hf.py                 # publico
    python scripts/upload_dataset_to_hf.py --private
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import HfApi


REPO_ID: str = "jaelcabrerart/galaxea-planner-processed"
REPO_TYPE: str = "dataset"

DATA_DIR: Path = Path("data/processed")
ARTIFACTS: list[Path] = [
    DATA_DIR / "pairs.parquet",
    DATA_DIR / "train.jsonl",
    DATA_DIR / "val.jsonl",
]
FRAMES_DIR: Path = DATA_DIR / "frames"


README: str = """# Galaxea Planner — Dataset Procesado

Subset del [Galaxea Open-World Dataset](https://huggingface.co/datasets/OpenGalaxea/Open-Galaxea-Dataset)
preparado para fine-tuning multimodal de task planning con
Qwen2.5-VL-3B-Instruct.

## Contenido

- `pairs.parquet` (~12 KB): manifiesto de 236 pares (frame + instruccion)
  provenientes de 4 tareas: Make_The_Bed, Clean_The_Sink, Arrange_The_Tray,
  Turn_On_Off_The_Light. Incluye split estratificado 80/20 con seed=42.
- `frames/` (~101 MB): 236 PNGs 720x1280 extraidos del frame medio de cada
  episodio, agrupados por tarea.
- `train.jsonl` (380 ejemplos = 190 x 2 bilingue) y `val.jsonl`
  (92 ejemplos = 46 x 2 bilingue): mensajes en formato chat multimodal
  de Qwen2.5-VL. Cada episodio genera dos ejemplos (prompt ingles y
  espanol) que comparten la misma respuesta ground-truth en ingles.

## Formato de los JSONL

Cada linea es un dict con la key `messages`, con tres turnos:
- `system`: prompt fijo que orienta al dominio robotico (Galaxea R1 Lite
  dual-arm humanoid).
- `user`: una imagen + prompt textual ("What should the robot do?" o
  "¿Que debe hacer el robot?").
- `assistant`: la instruccion ground-truth (p.ej. "Pick up the bowl
  with your left hand and place it on the plate.").

Las rutas de imagen son **relativas** al root del dataset
(ej. `frames/Arrange_The_Tray_.../episode_000000.png`), portables entre
entornos (WSL local, Google Colab, HF Spaces, etc.).

## Proyecto

Parte del proyecto final de la materia "Manejo de Grandes Volumenes de
Datos" (Big Data), UDG CUCEI. Equipo: Jael Cabrera, Hanna Ramirez,
Montserrat Chacon.

Codigo del pipeline: https://github.com/jaelcabrerart/galaxea-planner
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sube el dataset procesado a HuggingFace Hub."
    )
    parser.add_argument(
        "--private",
        action="store_true",
        help="Crear el repo como privado (default: publico).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Lista lo que se subiria sin tocar HF.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    # 1. Cargar token desde .env.
    load_dotenv()
    token = os.environ.get("HF_TOKEN")
    if not token:
        print("ERROR: no se encontro HF_TOKEN en .env", file=sys.stderr)
        return 1

    # 2. Verificar que los artefactos existen.
    for artifact in ARTIFACTS:
        if not artifact.exists():
            print(f"ERROR: no existe {artifact}", file=sys.stderr)
            return 1
    if not FRAMES_DIR.exists():
        print(f"ERROR: no existe {FRAMES_DIR}", file=sys.stderr)
        return 1

    n_frames = sum(1 for _ in FRAMES_DIR.rglob("*.png"))
    total_mb = sum(p.stat().st_size for p in FRAMES_DIR.rglob("*.png")) / 1e6

    print("Artefactos listos:")
    for artifact in ARTIFACTS:
        size_kb = artifact.stat().st_size / 1024
        print(f"  {artifact} ({size_kb:.1f} KB)")
    print(f"  {FRAMES_DIR}/ ({n_frames} PNGs, {total_mb:.1f} MB)\n")

    if args.dry_run:
        print("--dry-run: no se sube nada. Salir OK.")
        return 0

    api = HfApi(token=token)

    # 3. Crear o confirmar el repo.
    visibility = "privado" if args.private else "publico"
    print(f"Creando/confirmando repo {REPO_ID} como {REPO_TYPE} {visibility}...")
    api.create_repo(
        repo_id=REPO_ID,
        repo_type=REPO_TYPE,
        exist_ok=True,
        private=args.private,
    )
    repo_url = f"https://huggingface.co/datasets/{REPO_ID}"
    print(f"  URL: {repo_url}\n")

    # 4. Subir README.
    print("Subiendo README.md...")
    api.upload_file(
        path_or_fileobj=README.encode("utf-8"),
        path_in_repo="README.md",
        repo_id=REPO_ID,
        repo_type=REPO_TYPE,
        commit_message="Add README auto-generado.",
    )

    # 5. Subir archivos individuales (parquet + JSONL).
    for artifact in ARTIFACTS:
        print(f"Subiendo {artifact.name}...")
        api.upload_file(
            path_or_fileobj=str(artifact),
            path_in_repo=artifact.name,
            repo_id=REPO_ID,
            repo_type=REPO_TYPE,
            commit_message=f"Add {artifact.name}.",
        )

    # 6. Subir la carpeta de frames (en una sola llamada; HF maneja la
    #    paralelizacion internamente).
    print(f"Subiendo {FRAMES_DIR}/ ({n_frames} PNGs; puede tardar varios min)...")
    api.upload_folder(
        folder_path=str(FRAMES_DIR),
        path_in_repo="frames",
        repo_id=REPO_ID,
        repo_type=REPO_TYPE,
        commit_message="Add frames extraidos.",
    )

    print(f"\nListo. Dataset disponible en:\n  {repo_url}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

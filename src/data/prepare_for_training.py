"""
prepare_for_training.py

Convierte data/processed/pairs.parquet al formato de chat multimodal que
espera Qwen2.5-VL-3B-Instruct para fine-tuning, y escribe dos archivos JSONL:
    data/processed/train.jsonl
    data/processed/val.jsonl

Cada fila del parquet (una imagen + una instruccion en ingles) genera DOS
ejemplos de entrenamiento: uno con prompt en ingles ("What should the
robot do?") y otro con el mismo prompt en espanol. Ambos comparten la
misma respuesta ground truth en ingles. Esto habilita que la webapp
acepte entrada bilingue sin reentrenar.

Uso:
    python -m src.data.prepare_for_training --dry-run
    python -m src.data.prepare_for_training
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd


# ---------------------------------------------------------------------------
# Constantes de configuracion
# ---------------------------------------------------------------------------

# Prompts fijos del usuario. Mismo contenido semantico en ambos idiomas.
PROMPT_EN: str = "What should the robot do?"
PROMPT_ES: str = "¿Qué debe hacer el robot?"

# Rutas por defecto (relativas a la raiz del repo).
DEFAULT_PARQUET: Path = Path("data/processed/pairs.parquet")
DEFAULT_OUT_DIR: Path = Path("data/processed")

# Nombres de los archivos de salida (uno por split).
TRAIN_FILENAME: str = "train.jsonl"
VAL_FILENAME: str = "val.jsonl"

# Valores esperados en la columna 'split' del parquet.
SPLIT_TRAIN: str = "train"
SPLIT_VAL: str = "val"


# ---------------------------------------------------------------------------
# Helpers de construccion de mensajes
# ---------------------------------------------------------------------------


def build_message(
    image_path: Path,
    instruction: str,
    prompt: str,
) -> dict[str, Any]:
    """Construye un ejemplo de training en formato chat de Qwen2.5-VL.

    Cada ejemplo es una conversacion de dos turnos:
      - user: una imagen + un prompt textual.
      - assistant: la instruccion de alto nivel (ground truth).

    Args:
        image_path: ruta al PNG del frame (sera convertida a absoluta).
        instruction: respuesta ground truth, en ingles.
        prompt: pregunta del usuario (PROMPT_EN o PROMPT_ES).

    Returns:
        Un dict con la key 'messages' lista para serializarse como JSONL.
    """
    return {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": str(image_path.resolve())},
                    {"type": "text", "text": prompt},
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": instruction},
                ],
            },
        ]
    }


def build_pair(row: pd.Series) -> list[dict[str, Any]]:
    """A partir de una fila del parquet, construye los DOS ejemplos bilingues.

    Mismo frame y misma respuesta, distinto prompt (ingles vs espanol).
    Esto duplica el tamano del dataset de training pero habilita que la
    webapp acepte entrada en ambos idiomas sin reentrenar.

    Args:
        row: una fila del DataFrame cargado desde pairs.parquet.
            Columnas requeridas: 'frame_path', 'primary_instruction'.

    Returns:
        Lista con dos dicts (uno por idioma), en el mismo formato que
        devuelve build_message.
    """
    image_path = Path(row["frame_path"])
    instruction = str(row["primary_instruction"])
    return [
        build_message(image_path, instruction, PROMPT_EN),
        build_message(image_path, instruction, PROMPT_ES),
    ]

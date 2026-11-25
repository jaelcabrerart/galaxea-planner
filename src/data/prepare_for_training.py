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

# Directorio base donde viven los PNGs referenciados por frame_path.
# Las rutas en el parquet son relativas a este directorio.
FRAMES_BASE_DIR: Path = Path("data/processed")


# System prompt fijo que orienta al modelo al dominio robotico.
# Se inserta como primer turno 'system' en cada ejemplo de training.
SYSTEM_PROMPT: str = (
    "You are a task planner for a Galaxea R1 Lite dual-arm humanoid "
    "robot. Given an image of the current scene, respond with one "
    "concise actionable instruction specifying the object, the action, "
    "and which hand (or both hands) to use."
)


# ---------------------------------------------------------------------------
# Helpers de construccion de mensajes
# ---------------------------------------------------------------------------


def build_message(
    image_path_str: str,
    instruction: str,
    prompt: str,
) -> dict[str, Any]:
    """Construye un ejemplo de training en formato chat de Qwen2.5-VL.

    Cada ejemplo es una conversacion de tres turnos:
      - system: SYSTEM_PROMPT fijo que orienta al dominio robotico.
      - user: una imagen + un prompt textual.
      - assistant: la instruccion de alto nivel (ground truth).

    Args:
        image_path_str: ruta al PNG ya formateada como string (absoluta
            o relativa segun el modo, decidido por build_pair).
        instruction: respuesta ground truth, en ingles.
        prompt: pregunta del usuario (PROMPT_EN o PROMPT_ES).

    Returns:
        Un dict con la key 'messages' lista para serializarse como JSONL.
    """
    return {
        "messages": [
            {
                "role": "system",
                "content": [
                    {"type": "text", "text": SYSTEM_PROMPT},
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image_path_str},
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

def build_pair(row: pd.Series, relative_paths: bool = False) -> list[dict[str, Any]]:
    """A partir de una fila del parquet, construye los DOS ejemplos bilingues.

    Mismo frame y misma respuesta, distinto prompt (ingles vs espanol).
    Esto duplica el tamano del dataset de training pero habilita que la
    webapp acepte entrada en ambos idiomas sin reentrenar.

    Args:
        row: una fila del DataFrame cargado desde pairs.parquet.
            Columnas requeridas: 'frame_path', 'primary_instruction'.
        relative_paths: si True, usa la ruta relativa tal como esta
            en el parquet ('frames/.../ep_000.png'); si False, la
            resuelve a absoluta contra FRAMES_BASE_DIR y el CWD.
            Modo relativo es para distribucion en HF Hub.

    Returns:
        Lista con dos dicts (uno por idioma), en el mismo formato que
        devuelve build_message.
    """
    if relative_paths:
        image_path_str = str(row["frame_path"])
    else:
        image_path_str = str((FRAMES_BASE_DIR / row["frame_path"]).resolve())

    instruction = str(row["primary_instruction"])
    return [
        build_message(image_path_str, instruction, PROMPT_EN),
        build_message(image_path_str, instruction, PROMPT_ES),
    ]

# ---------------------------------------------------------------------------
# Procesamiento por split y escritura de JSONL
# ---------------------------------------------------------------------------


def write_jsonl(examples: list[dict[str, Any]], path: Path) -> None:
    """Escribe una lista de dicts como JSON Lines (un dict por linea).

    Crea el directorio padre si no existe. Sobrescribe el archivo si ya
    existia. Usa ensure_ascii=False para preservar caracteres UTF-8
    (acentos, signos de interrogacion espanoles, chino si llegara) sin
    escapar a '\\uXXXX'.

    Args:
        examples: lista de dicts serializables como JSON.
        path: ruta al archivo de salida.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for example in examples:
            fh.write(json.dumps(example, ensure_ascii=False))
            fh.write("\n")


def process_split(
    df: pd.DataFrame,
    split_name: str,
    out_dir: Path,
    out_filename: str,
    dry_run: bool,
    relative_paths: bool = False,
) -> tuple[int, int]:
    """Procesa un split del DataFrame y escribe su JSONL correspondiente.

    Filtra el DataFrame por la columna 'split', genera DOS ejemplos
    por fila (ingles + espanol) usando build_pair, y escribe el JSONL
    resultante. En modo dry_run solo cuenta, no escribe.

    Args:
        df: DataFrame completo cargado desde el parquet.
        split_name: valor del split a filtrar ('train' o 'val').
        out_dir: directorio de salida.
        out_filename: nombre del archivo (p.ej. 'train.jsonl').
        dry_run: si True, no escribe nada, solo reporta conteos.
        relative_paths: ver build_pair. Default False (absolutas).

    Returns:
        Tupla (n_filas, n_ejemplos). Por diseno n_ejemplos == 2 * n_filas.
    """
    subset = df[df["split"] == split_name]
    n_rows = len(subset)

    examples: list[dict[str, Any]] = []
    for _, row in subset.iterrows():
        examples.extend(build_pair(row, relative_paths=relative_paths))

    n_examples = len(examples)

    if dry_run:
        print(
            f"  [{split_name}] dry-run: {n_rows} filas -> {n_examples} "
            "ejemplos (no se escribe archivo)"
        )
    else:
        out_path = out_dir / out_filename
        write_jsonl(examples, out_path)
        print(
            f"  [{split_name}] {n_rows} filas -> {n_examples} "
            f"ejemplos -> {out_path}"
        )

    return n_rows, n_examples

# ---------------------------------------------------------------------------
# CLI y punto de entrada
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    """Define y parsea los argumentos de linea de comandos."""
    parser = argparse.ArgumentParser(
        description=(
            "Convierte pairs.parquet al formato de chat multimodal de "
            "Qwen2.5-VL-3B-Instruct y escribe train.jsonl y val.jsonl."
        )
    )
    parser.add_argument(
        "--parquet",
        type=Path,
        default=DEFAULT_PARQUET,
        help=f"Ruta al parquet de entrada (default: {DEFAULT_PARQUET}).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help=f"Directorio de salida (default: {DEFAULT_OUT_DIR}).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Solo cuenta filas y ejemplos; no escribe archivos.",
    )
    parser.add_argument(
        "--relative-paths",
        action="store_true",
        help=(
            "Escribe rutas de imagen relativas al parquet (ej. "
            "'frames/.../ep_000.png') en lugar de absolutas. Usar "
            "cuando el JSONL vaya a distribuirse en HF Hub o montarse "
            "en otro entorno (Colab) donde las rutas absolutas no sirven."
        ),
    )
    return parser.parse_args()


def main() -> int:
    """Punto de entrada: orquesta lectura, validacion, procesamiento y resumen.

    Returns:
        0 en exito, 1 si hubo un error de entrada (parquet inexistente
        o columnas faltantes).
    """
    args = parse_args()

    # 1. Verificar que el parquet existe.
    if not args.parquet.exists():
        print(
            f"ERROR: no existe el parquet en {args.parquet.resolve()}",
            file=sys.stderr,
        )
        return 1

    # 2. Cargar el parquet y mostrar su forma basica.
    print(f"Leyendo parquet: {args.parquet.resolve()}")
    df = pd.read_parquet(args.parquet)
    print(f"  filas totales: {len(df)}")
    print(f"  columnas: {list(df.columns)}")

    # 3. Validar que estan las columnas que build_pair necesita.
    required_cols = {"frame_path", "primary_instruction", "split"}
    missing = required_cols - set(df.columns)
    if missing:
        print(
            f"ERROR: columnas faltantes en el parquet: {sorted(missing)}",
            file=sys.stderr,
        )
        return 1

    # 4. Procesar cada split.
    mode = "dry-run" if args.dry_run else "escritura"
    print(f"\nGenerando ejemplos (modo {mode}):")
    train_rows, train_examples = process_split(
        df, SPLIT_TRAIN, args.out_dir, TRAIN_FILENAME, args.dry_run,
        relative_paths=args.relative_paths,
    )
    val_rows, val_examples = process_split(
        df, SPLIT_VAL, args.out_dir, VAL_FILENAME, args.dry_run,
        relative_paths=args.relative_paths,
    )

    # 5. Resumen total.
    print("\nResumen:")
    print(f"  train: {train_rows} filas -> {train_examples} ejemplos")
    print(f"  val:   {val_rows} filas -> {val_examples} ejemplos")
    print(
        f"  total: {train_rows + val_rows} filas -> "
        f"{train_examples + val_examples} ejemplos"
    )

    return 0


if __name__ == "__main__":
    sys.exit(main())

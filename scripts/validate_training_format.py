"""
validate_training_format.py

Smoke test: verifica que los JSONL producidos por
src/data/prepare_for_training.py son aceptados por el processor de
Qwen2.5-VL-3B-Instruct.

Carga el AutoProcessor (tokenizer + chat template, sin los pesos del
modelo) y aplica apply_chat_template a las primeras N muestras del
train.jsonl. Si el template no soporta el formato que usamos, truena
aqui con un error claro, en vez de descubrirlo en Colab a medio training.

NO carga imagenes ni hace tokenizacion completa; eso se hace en el
Paso 12 con el modelo real. Esto es un chequeo barato de estructura.

Uso:
    python scripts/validate_training_format.py
    python scripts/validate_training_format.py --n 10
    python scripts/validate_training_format.py --jsonl data/processed/val.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from transformers import AutoProcessor


MODEL_ID: str = "Qwen/Qwen2.5-VL-3B-Instruct"
DEFAULT_JSONL: Path = Path("data/processed/train.jsonl")
DEFAULT_N: int = 5


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Valida formato de JSONL contra el processor de Qwen2.5-VL."
    )
    parser.add_argument(
        "--jsonl",
        type=Path,
        default=DEFAULT_JSONL,
        help=f"Archivo JSONL a validar (default: {DEFAULT_JSONL}).",
    )
    parser.add_argument(
        "--n",
        type=int,
        default=DEFAULT_N,
        help=f"Cuantas lineas validar (default: {DEFAULT_N}).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if not args.jsonl.exists():
        print(f"ERROR: no existe el JSONL en {args.jsonl.resolve()}", file=sys.stderr)
        return 1

    print(f"Cargando processor: {MODEL_ID}")
    print("(primera vez descarga ~100-200 MB al cache de HuggingFace)")
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    print("  processor cargado OK\n")

    print(f"Validando primeras {args.n} lineas de {args.jsonl}:")
    ok = 0
    errors = 0
    with args.jsonl.open("r", encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if i >= args.n:
                break
            try:
                example = json.loads(line)
                messages = example["messages"]
                rendered = processor.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=False,
                )
                print(f"  [{i}] OK  ({len(rendered)} chars de texto renderizado)")
                ok += 1
            except Exception as e:
                print(f"  [{i}] FALLO: {type(e).__name__}: {e}", file=sys.stderr)
                errors += 1

    print(f"\nResumen: {ok} exitos, {errors} fallos de {ok + errors} evaluados.")

    if errors > 0:
        print(
            "Algun formato no es aceptado por el processor. Revisa el "
            "build_message de src/data/prepare_for_training.py.",
            file=sys.stderr,
        )
        return 1

    # Muestra la primera renderizacion para que veas como queda el prompt real.
    print("\n--- Ejemplo de prompt renderizado (primera linea) ---")
    with args.jsonl.open("r", encoding="utf-8") as fh:
        first = json.loads(fh.readline())
        rendered = processor.apply_chat_template(
            first["messages"],
            tokenize=False,
            add_generation_prompt=False,
        )
        print(rendered)
    print("--- fin del ejemplo ---")

    return 0


if __name__ == "__main__":
    sys.exit(main())

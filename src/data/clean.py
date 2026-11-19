"""
clean.py — Pipeline de limpieza y preparación del dataset Galaxea.

Lee las tareas descargadas en data/raw/lerobot/, aplica el filtrado de
dirty data documentado en el EDA (notebooks/01_eda_subset.ipynb) y genera:

1. data/processed/frames/<task>/episode_<NNNNNN>.png
   Un frame representativo (medio) por episodio, cámara head_rgb.

2. data/processed/pairs.parquet
   Manifiesto con columnas:
     - frame_path: ruta relativa al PNG
     - source_task: nombre de la tarea
     - episode_index: índice del episodio
     - length_frames: duración original
     - primary_instruction: instrucción principal (ground truth)
     - all_instructions: lista de todas las instrucciones válidas (JSON)
     - split: train/val

3. Resumen en consola con estadísticas del procesamiento.

Uso:
    python src/data/clean.py
    python src/data/clean.py --dry-run     # no escribe archivos, solo reporta
    python src/data/clean.py --force       # re-procesa aunque exista
"""

import argparse
import json
from pathlib import Path
from collections import Counter

import pandas as pd
import imageio.v3 as iio
from tqdm import tqdm


# ============================================================
# CONFIGURACIÓN
# ============================================================

# Rutas base del proyecto (relativas al script)
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "lerobot"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FRAMES_DIR = PROCESSED_DIR / "frames"
PAIRS_PATH = PROCESSED_DIR / "pairs.parquet"

# Cámara que usamos como input del modelo
CAMERA_KEY = "observation.images.head_rgb"

# Etiquetas de calidad que NO son instrucciones (filtro del EDA)
QUALITY_LABELS = {"qualified", "unqualified", "good", "bad"}

# Split train/val
VAL_RATIO = 0.20
RANDOM_SEED = 42


# ============================================================
# FUNCIONES DE PARSING
# ============================================================

def parse_task_entry(task_text: str) -> dict:
    """
    Parsea una entrada bilingüe 'texto_chino@texto_inglés' de tasks.jsonl.
    Retorna dict con:
        raw: texto original
        is_valid: bool
        english: parte en inglés (None si inválido)
        reason_invalid: razón si es inválido
    """
    result = {
        "raw": task_text,
        "is_valid": False,
        "english": None,
        "reason_invalid": None,
    }

    # Filtro 1: etiqueta de calidad sola
    if task_text.lower().strip() in QUALITY_LABELS:
        result["reason_invalid"] = "quality_label"
        return result

    # Filtro 2: sin separador bilingüe
    if "@" not in task_text:
        result["reason_invalid"] = "no_separator"
        return result

    # Separar
    parts = task_text.split("@", 1)
    english_part = parts[1].strip()

    # Filtro 3: inglés vacío
    if not english_part:
        result["reason_invalid"] = "empty_english"
        return result

    # Filtro 4: inglés es solo quality label
    if english_part.lower() in QUALITY_LABELS:
        result["reason_invalid"] = "english_is_quality_label"
        return result

    result["is_valid"] = True
    result["english"] = english_part
    return result


def load_episodes_for_task(task_dir: Path) -> list[dict]:
    """
    Lee meta/episodes.jsonl de una tarea y extrae las instrucciones válidas.
    Retorna lista de dicts con:
        episode_index, length_frames, all_instructions, primary_instruction
    """
    episodes_path = task_dir / "meta" / "episodes.jsonl"

    if not episodes_path.exists():
        print(f"No existe {episodes_path}")
        return []

    episodes = []
    with open(episodes_path, "r", encoding="utf-8") as f:
        for line in f:
            entry = json.loads(line)

            # Filtrar sus tasks: quedarse solo con las válidas
            raw_tasks = entry.get("tasks", [])
            valid_instructions = []
            for raw_task in raw_tasks:
                parsed = parse_task_entry(raw_task)
                if parsed["is_valid"]:
                    valid_instructions.append(parsed["english"])

            episodes.append({
                "episode_index": entry["episode_index"],
                "length_frames": entry["length"],
                "all_instructions": valid_instructions,
                "primary_instruction": valid_instructions[0] if valid_instructions else None,
            })

    return episodes


# ============================================================
# EXTRACCIÓN DE FRAMES
# ============================================================

def get_video_path(task_dir: Path, episode_index: int) -> Path:
    """Construye la ruta al MP4 de head_rgb para un episodio dado."""
    return (
        task_dir / "videos" / "chunk-000" / CAMERA_KEY 
        / f"episode_{episode_index:06d}.mp4"
    )


def extract_middle_frame(video_path: Path, total_frames: int):
    """
    Extrae el frame del medio de un video AV1.

    No usamos props.shape[0] porque AV1 devuelve nframes=inf.
    El total_frames correcto viene del episodes.jsonl.

    Retorna el frame como numpy array (H, W, 3) uint8, o None si falla.
    """
    middle_idx = total_frames // 2

    try:
        frame = iio.imread(video_path, index=middle_idx, plugin="FFMPEG")
        return frame
    except Exception as e:
        print(f"Error leyendo {video_path.name} frame {middle_idx}: {e}")
        return None


def save_frame_as_png(frame, output_path: Path) -> bool:
    """Guarda un frame numpy como PNG. Retorna True si tuvo éxito."""
    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        iio.imwrite(output_path, frame)
        return True
    except Exception as e:
        print(f"Error guardando {output_path.name}: {e}")
        return False

# ============================================================
# PIPELINE PRINCIPAL
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="Pipeline de limpieza del subset Galaxea")
    parser.add_argument("--dry-run", action="store_true",
                        help="No escribe archivos, solo reporta qué haría")
    parser.add_argument("--force", action="store_true",
                        help="Re-procesa aunque ya exista pairs.parquet")
    args = parser.parse_args()

    # ============================================================
    # 1. Validaciones previas
    # ============================================================
    print("=" * 70)
    print("Pipeline de limpieza — Galaxea Open-World subset")
    print("=" * 70)
    print(f"RAW_DIR:       {RAW_DIR}")
    print(f"PROCESSED_DIR: {PROCESSED_DIR}")
    print(f"Modo:          {'DRY-RUN (no escribe archivos)' if args.dry_run else 'REAL'}")
    print()

    if not RAW_DIR.exists():
        print(f"No existe {RAW_DIR}. Corre scripts/download_subset.py primero.")
        return 1

    if PAIRS_PATH.exists() and not args.force and not args.dry_run:
        print(f"Ya existe {PAIRS_PATH}. Usa --force para re-procesar.")
        return 1

    task_dirs = sorted([d for d in RAW_DIR.iterdir() if d.is_dir()])
    if not task_dirs:
        print(f"No hay carpetas de tareas en {RAW_DIR}")
        return 1

    print(f"Tareas detectadas: {len(task_dirs)}")
    for d in task_dirs:
        print(f"   - {d.name}")
    print()

    # ============================================================
    # 2. Procesamiento
    # ============================================================
    all_rows = []
    stats = Counter()

    for task_dir in task_dirs:
        print(f"\nProcesando {task_dir.name}")

        episodes = load_episodes_for_task(task_dir)
        stats["episodes_total"] += len(episodes)

        # Filtrar episodios sin instrucción válida
        valid_episodes = [e for e in episodes if e["primary_instruction"] is not None]
        skipped_no_instruction = len(episodes) - len(valid_episodes)
        stats["episodes_skipped_no_instruction"] += skipped_no_instruction

        if skipped_no_instruction:
            print(f"{skipped_no_instruction} episodios sin instrucción válida (saltados)")

        # Extraer frame y construir fila para cada episodio válido
        for ep in tqdm(valid_episodes, desc=f"   Frames", leave=False):
            ep_idx = ep["episode_index"]
            video_path = get_video_path(task_dir, ep_idx)

            if not video_path.exists():
                stats["episodes_skipped_no_video"] += 1
                continue

            # Ruta destino del PNG
            png_relative = Path("frames") / task_dir.name / f"episode_{ep_idx:06d}.png"
            png_absolute = PROCESSED_DIR / png_relative

            # Si no es dry-run, extraer y guardar el frame
            if not args.dry_run:
                # Si ya existe el PNG y no es --force, no re-extraer (idempotencia)
                if not png_absolute.exists() or args.force:
                    frame = extract_middle_frame(video_path, ep["length_frames"])
                    if frame is None:
                        stats["episodes_skipped_frame_error"] += 1
                        continue
                    if not save_frame_as_png(frame, png_absolute):
                        stats["episodes_skipped_save_error"] += 1
                        continue
                else:
                    stats["episodes_frame_cached"] += 1

            # Agregar fila al manifiesto
            all_rows.append({
                "frame_path": str(png_relative).replace("\\", "/"),  # POSIX en Parquet
                "source_task": task_dir.name,
                "episode_index": ep_idx,
                "length_frames": ep["length_frames"],
                "primary_instruction": ep["primary_instruction"],
                "all_instructions": json.dumps(ep["all_instructions"], ensure_ascii=False),
                "num_instructions": len(ep["all_instructions"]),
            })
            stats["episodes_processed"] += 1

    # ============================================================
    # 3. Construir DataFrame y hacer split train/val
    # ============================================================
    print()
    print("=" * 70)
    print("Resumen del procesamiento")
    print("=" * 70)

    for key, value in stats.items():
        print(f"   {key:40s} {value:5d}")

    if not all_rows:
        print("\nNo se procesó ningún episodio. Nada que guardar.")
        return 1

    df = pd.DataFrame(all_rows)

    # Split train/val ESTRATIFICADO por source_task
    # Garantiza que ambos splits tengan muestras de las 4 tareas
    print(f"\nHaciendo split train/val (val_ratio={VAL_RATIO}, seed={RANDOM_SEED})...")

    df["split"] = "train"
    for task_name, group in df.groupby("source_task"):
        n_val = max(1, int(len(group) * VAL_RATIO))
        val_sample = group.sample(n=n_val, random_state=RANDOM_SEED)
        df.loc[val_sample.index, "split"] = "val"

    split_counts = df["split"].value_counts()
    print(f"train: {split_counts.get('train', 0)} muestras")
    print(f"val: {split_counts.get('val', 0)} muestras")

    print("\nDistribución por tarea y split:")
    print(df.groupby(["source_task", "split"]).size().unstack(fill_value=0))

    # ============================================================
    # 4. Guardar el manifiesto
    # ============================================================
    if args.dry_run:
        print("\n(DRY-RUN) No se escribe pairs.parquet.")
    else:
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        df.to_parquet(PAIRS_PATH, index=False)
        parquet_size_kb = PAIRS_PATH.stat().st_size / 1024
        print(f"\nGuardado: {PAIRS_PATH}  ({parquet_size_kb:.1f} KB)")
        print(f"Filas: {len(df)}")
        print(f"Columnas: {list(df.columns)}")

    print("\nPipeline completo.")
    return 0


if __name__ == "__main__":
    exit(main())

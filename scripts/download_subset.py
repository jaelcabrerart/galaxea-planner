"""
Script de descarga del subset del dataset Galaxea Open-World.

Descarga 4 tareas representativas seleccionadas por diversidad de escenario
y tamaño manejable (~7.7 GB total):
  - Make_The_Bed_20250730_012       (residencial / habitación)
  - Clean_The_Sink_20250730_012     (residencial / cocina-baño)
  - Arrange_The_Tray_20250822_013   (catering / retail)
  - Turn_On_Off_The_Light_20250619_001 (corta, residencial / oficina)

Los archivos se guardan en data/raw/ (ignorado por git).

Uso:
    python scripts/download_subset.py
"""

import os
import shutil
from pathlib import Path
from dotenv import load_dotenv
from huggingface_hub import hf_hub_download

# ============================================
# Configuración
# ============================================
REPO_ID = "OpenGalaxea/Open-Galaxea-Dataset"
REPO_TYPE = "dataset"

# Lista de archivos a descargar (sin el prefijo lerobot/)
TARGET_ARCHIVES = [
    "Make_The_Bed_20250730_012.tar.gz",
    "Clean_The_Sink_20250730_012.tar.gz",
    "Arrange_The_Tray_20250822_013.tar.gz",
    "Turn_On_Off_The_Light_20250619_001.tar.gz", #534 MB-prueba
]

# Carpeta de destino
PROJECT_ROOT = Path(__file__).parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"

# Tamaño estimado total (para verificar espacio)
ESTIMATED_SIZE_GB = 8  # con margen

# ============================================
# Validaciones previas
# ============================================
load_dotenv()
token = os.getenv("HF_TOKEN")

if not token:
    print("ERROR: HF_TOKEN no encontrado en .env")
    exit(1)

# Crear la carpeta si no existe
RAW_DIR.mkdir(parents=True, exist_ok=True)

# Verificar espacio en disco
disk_stats = shutil.disk_usage(RAW_DIR)
free_gb = disk_stats.free / (1024 ** 3)

print(f"Carpeta destino: {RAW_DIR}")
print(f"Espacio libre en disco: {free_gb:.1f} GB")
print(f"Tamaño estimado de descarga: ~{ESTIMATED_SIZE_GB} GB")
print()

if free_gb < ESTIMATED_SIZE_GB * 1.5:  # 1.5x de margen
    print(f"DVERTENCIA: Poco espacio libre. Se recomiendan al menos {ESTIMATED_SIZE_GB * 1.5:.0f} GB.")
    respuesta = input("¿Continuar de todos modos? (s/n): ")
    if respuesta.lower() != 's':
        print("Cancelado.")
        exit(0)

# ============================================
# Descarga
# ============================================
print(f"Comenzando descarga de {len(TARGET_ARCHIVES)} archivos...")
print()

total_downloaded_mb = 0
for i, archive in enumerate(TARGET_ARCHIVES, 1):
    archive_path = f"lerobot/{archive}"
    print(f"[{i}/{len(TARGET_ARCHIVES)}] Descargando {archive}...")

    try:
        local_path = hf_hub_download(
            repo_id=REPO_ID,
            filename=archive_path,
            repo_type=REPO_TYPE,
            local_dir=str(RAW_DIR),
            token=token,
        )

        size_mb = Path(local_path).stat().st_size / (1024 * 1024)
        total_downloaded_mb += size_mb
        print(f"Guardado: {local_path}")
        print(f"Tamaño: {size_mb:.1f} MB")
        print()

    except Exception as e:
        print(f"Error descargando {archive}: {e}")
        print()

# ============================================
# Resumen
# ============================================
print("=" * 60)
print(f"Descarga completa")
print(f"Archivos descargados: {len(TARGET_ARCHIVES)}")
print(f"Tamaño total: {total_downloaded_mb / 1024:.2f} GB")
print(f"Ubicación: {RAW_DIR}")
print()
print("Próximo paso: descomprimir los archivos con:")
print(f"ls {RAW_DIR}/lerobot/")

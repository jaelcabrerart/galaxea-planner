"""

Script de reconocimiento sin descargar: explora la estructura del dataset
Galaxea Open-World sin bajar su contenido.

Uso:
    python scripts/explore_dataset.py
"""

import os
from dotenv import load_dotenv
from huggingface_hub import HfApi
from collections import defaultdict

# Cargar token
load_dotenv()
token = os.getenv("HF_TOKEN")

if not token:
    print("ERROR: HF_TOKEN no encontrado en .env")
    exit(1)

# Conectarse a HuggingFace
api = HfApi(token=token)
REPO_ID = "OpenGalaxea/Open-Galaxea-Dataset"
REPO_TYPE = "dataset"

print(f"Explorando {REPO_ID}...")
print()

# Listar todos los archivos del repo
try:
    all_files = api.list_repo_files(repo_id=REPO_ID, repo_type=REPO_TYPE)
except Exception as e:
    print(f"Error accediendo al dataset: {e}")
    print("¿Aceptaste los términos en https://huggingface.co/datasets/OpenGalaxea/Open-Galaxea-Dataset ?")
    exit(1)

print(f"Total de archivos en el repo: {len(all_files)}")

# Filtrar solo los tar.gz de tareas (viven en lerobot/)
task_archives = [f for f in all_files if f.startswith("lerobot/") and f.endswith(".tar.gz")]
print(f"Archivos de tareas (.tar.gz): {len(task_archives)}")
print()

# Clasificar tareas por prefijo (ej: "Clean_The_Mirror", "Adjust_The_Air_Conditioner")
task_categories = defaultdict(list)
for archive in task_archives:
    # Extraer nombre de tarea sin la ruta ni el timestamp final
    name = archive.replace("lerobot/", "").replace(".tar.gz", "")
    # El nombre suele ser Tarea_YYYYMMDD_NNN
    parts = name.rsplit("_", 2)
    task_name = parts[0] if len(parts) >= 3 else name
    task_categories[task_name].append(archive)

print(f"Tipos de tareas únicas: {len(task_categories)}")
print()
print("Primeras 20 categorías de tareas (ordenadas alfabéticamente):")
print()
for i, (task, archives) in enumerate(sorted(task_categories.items())[:20], 1):
    print(f"   {i:2d}. {task}  ({len(archives)} versiones)")

print()

# Obtener info detallada de los primeros 5 archivos (tamaño)
print("Analizando tamaño de los 227 archivos (esto puede tardar entre 2 y 3 min):")
print()

archive_sizes = []
from huggingface_hub import HfFileSystem
fs = HfFileSystem(token=token)

from tqdm import tqdm
for archive in tqdm(task_archives, desc="Consultando tamaños"):
    full_path = f"datasets/{REPO_ID}/{archive}"
    try:
        info = fs.info(full_path)
        archive_sizes.append((archive, info["size"]))
    except Exception as e:
        pass  # Silencioso: ignoramos archivos que fallen

# Ordenar por tamaño
archive_sizes.sort(key=lambda x: x[1])

# Stats generales
total_size_gb = sum(s for _, s in archive_sizes) / 1e9
avg_size_gb = total_size_gb / len(archive_sizes) if archive_sizes else 0

print()
print(f"Estadísticas completas:")
print(f"Archivos consultados: {len(archive_sizes)}")
print(f"Tamaño total real: {total_size_gb:.1f} GB")
print(f"Promedio por archivo: {avg_size_gb:.1f} GB")
print(f"Archivo más chico: {archive_sizes[0][1] / 1e9:.1f} GB  ({archive_sizes[0][0].replace('lerobot/', '')})")
print(f"Archivo más grande: {archive_sizes[-1][1] / 1e9:.1f} GB  ({archive_sizes[-1][0].replace('lerobot/', '')})")
print()

# Los 20 más chicos
print("20 archivos más pequeños (buenos candidatos para descarga):")
print()
for archive, size in archive_sizes[:20]:
    size_mb = size / (1024 * 1024)
    name = archive.replace("lerobot/", "").replace(".tar.gz", "")
    print(f"{size_mb:>8.1f} MB  {name}")

print()
print("Reconocimiento completo. Siguiente paso: elegir 3-4 archivos para descargar.")

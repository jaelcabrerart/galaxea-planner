"""
Script de prueba: verifica que el token de HuggingFace está bien configurado
y que podemos autenticarnos con la API.

Uso:
    python scripts/test_hf_token.py
"""

import os
from dotenv import load_dotenv
from huggingface_hub import HfApi

# Carga las variables de entorno desde el archivo .env
load_dotenv()

# Lee el token
token = os.getenv("HF_TOKEN")

if not token:
    print("❌ ERROR: HF_TOKEN no se encontró en .env")
    print("   Verifica que el archivo .env existe y tiene HF_TOKEN=hf_...")
    exit(1)

print(f"✅ Token cargado desde .env (empieza con: {token[:10]}...)")

# Se conecta a HuggingFace y pide info del usuario
api = HfApi(token=token)

try:
    user_info = api.whoami()
    print(f"✅ Autenticación exitosa")
    print(f"   Usuario: {user_info['name']}")
    print(f"   Email: {user_info.get('email', 'no disponible')}")
    print(f"   Tipo: {user_info.get('type', 'no disponible')}")
except Exception as e:
    print(f"❌ Error autenticando con HuggingFace:")
    print(f"   {e}")
    exit(1)

print()
print("🎉 Todo listo. El token funciona correctamente.")

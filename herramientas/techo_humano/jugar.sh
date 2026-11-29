#!/usr/bin/env bash
# Abre el etiquetado de carteles (Poster2Movie) en macOS o Linux.
# Uso: bash jugar.sh   (o doble clic en jugar.command en macOS)
cd "$(dirname "$0")" || exit 1

PY=""
for candidato in python3 python; do
    if command -v "$candidato" >/dev/null 2>&1; then PY="$candidato"; break; fi
done
if [ -z "$PY" ]; then
    echo "No encuentro Python 3. Instálalo desde https://www.python.org/downloads/"
    read -r -p "Enter para salir"; exit 1
fi

if ! "$PY" -c "import tkinter" >/dev/null 2>&1; then
    echo "A tu Python le falta tkinter."
    echo "  Ubuntu/Debian: sudo apt install python3-tk"
    echo "  macOS (Homebrew): brew install python-tk"
    read -r -p "Enter para salir"; exit 1
fi

if ! "$PY" -c "import PIL" >/dev/null 2>&1; then
    echo "Instalando Pillow (solo la primera vez)..."
    "$PY" -m pip install --user pillow || "$PY" -m pip install --user --break-system-packages pillow || {
        echo "No se pudo instalar Pillow. Corre a mano: $PY -m pip install pillow"
        read -r -p "Enter para salir"; exit 1
    }
fi

"$PY" etiquetar.py

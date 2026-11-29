@echo off
rem Abre el etiquetado de carteles (Poster2Movie). Doble clic en este archivo.
chcp 65001 >nul
cd /d "%~dp0"

set "PY="
where py >nul 2>nul && set "PY=py -3"
if not defined PY (
    where python >nul 2>nul && set "PY=python"
)
if not defined PY (
    echo No encuentro Python. Instalalo desde https://www.python.org/downloads/
    echo y marca la casilla "Add python.exe to PATH" durante la instalacion.
    pause
    exit /b 1
)

%PY% -c "import PIL" >nul 2>nul
if errorlevel 1 (
    echo Instalando Pillow ^(solo la primera vez^)...
    %PY% -m pip install --user pillow
    if errorlevel 1 (
        echo No se pudo instalar Pillow. Corre a mano:  %PY% -m pip install pillow
        pause
        exit /b 1
    )
)

%PY% etiquetar.py
if errorlevel 1 pause

@echo off
title DaVinci Resolve Silence Remover - Установка
chcp 65001 >nul
cd /d "%~dp0"

echo ========================================================
echo    DaVinci Resolve Silence Remover (AI)
echo    Автоматическая установка для DaVinci Resolve 20 / 21
echo ========================================================
echo.

:: 1. Проверка наличия Python
python --version >nul 2>&1
if errorlevel 1 (
    echo [ОШИБКА] Python не найден в системе!
    echo Пожалуйста, установите Python 3.10+ с сайта python.org
    echo ОБЯЗАТЕЛЬНО поставьте галочку "Add python.exe to PATH" при установке.
    echo.
    pause
    exit /b 1
)

echo [1/3] Установка необходимых библиотек (onnxruntime, av, numpy, keyboard, pynput)...
python -m pip install -r requirements.txt
if errorlevel 1 (
    echo [ОШИБКА] Не удалось установить зависимости.
    pause
    exit /b 1
)

echo [2/3] Проверка нейросети Silero VAD v5...
if not exist "silero_vad.onnx" (
    echo Скачивание модели silero_vad.onnx...
    python -c "import urllib.request; urllib.request.urlretrieve('https://raw.githubusercontent.com/snakers4/silero-vad/master/src/silero_vad/data/silero_vad.onnx', 'silero_vad.onnx')"
)
echo Модель готова.

echo [3/3] Интеграция в меню DaVinci Resolve...
set "TARGET_DIR=%APPDATA%\Blackmagic Design\DaVinci Resolve\Support\Fusion\Scripts"
if not exist "%TARGET_DIR%" mkdir "%TARGET_DIR%"
if not exist "%TARGET_DIR%\Edit" mkdir "%TARGET_DIR%\Edit"

:: Создание ярлыка/скрипта в папке DaVinci
python -c "
import os, sys
base = os.path.abspath('.')
target_py = os.path.expandvars(r'%%APPDATA%%\Blackmagic Design\DaVinci Resolve\Support\Fusion\Scripts\Silence_Remover.py')
code = f'''#!/usr/bin/env python
import sys, os
proj = r\"{base}\"
if proj not in sys.path: sys.path.insert(0, proj)
try:
    from src.main import run_silence_removal_pipeline
    from src.ui import DarkSilenceRemoverUI
    ui = DarkSilenceRemoverUI(on_process_callback=run_silence_removal_pipeline)
    ui.build()
    ui.show()
    ui._on_remove_clicked()
    ui.root.mainloop()
except Exception as e:
    import traceback
    traceback.print_exc()
'''
with open(target_py, 'w', encoding='utf-8') as f:
    f.write(code)

edit_py = os.path.expandvars(r'%%APPDATA%%\Blackmagic Design\DaVinci Resolve\Support\Fusion\Scripts\Edit\Silence_Remover.py')
with open(edit_py, 'w', encoding='utf-8') as f:
    f.write(code)
print('Скрипт успешно установлен в DaVinci Resolve!')
"

echo.
echo ========================================================
echo  ✅ Установка успешно завершена!
echo.
echo  Как запускать:
echo   1. В DaVinci: меню Workspace -> Scripts -> Silence_Remover
echo   2. Или через start.bat (служба глобальной горячей клавиши Alt+S)
echo ========================================================
echo.
pause

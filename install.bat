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

echo [1/4] Установка необходимых библиотек (onnxruntime, av, numpy, keyboard, pynput)...
python -m pip install -r requirements.txt
if errorlevel 1 (
    echo [ОШИБКА] Не удалось установить зависимости.
    pause
    exit /b 1
)

echo [2/4] Проверка нейросети Silero VAD v5...
if not exist "silero_vad.onnx" (
    echo Скачивание модели silero_vad.onnx...
    python -c "import urllib.request; urllib.request.urlretrieve('https://raw.githubusercontent.com/snakers4/silero-vad/master/src/silero_vad/data/silero_vad.onnx', 'silero_vad.onnx')"
)
echo Модель готова.

echo [3/4] Интеграция в меню DaVinci Resolve...
set "TARGET_DIR=%APPDATA%\Blackmagic Design\DaVinci Resolve\Support\Fusion\Scripts"
if not exist "%TARGET_DIR%" mkdir "%TARGET_DIR%"

:: Очистка дубликатов из старых папок
if exist "%TARGET_DIR%\Edit\Silence_Remover.py" del /f /q "%TARGET_DIR%\Edit\Silence_Remover.py" >nul 2>&1
if exist "%PROGRAMDATA%\Blackmagic Design\DaVinci Resolve\Fusion\Scripts\Silence_Remover.py" del /f /q "%PROGRAMDATA%\Blackmagic Design\DaVinci Resolve\Fusion\Scripts\Silence_Remover.py" >nul 2>&1
if exist "%PROGRAMDATA%\Blackmagic Design\DaVinci Resolve\Fusion\Scripts\Edit\Silence_Remover.py" del /f /q "%PROGRAMDATA%\Blackmagic Design\DaVinci Resolve\Fusion\Scripts\Edit\Silence_Remover.py" >nul 2>&1

:: Скопировать один единственный bridge-скрипт
copy /y "src\bridge.py" "%TARGET_DIR%\Silence_Remover.py" >nul 2>&1

echo [4/4] Создание ярлыка на рабочем столе...
powershell -ExecutionPolicy Bypass -File create_shortcuts.ps1

echo.
echo ========================================================
echo  ✅ Установка успешно завершена!
echo.
echo  Как пользоваться:
echo   1. Нажмите Alt+S (или Alt+Ы) в любой момент
echo   2. Или запустите с рабочего стола: 'Silence Remover AI'
echo   3. Или в DaVinci: меню Workspace -> Scripts -> Silence_Remover
echo.
echo   Откроется панель с настройками.
echo   Нажмите 'Удалить тишину' (или Enter).
echo   Для отмены нарезки нажмите Ctrl+Z!
echo ========================================================
echo.
pause

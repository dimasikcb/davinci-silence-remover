@echo off
title DaVinci Resolve Silence Remover (AI)
chcp 65001 >nul
cd /d "%~dp0"

echo ========================================================
echo    DaVinci Resolve Silence Remover (AI)
echo    Горячая клавиша: Alt + S (или Alt + Ы)
echo ========================================================
echo.
echo Запуск службы горячих клавиш и панели...
echo.

python src\main.py
if errorlevel 1 (
    echo.
    echo [!] Произошла ошибка. Нажмите любую клавишу для выхода.
    pause
)

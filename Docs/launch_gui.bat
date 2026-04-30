@echo off
REM Triton Pipeline Builder - GUI Launch Script (Windows)
REM This script launches the tkinter GUI application

setlocal enabledelayedexpansion

echo.
echo ============================================================
echo         Triton Pipeline Builder - GUI Application
echo ============================================================
echo.

REM Check if Python is installed
python --version >nul 2>&1
if errorlevel 1 (
    echo Error: Python is not installed or not in PATH
    echo.
    echo Please install Python 3.8+ from https://www.python.org/
    pause
    exit /b 1
)

REM Check if model_repository exists
if not exist "model_repository\" (
    echo Warning: model_repository directory not found in current location
    echo.
    echo The tool will attempt to find it automatically.
    echo.
)

REM Check if tkinter is available
python -c "import tkinter" >nul 2>&1
if errorlevel 1 (
    echo Error: tkinter is not installed
    echo.
    echo tkinter is required for the GUI. It's included with Python on Windows.
    echo If you installed Python with "pip" or minimal install, reinstall Python
    echo and make sure to check "tcl/tk and IDLE" during installation.
    echo.
    pause
    exit /b 1
)

echo Starting Pipeline Builder GUI...
echo.
echo The window will open in a few seconds...
echo.

python pipeline_builder.py

echo.
echo Pipeline Builder closed.
pause

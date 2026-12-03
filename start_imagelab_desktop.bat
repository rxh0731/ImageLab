@echo off
setlocal EnableExtensions
title ImageLab Desktop Launcher
cd /d "%~dp0"

set "IMAGELAB_PYTHON=%~dp0.venv\Scripts\python.exe"
set "IMAGELAB_PYTHONW=%~dp0.venv\Scripts\pythonw.exe"
if exist "%IMAGELAB_PYTHON%" goto :ready

where py >nul 2>nul
if not errorlevel 1 (
  set "BOOTSTRAP=py -3"
  goto :create
)
where python >nul 2>nul
if not errorlevel 1 (
  set "BOOTSTRAP=python"
  goto :create
)
echo [ERROR] Python was not found. Install Python 3.11 or newer.
goto :failed

:create
echo [ImageLab] Creating virtual environment...
%BOOTSTRAP% -m venv .venv
if errorlevel 1 goto :failed
echo [ImageLab] Installing dependencies...
"%IMAGELAB_PYTHON%" -m pip install -r requirements.txt
if errorlevel 1 goto :failed

:ready
"%IMAGELAB_PYTHON%" -c "import PIL, numpy, cv2, PySide6, tifffile, onnxruntime; import psd_tools; from importlib.metadata import version; assert tuple(int(x) for x in version('psd-tools').split('.')[:2]) >= (1, 27); assert tuple(int(x) for x in version('onnxruntime').split('.')[:2]) >= (1, 23)" >nul 2>nul
if not errorlevel 1 goto :launch
echo [ImageLab] Updating required dependencies...
"%IMAGELAB_PYTHON%" -m pip install -r requirements.txt
if errorlevel 1 goto :failed

:launch
if not exist "%IMAGELAB_PYTHONW%" (
  echo [ERROR] pythonw.exe is missing from .venv\Scripts. Repair the virtual environment.
  goto :failed
)
if not exist "uploads" mkdir uploads
if not exist "outputs" mkdir outputs
echo [ImageLab] Starting desktop application...
start "ImageLab Desktop" "%IMAGELAB_PYTHONW%" -m app.launcher
if errorlevel 1 goto :failed
exit /b 0

:failed
echo [ERROR] ImageLab setup failed.
if /i "%~1"=="--quiet" exit /b 1
pause
exit /b 1

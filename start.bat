@echo off
setlocal
cd /d "%~dp0"

echo ============================================================
echo  K3Q-Prime 7/8 Native - Local Start
echo ============================================================

where python >nul 2>nul
if errorlevel 1 (
  echo [FEHLER] Python wurde nicht gefunden. Bitte Python 3.10+ installieren und erneut starten.
  pause
  exit /b 1
)

set "K3Q_VENV=.venv"
if exist ".venv_rocm\Scripts\python.exe" (
  set "K3Q_VENV=.venv_rocm"
  echo [INFO] ROCm-Umgebung gefunden: .venv_rocm
)

if not exist "%K3Q_VENV%\Scripts\python.exe" (
  echo [1/4] Erstelle lokale Python-Umgebung %K3Q_VENV% ...
  python -m venv "%K3Q_VENV%"
  if errorlevel 1 (
    echo [FEHLER] Virtuelle Umgebung konnte nicht erstellt werden.
    pause
    exit /b 1
  )
)

echo [2/4] Aktiviere %K3Q_VENV% ...
call "%K3Q_VENV%\Scripts\activate.bat"
if errorlevel 1 (
  echo [FEHLER] %K3Q_VENV% konnte nicht aktiviert werden.
  pause
  exit /b 1
)

echo [3/4] Installiere/aktualisiere Abhaengigkeiten ...
python -m pip install --upgrade pip
pip install -r requirements.txt
if errorlevel 1 (
  echo [FEHLER] Requirements konnten nicht installiert werden.
  pause
  exit /b 1
)

echo [4/4] Starte WebUI ...
echo Browser: http://127.0.0.1:7860
start "" http://127.0.0.1:7860
python app.py

pause

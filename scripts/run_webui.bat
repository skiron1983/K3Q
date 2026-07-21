@echo off
cd /d %~dp0\..
if exist ".venv_rocm\Scripts\python.exe" (
  ".venv_rocm\Scripts\python.exe" app.py
) else if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" app.py
) else (
  python app.py
)

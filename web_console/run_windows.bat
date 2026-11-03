@echo off
rem Starts the IDS-MTran console at http://localhost:8000
rem Uses the GPU training venv when it exists (faster for large files), otherwise the CPU venv in backend\.venv.
cd /d %~dp0backend
set "GPU_PY=D:\AI_projects\cyber\ids-mtran\venv\Scripts\python.exe"
if exist "%GPU_PY%" (
  "%GPU_PY%" -c "import fastapi, uvicorn, multipart" 2>nul && set "PY=%GPU_PY%"
)
if not defined PY (
  if not exist .venv ( python -m venv .venv )
  call .venv\Scripts\activate
  pip install -q -r requirements.txt
  set "PY=python"
)
echo.
echo IDS-MTran console: open http://localhost:8000
"%PY%" -m uvicorn app.main:app --host 127.0.0.1 --port 8000

@echo off
if not exist "%~dp0backend\.venv\Scripts\python.exe" (
  echo Backend virtual environment not found at backend\.venv - see CLAUDE.md for setup instructions.
  pause
  exit /b 1
)

start "BrainSurgeon backend" cmd /k "cd /d %~dp0backend && .venv\Scripts\python.exe -m uvicorn main:app --reload"
start "BrainSurgeon frontend" cmd /k "cd /d %~dp0frontend && npm run dev"

echo Started backend (http://localhost:8000) and frontend (http://localhost:5173) in separate windows.
echo Close those windows (or Ctrl+C inside them) to stop the servers.

@echo off
echo ========================================================
echo Starting Gut Health Intelligence System
echo ========================================================
echo.

set ROOT_DIR=%~dp0

echo Starting FastAPI Backend on http://127.0.0.1:8000 ...
start "Gut Health Backend (FastAPI)" cmd /k "cd /d "%ROOT_DIR%" && python start_backend.py"

timeout /t 3 /nobreak >nul

echo Starting React Frontend on http://127.0.0.1:5173 ...
if exist "%ROOT_DIR%gut-health-prediction\frontend" (
    start "Gut Health Frontend (React Vite)" cmd /k "cd /d "%ROOT_DIR%gut-health-prediction\frontend" && npm run dev -- --host 127.0.0.1 --port 5173"
) else (
    start "Gut Health Frontend (React Vite)" cmd /k "cd /d "%ROOT_DIR%frontend" && npm run dev -- --host 127.0.0.1 --port 5173"
)

echo.
echo Both servers launched successfully!
echo Frontend application: http://127.0.0.1:5173/
echo Backend Swagger API:  http://127.0.0.1:8000/docs
echo ========================================================
pause

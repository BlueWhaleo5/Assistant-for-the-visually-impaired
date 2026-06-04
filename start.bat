@echo off
echo ============================================
echo  AI Visual Assistant - Starting Server
echo ============================================
echo.
echo Activating virtual environment (if exists)...
IF EXIST "venv\Scripts\activate.bat" (
    call venv\Scripts\activate.bat
)
echo.
echo Starting FastAPI server on http://localhost:8000
echo Press Ctrl+C to stop.
echo.
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload

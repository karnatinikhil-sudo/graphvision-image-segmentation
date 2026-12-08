@echo off
echo ========================================================
echo   GraphVision: Graph-Based Image Segmentation & Object Detection
echo ========================================================
echo.
echo Starting web server at http://127.0.0.1:8000...
echo.
.venv\Scripts\python.exe -m uvicorn backend.app:app --host 127.0.0.1 --port 8000 --reload
pause

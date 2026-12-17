@echo off
REM Double-click to start the demo. Your browser opens automatically.
REM Close this black window to stop the app.
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
    echo The packages are not installed yet. Double-click setup.bat first.
    pause
    exit /b 1
)
if not exist models\anfis.pt (
    echo The models are not trained yet. Run train_all.bat first.
    pause
    exit /b 1
)
.venv\Scripts\python.exe src\app.py
pause

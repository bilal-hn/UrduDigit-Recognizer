@echo off
REM Double-click to start the demo. Your browser opens automatically.
REM Close this black window to stop the app.
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
    echo The packages are not installed yet. Double-click setup.bat first.
    pause
    exit /b 1
)
if not defined URDU_DIGIT_RUN_DIR set "URDU_DIGIT_RUN_DIR=%CD%\runs\training"
for %%F in (cnn.pt anfis.pt gate_config.json) do (
    if not exist "%URDU_DIGIT_RUN_DIR%\%%F" (
        echo Missing %%F in "%URDU_DIGIT_RUN_DIR%". See the README for the training artifacts.
        pause
        exit /b 1
    )
)
.venv\Scripts\python.exe src\app.py
pause

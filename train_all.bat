@echo off
REM ---------------------------------------------------------------
REM  OPTIONAL: the trained models are already in the models folder.
REM  Run this only if you want to retrain (it overwrites models and results).
REM  Downloads the datasets (~60 MB) the first time.
REM  Step 1: CNN fine-tuning + cross-fitting (about 40-50 minutes on a laptop CPU;
REM          pre-training is skipped while models\cnn_pretrained.pt exists)
REM  Step 2: ANFIS + threshold + MLP gates, evaluation, graphs, rules
REM ---------------------------------------------------------------
cd /d "%~dp0"
.venv\Scripts\python.exe src\download_data.py || goto :error
.venv\Scripts\python.exe src\train_cnn.py || goto :error
.venv\Scripts\python.exe src\train_gates.py || goto :error
echo.
echo Done. See the results folder. Start the demo with run_demo.bat
pause
exit /b 0

:error
echo.
echo Something went wrong - read the message above.
pause
exit /b 1

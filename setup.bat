@echo off
REM ---------------------------------------------------------------
REM  One-time setup: creates the virtual environment (.venv) and
REM  installs the packages (about 1 GB download, 5-10 minutes).
REM  Uses uv if you have it, otherwise normal Python + pip.
REM  Download or train the model artifacts as described in the README.
REM ---------------------------------------------------------------
cd /d "%~dp0"

where uv >nul 2>nul
if %errorlevel%==0 (
    echo Using uv...
    uv venv .venv --python 3.11 || goto :error
    uv pip install --python .venv\Scripts\python.exe torch torchvision --index-url https://download.pytorch.org/whl/cpu || goto :error
    uv pip install --python .venv\Scripts\python.exe -r requirements.txt || goto :error
) else (
    echo uv not found, using Python + pip...
    where python >nul 2>nul || (
        echo Python is not installed. Install Python 3.11 or 3.12 from https://www.python.org
        echo and tick "Add python.exe to PATH" during the install. Then run this file again.
        goto :error
    )
    python -m venv .venv || goto :error
    .venv\Scripts\python.exe -m pip install --upgrade pip
    .venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu || goto :error
    .venv\Scripts\python.exe -m pip install -r requirements.txt || goto :error
)
echo.
echo Setup finished. Next: double-click run_demo.bat
pause
exit /b 0

:error
echo.
echo Setup failed - read the message above.
pause
exit /b 1

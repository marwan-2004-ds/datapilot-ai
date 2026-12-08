@echo off
rem Starts the app and installs what is missing on first use.
setlocal
cd /d "%~dp0"
set "PY="
if exist python_path.txt set /p PY=<python_path.txt
if not defined PY set "PY=python"
"%PY%" -c "import streamlit, sklearn, plotly, openpyxl" >nul 2>&1 || "%PY%" -m pip install -r requirements.txt
"%PY%" -m streamlit run app.py --server.headless false --server.address localhost
if errorlevel 1 pause

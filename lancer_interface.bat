@echo off
REM ======================================================================
REM  Lance l'interface du projet (Streamlit) dans le navigateur.
REM  Laisser la fenetre noire ouverte tant qu'on utilise l'interface.
REM ======================================================================
chcp 65001 >nul
cd /d "%~dp0"
set "PYTHONNOUSERSITE=1"
set "CONDA_ROOT="
for %%D in ("%USERPROFILE%\anaconda3" "%USERPROFILE%\miniforge3" "%USERPROFILE%\miniconda3" "%LOCALAPPDATA%\anaconda3" "%LOCALAPPDATA%\miniforge3" "%ProgramData%\anaconda3" "%ProgramData%\miniforge3") do (
    if not defined CONDA_ROOT if exist "%%~D\condabin\conda.bat" set "CONDA_ROOT=%%~D"
)
if not defined CONDA_ROOT (
    echo ECHEC : conda introuvable. Lance d'abord installer_et_lancer.bat
    pause
    exit /b 1
)
set "CONDA=%CONDA_ROOT%\condabin\conda.bat"

call "%CONDA%" run -n uq-assurance python -c "import streamlit" >nul 2>&1
if errorlevel 1 (
    echo Installation de Streamlit (une seule fois, 1 a 3 minutes^)...
    call "%CONDA%" install -n uq-assurance -c conda-forge --override-channels streamlit -y
)

echo.
echo  L'interface va s'ouvrir dans le navigateur (http://localhost:8501).
echo  Le premier chargement prend environ 1 minute.
echo  Pour arreter : fermer cette fenetre.
echo.
call "%CONDA%" run --no-capture-output -n uq-assurance streamlit run app\app.py --server.headless false --browser.gatherUsageStats false
pause

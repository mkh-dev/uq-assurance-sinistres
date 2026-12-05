@echo off
REM ======================================================================
REM  Installation complete + premier lancement du projet (Windows)
REM  Double-cliquer sur ce fichier. Un resume est ecrit dans setup_log.txt
REM ======================================================================
chcp 65001 >nul
cd /d "%~dp0"
set "LOG=%~dp0setup_log.txt"
REM Ne jamais melanger avec les paquets "pip --user" du Python installe sur Windows
set "PYTHONNOUSERSITE=1"
echo ==== DEBUT %date% %time% > "%LOG%"

echo.
echo  ================================================================
echo   Installation du projet : 10 a 20 minutes la premiere fois.
echo   NE FERME PAS cette fenetre, meme si rien ne bouge un moment.
echo  ================================================================
echo.

REM --- 1. Trouver ou installer conda -----------------------------------
set "CONDA_ROOT="
for %%D in ("%USERPROFILE%\anaconda3" "%USERPROFILE%\miniforge3" "%USERPROFILE%\miniconda3" "%LOCALAPPDATA%\anaconda3" "%LOCALAPPDATA%\miniforge3" "%LOCALAPPDATA%\miniconda3" "%ProgramData%\anaconda3" "%ProgramData%\miniforge3" "%ProgramData%\miniconda3") do (
    if not defined CONDA_ROOT if exist "%%~D\condabin\conda.bat" set "CONDA_ROOT=%%~D"
)

if not defined CONDA_ROOT (
    echo [1/5] conda absent : installation de Miniforge...
    echo ==== CONDA ABSENT : INSTALLATION DE MINIFORGE >> "%LOG%"
    winget install -e --id CondaForge.Miniforge3 --scope user --silent --accept-source-agreements --accept-package-agreements
    if exist "%USERPROFILE%\miniforge3\condabin\conda.bat" set "CONDA_ROOT=%USERPROFILE%\miniforge3"
)
if not defined CONDA_ROOT (
    echo ==== ECHEC : conda introuvable >> "%LOG%"
    echo ECHEC : conda introuvable. Installe Anaconda puis relance ce fichier.
    pause
    exit /b 1
)
set "CONDA=%CONDA_ROOT%\condabin\conda.bat"
echo [1/5] conda trouve : %CONDA_ROOT%
echo ==== CONDA TROUVE : %CONDA_ROOT% >> "%LOG%"
call "%CONDA%" --version >> "%LOG%" 2>&1

REM --- 2. Environnement du projet -------------------------------------
echo.
echo [2/5] Creation de l'environnement uq-assurance (PyMC inclus, environ 1 Go a telecharger)...
echo       Les barres de progression ci-dessous montrent l'avancement.
echo.
REM Si un environnement existe deja mais est incomplet (installation interrompue), on le supprime
call "%CONDA%" env list | findstr /c:"uq-assurance" >nul
if not errorlevel 1 (
    call "%CONDA%" run -n uq-assurance python -c "import pymc, sklearn, matplotlib" >nul 2>&1
    if errorlevel 1 (
        echo       Environnement incomplet detecte : suppression puis reinstallation.
        call "%CONDA%" env remove -n uq-assurance -y
    )
)

REM Nettoyage du cache (paquets corrompus par une installation interrompue)
call "%CONDA%" clean --packages --tarballs -y >nul 2>&1

call "%CONDA%" env list | findstr /c:"uq-assurance" >nul
if errorlevel 1 (
    call "%CONDA%" env create -f environment.yml
) else (
    call "%CONDA%" env update -f environment.yml --prune
)
if errorlevel 1 (
    echo ==== ECHEC creation environnement >> "%LOG%"
    echo ECHEC de la creation de l'environnement : voir les messages ci-dessus.
    pause
    exit /b 1
)
call "%CONDA%" run -n uq-assurance python -m ipykernel install --user --name uq-assurance --display-name "Python (uq-assurance)" --env PYTHONNOUSERSITE 1 >> "%LOG%" 2>&1
echo ==== ENVIRONNEMENT OK >> "%LOG%"

set "RUN=call "%CONDA%" run --no-capture-output -n uq-assurance"

REM --- 3. Versions ----------------------------------------------------
echo.
echo [3/5] Verification des versions...
echo ==== VERSIONS >> "%LOG%"
%RUN% python -c "import sys, numpy, pandas, sklearn, pymc, arviz; print(sys.version); print('numpy', numpy.__version__, numpy.__file__, '| pandas', pandas.__version__, '| sklearn', sklearn.__version__, '| pymc', pymc.__version__, '| arviz', arviz.__version__)" >> "%LOG%" 2>&1

REM --- 4. Tests -------------------------------------------------------
echo [4/5] Tests automatiques...
echo ==== TESTS >> "%LOG%"
%RUN% python -m pytest -q -p no:cacheprovider >> "%LOG%" 2>&1
if errorlevel 1 (echo ==== ECHEC TESTS >> "%LOG%") else (echo ==== TESTS OK >> "%LOG%")

REM --- 5. Vraies donnees + figures ------------------------------------
echo [5/5] Telechargement des vraies donnees et creation des graphiques (1 a 3 min)...
echo ==== DONNEES REELLES + FIGURES >> "%LOG%"
%RUN% python -m src.eda >> "%LOG%" 2>&1
if errorlevel 1 (echo ==== ECHEC EDA >> "%LOG%") else (echo ==== EDA OK >> "%LOG%")

echo ==== FIN %date% %time% >> "%LOG%"
echo.
echo  ================================================================
echo   TERMINE. Resume :
findstr /b "====" "%LOG%"
echo  ================================================================
echo.
pause

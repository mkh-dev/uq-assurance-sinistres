@echo off
REM ======================================================================
REM  Execute toute la partie Membre 1 sur les vraies donnees :
REM  tests, donnees + EDA, GLM provisoire, notebooks 01, 04, 05, 06
REM  Journal : run_log.txt
REM ======================================================================
chcp 65001 >nul
cd /d "%~dp0"
set "PYTHONNOUSERSITE=1"
set "LOG=%~dp0run_log.txt"
echo ==== DEBUT %date% %time% > "%LOG%"

set "CONDA_ROOT="
for %%D in ("%USERPROFILE%\anaconda3" "%USERPROFILE%\miniforge3" "%USERPROFILE%\miniconda3" "%LOCALAPPDATA%\anaconda3" "%LOCALAPPDATA%\miniforge3" "%ProgramData%\anaconda3" "%ProgramData%\miniforge3") do (
    if not defined CONDA_ROOT if exist "%%~D\condabin\conda.bat" set "CONDA_ROOT=%%~D"
)
if not defined CONDA_ROOT (
    echo ECHEC : conda introuvable. Lance d'abord installer_et_lancer.bat
    echo ==== ECHEC conda introuvable >> "%LOG%"
    pause
    exit /b 1
)
set "RUN=call "%CONDA_ROOT%\condabin\conda.bat" run --no-capture-output -n uq-assurance"

echo.
echo  Execution de la partie Membre 1 (5 a 15 minutes). Ne ferme pas la fenetre.
echo.

echo [1/4] Tests...
echo ==== TESTS >> "%LOG%"
%RUN% python -m pytest -q -p no:cacheprovider >> "%LOG%" 2>&1
if errorlevel 1 (echo ==== ECHEC TESTS >> "%LOG%") else (echo ==== TESTS OK >> "%LOG%")

echo [2/4] GLM provisoire (predictions)...
echo ==== GLM PROVISOIRE >> "%LOG%"
%RUN% python -m src.models_baseline >> "%LOG%" 2>&1
if errorlevel 1 (echo ==== ECHEC GLM >> "%LOG%") else (echo ==== GLM OK >> "%LOG%")

echo [3/4] Execution des notebooks 01, 04, 05, 06...
for %%N in (01_exploration_donnees 04_calibration 05_conformal 06_distribution_shift) do (
    echo       - %%N
    echo ==== NOTEBOOK %%N >> "%LOG%"
    %RUN% jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600 --ExecutePreprocessor.kernel_name=uq-assurance "notebooks\%%N.ipynb" >> "%LOG%" 2>&1
    if errorlevel 1 (echo ==== ECHEC %%N >> "%LOG%") else (echo ==== OK %%N >> "%LOG%")
)

echo [4/4] Termine.
echo ==== FIN %date% %time% >> "%LOG%"
echo.
echo  ================================================================
findstr /b "====" "%LOG%"
echo  ================================================================
echo.
pause

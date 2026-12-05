@echo off
REM ======================================================================
REM  Execute toute la partie Membre 2 sur les vraies donnees :
REM  tests, notebook 02 (GLM) puis notebook 03 (bayesien NUTS + ADVI)
REM  -> ecrit results/predictions/glm_*.csv, bayes_nuts_*.csv, bayes_advi_*.csv
REM  Journal : run_log_membre2.txt
REM ======================================================================
chcp 65001 >nul
cd /d "%~dp0"
set "PYTHONNOUSERSITE=1"
set "LOG=%~dp0run_log_membre2.txt"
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
echo  Execution de la partie Membre 2 (20 a 40 minutes). Ne ferme pas la fenetre.
echo.

echo [1/4] Verification de nutpie (NUTS rapide)...
%RUN% python -c "import nutpie" >nul 2>&1
if errorlevel 1 (
    echo       installation de nutpie...
    call "%CONDA_ROOT%\condabin\conda.bat" install -n uq-assurance -c conda-forge nutpie -y >> "%LOG%" 2>&1
)

echo [2/4] Tests...
echo ==== TESTS >> "%LOG%"
%RUN% python -m pytest -q -p no:cacheprovider >> "%LOG%" 2>&1
if errorlevel 1 (echo ==== ECHEC TESTS >> "%LOG%") else (echo ==== TESTS OK >> "%LOG%")

echo [3/4] Execution des notebooks 02 et 03...
for %%N in (02_modele_classique 03_modele_bayesien) do (
    echo       - %%N
    echo ==== NOTEBOOK %%N >> "%LOG%"
    %RUN% jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=7200 --ExecutePreprocessor.kernel_name=uq-assurance "notebooks\%%N.ipynb" >> "%LOG%" 2>&1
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

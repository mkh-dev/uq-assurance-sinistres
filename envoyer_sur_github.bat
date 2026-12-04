@echo off
REM ======================================================================
REM  Envoie le projet sur https://github.com/mkh-dev/uq-assurance-sinistres
REM  Double-cliquer. Au 1er envoi, une fenetre GitHub demande d'autoriser Git.
REM ======================================================================
chcp 65001 >nul
cd /d "%~dp0"
set "REPO=https://github.com/mkh-dev/uq-assurance-sinistres.git"

where git >nul 2>&1
if errorlevel 1 (
    echo Git absent : installation via winget...
    winget install -e --id Git.Git --scope user --silent --accept-source-agreements --accept-package-agreements
    set "PATH=%PATH%;%LOCALAPPDATA%\Programs\Git\cmd;%ProgramFiles%\Git\cmd"
)
where git >nul 2>&1
if errorlevel 1 (
    echo ECHEC : Git introuvable. Installe-le depuis https://git-scm.com puis relance ce fichier.
    pause
    exit /b 1
)

if not exist ".git" (
    git init
    git branch -M main
)

REM Identite pour les commits (seulement pour ce projet, si aucune n'est configuree)
git config user.name >nul 2>&1 || git config user.name "mkh-dev"
git config user.email >nul 2>&1 || git config user.email "mkh-dev@users.noreply.github.com"

git remote get-url origin >nul 2>&1 || git remote add origin %REPO%

REM Fichiers lourds ou personnels : jamais envoyes (voir .gitignore)
git rm -r --cached --ignore-unmatch "results/predictions"
git rm --cached --ignore-unmatch setup_log.txt run_log.txt
git add -A
set "MSG=%~1"
if "%MSG%"=="" set "MSG=Mise a jour du projet (%date%)"
git commit -m "%MSG%" || echo (rien de nouveau a commiter)
REM Recupere d'abord les modifications faites sur GitHub (ou par le binome), puis envoie
git pull --rebase --autostash origin main
if errorlevel 1 (
    echo ==== CONFLIT : une meme ligne a ete modifiee des deux cotes. Demande de l'aide avant de continuer.
    pause
    exit /b 1
)
git push -u origin main

echo.
if errorlevel 1 (
    echo ==== ECHEC de l'envoi : voir le message ci-dessus
) else (
    echo ==== OK : https://github.com/mkh-dev/uq-assurance-sinistres
)
echo.
pause

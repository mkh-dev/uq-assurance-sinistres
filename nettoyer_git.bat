@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo Retrait des fichiers lourds du suivi Git (ils restent sur le disque)...
git rm -r --cached --ignore-unmatch results/predictions
git rm --cached --ignore-unmatch setup_log.txt run_log.txt
git add envoyer_sur_github.bat .gitignore
git commit -m "Ne plus versionner les predictions (regenerees par les notebooks)"
git push origin main
echo.
echo ==== FIN
pause

#!/usr/bin/env bash
# Mac / Linux : installation + premier lancement (équivalent de installer_et_lancer.bat)
# Prérequis : conda (Miniforge recommandé : https://github.com/conda-forge/miniforge)
set -e
cd "$(dirname "$0")"
export PYTHONNOUSERSITE=1
if ! command -v conda >/dev/null 2>&1; then
  echo "conda introuvable : installez Miniforge (https://github.com/conda-forge/miniforge) puis relancez."; exit 1
fi
if conda env list | grep -q "uq-assurance"; then
  conda env update -f environment.yml --prune
else
  conda env create -f environment.yml
fi
conda run -n uq-assurance python -m ipykernel install --user --name uq-assurance --display-name "Python (uq-assurance)" --env PYTHONNOUSERSITE 1
conda run --no-capture-output -n uq-assurance python -m pytest -q -p no:cacheprovider
conda run --no-capture-output -n uq-assurance python -m src.eda
echo "TERMINE"

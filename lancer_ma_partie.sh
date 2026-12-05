#!/usr/bin/env bash
# Mac / Linux : GLM provisoire + exécution des notebooks 01, 04, 05, 06
set -e
cd "$(dirname "$0")"
export PYTHONNOUSERSITE=1
RUN="conda run --no-capture-output -n uq-assurance"
$RUN python -m pytest -q -p no:cacheprovider
$RUN python -m src.models_baseline
for nb in 01_exploration_donnees 04_calibration 05_conformal 06_distribution_shift; do
  echo "== $nb"
  $RUN jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600 \
       --ExecutePreprocessor.kernel_name=uq-assurance "notebooks/$nb.ipynb"
done
echo "TERMINE"

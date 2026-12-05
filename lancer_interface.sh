#!/usr/bin/env bash
# Mac / Linux : lance l'interface dans le navigateur (http://localhost:8501)
cd "$(dirname "$0")"
export PYTHONNOUSERSITE=1
conda run --no-capture-output -n uq-assurance streamlit run app/app.py

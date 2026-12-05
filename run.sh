#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
.venv_x/bin/streamlit run frontend/app.py
